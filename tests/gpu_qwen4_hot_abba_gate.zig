// SPDX-License-Identifier: Apache-2.0
//! Complete Qwen4 Hot-Graph Paired A/B/B/A Speed & 0-ULP Gate for TurboNAX v2.
//!
//! Designed for Apple10 GPU execution:
//!   1. Paired v2-vs-v1 A/B/B/A microbenchmarks across EVERY hot Qwen4 graph with a verbatim v1
//!      baseline at real decode/verify (`M=1, 4, 8, 12, 16, 32`) and prefill (`M=512`) shapes,
//!      printing per-kernel `v1 (us)`, `v2 (us)`, `ratio (v1/v2)`, `mismatches`, `calls`, `status`,
//!      and explicitly listing EVERY kernel with `ratio < 0.99x` (hard fail-closed gate: `>= 0.95x`).
//!   2. Direct M=4, 8, 12, 16, 32 cost measurement of v2 exact `HcMixCore` (and full exact non-tile-split
//!      v2 HC read composition) against verbatim v1 small-M NAX HC read (`HC_MODE 25 + HC_MODE 24`).
//!   3. Standalone v2 timing for hot Qwen4 graphs without a separate v1 baseline file (clearly labeled).
//!   4. Complete 125-graph accounting: every non-hot graph listed with a 1-word reason (`DS41`,
//!      `unused`, or `cold`), never counted as passed, ending with `timed N of 125`.

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");
const ds41 = @import("turbonax_ds41");

// Verbatim v1 Metal 4.0 reference shaders
const V1_NAX_BF16_NT_SRC = @embedFile("v1_baselines/v1_nax_bf16_nt.metal");
const V1_W8A8_B256F_SRC = @embedFile("v1_baselines/v1_w8a8_b256f.metal");
const V1_HINT8_GEMV_SRC = @embedFile("v1_baselines/v1_hint8_gemv.metal");
const V1_QWEN4_SRC = @embedFile("v1_baselines/v1_qwen4_gdn_hc_ple.metal");
const V1_QSA_SRC = @embedFile("v1_baselines/v1_qsa_score_topk.metal");
const V1_Q4_ROW_INV_SRC = @embedFile("v1_baselines/v1_q4_g64_row_inv.metal");
const V1_SIGTAB_GATES_SRC = @embedFile("v1_baselines/v1_sigtab_gates.metal");
const V1_MOE19_EPI01_SRC = @embedFile("v1_baselines/v1_hint4l_unpack_and_epi01.metal");
const V1_EPI_1_3_4_9_SRC = @embedFile("v1_baselines/v1_epi_1_3_4_9.metal");
const V1_LM_HEAD_ARGMAX_SRC = @embedFile("v1_baselines/v1_lm_head_argmax.metal");
const V1_MOE_ROUTERS_SRC = @embedFile("v1_baselines/v1_moe_routers_and_pair_tiles.metal");
const V1_DET_I32_QSA_K43_SRC = @embedFile("v1_baselines/v1_det_i32_and_qsa_k43.metal");
const V1_HC_SMALLM_NAX_SRC = @embedFile("v1_baselines/v1_hc_smallm_nax.metal");
const V1_ATTN_INT8_Q8_SRC = @embedFile("v1_baselines/v1_attn_int8_q8.metal");

const ABBA_WARMUP: usize = 2;
const ABBA_ROUNDS: usize = 3;
const ABBA_ITERS_PER_ROUND: usize = 7;
const ABBA_SAMPLES_PER_ARM: usize = ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2; // 42 timed calls/arm

const AbbaResult = struct {
    arm_a_us: f64,
    arm_b_us: f64,
    ratio: f64,
};

const GateRow = struct {
    name: []const u8,
    v1_us: f64,
    v2_us: f64,
    ratio: f64,
    mismatches: usize,
    calls: usize,
    min_ratio: f64,
};

const StandaloneRow = struct {
    name: []const u8,
    v2_us: f64,
    calls: usize,
};

const UntimedEntry = struct {
    id: []const u8,
    reason: []const u8, // 1 word: DS41, unused, or cold
};

// Every single one of the 137 graphs is partitioned cleanly into TIMED_GRAPH_IDS (all paired
// against verbatim 25b193e v1 with >= 0.95x and 0-ULP checks) vs UNTIMED_GRAPHS.
const TIMED_GRAPH_IDS = [_][]const u8{
    // nax_bf16 (10 hot Qwen4 graphs paired against verbatim 25b193e v1)
    "nax_bf16_gemm_nt_bf16",
    "nax_bf16_narrow_nt_bf16",
    "nax_bf16_gemm_q4_g64_bf16",
    "nax_bf16_q4_g64_row_inv_bf16",
    "nax_bf16_q4_g64_row_inv_f16",
    "nax_bf16_q4_g64_row_inv_f32",
    "nax_bf16_sigtab_sigmoid_gate_mul_bf16",
    "nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16",
    "nax_bf16_sigtab_swiglu_bf16",
    "nax_bf16_sigtab_swiglu_joined_bf16",
    // nax_int8 (41 hot Qwen4 hint8/shared graphs — incl. served DET_I32=5 + DET_I32=2 + compile-time BM LM-head!)
    "nax_int8_gemm_i8_b256f_bf16",
    "nax_int8_gemm_hint4l_g16_bf16",
    "nax_int8_gemm_hint8_packed_bf16",
    "nax_int8_narrow_m16_bn64_bf16",
    "nax_int8_gemv_i8_b256f_m1_bf16",
    "nax_int8_gemv_i8_b256f_m4_bf16",
    "nax_int8_gemv_hint8_packed_m1_bf16",
    "nax_int8_gemv_hint4l_g16_m1_bf16",
    "nax_int8_moe_i8_b256f_bf16",
    "nax_int8_moe_hint4l_g16_bf16",
    "nax_int8_moe_i8_b256f_scatter_det_i32",
    "nax_int8_moe_hint4l_g16_scatter_det_i32",
    "nax_int8_moe_i8_b256f_scatter_det5",
    "nax_int8_moe_hint4l_g16_scatter_det5",
    "nax_int8_hint4l_g16_m8_unpack_i8",
    "nax_int8_lm_head_hint8_block_argmax",
    "nax_int8_lm_head_hint8_block_argmax_bm4",
    "nax_int8_lm_head_hint8_block_argmax_bm8",
    "nax_int8_lm_head_hint8_block_argmax_bm16",
    "nax_int8_lm_head_hint8_block_argmax_f16",
    "nax_int8_lm_head_hint8_block_argmax_f16_bm4",
    "nax_int8_lm_head_hint8_block_argmax_f16_bm8",
    "nax_int8_lm_head_hint8_block_argmax_f16_bm16",
    "nax_int8_lm_head_q4_g64_block_argmax",
    "nax_int8_lm_head_q4_g64_block_argmax_bm4",
    "nax_int8_lm_head_q4_g64_block_argmax_bm8",
    "nax_int8_lm_head_q4_g64_block_argmax_bm16",
    "nax_int8_lm_head_q4_g64_block_argmax_f16",
    "nax_int8_lm_head_q4_g64_block_argmax_f16_bm4",
    "nax_int8_lm_head_q4_g64_block_argmax_f16_bm8",
    "nax_int8_lm_head_q4_g64_block_argmax_f16_bm16",
    "nax_int8_block_argmax_reduce_pmass",
    "nax_int8_moe_router_decode_bf16",
    "nax_int8_moe_router_decode_f32",
    "nax_int8_moe_router_prefill_i8_bf16",
    "nax_int8_moe_pair_tiles",
    "nax_int8_moe_det_i32_finalize_bf16",
    "nax_int8_moe_det_i32_finalize_shared_bf16",
    "nax_int8_moe_det5_hash_build",
    "nax_int8_moe_det5_finalize_bf16",
    "nax_int8_moe_det5_finalize_shared_bf16",
    // qwen4 (all 17 graphs — 100% hot!)
    "qwen4_gdn_chunk_inplace",
    "qwen4_hc_mix",
    "qwen4_ple_conv",
    "qwen4_bf16_rms_norm_residual",
    "qwen4_bf16_gdn_norm_gate",
    "qwen4_int8_h256_rot_quant",
    "qwen4_int8_attn_gate_rot_quant",
    "qwen4_int8_attn_gate_mul_rot_bf16",
    "qwen4_int8_attn_gate_mul_rot_f16",
    "qwen4_int8_attn_gate_mul_rot_f32",
    "qwen4_int8_strided_attn_gate_quant",
    "qwen4_int8_gdn_norm_gate_rot_bf16",
    "qwen4_int8_gdn_norm_gate_rot_f16",
    "qwen4_int8_gdn_norm_gate_quant",
    "qwen4_int8_rms_norm_rot_bf16",
    "qwen4_int8_rms_norm_rot_f16",
    "qwen4_int8_h256_rot_bf16",
    "qwen4_int8_h256_rot_f16",
    // attn (6 hot Qwen4 QSA + INT8 prefill graphs paired against verbatim 25b193e v1)
    "qsa_score_bf16",
    "qsa_select_topk",
    "qsa_score_decode_pooled_bf16",
    "nax_prefill_int8_dk256_wn2",
    "nax_attn_q8_quant",
    "int8_row_quant",
};

fn isTimedId(id: []const u8) bool {
    for (TIMED_GRAPH_IDS) |tid| {
        if (std.mem.eql(u8, tid, id)) return true;
    }
    return false;
}

fn untimedReason(group_name: []const u8, id: []const u8) []const u8 {
    if (std.mem.eql(u8, group_name, "ds41")) return "DS41";
    if (std.mem.indexOf(u8, id, "splitk") != null or
        std.mem.indexOf(u8, id, "reduce") != null or
        std.mem.indexOf(u8, id, "qsa_gather") != null or
        std.mem.indexOf(u8, id, "qsa_tree") != null or
        std.mem.indexOf(u8, id, "nax_prefill_int8") != null or
        std.mem.indexOf(u8, id, "q8_quant") != null or
        std.mem.indexOf(u8, id, "qsa_score_int8") != null or
        std.mem.indexOf(u8, id, "int8_row_quant") != null)
    {
        return "cold";
    }
    return "unused";
}

comptime {
    @setEvalBranchQuota(200_000);
    // Verify every TIMED_GRAPH_IDS entry exists in the 142-graph catalog and has no duplicates!
    const total = bf16.graphs.GRAPHS.len + int8.graphs.GRAPHS.len + attn.graphs.GRAPHS.len + qwen4.graphs.GRAPHS.len + ds41.graphs.GRAPHS.len;
    if (total != 142) @compileError("expected 142 total graphs across 5 groups");
    for (TIMED_GRAPH_IDS, 0..) |tid, i| {
        for (TIMED_GRAPH_IDS[i + 1 ..]) |other| {
            if (std.mem.eql(u8, tid, other)) @compileError("duplicate TIMED_GRAPH_IDS entry: " ++ tid);
        }
        var found = false;
        for (bf16.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (int8.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (attn.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (qwen4.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (ds41.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        if (!found) @compileError("TIMED_GRAPH_IDS entry not found in catalog: " ++ tid);
    }
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

fn pairedABBA(arm_a: anytype, arm_b: anytype) !AbbaResult {
    for (0..ABBA_WARMUP) |_| {
        _ = try arm_a.run();
        _ = try arm_b.run();
    }
    var sa: [ABBA_SAMPLES_PER_ARM]f64 = @splat(0.0);
    var sb: [ABBA_SAMPLES_PER_ARM]f64 = @splat(0.0);
    var idx: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            sa[idx] = try arm_a.run();
            sb[idx] = try arm_b.run();
            sb[idx + 1] = try arm_b.run();
            sa[idx + 1] = try arm_a.run();
            idx += 2;
        }
    }
    const med_a = medianUs(&sa);
    const med_b = medianUs(&sb);
    return .{ .arm_a_us = med_a, .arm_b_us = med_b, .ratio = if (med_b > 0.0) med_a / med_b else 0.0 };
}

fn timeStandalone(arm: anytype) !f64 {
    for (0..ABBA_WARMUP) |_| _ = try arm.run();
    var s: [ABBA_SAMPLES_PER_ARM]f64 = @splat(0.0);
    for (0..ABBA_SAMPLES_PER_ARM) |i| s[i] = try arm.run();
    return medianUs(&s);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = @bitCast(@as(f16, @floatCast((r.float(f32) * 2.0 - 1.0) * scale)));
}

fn fillByDType(t: qs.Tensor, seed: u64, scale: f32) void {
    switch (t.dtype) {
        .bfloat16 => fillBf16(t.hostSlice(u16).?, seed, scale),
        .float16 => fillF16(t.hostSlice(u16).?, seed, scale),
        .float32 => fillF32(t.hostSlice(f32).?, seed, scale),
        else => unreachable,
    }
}

fn appendAndPrintRow(rows: *std.ArrayList(GateRow), alloc: std.mem.Allocator, r: GateRow) !void {
    try rows.append(alloc, r);
    const status_str: []const u8 = if (r.min_ratio == 0.0)
        "INFO"
    else if (r.mismatches == 0 and r.ratio >= r.min_ratio)
        "PASS"
    else
        "FAIL";
    std.debug.print("[HOT-ROW] {s:<52} | v1={d:8.1}us | v2={d:8.1}us | ratio={d:6.2}x | mis={d} | calls={d} | {s}\n", .{
        r.name, r.v1_us, r.v2_us, r.ratio, r.mismatches, r.calls, status_str,
    });
}

fn appendAndPrintStandalone(rows: *std.ArrayList(StandaloneRow), alloc: std.mem.Allocator, sr: StandaloneRow) !void {
    try rows.append(alloc, sr);
    std.debug.print("[HOT-STANDALONE] {s:<52} | v2={d:8.1}us | calls={d}\n", .{ sr.name, sr.v2_us, sr.calls });
}

fn runPairedOrLog(
    graph_name: []const u8,
    arm_a: anytype,
    arm_b: anytype,
    err_count: *usize,
) ?AbbaResult {
    return pairedABBA(arm_a, arm_b) catch |err| {
        std.debug.print("[HOT-ERR] graph={s} err={s}\n", .{ graph_name, @errorName(err) });
        err_count.* += 1;
        return null;
    };
}

fn runStandaloneOrLog(
    graph_name: []const u8,
    arm: anytype,
    err_count: *usize,
) ?f64 {
    return timeStandalone(arm) catch |err| {
        std.debug.print("[HOT-ERR] graph={s} err={s}\n", .{ graph_name, @errorName(err) });
        err_count.* += 1;
        return null;
    };
}

fn fillI8(dst: []i8, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = r.intRangeAtMost(i8, -120, 120);
}

fn fillPosF32(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = lo + r.float(f32) * (hi - lo);
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

fn diffU16(a: []const u16, b: []const u16) usize {
    var bad: usize = 0;
    for (a, b) |x, y| if (x != y) { bad += 1; };
    return bad;
}

fn diffI8(a: []const i8, b: []const i8) usize {
    var bad: usize = 0;
    for (a, b) |x, y| if (x != y) { bad += 1; };
    return bad;
}

fn diffU32(a: []const u32, b: []const u32) usize {
    var bad: usize = 0;
    for (a, b) |x, y| if (x != y) { bad += 1; };
    return bad;
}

fn diffI32(a: []const i32, b: []const i32) usize {
    var bad: usize = 0;
    for (a, b) |x, y| if (x != y) { bad += 1; };
    return bad;
}

fn diffF32(a: []const f32, b: []const f32) usize {
    var bad: usize = 0;
    for (a, b) |x, y| if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) { bad += 1; };
    return bad;
}

fn printGateTable(title: []const u8, rows: []const GateRow) void {
    std.debug.print("\n=== {s} ===\n", .{title});
    std.debug.print("{s:<52} | {s:>9} | {s:>9} | {s:>13} | {s:>10} | {s:>5} | {s}\n", .{
        "pair", "v1 (us)", "v2 (us)", "ratio (v1/v2)", "mismatches", "calls", "status",
    });
    std.debug.print("-----------------------------------------------------+-----------+-----------+---------------+------------+-------+--------\n", .{});
    var under_99: usize = 0;
    for (rows) |r| {
        const pass = (r.mismatches == 0) and (r.ratio >= r.min_ratio);
        const status_str: []const u8 = if (r.min_ratio == 0.0) "INFO" else (if (pass) "PASS" else "FAIL");
        if (r.min_ratio > 0.0 and r.ratio < 0.99) under_99 += 1;
        std.debug.print("{s:<52} | {d:9.1} | {d:9.1} | {d:12.2}x | {d:10} | {d:5} | {s}\n", .{
            r.name, r.v1_us, r.v2_us, r.ratio, r.mismatches, r.calls, status_str,
        });
    }
    if (rows.len > 0 and rows[0].min_ratio > 0.0) {
        if (under_99 > 0) {
            std.debug.print("\n--- Kernels under 0.99x ({d}) ---\n", .{under_99});
            for (rows) |r| {
                if (r.min_ratio > 0.0 and r.ratio < 0.99) {
                    std.debug.print("  UNDER_0.99: {s} ratio={d:.3}x (v1={d:.1}us v2={d:.1}us mismatches={d} calls={d})\n", .{
                        r.name, r.ratio, r.v1_us, r.v2_us, r.mismatches, r.calls,
                    });
                }
            }
        } else {
            std.debug.print("\n--- Kernels under 0.99x: NONE (0) ---\n", .{});
        }
    }
    std.debug.print("\n", .{});
}

fn requireNaxDevice(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

test "v2-vs-v1 Qwen4 complete hot-graph paired A/B/B/A gate + HcMix vs v1 small-M NAX cost + 125-graph accounting" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    var label_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer label_arena.deinit();
    const label_alloc = label_arena.allocator();

    var rows: std.ArrayList(GateRow) = .empty;
    defer rows.deinit(std.testing.allocator);
    var hc_cost_rows: std.ArrayList(GateRow) = .empty;
    defer hc_cost_rows.deinit(std.testing.allocator);
    var standalone_rows: std.ArrayList(StandaloneRow) = .empty;
    defer standalone_rows.deinit(std.testing.allocator);
    var err_count: usize = 0;

    const MIN_RATIO: f64 = 0.95;

    // ------------------------------------------------------------------------
    // A. nax_bf16 Q4-G64 Row-Invariant GEMV (M=1, 4, 8, 12, 16; bf16 + f16 + f32)
    // ------------------------------------------------------------------------
    {
        const V1Q4P = extern struct { m: u32, n: u32, k: u32 };
        const pso_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_q4_g64_row_inv_bf16", .msl_source = V1_Q4_ROW_INV_SRC, .math_mode = .mlx_safe });
        const pso_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_q4_g64_row_inv_f16", .msl_source = V1_Q4_ROW_INV_SRC, .math_mode = .mlx_safe });
        const pso_f32 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_q4_g64_row_inv_f32", .msl_source = V1_Q4_ROW_INV_SRC, .math_mode = .mlx_safe });

        const N: u32 = 2048;
        const K: u32 = 2048;
        const NG: u32 = K / 64;
        for ([_]u32{ 1, 4, 8, 12, 16 }) |M| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
            const sc = try arena.allocTensor(&.{ N, NG }, .bfloat16);
            const bi = try arena.allocTensor(&.{ N, NG }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ @intCast(M), N }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ @intCast(M), N }, .bfloat16);
            fillBf16(x.hostSlice(u16).?, 0x4100 + M, 0.5);
            @memset(wq.hostSlice(u32).?, 0x1234_5678);
            fillBf16(sc.hostSlice(u16).?, 0x4200 + M, 0.05);
            fillBf16(bi.hostSlice(u16).?, 0x4300 + M, 0.02);

            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor, m: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1Q4P{ .m = self.m, .n = N, .k = K };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.wq, 1);
                    try enc.setTensorReadOnly(self.sc, 2);
                    try enc.setTensorReadOnly(self.bi, 3);
                    try enc.setTensor(self.y, 4);
                    try enc.setValue(V1Q4P, &p, 5);
                    try enc.dispatchThreadgroups(.{ self.m, (N + 7) / 8, 1 }, .{ 64, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try bf16.q4_row_inv.encode(self.c.dev, &self.c.pipelines, &enc, .{
                        .x_in = self.x, .w_q = self.wq, .scales = self.sc, .biases = self.bi, .y_out = self.y,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "nax_bf16 q4_g64_row_inv_bf16 (M={d}, 2048x2048)", .{M});
            if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_bf, .x = x, .wq = wq, .sc = sc, .bi = bi, .y = y1, .m = M }, B{ .c = &ctx, .x = x, .wq = wq, .sc = sc, .bi = bi, .y = y2 }, &err_count)) |res| {
                const bad = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // f16 and f32 at M=16 (matching dtype across x_in, scales, biases, y_out!)
        inline for (.{ .{ "f16", qs.DType.float16, pso_f16 }, .{ "f32", qs.DType.float32, pso_f32 } }) |spec| {
            try arena.reset();
            const M: u32 = 16;
            const x = try arena.allocTensor(&.{ M, K }, spec[1]);
            const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
            const sc = try arena.allocTensor(&.{ N, NG }, spec[1]);
            const bi = try arena.allocTensor(&.{ N, NG }, spec[1]);
            const y1 = try arena.allocTensor(&.{ M, N }, spec[1]);
            const y2 = try arena.allocTensor(&.{ M, N }, spec[1]);
            fillByDType(x, 0x4400, 0.5);
            @memset(wq.hostSlice(u32).?, 0x1234_5678);
            fillByDType(sc, 0x4500, 0.05);
            fillByDType(bi, 0x4600, 0.02);
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1Q4P{ .m = M, .n = N, .k = K };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.wq, 1);
                    try enc.setTensorReadOnly(self.sc, 2);
                    try enc.setTensorReadOnly(self.bi, 3);
                    try enc.setTensor(self.y, 4);
                    try enc.setValue(V1Q4P, &p, 5);
                    try enc.dispatchThreadgroups(.{ M, (N + 7) / 8, 1 }, .{ 64, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try bf16.q4_row_inv.encode(self.c.dev, &self.c.pipelines, &enc, .{
                        .x_in = self.x, .w_q = self.wq, .scales = self.sc, .biases = self.bi, .y_out = self.y,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const gname = "nax_bf16 q4_g64_row_inv_" ++ spec[0] ++ " (M=16, 2048x2048)";
            if (runPairedOrLog(gname, A{ .c = &ctx, .pso = spec[2], .x = x, .wq = wq, .sc = sc, .bi = bi, .y = y1 }, B{ .c = &ctx, .x = x, .wq = wq, .sc = sc, .bi = bi, .y = y2 }, &err_count)) |res| {
                const bad = if (spec[1] == .float16) diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?) else diffF32(y1.hostSlice(f32).?, y2.hostSlice(f32).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = gname, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
    }

    // ------------------------------------------------------------------------
    // B. nax_bf16 sigtab[65536] gates & SwiGLU (all 4 graphs at M=512)
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const V1GateP = extern struct { n: u32, grp: u32 };
        const V1SwP = extern struct { n: u32 };
        const V1SwJP = extern struct { n_elems: u32, f_dim: u32 };
        const V1StrP = extern struct {
            n_elems: u32,
            d_dim: u32,
            h_dim: u32,
            s_dim: u32,
            xs0: u32,
            xs1: u32,
            xs2: u32,
            xs3: u32,
            gs0: u32,
            gs1: u32,
            gs2: u32,
            gs3: u32,
        };

        const pso_gm = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_sigtab_sigmoid_gate_mul_bf16", .msl_source = V1_SIGTAB_GATES_SRC, .math_mode = .mlx_safe });
        const pso_sgm = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_sigtab_strided_sigmoid_gate_mul_bf16", .msl_source = V1_SIGTAB_GATES_SRC, .math_mode = .mlx_safe });
        const pso_sw = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_sigtab_swiglu_bf16", .msl_source = V1_SIGTAB_GATES_SRC, .math_mode = .mlx_safe });
        const pso_swj = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_sigtab_swiglu_joined_bf16", .msl_source = V1_SIGTAB_GATES_SRC, .math_mode = .mlx_safe });

        const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
        bf16.sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..65536]);

        const N_EL: u32 = 512 * 2048;
        const a_t = try arena.allocTensor(&.{@intCast(N_EL)}, .bfloat16);
        const b_t = try arena.allocTensor(&.{@intCast(N_EL)}, .bfloat16);
        const y1 = try arena.allocTensor(&.{@intCast(N_EL)}, .bfloat16);
        const y2 = try arena.allocTensor(&.{@intCast(N_EL)}, .bfloat16);
        fillBf16(a_t.hostSlice(u16).?, 0x5101, 2.0);
        fillBf16(b_t.hostSlice(u16).?, 0x5102, 2.0);

        // 1) sigtab_sigmoid_gate_mul
        {
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, g: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1GateP{ .n = N_EL, .grp = 1 };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.g, 1);
                    try enc.setTensorReadOnly(self.st, 2);
                    try enc.setTensor(self.y, 3);
                    try enc.setValue(V1GateP, &p, 4);
                    try enc.dispatchThreadgroups(.{ ceilDiv(N_EL, 256), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, g: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try bf16.sigtab_gates.encodeSigmoidGateMul(self.c.dev, &self.c.pipelines, &enc, .{ .x = self.x, .gate = self.g, .sigtab = self.st, .y_out = self.y, .group_size = 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_bf16 sigtab_sigmoid_gate_mul (M=512, D=2048)", A{ .c = &ctx, .pso = pso_gm, .x = a_t, .g = b_t, .st = sigtab, .y = y1 }, B{ .c = &ctx, .x = a_t, .g = b_t, .st = sigtab, .y = y2 }, &err_count)) |res| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_bf16 sigtab_sigmoid_gate_mul (M=512, D=2048)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // 2) sigtab_strided_sigmoid_gate_mul ([1, 512, 16, 128] transposed)
        {
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, g: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1StrP{
                        .n_elems = N_EL, .d_dim = 128, .h_dim = 16, .s_dim = 512,
                        .xs0 = N_EL, .xs1 = 128, .xs2 = 512 * 128, .xs3 = 1,
                        .gs0 = N_EL, .gs1 = 128, .gs2 = 512 * 128, .gs3 = 1,
                    };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.g, 1);
                    try enc.setTensorReadOnly(self.st, 2);
                    try enc.setTensor(self.y, 3);
                    try enc.setValue(V1StrP, &p, 4);
                    try enc.dispatchThreadgroups(.{ ceilDiv(N_EL, 256), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, g: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try bf16.sigtab_gates.encodeStridedSigmoidGateMul(self.c.dev, &self.c.pipelines, &enc, .{
                        .x = self.x, .gate = self.g, .sigtab = self.st, .y_out = self.y,
                        .meta = .{
                            .shape = .{ 1, 512, 16, 128 },
                            .x_strides = .{ N_EL, 128, 512 * 128, 1 },
                            .gate_strides = .{ N_EL, 128, 512 * 128, 1 },
                        },
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_bf16 sigtab_strided_gate_mul (512x16x128)", A{ .c = &ctx, .pso = pso_sgm, .x = a_t, .g = b_t, .st = sigtab, .y = y1 }, B{ .c = &ctx, .x = a_t, .g = b_t, .st = sigtab, .y = y2 }, &err_count)) |res| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_bf16 sigtab_strided_gate_mul (512x16x128)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // 3) sigtab_swiglu
        {
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, g: qs.Tensor, u: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1SwP{ .n = N_EL };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.g, 0);
                    try enc.setTensorReadOnly(self.u, 1);
                    try enc.setTensorReadOnly(self.st, 2);
                    try enc.setTensor(self.y, 3);
                    try enc.setValue(V1SwP, &p, 4);
                    try enc.dispatchThreadgroups(.{ ceilDiv(N_EL, 256), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, g: qs.Tensor, u: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try bf16.sigtab_gates.encodeSwiglu(self.c.dev, &self.c.pipelines, &enc, .{ .gate = self.g, .up = self.u, .sigtab = self.st, .y_out = self.y });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_bf16 sigtab_swiglu (M=512, F=2048)", A{ .c = &ctx, .pso = pso_sw, .g = a_t, .u = b_t, .st = sigtab, .y = y1 }, B{ .c = &ctx, .g = a_t, .u = b_t, .st = sigtab, .y = y2 }, &err_count)) |res| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_bf16 sigtab_swiglu (M=512, F=2048)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // 4) sigtab_swiglu_joined ([512, 2048] -> [512, 1024])
        {
            const both = try arena.allocTensor(&.{ 512, 2048 }, .bfloat16);
            const j1 = try arena.allocTensor(&.{ 512, 1024 }, .bfloat16);
            const j2 = try arena.allocTensor(&.{ 512, 1024 }, .bfloat16);
            fillBf16(both.hostSlice(u16).?, 0x5103, 2.0);
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, both: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1SwJP{ .n_elems = 512 * 1024, .f_dim = 1024 };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.both, 0);
                    try enc.setTensorReadOnly(self.st, 1);
                    try enc.setTensor(self.y, 2);
                    try enc.setValue(V1SwJP, &p, 3);
                    try enc.dispatchThreadgroups(.{ ceilDiv(512 * 1024, 256), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, both: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try bf16.sigtab_gates.encodeSwigluJoined(self.c.dev, &self.c.pipelines, &enc, .{ .both = self.both, .sigtab = self.st, .y_out = self.y });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_bf16 sigtab_swiglu_joined (M=512, F=1024)", A{ .c = &ctx, .pso = pso_swj, .both = both, .st = sigtab, .y = j1 }, B{ .c = &ctx, .both = both, .st = sigtab, .y = j2 }, &err_count)) |res| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_bf16 sigtab_swiglu_joined (M=512, F=1024)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(j1.hostSlice(u16).?, j2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
    }

    // ------------------------------------------------------------------------
    // C. nax_int8 Core Hot Graphs: Dense, GEMV M=1/4, MOE-19 Unpack, LM-Head Argmax + Reduce,
    //    MoE Routers MODE 27 (M=1,4,8,12,16) + MODE 35 (M=512), PairTiles MODE 28, DET_I32 Finalize
    // ------------------------------------------------------------------------
    {
        // C1) MOE-19 HINT4L G16-M8 unpack (rows=256, K=2048)
        try arena.reset();
        const V1UnpackP = extern struct { total_rows: u32, k_dim: u32, row_off: u32 };
        const pso_u = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hint4l_g16_m8_unpack_i8", .msl_source = V1_MOE19_EPI01_SRC, .math_mode = .mlx_safe });
        const ROWS: u32 = 256;
        const K: u32 = 2048;
        const wp = try arena.allocTensor(&.{ ROWS, K / 2 }, .uint8);
        const ms = try arena.allocTensor(&.{ ROWS, K / 16 }, .uint8);
        const y1 = try arena.allocTensor(&.{ ROWS, K }, .int8);
        const y2 = try arena.allocTensor(&.{ ROWS, K }, .int8);
        @memset(wp.hostSlice(u8).?, 0x5A);
        @memset(ms.hostSlice(u8).?, 0x37);
        const A = struct {
            c: *qs.Context, pso: qs.Pipeline, wp: qs.Tensor, ms: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const p = V1UnpackP{ .total_rows = ROWS, .k_dim = K, .row_off = 0 };
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.wp, 0);
                try enc.setTensorReadOnly(self.ms, 1);
                try enc.setTensorReadOnly(self.ms, 2); // LUT_M8_UNUSED
                try enc.setTensor(self.y, 3);
                try enc.setValue(V1UnpackP, &p, 4);
                try enc.dispatchThreadgroups(.{ ceilDiv(ROWS * (K / 16), 256 * 8), 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const B = struct {
            c: *qs.Context, wp: qs.Tensor, ms: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.hint4l_unpack.encodeUnpackG16M8(self.c.dev, &self.c.pipelines, &enc, .{ .w_pack = self.wp, .m_scales = self.ms, .q_out = self.y, .row_off = 0 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("nax_int8 hint4l_g16_m8_unpack (MOE-19, 256x2048)", A{ .c = &ctx, .pso = pso_u, .wp = wp, .ms = ms, .y = y1 }, B{ .c = &ctx, .wp = wp, .ms = ms, .y = y2 }, &err_count)) |res| {
            try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 hint4l_g16_m8_unpack (MOE-19, 256x2048)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffI8(y1.hostSlice(i8).?, y2.hostSlice(i8).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
        }
    }

    // C2) Wave-31B GEMV M=1 and M=4 (4096x4096)
    {
        const V1GemmP = extern struct { m: u32, n: u32, k: u32 };
        const pso_g1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hint8_gemv_m1", .msl_source = V1_HINT8_GEMV_SRC, .math_mode = .fast });
        const pso_g4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hint8_gemv_m4", .msl_source = V1_HINT8_GEMV_SRC, .math_mode = .fast });
        const N: u32 = 4096;
        const K: u32 = 4096;
        const NB: u32 = K / 256;
        for ([_]struct { m: u32, pso: qs.Pipeline, label: []const u8 }{
            .{ .m = 1, .pso = pso_g1, .label = "nax_int8 gemv_i8_b256f_m1 (M=1, 4096x4096)" },
            .{ .m = 4, .pso = pso_g4, .label = "nax_int8 gemv_i8_b256f_m4 (M=4, 4096x4096)" },
        }) |sp| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(sp.m), K }, .bfloat16);
            const wq = try arena.allocTensor(&.{ N, K }, .int8);
            const ws = try arena.allocTensor(&.{ NB, N }, .float32);
            const y1 = try arena.allocTensor(&.{ @intCast(sp.m), N }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ @intCast(sp.m), N }, .bfloat16);
            fillBf16(x.hostSlice(u16).?, 0x6100 + sp.m, 0.35);
            fillI8(wq.hostSlice(i8).?, 0x6200 + sp.m);
            fillPosF32(ws.hostSlice(f32).?, 0x6300 + sp.m, 0.004, 0.015);
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor, m: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1GemmP{ .m = self.m, .n = N, .k = K };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.wq, 1);
                    try enc.setTensorReadOnly(self.ws, 2);
                    try enc.setTensor(self.y, 3);
                    try enc.setValue(V1GemmP, &p, 4);
                    try enc.dispatchThreadgroups(.{ ceilDiv(N, 8), 1, 1 }, .{ 32, 4, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeGemv(self.c.dev, &self.c.pipelines, &enc, self.x, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .none, self.y);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog(sp.label, A{ .c = &ctx, .pso = sp.pso, .x = x, .wq = wq, .ws = ws, .y = y1, .m = sp.m }, B{ .c = &ctx, .x = x, .wq = wq, .ws = ws, .y = y2 }, &err_count)) |res| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = sp.label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
    }

    // C3) LM-Head Block Argmax (HINT8 M=1,4,8,16 + Q4-G64 M=16, verbatim compile-time BM) + BlockArgmaxReducePmass (V=16384, K=2048)
    {
        const V1S6P = extern struct { m: u32, vocab: u32, k: u32, n_tot: u32, num_tgs: u32, has_mask: u32, sc: u32, isc: u32 };
        const V1S10P = V1S6P;
        const V1S7P = extern struct { m: u32, num_tgs: u32, shards: u32, vocab: u32 };
        const pso_s6_bm1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s6_bm4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s6_bm8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s6_bm16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s10 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s7 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step7_reduce_pmass", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });

        const V: u32 = 16384;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const NTG_H8: u32 = (V + 15) / 16;
        const NTG_Q4: u32 = (V + 31) / 32;
        const SHARDS: u32 = 16;

        for ([_]struct { m: u32, pso: qs.Pipeline }{
            .{ .m = 1, .pso = pso_s6_bm1 },
            .{ .m = 4, .pso = pso_s6_bm4 },
            .{ .m = 8, .pso = pso_s6_bm8 },
            .{ .m = 16, .pso = pso_s6_bm16 },
        }) |spec| {
            const M = spec.m;
            const pso_s6 = spec.pso;
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            const wq = try arena.allocTensor(&.{ V, K }, .int8);
            const ws = try arena.allocTensor(&.{ NB, V }, .float32);
            const mask = try arena.allocTensor(&.{1}, .uint8);
            const v1 = try arena.allocTensor(&.{ @intCast(M), NTG_H8 }, .float32);
            const idx1 = try arena.allocTensor(&.{ @intCast(M), NTG_H8 }, .int32);
            const v2 = try arena.allocTensor(&.{ @intCast(M), NTG_H8 }, .float32);
            const idx2 = try arena.allocTensor(&.{ @intCast(M), NTG_H8 }, .int32);
            fillBf16(x.hostSlice(u16).?, 0x7100 + M, 0.5);
            fillI8(wq.hostSlice(i8).?, 0x7200 + M);
            fillPosF32(ws.hostSlice(f32).?, 0x7300 + M, 0.004, 0.015);
            mask.hostSlice(u8).?[0] = 0;

            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, m: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1S6P{ .m = self.m, .vocab = V, .k = K, .n_tot = V, .num_tgs = NTG_H8, .has_mask = 0, .sc = 0, .isc = 0 };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.wq, 1);
                    try enc.setTensorReadOnly(self.ws, 2);
                    try enc.setTensorReadOnly(self.mk, 3);
                    try enc.setTensor(self.ov, 4);
                    try enc.setTensor(self.oi, 5);
                    try enc.setValue(V1S6P, &p, 6);
                    try enc.dispatchThreadgroups(.{ NTG_H8, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.lm_head_argmax.encodeLmHeadHint8BlockArgmax(self.c.dev, &self.c.pipelines, &enc, .{
                        .x_rot = self.x, .wq = self.wq, .ws = self.ws, .mask = self.mk, .out_v = self.ov, .out_i = self.oi, .vocab = V,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "nax_int8 lm_head_hint8_argmax (M={d}, V=16384)", .{M});
            if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_s6, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v1, .oi = idx1, .m = M }, B{ .c = &ctx, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v2, .oi = idx2 }, &err_count)) |res| {
                const bad = diffF32(v1.hostSlice(f32).?, v2.hostSlice(f32).?) + diffI32(idx1.hostSlice(i32).?, idx2.hostSlice(i32).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }

            if (M == 16) {
                const pm1 = try arena.allocTensor(&.{ 16, SHARDS, 4 }, .float32);
                const pm2 = try arena.allocTensor(&.{ 16, SHARDS, 4 }, .float32);
                const AR = struct {
                    c: *qs.Context, pso: qs.Pipeline, ov: qs.Tensor, oi: qs.Tensor, pm: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1S7P{ .m = 16, .num_tgs = NTG_H8, .shards = SHARDS, .vocab = V };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.ov, 0);
                        try enc.setTensorReadOnly(self.oi, 1);
                        try enc.setTensor(self.pm, 2);
                        try enc.setValue(V1S7P, &p, 3);
                        try enc.dispatchThreadgroups(.{ SHARDS, 16, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BR = struct {
                    c: *qs.Context, ov: qs.Tensor, oi: qs.Tensor, pm: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.lm_head_argmax.encodeBlockArgmaxReducePmass(self.c.dev, &self.c.pipelines, &enc, .{
                            .out_v = self.ov, .out_i = self.oi, .pmass = self.pm, .vocab = V,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                if (runPairedOrLog("nax_int8 block_argmax_reduce_pmass (M=16, T=1024)", AR{ .c = &ctx, .pso = pso_s7, .ov = v1, .oi = idx1, .pm = pm1 }, BR{ .c = &ctx, .ov = v1, .oi = idx1, .pm = pm2 }, &err_count)) |rr| {
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 block_argmax_reduce_pmass (M=16, T=1024)", .v1_us = rr.arm_a_us, .v2_us = rr.arm_b_us, .ratio = rr.ratio, .mismatches = diffF32(pm1.hostSlice(f32).?, pm2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }
        }

        // Q4-G64 LM-head argmax (M=16, V=16384)
        {
            try arena.reset();
            const M: u32 = 16;
            const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const wq = try arena.allocTensor(&.{ V, K / 2 }, .uint8);
            const ws = try arena.allocTensor(&.{ V, K / 64 }, .float16);
            const mask = try arena.allocTensor(&.{1}, .uint8);
            const v1 = try arena.allocTensor(&.{ M, NTG_Q4 }, .float32);
            const qidx1 = try arena.allocTensor(&.{ M, NTG_Q4 }, .int32);
            const v2 = try arena.allocTensor(&.{ M, NTG_Q4 }, .float32);
            const qidx2 = try arena.allocTensor(&.{ M, NTG_Q4 }, .int32);
            fillBf16(x.hostSlice(u16).?, 0x7401, 0.5);
            @memset(wq.hostSlice(u8).?, 0x5A);
            @memset(ws.hostSlice(u16).?, 0x2C00); // ~0.0625 f16
            mask.hostSlice(u8).?[0] = 0;

            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1S10P{ .m = M, .vocab = V, .k = K, .n_tot = V, .num_tgs = NTG_Q4, .has_mask = 0, .sc = 0, .isc = 0 };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.wq, 1);
                    try enc.setTensorReadOnly(self.ws, 2);
                    try enc.setTensorReadOnly(self.mk, 3);
                    try enc.setTensor(self.ov, 4);
                    try enc.setTensor(self.oi, 5);
                    try enc.setValue(V1S10P, &p, 6);
                    try enc.dispatchThreadgroups(.{ NTG_Q4, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.lm_head_argmax.encodeLmHeadQ4G64BlockArgmax(self.c.dev, &self.c.pipelines, &enc, .{
                        .x_rot = self.x, .wq_q4 = self.wq, .ws_q4 = self.ws, .mask = self.mk, .out_v = self.ov, .out_i = self.oi, .vocab = V,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_int8 lm_head_q4_g64_argmax (M=16, V=16384)", A{ .c = &ctx, .pso = pso_s10, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v1, .oi = qidx1 }, B{ .c = &ctx, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v2, .oi = qidx2 }, &err_count)) |res| {
                const bad = diffF32(v1.hostSlice(f32).?, v2.hostSlice(f32).?) + diffI32(qidx1.hostSlice(i32).?, qidx2.hostSlice(i32).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 lm_head_q4_g64_argmax (M=16, V=16384)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
    }

    // C4) MoE Routers MODE 27 (M=1,4,8,12,16 bf16 + M=16 f32), MODE 35 (M=512), PairTiles MODE 28,
    //     DET_I32=2 Finalize (M=32, 512), AND Served DET_I32=5 HashBuild + Finalize (M=32, 512)
    {
        const V1Mode35P = extern struct { m: u32 };
        const V1DetP = extern struct { m: u32, k: u32 };
        const pso_m27_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode27_router_decode_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m27_f32 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode27_router_decode_f32", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m35 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode35_router_prefill_i8_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m28 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode28_pair_tiles", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_dp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det_i32_finalize_plain", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
        const pso_ds = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det_i32_finalize_shared", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
        const pso_d5b = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det5_hash_build", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
        const pso_d5p = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det5_finalize_plain", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
        const pso_d5s = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_det5_finalize_shared", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });

        const K: u32 = 2048;
        const E: u32 = 256;
        const TOPK: u32 = 8;

        for ([_]u32{ 1, 4, 8, 12, 16 }) |M| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            const wr = try arena.allocTensor(&.{ K, E }, .bfloat16);
            const wsg = try arena.allocTensor(&.{K}, .bfloat16);
            const ridx1 = try arena.allocTensor(&.{@intCast(M * TOPK)}, .uint32);
            const s1 = try arena.allocTensor(&.{@intCast(M * TOPK)}, .bfloat16);
            const g1 = try arena.allocTensor(&.{@intCast(M)}, .bfloat16);
            const ridx2 = try arena.allocTensor(&.{@intCast(M * TOPK)}, .uint32);
            const s2 = try arena.allocTensor(&.{@intCast(M * TOPK)}, .bfloat16);
            const g2 = try arena.allocTensor(&.{@intCast(M)}, .bfloat16);
            fillBf16(x.hostSlice(u16).?, 0x8100 + M, 0.5);
            fillBf16(wr.hostSlice(u16).?, 0x8200 + M, 0.3);
            fillBf16(wsg.hostSlice(u16).?, 0x8300 + M, 0.4);

            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wr: qs.Tensor, wsg: qs.Tensor, i: qs.Tensor, s: qs.Tensor, g: qs.Tensor, m: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.wr, 1);
                    try enc.setTensorReadOnly(self.wsg, 2);
                    try enc.setTensor(self.i, 3);
                    try enc.setTensor(self.s, 4);
                    try enc.setTensor(self.g, 5);
                    try enc.dispatchThreadgroups(.{ 1, self.m, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, x: qs.Tensor, wr: qs.Tensor, wsg: qs.Tensor, i: qs.Tensor, s: qs.Tensor, g: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.moe_router.encodeMoeRouterDecode(self.c.dev, &self.c.pipelines, &enc, .{
                        .x_in = self.x, .w_r = self.wr, .w_sg = self.wsg, .inds = self.i, .scores = self.s, .sg_logit = self.g, .topk = TOPK,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "nax_int8 moe_router_decode_bf16 (M={d}, E=256)", .{M});
            if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_m27_bf, .x = x, .wr = wr, .wsg = wsg, .i = ridx1, .s = s1, .g = g1, .m = M }, B{ .c = &ctx, .x = x, .wr = wr, .wsg = wsg, .i = ridx2, .s = s2, .g = g2 }, &err_count)) |res| {
                const bad = diffU32(ridx1.hostSlice(u32).?, ridx2.hostSlice(u32).?) + diffU16(s1.hostSlice(u16).?, s2.hostSlice(u16).?) + diffU16(g1.hostSlice(u16).?, g2.hostSlice(u16).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }

            if (M == 16) {
                const sf1 = try arena.allocTensor(&.{16 * TOPK}, .float32);
                const gf1 = try arena.allocTensor(&.{16}, .float32);
                const sf2 = try arena.allocTensor(&.{16 * TOPK}, .float32);
                const gf2 = try arena.allocTensor(&.{16}, .float32);
                if (runPairedOrLog("nax_int8 moe_router_decode_f32 (M=16, E=256)", A{ .c = &ctx, .pso = pso_m27_f32, .x = x, .wr = wr, .wsg = wsg, .i = ridx1, .s = sf1, .g = gf1, .m = M }, B{ .c = &ctx, .x = x, .wr = wr, .wsg = wsg, .i = ridx2, .s = sf2, .g = gf2 }, &err_count)) |rf| {
                    const b2 = diffU32(ridx1.hostSlice(u32).?, ridx2.hostSlice(u32).?) + diffF32(sf1.hostSlice(f32).?, sf2.hostSlice(f32).?) + diffF32(gf1.hostSlice(f32).?, gf2.hostSlice(f32).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_router_decode_f32 (M=16, E=256)", .v1_us = rf.arm_a_us, .v2_us = rf.arm_b_us, .ratio = rf.ratio, .mismatches = b2, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }
        }

        // MODE 35 Prefill INT8 router (M=512, K=2048, E=256)
        {
            try arena.reset();
            const M: u32 = 512;
            const NB: u32 = K / 256;
            const xq = try arena.allocTensor(&.{ M, K }, .int8);
            const xs = try arena.allocTensor(&.{ NB, M }, .float32);
            const wq = try arena.allocTensor(&.{ E, K }, .int8);
            const ws = try arena.allocTensor(&.{ NB, E }, .float32);
            const wsg = try arena.allocTensor(&.{K}, .float32);
            const p_idx1 = try arena.allocTensor(&.{M * TOPK}, .uint32);
            const s1 = try arena.allocTensor(&.{M * TOPK}, .bfloat16);
            const g1 = try arena.allocTensor(&.{M}, .bfloat16);
            const p_idx2 = try arena.allocTensor(&.{M * TOPK}, .uint32);
            const s2 = try arena.allocTensor(&.{M * TOPK}, .bfloat16);
            const g2 = try arena.allocTensor(&.{M}, .bfloat16);
            fillI8(xq.hostSlice(i8).?, 0x8401);
            fillPosF32(xs.hostSlice(f32).?, 0x8402, 0.01, 0.03);
            fillI8(wq.hostSlice(i8).?, 0x8403);
            fillPosF32(ws.hostSlice(f32).?, 0x8404, 0.01, 0.03);
            fillF32(wsg.hostSlice(f32).?, 0x8405, 0.4);
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, wsg: qs.Tensor, i: qs.Tensor, s: qs.Tensor, g: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1Mode35P{ .m = M };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.xq, 0);
                    try enc.setTensorReadOnly(self.xs, 1);
                    try enc.setTensorReadOnly(self.wq, 2);
                    try enc.setTensorReadOnly(self.ws, 3);
                    try enc.setTensorReadOnly(self.wsg, 4);
                    try enc.setTensor(self.i, 5);
                    try enc.setTensor(self.s, 6);
                    try enc.setTensor(self.g, 7);
                    try enc.setValue(V1Mode35P, &p, 8);
                    try enc.dispatchThreadgroups(.{ ceilDiv(M, 32), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, wsg: qs.Tensor, i: qs.Tensor, s: qs.Tensor, g: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.moe_router.encodeMoeRouterPrefillI8(self.c.dev, &self.c.pipelines, &enc, .{
                        .xq = self.xq, .xs = self.xs, .wr_q = self.wq, .wr_s = self.ws, .wsg_rot = self.wsg, .inds = self.i, .scores = self.s, .sg_logit = self.g, .topk = TOPK,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_int8 moe_router_prefill_i8 (M=512, E=256)", A{ .c = &ctx, .pso = pso_m35, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .wsg = wsg, .i = p_idx1, .s = s1, .g = g1 }, B{ .c = &ctx, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .wsg = wsg, .i = p_idx2, .s = s2, .g = g2 }, &err_count)) |res| {
                const bad = diffU32(p_idx1.hostSlice(u32).?, p_idx2.hostSlice(u32).?) + diffU16(s1.hostSlice(u16).?, s2.hostSlice(u16).?) + diffU16(g1.hostSlice(u16).?, g2.hostSlice(u16).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_router_prefill_i8 (M=512, E=256)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // MODE 28 PairTiles (tc=4096)
        {
            try arena.reset();
            const TC: u32 = 4096;
            const tiles = try arena.allocTensor(&.{ TC, 4 }, .uint32);
            const tc_t = try arena.allocTensor(&.{1}, .uint32);
            const pt1 = try arena.allocTensor(&.{ TC, 4 }, .uint32);
            const pc1 = try arena.allocTensor(&.{1}, .uint32);
            const pt2 = try arena.allocTensor(&.{ TC, 4 }, .uint32);
            const pc2 = try arena.allocTensor(&.{1}, .uint32);
            tc_t.hostSlice(u32).?[0] = TC;
            const ts = tiles.hostSlice(u32).?;
            for (0..TC) |idx| {
                ts[idx * 4 + 0] = @intCast(idx * 64);
                ts[idx * 4 + 1] = @intCast(idx / 3);
                ts[idx * 4 + 2] = 64;
                ts[idx * 4 + 3] = 0;
            }
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, t: qs.Tensor, tc: qs.Tensor, pt: qs.Tensor, pc: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.t, 0);
                    try enc.setTensorReadOnly(self.tc, 1);
                    try enc.setTensor(self.pt, 2);
                    try enc.setTensor(self.pc, 3);
                    try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, t: qs.Tensor, tc: qs.Tensor, pt: qs.Tensor, pc: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.moe_router.encodeMoePairTiles(self.c.dev, &self.c.pipelines, &enc, .{ .tiles = self.t, .tcount = self.tc, .ptiles = self.pt, .ptcount = self.pc });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_int8 moe_pair_tiles (MODE 28, tc=4096)", A{ .c = &ctx, .pso = pso_m28, .t = tiles, .tc = tc_t, .pt = pt1, .pc = pc1 }, B{ .c = &ctx, .t = tiles, .tc = tc_t, .pt = pt2, .pc = pc2 }, &err_count)) |res| {
                const cnt = pc1.hostSlice(u32).?[0];
                const bad = @as(usize, if (cnt != pc2.hostSlice(u32).?[0]) 1 else 0) + diffU32(pt1.hostSlice(u32).?[0 .. cnt * 4], pt2.hostSlice(u32).?[0 .. cnt * 4]);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_pair_tiles (MODE 28, tc=4096)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // DET_I32=2 Finalize plain & shared (M=32 & M=512, K=2048)
        for ([_]u32{ 32, 512 }) |M| {
            try arena.reset();
            const RW: u32 = (M + 31) / 32;
            const ya = try arena.allocTensor(&.{ @intCast(M), K }, .int32);
            const yh = try arena.allocTensor(&.{ @intCast(M), K }, .int32);
            const yo = try arena.allocTensor(&.{1}, .uint32);
            const yr = try arena.allocTensor(&.{@intCast(RW)}, .uint32);
            const sh = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            const gt = try arena.allocTensor(&.{@intCast(M)}, .bfloat16);
            const y1 = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ @intCast(M), K }, .bfloat16);
            @memset(ya.hostSlice(i32).?, 123456);
            @memset(yh.hostSlice(i32).?, 0);
            yo.hostSlice(u32).?[0] = 0;
            @memset(yr.hostSlice(u32).?, 0);
            fillBf16(sh.hostSlice(u16).?, 0x8500 + M, 1.0);
            fillBf16(gt.hostSlice(u16).?, 0x8600 + M, 1.5);

            // Plain
            {
                const A = struct {
                    c: *qs.Context, pso: qs.Pipeline, ya: qs.Tensor, yh: qs.Tensor, yo: qs.Tensor, yr: qs.Tensor, y: qs.Tensor, m: u32,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1DetP{ .m = self.m, .k = K };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.ya, 0);
                        try enc.setTensorReadOnly(self.yh, 1);
                        try enc.setTensorReadOnly(self.yo, 2);
                        try enc.setTensorReadOnly(self.yr, 3);
                        try enc.setTensor(self.y, 4);
                        try enc.setValue(V1DetP, &p, 5);
                        try enc.dispatchThreadgroups(.{ ceilDiv(K / 8, 32), self.m, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const B = struct {
                    c: *qs.Context, ya: qs.Tensor, yh: qs.Tensor, yo: qs.Tensor, yr: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(self.c.dev, &self.c.pipelines, &enc, .{
                            .y_acc = self.ya, .y_hi = self.yh, .y_ovf = self.yo, .y_row_ovf = self.yr, .y_out = self.y,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const label = try std.fmt.allocPrint(label_alloc, "nax_int8 moe_det_i32_finalize_plain (M={d}, K=2048)", .{M});
                if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_dp, .ya = ya, .yh = yh, .yo = yo, .yr = yr, .y = y1, .m = M }, B{ .c = &ctx, .ya = ya, .yh = yh, .yo = yo, .yr = yr, .y = y2 }, &err_count)) |res| {
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }

            // Shared
            {
                const A = struct {
                    c: *qs.Context, pso: qs.Pipeline, ya: qs.Tensor, yh: qs.Tensor, yo: qs.Tensor, yr: qs.Tensor, sh: qs.Tensor, gt: qs.Tensor, y: qs.Tensor, m: u32,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1DetP{ .m = self.m, .k = K };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.ya, 0);
                        try enc.setTensorReadOnly(self.yh, 1);
                        try enc.setTensorReadOnly(self.yo, 2);
                        try enc.setTensorReadOnly(self.yr, 3);
                        try enc.setTensorReadOnly(self.sh, 4);
                        try enc.setTensorReadOnly(self.gt, 5);
                        try enc.setTensor(self.y, 6);
                        try enc.setValue(V1DetP, &p, 7);
                        try enc.dispatchThreadgroups(.{ ceilDiv(K / 8, 32), self.m, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const B = struct {
                    c: *qs.Context, ya: qs.Tensor, yh: qs.Tensor, yo: qs.Tensor, yr: qs.Tensor, sh: qs.Tensor, gt: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.moe_det_i32.encodeDetI32FinalizeShared(self.c.dev, &self.c.pipelines, &enc, .{
                            .y_acc = self.ya, .y_hi = self.yh, .y_ovf = self.yo, .y_row_ovf = self.yr, .shared = self.sh, .gate = self.gt, .y_out = self.y,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const label = try std.fmt.allocPrint(label_alloc, "nax_int8 moe_det_i32_finalize_shared (M={d}, K=2048)", .{M});
                if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_ds, .ya = ya, .yh = yh, .yo = yo, .yr = yr, .sh = sh, .gt = gt, .y = y1, .m = M }, B{ .c = &ctx, .ya = ya, .yh = yh, .yo = yo, .yr = yr, .sh = sh, .gt = gt, .y = y2 }, &err_count)) |res| {
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }
        }

        // Served DET_I32=5 HashBuild (MODE 46) + Finalize plain & shared (M=512, K=2048)
        {
            try arena.reset();
            const M: u32 = 512;
            const LOG_CAP = int8.moe_det_i32.DET5_LOG_CAP;
            const HT_SZ = int8.moe_det_i32.DET5_HT_SIZE;
            const BL_W = int8.moe_det_i32.DET5_BLOOM_WORDS;
            const ya = try arena.allocTensor(&.{ M, K }, .int32);
            const sh = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const gt = try arena.allocTensor(&.{M}, .bfloat16);
            const oi = try arena.allocTensor(&.{LOG_CAP}, .uint32);
            const ov = try arena.allocTensor(&.{LOG_CAP}, .int32);
            const oc = try arena.allocTensor(&.{1}, .uint32);
            const hk1 = try arena.allocTensor(&.{HT_SZ}, .uint32);
            const hv1 = try arena.allocTensor(&.{HT_SZ}, .int32);
            const bl1 = try arena.allocTensor(&.{BL_W}, .uint32);
            const st1 = try arena.allocTensor(&.{1}, .uint32);
            const hk2 = try arena.allocTensor(&.{HT_SZ}, .uint32);
            const hv2 = try arena.allocTensor(&.{HT_SZ}, .int32);
            const bl2 = try arena.allocTensor(&.{BL_W}, .uint32);
            const st2 = try arena.allocTensor(&.{1}, .uint32);
            const y1 = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ M, K }, .bfloat16);
            @memset(ya.hostSlice(i32).?, 123456);
            fillBf16(sh.hostSlice(u16).?, 0x8701, 1.0);
            fillBf16(gt.hostSlice(u16).?, 0x8702, 1.5);
            oc.hostSlice(u32).?[0] = 4096;
            for (0..4096) |idx| {
                oi.hostSlice(u32).?[idx] = @intCast(idx * 61);
                ov.hostSlice(i32).?[idx] = 2;
            }
            @memset(hk1.hostSlice(u32).?, 0);
            @memset(hv1.hostSlice(i32).?, 0);
            @memset(bl1.hostSlice(u32).?, 0);
            st1.hostSlice(u32).?[0] = 0;
            @memset(hk2.hostSlice(u32).?, 0);
            @memset(hv2.hostSlice(i32).?, 0);
            @memset(bl2.hostSlice(u32).?, 0);
            st2.hostSlice(u32).?[0] = 0;

            const AB = struct {
                c: *qs.Context, pso: qs.Pipeline, oi: qs.Tensor, ov: qs.Tensor, oc: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, bl: qs.Tensor, st: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.oi, 0);
                    try enc.setTensorReadOnly(self.ov, 1);
                    try enc.setTensorReadOnly(self.oc, 2);
                    try enc.setTensor(self.hk, 3);
                    try enc.setTensor(self.hv, 4);
                    try enc.setTensor(self.bl, 5);
                    try enc.setTensor(self.st, 6);
                    try enc.dispatchThreadgroups(.{ LOG_CAP / 256, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const BB = struct {
                c: *qs.Context, oi: qs.Tensor, ov: qs.Tensor, oc: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, bl: qs.Tensor, st: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.moe_det_i32.encodeDet5HashBuild(self.c.dev, &self.c.pipelines, &enc, .{ .ovf_idx = self.oi, .ovf_val = self.ov, .ovf_cnt = self.oc, .ht_key = self.hk, .ht_val = self.hv, .ovf_bloom = self.bl, .ht_stat = self.st });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("nax_int8 moe_det5_hash_build (cnt=4096)", AB{ .c = &ctx, .pso = pso_d5b, .oi = oi, .ov = ov, .oc = oc, .hk = hk1, .hv = hv1, .bl = bl1, .st = st1 }, BB{ .c = &ctx, .oi = oi, .ov = ov, .oc = oc, .hk = hk2, .hv = hv2, .bl = bl2, .st = st2 }, &err_count)) |rb| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_det5_hash_build (cnt=4096)", .v1_us = rb.arm_a_us, .v2_us = rb.arm_b_us, .ratio = rb.ratio, .mismatches = diffU32(bl1.hostSlice(u32).?, bl2.hostSlice(u32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }

            // Finalize plain
            {
                const AP = struct {
                    c: *qs.Context, pso: qs.Pipeline, ya: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, bl: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1DetP{ .m = M, .k = K };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.ya, 0);
                        try enc.setTensorReadOnly(self.hk, 1);
                        try enc.setTensorReadOnly(self.hv, 2);
                        try enc.setTensorReadOnly(self.bl, 3);
                        try enc.setTensorReadOnly(self.st, 4);
                        try enc.setTensor(self.y, 5);
                        try enc.setValue(V1DetP, &p, 6);
                        try enc.dispatchThreadgroups(.{ ceilDiv(K / 8, 32), M, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BP = struct {
                    c: *qs.Context, ya: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, bl: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.moe_det_i32.encodeDet5FinalizePlain(self.c.dev, &self.c.pipelines, &enc, .{ .y_acc = self.ya, .ht_key = self.hk, .ht_val = self.hv, .ovf_bloom = self.bl, .ht_stat = self.st, .y_out = self.y });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                if (runPairedOrLog("nax_int8 moe_det5_finalize_plain (M=512, K=2048)", AP{ .c = &ctx, .pso = pso_d5p, .ya = ya, .hk = hk1, .hv = hv1, .bl = bl1, .st = st1, .y = y1 }, BP{ .c = &ctx, .ya = ya, .hk = hk2, .hv = hv2, .bl = bl2, .st = st2, .y = y2 }, &err_count)) |rp| {
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_det5_finalize_plain (M=512, K=2048)", .v1_us = rp.arm_a_us, .v2_us = rp.arm_b_us, .ratio = rp.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }

            // Finalize shared
            {
                const AS = struct {
                    c: *qs.Context, pso: qs.Pipeline, ya: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, bl: qs.Tensor, st: qs.Tensor, sh: qs.Tensor, gt: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1DetP{ .m = M, .k = K };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.ya, 0);
                        try enc.setTensorReadOnly(self.hk, 1);
                        try enc.setTensorReadOnly(self.hv, 2);
                        try enc.setTensorReadOnly(self.bl, 3);
                        try enc.setTensorReadOnly(self.st, 4);
                        try enc.setTensorReadOnly(self.sh, 5);
                        try enc.setTensorReadOnly(self.gt, 6);
                        try enc.setTensor(self.y, 7);
                        try enc.setValue(V1DetP, &p, 8);
                        try enc.dispatchThreadgroups(.{ ceilDiv(K / 8, 32), M, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BS = struct {
                    c: *qs.Context, ya: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, bl: qs.Tensor, st: qs.Tensor, sh: qs.Tensor, gt: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.moe_det_i32.encodeDet5FinalizeShared(self.c.dev, &self.c.pipelines, &enc, .{ .y_acc = self.ya, .ht_key = self.hk, .ht_val = self.hv, .ovf_bloom = self.bl, .ht_stat = self.st, .shared = self.sh, .gate = self.gt, .y_out = self.y });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                if (runPairedOrLog("nax_int8 moe_det5_finalize_shared (M=512, K=2048)", AS{ .c = &ctx, .pso = pso_d5s, .ya = ya, .hk = hk1, .hv = hv1, .bl = bl1, .st = st1, .sh = sh, .gt = gt, .y = y1 }, BS{ .c = &ctx, .ya = ya, .hk = hk2, .hv = hv2, .bl = bl2, .st = st2, .sh = sh, .gt = gt, .y = y2 }, &err_count)) |rs| {
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_det5_finalize_shared (M=512, K=2048)", .v1_us = rs.arm_a_us, .v2_us = rs.arm_b_us, .ratio = rs.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // D. qwen4 Fwht256BlockCore epilogues (EPI-01, EPI=1/3/4/9, h256_rot) + GdnChunk + QSA K43
    // ------------------------------------------------------------------------
    {
        const V1E1P = extern struct { hv: u32, m: u32, z_s: u32, z_o: u32, eps_bits: u32 };
        const V1E4P = extern struct { h: u32, m: u32, q_s: u32 };
        const V1E9P = extern struct { m: u32, norm_d: u32, row_d: u32, eps_bits: u32 };
        const V1H2P = extern struct { m: u32, k: u32 };
        const V1K43P = extern struct { max_rows: u32 };
        const pso_e01_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi01_attn_gate_mul_rot_bf16", .msl_source = V1_MOE19_EPI01_SRC, .math_mode = .mlx_safe });
        const pso_e1_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi1_gdn_norm_gate_rot_bf16", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e3 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi3_gdn_norm_gate_quant", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi4_attn_gate_mul_quant", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_e9_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_epi9_rms_norm_rot_bf16", .msl_source = V1_EPI_1_3_4_9_SRC, .math_mode = .mlx_safe });
        const pso_h2_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step1_h256_rot_bf16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_k43 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_k43_score_decode_pooled", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });

        // EPI=1 GDN norm-gate-rot (M=16, HV=32) & EPI=3 GDN norm-gate-quant (M=512, HV=32)
        {
            try arena.reset();
            const M: u32 = 16;
            const HV: u32 = 32;
            const D: u32 = HV * 128;
            const y_g = try arena.allocTensor(&.{ M, HV, 128 }, .bfloat16);
            const z_g = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const nw = try arena.allocTensor(&.{128}, .bfloat16);
            const o1 = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const o2 = try arena.allocTensor(&.{ M, D }, .bfloat16);
            fillBf16(y_g.hostSlice(u16).?, 0x9101, 0.8);
            fillBf16(z_g.hostSlice(u16).?, 0x9102, 0.8);
            fillBf16(nw.hostSlice(u16).?, 0x9103, 1.0);
            const eps: f32 = 1e-6;

            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, y: qs.Tensor, z: qs.Tensor, nw: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1E1P{ .hv = HV, .m = M, .z_s = D, .z_o = 0, .eps_bits = @bitCast(eps) };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.y, 0);
                    try enc.setTensorReadOnly(self.z, 1);
                    try enc.setTensorReadOnly(self.nw, 2);
                    try enc.setTensor(self.o, 3);
                    try enc.setValue(V1E1P, &p, 4);
                    try enc.dispatchThreadgroups(.{ D / 256, M, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, y: qs.Tensor, z: qs.Tensor, nw: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeGdnNormGateRot(self.c.dev, &self.c.pipelines, &enc, .{
                        .y_in = self.y, .z_buf = self.z, .norm_w = self.nw, .x_rot_out = self.o, .z_off = 0, .eps = eps,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("qwen4 epi1_gdn_norm_gate_rot_bf16 (M=16, HV=32)", A{ .c = &ctx, .pso = pso_e1_bf, .y = y_g, .z = z_g, .nw = nw, .o = o1 }, B{ .c = &ctx, .y = y_g, .z = z_g, .nw = nw, .o = o2 }, &err_count)) |r1| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 epi1_gdn_norm_gate_rot_bf16 (M=16, HV=32)", .v1_us = r1.arm_a_us, .v2_us = r1.arm_b_us, .ratio = r1.ratio, .mismatches = diffU16(o1.hostSlice(u16).?, o2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }

            // EPI=3 GDN norm-gate-quant (M=512, HV=32)
            try arena.reset();
            const M3: u32 = 512;
            const y3 = try arena.allocTensor(&.{ M3, HV, 128 }, .bfloat16);
            const z3 = try arena.allocTensor(&.{ M3, D }, .bfloat16);
            const nw3 = try arena.allocTensor(&.{128}, .bfloat16);
            const q1 = try arena.allocTensor(&.{ M3, D }, .int8);
            const s1 = try arena.allocTensor(&.{ D / 256, M3 }, .float32);
            const q2 = try arena.allocTensor(&.{ M3, D }, .int8);
            const s2 = try arena.allocTensor(&.{ D / 256, M3 }, .float32);
            fillBf16(y3.hostSlice(u16).?, 0x9111, 0.8);
            fillBf16(z3.hostSlice(u16).?, 0x9112, 0.8);
            fillBf16(nw3.hostSlice(u16).?, 0x9113, 1.0);
            const A3 = struct {
                c: *qs.Context, pso: qs.Pipeline, y: qs.Tensor, z: qs.Tensor, nw: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1E1P{ .hv = HV, .m = M3, .z_s = D, .z_o = 0, .eps_bits = @bitCast(eps) };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.y, 0);
                    try enc.setTensorReadOnly(self.z, 1);
                    try enc.setTensorReadOnly(self.nw, 2);
                    try enc.setTensor(self.qo, 3);
                    try enc.setTensor(self.so, 4);
                    try enc.setValue(V1E1P, &p, 5);
                    try enc.dispatchThreadgroups(.{ D / 256, M3, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B3 = struct {
                c: *qs.Context, y: qs.Tensor, z: qs.Tensor, nw: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeGdnNormGateQuant(self.c.dev, &self.c.pipelines, &enc, .{
                        .y_in = self.y, .z_buf = self.z, .norm_w = self.nw, .q_out = self.qo, .s_out = self.so, .z_off = 0, .eps = eps,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("qwen4 epi3_gdn_norm_gate_quant (M=512, HV=32)", A3{ .c = &ctx, .pso = pso_e3, .y = y3, .z = z3, .nw = nw3, .qo = q1, .so = s1 }, B3{ .c = &ctx, .y = y3, .z = z3, .nw = nw3, .qo = q2, .so = s2 }, &err_count)) |r3| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 epi3_gdn_norm_gate_quant (M=512, HV=32)", .v1_us = r3.arm_a_us, .v2_us = r3.arm_b_us, .ratio = r3.ratio, .mismatches = diffI8(q1.hostSlice(i8).?, q2.hostSlice(i8).?) + diffF32(s1.hostSlice(f32).?, s2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // EPI-01 attn_gate_mul_rot_bf16 (M=16, H=16) & EPI=4 strided_attn_gate_quant (M=512, H=16)
        {
            try arena.reset();
            const M: u32 = 16;
            const H: u32 = 16;
            const QS: u32 = H * 512;
            const attn_t = try arena.allocTensor(&.{ H, M, 256 }, .bfloat16);
            const qgate = try arena.allocTensor(&.{ M, QS }, .bfloat16);
            const o1 = try arena.allocTensor(&.{ M, H * 256 }, .bfloat16);
            const o2 = try arena.allocTensor(&.{ M, H * 256 }, .bfloat16);
            fillBf16(attn_t.hostSlice(u16).?, 0x9201, 0.8);
            fillBf16(qgate.hostSlice(u16).?, 0x9202, 0.8);
            const A = struct {
                c: *qs.Context, pso: qs.Pipeline, a: qs.Tensor, qg: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1E4P{ .h = H, .m = M, .q_s = QS };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.a, 0);
                    try enc.setTensorReadOnly(self.qg, 1);
                    try enc.setTensor(self.o, 2);
                    try enc.setValue(V1E4P, &p, 3);
                    try enc.dispatchThreadgroups(.{ H, M, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B = struct {
                c: *qs.Context, a: qs.Tensor, qg: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeAttnGateMulRot(self.c.dev, &self.c.pipelines, &enc, .{
                        .attn_out = self.a, .q_proj = self.qg, .x_rot_out = self.o,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("qwen4 epi01_attn_gate_mul_rot_bf16 (M=16, H=16)", A{ .c = &ctx, .pso = pso_e01_bf, .a = attn_t, .qg = qgate, .o = o1 }, B{ .c = &ctx, .a = attn_t, .qg = qgate, .o = o2 }, &err_count)) |r01| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 epi01_attn_gate_mul_rot_bf16 (M=16, H=16)", .v1_us = r01.arm_a_us, .v2_us = r01.arm_b_us, .ratio = r01.ratio, .mismatches = diffU16(o1.hostSlice(u16).?, o2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }

            // EPI=4 (M=512, H=16)
            try arena.reset();
            const M4: u32 = 512;
            const a4 = try arena.allocTensor(&.{ H, M4, 256 }, .bfloat16);
            const qg4 = try arena.allocTensor(&.{ M4, QS }, .bfloat16);
            const q1 = try arena.allocTensor(&.{ M4, H * 256 }, .int8);
            const s1 = try arena.allocTensor(&.{ H, M4 }, .float32);
            const q2 = try arena.allocTensor(&.{ M4, H * 256 }, .int8);
            const s2 = try arena.allocTensor(&.{ H, M4 }, .float32);
            fillBf16(a4.hostSlice(u16).?, 0x9211, 0.8);
            fillBf16(qg4.hostSlice(u16).?, 0x9212, 0.8);
            const A4 = struct {
                c: *qs.Context, pso: qs.Pipeline, a: qs.Tensor, qg: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1E4P{ .h = H, .m = M4, .q_s = QS };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.a, 0);
                    try enc.setTensorReadOnly(self.qg, 1);
                    try enc.setTensor(self.qo, 2);
                    try enc.setTensor(self.so, 3);
                    try enc.setValue(V1E4P, &p, 4);
                    try enc.dispatchThreadgroups(.{ H, M4, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B4 = struct {
                c: *qs.Context, a: qs.Tensor, qg: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeStridedAttnGateQuant(self.c.dev, &self.c.pipelines, &enc, .{
                        .attn_out = self.a, .q_proj = self.qg, .q_out = self.qo, .s_out = self.so,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("qwen4 epi4_strided_attn_gate_quant (M=512, H=16)", A4{ .c = &ctx, .pso = pso_e4, .a = a4, .qg = qg4, .qo = q1, .so = s1 }, B4{ .c = &ctx, .a = a4, .qg = qg4, .qo = q2, .so = s2 }, &err_count)) |r4| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 epi4_strided_attn_gate_quant (M=512, H=16)", .v1_us = r4.arm_a_us, .v2_us = r4.arm_b_us, .ratio = r4.ratio, .mismatches = diffI8(q1.hostSlice(i8).?, q2.hostSlice(i8).?) + diffF32(s1.hostSlice(f32).?, s2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // EPI=9 rms_norm_rot_bf16 (M=16, D=2048) & h256_rot_bf16 (M=16, K=2048)
        {
            try arena.reset();
            const M: u32 = 16;
            const D: u32 = 2048;
            const eps: f32 = 1e-6;
            const x = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const nw = try arena.allocTensor(&.{D}, .bfloat16);
            const o1 = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const o2 = try arena.allocTensor(&.{ M, D }, .bfloat16);
            fillBf16(x.hostSlice(u16).?, 0x9301, 0.8);
            fillBf16(nw.hostSlice(u16).?, 0x9302, 1.0);
            const A9 = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, nw: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1E9P{ .m = M, .norm_d = D, .row_d = D, .eps_bits = @bitCast(eps) };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensorReadOnly(self.nw, 1);
                    try enc.setTensor(self.o, 2);
                    try enc.setValue(V1E9P, &p, 3);
                    try enc.dispatchThreadgroups(.{ 1, M, 1 }, .{ (D / 256) * 32, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const B9 = struct {
                c: *qs.Context, x: qs.Tensor, nw: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeRmsNormRot(self.c.dev, &self.c.pipelines, &enc, .{ .x_in = self.x, .norm_w = self.nw, .x_rot_out = self.o, .row_dim = D, .eps = eps });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("qwen4 epi9_rms_norm_rot_bf16 (M=16, D=2048)", A9{ .c = &ctx, .pso = pso_e9_bf, .x = x, .nw = nw, .o = o1 }, B9{ .c = &ctx, .x = x, .nw = nw, .o = o2 }, &err_count)) |r9| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 epi9_rms_norm_rot_bf16 (M=16, D=2048)", .v1_us = r9.arm_a_us, .v2_us = r9.arm_b_us, .ratio = r9.ratio, .mismatches = diffU16(o1.hostSlice(u16).?, o2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }

            const AH = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1H2P{ .m = M, .k = D };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.x, 0);
                    try enc.setTensor(self.o, 1);
                    try enc.setValue(V1H2P, &p, 2);
                    try enc.dispatchThreadgroups(.{ ceilDiv(D / 256, 4), M, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const BH = struct {
                c: *qs.Context, x: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeH256Rot(self.c.dev, &self.c.pipelines, &enc, .{ .x_in = self.x, .x_rot_out = self.o });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog("qwen4 h256_rot_bf16 (M=16, K=2048)", AH{ .c = &ctx, .pso = pso_h2_bf, .x = x, .o = o1 }, BH{ .c = &ctx, .x = x, .o = o2 }, &err_count)) |rh| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 h256_rot_bf16 (M=16, K=2048)", .v1_us = rh.arm_a_us, .v2_us = rh.arm_b_us, .ratio = rh.ratio, .mismatches = diffU16(o1.hostSlice(u16).?, o2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // QSA K43 Pooled Decode Scorer (B=8, W=4, NB=512)
        {
            try arena.reset();
            const B_L: u32 = 8;
            const W_MAX: u32 = 4;
            const M_TOT: u32 = B_L * W_MAX;
            const POOL_CAP: u32 = 8;
            const NB_CAP: u32 = 520;
            const TAIL_CAP: u32 = 8;
            const RATIO: u32 = 4;
            const N_HIST: u32 = 510;
            const N_EXTRA: u32 = 2;
            const NB_MAX: u32 = N_HIST + N_EXTRA;
            const N_HIST_TGS: u32 = (N_HIST + 15) / 16;

            const q_bat = try arena.allocTensor(&.{ @intCast(M_TOT), 4, 128 }, .bfloat16);
            const kraw_bat = try arena.allocTensor(&.{ @intCast(M_TOT), 128 }, .bfloat16);
            const pooled_k_pool = try arena.allocTensor(&.{ POOL_CAP, NB_CAP, 128 }, .bfloat16);
            const raw_tail_pool = try arena.allocTensor(&.{ POOL_CAP, TAIL_CAP, 128 }, .bfloat16);
            const knorm_b = try arena.allocTensor(&.{128}, .bfloat16);
            const gids_b = try arena.allocTensor(&.{@intCast(B_L * N_EXTRA * W_MAX * RATIO)}, .int32);
            const vflags_b = try arena.allocTensor(&.{@intCast(B_L * N_EXTRA * W_MAX)}, .uint8);
            const slot_rows = try arena.allocTensor(&.{@intCast(B_L)}, .int32);
            const meta_b = try arena.allocTensor(&.{@intCast(16 + B_L * 8)}, .int32);
            const dep_in = try arena.allocTensor(&.{1}, .int32);
            const o1 = try arena.allocTensor(&.{ @intCast(B_L), W_MAX, NB_MAX }, .float32);
            const o2 = try arena.allocTensor(&.{ @intCast(B_L), W_MAX, NB_MAX }, .float32);

            fillBf16(q_bat.hostSlice(u16).?, 0x4311, 0.5);
            fillBf16(kraw_bat.hostSlice(u16).?, 0x4312, 0.5);
            fillBf16(pooled_k_pool.hostSlice(u16).?, 0x4313, 0.4);
            fillBf16(raw_tail_pool.hostSlice(u16).?, 0x4314, 0.4);
            fillBf16(knorm_b.hostSlice(u16).?, 0x4315, 1.0);
            @memset(gids_b.hostSlice(i32).?, 0);
            @memset(vflags_b.hostSlice(u8).?, 1);
            dep_in.hostSlice(i32).?[0] = 0;
            for (slot_rows.hostSlice(i32).?, 0..) |*s, idx| s.* = @intCast(idx);
            const mb = meta_b.hostSlice(i32).?;
            @memset(mb, 0);
            mb[0] = @intCast(M_TOT);
            mb[1] = @intCast(B_L);
            mb[2] = W_MAX;
            mb[3] = NB_MAX;
            mb[4] = RATIO;
            mb[5] = 64;
            mb[6] = @intCast(N_HIST_TGS);
            mb[7] = @bitCast(@as(f32, 1_000_000.0));
            mb[8] = @bitCast(@as(f32, 1e-6));
            mb[9] = POOL_CAP;
            mb[10] = NB_CAP;
            mb[11] = TAIL_CAP;
            mb[12] = 1;
            for (0..B_L) |bi| {
                const base = 16 + bi * 8;
                mb[base + 0] = @intCast(bi * W_MAX);
                mb[base + 1] = W_MAX;
                mb[base + 2] = N_HIST;
                mb[base + 3] = N_EXTRA;
                mb[base + 4] = 2;
                mb[base + 5] = N_HIST * RATIO;
                mb[base + 6] = @intCast(bi * N_EXTRA * W_MAX * RATIO);
                mb[base + 7] = @intCast(bi * N_EXTRA * W_MAX);
            }

            const AK = struct {
                c: *qs.Context, pso: qs.Pipeline, q: qs.Tensor, kr: qs.Tensor, pk: qs.Tensor, rt: qs.Tensor, kn: qs.Tensor, g: qs.Tensor, vf: qs.Tensor, sr: qs.Tensor, mb: qs.Tensor, dp: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1K43P{ .max_rows = W_MAX };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.q, 0);
                    try enc.setTensorReadOnly(self.kr, 1);
                    try enc.setTensorReadOnly(self.pk, 2);
                    try enc.setTensorReadOnly(self.rt, 3);
                    try enc.setTensorReadOnly(self.kn, 4);
                    try enc.setTensorReadOnly(self.g, 5);
                    try enc.setTensorReadOnly(self.vf, 6);
                    try enc.setTensorReadOnly(self.sr, 7);
                    try enc.setTensorReadOnly(self.mb, 8);
                    try enc.setTensorReadOnly(self.dp, 9);
                    try enc.setTensor(self.o, 10);
                    try enc.setValue(V1K43P, &p, 11);
                    try enc.dispatchThreadgroups(.{ N_HIST_TGS + N_EXTRA, 1, B_L }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const BK = struct {
                c: *qs.Context, q: qs.Tensor, kr: qs.Tensor, pk: qs.Tensor, rt: qs.Tensor, kn: qs.Tensor, g: qs.Tensor, vf: qs.Tensor, sr: qs.Tensor, mb: qs.Tensor, dp: qs.Tensor, o: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try attn.qsa_pooled.encodeQsaScoreDecodePooled(self.c.dev, &self.c.pipelines, &enc, .{
                        .q_bat = self.q, .kraw_bat = self.kr, .pooled_k_pool = self.pk, .raw_tail_pool = self.rt,
                        .knorm_b = self.kn, .gids_b = self.g, .vflags_b = self.vf, .slot_rows = self.sr,
                        .meta_b = self.mb, .dep_in = self.dp, .out_bat = self.o,
                    }, .{ .n_lanes = B_L, .n_hist_tgs_max = N_HIST_TGS, .n_extra_max = N_EXTRA, .max_rows = W_MAX });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runPairedOrLog(
                "attn qsa_k43_score_decode_pooled (B=8, W=4, NB=512)",
                AK{ .c = &ctx, .pso = pso_k43, .q = q_bat, .kr = kraw_bat, .pk = pooled_k_pool, .rt = raw_tail_pool, .kn = knorm_b, .g = gids_b, .vf = vflags_b, .sr = slot_rows, .mb = meta_b, .dp = dep_in, .o = o1 },
                BK{ .c = &ctx, .q = q_bat, .kr = kraw_bat, .pk = pooled_k_pool, .rt = raw_tail_pool, .kn = knorm_b, .g = gids_b, .vf = vflags_b, .sr = slot_rows, .mb = meta_b, .dp = dep_in, .o = o2 },
                &err_count,
            )) |rk| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "attn qsa_k43_score_decode_pooled (B=8, W=4, NB=512)", .v1_us = rk.arm_a_us, .v2_us = rk.arm_b_us, .ratio = rk.ratio, .mismatches = diffF32(o1.hostSlice(f32).?, o2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
    }

    // ------------------------------------------------------------------------
    // E. HcMix Exact vs v1 Small-M NAX Read Cost (M = 4, 8, 12, 16, 32; HC=4, D=2048)
    //    Measures the exact microsecond cost of the exact non-tile-split path!
    // ------------------------------------------------------------------------
    {
        const V1Hc25P = extern struct { m_rows: u32 };
        const V1Hc24P = extern struct { sk_cnt: u32, m_rows: u32 };
        const pso_hc25 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hc_smallm_norm_down_fused", .msl_source = V1_HC_SMALLM_NAX_SRC, .math_mode = .mlx_safe });
        const pso_hc24 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hc_smallm_silu_up_mix", .msl_source = V1_HC_SMALLM_NAX_SRC, .math_mode = .mlx_safe });

        const HC: u32 = 4;
        const D: u32 = 2048;
        const K_HC: u32 = HC * D; // 8192
        const EPS: f32 = 1e-6;

        for ([_]u32{ 4, 8, 12, 16, 32 }) |M| {
            try arena.reset();
            const h_in = try arena.allocTensor(&.{ @intCast(M), HC, D }, .bfloat16);
            const norm_w = try arena.allocTensor(&.{ HC, D }, .bfloat16);
            const down_q = try arena.allocTensor(&.{ 256, K_HC }, .int8);
            const down_s = try arena.allocTensor(&.{ K_HC / 256, 256 }, .float32);
            const up_q = try arena.allocTensor(&.{ K_HC, 256 }, .int8);
            const up_s = try arena.allocTensor(&.{ 1, K_HC }, .float32);
            const inv_rms = try arena.allocTensor(&.{ @intCast(M), HC }, .float32);
            const down_part = try arena.allocTensor(&.{ HC, @intCast(M), 256 }, .float32);
            const mixed_v1 = try arena.allocTensor(&.{ @intCast(M), D }, .bfloat16);

            // v2 exact path tensors (0 row-position drift across M=1..32!)
            const br_out = try arena.allocTensor(&.{ @intCast(M), D }, .bfloat16);
            const inj_w = try arena.allocTensor(&.{ @intCast(M), HC }, .bfloat16);
            const mix_w = try arena.allocTensor(&.{ @intCast(M), HC }, .float32);
            const h_next = try arena.allocTensor(&.{ @intCast(M), HC, D }, .bfloat16);
            const mixed_v2 = try arena.allocTensor(&.{ @intCast(M), D }, .bfloat16);
            const x_q_8k = try arena.allocTensor(&.{ @intCast(M), K_HC }, .int8);
            const x_s_8k = try arena.allocTensor(&.{ K_HC / 256, @intCast(M) }, .float32);
            const down_bf = try arena.allocTensor(&.{ @intCast(M), 256 }, .bfloat16);
            const down_iq = try arena.allocTensor(&.{ @intCast(M), 256 }, .int8);
            const down_is = try arena.allocTensor(&.{ 1, @intCast(M) }, .float32);
            const up_bf = try arena.allocTensor(&.{ @intCast(M), K_HC }, .bfloat16);

            fillBf16(h_in.hostSlice(u16).?, 0xC100 + M, 0.5);
            fillBf16(norm_w.hostSlice(u16).?, 0xC200 + M, 1.0);
            fillI8(down_q.hostSlice(i8).?, 0xC300 + M);
            fillPosF32(down_s.hostSlice(f32).?, 0xC400 + M, 0.005, 0.02);
            fillI8(up_q.hostSlice(i8).?, 0xC500 + M);
            fillPosF32(up_s.hostSlice(f32).?, 0xC600 + M, 0.005, 0.02);
            fillBf16(br_out.hostSlice(u16).?, 0xC700 + M, 0.5);
            fillBf16(inj_w.hostSlice(u16).?, 0xC800 + M, 0.5);
            fillF32(mix_w.hostSlice(f32).?, 0xC900 + M, 0.5);
            fillI8(x_q_8k.hostSlice(i8).?, 0xCA00 + M);
            fillPosF32(x_s_8k.hostSlice(f32).?, 0xCB00 + M, 0.01, 0.02);
            fillI8(down_iq.hostSlice(i8).?, 0xCC00 + M);
            fillPosF32(down_is.hostSlice(f32).?, 0xCD00 + M, 0.01, 0.02);

            const ArmV1SmallMNax = struct {
                c: *qs.Context, p25: qs.Pipeline, p24: qs.Pipeline, h: qs.Tensor, nw: qs.Tensor, dq: qs.Tensor, ds: qs.Tensor, uq: qs.Tensor, us: qs.Tensor, ir: qs.Tensor, dp: qs.Tensor, mx: qs.Tensor, m: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p25 = V1Hc25P{ .m_rows = self.m };
                    enc.setPipeline(self.p25);
                    try enc.setTensorReadOnly(self.h, 0);
                    try enc.setTensorReadOnly(self.nw, 1);
                    try enc.setTensorReadOnly(self.dq, 2);
                    try enc.setTensorReadOnly(self.ds, 3);
                    try enc.setTensor(self.ir, 4);
                    try enc.setTensor(self.dp, 5);
                    try enc.setValue(V1Hc25P, &p25, 6);
                    try enc.dispatchThreadgroups(.{ 256 / 32, ceilDiv(self.m, 16), HC }, .{ 64, 1, 1 });
                    enc.memoryBarrierBuffers();
                    const p24 = V1Hc24P{ .sk_cnt = HC, .m_rows = self.m };
                    enc.setPipeline(self.p24);
                    try enc.setTensorReadOnly(self.dp, 0);
                    try enc.setTensorReadOnly(self.uq, 1);
                    try enc.setTensorReadOnly(self.us, 2);
                    try enc.setTensorReadOnly(self.h, 3);
                    try enc.setTensorReadOnly(self.nw, 4);
                    try enc.setTensorReadOnly(self.ir, 5);
                    try enc.setTensor(self.mx, 6);
                    try enc.setValue(V1Hc24P, &p24, 7);
                    try enc.dispatchThreadgroups(.{ D / 64, ceilDiv(self.m, 16), 1 }, .{ 128, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const ArmV2HcMixOnly = struct {
                c: *qs.Context, h: qs.Tensor, br: qs.Tensor, inj: qs.Tensor, mxw: qs.Tensor, nw: qs.Tensor, hn: qs.Tensor, mx: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.shared.encodeHcMix(self.c.dev, &self.c.pipelines, &enc, .{
                        .h_in = self.h, .branch_out = self.br, .inj_w = self.inj, .mix_w = self.mxw, .norm_w = self.nw, .h_next = self.hn, .mixed_out = self.mx, .eps = EPS,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const ArmV2FullExactHc = struct {
                c: *qs.Context, h: qs.Tensor, br: qs.Tensor, inj: qs.Tensor, mxw: qs.Tensor, nw: qs.Tensor, hn: qs.Tensor, mx: qs.Tensor, xq8: qs.Tensor, xs8: qs.Tensor, dq: qs.Tensor, ds: qs.Tensor, dbf: qs.Tensor, diq: qs.Tensor, dis: qs.Tensor, uq: qs.Tensor, us: qs.Tensor, ubf: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = self.xq8, .x_scales = self.xs8 }, .{ .i8_b256f = .{ .w_q = self.dq, .w_s = self.ds } }, .none, self.dbf);
                    enc.memoryBarrierBuffers();
                    _ = try qwen4.int8.encodeH256RotQuant(self.c.dev, &self.c.pipelines, &enc, .{ .x_in = self.dbf, .q_out = self.diq, .s_out = self.dis, .floor_s = 1e-20 });
                    enc.memoryBarrierBuffers();
                    _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = self.diq, .x_scales = self.dis }, .{ .i8_b256f = .{ .w_q = self.uq, .w_s = self.us } }, .none, self.ubf);
                    enc.memoryBarrierBuffers();
                    _ = try qwen4.shared.encodeHcMix(self.c.dev, &self.c.pipelines, &enc, .{
                        .h_in = self.h, .branch_out = self.br, .inj_w = self.inj, .mix_w = self.mxw, .norm_w = self.nw, .h_next = self.hn, .mixed_out = self.mx, .eps = EPS,
                    });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };

            const l1 = try std.fmt.allocPrint(label_alloc, "HC v1_smallm_nax vs v2_HcMixCore_only (M={d})", .{M});
            const l2 = try std.fmt.allocPrint(label_alloc, "HC v1_smallm_nax vs v2_full_exact_hc  (M={d})", .{M});
            if (runPairedOrLog(
                l1,
                ArmV1SmallMNax{ .c = &ctx, .p25 = pso_hc25, .p24 = pso_hc24, .h = h_in, .nw = norm_w, .dq = down_q, .ds = down_s, .uq = up_q, .us = up_s, .ir = inv_rms, .dp = down_part, .mx = mixed_v1, .m = M },
                ArmV2HcMixOnly{ .c = &ctx, .h = h_in, .br = br_out, .inj = inj_w, .mxw = mix_w, .nw = norm_w, .hn = h_next, .mx = mixed_v2 },
                &err_count,
            )) |r_mix| {
                try appendAndPrintRow(&hc_cost_rows, std.testing.allocator, .{ .name = l1, .v1_us = r_mix.arm_a_us, .v2_us = r_mix.arm_b_us, .ratio = r_mix.ratio, .mismatches = 0, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = 0.0 });
            }
            if (runPairedOrLog(
                l2,
                ArmV1SmallMNax{ .c = &ctx, .p25 = pso_hc25, .p24 = pso_hc24, .h = h_in, .nw = norm_w, .dq = down_q, .ds = down_s, .uq = up_q, .us = up_s, .ir = inv_rms, .dp = down_part, .mx = mixed_v1, .m = M },
                ArmV2FullExactHc{ .c = &ctx, .h = h_in, .br = br_out, .inj = inj_w, .mxw = mix_w, .nw = norm_w, .hn = h_next, .mx = mixed_v2, .xq8 = x_q_8k, .xs8 = x_s_8k, .dq = down_q, .ds = down_s, .dbf = down_bf, .diq = down_iq, .dis = down_is, .uq = up_q, .us = up_s, .ubf = up_bf },
                &err_count,
            )) |r_full| {
                try appendAndPrintRow(&hc_cost_rows, std.testing.allocator, .{ .name = l2, .v1_us = r_full.arm_a_us, .v2_us = r_full.arm_b_us, .ratio = r_full.ratio, .mismatches = 0, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = 0.0 });
            }
        }
    }

    // ------------------------------------------------------------------------
    // F. Standalone v2 timings for remaining hot Qwen4 graphs (no v1 standalone baseline)
    // ------------------------------------------------------------------------
    {
        // nax_int8 narrow_m16_bn64 at M=8, 16, 32 (2048x2048) + DET_I32=2 MoE scatter (i8_b256f & hint4l_g16, M=32, E=8)
        for ([_]u32{ 8, 16, 32 }) |M| {
            try arena.reset();
            const xq = try arena.allocTensor(&.{ @intCast(M), 2048 }, .int8);
            const xs = try arena.allocTensor(&.{ 8, @intCast(M) }, .float32);
            const wq = try arena.allocTensor(&.{ 2048, 2048 }, .int8);
            const ws = try arena.allocTensor(&.{ 8, 2048 }, .float32);
            const y = try arena.allocTensor(&.{ @intCast(M), 2048 }, .bfloat16);
            fillI8(xq.hostSlice(i8).?, 0xF100 + M);
            fillPosF32(xs.hostSlice(f32).?, 0xF200 + M, 0.01, 0.02);
            fillI8(wq.hostSlice(i8).?, 0xF300 + M);
            fillPosF32(ws.hostSlice(f32).?, 0xF400 + M, 0.01, 0.02);
            const Arm = struct {
                c: *qs.Context, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .narrow_m16_bn64, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .none, self.y);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "nax_int8 narrow_m16_bn64 (M={d}, 2048x2048)", .{M});
            if (runStandaloneOrLog(label, Arm{ .c = &ctx, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .y = y }, &err_count)) |us| {
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = label, .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
        }

        // MoE Stage-2 DET_I32=2 scatter (i8_b256f & hint4l_g16, M=32, E=8, N=2048, K=512)
        {
            try arena.reset();
            const E: u32 = 8;
            const M: u32 = 32;
            const N: u32 = 2048;
            const K: u32 = 512;
            const NB: u32 = K / 256;
            const TA: u32 = M * 8;
            const xq = try arena.allocTensor(&.{ M, K }, .int8);
            const xs = try arena.allocTensor(&.{ NB, M }, .float32);
            const wq = try arena.allocTensor(&.{ E * N, K }, .int8);
            const ws = try arena.allocTensor(&.{ NB, E * N }, .float32);
            const wp4 = try arena.allocTensor(&.{ E * N, K / 2 }, .uint8);
            const ms4 = try arena.allocTensor(&.{ E * N, NB }, .uint64);
            const offs = try arena.allocTensor(&.{E + 1}, .uint32);
            const toks = try arena.allocTensor(&.{TA}, .uint32);
            const rws = try arena.allocTensor(&.{TA}, .float32);
            const ya = try arena.allocTensor(&.{ M, N }, .int32);
            const yh = try arena.allocTensor(&.{ M, N }, .int32);
            const yo = try arena.allocTensor(&.{1}, .uint32);
            const yr = try arena.allocTensor(&.{1}, .uint32);
            fillI8(xq.hostSlice(i8).?, 0xF501);
            fillPosF32(xs.hostSlice(f32).?, 0xF502, 0.01, 0.02);
            fillI8(wq.hostSlice(i8).?, 0xF503);
            fillPosF32(ws.hostSlice(f32).?, 0xF504, 0.01, 0.02);
            @memset(wp4.hostSlice(u8).?, 0x5A);
            @memset(ms4.hostSlice(u64).?, 0x0123_4567_89AB_CDEF);
            for (0..E + 1) |e| offs.hostSlice(u32).?[e] = @intCast(e * M);
            for (0..E) |e| {
                for (0..M) |m| {
                    toks.hostSlice(u32).?[e * M + m] = @intCast(m);
                    rws.hostSlice(f32).?[e * M + m] = 0.125;
                }
            }
            @memset(ya.hostSlice(i32).?, 0);
            @memset(yh.hostSlice(i32).?, 0);
            yo.hostSlice(u32).?[0] = 0;
            yr.hostSlice(u32).?[0] = 0;

            const ArmI8 = struct {
                c: *qs.Context, offs: qs.Tensor, toks: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, rws: qs.Tensor, ya: qs.Tensor, yh: qs.Tensor, yo: qs.Tensor, yr: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, .{ .expert_offsets = self.offs, .token_indices = self.toks }, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .{ .det_i32_scatter = .{ .scatter_indices = self.toks, .route_weights = self.rws, .y_hi = self.yh, .y_ovf = self.yo, .y_row_ovf = self.yr } }, self.ya, 1);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const ArmH4 = struct {
                c: *qs.Context, offs: qs.Tensor, toks: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, wp: qs.Tensor, ms: qs.Tensor, ws: qs.Tensor, rws: qs.Tensor, ya: qs.Tensor, yh: qs.Tensor, yo: qs.Tensor, yr: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, .{ .expert_offsets = self.offs, .token_indices = self.toks }, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .hint4l_g16 = .{ .w_packed = self.wp, .mscales = self.ms, .w_s = self.ws } }, .{ .det_i32_scatter = .{ .scatter_indices = self.toks, .route_weights = self.rws, .y_hi = self.yh, .y_ovf = self.yo, .y_row_ovf = self.yr } }, self.ya, 1);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runStandaloneOrLog("nax_int8 moe_i8_b256f_scatter_det_i32 (M=32, E=8)", ArmI8{ .c = &ctx, .offs = offs, .toks = toks, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .rws = rws, .ya = ya, .yh = yh, .yo = yo, .yr = yr }, &err_count)) |us| {
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_i8_b256f_scatter_det_i32 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
            if (runStandaloneOrLog("nax_int8 moe_hint4l_g16_scatter_det_i32 (M=32, E=8)", ArmH4{ .c = &ctx, .offs = offs, .toks = toks, .xq = xq, .xs = xs, .wp = wp4, .ms = ms4, .ws = ws, .rws = rws, .ya = ya, .yh = yh, .yo = yo, .yr = yr }, &err_count)) |us| {
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_hint4l_g16_scatter_det_i32 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }

            // Served DET_I32=5 scatter (i8_b256f & hint4l_g16, M=32, E=8)
            const d5_oi = try arena.allocTensor(&.{int8.moe_det_i32.DET5_LOG_CAP}, .uint32);
            const d5_ov = try arena.allocTensor(&.{int8.moe_det_i32.DET5_LOG_CAP}, .int32);
            const d5_oc = try arena.allocTensor(&.{1}, .uint32);
            d5_oc.hostSlice(u32).?[0] = 0;
            const ArmD5I8 = struct {
                c: *qs.Context, offs: qs.Tensor, toks: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, rws: qs.Tensor, ya: qs.Tensor, oi: qs.Tensor, ov: qs.Tensor, oc: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, .{ .expert_offsets = self.offs, .token_indices = self.toks }, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .{ .det5_scatter = .{ .scatter_indices = self.toks, .route_weights = self.rws, .ovf_idx = self.oi, .ovf_val = self.ov, .ovf_cnt = self.oc } }, self.ya, 1);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const ArmD5H4 = struct {
                c: *qs.Context, offs: qs.Tensor, toks: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, wp: qs.Tensor, ms: qs.Tensor, ws: qs.Tensor, rws: qs.Tensor, ya: qs.Tensor, oi: qs.Tensor, ov: qs.Tensor, oc: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, .{ .expert_offsets = self.offs, .token_indices = self.toks }, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .hint4l_g16 = .{ .w_packed = self.wp, .mscales = self.ms, .w_s = self.ws } }, .{ .det5_scatter = .{ .scatter_indices = self.toks, .route_weights = self.rws, .ovf_idx = self.oi, .ovf_val = self.ov, .ovf_cnt = self.oc } }, self.ya, 1);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runStandaloneOrLog("nax_int8 moe_i8_b256f_scatter_det5 (M=32, E=8)", ArmD5I8{ .c = &ctx, .offs = offs, .toks = toks, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .rws = rws, .ya = ya, .oi = d5_oi, .ov = d5_ov, .oc = d5_oc }, &err_count)) |us| {
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_i8_b256f_scatter_det5 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
            if (runStandaloneOrLog("nax_int8 moe_hint4l_g16_scatter_det5 (M=32, E=8)", ArmD5H4{ .c = &ctx, .offs = offs, .toks = toks, .xq = xq, .xs = xs, .wp = wp4, .ms = ms4, .ws = ws, .rws = rws, .ya = ya, .oi = d5_oi, .ov = d5_ov, .oc = d5_oc }, &err_count)) |us| {
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_hint4l_g16_scatter_det5 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
        }
    }

    // Also run the 3 paired verbatim-25b193e attn INT8/Q8 graphs
    try runThreePairedAttnInt8Graphs(&ctx, &arena, &rows, &err_count, MIN_RATIO);

    printGateTable("Qwen4 Hot-Graph Paired A/B/B/A Gate (v2 vs v1, >= 0.95x, 0-ULP)", rows.items);
    printGateTable("HcMix Exact vs v1 Small-M NAX Read Cost (M=4, 8, 12, 16, 32)", hc_cost_rows.items);

    std.debug.print("=== Standalone v2 Hot Qwen4 Graphs (no separate v1 baseline) ===\n", .{});
    for (standalone_rows.items) |sr| {
        std.debug.print("  {s:<52} | v2={d:8.1} us | calls={d}\n", .{ sr.name, sr.v2_us, sr.calls });
    }

    // Complete 125-graph untimed listing (never counted as passed)
    std.debug.print("\n=== Non-Hot / Untimed Graphs (NOT counted as passed) ===\n", .{});
    var untimed_count: usize = 0;
    inline for (.{
        .{ "nax_bf16", bf16.graphs.GRAPHS },
        .{ "nax_int8", int8.graphs.GRAPHS },
        .{ "attn", attn.graphs.GRAPHS },
        .{ "qwen4", qwen4.graphs.GRAPHS },
        .{ "ds41", ds41.graphs.GRAPHS },
    }) |grp| {
        inline for (grp[1]) |entry| {
            const id = entry.graph.single.id();
            if (!isTimedId(id)) {
                untimed_count += 1;
                std.debug.print("  UNTIMED: {s:<48} ({s})\n", .{ id, untimedReason(grp[0], id) });
            }
        }
    }
    const timed_count = TIMED_GRAPH_IDS.len;
    std.debug.print("\ntimed {d} of 142 (untimed={d})\n", .{ timed_count, untimed_count });
    try std.testing.expectEqual(@as(usize, 142), timed_count + untimed_count);

    // Fail-closed assertions on ALL v2-vs-v1 hot Qwen4 pairs — print EVERY failure before failing
    var fail_count: usize = err_count;
    for (rows.items) |r| {
        if (r.mismatches != 0) {
            std.debug.print("[HOT-FAIL-MISMATCH] graph={s} mismatches={d}\n", .{ r.name, r.mismatches });
            fail_count += 1;
        }
        if (r.ratio < r.min_ratio) {
            std.debug.print("[HOT-FAIL-SPEED] graph={s} ratio={d:.3}x < min={d:.2}x (v1={d:.1}us v2={d:.1}us)\n", .{ r.name, r.ratio, r.min_ratio, r.v1_us, r.v2_us });
            fail_count += 1;
        }
    }
    if (fail_count > 0) {
        std.debug.print("[HOT-FAIL-SUMMARY] total_failures={d} (errors={d})\n", .{ fail_count, err_count });
    }
    try std.testing.expectEqual(@as(usize, 0), fail_count);
}

fn writePrefillCfg(cfg_tensor: qs.Tensor, cfg: attn.bf16.NaxPrefillCfg) void {
    const dst = cfg_tensor.hostSlice(i32).?;
    @memcpy(std.mem.sliceAsBytes(dst[0..28]), std.mem.asBytes(&cfg));
}

/// Pairs the 3 Qwen4 attn INT8/Q8 graphs (`nax_attn_q8_quant`, `nax_prefill_int8_dk256_wn2`,
/// `int8_row_quant`) against verbatim `25b193e` v1 baselines (`src/dit/int8_attn_quant.metal`,
/// `src/attention/{nax_tiles,nax_attention,nax_attention_256q8_entry}.metal`) with 0-ULP + `>= 0.95x` checks.
fn runThreePairedAttnInt8Graphs(
    ctx: *qs.Context,
    arena: *qs.Arena,
    rows: *std.ArrayList(GateRow),
    err_count: *usize,
    min_ratio: f64,
) !void {
    const V1QuantP = extern struct {
        x_shape: [4]i32,
        x_strides: [4]i64,
        eps: f32,
        _pad: u32 = 0,
    };
    const V1AttnStrides = extern struct {
        q_strides: [4]i64,
        k_strides: [4]i64,
        v_strides: [4]i64,
    };
    const pso_row_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_int8_row_quant_d128", .msl_source = V1_ATTN_INT8_Q8_SRC, .math_mode = .mlx_safe });
    const pso_q64 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_nax_attn_q8_quant_q64", .msl_source = V1_ATTN_INT8_Q8_SRC, .math_mode = .mlx_safe });
    const pso_pf_q8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_nax_prefill_int8_dk256_wn2", .msl_source = V1_ATTN_INT8_Q8_SRC, .math_mode = .mlx_safe });

    // 1-2) NAX Attn Q8 Quant (Q tile_rows=64) + NAX Prefill INT8 DK=256 WN=2 (S=512, KV=512, HQ=16, HKV=2, D=256)
    {
        try arena.reset();
        const HQ: u32 = 16;
        const HKV: u32 = 2;
        const S: u32 = 512;
        const D: u32 = 256;
        const NQ: u32 = S / attn.int8.NAX_Q8_BQ;
        const NK: u32 = S / attn.int8.NAX_Q8_BK;
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        const q_t = try arena.allocTensor(&.{ 1, HQ, S, D }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, HKV, S, D }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, HKV, S, D }, .bfloat16);
        const mean_dummy = try arena.allocTensor(&.{1}, .float32);
        const qi_v1 = try arena.allocTensor(&.{ 1, HQ, S, D }, .int8);
        const qs_v1 = try arena.allocTensor(&.{ 1, HQ, NQ }, .float32);
        const qi_v2 = try arena.allocTensor(&.{ 1, HQ, S, D }, .int8);
        const qs_v2 = try arena.allocTensor(&.{ 1, HQ, NQ }, .float32);
        const ki_t = try arena.allocTensor(&.{ 1, HKV, S, D }, .int8);
        const ks_t = try arena.allocTensor(&.{ 1, HKV, NK }, .float32);
        const sinks_t = try arena.allocTensor(&.{1}, .bfloat16);
        const st_in = try arena.allocTensor(&.{1}, .float32);
        const st_out1 = try arena.allocTensor(&.{1}, .float32);
        const st_out2 = try arena.allocTensor(&.{1}, .float32);
        const v1_params_t = try arena.allocTensor(&.{16}, .int32);
        const cfg_t = try arena.allocTensor(&.{28}, .int32);
        // v1 writes [B, S, HQ, D], v2 writes [B, HQ, S, D]
        const out_v1 = try arena.allocTensor(&.{ 1, S, HQ, D }, .bfloat16);
        const out_v2 = try arena.allocTensor(&.{ 1, HQ, S, D }, .bfloat16);

        fillBf16(q_t.hostSlice(u16).?, 0xC401, 0.4);
        fillBf16(k_t.hostSlice(u16).?, 0xC402, 0.4);
        fillBf16(v_t.hostSlice(u16).?, 0xC403, 0.4);
        mean_dummy.hostSlice(f32).?[0] = 0.0;
        sinks_t.hostSlice(u16).?[0] = 0;
        st_in.hostSlice(f32).?[0] = 0.0;

        const qp = V1QuantP{
            .x_shape = .{ 1, @intCast(HQ), @intCast(S), @intCast(D) },
            .x_strides = .{ @as(i64, HQ) * S * D, @as(i64, S) * D, D, 1 },
            .eps = 1e-6,
        };
        const ArmQ8V1 = struct {
            c: *qs.Context, pso: qs.Pipeline, src: qs.Tensor, mean: qs.Tensor, qo: qs.Tensor, so: qs.Tensor, qp: V1QuantP,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.src, 0);
                try enc.setTensorReadOnly(self.mean, 1);
                try enc.setTensor(self.qo, 2);
                try enc.setTensor(self.so, 3);
                try enc.setValue(V1QuantP, &self.qp, 4);
                try enc.dispatchThreadgroups(.{ ceilDiv(HQ * NQ, 4), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmQ8V2 = struct {
            c: *qs.Context, src: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeNaxAttnQ8Quant(self.c.dev, &self.c.pipelines, &enc, .{ .src = self.src, .q_out = self.qo, .s_out = self.so }, .{ .tile_rows = attn.int8.NAX_Q8_BQ, .subtract_mean = false });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("attn nax_attn_q8_quant (S=512, H=16, D=256)", ArmQ8V1{ .c = ctx, .pso = pso_q64, .src = q_t, .mean = mean_dummy, .qo = qi_v1, .so = qs_v1, .qp = qp }, ArmQ8V2{ .c = ctx, .src = q_t, .qo = qi_v2, .so = qs_v2 }, err_count)) |res| {
            const bad = diffI8(qi_v1.hostSlice(i8).?, qi_v2.hostSlice(i8).?) + diffF32(qs_v1.hostSlice(f32).?, qs_v2.hostSlice(f32).?);
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "attn nax_attn_q8_quant (S=512, H=16, D=256)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }

        // Quantize K once before timing prefill (both v1 and v2 consume identical qi_v2, ki_t, qs_v2, ks_t)
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.int8.encodeNaxAttnQ8Quant(ctx.dev, &ctx.pipelines, &enc, .{ .src = k_t, .q_out = ki_t, .s_out = ks_t }, .{ .tile_rows = attn.int8.NAX_Q8_BK, .subtract_mean = true });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const opts: attn.int8.NaxPrefillQ8Options = .{
            .scale = SCALE, .window = 0, .causal = true, .has_sinks = false,
            .first_pass = true, .last_pass = true, .kb_begin = 0, .kb_end = NK,
        };
        const cfg = try attn.int8.packNaxPrefillQ8Cfg(q_t.facts(), k_t.facts(), v_t.facts(), opts);
        writePrefillCfg(cfg_t, cfg);
        const vp = v1_params_t.hostSlice(i32).?;
        vp[0] = cfg.b;
        vp[1] = cfg.h;
        vp[2] = cfg.d;
        vp[3] = cfg.q_len;
        vp[4] = cfg.k_len;
        vp[5] = cfg.gqa_factor;
        vp[6] = cfg.scale_bits;
        vp[7] = cfg.nq;
        vp[8] = cfg.nk;
        vp[9] = cfg.nq_aligned;
        vp[10] = cfg.nk_aligned;
        vp[11] = cfg.q_len_rem;
        vp[12] = cfg.k_len_rem;
        vp[13] = cfg.q_len_off;
        vp[14] = cfg.kb_begin;
        vp[15] = cfg.kb_end;
        const st = V1AttnStrides{
            .q_strides = .{ @as(i64, HQ) * S * D, @as(i64, S) * D, D, 1 },
            .k_strides = .{ @as(i64, HKV) * S * D, @as(i64, S) * D, D, 1 },
            .v_strides = .{ @as(i64, HKV) * S * D, @as(i64, S) * D, D, 1 },
        };

        const ArmPfV1 = struct {
            c: *qs.Context, pso: qs.Pipeline, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, sinks: qs.Tensor, si: qs.Tensor,
            params: qs.Tensor, qi: qs.Tensor, ki: qs.Tensor, qs_t: qs.Tensor, ks_t: qs.Tensor, o: qs.Tensor, so: qs.Tensor, st: V1AttnStrides,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.q, 0);
                try enc.setTensorReadOnly(self.k, 1);
                try enc.setTensorReadOnly(self.v, 2);
                try enc.setTensorReadOnly(self.sinks, 3);
                try enc.setTensorReadOnly(self.si, 4);
                try enc.setTensorReadOnly(self.params, 5);
                try enc.setTensorReadOnly(self.qi, 6);
                try enc.setTensorReadOnly(self.ki, 7);
                try enc.setTensorReadOnly(self.qs_t, 8);
                try enc.setTensorReadOnly(self.ks_t, 9);
                try enc.setTensor(self.o, 10);
                try enc.setTensor(self.so, 11);
                try enc.setValue(V1AttnStrides, &self.st, 12);
                try enc.dispatchThreadgroups(.{ NQ, HQ, 1 }, .{ 256, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmPfV2 = struct {
            c: *qs.Context, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, sinks: qs.Tensor, si: qs.Tensor, cfg: qs.Tensor,
            qi: qs.Tensor, ki: qs.Tensor, qs_t: qs.Tensor, ks_t: qs.Tensor, o: qs.Tensor, so: qs.Tensor, opts: attn.int8.NaxPrefillQ8Options,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeNaxPrefillQ8(self.c.dev, &self.c.pipelines, &enc, .{
                    .q = self.q, .k = self.k, .v = self.v, .sinks = self.sinks, .state_in = self.si, .cfg = self.cfg,
                    .qi = self.qi, .ki = self.ki, .qs = self.qs_t, .ks = self.ks_t, .out = self.o, .state_out = self.so,
                }, self.opts);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("attn nax_prefill_int8_dk256_wn2 (S=512, H=16, D=256)", ArmPfV1{ .c = ctx, .pso = pso_pf_q8, .q = q_t, .k = k_t, .v = v_t, .sinks = sinks_t, .si = st_in, .params = v1_params_t, .qi = qi_v2, .ki = ki_t, .qs_t = qs_v2, .ks_t = ks_t, .o = out_v1, .so = st_out1, .st = st }, ArmPfV2{ .c = ctx, .q = q_t, .k = k_t, .v = v_t, .sinks = sinks_t, .si = st_in, .cfg = cfg_t, .qi = qi_v2, .ki = ki_t, .qs_t = qs_v2, .ks_t = ks_t, .o = out_v2, .so = st_out2, .opts = opts }, err_count)) |res| {
            // Compare transposed layouts bit-for-bit: v1 [1, S, HQ, D] vs v2 [1, HQ, S, D]
            const h1 = out_v1.hostSlice(u16).?;
            const h2 = out_v2.hostSlice(u16).?;
            var bad: usize = 0;
            for (0..HQ) |h| {
                for (0..S) |s| {
                    for (0..D) |d| {
                        const a = h1[(s * HQ + h) * D + d];
                        const b = h2[(h * S + s) * D + d];
                        if (a != b) bad += 1;
                    }
                }
            }
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "attn nax_prefill_int8_dk256_wn2 (S=512, H=16, D=256)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }
    }

    // 3) int8_row_quant (4x512x128) vs verbatim 25b193e src/dit/int8_attn_quant.metal (ROWS=1, D=128)
    {
        try arena.reset();
        const S: u32 = 512;
        const H_IDX: u32 = 4;
        const D_IDX: u32 = 128;
        const q_bf = try arena.allocTensor(&.{ H_IDX, S, D_IDX }, .bfloat16);
        const mean_dummy = try arena.allocTensor(&.{1}, .float32);
        const q_i8_v1 = try arena.allocTensor(&.{ H_IDX, S, D_IDX }, .int8);
        const q_sc_v1 = try arena.allocTensor(&.{ H_IDX, S }, .float32);
        const q_i8_v2 = try arena.allocTensor(&.{ H_IDX, S, D_IDX }, .int8);
        const q_sc_v2 = try arena.allocTensor(&.{ H_IDX, S }, .float32);
        fillBf16(q_bf.hostSlice(u16).?, 0xC501, 0.6);
        mean_dummy.hostSlice(f32).?[0] = 0.0;

        const rp = V1QuantP{
            .x_shape = .{ 1, @intCast(H_IDX), @intCast(S), @intCast(D_IDX) },
            .x_strides = .{ @as(i64, H_IDX) * S * D_IDX, @as(i64, S) * D_IDX, D_IDX, 1 },
            .eps = 1e-6,
        };
        const ArmRowV1 = struct {
            c: *qs.Context, pso: qs.Pipeline, src: qs.Tensor, mean: qs.Tensor, qo: qs.Tensor, so: qs.Tensor, rp: V1QuantP,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.src, 0);
                try enc.setTensorReadOnly(self.mean, 1);
                try enc.setTensor(self.qo, 2);
                try enc.setTensor(self.so, 3);
                try enc.setValue(V1QuantP, &self.rp, 4);
                try enc.dispatchThreadgroups(.{ ceilDiv(H_IDX * S, 4), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmRowV2 = struct {
            c: *qs.Context, src: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeInt8RowQuant(self.c.dev, &self.c.pipelines, &enc, .{ .src = self.src, .q_out = self.qo, .s_out = self.so });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("attn int8_row_quant (4x512x128)", ArmRowV1{ .c = ctx, .pso = pso_row_q, .src = q_bf, .mean = mean_dummy, .qo = q_i8_v1, .so = q_sc_v1, .rp = rp }, ArmRowV2{ .c = ctx, .src = q_bf, .qo = q_i8_v2, .so = q_sc_v2 }, err_count)) |res| {
            const bad = diffI8(q_i8_v1.hostSlice(i8).?, q_i8_v2.hostSlice(i8).?) + diffF32(q_sc_v1.hostSlice(f32).?, q_sc_v2.hostSlice(f32).?);
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "attn int8_row_quant (4x512x128)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }
    }
}

test "turbonax-pr33 delta2: lm_head compile-time-BM v1 + 3 paired attn int8 graphs" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    // 640 MiB arena fits served Qwen4 vocab V=248320 x K=2048 HINT8 weight matrix (~509 MB) cleanly.
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    var label_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer label_arena.deinit();
    const label_alloc = label_arena.allocator();

    var rows: std.ArrayList(GateRow) = .empty;
    defer rows.deinit(std.testing.allocator);
    var err_count: usize = 0;
    const MIN_RATIO: f64 = 0.95;

    // 1. Verbatim compile-time-specialized 25b193e LM-Head HINT8 & Q4-G64 Argmax + STEP=7 Reduce (shards=1)
    //    Covers BOTH served `f16` x_rot at `V=248320` (`rotateHint8XWithDtype .float16`, `shards=1`, `softcap=0`)
    //    AND `bf16` x_rot at `V=16384` and `V=248320`.
    {
        const V1S6P = extern struct { m: u32, vocab: u32, k: u32, n_tot: u32, num_tgs: u32, has_mask: u32, sc: u32, isc: u32 };
        const V1S7P = extern struct { m: u32, num_tgs: u32, shards: u32, vocab: u32 };
        const pso_s6_16k = [4]qs.Pipeline{
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
        };
        const pso_s6_248k_f16 = [4]qs.Pipeline{
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_f16_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_f16_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_f16_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_f16_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
        };
        const pso_s6_248k_bf16 = [4]qs.Pipeline{
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_bf16_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_bf16_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_bf16_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_v248320_bf16_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
        };
        const pso_s10_16k = [4]qs.Pipeline{
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
        };
        const pso_s10_248k_f16 = [4]qs.Pipeline{
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_f16_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_f16_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_f16_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_f16_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
        };
        const pso_s10_248k_bf16 = [4]qs.Pipeline{
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_bf16_bm1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_bf16_bm4", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_bf16_bm8", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
            try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_v248320_bf16_bm16", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe }),
        };
        const pso_s7_248k_s1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step7_reduce_pmass_v248320_s1", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const K: u32 = 2048;
        const NB: u32 = K / 256;

        // GPU steady-clock warmup before sample 1 so DVFS P-state does not shift mid-sweep
        {
            try arena.reset();
            const VW: u32 = 16384;
            const ntg_w: u32 = (VW + 15) / 16;
            const xw = try arena.allocTensor(&.{ 16, K }, .bfloat16);
            const wqw = try arena.allocTensor(&.{ VW, K }, .int8);
            const wsw = try arena.allocTensor(&.{ NB, VW }, .float32);
            const mkw = try arena.allocTensor(&.{1}, .uint8);
            const ovw = try arena.allocTensor(&.{ 16, ntg_w }, .float32);
            const oiw = try arena.allocTensor(&.{ 16, ntg_w }, .int32);
            fillBf16(xw.hostSlice(u16).?, 0x7001, 0.5);
            fillI8(wqw.hostSlice(i8).?, 0x7002);
            fillPosF32(wsw.hostSlice(f32).?, 0x7003, 0.004, 0.015);
            mkw.hostSlice(u8).?[0] = 0;
            for (0..24) |_| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const pw = V1S6P{ .m = 16, .vocab = VW, .k = K, .n_tot = VW, .num_tgs = ntg_w, .has_mask = 0, .sc = 0, .isc = 0 };
                enc.setPipeline(pso_s6_16k[3]);
                try enc.setTensorReadOnly(xw, 0);
                try enc.setTensorReadOnly(wqw, 1);
                try enc.setTensorReadOnly(wsw, 2);
                try enc.setTensorReadOnly(mkw, 3);
                try enc.setTensor(ovw, 4);
                try enc.setTensor(oiw, 5);
                try enc.setValue(V1S6P, &pw, 6);
                try enc.dispatchThreadgroups(.{ ntg_w, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        const Cfgs = [_]struct { v: u32, dt: qs.DType, tag: []const u8, s6: [4]qs.Pipeline, s10: [4]qs.Pipeline, run_s7: bool }{
            .{ .v = 248320, .dt = .float16, .tag = "f16", .s6 = pso_s6_248k_f16, .s10 = pso_s10_248k_f16, .run_s7 = true },
            .{ .v = 248320, .dt = .bfloat16, .tag = "bf16", .s6 = pso_s6_248k_bf16, .s10 = pso_s10_248k_bf16, .run_s7 = false },
            .{ .v = 16384, .dt = .bfloat16, .tag = "bf16", .s6 = pso_s6_16k, .s10 = pso_s10_16k, .run_s7 = false },
        };
        const M_H8 = [4]u32{ 1, 4, 8, 16 };
        const M_Q4 = [4]u32{ 1, 4, 8, 16 };

        for (Cfgs) |cfg| {
            const V = cfg.v;
            const ntg_h8: u32 = (V + 15) / 16;
            const ntg_q4: u32 = (V + 31) / 32;

            try arena.reset();
            const wq = try arena.allocTensor(&.{ @intCast(V), K }, .int8);
            const ws = try arena.allocTensor(&.{ NB, @intCast(V) }, .float32);
            const mask = try arena.allocTensor(&.{1}, .uint8);
            fillI8(wq.hostSlice(i8).?, 0x7200 + V);
            fillPosF32(ws.hostSlice(f32).?, 0x7300 + V, 0.004, 0.015);
            mask.hostSlice(u8).?[0] = 0;

            const x16 = try arena.allocTensor(&.{ 16, K }, cfg.dt);
            fillByDType(x16, 0x7100 + V, 0.5);
            const v1_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .float32);
            const i1_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .int32);
            const v2_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .float32);
            const i2_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .int32);

            for (M_H8, 0..) |M, mi| {
                const x = try qs.Tensor.initContiguous(x16.mtl_buf, x16.byte_offset, x16.host_ptr, &.{ @intCast(M), K }, cfg.dt);
                const v1 = try qs.Tensor.initContiguous(v1_16.mtl_buf, v1_16.byte_offset, v1_16.host_ptr, &.{ @intCast(M), @intCast(ntg_h8) }, .float32);
                const idx1 = try qs.Tensor.initContiguous(i1_16.mtl_buf, i1_16.byte_offset, i1_16.host_ptr, &.{ @intCast(M), @intCast(ntg_h8) }, .int32);
                const v2 = try qs.Tensor.initContiguous(v2_16.mtl_buf, v2_16.byte_offset, v2_16.host_ptr, &.{ @intCast(M), @intCast(ntg_h8) }, .float32);
                const idx2 = try qs.Tensor.initContiguous(i2_16.mtl_buf, i2_16.byte_offset, i2_16.host_ptr, &.{ @intCast(M), @intCast(ntg_h8) }, .int32);

                const A = struct {
                    c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, m: u32, v: u32, ntg: u32,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1S6P{ .m = self.m, .vocab = self.v, .k = K, .n_tot = self.v, .num_tgs = self.ntg, .has_mask = 0, .sc = 0, .isc = 0 };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.x, 0);
                        try enc.setTensorReadOnly(self.wq, 1);
                        try enc.setTensorReadOnly(self.ws, 2);
                        try enc.setTensorReadOnly(self.mk, 3);
                        try enc.setTensor(self.ov, 4);
                        try enc.setTensor(self.oi, 5);
                        try enc.setValue(V1S6P, &p, 6);
                        try enc.dispatchThreadgroups(.{ self.ntg, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const B = struct {
                    c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, v: u32,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.lm_head_argmax.encodeLmHeadHint8BlockArgmax(self.c.dev, &self.c.pipelines, &enc, .{
                            .x_rot = self.x, .wq = self.wq, .ws = self.ws, .mask = self.mk, .out_v = self.ov, .out_i = self.oi, .vocab = self.v,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const label = try std.fmt.allocPrint(label_alloc, "nax_int8 lm_head_hint8_{s} (M={d}, V={d})", .{ cfg.tag, M, V });
                if (runPairedOrLog(label, A{ .c = &ctx, .pso = cfg.s6[mi], .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v1, .oi = idx1, .m = M, .v = V, .ntg = ntg_h8 }, B{ .c = &ctx, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v2, .oi = idx2, .v = V }, &err_count)) |res| {
                    const bad = diffF32(v1.hostSlice(f32).?, v2.hostSlice(f32).?) + diffI32(idx1.hostSlice(i32).?, idx2.hostSlice(i32).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }

                // Served STEP=7 reduce at V=248320, NUM_TGS=15520, SHARDS=1 (M=1 and M=16)
                if (cfg.run_s7 and (M == 1 or M == 16)) {
                    const pm1 = try arena.allocTensor(&.{ @intCast(M), 1, 4 }, .float32);
                    const pm2 = try arena.allocTensor(&.{ @intCast(M), 1, 4 }, .float32);
                    const AR = struct {
                        c: *qs.Context, pso: qs.Pipeline, ov: qs.Tensor, oi: qs.Tensor, pm: qs.Tensor, m: u32,
                        pub fn run(self: @This()) !f64 {
                            var cb = try self.c.beginCommandBuffer(true);
                            var enc = try cb.beginCompute();
                            const p = V1S7P{ .m = self.m, .num_tgs = 15520, .shards = 1, .vocab = 248320 };
                            enc.setPipeline(self.pso);
                            try enc.setTensorReadOnly(self.ov, 0);
                            try enc.setTensorReadOnly(self.oi, 1);
                            try enc.setTensor(self.pm, 2);
                            try enc.setValue(V1S7P, &p, 3);
                            try enc.dispatchThreadgroups(.{ 1, self.m, 1 }, .{ 256, 1, 1 });
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        }
                    };
                    const BR = struct {
                        c: *qs.Context, ov: qs.Tensor, oi: qs.Tensor, pm: qs.Tensor,
                        pub fn run(self: @This()) !f64 {
                            var cb = try self.c.beginCommandBuffer(true);
                            var enc = try cb.beginCompute();
                            _ = try int8.lm_head_argmax.encodeBlockArgmaxReducePmass(self.c.dev, &self.c.pipelines, &enc, .{
                                .out_v = self.ov, .out_i = self.oi, .pmass = self.pm, .vocab = 248320,
                            });
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        }
                    };
                    const rlabel = try std.fmt.allocPrint(label_alloc, "nax_int8 block_argmax_reduce_s1 (M={d}, V=248320)", .{M});
                    if (runPairedOrLog(rlabel, AR{ .c = &ctx, .pso = pso_s7_248k_s1, .ov = v1, .oi = idx1, .pm = pm1, .m = M }, BR{ .c = &ctx, .ov = v1, .oi = idx1, .pm = pm2 }, &err_count)) |rr| {
                        try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = rlabel, .v1_us = rr.arm_a_us, .v2_us = rr.arm_b_us, .ratio = rr.ratio, .mismatches = diffF32(pm1.hostSlice(f32).?, pm2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                    }
                }
            }

            // Q4-G64 M=1 and M=16
            try arena.reset();
            const wq4 = try arena.allocTensor(&.{ @intCast(V), K / 2 }, .uint8);
            const ws4 = try arena.allocTensor(&.{ @intCast(V), K / 64 }, .float16);
            const mk4 = try arena.allocTensor(&.{1}, .uint8);
            const xq4_16 = try arena.allocTensor(&.{ 16, K }, cfg.dt);
            const qv1_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_q4) }, .float32);
            const qi1_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_q4) }, .int32);
            const qv2_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_q4) }, .float32);
            const qi2_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_q4) }, .int32);
            fillByDType(xq4_16, 0x7401 + V, 0.5);
            @memset(wq4.hostSlice(u8).?, 0x5A);
            @memset(ws4.hostSlice(u16).?, 0x2C00);
            mk4.hostSlice(u8).?[0] = 0;

            for (M_Q4, 0..) |M, qi| {
                const xq4 = try qs.Tensor.initContiguous(xq4_16.mtl_buf, xq4_16.byte_offset, xq4_16.host_ptr, &.{ @intCast(M), K }, cfg.dt);
                const qv1 = try qs.Tensor.initContiguous(qv1_16.mtl_buf, qv1_16.byte_offset, qv1_16.host_ptr, &.{ @intCast(M), @intCast(ntg_q4) }, .float32);
                const qi1 = try qs.Tensor.initContiguous(qi1_16.mtl_buf, qi1_16.byte_offset, qi1_16.host_ptr, &.{ @intCast(M), @intCast(ntg_q4) }, .int32);
                const qv2 = try qs.Tensor.initContiguous(qv2_16.mtl_buf, qv2_16.byte_offset, qv2_16.host_ptr, &.{ @intCast(M), @intCast(ntg_q4) }, .float32);
                const qi2 = try qs.Tensor.initContiguous(qi2_16.mtl_buf, qi2_16.byte_offset, qi2_16.host_ptr, &.{ @intCast(M), @intCast(ntg_q4) }, .int32);

                const AQ = struct {
                    c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, m: u32, v: u32, ntg: u32,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1S6P{ .m = self.m, .vocab = self.v, .k = K, .n_tot = self.v, .num_tgs = self.ntg, .has_mask = 0, .sc = 0, .isc = 0 };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.x, 0);
                        try enc.setTensorReadOnly(self.wq, 1);
                        try enc.setTensorReadOnly(self.ws, 2);
                        try enc.setTensorReadOnly(self.mk, 3);
                        try enc.setTensor(self.ov, 4);
                        try enc.setTensor(self.oi, 5);
                        try enc.setValue(V1S6P, &p, 6);
                        try enc.dispatchThreadgroups(.{ self.ntg, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BQ = struct {
                    c: *qs.Context, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, v: u32,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try int8.lm_head_argmax.encodeLmHeadQ4G64BlockArgmax(self.c.dev, &self.c.pipelines, &enc, .{
                            .x_rot = self.x, .wq_q4 = self.wq, .ws_q4 = self.ws, .mask = self.mk, .out_v = self.ov, .out_i = self.oi, .vocab = self.v,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const qlabel = try std.fmt.allocPrint(label_alloc, "nax_int8 lm_head_q4_{s} (M={d}, V={d})", .{ cfg.tag, M, V });
                if (runPairedOrLog(qlabel, AQ{ .c = &ctx, .pso = cfg.s10[qi], .x = xq4, .wq = wq4, .ws = ws4, .mk = mk4, .ov = qv1, .oi = qi1, .m = M, .v = V, .ntg = ntg_q4 }, BQ{ .c = &ctx, .x = xq4, .wq = wq4, .ws = ws4, .mk = mk4, .ov = qv2, .oi = qi2, .v = V }, &err_count)) |res| {
                    const bad = diffF32(qv1.hostSlice(f32).?, qv2.hostSlice(f32).?) + diffI32(qi1.hostSlice(i32).?, qi2.hostSlice(i32).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = qlabel, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }
        }
    }

    // 2. All 3 paired verbatim-25b193e attn INT8/Q8 graphs
    try runThreePairedAttnInt8Graphs(&ctx, &arena, &rows, &err_count, MIN_RATIO);

    printGateTable("turbonax-pr33 Delta2 Gate: Compile-Time-BM v1 lm_head + 3 Paired Attn INT8 (>= 0.95x, 0-ULP)", rows.items);
    std.debug.print("\ntimed {d} of 142 (untimed={d})\n", .{ TIMED_GRAPH_IDS.len, 142 - TIMED_GRAPH_IDS.len });

    var fail_count: usize = err_count;
    for (rows.items) |r| {
        if (r.mismatches != 0) {
            std.debug.print("[HOT-FAIL-MISMATCH] graph={s} mismatches={d}\n", .{ r.name, r.mismatches });
            fail_count += 1;
        }
        if (r.ratio < r.min_ratio) {
            std.debug.print("[HOT-FAIL-SPEED] graph={s} ratio={d:.3}x < min={d:.2}x (v1={d:.1}us v2={d:.1}us)\n", .{ r.name, r.ratio, r.min_ratio, r.v1_us, r.v2_us });
            fail_count += 1;
        }
    }
    if (fail_count > 0) {
        std.debug.print("[HOT-FAIL-SUMMARY] total_failures={d} (errors={d})\n", .{ fail_count, err_count });
    }
    try std.testing.expectEqual(@as(usize, 0), fail_count);
}
