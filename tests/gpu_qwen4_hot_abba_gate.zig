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

// Every single one of the 125 graphs is partitioned cleanly into TIMED_GRAPH_IDS vs UNTIMED_GRAPHS.
const TIMED_GRAPH_IDS = [_][]const u8{
    // nax_bf16 (14 hot Qwen4 oq4e/shared graphs, incl. all 4 oq4e MoE graphs)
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
    "nax_bf16_moe_nt_bf16",
    "nax_bf16_moe_nt_scatter_f32",
    "nax_bf16_moe_q4_g64_bf16",
    "nax_bf16_moe_q4_g64_scatter_f32",
    // nax_int8 (27 hot Qwen4 hint8/shared graphs — incl. served DET_I32=5 + DET_I32=2!)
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
    "nax_int8_lm_head_hint8_block_argmax_f16",
    "nax_int8_lm_head_q4_g64_block_argmax",
    "nax_int8_lm_head_q4_g64_block_argmax_f16",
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
    // attn (all 11 Qwen4 QSA + INT8 prefill graphs timed at served shapes)
    "qsa_score_bf16",
    "qsa_select_topk",
    "qsa_score_decode_pooled_bf16",
    "qsa_gather_prefill_bf16",
    "qsa_gather_decode_partial_bf16",
    "qsa_gather_decode_merge_bf16",
    "qsa_tree_decode_batch_bf16",
    "nax_prefill_int8_dk256_wn2",
    "nax_attn_q8_quant",
    "qsa_score_int8",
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
    // Verify every TIMED_GRAPH_IDS entry exists in the 125-graph catalog and has no duplicates!
    const total = bf16.graphs.GRAPHS.len + int8.graphs.GRAPHS.len + attn.graphs.GRAPHS.len + qwen4.graphs.GRAPHS.len + ds41.graphs.GRAPHS.len;
    if (total != 125) @compileError("expected 125 total graphs across 5 groups");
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

    // C3) LM-Head Block Argmax (HINT8 M=1,4,8,16 + Q4-G64 M=1,16) + BlockArgmaxReducePmass (V=16384, K=2048)
    {
        const V1S6P = extern struct { m: u32, vocab: u32, k: u32, n_tot: u32, num_tgs: u32, has_mask: u32, sc: u32, isc: u32 };
        const V1S10P = V1S6P;
        const V1S7P = extern struct { m: u32, num_tgs: u32, shards: u32, vocab: u32 };
        const pso_s6 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s10 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s7 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step7_reduce_pmass", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });

        const V: u32 = 16384;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const NTG_H8: u32 = (V + 15) / 16;
        const NTG_Q4: u32 = (V + 31) / 32;
        const SHARDS: u32 = 16;

        for ([_]u32{ 1, 4, 8, 16 }) |M| {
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

    // Also time the 12 Qwen4 MoE (oq4e) & QSA/INT8-prefill graphs at served shapes
    try runTwelveQwen4ServedGraphs(&ctx, &arena, &standalone_rows, &err_count);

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
    std.debug.print("\ntimed {d} of 125 (untimed={d})\n", .{ timed_count, untimed_count });
    try std.testing.expectEqual(@as(usize, 125), timed_count + untimed_count);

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

/// Times the 12 Qwen4-relevant graphs from Group 4 (4 `nax_bf16` oq4e MoE + 8 `attn` QSA/INT8 prefill)
/// at served Qwen4 shapes (`HQ=16, HKV=2, D_HEAD=256, D_IDX=128, BLK_SIZE=4, K=2048, N=1024`).
fn runTwelveQwen4ServedGraphs(
    ctx: *qs.Context,
    arena: *qs.Arena,
    standalone_rows: *std.ArrayList(StandaloneRow),
    err_count: *usize,
) !void {
    // 1-4) nax_bf16 oq4e MoE (nt & q4_g64, grouped_bf16 & weighted_scatter_f32, M=32, E=8, K=2048, N=1024)
    {
        try arena.reset();
        const M: u32 = 32;
        const E: u32 = 8;
        const K: u32 = 2048;
        const N: u32 = 1024;
        const TA: u32 = M * E;
        const NG: u32 = K / 64;

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_nt = try arena.allocTensor(&.{ E * N, K }, .bfloat16);
        const w_q4 = try arena.allocTensor(&.{ E * N, K / 8 }, .uint32);
        const w_sc = try arena.allocTensor(&.{ E * N, NG }, .bfloat16);
        const w_bi = try arena.allocTensor(&.{ E * N, NG }, .bfloat16);
        const offs = try arena.allocTensor(&.{E + 1}, .uint32);
        const toks = try arena.allocTensor(&.{TA}, .uint32);
        const rws = try arena.allocTensor(&.{TA}, .float32);
        const y_grp = try arena.allocTensor(&.{ TA, N }, .bfloat16);
        const y_scat = try arena.allocTensor(&.{ M, N }, .float32);

        fillBf16(x.hostSlice(u16).?, 0xC101, 0.35);
        fillBf16(w_nt.hostSlice(u16).?, 0xC102, 0.25);
        @memset(w_q4.hostSlice(u32).?, 0x1234_5678);
        fillBf16(w_sc.hostSlice(u16).?, 0xC103, 0.05);
        fillBf16(w_bi.hostSlice(u16).?, 0xC104, 0.02);
        for (0..E + 1) |e| offs.hostSlice(u32).?[e] = @intCast(e * M);
        for (0..E) |e| {
            for (0..M) |m| {
                toks.hostSlice(u32).?[e * M + m] = @intCast(m);
                rws.hostSlice(f32).?[e * M + m] = 0.125;
            }
        }
        @memset(y_scat.hostSlice(f32).?, 0.0);

        const routing: bf16.moe_dispatch.MoeRoutingSpec = .{ .expert_offsets = offs, .token_indices = toks };

        const ArmNtGrp = struct {
            c: *qs.Context, r: bf16.moe_dispatch.MoeRoutingSpec, x: qs.Tensor, w: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.moe_dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, self.r, self.x, .{ .dense_bf16_nt = .{ .weight = self.w } }, .grouped_bf16, self.y, 1);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmNtScat = struct {
            c: *qs.Context, r: bf16.moe_dispatch.MoeRoutingSpec, x: qs.Tensor, w: qs.Tensor, si: qs.Tensor, rw: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.moe_dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, self.r, self.x, .{ .dense_bf16_nt = .{ .weight = self.w } }, .{ .weighted_scatter_f32 = .{ .scatter_indices = self.si, .route_weights = self.rw } }, self.y, 1);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmQ4Grp = struct {
            c: *qs.Context, r: bf16.moe_dispatch.MoeRoutingSpec, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, wb: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.moe_dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, self.r, self.x, .{ .mlx_q4_g64 = .{ .qweight = self.wq, .scales = self.ws, .biases = self.wb } }, .grouped_bf16, self.y, 1);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmQ4Scat = struct {
            c: *qs.Context, r: bf16.moe_dispatch.MoeRoutingSpec, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, wb: qs.Tensor, si: qs.Tensor, rw: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try bf16.moe_dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, self.r, self.x, .{ .mlx_q4_g64 = .{ .qweight = self.wq, .scales = self.ws, .biases = self.wb } }, .{ .weighted_scatter_f32 = .{ .scatter_indices = self.si, .route_weights = self.rw } }, self.y, 1);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("nax_bf16 moe_nt_bf16 (M=32, E=8, 2048x1024)", ArmNtGrp{ .c = ctx, .r = routing, .x = x, .w = w_nt, .y = y_grp }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "nax_bf16 moe_nt_bf16 (M=32, E=8, 2048x1024)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
        if (runStandaloneOrLog("nax_bf16 moe_nt_scatter_f32 (M=32, E=8, 2048x1024)", ArmNtScat{ .c = ctx, .r = routing, .x = x, .w = w_nt, .si = toks, .rw = rws, .y = y_scat }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "nax_bf16 moe_nt_scatter_f32 (M=32, E=8, 2048x1024)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
        if (runStandaloneOrLog("nax_bf16 moe_q4_g64_bf16 (M=32, E=8, 2048x1024)", ArmQ4Grp{ .c = ctx, .r = routing, .x = x, .wq = w_q4, .ws = w_sc, .wb = w_bi, .y = y_grp }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "nax_bf16 moe_q4_g64_bf16 (M=32, E=8, 2048x1024)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
        if (runStandaloneOrLog("nax_bf16 moe_q4_g64_scatter_f32 (M=32, E=8)", ArmQ4Scat{ .c = ctx, .r = routing, .x = x, .wq = w_q4, .ws = w_sc, .wb = w_bi, .si = toks, .rw = rws, .y = y_scat }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "nax_bf16 moe_q4_g64_scatter_f32 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
    }

    // 5-7) QSA Gather Prefill + Decode Partial + Decode Merge (HQ=16, HKV=2, D=256, BLK=4)
    {
        try arena.reset();
        const HQ: u32 = 16;
        const HKV: u32 = 2;
        const D: u32 = 256;
        const BLK: u32 = 4;
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        // Prefill S=256, KV=2048, KTOP=64
        const S_PF: u32 = 256;
        const KV_PF: u32 = 2048;
        const KTOP_PF: u32 = 64;
        const q_pf = try arena.allocTensor(&.{ 1, HQ, S_PF, D }, .bfloat16);
        const k_pf = try arena.allocTensor(&.{ 1, HKV, KV_PF, D }, .bfloat16);
        const v_pf = try arena.allocTensor(&.{ 1, HKV, KV_PF, D }, .bfloat16);
        const blk_pf = try arena.allocTensor(&.{ S_PF, KTOP_PF }, .int32);
        const o_pf = try arena.allocTensor(&.{ 1, HQ, S_PF, D }, .bfloat16);
        fillBf16(q_pf.hostSlice(u16).?, 0xC201, 0.4);
        fillBf16(k_pf.hostSlice(u16).?, 0xC202, 0.4);
        fillBf16(v_pf.hostSlice(u16).?, 0xC203, 0.4);
        for (0..S_PF) |s| {
            for (0..KTOP_PF) |bi| blk_pf.hostSlice(i32).?[s * KTOP_PF + bi] = @intCast(bi);
        }
        const ArmGatherPf = struct {
            c: *qs.Context, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, blk: qs.Tensor, o: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaGatherPrefill(self.c.dev, &self.c.pipelines, &enc, .{ .q = self.q, .k = self.k, .v = self.v, .blk_ids = self.blk, .out = self.o }, .{ .blk_size = BLK, .q_offset = KV_PF - S_PF, .local_tail = true, .scale = SCALE });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("attn qsa_gather_prefill_bf16 (S=256, KV=2048, D=256)", ArmGatherPf{ .c = ctx, .q = q_pf, .k = k_pf, .v = v_pf, .blk = blk_pf, .o = o_pf }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn qsa_gather_prefill_bf16 (S=256, KV=2048, D=256)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }

        // Decode S=1, KV=4096, KTOP=128, SPLITS=8
        try arena.reset();
        const KV_DC: u32 = 4096;
        const KTOP_DC: u32 = 128;
        const SPLITS: u32 = 8;
        const q_dc = try arena.allocTensor(&.{ 1, HQ, 1, D }, .bfloat16);
        const k_dc = try arena.allocTensor(&.{ 1, HKV, KV_DC, D }, .bfloat16);
        const v_dc = try arena.allocTensor(&.{ 1, HKV, KV_DC, D }, .bfloat16);
        const blk_dc = try arena.allocTensor(&.{ 1, KTOP_DC }, .int32);
        const pacc = try arena.allocTensor(&.{ 1, HQ, SPLITS, D }, .float32);
        const pml = try arena.allocTensor(&.{ 1, HQ, SPLITS, 2 }, .float32);
        const o_dc = try arena.allocTensor(&.{ 1, HQ, 1, D }, .bfloat16);
        fillBf16(q_dc.hostSlice(u16).?, 0xC211, 0.4);
        fillBf16(k_dc.hostSlice(u16).?, 0xC212, 0.4);
        fillBf16(v_dc.hostSlice(u16).?, 0xC213, 0.4);
        for (0..KTOP_DC) |bi| blk_dc.hostSlice(i32).?[bi] = @intCast(bi * 4);

        const ArmGatherPart = struct {
            c: *qs.Context, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, blk: qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaGatherDecodePartial(self.c.dev, &self.c.pipelines, &enc, .{ .q = self.q, .k = self.k, .v = self.v, .blk_ids = self.blk, .pacc = self.pacc, .pml = self.pml }, .{ .n_splits = SPLITS, .blk_size = BLK, .q_offset = KV_DC - 1, .local_tail = true, .scale = SCALE });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const ArmGatherMerge = struct {
            c: *qs.Context, pacc: qs.Tensor, pml: qs.Tensor, o: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaGatherDecodeMerge(self.c.dev, &self.c.pipelines, &enc, .{ .pacc = self.pacc, .pml = self.pml, .out = self.o }, .{ .n_splits = SPLITS });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("attn qsa_gather_decode_partial (KV=4096, KTOP=128)", ArmGatherPart{ .c = ctx, .q = q_dc, .k = k_dc, .v = v_dc, .blk = blk_dc, .pacc = pacc, .pml = pml }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn qsa_gather_decode_partial (KV=4096, KTOP=128)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
        if (runStandaloneOrLog("attn qsa_gather_decode_merge (SPLITS=8, D=256)", ArmGatherMerge{ .c = ctx, .pacc = pacc, .pml = pml, .o = o_dc }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn qsa_gather_decode_merge (SPLITS=8, D=256)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
    }

    // 8) QSA Tree Decode Batch (B=8 lanes, W=4, KV=2048, KTOP=64, SPLITS=4, HQ=16, HKV=2, D=256)
    {
        try arena.reset();
        const N_LANES: usize = 8;
        const W_Q: usize = 4;
        const TOTAL_Q: usize = N_LANES * W_Q;
        const KV_HIST: usize = 2048;
        const KTOP: usize = 64;
        const SPLITS: u32 = 4;
        const HQ: usize = 16;
        const HKV: usize = 2;
        const D: usize = 256;
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        const q_t = try arena.allocTensor(&.{ 1, HQ, TOTAL_Q, D }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, HKV, TOTAL_Q, D }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, HKV, TOTAL_Q, D }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{TOTAL_Q * KTOP}, .int32);
        const meta_t = try arena.allocTensor(&.{8 + N_LANES * 8}, .int32);
        var tk: [attn.bf16.QSA_MAX_TREE_LANES]qs.Tensor = undefined;
        var tv: [attn.bf16.QSA_MAX_TREE_LANES]qs.Tensor = undefined;
        for (0..attn.bf16.QSA_MAX_TREE_LANES) |li| {
            if (li < N_LANES) {
                tk[li] = try arena.allocTensor(&.{ 1, HKV, KV_HIST, D }, .bfloat16);
                tv[li] = try arena.allocTensor(&.{ 1, HKV, KV_HIST, D }, .bfloat16);
                fillBf16(tk[li].hostSlice(u16).?, 0xC300 + li * 2, 0.4);
                fillBf16(tv[li].hostSlice(u16).?, 0xC301 + li * 2, 0.4);
            } else {
                tk[li] = try arena.allocTensor(&.{1}, .bfloat16);
                tv[li] = try arena.allocTensor(&.{1}, .bfloat16);
                tk[li].hostSlice(u16).?[0] = 0;
                tv[li].hostSlice(u16).?[0] = 0;
            }
        }
        const pacc_t = try arena.allocTensor(&.{ TOTAL_Q, HQ, SPLITS, D }, .float32);
        const pml_t = try arena.allocTensor(&.{ TOTAL_Q, HQ, SPLITS, 2 }, .float32);
        fillBf16(q_t.hostSlice(u16).?, 0xC350, 0.4);
        fillBf16(nk_t.hostSlice(u16).?, 0xC351, 0.4);
        fillBf16(nv_t.hostSlice(u16).?, 0xC352, 0.4);
        for (0..TOTAL_Q) |qi| {
            for (0..KTOP) |bi| blk_t.hostSlice(i32).?[qi * KTOP + bi] = @intCast(bi * 4);
        }
        const hdr: attn.bf16.QsaTreeDecodeMetaHeader = .{
            .b_cnt = N_LANES, .n_splits = @intCast(SPLITS), .hq_cnt = HQ, .hkv_cnt = HKV,
            .d_head = D, .total_q = TOTAL_Q, .scale_bits = @bitCast(SCALE), .pad = 0,
        };
        const metah = meta_t.hostSlice(i32).?;
        @memcpy(std.mem.sliceAsBytes(metah[0..8]), std.mem.asBytes(&hdr));
        for (0..N_LANES) |li| {
            const lm: attn.bf16.QsaTreeDecodeLaneMeta = .{
                .q_row_off = @intCast(li * W_Q), .n_q = W_Q, .kv_hist_len = KV_HIST, .n_new_kv = W_Q,
                .blk_row_off = @intCast(li * W_Q * KTOP), .ktop = KTOP, .blk_size = 4, .anc_mask_packed = 0,
            };
            @memcpy(std.mem.sliceAsBytes(metah[8 + li * 8 ..][0..8]), std.mem.asBytes(&lm));
        }

        const ArmTree = struct {
            c: *qs.Context, q: qs.Tensor, nk: qs.Tensor, nv: qs.Tensor, blk: qs.Tensor, meta: qs.Tensor,
            tk: [attn.bf16.QSA_MAX_TREE_LANES]qs.Tensor, tv: [attn.bf16.QSA_MAX_TREE_LANES]qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaTreeDecodeBatch(self.c.dev, &self.c.pipelines, &enc, .{
                    .q = self.q, .nk = self.nk, .nv = self.nv, .blk = self.blk, .meta = self.meta,
                    .tk = self.tk, .tv = self.tv, .pacc = self.pacc, .pml = self.pml,
                }, .{ .n_lanes = N_LANES, .n_splits = SPLITS, .hq = HQ, .total_q = TOTAL_Q, .d_head = D });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("attn qsa_tree_decode_batch (B=8, W=4, KV=2048)", ArmTree{ .c = ctx, .q = q_t, .nk = nk_t, .nv = nv_t, .blk = blk_t, .meta = meta_t, .tk = tk, .tv = tv, .pacc = pacc_t, .pml = pml_t }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn qsa_tree_decode_batch (B=8, W=4, KV=2048)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
    }

    // 9-10) NAX Attn Q8 Quant + NAX Prefill INT8 DK=256 WN=2 (S=512, KV=512, HQ=16, HKV=2, D=256)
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
        const qi_t = try arena.allocTensor(&.{ 1, HQ, S, D }, .int8);
        const ki_t = try arena.allocTensor(&.{ 1, HKV, S, D }, .int8);
        const qs_t = try arena.allocTensor(&.{ 1, HQ, NQ }, .float32);
        const ks_t = try arena.allocTensor(&.{ 1, HKV, NK }, .float32);
        const sinks_t = try arena.allocTensor(&.{1}, .bfloat16);
        const st_in = try arena.allocTensor(&.{1}, .float32);
        const st_out = try arena.allocTensor(&.{1}, .float32);
        const cfg_t = try arena.allocTensor(&.{28}, .int32);
        const out_t = try arena.allocTensor(&.{ 1, HQ, S, D }, .bfloat16);

        fillBf16(q_t.hostSlice(u16).?, 0xC401, 0.4);
        fillBf16(k_t.hostSlice(u16).?, 0xC402, 0.4);
        fillBf16(v_t.hostSlice(u16).?, 0xC403, 0.4);
        sinks_t.hostSlice(u16).?[0] = 0;

        const ArmQ8Q = struct {
            c: *qs.Context, src: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeNaxAttnQ8Quant(self.c.dev, &self.c.pipelines, &enc, .{ .src = self.src, .q_out = self.qo, .s_out = self.so }, .{ .tile_rows = attn.int8.NAX_Q8_BQ, .subtract_mean = false });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("attn nax_attn_q8_quant (S=512, H=16, D=256)", ArmQ8Q{ .c = ctx, .src = q_t, .qo = qi_t, .so = qs_t }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn nax_attn_q8_quant (S=512, H=16, D=256)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
        // Also quantize K once before timing prefill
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
        writePrefillCfg(cfg_t, try attn.int8.packNaxPrefillQ8Cfg(q_t.facts(), k_t.facts(), v_t.facts(), opts));
        const ArmPfQ8 = struct {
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
        if (runStandaloneOrLog("attn nax_prefill_int8_dk256_wn2 (S=512, H=16, D=256)", ArmPfQ8{ .c = ctx, .q = q_t, .k = k_t, .v = v_t, .sinks = sinks_t, .si = st_in, .cfg = cfg_t, .qi = qi_t, .ki = ki_t, .qs_t = qs_t, .ks_t = ks_t, .o = out_t, .so = st_out, .opts = opts }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn nax_prefill_int8_dk256_wn2 (S=512, H=16, D=256)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
    }

    // 11-12) int8_row_quant + qsa_score_int8 (S=512, NB=512, H_IDX=4, D_IDX=128)
    {
        try arena.reset();
        const S: u32 = 512;
        const NB: u32 = 512;
        const H_IDX: u32 = 4;
        const D_IDX: u32 = 128;

        const q_bf = try arena.allocTensor(&.{ H_IDX, S, D_IDX }, .bfloat16);
        const k_bf = try arena.allocTensor(&.{ NB, D_IDX }, .bfloat16);
        const q_i8 = try arena.allocTensor(&.{ H_IDX, S, D_IDX }, .int8);
        const k_i8 = try arena.allocTensor(&.{ NB, D_IDX }, .int8);
        const q_sc = try arena.allocTensor(&.{ H_IDX, S }, .float32);
        const k_sc = try arena.allocTensor(&.{NB}, .float32);
        const sc_o = try arena.allocTensor(&.{ S, NB }, .float32);
        fillBf16(q_bf.hostSlice(u16).?, 0xC501, 0.6);
        fillBf16(k_bf.hostSlice(u16).?, 0xC502, 0.6);

        const ArmRowQ = struct {
            c: *qs.Context, src: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeInt8RowQuant(self.c.dev, &self.c.pipelines, &enc, .{ .src = self.src, .q_out = self.qo, .s_out = self.so });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("attn int8_row_quant (4x512x128)", ArmRowQ{ .c = ctx, .src = q_bf, .qo = q_i8, .so = q_sc }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn int8_row_quant (4x512x128)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
        // Quantize k_bf once before scoring
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{ .src = k_bf, .q_out = k_i8, .s_out = k_sc });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ArmQsaI8 = struct {
            c: *qs.Context, qi: qs.Tensor, ki: qs.Tensor, qs_t: qs.Tensor, ks_t: qs.Tensor, o: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeQsaScoreInt8(self.c.dev, &self.c.pipelines, &enc, .{ .q_idx = self.qi, .k_pool = self.ki, .q_scale = self.qs_t, .k_scale = self.ks_t, .scores = self.o }, .{ .blk_size = 4, .q_offset = 0, .is_causal = true });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runStandaloneOrLog("attn qsa_score_int8 (S=512, NB=512, H=4, D=128)", ArmQsaI8{ .c = ctx, .qi = q_i8, .ki = k_i8, .qs_t = q_sc, .ks_t = k_sc, .o = sc_o }, err_count)) |us| {
            try appendAndPrintStandalone(standalone_rows, std.testing.allocator, .{ .name = "attn qsa_score_int8 (S=512, NB=512, H=4, D=128)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
        }
    }
}

test "turbonax-pr33 delta: fixed 5 kernels + served V=248320 + 12 Qwen4 graphs" {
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
    var standalone_rows: std.ArrayList(StandaloneRow) = .empty;
    defer standalone_rows.deinit(std.testing.allocator);
    var err_count: usize = 0;
    const MIN_RATIO: f64 = 0.95;

    // 1. Fixed q4_g64_row_inv (all M=1,4,8,12,16 bf16 + M=16 f16/f32)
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
                    _ = try bf16.q4_row_inv.encode(self.c.dev, &self.c.pipelines, &enc, .{ .x_in = self.x, .w_q = self.wq, .scales = self.sc, .biases = self.bi, .y_out = self.y });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "nax_bf16 q4_g64_row_inv_bf16 (M={d}, 2048x2048)", .{M});
            if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_bf, .x = x, .wq = wq, .sc = sc, .bi = bi, .y = y1, .m = M }, B{ .c = &ctx, .x = x, .wq = wq, .sc = sc, .bi = bi, .y = y2 }, &err_count)) |res| {
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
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
                    _ = try bf16.q4_row_inv.encode(self.c.dev, &self.c.pipelines, &enc, .{ .x_in = self.x, .w_q = self.wq, .scales = self.sc, .biases = self.bi, .y_out = self.y });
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

    // 2. Fixed LM-Head HINT8 & Q4-G64 Argmax at BOTH V=16384 AND served V=248320
    {
        const V1S6P = extern struct { m: u32, vocab: u32, k: u32, n_tot: u32, num_tgs: u32, has_mask: u32, sc: u32, isc: u32 };
        const pso_s6 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step6_hint8_block_argmax", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const pso_s10 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step10_q4_g64_block_argmax", .msl_source = V1_LM_HEAD_ARGMAX_SRC, .math_mode = .mlx_safe });
        const K: u32 = 2048;
        const NB: u32 = K / 256;

        for ([_]u32{ 16384, 248320 }) |V| {
            const ntg_h8: u32 = (V + 15) / 16;
            const ntg_q4: u32 = (V + 31) / 32;

            // HINT8 M=1,4,8,16 (allocate wq/ws once per vocab size so V=248320 is fast)
            try arena.reset();
            const wq = try arena.allocTensor(&.{ @intCast(V), K }, .int8);
            const ws = try arena.allocTensor(&.{ NB, @intCast(V) }, .float32);
            const mask = try arena.allocTensor(&.{1}, .uint8);
            fillI8(wq.hostSlice(i8).?, 0x7200 + V);
            fillPosF32(ws.hostSlice(f32).?, 0x7300 + V, 0.004, 0.015);
            mask.hostSlice(u8).?[0] = 0;

            const x16 = try arena.allocTensor(&.{ 16, K }, .bfloat16);
            fillBf16(x16.hostSlice(u16).?, 0x7100 + V, 0.5);
            const v1_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .float32);
            const i1_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .int32);
            const v2_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .float32);
            const i2_16 = try arena.allocTensor(&.{ 16, @intCast(ntg_h8) }, .int32);

            for ([_]u32{ 1, 4, 8, 16 }) |M| {
                const x = try qs.Tensor.initContiguous(x16.mtl_buf, x16.byte_offset, x16.host_ptr, &.{ @intCast(M), K }, .bfloat16);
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
                const label = try std.fmt.allocPrint(label_alloc, "nax_int8 lm_head_hint8_argmax (M={d}, V={d})", .{ M, V });
                if (runPairedOrLog(label, A{ .c = &ctx, .pso = pso_s6, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v1, .oi = idx1, .m = M, .v = V, .ntg = ntg_h8 }, B{ .c = &ctx, .x = x, .wq = wq, .ws = ws, .mk = mask, .ov = v2, .oi = idx2, .v = V }, &err_count)) |res| {
                    const bad = diffF32(v1.hostSlice(f32).?, v2.hostSlice(f32).?) + diffI32(idx1.hostSlice(i32).?, idx2.hostSlice(i32).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }

            // Q4-G64 M=16
            try arena.reset();
            const M: u32 = 16;
            const xq4 = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const wq4 = try arena.allocTensor(&.{ @intCast(V), K / 2 }, .uint8);
            const ws4 = try arena.allocTensor(&.{ @intCast(V), K / 64 }, .float16);
            const mk4 = try arena.allocTensor(&.{1}, .uint8);
            const qv1 = try arena.allocTensor(&.{ M, @intCast(ntg_q4) }, .float32);
            const qi1 = try arena.allocTensor(&.{ M, @intCast(ntg_q4) }, .int32);
            const qv2 = try arena.allocTensor(&.{ M, @intCast(ntg_q4) }, .float32);
            const qi2 = try arena.allocTensor(&.{ M, @intCast(ntg_q4) }, .int32);
            fillBf16(xq4.hostSlice(u16).?, 0x7401 + V, 0.5);
            @memset(wq4.hostSlice(u8).?, 0x5A);
            @memset(ws4.hostSlice(u16).?, 0x2C00);
            mk4.hostSlice(u8).?[0] = 0;

            const AQ = struct {
                c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, v: u32, ntg: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1S6P{ .m = M, .vocab = self.v, .k = K, .n_tot = self.v, .num_tgs = self.ntg, .has_mask = 0, .sc = 0, .isc = 0 };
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
            const qlabel = try std.fmt.allocPrint(label_alloc, "nax_int8 lm_head_q4_g64_argmax (M=16, V={d})", .{V});
            if (runPairedOrLog(qlabel, AQ{ .c = &ctx, .pso = pso_s10, .x = xq4, .wq = wq4, .ws = ws4, .mk = mk4, .ov = qv1, .oi = qi1, .v = V, .ntg = ntg_q4 }, BQ{ .c = &ctx, .x = xq4, .wq = wq4, .ws = ws4, .mk = mk4, .ov = qv2, .oi = qi2, .v = V }, &err_count)) |res| {
                const bad = diffF32(qv1.hostSlice(f32).?, qv2.hostSlice(f32).?) + diffI32(qi1.hostSlice(i32).?, qi2.hostSlice(i32).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = qlabel, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }
    }

    // 3. Fixed moe_router_prefill_i8 (M=512, E=256)
    {
        try arena.reset();
        const V1Mode35P = extern struct { m: u32 };
        const pso_m35 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode35_router_prefill_i8_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const M: u32 = 512;
        const K: u32 = 2048;
        const E: u32 = 256;
        const TOPK: u32 = 8;
        const NB: u32 = K / 256;
        const xq = try arena.allocTensor(&.{ M, K }, .int8);
        const xs = try arena.allocTensor(&.{ NB, M }, .float32);
        const wq = try arena.allocTensor(&.{ E, K }, .int8);
        const ws = try arena.allocTensor(&.{ NB, E }, .float32);
        const wsg = try arena.allocTensor(&.{K}, .float32);
        const ind1 = try arena.allocTensor(&.{M * TOPK}, .uint32);
        const s1 = try arena.allocTensor(&.{M * TOPK}, .bfloat16);
        const g1 = try arena.allocTensor(&.{M}, .bfloat16);
        const ind2 = try arena.allocTensor(&.{M * TOPK}, .uint32);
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
        if (runPairedOrLog("nax_int8 moe_router_prefill_i8 (M=512, E=256)", A{ .c = &ctx, .pso = pso_m35, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .wsg = wsg, .i = ind1, .s = s1, .g = g1 }, B{ .c = &ctx, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .wsg = wsg, .i = ind2, .s = s2, .g = g2 }, &err_count)) |rm| {
            const bad = diffU32(ind1.hostSlice(u32).?, ind2.hostSlice(u32).?) + diffU16(s1.hostSlice(u16).?, s2.hostSlice(u16).?) + diffU16(g1.hostSlice(u16).?, g2.hostSlice(u16).?);
            try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_router_prefill_i8 (M=512, E=256)", .v1_us = rm.arm_a_us, .v2_us = rm.arm_b_us, .ratio = rm.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
        }
    }

    // 4. Fixed qsa_k43_score_decode_pooled (B=8, W=4, NB=512)
    {
        try arena.reset();
        const V1K43P = extern struct { max_rows: u32 };
        const pso_k43 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_k43_score_decode_pooled", .msl_source = V1_DET_I32_QSA_K43_SRC, .math_mode = .mlx_safe });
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
        if (runPairedOrLog("attn qsa_k43_score_decode_pooled (B=8, W=4, NB=512)", AK{ .c = &ctx, .pso = pso_k43, .q = q_bat, .kr = kraw_bat, .pk = pooled_k_pool, .rt = raw_tail_pool, .kn = knorm_b, .g = gids_b, .vf = vflags_b, .sr = slot_rows, .mb = meta_b, .dp = dep_in, .o = o1 }, BK{ .c = &ctx, .q = q_bat, .kr = kraw_bat, .pk = pooled_k_pool, .rt = raw_tail_pool, .kn = knorm_b, .g = gids_b, .vf = vflags_b, .sr = slot_rows, .mb = meta_b, .dp = dep_in, .o = o2 }, &err_count)) |rk| {
            try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "attn qsa_k43_score_decode_pooled (B=8, W=4, NB=512)", .v1_us = rk.arm_a_us, .v2_us = rk.arm_b_us, .ratio = rk.ratio, .mismatches = diffF32(o1.hostSlice(f32).?, o2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
        }
    }

    // 5. Re-timed MOE-19 hint4l_g16_m8_unpack against verbatim 2-branch v1 production baseline
    {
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
                try enc.setTensorReadOnly(self.ms, 2);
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

    // 6. All 12 newly timed Qwen4 graphs (4 nax_bf16 oq4e MoE + 8 attn QSA/INT8 prefill)
    try runTwelveQwen4ServedGraphs(&ctx, &arena, &standalone_rows, &err_count);

    printGateTable("turbonax-pr33 Delta Gate: Fixed 5 Kernels + Served V=248320 (>= 0.95x, 0-ULP)", rows.items);
    std.debug.print("=== Newly Timed 12 Qwen4 Served Graphs (4 nax_bf16 MoE + 8 attn QSA/INT8) ===\n", .{});
    for (standalone_rows.items) |sr| {
        std.debug.print("  {s:<52} | v2={d:8.1} us | calls={d}\n", .{ sr.name, sr.v2_us, sr.calls });
    }
    std.debug.print("\ntimed {d} of 125 (untimed={d})\n", .{ TIMED_GRAPH_IDS.len, 125 - TIMED_GRAPH_IDS.len });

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
