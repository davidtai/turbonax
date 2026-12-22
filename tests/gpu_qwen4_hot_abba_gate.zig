// SPDX-License-Identifier: Apache-2.0
//! Complete Qwen4 Hot-Graph Paired A/B/B/A Speed & 0-ULP Gate for TurboNAX v2.
//!
//! Designed for Apple10 GPU execution:
//!   1. Paired v2-vs-v1 A/B/B/A microbenchmarks across EVERY hot Qwen4 graph with a verbatim v1
//!      baseline at real decode/verify (`M=1, 4, 8, 12, 16, 32`) and prefill (`M=512`) shapes,
//!      printing per-kernel `v1 (us)`, `v2 (us)`, `ratio (v1/v2)`, `mismatches`, `calls`, `status`,
//!      and explicitly listing EVERY kernel with `ratio < 0.99x` (hard fail-closed gate: `>= 0.95x`).
//!   2. Explicit served shapes for Row 2 (`nax_int8_gemv_i8_b256f_m4_bf16`) and ALL 5 newly-ported
//!      served QSA kernels (`v1_qsa_served.metal` vs `turbonax_attn`) + `int8_row_quant`.
//!   3. Direct M=4, 8, 12, 16, 32 cost measurement of v2 exact `HcMixCore` (and full exact non-tile-split
//!      v2 HC read composition) against verbatim v1 small-M NAX HC read (`HC_MODE 25 + HC_MODE 24`).
//!   4. Complete 57-graph accounting (`14 + 21 + 9 + 13 = 57`) verifying ALL 28 served graphs are
//!      covered and every paired gate passes with 0 mismatches and `>= 0.95x`.

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");

// Verbatim v1 Metal 4.0 reference shaders
const V1_NAX_BF16_NT_SRC = @embedFile("v1_baselines/v1_nax_bf16_nt.metal");
const V1_W8A8_B256F_SRC = @embedFile("v1_baselines/v1_w8a8_b256f.metal");
const V1_HINT8_GEMV_SRC = @embedFile("v1_baselines/v1_hint8_gemv.metal");
const V1_QWEN4_SRC = @embedFile("v1_baselines/v1_qwen4_gdn_hc_ple.metal");
const V1_QSA_SRC = @embedFile("v1_baselines/v1_qsa_score_topk.metal");
const V1_QSA_SERVED_SRC = @embedFile("v1_baselines/v1_qsa_served.metal");
const V1_Q4_ROW_INV_SRC = @embedFile("v1_baselines/v1_q4_g64_row_inv.metal");
const V1_SIGTAB_GATES_SRC = @embedFile("v1_baselines/v1_sigtab_gates.metal");
const V1_MOE19_EPI01_SRC = @embedFile("v1_baselines/v1_hint4l_unpack_and_epi01.metal");
const V1_EPI_1_3_4_9_SRC = @embedFile("v1_baselines/v1_epi_1_3_4_9.metal");
const V1_MOE_ROUTERS_SRC = @embedFile("v1_baselines/v1_moe_routers_and_pair_tiles.metal");
const V1_DET_I32_QSA_K43_SRC = @embedFile("v1_baselines/v1_det_i32_and_qsa_k43.metal");
const V1_HC_SMALLM_NAX_SRC = @embedFile("v1_baselines/v1_hc_smallm_nax.metal");
const V1_ATTN_INT8_Q8_SRC = @embedFile("v1_baselines/v1_attn_int8_q8.metal");

// Verbatim TurboNAX v1 `25b193e:src/w8a8/hint8_gemv.metal` (`HINT8_STEP == 1`) pure H256 rotation.
const V1_STEP1_H256_ROT_SRC =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\static inline float v1_lm_splitmix_sign(size_t idx) {
    \\    ulong z = ulong(idx) + 0x9E3779B97F4A7C15ul;
    \\    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    \\    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    \\    z = z ^ (z >> 31);
    \\    return (z & 1ul) != 0ul ? -1.0f : 1.0f;
    \\}
    \\struct V1H256RotParams { uint m_rows; uint k_dim; };
    \\template <typename OT>
    \\static inline void v1_step1_h256_rot_body(
    \\    const device bfloat* x, device OT* x_rot, constant V1H256RotParams& p,
    \\    uint3 tgid, uint sgi, uint lane
    \\) {
    \\    constexpr int NSG = 4; constexpr int H_BLK = 256; constexpr int RR = 8;
    \\    const int M = int(p.m_rows); const int K = int(p.k_dim);
    \\    const int nb = K / H_BLK;
    \\    const int seg = int(tgid.x) * NSG + int(sgi);
    \\    const int m = int(tgid.y);
    \\    if (seg >= nb || m >= M) return;
    \\    const size_t row = size_t(m) * size_t(K);
    \\    const int k0 = seg * H_BLK + int(lane) * RR;
    \\    float v[RR];
    \\#pragma clang loop unroll(full)
    \\    for (int r = 0; r < RR; ++r) v[r] = float(x[row + size_t(k0 + r)]) * v1_lm_splitmix_sign(size_t(k0 + r));
    \\#pragma clang loop unroll(full)
    \\    for (int bit = 1; bit < H_BLK; bit <<= 1) {
    \\        if (bit < RR) {
    \\#pragma clang loop unroll(full)
    \\            for (int r = 0; r < RR; ++r) {
    \\                if ((r & bit) == 0) {
    \\                    const float p0 = v[r]; const float q2 = v[r + bit];
    \\                    v[r] = p0 + q2; v[r + bit] = p0 - q2;
    \\                }
    \\            }
    \\        } else {
    \\            const ushort lb = ushort(bit / RR);
    \\#pragma clang loop unroll(full)
    \\            for (int r = 0; r < RR; ++r) {
    \\                const float o = simd_shuffle_xor(v[r], lb);
    \\                v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
    \\            }
    \\        }
    \\    }
    \\    const float c = 0.0625f;
    \\#pragma clang loop unroll(full)
    \\    for (int r = 0; r < RR; ++r) v[r] *= c;
    \\#pragma clang loop unroll(full)
    \\    for (int r = 0; r < RR; r += 2) {
    \\        *(device vec<OT, 2>*)(x_rot + row + size_t(k0 + r)) = vec<OT, 2>(OT(v[r]), OT(v[r + 1]));
    \\    }
    \\}
    \\kernel void v1_step1_h256_rot_bf16(
    \\    const device bfloat* x [[buffer(0)]], device bfloat* x_rot [[buffer(1)]],
    \\    constant V1H256RotParams& p [[buffer(2)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) { v1_step1_h256_rot_body<bfloat>(x, x_rot, p, tgid, sgi, lane); }
    \\kernel void v1_step1_h256_rot_f16(
    \\    const device bfloat* x [[buffer(0)]], device half* x_rot [[buffer(1)]],
    \\    constant V1H256RotParams& p [[buffer(2)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint sgi [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) { v1_step1_h256_rot_body<half>(x, x_rot, p, tgid, sgi, lane); }
;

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

// Exact 28 served Qwen4 graphs (12 nax_int8 + 9 qwen4 + 7 attn = 28).
// Every single one is executed and verified in the hot A/B/B/A gate.
const SERVED_GRAPH_IDS = [_][]const u8{
    // nax_int8 (12 served)
    "nax_int8_gemv_i8_b256f_m1_bf16",
    "nax_int8_gemv_i8_b256f_m4_bf16",
    "nax_int8_gemm_i8_b256f_bf16",
    "nax_int8_narrow_m16_bn64_bf16",
    "nax_int8_moe_router_decode_bf16",
    "nax_int8_moe_router_prefill_i8_bf16",
    "nax_int8_hint4l_g16_m8_unpack_i8",
    "nax_int8_moe_i8_b256f_bf16",
    "nax_int8_moe_i8_b256f_scatter_det5",
    "nax_int8_moe_det5_hash_build",
    "nax_int8_moe_det5_finalize_shared_bf16",
    "nax_int8_moe_det5_finalize_bf16",
    // qwen4 (9 served)
    "qwen4_int8_h256_rot_bf16",
    "qwen4_int8_h256_rot_f16",
    "qwen4_int8_attn_gate_mul_rot_bf16",
    "qwen4_int8_strided_attn_gate_quant",
    "qwen4_int8_gdn_norm_gate_quant",
    "qwen4_int8_h256_rot_quant",
    "qwen4_hc_mix",
    "qwen4_ple_conv",
    "qwen4_gdn_chunk_inplace",
    // attn (7 served)
    "int8_row_quant",
    "qsa_score_int8",
    "qsa_select_topk",
    "qsa_score_decode_pooled_bf16",
    "qsa_tree_decode_batch_bf16",
    "qsa_gather_decode_partial_bf16",
    "qsa_gather_decode_merge_bf16",
};

// All graphs timed in this file: all 28 served graphs + 15 undispatched qwen4-required hot graphs (43 of 57).
const TIMED_GRAPH_IDS = SERVED_GRAPH_IDS ++ [_][]const u8{
    // nax_bf16 (7 hot undispatched qwen4-required graphs paired vs verbatim v1)
    "nax_bf16_q4_g64_row_inv_bf16",
    "nax_bf16_q4_g64_row_inv_f16",
    "nax_bf16_q4_g64_row_inv_f32",
    "nax_bf16_sigtab_sigmoid_gate_mul_bf16",
    "nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16",
    "nax_bf16_sigtab_swiglu_bf16",
    "nax_bf16_sigtab_swiglu_joined_bf16",
    // nax_int8 (6 undispatched qwen4-required graphs)
    "nax_int8_moe_router_decode_f32",
    "nax_int8_moe_det_i32_finalize_bf16",
    "nax_int8_moe_det_i32_finalize_shared_bf16",
    "nax_int8_moe_i8_b256f_scatter_det_i32",
    "nax_int8_moe_hint4l_g16_scatter_det_i32",
    "nax_int8_moe_hint4l_g16_scatter_det5",
    // qwen4 (2 undispatched qwen4-required graphs)
    "qwen4_int8_gdn_norm_gate_rot_bf16",
    "qwen4_int8_rms_norm_rot_bf16",
};

fn isServedId(id: []const u8) bool {
    for (SERVED_GRAPH_IDS) |sid| {
        if (std.mem.eql(u8, sid, id)) return true;
    }
    return false;
}

fn markServed(covered: *[SERVED_GRAPH_IDS.len]bool, id: []const u8) void {
    for (SERVED_GRAPH_IDS, 0..) |sid, idx| {
        if (std.mem.eql(u8, sid, id)) {
            covered[idx] = true;
            return;
        }
    }
    unreachable;
}

fn isTimedId(id: []const u8) bool {
    for (TIMED_GRAPH_IDS) |tid| {
        if (std.mem.eql(u8, tid, id)) return true;
    }
    return false;
}

fn untimedReason(id: []const u8) []const u8 {
    if (isServedId(id)) return "SERVED_MISSING";
    return "undispatched";
}

comptime {
    @setEvalBranchQuota(200_000);
    // Exact 57-graph catalog: 14 (nax_bf16) + 21 (nax_int8) + 9 (attn) + 13 (qwen4) = 57.
    if (bf16.graphs.GRAPHS.len != 14) @compileError("expected 14 nax_bf16 graphs");
    if (int8.graphs.GRAPHS.len != 21) @compileError("expected 21 nax_int8 graphs");
    if (attn.graphs.GRAPHS.len != 9) @compileError("expected 9 attn graphs");
    if (qwen4.graphs.GRAPHS.len != 13) @compileError("expected 13 qwen4 graphs");
    const total = bf16.graphs.GRAPHS.len + int8.graphs.GRAPHS.len + attn.graphs.GRAPHS.len + qwen4.graphs.GRAPHS.len;
    if (total != 57) @compileError("expected 57 total graphs across 4 groups");
    if (SERVED_GRAPH_IDS.len != 28) @compileError("expected exactly 28 served graphs");
    for (TIMED_GRAPH_IDS, 0..) |tid, i| {
        for (TIMED_GRAPH_IDS[i + 1 ..]) |other| {
            if (std.mem.eql(u8, tid, other)) @compileError("duplicate TIMED_GRAPH_IDS entry: " ++ tid);
        }
        var found = false;
        for (bf16.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (int8.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (attn.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        for (qwen4.graphs.GRAPHS) |e| if (std.mem.eql(u8, e.graph.single.id(), tid)) { found = true; };
        if (!found) @compileError("TIMED_GRAPH_IDS entry not found in 57-graph catalog: " ++ tid);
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

test "v2-vs-v1 Qwen4 complete hot-graph paired A/B/B/A gate + HcMix vs v1 small-M NAX cost + 57-graph accounting" {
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
    var served_covered: [SERVED_GRAPH_IDS.len]bool = @splat(false);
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
            markServed(&served_covered, "nax_int8_hint4l_g16_m8_unpack_i8");
            try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 hint4l_g16_m8_unpack (MOE-19, 256x2048)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffI8(y1.hostSlice(i8).?, y2.hostSlice(i8).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
        }
    }

    // C2) Wave-31B GEMV M=1 + Row 2 M=4 explicit served shapes (2048/4096/12288 x 2048 + 4096x4096)
    //     + Dense INT8 B256F GEMM (M=512, 4096x2048)
    {
        try runRow2GemvAndDenseInt8Gates(&ctx, &arena, label_alloc, &rows, &served_covered, &err_count, MIN_RATIO);
    }

    // C4) MoE Routers MODE 27 (M=1,4,8,12,16 bf16 + M=16 f32), MODE 35 (M=512),
    //     DET_I32=2 Finalize (M=32, 512), AND Served DET_I32=5 HashBuild + Finalize (M=512)
    {
        const V1Mode35P = extern struct { m: u32 };
        const V1DetP = extern struct { m: u32, k: u32 };
        const pso_m27_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode27_router_decode_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m27_f32 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode27_router_decode_f32", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
        const pso_m35 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_mode35_router_prefill_i8_bf16", .msl_source = V1_MOE_ROUTERS_SRC, .math_mode = .mlx_safe });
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
                markServed(&served_covered, "nax_int8_moe_router_decode_bf16");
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
                markServed(&served_covered, "nax_int8_moe_router_prefill_i8_bf16");
                const bad = diffU32(p_idx1.hostSlice(u32).?, p_idx2.hostSlice(u32).?) + diffU16(s1.hostSlice(u16).?, s2.hostSlice(u16).?) + diffU16(g1.hostSlice(u16).?, g2.hostSlice(u16).?);
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_router_prefill_i8 (M=512, E=256)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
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
                markServed(&served_covered, "nax_int8_moe_det5_hash_build");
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
                    markServed(&served_covered, "nax_int8_moe_det5_finalize_bf16");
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
                    markServed(&served_covered, "nax_int8_moe_det5_finalize_shared_bf16");
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "nax_int8 moe_det5_finalize_shared (M=512, K=2048)", .v1_us = rs.arm_a_us, .v2_us = rs.arm_b_us, .ratio = rs.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // D. qwen4 Fwht256BlockCore epilogues (EPI-01, EPI=1/3/4/9, h256_rot bf16+f16)
    //    + GdnChunk + HcMix + PleConv + QSA K43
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
        const pso_h2_bf = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step1_h256_rot_bf16", .msl_source = V1_STEP1_H256_ROT_SRC, .math_mode = .mlx_safe });
        const pso_h2_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_step1_h256_rot_f16", .msl_source = V1_STEP1_H256_ROT_SRC, .math_mode = .mlx_safe });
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
                markServed(&served_covered, "qwen4_int8_gdn_norm_gate_quant");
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
                markServed(&served_covered, "qwen4_int8_attn_gate_mul_rot_bf16");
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
                markServed(&served_covered, "qwen4_int8_strided_attn_gate_quant");
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 epi4_strided_attn_gate_quant (M=512, H=16)", .v1_us = r4.arm_a_us, .v2_us = r4.arm_b_us, .ratio = r4.ratio, .mismatches = diffI8(q1.hostSlice(i8).?, q2.hostSlice(i8).?) + diffF32(s1.hostSlice(f32).?, s2.hostSlice(f32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // EPI=9 rms_norm_rot_bf16 (M=16, D=2048) & h256_rot_{bf16,f16} (M=16, K=2048)
        {
            try arena.reset();
            const M: u32 = 16;
            const D: u32 = 2048;
            const eps: f32 = 1e-6;
            const x = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const nw = try arena.allocTensor(&.{D}, .bfloat16);
            const o1 = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const o2 = try arena.allocTensor(&.{ M, D }, .bfloat16);
            const o1_f16 = try arena.allocTensor(&.{ M, D }, .float16);
            const o2_f16 = try arena.allocTensor(&.{ M, D }, .float16);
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
                markServed(&served_covered, "qwen4_int8_h256_rot_bf16");
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 h256_rot_bf16 (M=16, K=2048)", .v1_us = rh.arm_a_us, .v2_us = rh.arm_b_us, .ratio = rh.ratio, .mismatches = diffU16(o1.hostSlice(u16).?, o2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
            if (runPairedOrLog("qwen4 h256_rot_f16 (M=16, K=2048)", AH{ .c = &ctx, .pso = pso_h2_f16, .x = x, .o = o1_f16 }, BH{ .c = &ctx, .x = x, .o = o2_f16 }, &err_count)) |rhf| {
                markServed(&served_covered, "qwen4_int8_h256_rot_f16");
                try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 h256_rot_f16 (M=16, K=2048)", .v1_us = rhf.arm_a_us, .v2_us = rhf.arm_b_us, .ratio = rhf.ratio, .mismatches = diffU16(o1_f16.hostSlice(u16).?, o2_f16.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
            }
        }

        // Served qwen4 GdnChunkInplace, HcMix, PleConv paired vs verbatim V1_QWEN4_SRC
        {
            const V1GdnP = extern struct { b_cnt: u32, seq_len: u32, hk: u32, hv: u32, dk: u32, dv: u32 };
            const V1HcP = extern struct { m_rows: u32, hc: u32, hidden: u32, eps: f32 };
            const V1PleP = extern struct { b_cnt: u32, seq_len: u32, c_tot: u32, k_size: u32, dilation: u32, has_prev: u32 };
            const pso_gdn = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qwen4_gdn_chunk", .msl_source = V1_QWEN4_SRC, .math_mode = .fast });
            const pso_hc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qwen4_hc_mix", .msl_source = V1_QWEN4_SRC, .math_mode = .fast });
            const pso_ple = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qwen4_ple_conv", .msl_source = V1_QWEN4_SRC, .math_mode = .fast });

            // GdnChunkInplace (B=1, S=16, HK=16, HV=32, DK=128, DV=128)
            {
                try arena.reset();
                const B_G: u32 = 1;
                const S_G: u32 = 16;
                const HK_G: u32 = 16;
                const HV_G: u32 = 32;
                const DK_G: u32 = 128;
                const DV_G: u32 = 128;
                const q_g = try arena.allocTensor(&.{ B_G, S_G, HK_G, DK_G }, .bfloat16);
                const k_g = try arena.allocTensor(&.{ B_G, S_G, HK_G, DK_G }, .bfloat16);
                const v_g = try arena.allocTensor(&.{ B_G, S_G, HV_G, DV_G }, .bfloat16);
                const g_g = try arena.allocTensor(&.{ B_G, S_G, HV_G }, .float32);
                const b_g = try arena.allocTensor(&.{ B_G, S_G, HV_G }, .float32);
                const st_init = try arena.allocTensor(&.{ B_G, HV_G, DK_G, DV_G }, .float32);
                const st1 = try arena.allocTensor(&.{ B_G, HV_G, DK_G, DV_G }, .float32);
                const st2 = try arena.allocTensor(&.{ B_G, HV_G, DK_G, DV_G }, .float32);
                const y1 = try arena.allocTensor(&.{ B_G, S_G, HV_G, DV_G }, .bfloat16);
                const y2 = try arena.allocTensor(&.{ B_G, S_G, HV_G, DV_G }, .bfloat16);
                fillBf16(q_g.hostSlice(u16).?, 0x9401, 0.35);
                fillBf16(k_g.hostSlice(u16).?, 0x9402, 0.35);
                fillBf16(v_g.hostSlice(u16).?, 0x9403, 0.35);
                fillPosF32(g_g.hostSlice(f32).?, 0x9404, -0.5, -0.05);
                fillPosF32(b_g.hostSlice(f32).?, 0x9405, 0.05, 0.4);
                fillF32(st_init.hostSlice(f32).?, 0x9406, 0.2);
                @memcpy(st1.hostSlice(f32).?, st_init.hostSlice(f32).?);
                @memcpy(st2.hostSlice(f32).?, st_init.hostSlice(f32).?);

                const AG = struct {
                    c: *qs.Context, pso: qs.Pipeline, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, g: qs.Tensor, b: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1GdnP{ .b_cnt = B_G, .seq_len = S_G, .hk = HK_G, .hv = HV_G, .dk = DK_G, .dv = DV_G };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.q, 0);
                        try enc.setTensorReadOnly(self.k, 1);
                        try enc.setTensorReadOnly(self.v, 2);
                        try enc.setTensorReadOnly(self.g, 3);
                        try enc.setTensorReadOnly(self.b, 4);
                        try enc.setTensor(self.st, 5);
                        try enc.setTensor(self.y, 6);
                        try enc.setValue(V1GdnP, &p, 7);
                        try enc.dispatchThreadgroups(.{ ceilDiv(DV_G, 4), HV_G, B_G }, .{ 128, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BG = struct {
                    c: *qs.Context, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, g: qs.Tensor, b: qs.Tensor, st: qs.Tensor, y: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try qwen4.shared.encodeGdnChunk(self.c.dev, &self.c.pipelines, &enc, .{
                            .q_in = self.q, .k_in = self.k, .v_in = self.v, .g_in = self.g, .beta_in = self.b, .state_io = self.st, .y_out = self.y,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                if (runPairedOrLog("qwen4 gdn_chunk_inplace (S=16, HV=32, D=128)", AG{ .c = &ctx, .pso = pso_gdn, .q = q_g, .k = k_g, .v = v_g, .g = g_g, .b = b_g, .st = st1, .y = y1 }, BG{ .c = &ctx, .q = q_g, .k = k_g, .v = v_g, .g = g_g, .b = b_g, .st = st2, .y = y2 }, &err_count)) |rg| {
                    // Fresh 1-step equivalence check from identical initial state
                    @memcpy(st1.hostSlice(f32).?, st_init.hostSlice(f32).?);
                    @memcpy(st2.hostSlice(f32).?, st_init.hostSlice(f32).?);
                    _ = try (AG{ .c = &ctx, .pso = pso_gdn, .q = q_g, .k = k_g, .v = v_g, .g = g_g, .b = b_g, .st = st1, .y = y1 }).run();
                    _ = try (BG{ .c = &ctx, .q = q_g, .k = k_g, .v = v_g, .g = g_g, .b = b_g, .st = st2, .y = y2 }).run();
                    markServed(&served_covered, "qwen4_gdn_chunk_inplace");
                    const bad = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?) + diffF32(st1.hostSlice(f32).?, st2.hostSlice(f32).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 gdn_chunk_inplace (S=16, HV=32, D=128)", .v1_us = rg.arm_a_us, .v2_us = rg.arm_b_us, .ratio = rg.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }

            // HcMix (M=128, HC=4, D=2048)
            {
                try arena.reset();
                const M_H: u32 = 128;
                const HC_H: u32 = 4;
                const D_H: u32 = 2048;
                const EPS_H: f32 = 1e-6;
                const h_in = try arena.allocTensor(&.{ M_H, HC_H, D_H }, .bfloat16);
                const br = try arena.allocTensor(&.{ M_H, D_H }, .bfloat16);
                const inj = try arena.allocTensor(&.{ M_H, HC_H }, .bfloat16);
                const mxw = try arena.allocTensor(&.{ M_H, HC_H }, .float32);
                const nw = try arena.allocTensor(&.{ HC_H, D_H }, .bfloat16);
                const hn1 = try arena.allocTensor(&.{ M_H, HC_H, D_H }, .bfloat16);
                const mx1 = try arena.allocTensor(&.{ M_H, D_H }, .bfloat16);
                const hn2 = try arena.allocTensor(&.{ M_H, HC_H, D_H }, .bfloat16);
                const mx2 = try arena.allocTensor(&.{ M_H, D_H }, .bfloat16);
                fillBf16(h_in.hostSlice(u16).?, 0x9501, 0.6);
                fillBf16(br.hostSlice(u16).?, 0x9502, 0.5);
                fillBf16(inj.hostSlice(u16).?, 0x9503, 0.4);
                fillF32(mxw.hostSlice(f32).?, 0x9504, 0.5);
                fillBf16(nw.hostSlice(u16).?, 0x9505, 1.0);
                const AHC = struct {
                    c: *qs.Context, pso: qs.Pipeline, h: qs.Tensor, br: qs.Tensor, inj: qs.Tensor, mxw: qs.Tensor, nw: qs.Tensor, hn: qs.Tensor, mx: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1HcP{ .m_rows = M_H, .hc = HC_H, .hidden = D_H, .eps = EPS_H };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.h, 0);
                        try enc.setTensorReadOnly(self.br, 1);
                        try enc.setTensorReadOnly(self.inj, 2);
                        try enc.setTensorReadOnly(self.mxw, 3);
                        try enc.setTensorReadOnly(self.nw, 4);
                        try enc.setTensor(self.hn, 5);
                        try enc.setTensor(self.mx, 6);
                        try enc.setValue(V1HcP, &p, 7);
                        try enc.dispatchThreadgroups(.{ M_H, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BHC = struct {
                    c: *qs.Context, h: qs.Tensor, br: qs.Tensor, inj: qs.Tensor, mxw: qs.Tensor, nw: qs.Tensor, hn: qs.Tensor, mx: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try qwen4.shared.encodeHcMix(self.c.dev, &self.c.pipelines, &enc, .{
                            .h_in = self.h, .branch_out = self.br, .inj_w = self.inj, .mix_w = self.mxw, .norm_w = self.nw, .h_next = self.hn, .mixed_out = self.mx, .eps = EPS_H,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                if (runPairedOrLog("qwen4 hc_mix (M=128, HC=4, D=2048)", AHC{ .c = &ctx, .pso = pso_hc, .h = h_in, .br = br, .inj = inj, .mxw = mxw, .nw = nw, .hn = hn1, .mx = mx1 }, BHC{ .c = &ctx, .h = h_in, .br = br, .inj = inj, .mxw = mxw, .nw = nw, .hn = hn2, .mx = mx2 }, &err_count)) |rhc| {
                    markServed(&served_covered, "qwen4_hc_mix");
                    const bad = diffU16(hn1.hostSlice(u16).?, hn2.hostSlice(u16).?) + diffU16(mx1.hostSlice(u16).?, mx2.hostSlice(u16).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 hc_mix (M=128, HC=4, D=2048)", .v1_us = rhc.arm_a_us, .v2_us = rhc.arm_b_us, .ratio = rhc.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
            }

            // PleConv (B=1, S=64, C=2048, K=4, dil=1)
            {
                try arena.reset();
                const B_P: u32 = 1;
                const S_P: u32 = 64;
                const C_P: u32 = 2048;
                const K_P: u32 = 4;
                const DIL_P: u32 = 1;
                const SL_P: u32 = (K_P - 1) * DIL_P;
                const gvn = try arena.allocTensor(&.{ B_P, S_P, C_P }, .bfloat16);
                const pst = try arena.allocTensor(&.{ B_P, SL_P, C_P }, .bfloat16);
                const cw = try arena.allocTensor(&.{ C_P, K_P }, .bfloat16);
                const gv = try arena.allocTensor(&.{ B_P, S_P, C_P }, .bfloat16);
                const strm = try arena.allocTensor(&.{ B_P, S_P, C_P }, .bfloat16);
                const po1 = try arena.allocTensor(&.{ B_P, S_P, C_P }, .bfloat16);
                const ns1 = try arena.allocTensor(&.{ B_P, SL_P, C_P }, .bfloat16);
                const po2 = try arena.allocTensor(&.{ B_P, S_P, C_P }, .bfloat16);
                const ns2 = try arena.allocTensor(&.{ B_P, SL_P, C_P }, .bfloat16);
                fillBf16(gvn.hostSlice(u16).?, 0x9601, 0.5);
                fillBf16(pst.hostSlice(u16).?, 0x9602, 0.5);
                fillBf16(cw.hostSlice(u16).?, 0x9603, 0.5);
                fillBf16(gv.hostSlice(u16).?, 0x9604, 0.5);
                fillBf16(strm.hostSlice(u16).?, 0x9605, 0.5);
                const APL = struct {
                    c: *qs.Context, pso: qs.Pipeline, gvn: qs.Tensor, pst: qs.Tensor, cw: qs.Tensor, gv: qs.Tensor, strm: qs.Tensor, out: qs.Tensor, ns: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        const p = V1PleP{ .b_cnt = B_P, .seq_len = S_P, .c_tot = C_P, .k_size = K_P, .dilation = DIL_P, .has_prev = 1 };
                        enc.setPipeline(self.pso);
                        try enc.setTensorReadOnly(self.gvn, 0);
                        try enc.setTensorReadOnly(self.pst, 1);
                        try enc.setTensorReadOnly(self.cw, 2);
                        try enc.setTensorReadOnly(self.gv, 3);
                        try enc.setTensorReadOnly(self.strm, 4);
                        try enc.setTensor(self.out, 5);
                        try enc.setTensor(self.ns, 6);
                        try enc.setValue(V1PleP, &p, 7);
                        try enc.dispatchThreadgroups(.{ ceilDiv(C_P, 128), @max(S_P, SL_P), B_P }, .{ 128, 1, 1 });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                const BPL = struct {
                    c: *qs.Context, gvn: qs.Tensor, pst: qs.Tensor, cw: qs.Tensor, gv: qs.Tensor, strm: qs.Tensor, out: qs.Tensor, ns: qs.Tensor,
                    pub fn run(self: @This()) !f64 {
                        var cb = try self.c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try qwen4.shared.encodePleConv(self.c.dev, &self.c.pipelines, &enc, .{
                            .gvn_in = self.gvn, .prev_state = self.pst, .conv_w = self.cw, .gv_in = self.gv, .stream_in = self.strm, .out = self.out, .next_state = self.ns, .dilation = DIL_P, .has_prev = true,
                        });
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                };
                if (runPairedOrLog("qwen4 ple_conv (S=64, C=2048, K=4)", APL{ .c = &ctx, .pso = pso_ple, .gvn = gvn, .pst = pst, .cw = cw, .gv = gv, .strm = strm, .out = po1, .ns = ns1 }, BPL{ .c = &ctx, .gvn = gvn, .pst = pst, .cw = cw, .gv = gv, .strm = strm, .out = po2, .ns = ns2 }, &err_count)) |rpl| {
                    markServed(&served_covered, "qwen4_ple_conv");
                    const bad = diffU16(po1.hostSlice(u16).?, po2.hostSlice(u16).?) + diffU16(ns1.hostSlice(u16).?, ns2.hostSlice(u16).?);
                    try appendAndPrintRow(&rows, std.testing.allocator, .{ .name = "qwen4 ple_conv (S=64, C=2048, K=4)", .v1_us = rpl.arm_a_us, .v2_us = rpl.arm_b_us, .ratio = rpl.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = MIN_RATIO });
                }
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
                markServed(&served_covered, "qsa_score_decode_pooled_bf16");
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
    // F. Standalone v2 timings for remaining hot Qwen4 graphs (no separate v1 baseline)
    // ------------------------------------------------------------------------
    {
        // nax_int8 narrow_m16_bn64 at M=8, 16, 32 (2048x2048)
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
                markServed(&served_covered, "nax_int8_narrow_m16_bn64_bf16");
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = label, .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
        }

        // qwen4_int8_h256_rot_quant (M=512, K=2048)
        {
            try arena.reset();
            const M_Q: u32 = 512;
            const K_Q: u32 = 2048;
            const x_in = try arena.allocTensor(&.{ M_Q, K_Q }, .bfloat16);
            const q_out = try arena.allocTensor(&.{ M_Q, K_Q }, .int8);
            const s_out = try arena.allocTensor(&.{ K_Q / 256, M_Q }, .float32);
            fillBf16(x_in.hostSlice(u16).?, 0xF450, 0.5);
            const ArmRQ = struct {
                c: *qs.Context, x: qs.Tensor, qo: qs.Tensor, so: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try qwen4.int8.encodeH256RotQuant(self.c.dev, &self.c.pipelines, &enc, .{ .x_in = self.x, .q_out = self.qo, .s_out = self.so, .floor_s = 1e-20 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runStandaloneOrLog("qwen4 h256_rot_quant (M=512, K=2048)", ArmRQ{ .c = &ctx, .x = x_in, .qo = q_out, .so = s_out }, &err_count)) |us| {
                markServed(&served_covered, "qwen4_int8_h256_rot_quant");
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "qwen4 h256_rot_quant (M=512, K=2048)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
        }

        // MoE Stage-1 (nax_int8_moe_i8_b256f_bf16) + Stage-2 DET_I32=2 & DET_I32=5 scatter (M=32, E=8, N=2048, K=512)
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
            const y_s1 = try arena.allocTensor(&.{ TA, N }, .bfloat16);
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

            const ArmS1I8 = struct {
                c: *qs.Context, offs: qs.Tensor, toks: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try int8.dispatch.encodeMoe(self.c.dev, &self.c.pipelines, &enc, .{ .expert_offsets = self.offs, .token_indices = self.toks }, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .grouped_bf16, self.y, 1);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            if (runStandaloneOrLog("nax_int8 moe_i8_b256f_bf16 (Stage1, M=32, E=8)", ArmS1I8{ .c = &ctx, .offs = offs, .toks = toks, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .y = y_s1 }, &err_count)) |us| {
                markServed(&served_covered, "nax_int8_moe_i8_b256f_bf16");
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_i8_b256f_bf16 (Stage1, M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }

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
                markServed(&served_covered, "nax_int8_moe_i8_b256f_scatter_det5");
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_i8_b256f_scatter_det5 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
            if (runStandaloneOrLog("nax_int8 moe_hint4l_g16_scatter_det5 (M=32, E=8)", ArmD5H4{ .c = &ctx, .offs = offs, .toks = toks, .xq = xq, .xs = xs, .wp = wp4, .ms = ms4, .ws = ws, .rws = rws, .ya = ya, .oi = d5_oi, .ov = d5_ov, .oc = d5_oc }, &err_count)) |us| {
                try appendAndPrintStandalone(&standalone_rows, std.testing.allocator, .{ .name = "nax_int8 moe_hint4l_g16_scatter_det5 (M=32, E=8)", .v2_us = us, .calls = ABBA_SAMPLES_PER_ARM });
            }
        }
    }

    // ------------------------------------------------------------------------
    // G. ALL 5 newly-ported served QSA kernels (v1_qsa_served.metal) + int8_row_quant
    // ------------------------------------------------------------------------
    try runServedQsaAndInt8RowQuantGates(&ctx, &arena, label_alloc, &rows, &served_covered, &err_count, MIN_RATIO);

    printGateTable("Qwen4 Hot-Graph Paired A/B/B/A Gate (v2 vs v1, >= 0.95x, 0-ULP)", rows.items);
    printGateTable("HcMix Exact vs v1 Small-M NAX Read Cost (M=4, 8, 12, 16, 32)", hc_cost_rows.items);

    std.debug.print("=== Standalone v2 Hot Qwen4 Graphs (no separate v1 baseline) ===\n", .{});
    for (standalone_rows.items) |sr| {
        std.debug.print("  {s:<52} | v2={d:8.1} us | calls={d}\n", .{ sr.name, sr.v2_us, sr.calls });
    }

    // Complete 57-graph accounting (14 + 21 + 9 + 13 = 57) + 28/28 served coverage check
    std.debug.print("\n=== Undispatched / Untimed Graphs (NOT counted as passed) ===\n", .{});
    var untimed_count: usize = 0;
    inline for (.{
        .{ "nax_bf16", bf16.graphs.GRAPHS },
        .{ "nax_int8", int8.graphs.GRAPHS },
        .{ "attn", attn.graphs.GRAPHS },
        .{ "qwen4", qwen4.graphs.GRAPHS },
    }) |grp| {
        inline for (grp[1]) |entry| {
            const id = entry.graph.single.id();
            if (!isTimedId(id)) {
                untimed_count += 1;
                std.debug.print("  UNTIMED: {s:<48} ({s})\n", .{ id, untimedReason(id) });
            }
        }
    }
    var served_ok: usize = 0;
    for (SERVED_GRAPH_IDS, 0..) |sid, idx| {
        if (served_covered[idx]) {
            served_ok += 1;
        } else {
            std.debug.print("[HOT-FAIL-UNCOVERED-SERVED] graph={s}\n", .{sid});
            err_count += 1;
        }
    }
    const timed_count = TIMED_GRAPH_IDS.len;
    std.debug.print("\n57-graph catalog: served {d}/{d} covered; timed {d} of 57 (untimed={d})\n", .{
        served_ok, SERVED_GRAPH_IDS.len, timed_count, untimed_count,
    });
    try std.testing.expectEqual(@as(usize, 57), timed_count + untimed_count);
    try std.testing.expectEqual(@as(usize, 28), served_ok);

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

/// Runs Wave-31B GEMV M=1, Row 2 (`nax_int8_gemv_i8_b256f_m4_bf16`) explicit served shapes
/// (`N=2048/4096/12288, K=2048` + `4096x4096`, printing per-shape `v1/v2` and `v2/v1` ratios),
/// and dense `nax_int8_gemm_i8_b256f_bf16` paired vs `v1_w8a8_b256f`.
fn runRow2GemvAndDenseInt8Gates(
    ctx: *qs.Context,
    arena: *qs.Arena,
    label_alloc: std.mem.Allocator,
    rows: *std.ArrayList(GateRow),
    served_covered: ?*[SERVED_GRAPH_IDS.len]bool,
    err_count: *usize,
    min_ratio: f64,
) !void {
    const V1GemmP = extern struct { m: u32, n: u32, k: u32 };
    const pso_g1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hint8_gemv_m1", .msl_source = V1_HINT8_GEMV_SRC, .math_mode = .fast });
    const pso_g4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_hint8_gemv_m4", .msl_source = V1_HINT8_GEMV_SRC, .math_mode = .fast });
    const pso_dense = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_w8a8_b256f", .msl_source = V1_W8A8_B256F_SRC, .math_mode = .fast });

    const GemvShape = struct { m: u32, n: u32, k: u32, pso: qs.Pipeline, is_row2: bool };
    const gemv_shapes = [_]GemvShape{
        .{ .m = 1, .n = 4096, .k = 4096, .pso = pso_g1, .is_row2 = false },
        // Row 2 (`nax_int8_gemv_i8_b256f_m4_bf16`) explicit served shapes:
        .{ .m = 4, .n = 2048, .k = 2048, .pso = pso_g4, .is_row2 = true },
        .{ .m = 4, .n = 4096, .k = 2048, .pso = pso_g4, .is_row2 = true },
        .{ .m = 4, .n = 12288, .k = 2048, .pso = pso_g4, .is_row2 = true },
        .{ .m = 4, .n = 4096, .k = 4096, .pso = pso_g4, .is_row2 = true },
    };

    for (gemv_shapes, 0..) |sp, s_idx| {
        try arena.reset();
        const nb: u32 = sp.k / 256;
        const x = try arena.allocTensor(&.{ @intCast(sp.m), @intCast(sp.k) }, .bfloat16);
        const wq = try arena.allocTensor(&.{ @intCast(sp.n), @intCast(sp.k) }, .int8);
        const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(sp.n) }, .float32);
        const y1 = try arena.allocTensor(&.{ @intCast(sp.m), @intCast(sp.n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(sp.m), @intCast(sp.n) }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 0x6100 + s_idx, 0.35);
        fillI8(wq.hostSlice(i8).?, 0x6200 + s_idx);
        fillPosF32(ws.hostSlice(f32).?, 0x6300 + s_idx, 0.004, 0.015);

        const A = struct {
            c: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor, m: u32, n: u32, k: u32,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const p = V1GemmP{ .m = self.m, .n = self.n, .k = self.k };
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.x, 0);
                try enc.setTensorReadOnly(self.wq, 1);
                try enc.setTensorReadOnly(self.ws, 2);
                try enc.setTensor(self.y, 3);
                try enc.setValue(V1GemmP, &p, 4);
                try enc.dispatchThreadgroups(.{ ceilDiv(self.n, 8), 1, 1 }, .{ 32, 4, 1 });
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
        const label = try std.fmt.allocPrint(label_alloc, "nax_int8 gemv_i8_b256f_m{d} (M={d}, {d}x{d})", .{ sp.m, sp.m, sp.n, sp.k });
        if (runPairedOrLog(label, A{ .c = ctx, .pso = sp.pso, .x = x, .wq = wq, .ws = ws, .y = y1, .m = sp.m, .n = sp.n, .k = sp.k }, B{ .c = ctx, .x = x, .wq = wq, .ws = ws, .y = y2 }, err_count)) |res| {
            const bad = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?);
            if (served_covered) |cov| {
                markServed(cov, if (sp.m == 1) "nax_int8_gemv_i8_b256f_m1_bf16" else "nax_int8_gemv_i8_b256f_m4_bf16");
            }
            if (sp.is_row2) {
                const v2_over_v1 = if (res.arm_a_us > 0.0) res.arm_b_us / res.arm_a_us else 0.0;
                std.debug.print("[ROW2-M4] N={d:<5} K={d:<4} | v1={d:7.1}us | v2={d:7.1}us | v1/v2={d:5.3}x | v2/v1={d:5.3}x | mis={d}\n", .{
                    sp.n, sp.k, res.arm_a_us, res.arm_b_us, res.ratio, v2_over_v1, bad,
                });
            }
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }
    }

    // Served dense INT8 B256F GEMM (`nax_int8_gemm_i8_b256f_bf16`, M=512, N=4096, K=2048)
    {
        try arena.reset();
        const M: u32 = 512;
        const N: u32 = 4096;
        const K: u32 = 2048;
        const NB: u32 = K / 256;
        const xq = try arena.allocTensor(&.{ M, K }, .int8);
        const xs = try arena.allocTensor(&.{ NB, M }, .float32);
        const wq = try arena.allocTensor(&.{ N, K }, .int8);
        const ws = try arena.allocTensor(&.{ NB, N }, .float32);
        const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillI8(xq.hostSlice(i8).?, 0x6401);
        fillPosF32(xs.hostSlice(f32).?, 0x6402, 0.005, 0.02);
        fillI8(wq.hostSlice(i8).?, 0x6403);
        fillPosF32(ws.hostSlice(f32).?, 0x6404, 0.005, 0.02);

        const AD = struct {
            c: *qs.Context, pso: qs.Pipeline, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const p = V1GemmP{ .m = M, .n = N, .k = K };
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.xq, 0);
                try enc.setTensorReadOnly(self.xs, 1);
                try enc.setTensorReadOnly(self.wq, 2);
                try enc.setTensorReadOnly(self.ws, 3);
                try enc.setTensor(self.y, 4);
                try enc.setValue(V1GemmP, &p, 5);
                try enc.dispatchThreadgroups(.{ ceilDiv(N, 64), ceilDiv(M, 64), 1 }, .{ 128, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const BD = struct {
            c: *qs.Context, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try int8.dispatch.encodeDense(self.c.dev, &self.c.pipelines, &enc, .dense_bm64, .{ .x_q = self.xq, .x_scales = self.xs }, .{ .i8_b256f = .{ .w_q = self.wq, .w_s = self.ws } }, .none, self.y);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("nax_int8 gemm_i8_b256f (M=512, 4096x2048)", AD{ .c = ctx, .pso = pso_dense, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .y = y1 }, BD{ .c = ctx, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .y = y2 }, err_count)) |res| {
            if (served_covered) |cov| markServed(cov, "nax_int8_gemm_i8_b256f_bf16");
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "nax_int8 gemm_i8_b256f (M=512, 4096x2048)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }
    }
}

/// Exact 0-ULP equivalence + paired A/B/B/A (`>= 0.95x`) for `int8_row_quant` and ALL 5 newly-ported
/// served QSA kernels (`v1_qsa_served.metal` vs `turbonax_attn`):
///   1. `int8_row_quant` vs `v1_int8_row_quant_d128` (incl. tiny-amax `1e-5` and all-zero rows)
///   2. `qsa_select_topk` vs `v1_qsa_select_packed_f32_k512_d11` (ties + causal boundary + full radix)
///   3. `qsa_score_int8` vs `v1_qsa_score_i8_nsg4_m3_f16` (zero-init out, served shape + `rows=3` edge)
///   4. `qsa_gather_decode_partial_bf16` vs `v1_qsa_decode_parts_gqa8_ch32` (`ns=65, hkv=2, hq=16, k_len=16384`)
///   5. `qsa_gather_decode_merge_bf16` vs `v1_qsa_decode_merge_ns65` (`hq=16, ns=65, d=256`, no params)
///   6. `qsa_tree_decode_batch_bf16` vs `v1_qsa_tree_dec_solo_multiq_w4_ns40` (BOTH `tree_mode=0` and `1`)
fn runServedQsaAndInt8RowQuantGates(
    ctx: *qs.Context,
    arena: *qs.Arena,
    label_alloc: std.mem.Allocator,
    rows: *std.ArrayList(GateRow),
    served_covered: ?*[SERVED_GRAPH_IDS.len]bool,
    err_count: *usize,
    min_ratio: f64,
) !void {
    const V1QuantP = extern struct {
        x_shape: [4]i32,
        x_strides: [4]i64,
        eps: f32,
        _pad: u32 = 0,
    };
    const V1QsaSelectPackedP = extern struct {
        seq_len: u32,
        nb: u32,
        q_offset: i32,
        ratio: i32,
    };
    const V1QsaScoreI8P = extern struct {
        q_tot_rows: u32,
        q_row_off: u32,
        nb: u32,
        rows: u32,
        causal_off: i32,
        causal_ratio: i32,
        nsh: u32,
    };
    const V1QsaDecodePartsP = extern struct {
        ratio: u32,
        k_len: u32,
        kb: u32,
        scale: f32,
        ns: u32,
        q_s1: u32,
        q_s3: u32,
        k_s1: u32,
        k_s2: u32,
        k_s3: u32,
        v_s1: u32,
        v_s2: u32,
        v_s3: u32,
        bl_s2: u32,
    };
    const V1QsaTreeDecP = extern struct {
        q_st1: u32,
        q_st2: u32,
        q_st3: u32,
        nk_st1: u32,
        nk_st2: u32,
        nk_st3: u32,
        nv_st1: u32,
        nv_st2: u32,
        nv_st3: u32,
        hk_st1: u32,
        hk_st2: u32,
        hk_st3: u32,
        hv_st1: u32,
        hv_st2: u32,
        hv_st3: u32,
    };
    comptime {
        if (@sizeOf(V1QsaSelectPackedP) != 16) @compileError("V1QsaSelectPackedP must be 16B");
        if (@sizeOf(V1QsaScoreI8P) != 28) @compileError("V1QsaScoreI8P must be 28B");
        if (@sizeOf(V1QsaDecodePartsP) != 56) @compileError("V1QsaDecodePartsP must be 56B");
        if (@sizeOf(V1QsaTreeDecP) != 60) @compileError("V1QsaTreeDecP must be 60B");
    }

    const pso_row_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_int8_row_quant_d128", .msl_source = V1_ATTN_INT8_Q8_SRC, .math_mode = .mlx_safe });
    const pso_sel = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_select_packed_f32_k512_d11", .msl_source = V1_QSA_SERVED_SRC, .math_mode = .mlx_safe });
    const pso_score_i8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_score_i8_nsg4_m3_f16", .msl_source = V1_QSA_SERVED_SRC, .math_mode = .mlx_safe });
    const pso_parts = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_decode_parts_gqa8_ch32", .msl_source = V1_QSA_SERVED_SRC, .math_mode = .mlx_safe });
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_decode_merge_ns65", .msl_source = V1_QSA_SERVED_SRC, .math_mode = .mlx_safe });
    const pso_tree = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_qsa_tree_dec_solo_multiq_w4_ns40", .msl_source = V1_QSA_SERVED_SRC, .math_mode = .mlx_safe });

    // 1) int8_row_quant (4x512x128) vs verbatim 25b193e v1_int8_row_quant_d128 (incl. tiny-amax 1e-5 & zero rows)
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
        // Inject tiny-amax (1e-5) rows and all-zero rows to exercise served eps=1e-20 & DIVIDE=1 exact parity.
        @memset(q_bf.hostSlice(u16).?[1 * D_IDX .. 5 * D_IDX], qs.f32ToBf16(1e-5));
        @memset(q_bf.hostSlice(u16).?[5 * D_IDX .. 9 * D_IDX], 0);
        mean_dummy.hostSlice(f32).?[0] = 0.0;

        const rp = V1QuantP{
            .x_shape = .{ 1, @intCast(H_IDX), @intCast(S), @intCast(D_IDX) },
            .x_strides = .{ @as(i64, H_IDX) * S * D_IDX, @as(i64, S) * D_IDX, D_IDX, 1 },
            .eps = 1e-20,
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
                try enc.dispatchThreadgroups(.{ ceilDiv(H_IDX * S, 8), 1, 1 }, .{ 256, 1, 1 });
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
            if (served_covered) |cov| markServed(cov, "int8_row_quant");
            const bad = diffI8(q_i8_v1.hostSlice(i8).?, q_i8_v2.hostSlice(i8).?) + diffF32(q_sc_v1.hostSlice(f32).?, q_sc_v2.hostSlice(f32).?);
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "attn int8_row_quant (4x512x128)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }
    }

    // 2) qsa_select_topk vs v1_qsa_select_packed_f32_k512_d11 (K=512, DIGITS=11; ties + causal boundary + full radix)
    {
        const SelCfg = struct { seq_len: u32, nb: u32, q_offset: i32, ratio: u32 };
        const sel_cfgs = [_]SelCfg{
            .{ .seq_len = 3, .nb = 1024, .q_offset = 16384, .ratio = 32 },
            .{ .seq_len = 32, .nb = 1024, .q_offset = 16384, .ratio = 32 },
            .{ .seq_len = 32, .nb = 1024, .q_offset = 32768, .ratio = 32 },
        };
        for (sel_cfgs, 0..) |cfg, c_idx| {
            try arena.reset();
            const sc = try arena.allocTensor(&.{ @intCast(cfg.seq_len), @intCast(cfg.nb) }, .float32);
            const ids1 = try arena.allocTensor(&.{ @intCast(cfg.seq_len), attn.bf16.QSA_SELECT_K }, .int32);
            const ids2 = try arena.allocTensor(&.{ @intCast(cfg.seq_len), attn.bf16.QSA_SELECT_K }, .int32);
            fillF32(sc.hostSlice(f32).?, 0xA100 + c_idx, 5.0);
            // Inject exact ties and +/-0.0 on every row to stress tie-breaking & radix boundaries
            const scs = sc.hostSlice(f32).?;
            for (0..cfg.seq_len) |r| {
                const row_base = r * cfg.nb;
                for (0..32) |t| scs[row_base + t * 29] = 1.25;
                scs[row_base + 7] = 0.0;
                scs[row_base + 11] = -0.0;
            }
            @memset(ids1.hostSlice(i32).?, -77);
            @memset(ids2.hostSlice(i32).?, -66);

            const ASel = struct {
                c: *qs.Context, pso: qs.Pipeline, scores: qs.Tensor, ids: qs.Tensor, cfg: SelCfg,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1QsaSelectPackedP{
                        .seq_len = self.cfg.seq_len,
                        .nb = self.cfg.nb,
                        .q_offset = self.cfg.q_offset,
                        .ratio = @intCast(self.cfg.ratio),
                    };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.scores, 0);
                    try enc.setTensor(self.ids, 1);
                    try enc.setValue(V1QsaSelectPackedP, &p, 2);
                    try enc.dispatchThreadgroups(.{ 1, self.cfg.seq_len, 1 }, .{ 512, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const BSel = struct {
                c: *qs.Context, scores: qs.Tensor, ids: qs.Tensor, cfg: SelCfg,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try attn.bf16.encodeQsaSelectTopK(self.c.dev, &self.c.pipelines, &enc, .{ .scores = self.scores, .ids = self.ids }, .{ .q_offset = self.cfg.q_offset, .ratio = self.cfg.ratio });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "attn qsa_select_topk (S={d}, NB={d}, off={d})", .{ cfg.seq_len, cfg.nb, cfg.q_offset });
            if (runPairedOrLog(label, ASel{ .c = ctx, .pso = pso_sel, .scores = sc, .ids = ids1, .cfg = cfg }, BSel{ .c = ctx, .scores = sc, .ids = ids2, .cfg = cfg }, err_count)) |res| {
                if (served_covered) |cov| markServed(cov, "qsa_select_topk");
                try appendAndPrintRow(rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffI32(ids1.hostSlice(i32).?, ids2.hostSlice(i32).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
            }
        }
    }

    // 3) qsa_score_int8 vs v1_qsa_score_i8_nsg4_m3_f16 (zero-init out before BOTH v1 & v2; served shape + rows=3 decode edge)
    {
        const ScoreCfg = struct { rows: u32, nb: u32, q_tot_rows: u32, q_row_off: u32, causal_off: i32, causal_ratio: i32 };
        const score_cfgs = [_]ScoreCfg{
            .{ .rows = 256, .nb = 512, .q_tot_rows = 256, .q_row_off = 0, .causal_off = 16384, .causal_ratio = 32 },
            .{ .rows = 3, .nb = 512, .q_tot_rows = 3, .q_row_off = 0, .causal_off = 8192, .causal_ratio = 32 },
        };
        for (score_cfgs, 0..) |cfg, c_idx| {
            try arena.reset();
            const nsh = attn.int8.computeQsaScoreI8Nsh(cfg.rows, cfg.nb);
            const q_q = try arena.allocTensor(&.{ 4, @intCast(cfg.q_tot_rows), 128 }, .int8);
            const q_s = try arena.allocTensor(&.{ 4, @intCast(cfg.q_tot_rows) }, .float32);
            const pool_q = try arena.allocTensor(&.{ @intCast(cfg.nb), 128 }, .int8);
            const pool_s = try arena.allocTensor(&.{@intCast(cfg.nb)}, .float32);
            const out1 = try arena.allocTensor(&.{ @intCast(cfg.rows), @intCast(cfg.nb) }, .float16);
            const out2 = try arena.allocTensor(&.{ @intCast(cfg.rows), @intCast(cfg.nb) }, .float16);
            fillI8(q_q.hostSlice(i8).?, 0xA201 + c_idx);
            fillPosF32(q_s.hostSlice(f32).?, 0xA202 + c_idx, 0.005, 0.02);
            fillI8(pool_q.hostSlice(i8).?, 0xA203 + c_idx);
            fillPosF32(pool_s.hostSlice(f32).?, 0xA204 + c_idx, 0.005, 0.02);
            // Zero-initialize out buffers before BOTH v1 and v2 launches!
            @memset(out1.hostSlice(u16).?, 0);
            @memset(out2.hostSlice(u16).?, 0);

            const ASc = struct {
                c: *qs.Context, pso: qs.Pipeline, qq: qs.Tensor, qs_t: qs.Tensor, pq: qs.Tensor, ps: qs.Tensor, out: qs.Tensor, cfg: ScoreCfg, nsh: u32,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    const p = V1QsaScoreI8P{
                        .q_tot_rows = self.cfg.q_tot_rows,
                        .q_row_off = self.cfg.q_row_off,
                        .nb = self.cfg.nb,
                        .rows = self.cfg.rows,
                        .causal_off = self.cfg.causal_off,
                        .causal_ratio = self.cfg.causal_ratio,
                        .nsh = self.nsh,
                    };
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.qq, 0);
                    try enc.setTensorReadOnly(self.qs_t, 1);
                    try enc.setTensorReadOnly(self.pq, 2);
                    try enc.setTensorReadOnly(self.ps, 3);
                    try enc.setTensor(self.out, 4);
                    try enc.setValue(V1QsaScoreI8P, &p, 5);
                    try enc.dispatchThreadgroups(.{ self.nsh, ceilDiv(self.cfg.rows, 64), 1 }, .{ 128, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const BSc = struct {
                c: *qs.Context, qq: qs.Tensor, qs_t: qs.Tensor, pq: qs.Tensor, ps: qs.Tensor, out: qs.Tensor, cfg: ScoreCfg,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try attn.int8.encodeQsaScoreInt8(self.c.dev, &self.c.pipelines, &enc, .{
                        .q_q = self.qq, .q_s = self.qs_t, .pool_q = self.pq, .pool_s = self.ps, .out = self.out,
                    }, .{ .q_row_off = self.cfg.q_row_off, .causal_off = self.cfg.causal_off, .causal_ratio = self.cfg.causal_ratio });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "attn qsa_score_int8 (rows={d}, nb={d}, nsh={d})", .{ cfg.rows, cfg.nb, nsh });
            if (runPairedOrLog(label, ASc{ .c = ctx, .pso = pso_score_i8, .qq = q_q, .qs_t = q_s, .pq = pool_q, .ps = pool_s, .out = out1, .cfg = cfg, .nsh = nsh }, BSc{ .c = ctx, .qq = q_q, .qs_t = q_s, .pq = pool_q, .ps = pool_s, .out = out2, .cfg = cfg }, err_count)) |res| {
                if (served_covered) |cov| markServed(cov, "qsa_score_int8");
                try appendAndPrintRow(rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(out1.hostSlice(u16).?, out2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
            }
        }
    }

    // 4-5) qsa_gather_decode_partial_bf16 vs v1_qsa_decode_parts_gqa8_ch32
    //      & qsa_gather_decode_merge_bf16 vs v1_qsa_decode_merge_ns65
    {
        try arena.reset();
        const HKV: u32 = 2;
        const HQ: u32 = 16;
        const NS: u32 = attn.bf16.QSA_DECODE_MERGE_NS; // 65
        const K_LEN: u32 = 16384;
        const KB: u32 = 512;
        const RATIO: u32 = 32;
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, 256.0));

        const q_t = try arena.allocTensor(&.{ 1, HQ, 1, 256 }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, HKV, K_LEN, 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, HKV, K_LEN, 256 }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{KB}, .int32);
        const pacc1 = try arena.allocTensor(&.{ HQ, NS, 256 }, .float32);
        const pml1 = try arena.allocTensor(&.{ HQ, NS, 2 }, .float32);
        const pacc2 = try arena.allocTensor(&.{ HQ, NS, 256 }, .float32);
        const pml2 = try arena.allocTensor(&.{ HQ, NS, 2 }, .float32);
        const out1 = try arena.allocTensor(&.{ 1, HQ, 1, 256 }, .bfloat16);
        const out2 = try arena.allocTensor(&.{ 1, HQ, 1, 256 }, .bfloat16);

        fillBf16(q_t.hostSlice(u16).?, 0xA301, 0.5);
        fillBf16(k_t.hostSlice(u16).?, 0xA302, 0.5);
        fillBf16(v_t.hostSlice(u16).?, 0xA303, 0.5);
        for (blk_t.hostSlice(i32).?, 0..) |*b, idx| {
            b.* = if (idx < 480) @intCast(idx) else 0x7fffffff;
        }
        @memset(pacc1.hostSlice(f32).?, -99.0);
        @memset(pacc2.hostSlice(f32).?, -88.0);
        @memset(pml1.hostSlice(f32).?, -99.0);
        @memset(pml2.hostSlice(f32).?, -88.0);

        const pp = V1QsaDecodePartsP{
            .ratio = RATIO,
            .k_len = K_LEN,
            .kb = KB,
            .scale = SCALE,
            .ns = NS,
            .q_s1 = 256,
            .q_s3 = 1,
            .k_s1 = K_LEN * 256,
            .k_s2 = 256,
            .k_s3 = 1,
            .v_s1 = K_LEN * 256,
            .v_s2 = 256,
            .v_s3 = 1,
            .bl_s2 = 1,
        };
        const AParts = struct {
            c: *qs.Context, pso: qs.Pipeline, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, blk: qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor, pp: V1QsaDecodePartsP,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.q, 0);
                try enc.setTensorReadOnly(self.k, 1);
                try enc.setTensorReadOnly(self.v, 2);
                try enc.setTensorReadOnly(self.blk, 3);
                try enc.setTensor(self.pacc, 4);
                try enc.setTensor(self.pml, 5);
                try enc.setValue(V1QsaDecodePartsP, &self.pp, 6);
                try enc.dispatchThreadgroups(.{ NS, HKV, 1 }, .{ 256, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const BParts = struct {
            c: *qs.Context, q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, blk: qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaGatherDecodePartial(self.c.dev, &self.c.pipelines, &enc, .{
                    .q = self.q, .k = self.k, .v = self.v, .blocks = self.blk, .pacc = self.pacc, .pml = self.pml,
                }, .{ .ratio = RATIO, .k_len = K_LEN, .n_splits = NS, .scale = SCALE });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("attn qsa_gather_decode_partial (K=16384, NS=65)", AParts{ .c = ctx, .pso = pso_parts, .q = q_t, .k = k_t, .v = v_t, .blk = blk_t, .pacc = pacc1, .pml = pml1, .pp = pp }, BParts{ .c = ctx, .q = q_t, .k = k_t, .v = v_t, .blk = blk_t, .pacc = pacc2, .pml = pml2 }, err_count)) |res| {
            if (served_covered) |cov| markServed(cov, "qsa_gather_decode_partial_bf16");
            const bad = diffF32(pacc1.hostSlice(f32).?, pacc2.hostSlice(f32).?) + diffF32(pml1.hostSlice(f32).?, pml2.hostSlice(f32).?);
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "attn qsa_gather_decode_partial (K=16384, NS=65)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }

        // Merge (HQ=16, NS=65, D=256 — NO params buffer!)
        const AMerge = struct {
            c: *qs.Context, pso: qs.Pipeline, pacc: qs.Tensor, pml: qs.Tensor, out: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso);
                try enc.setTensorReadOnly(self.pacc, 0);
                try enc.setTensorReadOnly(self.pml, 1);
                try enc.setTensor(self.out, 2);
                try enc.dispatchThreadgroups(.{ HQ, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        const BMerge = struct {
            c: *qs.Context, pacc: qs.Tensor, pml: qs.Tensor, out: qs.Tensor,
            pub fn run(self: @This()) !f64 {
                var cb = try self.c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeQsaGatherDecodeMerge(self.c.dev, &self.c.pipelines, &enc, .{ .pacc = self.pacc, .pml = self.pml, .out = self.out });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        };
        if (runPairedOrLog("attn qsa_gather_decode_merge (HQ=16, NS=65)", AMerge{ .c = ctx, .pso = pso_merge, .pacc = pacc1, .pml = pml1, .out = out1 }, BMerge{ .c = ctx, .pacc = pacc2, .pml = pml2, .out = out2 }, err_count)) |res| {
            if (served_covered) |cov| markServed(cov, "qsa_gather_decode_merge_bf16");
            try appendAndPrintRow(rows, std.testing.allocator, .{ .name = "attn qsa_gather_decode_merge (HQ=16, NS=65)", .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = diffU16(out1.hostSlice(u16).?, out2.hostSlice(u16).?), .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
        }
    }

    // 6) qsa_tree_decode_batch_bf16 vs v1_qsa_tree_dec_solo_multiq_w4_ns40
    //    BOTH tree_mode=0 and tree_mode=1 0-ULP parity + paired A/B/B/A at served shape
    //    (hkv=2, hq=16, qL=3, nk_len=3, hist_len=16384, kb=512, ratio=32, ns=40)
    {
        const HKV: u32 = 2;
        const HQ: u32 = 16;
        const QL: u32 = 3;
        const NK_LEN: u32 = 3;
        const HIST_LEN: u32 = 16384;
        const KB: u32 = 512;
        const RATIO: u32 = 32;
        const NS: u32 = attn.bf16.QSA_TREE_DECODE_NS; // 40
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, 256.0));

        for ([_]i32{ 0, 1 }) |tree_mode| {
            try arena.reset();
            const qb = try arena.allocTensor(&.{ 1, HQ, QL, 256 }, .bfloat16);
            const nkb = try arena.allocTensor(&.{ 1, HKV, NK_LEN, 256 }, .bfloat16);
            const nvb = try arena.allocTensor(&.{ 1, HKV, NK_LEN, 256 }, .bfloat16);
            const blkb = try arena.allocTensor(&.{ QL, KB }, .int32);
            const ancb = try arena.allocTensor(&.{QL}, .uint32);
            const metab = try arena.allocTensor(&.{20}, .int32);
            const hk0 = try arena.allocTensor(&.{ 1, HKV, HIST_LEN, 256 }, .bfloat16);
            const hv0 = try arena.allocTensor(&.{ 1, HKV, HIST_LEN, 256 }, .bfloat16);
            const pacc1 = try arena.allocTensor(&.{ HQ, QL, NS, 256 }, .float32);
            const pml1 = try arena.allocTensor(&.{ HQ, QL, NS, 2 }, .float32);
            const pacc2 = try arena.allocTensor(&.{ HQ, QL, NS, 256 }, .float32);
            const pml2 = try arena.allocTensor(&.{ HQ, QL, NS, 2 }, .float32);

            fillBf16(qb.hostSlice(u16).?, 0xA401 + @as(u64, @intCast(tree_mode)), 0.5);
            fillBf16(nkb.hostSlice(u16).?, 0xA402, 0.5);
            fillBf16(nvb.hostSlice(u16).?, 0xA403, 0.5);
            fillBf16(hk0.hostSlice(u16).?, 0xA404, 0.5);
            fillBf16(hv0.hostSlice(u16).?, 0xA405, 0.5);
            const bs = blkb.hostSlice(i32).?;
            for (0..QL) |w| {
                for (0..KB) |bi| {
                    const bval: i32 = @intCast(bi + w * 2);
                    bs[w * KB + bi] = if (bi < 460 and bval < @as(i32, @intCast(HIST_LEN / RATIO))) bval else 0x7fffffff;
                }
            }
            const as = ancb.hostSlice(u32).?;
            as[0] = 0b001;
            as[1] = 0b011;
            as[2] = 0b101;
            const ms = metab.hostSlice(i32).?;
            @memset(ms, 0);
            ms[0] = @intCast(RATIO);
            ms[1] = @bitCast(SCALE);
            ms[2] = @intCast(QL);
            ms[3] = @intCast(KB);
            ms[4] = 1;
            ms[5] = 0;
            ms[6] = @intCast(QL);
            ms[8] = 0;
            ms[9] = @intCast(QL);
            ms[10] = @intCast(HIST_LEN);
            ms[11] = if (tree_mode != 0) @intCast(HIST_LEN / RATIO) else 0;
            ms[16] = @intCast(NK_LEN);
            ms[17] = tree_mode;
            ms[18] = @intCast(KB);
            @memset(pacc1.hostSlice(f32).?, -99.0);
            @memset(pacc2.hostSlice(f32).?, -88.0);
            @memset(pml1.hostSlice(f32).?, -99.0);
            @memset(pml2.hostSlice(f32).?, -88.0);

            const tp = V1QsaTreeDecP{
                .q_st1 = QL * 256,
                .q_st2 = 256,
                .q_st3 = 1,
                .nk_st1 = NK_LEN * 256,
                .nk_st2 = 256,
                .nk_st3 = 1,
                .nv_st1 = NK_LEN * 256,
                .nv_st2 = 256,
                .nv_st3 = 1,
                .hk_st1 = HIST_LEN * 256,
                .hk_st2 = 256,
                .hk_st3 = 1,
                .hv_st1 = HIST_LEN * 256,
                .hv_st2 = 256,
                .hv_st3 = 1,
            };
            const ATree = struct {
                c: *qs.Context, pso: qs.Pipeline, qb: qs.Tensor, nkb: qs.Tensor, nvb: qs.Tensor, blkb: qs.Tensor, ancb: qs.Tensor, metab: qs.Tensor, hk0: qs.Tensor, hv0: qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor, tp: V1QsaTreeDecP,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    enc.setPipeline(self.pso);
                    try enc.setTensorReadOnly(self.qb, 0);
                    try enc.setTensorReadOnly(self.nkb, 1);
                    try enc.setTensorReadOnly(self.nvb, 2);
                    try enc.setTensorReadOnly(self.blkb, 3);
                    try enc.setTensorReadOnly(self.ancb, 4);
                    try enc.setTensorReadOnly(self.metab, 5);
                    try enc.setTensorReadOnly(self.hk0, 6);
                    try enc.setTensorReadOnly(self.hv0, 7);
                    try enc.setTensor(self.pacc, 8);
                    try enc.setTensor(self.pml, 9);
                    try enc.setValue(V1QsaTreeDecP, &self.tp, 10);
                    try enc.dispatchThreadgroups(.{ NS, HKV, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const BTree = struct {
                c: *qs.Context, qb: qs.Tensor, nkb: qs.Tensor, nvb: qs.Tensor, blkb: qs.Tensor, ancb: qs.Tensor, metab: qs.Tensor, hk0: qs.Tensor, hv0: qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor,
                pub fn run(self: @This()) !f64 {
                    var cb = try self.c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try attn.bf16.encodeQsaTreeDecodeBatch(self.c.dev, &self.c.pipelines, &enc, .{
                        .qb = self.qb, .nkb = self.nkb, .nvb = self.nvb, .blkb = self.blkb, .ancb = self.ancb,
                        .metab = self.metab, .hk0 = self.hk0, .hv0 = self.hv0, .pacc = self.pacc, .pml = self.pml,
                    }, .{ .hkv = HKV, .m_chunk = QL });
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            };
            const label = try std.fmt.allocPrint(label_alloc, "attn qsa_tree_decode_batch (mode={d}, H=16384)", .{tree_mode});
            if (runPairedOrLog(label, ATree{ .c = ctx, .pso = pso_tree, .qb = qb, .nkb = nkb, .nvb = nvb, .blkb = blkb, .ancb = ancb, .metab = metab, .hk0 = hk0, .hv0 = hv0, .pacc = pacc1, .pml = pml1, .tp = tp }, BTree{ .c = ctx, .qb = qb, .nkb = nkb, .nvb = nvb, .blkb = blkb, .ancb = ancb, .metab = metab, .hk0 = hk0, .hv0 = hv0, .pacc = pacc2, .pml = pml2 }, err_count)) |res| {
                if (served_covered) |cov| markServed(cov, "qsa_tree_decode_batch_bf16");
                const bad = diffF32(pacc1.hostSlice(f32).?, pacc2.hostSlice(f32).?) + diffF32(pml1.hostSlice(f32).?, pml2.hostSlice(f32).?);
                try appendAndPrintRow(rows, std.testing.allocator, .{ .name = label, .v1_us = res.arm_a_us, .v2_us = res.arm_b_us, .ratio = res.ratio, .mismatches = bad, .calls = ABBA_SAMPLES_PER_ARM, .min_ratio = min_ratio });
            }
        }
    }
}

test "served QSA (5 kernels) + int8_row_quant + Row2 GEMV M=4 paired A/B/B/A gate" {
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
    var err_count: usize = 0;
    const MIN_RATIO: f64 = 0.95;

    try runRow2GemvAndDenseInt8Gates(&ctx, &arena, label_alloc, &rows, null, &err_count, MIN_RATIO);
    try runServedQsaAndInt8RowQuantGates(&ctx, &arena, label_alloc, &rows, null, &err_count, MIN_RATIO);

    printGateTable("Served QSA (5 kernels) + int8_row_quant + Row2 GEMV M=4 (>= 0.95x, 0-ULP)", rows.items);
    std.debug.print("\n57-graph catalog: 28 served + 29 undispatched\n", .{});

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
