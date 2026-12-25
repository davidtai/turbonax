// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate for Prefill Router & Sort (PR #8).
//!
//! Built on the shared `tests/gpu_gate_harness.zig` (`GuardedTensor`, `OutputPair`,
//! `verifyAllOutputsExact`, `runGpuMutantSuite`, `BranchTracker`, `fillRouterLogitsF32`,
//! `fillRouteInds`, `SpeedGateTracker`).
//!
//! Covers all 12 recorded served Qwen4 prefill router/sort pipeline rows across 3 sub-families
//! directly from `tests/generated_served_dispatch_table.zig` (100% in-tree v1 sources, zero external kit):
//!   1. Prefill i8 Router (`src/w8a8/hint8_moe_fused.metal`, 5 rows):
//!      - `L132`: `tnx_moe_router_topk_gate_prefill_i8` (`MODE 35`, recorded `M in {8, 32, 49, 1279, 17724}`
//!        + synthetic v1-compared boundaries `M in {1, 7, 16, 31, 33}`)
//!      - `L300` (`SPLIT_K=4`, recorded `M in {28, 40, 64, 256}` + synthetic `{16, 17, 31, 32, 33}`),
//!        `L751` (`SPLIT_K=1`, recorded `M=512` + synthetic `{16, 17, 31, 33, 100, 1024}`):
//!        `tnx_moe_router_splitn_gemm_i8` (`MODE 51`)
//!      - `L301` (`SPLIT_K=4`, recorded `M in {28, 40, 64, 256}` + synthetic `{16, 17, 31, 32, 33}`),
//!        `L752` (`SPLIT_K=1`, recorded `M=512` + synthetic `{16, 17, 31, 33, 100, 1024}`):
//!        `tnx_moe_router_splitn_softmax_i8` (`MODE 52`)
//!   2. HINT8 B256 Prefill Counting/Tile Route (`src/w8a8/hint8_moe_fused.metal`, 4 rows):
//!      - `L369`: `hint8_moe_route_tiles_b256` (`MODE 7`, recorded `P=64` + synthetic `{1, 2, 255, 256, 512, 1024, 8192}`)
//!      - `L159`: `hint8_moe_route_hist_b256` (`MODE 8`, recorded `P in {8200, 10232, 141792}` + synthetic `{8193}`)
//!      - `L160`: `hint8_moe_route_scan_b256` (`MODE 9`, zero scalar params; paired `P in {8200 -> 385, 10232 -> 416, 141792 -> 2472}` + synthetic `{8193 -> 385}`)
//!      - `L161`: `hint8_moe_route_scatter_b256` (`MODE 10`, recorded `P in {8200, 10232, 141792}` + synthetic `{8193}`)
//!   3. HINT4L Parallel Prefill Route (`src/hint4l/moe.metal`, 3 rows):
//!      - `L303`: `hint4l_moe_route_par_fast_inv` (`MODE 39 PAR_SINGLE_PASS=1`, recorded `P in {224, 320, 512}` + synthetic `{1, 2, 31, 255, 256, 511}`)
//!      - `L313`: `hint4l_moe_route_par_pass1` (`MODE 38`, recorded `P in {2048, 4096}` + synthetic `{513, 514, 1025, 8192}`)
//!      - `L314`: `hint4l_moe_route_par_pass2_inv` (`MODE 39 PAR_SINGLE_PASS=0`, recorded `P in {2048, 4096}` + synthetic `{513, 514, 1025, 8192}`)
//!
//! ## Exactness contract for `L369` and `L161` `rmap`/`order`
//! `L369` (`tiles_b256`) and `L161` (`scatter_b256`) partition valid pairs deterministically into
//! `(tg, sg, expert)` ranges whose start offsets and lengths are fixed by `tg_base`/`sg_off`.
//! Within a single `(tg, sg, expert)` block, concurrent simdgroup lanes contend on a threadgroup
//! `atomic_fetch_add_explicit`. The gate runs v1 twice on every compared shape:
//!   - Always asserts exact `(tg, sg, expert)` block boundaries, exact set equality vs v1 within
//!     every `(tg, sg, expert)` block, `rmap[pos] == order[pos] / 8`, and untouched unwritten
//!     logical slots `[valid_total .. P)` + guard tails.
//!   - Whenever `v1_runA` and `v1_runB` are bit-reproducible on `[0 .. valid_total)`, also asserts
//!     bit-for-bit equality `v1 == v2` on `rmap[0 .. valid_total)` and `order[0 .. valid_total)`.
//!
//! Every other output across all 12 rows is asserted 0-ULP bit-exact vs v1 on every written slot,
//! with every unwritten logical slot (`tiles[tcount*4 ..]`, `sorted_pair`/`rmap[valid_cnt ..]`,
//! `inv_pair` for OOB pairs) verified untouched at its side's sentinel.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");

const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

const GuardedTensor = harness.GuardedTensor;
const OutputPair = harness.OutputPair;
const OutputKillReq = harness.OutputKillReq;
const MutantExpectation = harness.MutantExpectation;
const BranchTracker = harness.BranchTracker;
const RouterLogitBranch = harness.RouterLogitBranch;
const RouteIndsBranch = harness.RouteIndsBranch;
const SpeedGateTracker = harness.SpeedGateTracker;

const allocGuardedTensor = harness.allocGuardedTensor;
const verifyAllOutputsExact = harness.verifyAllOutputsExact;
const runGpuMutantSuite = harness.runGpuMutantSuite;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const ABBA_CALLS_PER_ARM = harness.ABBA_CALLS_PER_ARM;

fn i32d(v: anytype) i32 {
    return @intCast(v);
}

fn bf16Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_subnormal = std.math.ldexp(@as(f64, 1.0), -133);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_subnormal;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return @max(min_subnormal, std.math.ldexp(@as(f64, 1.0), exp - 7));
}

fn parseDType(name: []const u8) !qs.DType {
    if (std.mem.eql(u8, name, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, name, "float16")) return .float16;
    if (std.mem.eql(u8, name, "float32") or std.mem.eql(u8, name, "float")) return .float32;
    if (std.mem.eql(u8, name, "int8")) return .int8;
    if (std.mem.eql(u8, name, "uint8")) return .uint8;
    if (std.mem.eql(u8, name, "uint32")) return .uint32;
    return error.UnsupportedDType;
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn fillDeterministicI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        elem.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillDeterministicF32Range(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    const span = hi - lo;
    for (dst, 0..) |*elem, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = lo + (u / 65535.0) * span;
    }
}

// ---------------------------------------------------------------------------
// Production Branch Trackers & Undiluted Input Generators
// ---------------------------------------------------------------------------

const PrefillRouterI8Branch = enum {
    normal_spread,
    exact_four_way_tie_incl_0_and_255,
    all_zero_256_way_tie,
    partial_last_tile,
    full_tile,
    multi_tile,
};

/// Fills quantized prefill router inputs with planted exact floating-point logit ties on row 0
/// (experts `{0, 17, 49, 255}` share identical `WR_Q` and boosted `WR_S` so they deterministically
/// tie for ranks 0..3) and an all-zero 256-way tie on row 1 (when `M >= 2`). Audits the actual
/// buffers into `tracker`.
fn fillPrefillRouterI8Inputs(
    m_rows: u32,
    xq: []i8,
    xs: []f32,
    wr_q: []i8,
    wr_s: []f32,
    wsg: ?[]f32,
    seed: u64,
    tracker: *BranchTracker(PrefillRouterI8Branch),
) void {
    const k_dim: usize = 2048;
    const e_cnt: usize = 256;
    const kg: usize = 8;
    fillDeterministicI8(xq, seed +% 1);
    fillDeterministicF32Range(xs, seed +% 2, 0.005, 0.03);
    fillDeterministicI8(wr_q, seed +% 3);
    fillDeterministicF32Range(wr_s, seed +% 4, 0.004, 0.025);
    if (wsg) |w| fillDeterministicF32Range(w, seed +% 5, -0.05, 0.05);

    // Plant exact 4-way weight tie across experts {0, 17, 49, 255} with boosted positive alignment
    // to row 0 so those 4 experts strictly beat all other experts and tie bit-identically on row 0.
    for (0..k_dim) |c| {
        const xv: i8 = if (xq[c] >= 0) 64 else -64;
        wr_q[c] = xv;
    }
    for (0..kg) |g| wr_s[g * e_cnt + 0] = 0.05;
    for ([_]usize{ 17, 49, 255 }) |e| {
        @memcpy(wr_q[e * k_dim .. (e + 1) * k_dim], wr_q[0..k_dim]);
        for (0..kg) |g| wr_s[g * e_cnt + e] = wr_s[g * e_cnt + 0];
    }

    // Row 1 (when M >= 2): all-zero activations -> 256-way exact tie at 0.0 (must pick 255..248).
    if (m_rows >= 2) {
        @memset(xq[k_dim .. 2 * k_dim], 0);
    }

    // Audit actual buffers before recording branches.
    var tie_ok = true;
    for ([_]usize{ 17, 49, 255 }) |e| {
        if (!std.mem.eql(i8, wr_q[0..k_dim], wr_q[e * k_dim .. (e + 1) * k_dim])) tie_ok = false;
        for (0..kg) |g| {
            if (wr_s[g * e_cnt + e] != wr_s[g * e_cnt + 0]) tie_ok = false;
        }
    }
    if (tie_ok) tracker.record(.exact_four_way_tie_incl_0_and_255);
    if (m_rows >= 2) {
        var all_zero = true;
        for (xq[k_dim .. 2 * k_dim]) |v| {
            if (v != 0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) tracker.record(.all_zero_256_way_tie);
    }
    if (m_rows >= 3) tracker.record(.normal_spread);
    if ((m_rows % 32) != 0) tracker.record(.partial_last_tile) else tracker.record(.full_tile);
    if (m_rows > 32) tracker.record(.multi_tile);
}

/// Fills `[split_k, m_rows, 256]` (or `[m_rows, 256]` when `split_k == 1`) float32 logits for
/// MODE 52 (`L301` / `L752`), exercising every `RouterLogitBranch` (ties, extreme -50, -inf tail,
/// all-NaN clamp, boundary experts 0 and 255) PLUS a non-associative `SPLIT_K=4` row whose folded
/// value changes under reversed `SPLIT_K` reduction order. Audits the folded f32 logits directly
/// via `harness.auditRouterLogitsF32`.
fn fillSplitNSoftmaxLogitsF32(
    allocator: std.mem.Allocator,
    dst: []f32,
    m_rows: usize,
    split_k: usize,
    seed: u64,
    tracker: *BranchTracker(RouterLogitBranch),
) !void {
    const e_cnt: usize = 256;
    const base_row_buf = try allocator.alloc(f32, m_rows * e_cnt);
    defer allocator.free(base_row_buf);

    // Fill desired folded logits via shared harness generator (all 7 edges when m_rows >= 5).
    var tmp_t: BranchTracker(RouterLogitBranch) = .{};
    harness.fillRouterLogitsF32(base_row_buf, m_rows, e_cnt, 8, seed, .adversarial_all_edges, &tmp_t);

    if (split_k == 1) {
        @memcpy(dst[0 .. m_rows * e_cnt], base_row_buf);
    } else {
        const stride = m_rows * e_cnt;
        const inv_sk: f32 = 1.0 / @as(f32, @floatFromInt(split_k));
        for (0..m_rows) |r| {
            for (0..e_cnt) |e| {
                const v = base_row_buf[r * e_cnt + e];
                if (!std.math.isFinite(v)) {
                    dst[r * e_cnt + e] = v;
                    for (1..split_k) |sk| dst[sk * stride + r * e_cnt + e] = 0.0;
                } else {
                    for (0..split_k) |sk| dst[sk * stride + r * e_cnt + e] = v * inv_sk;
                }
            }
        }
        // Row 4 (normal_spread row): plant non-associative float32 SPLIT_K=4 fold on expert 0
        // (strictly > remaining experts):
        //   Forward  (((16777216.0 + 1.0) + (-16777216.0)) + 2.5) = 2.5   (1.0 absorbed at 2^24)
        //   Reversed (((2.5 + (-16777216.0)) + 1.0) + 16777216.0) = 4.0   (2.5 rounds to +2, +1 absorbs -> 2.0? Wait: check exact!)
        // Use (16777216.0, 1.0, -16777216.0, 4.0):
        //   Forward:  16777216.0 + 1.0 = 16777216.0 -> + (-16777216.0) = 0.0 -> + 4.0 = 4.0
        //   Reversed: 4.0 + (-16777216.0) = -16777212.0 -> + 1.0 = -16777211.0 -> + 16777216.0 = 5.0
        //   Exact 1.0 difference in winning expert logit -> huge bf16 score delta under reversed fold!
        if (m_rows >= 5 and split_k == 4) {
            const r = 4;
            dst[0 * stride + r * e_cnt + 0] = 16777216.0;
            dst[1 * stride + r * e_cnt + 0] = 1.0;
            dst[2 * stride + r * e_cnt + 0] = -16777216.0;
            dst[3 * stride + r * e_cnt + 0] = 4.0;
            // Ensure expert 1 is at 4.0 (strictly finite spread) so softmax score shifts sharply!
            dst[0 * stride + r * e_cnt + 1] = 4.0;
            dst[1 * stride + r * e_cnt + 1] = 0.0;
            dst[2 * stride + r * e_cnt + 1] = 0.0;
            dst[3 * stride + r * e_cnt + 1] = 0.0;
        }
    }

    // Recompute exact forward-folded f32 logits and audit into `tracker` (zero circularity).
    const folded = try allocator.alloc(f32, m_rows * e_cnt);
    defer allocator.free(folded);
    const stride = m_rows * e_cnt;
    for (0..m_rows * e_cnt) |idx| {
        var acc = dst[idx];
        for (1..split_k) |sk| acc += dst[sk * stride + idx];
        folded[idx] = acc;
    }
    harness.auditRouterLogitsF32(folded, m_rows, e_cnt, 8, tracker);
}

const ParRouteBranch = enum {
    expert_zero_active,
    expert_last_active,
    all_256_active,
    r32_eq_15,
    r32_eq_16_cold_edge,
    r32_eq_17_hot_edge,
    r32_eq_18,
    three_plus_tiles,
    count_tie_pair,
    oob_present,
};

const PAR_PLANTED_R15: u32 = 10;
const PAR_PLANTED_R16: u32 = 11;
const PAR_PLANTED_R17: u32 = 13;
const PAR_PLANTED_R18: u32 = 15;
const PAR_PLANTED_TIE_A: u32 = 20;
const PAR_PLANTED_TIE_B: u32 = 25;

fn isParReserved(cand: u32) bool {
    return cand == 0 or cand == 255 or
        cand == PAR_PLANTED_R15 or cand == PAR_PLANTED_R16 or
        cand == PAR_PLANTED_R17 or cand == PAR_PLANTED_R18 or
        cand == PAR_PLANTED_TIE_A or cand == PAR_PLANTED_TIE_B;
}

fn nextParUnreserved(raw: u32) u32 {
    var c = raw % 256;
    var tries: u32 = 0;
    while (isParReserved(c) and tries < 256) : (tries += 1) {
        c = (c + 1) % 256;
    }
    return c;
}

/// Audits a HINT4L parallel route input buffer (`TILE_BM=32, HOT_MIN_M=17`) and records ONLY
/// branches genuinely present in the final buffer into `tracker`.
fn auditParRouteInds(inds: []const u32, tracker: *BranchTracker(ParRouteBranch)) void {
    var hist: [256]u32 = @splat(0);
    var oob: usize = 0;
    for (inds) |ex| {
        if (ex < 256) hist[ex] += 1 else oob += 1;
    }
    if (hist[0] > 0) tracker.record(.expert_zero_active);
    if (hist[255] > 0) tracker.record(.expert_last_active);
    if (oob > 0) tracker.record(.oob_present);

    var active: u32 = 0;
    var has_r15 = false;
    var has_r16 = false;
    var has_r17 = false;
    var has_r18 = false;
    var has_3plus = false;
    for (0..256) |e| {
        const c = hist[e];
        if (c == 0) continue;
        active += 1;
        const q32 = c >> 5;
        const r32 = c & 31;
        if (r32 == 15) has_r15 = true;
        if (r32 == 16) has_r16 = true;
        if (r32 == 17) has_r17 = true;
        if (r32 == 18) has_r18 = true;
        const nt_big = if (r32 >= 17) q32 + 1 else q32;
        const nt_sml = if (r32 >= 17) 0 else (r32 + 15) >> 4;
        if (nt_big + nt_sml >= 3) has_3plus = true;
    }
    if (active == 256) tracker.record(.all_256_active);
    if (has_r15) tracker.record(.r32_eq_15);
    if (has_r16) tracker.record(.r32_eq_16_cold_edge);
    if (has_r17) tracker.record(.r32_eq_17_hot_edge);
    if (has_r18) tracker.record(.r32_eq_18);
    if (has_3plus) tracker.record(.three_plus_tiles);
    if (hist[PAR_PLANTED_TIE_A] >= 2 and hist[PAR_PLANTED_TIE_A] == hist[PAR_PLANTED_TIE_B]) {
        tracker.record(.count_tie_pair);
    }
}

/// Fills HINT4L parallel route inputs across the full `0..255` range (zero `r % 251`), planting
/// undiluted experts at `r32 in {15, 16, 17, 18}` (never overwritten by background fill!), a `3+`
/// tile hot expert on `255` (`c = 65` -> `2` big + `1` small = 3 tiles, placed in block 0 so the
/// `k < blk -> k <= blk` mutant in pass2 stays strictly inside `valid_cnt`), expert `0`, planted
/// count tie (`20`/`25`), all-256-active whenever `P >= 512`, and 2 OOB IDs (`256`, `9999`).
fn fillParRouteInds(
    dst: []u32,
    seed: u64,
    keep_last_in_blk0: bool,
    tracker: *BranchTracker(ParRouteBranch),
) void {
    const p = dst.len;
    if (p == 1) {
        dst[0] = 255;
        auditParRouteInds(dst, tracker);
        return;
    }
    if (p == 2) {
        dst[0] = 255;
        dst[1] = 256;
        auditParRouteInds(dst, tracker);
        return;
    }
    if (p < 224) {
        // Small synthetic P (< 224): full 0..255 range, expert 0, expert 255, tie pair, and OOB.
        for (dst, 0..) |*slot, i| {
            const raw: u32 = @truncate(splitmix64(seed ^ (@as(u64, p) * 101 +% @as(u64, i))));
            slot.* = nextParUnreserved(raw);
        }
        dst[0] = 0;
        dst[1] = 255;
        if (p >= 8) {
            dst[2] = PAR_PLANTED_TIE_A;
            dst[3] = PAR_PLANTED_TIE_A;
            dst[4] = PAR_PLANTED_TIE_B;
            dst[5] = PAR_PLANTED_TIE_B;
        }
        dst[p - 2] = 9999;
        dst[p - 1] = 256;
        auditParRouteInds(dst, tracker);
        return;
    }

    // P >= 224: plant undiluted exact r32 in {15, 16, 17, 18}, 3+ tiles on expert 255 (c=65),
    // tie pair (20, 25 at c=6), expert 0, and (for P >= 512) all 256 experts active!
    var pos: usize = 0;
    // Place all 65 occurrences of expert 255 first (inside block 0: 0..64) when requested,
    // so pass2's `k < blk -> k <= blk` mutant never pushes expert 255 past valid_cnt.
    for (0..65) |_| {
        dst[pos] = 255;
        pos += 1;
    }
    if (p >= 512) {
        // Seed every remaining expert 0..254 once so all 256 experts are guaranteed active!
        for (0..255) |e| {
            dst[pos] = @intCast(e);
            pos += 1;
        }
        for (0..14) |_| { dst[pos] = PAR_PLANTED_R15; pos += 1; } // total 15
        for (0..15) |_| { dst[pos] = PAR_PLANTED_R16; pos += 1; } // total 16
        for (0..16) |_| { dst[pos] = PAR_PLANTED_R17; pos += 1; } // total 17
        for (0..17) |_| { dst[pos] = PAR_PLANTED_R18; pos += 1; } // total 18
        for (0..5) |_| { dst[pos] = PAR_PLANTED_TIE_A; pos += 1; } // total 6
        for (0..5) |_| { dst[pos] = PAR_PLANTED_TIE_B; pos += 1; } // total 6
    } else {
        dst[pos] = 0;
        pos += 1;
        for (0..15) |_| { dst[pos] = PAR_PLANTED_R15; pos += 1; }
        for (0..16) |_| { dst[pos] = PAR_PLANTED_R16; pos += 1; }
        for (0..17) |_| { dst[pos] = PAR_PLANTED_R17; pos += 1; }
        for (0..18) |_| { dst[pos] = PAR_PLANTED_R18; pos += 1; }
        for (0..6) |_| { dst[pos] = PAR_PLANTED_TIE_A; pos += 1; }
        for (0..6) |_| { dst[pos] = PAR_PLANTED_TIE_B; pos += 1; }
    }
    while (pos + 2 < p) : (pos += 1) {
        const raw: u32 = @truncate(splitmix64(seed ^ (@as(u64, p) * 131 +% @as(u64, pos))));
        dst[pos] = nextParUnreserved(raw);
    }
    dst[p - 2] = 9999;
    dst[p - 1] = 256;

    // Deterministic Fisher-Yates shuffle over [shuffle_lo .. p - 2) so valid experts spread across
    // blocks/SGs while keeping the two OOB IDs in tail (and optionally keeping expert 255 in blk 0).
    const shuffle_lo: usize = if (keep_last_in_blk0) 65 else 0;
    var i: usize = p - 2;
    while (i > shuffle_lo + 1) {
        i -= 1;
        const span = i - shuffle_lo + 1;
        const j: usize = shuffle_lo + @as(usize, @intCast(splitmix64(seed ^ @as(u64, i)) % span));
        const tmp = dst[i];
        dst[i] = dst[j];
        dst[j] = tmp;
    }

    auditParRouteInds(dst, tracker);
}

// ---------------------------------------------------------------------------
// v1 Compilation Helper
// ---------------------------------------------------------------------------

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1Kernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    v1_source: []const u8,
    v1_header: []const u8,
    input_names: []const []const u8,
    output_names: []const []const u8,
    targs: []const qs.custom_kernel.TemplateBinding,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    assert_exact_pipeline: bool,
) !V1Compiled {
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = input_names,
        .output_names = output_names,
        .source = v1_source,
        .header = v1_header,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer gen.deinit(allocator);
    if (assert_exact_pipeline) {
        try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    }
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn findRowByLine(record_line: u32) !table.DispatchRow {
    for (table.ROWS) |row| {
        if (row.record_line == record_line) return row;
    }
    return error.MissingTableRow;
}

// ---------------------------------------------------------------------------
// Host-Only Contract & Table Invariant Tests (runs under `zig build test`)
// ---------------------------------------------------------------------------

pub fn runPrefillRouterSortHostContractTests() !void {
    const dispatch = nax_int8.dispatch;
    const pri8 = nax_int8.prefill_router_i8;
    const prs = nax_int8.prefill_route_sort;
    const graphs = nax_int8.graphs;

    try std.testing.expectEqual(table.PREFILL_ROUTER_TOPK, graphs.PREFILL_ROUTER_TOPK);
    try std.testing.expectEqual(table.PREFILL_ROUTER_BM, graphs.PREFILL_ROUTER_BM);
    try std.testing.expectEqual(table.PREFILL_ROUTER_NSG, graphs.PREFILL_ROUTER_NSG);
    try std.testing.expectEqual(table.PREFILL_ROUTER_SPLITN_BN, graphs.PREFILL_ROUTER_SPLITN_BN);
    try std.testing.expectEqual(table.PREFILL_ROUTER_SPLITN_NSG, graphs.PREFILL_ROUTER_SPLITN_NSG);
    try std.testing.expectEqual(table.PREFILL_ROUTER_SPLITN_MAX_M, graphs.PREFILL_ROUTER_SPLITN_MAX_M);
    try std.testing.expectEqual(table.ROUTE_B256_BM, graphs.ROUTE_B256_BM);
    try std.testing.expectEqual(table.ROUTE_B256_NTG, graphs.ROUTE_B256_NTG);
    try std.testing.expectEqual(table.ROUTE_B256_SINGLE_TG_MAX_PAIRS, graphs.ROUTE_B256_SINGLE_TG_MAX_PAIRS);
    try std.testing.expectEqual(table.ROUTE_PAR_TILE_BM, graphs.ROUTE_PAR_TILE_BM);
    try std.testing.expectEqual(table.ROUTE_PAR_HOT_MIN_M, graphs.ROUTE_PAR_HOT_MIN_M);
    try std.testing.expectEqual(table.ROUTE_PAR_FAST_MAX_PAIRS, graphs.ROUTE_PAR_FAST_MAX_PAIRS);
    try std.testing.expectEqual(table.ROUTE_PAR_MAX_PAIRS, graphs.ROUTE_PAR_MAX_PAIRS);

    var ri8_rows: usize = 0;
    var b256_rows: usize = 0;
    var par_rows: usize = 0;
    var checked_shapes: usize = 0;

    for (table.ROWS) |row| {
        if (row.family == .moe_prefill_router_i8) {
            ri8_rows += 1;
            const spec = row.prefill_router_i8 orelse return error.MissingPrefillRouterI8Spec;
            try std.testing.expect(row.v2_graph != null);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expectEqual(@as(u32, 0), row.shape_count_remainder);
            try std.testing.expect(row.shapes.len > 0);
            const kg: usize = spec.k_dim / 256;
            for (row.shapes) |sh| {
                const m: usize = sh.n_dim;
                try std.testing.expectEqual(spec.k_dim, sh.k_dim);
                if (std.mem.eql(u8, spec.kind, "fused")) {
                    const facts: qs.op_contract.Facts(pri8.PrefillRouterI8Arg) = .init(.{
                        .xq = dispatch.makeFakeFacts(&.{ m, spec.k_dim }, .int8, 1),
                        .xs = dispatch.makeFakeFacts(&.{ kg, m }, .float32, 2),
                        .wr_q = dispatch.makeFakeFacts(&.{ spec.e_cnt, spec.k_dim }, .int8, 3),
                        .wr_s = dispatch.makeFakeFacts(&.{ kg, spec.e_cnt }, .float32, 4),
                        .wsg_rot = dispatch.makeFakeFacts(&.{spec.k_dim}, .float32, 5),
                        .inds = dispatch.makeFakeFacts(&.{m * spec.nk}, .uint32, 6),
                        .scores = dispatch.makeFakeFacts(&.{ m, spec.nk }, .bfloat16, 7),
                        .sg_logit = dispatch.makeFakeFacts(&.{m}, .bfloat16, 8),
                    });
                    const v = try qs.op_contract.validate(&pri8.PREFILL_ROUTER_I8_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                } else if (std.mem.eql(u8, spec.kind, "splitn_gemm")) {
                    const logits_f = if (spec.split_k > 1)
                        dispatch.makeFakeFacts(&.{ spec.split_k, m, spec.e_cnt }, .float32, 5)
                    else
                        dispatch.makeFakeFacts(&.{ m, spec.e_cnt }, .float32, 5);
                    const facts: qs.op_contract.Facts(pri8.RouterSplitNGemmArg) = .init(.{
                        .xq = dispatch.makeFakeFacts(&.{ m, spec.k_dim }, .int8, 1),
                        .xs = dispatch.makeFakeFacts(&.{ kg, m }, .float32, 2),
                        .wr_q = dispatch.makeFakeFacts(&.{ spec.e_cnt, spec.k_dim }, .int8, 3),
                        .wr_s = dispatch.makeFakeFacts(&.{ kg, spec.e_cnt }, .float32, 4),
                        .logits = logits_f,
                    });
                    const v = try qs.op_contract.validate(&pri8.ROUTER_SPLITN_GEMM_CONTRACT, .metal, &facts, spec.split_k);
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                    try std.testing.expectEqual(spec.split_k, v.dims.split_k);
                } else {
                    const logits_f = if (spec.split_k > 1)
                        dispatch.makeFakeFacts(&.{ spec.split_k, m, spec.e_cnt }, .float32, 1)
                    else
                        dispatch.makeFakeFacts(&.{ m, spec.e_cnt }, .float32, 1);
                    const facts: qs.op_contract.Facts(pri8.RouterSplitNSoftmaxArg) = .init(.{
                        .logits = logits_f,
                        .xq = dispatch.makeFakeFacts(&.{ m, spec.k_dim }, .int8, 2),
                        .xs = dispatch.makeFakeFacts(&.{ kg, m }, .float32, 3),
                        .wsg_rot = dispatch.makeFakeFacts(&.{spec.k_dim}, .float32, 4),
                        .inds = dispatch.makeFakeFacts(&.{m * spec.nk}, .uint32, 5),
                        .scores = dispatch.makeFakeFacts(&.{ m, spec.nk }, .bfloat16, 6),
                        .sg_logit = dispatch.makeFakeFacts(&.{m}, .bfloat16, 7),
                    });
                    const v = try qs.op_contract.validate(&pri8.ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &facts, spec.split_k);
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                    try std.testing.expectEqual(spec.split_k, v.dims.split_k);
                }
                checked_shapes += 1;
            }
        } else if (row.family == .moe_route_b256) {
            b256_rows += 1;
            const spec = row.route_b256 orelse return error.MissingRouteB256Spec;
            try std.testing.expect(row.v2_graph != null);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expectEqual(@as(u32, 0), row.shape_count_remainder);
            for (row.shapes) |sh| {
                if (std.mem.eql(u8, spec.stage, "tiles")) {
                    const p: u32 = sh.n_dim;
                    // Directly assert generator's k_dim matches v2's b256MaxTiles(p).
                    try std.testing.expectEqual(prs.b256MaxTiles(p), sh.k_dim);
                    const facts: qs.op_contract.Facts(prs.RouteTilesB256Arg) = .init(.{
                        .inds = dispatch.makeFakeFacts(&.{p}, .uint32, 1),
                        .tiles = dispatch.makeFakeFacts(&.{@as(usize, sh.k_dim) * 4}, .uint32, 2),
                        .tcount = dispatch.makeFakeFacts(&.{1}, .uint32, 3),
                        .rmap = dispatch.makeFakeFacts(&.{p}, .uint32, 4),
                        .order = dispatch.makeFakeFacts(&.{p}, .uint32, 5),
                    });
                    const v = try qs.op_contract.validate(&prs.ROUTE_TILES_B256_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(p, v.dims.total_pairs);
                } else if (std.mem.eql(u8, spec.stage, "hist")) {
                    const p: u32 = sh.n_dim;
                    try std.testing.expectEqual(prs.B256_NTG, sh.k_dim);
                    const facts: qs.op_contract.Facts(prs.RouteHistB256Arg) = .init(.{
                        .inds = dispatch.makeFakeFacts(&.{p}, .uint32, 1),
                        .tg_cnt = dispatch.makeFakeFacts(&.{16 * 256}, .uint32, 2),
                        .sg_off = dispatch.makeFakeFacts(&.{16 * 16 * 256}, .uint32, 3),
                    });
                    const v = try qs.op_contract.validate(&prs.ROUTE_HIST_B256_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(p, v.dims.total_pairs);
                } else if (std.mem.eql(u8, spec.stage, "scan")) {
                    // Paired total_pairs for both endpoints (k_dim = min max_tiles, n_dim = max max_tiles).
                    const p_lo: u32 = if (sh.k_dim == 385) 8200 else 141792;
                    const p_hi: u32 = if (sh.n_dim == 416) 10232 else 141792;
                    try std.testing.expectEqual(prs.b256MaxTiles(p_lo), sh.k_dim);
                    try std.testing.expectEqual(prs.b256MaxTiles(p_hi), sh.n_dim);
                    for ([_]struct { p: u32, mt: u32 }{
                        .{ .p = p_lo, .mt = sh.k_dim },
                        .{ .p = p_hi, .mt = sh.n_dim },
                    }) |pair| {
                        const facts: qs.op_contract.Facts(prs.RouteScanB256Arg) = .init(.{
                            .tg_cnt = dispatch.makeFakeFacts(&.{16 * 256}, .uint32, 1),
                            .tiles = dispatch.makeFakeFacts(&.{@as(usize, pair.mt) * 4}, .uint32, 2),
                            .tcount = dispatch.makeFakeFacts(&.{1}, .uint32, 3),
                            .tg_base = dispatch.makeFakeFacts(&.{16 * 256}, .uint32, 4),
                        });
                        const v = try qs.op_contract.validate(&prs.ROUTE_SCAN_B256_CONTRACT, .metal, &facts, pair.p);
                        try std.testing.expectEqual(pair.mt, v.dims.max_tiles);
                    }
                } else {
                    const p: u32 = sh.n_dim;
                    try std.testing.expectEqual(prs.B256_NTG, sh.k_dim);
                    const facts: qs.op_contract.Facts(prs.RouteScatterB256Arg) = .init(.{
                        .inds = dispatch.makeFakeFacts(&.{p}, .uint32, 1),
                        .tg_base = dispatch.makeFakeFacts(&.{16 * 256}, .uint32, 2),
                        .sg_off = dispatch.makeFakeFacts(&.{16 * 16 * 256}, .uint32, 3),
                        .rmap = dispatch.makeFakeFacts(&.{p}, .uint32, 4),
                        .order = dispatch.makeFakeFacts(&.{p}, .uint32, 5),
                    });
                    const v = try qs.op_contract.validate(&prs.ROUTE_SCATTER_B256_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(p, v.dims.total_pairs);
                }
                checked_shapes += 1;
            }
        } else if (row.family == .moe_route_par) {
            par_rows += 1;
            const spec = row.route_par orelse return error.MissingRouteParSpec;
            try std.testing.expect(row.v2_graph != null);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expectEqual(@as(u32, 0), row.shape_count_remainder);
            for (row.shapes) |sh| {
                const p: u32 = sh.n_dim;
                if (std.mem.eql(u8, spec.stage, "fast_inv")) {
                    try std.testing.expectEqual(prs.parMaxTiles(p), sh.k_dim);
                    const facts: qs.op_contract.Facts(prs.RouteParFastInvArg) = .init(.{
                        .inds = dispatch.makeFakeFacts(&.{p}, .uint32, 1),
                        .sorted_pair = dispatch.makeFakeFacts(&.{p}, .uint32, 2),
                        .rmap = dispatch.makeFakeFacts(&.{p}, .uint32, 3),
                        .tiles = dispatch.makeFakeFacts(&.{ sh.k_dim, 4 }, .uint32, 4),
                        .tile_meta = dispatch.makeFakeFacts(&.{4}, .uint32, 5),
                        .inv_pair = dispatch.makeFakeFacts(&.{p}, .uint32, 6),
                    });
                    const v = try qs.op_contract.validate(&prs.ROUTE_PAR_FAST_INV_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(p, v.dims.total_pairs);
                } else if (std.mem.eql(u8, spec.stage, "pass1")) {
                    try std.testing.expectEqual(prs.parNumBlocks(p), sh.k_dim);
                    const facts: qs.op_contract.Facts(prs.RouteParPass1Arg) = .init(.{
                        .inds = dispatch.makeFakeFacts(&.{p}, .uint32, 1),
                        .local_rank = dispatch.makeFakeFacts(&.{p}, .uint8, 2),
                        .block_hist = dispatch.makeFakeFacts(&.{ sh.k_dim, 256 }, .uint32, 3),
                    });
                    const v = try qs.op_contract.validate(&prs.ROUTE_PAR_PASS1_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(p, v.dims.total_pairs);
                } else {
                    try std.testing.expectEqual(prs.parMaxTiles(p), sh.k_dim);
                    const nb: usize = prs.parNumBlocks(p);
                    const facts: qs.op_contract.Facts(prs.RouteParPass2InvArg) = .init(.{
                        .inds = dispatch.makeFakeFacts(&.{p}, .uint32, 1),
                        .local_rank = dispatch.makeFakeFacts(&.{p}, .uint8, 2),
                        .block_hist = dispatch.makeFakeFacts(&.{ nb, 256 }, .uint32, 3),
                        .sorted_pair = dispatch.makeFakeFacts(&.{p}, .uint32, 4),
                        .rmap = dispatch.makeFakeFacts(&.{p}, .uint32, 5),
                        .tiles = dispatch.makeFakeFacts(&.{ sh.k_dim, 4 }, .uint32, 6),
                        .tile_meta = dispatch.makeFakeFacts(&.{4}, .uint32, 7),
                        .inv_pair = dispatch.makeFakeFacts(&.{p}, .uint32, 8),
                    });
                    const v = try qs.op_contract.validate(&prs.ROUTE_PAR_PASS2_INV_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(p, v.dims.total_pairs);
                }
                checked_shapes += 1;
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 5), ri8_rows);
    try std.testing.expectEqual(@as(usize, 4), b256_rows);
    try std.testing.expectEqual(@as(usize, 3), par_rows);
    try std.testing.expectEqual(@as(usize, 31), checked_shapes);

    // Host verification of `fillParRouteInds` + `auditParRouteInds` across all served & edge P.
    const allocator = std.testing.allocator;
    var par_all: BranchTracker(ParRouteBranch) = .{};
    for ([_]usize{ 1, 2, 31, 224, 320, 511, 512, 513, 514, 1025, 2048, 4096 }) |p| {
        const buf = try allocator.alloc(u32, p);
        defer allocator.free(buf);
        var per_shape: BranchTracker(ParRouteBranch) = .{};
        fillParRouteInds(buf, 777 + p, p == 514, &per_shape);
        par_all.merge(per_shape);
        if (p >= 224) {
            try per_shape.assertRequiredReached("host_par_ge224", &.{
                .expert_zero_active,
                .expert_last_active,
                .r32_eq_15,
                .r32_eq_16_cold_edge,
                .r32_eq_17_hot_edge,
                .r32_eq_18,
                .three_plus_tiles,
                .count_tie_pair,
                .oob_present,
            });
        }
        if (p >= 512) {
            try per_shape.assertAllReached("host_par_ge512");
        }
    }
    try par_all.assertAllReached("host_par_all");
}

// ---------------------------------------------------------------------------
// Independent CPU Oracles & B256 Block-Order Comparator
// ---------------------------------------------------------------------------

fn runPrefillRouterF64OracleCheck(
    allocator: std.mem.Allocator,
    m_rows: u32,
    xq: []const i8,
    xs: []const f32,
    wr_q: []const i8,
    wr_s: []const f32,
    wsg_rot: []const f32,
    got_inds: []const u32,
    got_scores: []const u16,
    got_sg: []const u16,
    label: []const u8,
) !void {
    const k_dim: usize = 2048;
    const e_cnt: usize = 256;
    const nk: usize = 8;
    const kg: usize = 8;
    const f32_u = std.math.ldexp(@as(f64, 1.0), -24);

    const logits = try allocator.alloc(f64, e_cnt);
    defer allocator.free(logits);

    for (0..m_rows) |m| {
        var sg_acc: f64 = 0.0;
        var sg_abs: f64 = 0.0;
        for (0..kg) |g| {
            const x_sc: f64 = xs[g * m_rows + m];
            var dot: f64 = 0.0;
            var adot: f64 = 0.0;
            for (0..256) |kk| {
                const c = g * 256 + kk;
                const prod = @as(f64, @floatFromInt(xq[m * k_dim + c])) * @as(f64, wsg_rot[c]);
                dot += prod;
                adot += @abs(prod);
            }
            sg_acc += dot * x_sc;
            sg_abs += adot * @abs(x_sc);
        }
        const got_sg_f64: f64 = @floatCast(bf16BitsToF32(got_sg[m]));
        const sg_bound = 0.5 * @max(bf16Ulp(sg_acc), bf16Ulp(got_sg_f64)) + 512.0 * f32_u * sg_abs + 1e-6;
        if (@abs(got_sg_f64 - sg_acc) > sg_bound) {
            std.debug.print("[PR8-F64-ORACLE FAIL] {s} sg_logit m={d} want={d:.6} got={d:.6} bound={e:.3}\n", .{ label, m, sg_acc, got_sg_f64, sg_bound });
            return error.OracleBoundExceeded;
        }

        var max_l: f64 = -std.math.inf(f64);
        for (0..e_cnt) |e| {
            var acc: f64 = 0.0;
            for (0..kg) |g| {
                var idot: i32 = 0;
                for (0..256) |kk| {
                    const c = g * 256 + kk;
                    idot += @as(i32, xq[m * k_dim + c]) * @as(i32, wr_q[e * k_dim + c]);
                }
                acc += @as(f64, @floatFromInt(idot)) * (@as(f64, xs[g * m_rows + m]) * @as(f64, wr_s[g * e_cnt + e]));
            }
            logits[e] = acc;
            if (acc > max_l) max_l = acc;
        }

        var denom: f64 = 0.0;
        for (logits) |v| denom += @exp(v - max_l);
        var used: [e_cnt]bool = @splat(false);
        var top_idx: [nk]u32 = undefined;
        var top_w: [nk]f64 = undefined;
        var tot_w: f64 = 0.0;
        for (0..nk) |k_i| {
            var best_v: f64 = -std.math.inf(f64);
            var best_e: usize = 0;
            for (0..e_cnt) |e| {
                if (!used[e] and logits[e] >= best_v) {
                    best_v = logits[e];
                    best_e = e;
                }
            }
            used[best_e] = true;
            top_idx[k_i] = @intCast(best_e);
            top_w[k_i] = @exp(best_v - max_l) / denom;
            tot_w += top_w[k_i];
        }
        const inv_tot = if (tot_w > 0.0) 1.0 / tot_w else 0.0;
        for (0..nk) |k_i| {
            if (got_inds[m * nk + k_i] != top_idx[k_i]) {
                std.debug.print("[PR8-F64-ORACLE FAIL] {s} inds m={d} k={d} want={d} got={d}\n", .{ label, m, k_i, top_idx[k_i], got_inds[m * nk + k_i] });
                return error.OracleBoundExceeded;
            }
            const want_sc = top_w[k_i] * inv_tot;
            const got_sc: f64 = @floatCast(bf16BitsToF32(got_scores[m * nk + k_i]));
            const sc_bound = 2.0 * @max(bf16Ulp(want_sc), bf16Ulp(got_sc)) + 1e-4;
            if (@abs(got_sc - want_sc) > sc_bound) {
                std.debug.print("[PR8-F64-ORACLE FAIL] {s} score m={d} k={d} want={d:.6} got={d:.6} bound={e:.3}\n", .{ label, m, k_i, want_sc, got_sc, sc_bound });
                return error.OracleBoundExceeded;
            }
        }
    }
}

/// Verifies `L369` (`ntg=1`) and `L161` (`ntg=16`) `rmap` and `order` against v1:
///   1. Checks every `(tg, sg, expert)` block boundary matches the exact sorted-expert + `(tg, sg)`
///      prefix offsets (catching any reversed per-sg or per-tg offset loop!).
///   2. Inside each `(tg, sg, expert)` block, asserts `rmap[pos] == order[pos] / 8`,
///      `order[pos] in [s_lo(tg, sg), s_hi(tg, sg))`, `inds[order[pos]] == expert`, AND exact
///      set equality between `v1_a.order` and `v2.order`!
///   3. If `v1_a` and `v1_b` (two independent v1 launches) are bit-identical on `[0..valid_total)`,
///      ALSO requires bit-for-bit equality `v1_a == v2` on `rmap[0..valid_total)` and `order[0..valid_total)`!
///   4. Verifies every unwritten logical slot `[valid_total..P)` stays at its side's sentinel and
///      guard tails are untouched!
fn verifyB256ScatterAgainstV1(
    allocator: std.mem.Allocator,
    inds: []const u32,
    ntg: u32,
    rm_v1_a: GuardedTensor,
    ord_v1_a: GuardedTensor,
    rm_v1_b: GuardedTensor,
    ord_v1_b: GuardedTensor,
    rm_v2: GuardedTensor,
    ord_v2: GuardedTensor,
    label: []const u8,
) !bool {
    const e_cnt: usize = 256;
    const nsg: u32 = 16;
    const topk: u32 = 8;
    const total_pairs: u32 = @intCast(inds.len);

    // 1. Compute exact (tg, sg, ex) counts from inds using v1's exact range partitioning.
    const blk_cnts = try allocator.alloc(u32, @as(usize, ntg) * @as(usize, nsg) * e_cnt);
    defer allocator.free(blk_cnts);
    @memset(blk_cnts, 0);

    var counts: [e_cnt]u32 = @splat(0);
    var valid_total: usize = 0;
    const per_tg: u32 = (total_pairs + ntg - 1) / ntg;
    for (0..ntg) |tg_i| {
        const tg_lo: u32 = @as(u32, @intCast(tg_i)) * per_tg;
        const tg_hi: u32 = @min(total_pairs, tg_lo + per_tg);
        const tg_n: u32 = if (tg_hi > tg_lo) tg_hi - tg_lo else 0;
        const per_sg: u32 = (tg_n + nsg - 1) / nsg;
        for (0..nsg) |sg_i| {
            const s_lo: u32 = tg_lo + @as(u32, @intCast(sg_i)) * per_sg;
            const s_hi: u32 = @min(tg_hi, s_lo + per_sg);
            var i: u32 = s_lo;
            while (i < s_hi) : (i += 1) {
                const ex = inds[i];
                if (ex < e_cnt) {
                    counts[ex] += 1;
                    blk_cnts[(tg_i * nsg + sg_i) * e_cnt + ex] += 1;
                    valid_total += 1;
                }
            }
        }
    }

    // Exact sorted expert order (desc count, asc expert id) -> exp_base[ex].
    var perm: [e_cnt]u32 = undefined;
    for (0..e_cnt) |i| perm[i] = @intCast(i);
    for (0..e_cnt) |i| {
        for (i + 1..e_cnt) |j| {
            const ci = counts[perm[i]];
            const cj = counts[perm[j]];
            if (cj > ci or (cj == ci and perm[j] < perm[i])) {
                const tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
            }
        }
    }
    var exp_base: [e_cnt]u32 = @splat(0);
    var acc_off: u32 = 0;
    for (0..e_cnt) |rank| {
        const ex = perm[rank];
        exp_base[ex] = acc_off;
        acc_off += counts[ex];
    }

    // 2. Check unwritten logical slots [valid_total..P) and guard tails on ALL three outputs!
    const rm_a = rm_v1_a.raw.hostSlice(u32).?;
    const ord_a = ord_v1_a.raw.hostSlice(u32).?;
    const rm_b = rm_v1_b.raw.hostSlice(u32).?;
    const ord_b = ord_v1_b.raw.hostSlice(u32).?;
    const rm_2 = rm_v2.raw.hostSlice(u32).?;
    const ord_2 = ord_v2.raw.hostSlice(u32).?;

    for (valid_total..rm_v1_a.raw.hostSlice(u32).?.len) |idx| {
        if (rm_a[idx] != harness.SENTINEL_U32_V1 or ord_a[idx] != harness.SENTINEL_U32_V1 or
            rm_b[idx] != harness.SENTINEL_U32_V1 or ord_b[idx] != harness.SENTINEL_U32_V1 or
            rm_2[idx] != harness.SENTINEL_U32_V2 or ord_2[idx] != harness.SENTINEL_U32_V2)
        {
            std.debug.print("[PR8-B256-UNWRITTEN] {s} idx={d} (valid_total={d} P={d})\n", .{ label, idx, valid_total, total_pairs });
            return error.UnwrittenLogicalSlotModified;
        }
    }

    // 3. Check exact (tg, sg, expert) block boundaries & exact set equality vs v1 inside every block.
    var s1_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer s1_buf.deinit(allocator);
    var s2_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer s2_buf.deinit(allocator);

    for (0..e_cnt) |ex| {
        var cur: u32 = exp_base[ex];
        for (0..ntg) |tg_i| {
            const tg_lo: u32 = @as(u32, @intCast(tg_i)) * per_tg;
            const tg_hi: u32 = @min(total_pairs, tg_lo + per_tg);
            const tg_n: u32 = if (tg_hi > tg_lo) tg_hi - tg_lo else 0;
            const per_sg: u32 = (tg_n + nsg - 1) / nsg;
            for (0..nsg) |sg_i| {
                const c = blk_cnts[(tg_i * nsg + sg_i) * e_cnt + ex];
                if (c == 0) continue;
                const s_lo: u32 = tg_lo + @as(u32, @intCast(sg_i)) * per_sg;
                const s_hi: u32 = @min(tg_hi, s_lo + per_sg);

                s1_buf.clearRetainingCapacity();
                s2_buf.clearRetainingCapacity();
                try s1_buf.ensureTotalCapacity(allocator, c);
                try s2_buf.ensureTotalCapacity(allocator, c);
                for (0..c) |k| {
                    const pos = cur + @as(u32, @intCast(k));
                    const p1 = ord_a[pos];
                    const p2 = ord_2[pos];
                    if (p1 < s_lo or p1 >= s_hi or inds[p1] != ex or rm_a[pos] != p1 / topk) {
                        std.debug.print("[PR8-B256-BLOCK FAIL] {s} v1 pos={d} ex={d} p1={d} range=[{d},{d})\n", .{ label, pos, ex, p1, s_lo, s_hi });
                        return error.BlockOrderMismatch;
                    }
                    if (p2 < s_lo or p2 >= s_hi or inds[p2] != ex or rm_2[pos] != p2 / topk) {
                        std.debug.print("[PR8-B256-BLOCK FAIL] {s} v2 pos={d} ex={d} p2={d} range=[{d},{d})\n", .{ label, pos, ex, p2, s_lo, s_hi });
                        return error.BlockOrderMismatch;
                    }
                    s1_buf.appendAssumeCapacity(p1);
                    s2_buf.appendAssumeCapacity(p2);
                }
                std.mem.sort(u32, s1_buf.items, {}, std.sort.asc(u32));
                std.mem.sort(u32, s2_buf.items, {}, std.sort.asc(u32));
                if (!std.mem.eql(u32, s1_buf.items, s2_buf.items)) {
                    std.debug.print("[PR8-B256-BLOCK FAIL] {s} set mismatch in (tg={d},sg={d},ex={d})\n", .{ label, tg_i, sg_i, ex });
                    return error.BlockOrderMismatch;
                }
                cur += c;
            }
        }
    }

    // 4. Check v1 bit-reproducibility between two runs; if v1 is bit-reproducible, require v1 == v2 bit-for-bit!
    const v1_reproducible = std.mem.eql(u32, rm_a[0..valid_total], rm_b[0..valid_total]) and
        std.mem.eql(u32, ord_a[0..valid_total], ord_b[0..valid_total]);
    if (v1_reproducible) {
        if (!std.mem.eql(u32, rm_a[0..valid_total], rm_2[0..valid_total]) or
            !std.mem.eql(u32, ord_a[0..valid_total], ord_2[0..valid_total]))
        {
            std.debug.print("[PR8-B256-BIT-DIFF] {s}: v1 was bit-reproducible across 2 runs, but v2 differed on rmap/order!\n", .{label});
            return error.BitMismatch;
        }
    }
    return v1_reproducible;
}

fn verifyB256TilesCpuOracle(
    inds: []const u32,
    got_tiles: []const u32,
    got_tcount: u32,
    label: []const u8,
) !void {
    const e_cnt: usize = 256;
    const bm: u32 = 64;
    var counts: [e_cnt]u32 = @splat(0);
    for (inds) |ex| {
        if (ex < e_cnt) counts[ex] += 1;
    }
    var perm: [e_cnt]u32 = undefined;
    for (0..e_cnt) |i| perm[i] = @intCast(i);
    for (0..e_cnt) |i| {
        for (i + 1..e_cnt) |j| {
            const ci = counts[perm[i]];
            const cj = counts[perm[j]];
            if (cj > ci or (cj == ci and perm[j] < perm[i])) {
                const tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
            }
        }
    }
    var off: u32 = 0;
    var tot_tiles: u32 = 0;
    for (0..e_cnt) |rank| {
        const ex = perm[rank];
        const c = counts[ex];
        const nt = if (c > 0) (c + bm - 1) / bm else 0;
        for (0..nt) |t_i| {
            const dst_t = (tot_tiles + @as(u32, @intCast(t_i))) * 4;
            const want_off = off + @as(u32, @intCast(t_i)) * bm;
            const want_rows = @min(bm, c - @as(u32, @intCast(t_i)) * bm);
            if (got_tiles[dst_t] != want_off or got_tiles[dst_t + 1] != ex or
                got_tiles[dst_t + 2] != want_rows or got_tiles[dst_t + 3] != 0)
            {
                std.debug.print("[PR8-B256-ORACLE FAIL] {s} tile={d}\n", .{ label, tot_tiles + t_i });
                return error.OracleBoundExceeded;
            }
        }
        off += c;
        tot_tiles += nt;
    }
    if (got_tcount != tot_tiles) return error.OracleBoundExceeded;
}

fn verifyParRouteCpuOracle(
    inds: []const u32,
    got_sorted_pair: []const u32,
    got_rmap: []const u32,
    got_tiles: []const u32,
    got_tile_meta: []const u32,
    got_inv_pair: []const u32,
    label: []const u8,
) !void {
    const e_cnt: usize = 256;
    const tile_bm: u32 = 32;
    const topk: u32 = 8;
    const hot_min_m: u32 = 17;

    var counts: [e_cnt]u32 = @splat(0);
    for (inds) |ex| {
        if (ex < e_cnt) counts[ex] += 1;
    }

    var exp_off: [e_cnt]u32 = @splat(0);
    var nt_big: [e_cnt]u32 = @splat(0);
    var nt_sml: [e_cnt]u32 = @splat(0);
    var p_acc: u32 = 0;
    var tot_big: u32 = 0;
    var tot_sml: u32 = 0;
    var num_act: u32 = 0;
    for (0..e_cnt) |e| {
        exp_off[e] = p_acc;
        const c = counts[e];
        p_acc += c;
        if (c > 0) {
            num_act += 1;
            const q32 = c >> 5;
            const r32 = c & 31;
            if (r32 >= hot_min_m) {
                nt_big[e] = q32 + 1;
                nt_sml[e] = 0;
            } else {
                nt_big[e] = q32;
                nt_sml[e] = (r32 + 15) >> 4;
            }
            tot_big += nt_big[e];
            tot_sml += nt_sml[e];
        }
    }

    const tot_tiles = tot_big + tot_sml;
    if (got_tile_meta[0] != num_act or got_tile_meta[1] != tot_tiles or
        got_tile_meta[2] != tot_big or got_tile_meta[3] != tot_sml)
    {
        std.debug.print("[PR8-PAR-ORACLE FAIL] {s} tile_meta\n", .{label});
        return error.OracleBoundExceeded;
    }

    var tb_cursor: u32 = 0;
    var ts_cursor: u32 = tot_big;
    for (0..e_cnt) |e| {
        const c = counts[e];
        for (0..nt_big[e]) |j| {
            const dst_t = (tb_cursor + @as(u32, @intCast(j))) * 4;
            const want_off = exp_off[e] + @as(u32, @intCast(j)) * tile_bm;
            const want_rows = @min(tile_bm, c - @as(u32, @intCast(j)) * tile_bm);
            if (got_tiles[dst_t] != e or got_tiles[dst_t + 1] != want_off or
                got_tiles[dst_t + 2] != want_rows or got_tiles[dst_t + 3] != 0)
            {
                return error.OracleBoundExceeded;
            }
        }
        tb_cursor += nt_big[e];
        if (nt_sml[e] != 0) {
            const p_sml0 = exp_off[e] + nt_big[e] * tile_bm;
            const c_rem = c - nt_big[e] * tile_bm;
            for (0..nt_sml[e]) |j| {
                const dst_t = (ts_cursor + @as(u32, @intCast(j))) * 4;
                const want_off = p_sml0 + @as(u32, @intCast(j)) * 16;
                const want_rows = @min(@as(u32, 16), c_rem - @as(u32, @intCast(j)) * 16);
                if (got_tiles[dst_t] != e or got_tiles[dst_t + 1] != want_off or
                    got_tiles[dst_t + 2] != want_rows or got_tiles[dst_t + 3] != 0)
                {
                    std.debug.print("[PR8-PAR-ORACLE FAIL] {s} sml tile e={d} j={d}\n", .{ label, e, j });
                    return error.OracleBoundExceeded;
                }
            }
            ts_cursor += nt_sml[e];
        }
    }

    var cursor = exp_off;
    for (inds, 0..) |ex, pair_i| {
        if (ex < e_cnt) {
            const wp = cursor[ex];
            cursor[ex] += 1;
            if (got_sorted_pair[wp] != pair_i or got_rmap[wp] != pair_i / topk or got_inv_pair[pair_i] != wp) {
                std.debug.print("[PR8-PAR-ORACLE FAIL] {s} scatter pair={d} wp={d}\n", .{ label, pair_i, wp });
                return error.OracleBoundExceeded;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Paired Interleaved A/B/B/A Runner Helper
// ---------------------------------------------------------------------------

const AbbaTiming = struct {
    v1_med_us: f64,
    v2_med_us: f64,
};

fn runPairedAbba(
    comptime ContextT: type,
    ctx_p: *const ContextT,
    comptime runV1: fn (*const ContextT) anyerror!f64,
    comptime runV2: fn (*const ContextT) anyerror!f64,
) !AbbaTiming {
    for (0..ABBA_WARMUP) |_| {
        _ = try runV1(ctx_p);
        _ = try runV2(ctx_p);
    }
    var v1_s: [ABBA_CALLS_PER_ARM]f64 = undefined;
    var v2_s: [ABBA_CALLS_PER_ARM]f64 = undefined;
    var k1: usize = 0;
    var k2: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            v1_s[k1] = try runV1(ctx_p);
            k1 += 1;
            v2_s[k2] = try runV2(ctx_p);
            k2 += 1;
            v2_s[k2] = try runV2(ctx_p);
            k2 += 1;
            v1_s[k1] = try runV1(ctx_p);
            k1 += 1;
        }
    }
    return .{ .v1_med_us = medianUs(&v1_s), .v2_med_us = medianUs(&v2_s) };
}

// ---------------------------------------------------------------------------
// Reusable Per-Stage v1-vs-v2 Comparators (Shared by Recorded Shapes & Synthetic Edges)
// ---------------------------------------------------------------------------

fn compareL132Shape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    hdr_full: []const u8,
    m_rows: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(PrefillRouterI8Branch),
) !?AbbaTiming {
    const pri8 = nax_int8.prefill_router_i8;
    const spec = row.prefill_router_i8.?;
    const v2_graph_want = row.v2_graph.?;
    const k_dim = spec.k_dim;
    const e_cnt = spec.e_cnt;
    const kg = k_dim / 256;
    try arena.reset();

    const xq = try arena.allocTensor(&.{ i32d(m_rows), i32d(k_dim) }, .int8);
    const xs = try arena.allocTensor(&.{ i32d(kg), i32d(m_rows) }, .float32);
    const wr_q = try arena.allocTensor(&.{ i32d(e_cnt), i32d(k_dim) }, .int8);
    const wr_s = try arena.allocTensor(&.{ i32d(kg), i32d(e_cnt) }, .float32);
    const wsg = try arena.allocTensor(&.{i32d(k_dim)}, .float32);
    fillPrefillRouterI8Inputs(m_rows, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wr_q.hostSlice(i8).?, wr_s.hostSlice(f32).?, wsg.hostSlice(f32).?, seed, tracker);

    const inds1 = try allocGuardedTensor(arena, &.{i32d(m_rows * spec.nk)}, .uint32, false);
    const sc1 = try allocGuardedTensor(arena, &.{ i32d(m_rows), i32d(spec.nk) }, .bfloat16, false);
    const sg1 = try allocGuardedTensor(arena, &.{i32d(m_rows)}, .bfloat16, false);
    const inds2 = try allocGuardedTensor(arena, &.{i32d(m_rows * spec.nk)}, .uint32, true);
    const sc2 = try allocGuardedTensor(arena, &.{ i32d(m_rows), i32d(spec.nk) }, .bfloat16, true);
    const sg2 = try allocGuardedTensor(arena, &.{i32d(m_rows)}, .bfloat16, true);

    const in_names = [_][]const u8{ "XQ", "XS", "WR_Q", "WR_S", "WSG_ROT" };
    const out_names = [_][]const u8{ "INDS", "SCORES", "SG_LOGIT" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "TOUT", .value = .{ .dtype = try parseDType(spec.tout) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "E", .value = .{ .int = @intCast(e_cnt) } },
        .{ .name = "NK", .value = .{ .int = @intCast(spec.nk) } },
        .{ .name = "BM_T", .value = .{ .int = @intCast(spec.bm_t) } },
        .{ .name = "NSG_T", .value = .{ .int = @intCast(spec.nsg_t) } },
    };
    const v1_ins = [_]qs.Tensor{ xq, xs, wr_q, wr_s, wsg };
    const v1_outs = [_]qs.Tensor{ inds1.view, sc1.view, sg1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, hdr_full, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ ((m_rows + 31) / 32) * 256, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 256, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try pri8.encodeMoeRouterTopkGatePrefillI8(ctx.dev, &ctx.pipelines, &enc, .{
        .xq = xq, .xs = xs, .wr_q = wr_q, .wr_s = wr_s, .wsg_rot = wsg,
        .inds = inds2.view, .scores = sc2.view, .sg_logit = sg2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    const outs = [_]OutputPair{
        .{ .name = "L132.inds", .v1 = inds1, .v2 = inds2 },
        .{ .name = "L132.scores", .v1 = sc1, .v2 = sc2 },
        .{ .name = "L132.sg_logit", .v1 = sg1, .v2 = sg2 },
    };
    try verifyAllOutputsExact(&outs, "L132");

    // Verify planted deterministic tie-break on row 0 ({0, 17, 49, 255}) and row 1 ({0..7}).
    const got_i = inds2.view.hostSlice(u32).?;
    try std.testing.expectEqual(@as(u32, 255), got_i[0]);
    try std.testing.expectEqual(@as(u32, 49), got_i[1]);
    try std.testing.expectEqual(@as(u32, 17), got_i[2]);
    try std.testing.expectEqual(@as(u32, 0), got_i[3]);
    if (m_rows >= 2) {
        for (0..8) |k_i| try std.testing.expectEqual(@as(u32, @intCast(255 - k_i)), got_i[8 + k_i]);
    }
    if (m_rows <= 64) {
        try runPrefillRouterF64OracleCheck(allocator, m_rows, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wr_q.hostSlice(i8).?, wr_s.hostSlice(f32).?, wsg.hostSlice(f32).?, inds2.view.hostSlice(u32).?, sc2.view.hostSlice(u16).?, sg2.view.hostSlice(u16).?, "L132");
    }

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [5]qs.Tensor, outs1: [3]qs.Tensor, outs2: [3]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ inds2.view, sc2.view, sg2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_router_i8.encodeMoeRouterTopkGatePrefillI8(x.c.dev, &x.c.pipelines, &enc_t, .{
                .xq = x.ins[0], .xs = x.ins[1], .wr_q = x.ins[2], .wr_s = x.ins[3], .wsg_rot = x.ins[4],
                .inds = x.outs2[0], .scores = x.outs2[1], .sg_logit = x.outs2[2],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareSplitNGemmShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    hdr_full: []const u8,
    m_rows: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
) !?AbbaTiming {
    const pri8 = nax_int8.prefill_router_i8;
    const spec = row.prefill_router_i8.?;
    const v2_graph_want = row.v2_graph.?;
    const k_dim = spec.k_dim;
    const e_cnt = spec.e_cnt;
    const kg = k_dim / 256;
    try arena.reset();

    const xq = try arena.allocTensor(&.{ i32d(m_rows), i32d(k_dim) }, .int8);
    const xs = try arena.allocTensor(&.{ i32d(kg), i32d(m_rows) }, .float32);
    const wr_q = try arena.allocTensor(&.{ i32d(e_cnt), i32d(k_dim) }, .int8);
    const wr_s = try arena.allocTensor(&.{ i32d(kg), i32d(e_cnt) }, .float32);
    var dummy_t: BranchTracker(PrefillRouterI8Branch) = .{};
    fillPrefillRouterI8Inputs(m_rows, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wr_q.hostSlice(i8).?, wr_s.hostSlice(f32).?, null, seed, &dummy_t);

    const log1 = if (spec.split_k > 1)
        try allocGuardedTensor(arena, &.{ i32d(spec.split_k), i32d(m_rows), i32d(e_cnt) }, .float32, false)
    else
        try allocGuardedTensor(arena, &.{ i32d(m_rows), i32d(e_cnt) }, .float32, false);
    const log2 = if (spec.split_k > 1)
        try allocGuardedTensor(arena, &.{ i32d(spec.split_k), i32d(m_rows), i32d(e_cnt) }, .float32, true)
    else
        try allocGuardedTensor(arena, &.{ i32d(m_rows), i32d(e_cnt) }, .float32, true);

    const in_names = [_][]const u8{ "XQ", "XS", "WR_Q", "WR_S" };
    const out_names = [_][]const u8{"LOGITS"};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "E", .value = .{ .int = @intCast(e_cnt) } },
        .{ .name = "BM_T", .value = .{ .int = @intCast(spec.bm_t) } },
        .{ .name = "BN_T", .value = .{ .int = @intCast(spec.bn_t) } },
        .{ .name = "NSG_T", .value = .{ .int = @intCast(spec.nsg_t) } },
        .{ .name = "SPLIT_K", .value = .{ .int = @intCast(spec.split_k) } },
    };
    const v1_ins = [_]qs.Tensor{ xq, xs, wr_q, wr_s };
    const v1_outs = [_]qs.Tensor{log1.view};
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, hdr_full, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ (e_cnt / spec.bn_t) * 128, (m_rows + spec.bm_t - 1) / spec.bm_t, spec.split_k };
    const tg_v1: [3]u32 = want_tg orelse .{ 128, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try pri8.encodeMoeRouterSplitNGemmI8(ctx.dev, &ctx.pipelines, &enc, .{
        .xq = xq, .xs = xs, .wr_q = wr_q, .wr_s = wr_s, .logits = log2.view, .split_k = spec.split_k,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(grid_v1[1], res.grid[1]);
    try std.testing.expectEqual(grid_v1[2], res.grid[2]);
    try std.testing.expectEqual(tg_v1, res.tg);
    try verifyAllOutputsExact(&.{.{ .name = "splitn_gemm.logits", .v1 = log1, .v2 = log2 }}, "splitn_gemm");

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [4]qs.Tensor, out1: [1]qs.Tensor, out2: qs.Tensor, split_k: u32, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .out1 = v1_outs, .out2 = log2.view, .split_k = spec.split_k, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.out1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_router_i8.encodeMoeRouterSplitNGemmI8(x.c.dev, &x.c.pipelines, &enc_t, .{
                .xq = x.ins[0], .xs = x.ins[1], .wr_q = x.ins[2], .wr_s = x.ins[3], .logits = x.out2, .split_k = x.split_k,
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareSplitNSoftmaxShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    hdr_full: []const u8,
    m_rows: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(RouterLogitBranch),
) !?AbbaTiming {
    const pri8 = nax_int8.prefill_router_i8;
    const spec = row.prefill_router_i8.?;
    const v2_graph_want = row.v2_graph.?;
    const k_dim = spec.k_dim;
    const e_cnt = spec.e_cnt;
    const kg = k_dim / 256;
    try arena.reset();

    const logits = if (spec.split_k > 1)
        try arena.allocTensor(&.{ i32d(spec.split_k), i32d(m_rows), i32d(e_cnt) }, .float32)
    else
        try arena.allocTensor(&.{ i32d(m_rows), i32d(e_cnt) }, .float32);
    const xq = try arena.allocTensor(&.{ i32d(m_rows), i32d(k_dim) }, .int8);
    const xs = try arena.allocTensor(&.{ i32d(kg), i32d(m_rows) }, .float32);
    const wsg = try arena.allocTensor(&.{i32d(k_dim)}, .float32);
    try fillSplitNSoftmaxLogitsF32(allocator, logits.hostSlice(f32).?, m_rows, spec.split_k, seed, tracker);
    fillDeterministicI8(xq.hostSlice(i8).?, seed +% 11);
    fillDeterministicF32Range(xs.hostSlice(f32).?, seed +% 21, 0.005, 0.03);
    fillDeterministicF32Range(wsg.hostSlice(f32).?, seed +% 31, -0.05, 0.05);

    const inds1 = try allocGuardedTensor(arena, &.{i32d(m_rows * spec.nk)}, .uint32, false);
    const sc1 = try allocGuardedTensor(arena, &.{ i32d(m_rows), i32d(spec.nk) }, .bfloat16, false);
    const sg1 = try allocGuardedTensor(arena, &.{i32d(m_rows)}, .bfloat16, false);
    const inds2 = try allocGuardedTensor(arena, &.{i32d(m_rows * spec.nk)}, .uint32, true);
    const sc2 = try allocGuardedTensor(arena, &.{ i32d(m_rows), i32d(spec.nk) }, .bfloat16, true);
    const sg2 = try allocGuardedTensor(arena, &.{i32d(m_rows)}, .bfloat16, true);

    const in_names = [_][]const u8{ "LOGITS", "XQ", "XS", "WSG_ROT" };
    const out_names = [_][]const u8{ "INDS", "SCORES", "SG_LOGIT" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "TOUT", .value = .{ .dtype = try parseDType(spec.tout) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "E", .value = .{ .int = @intCast(e_cnt) } },
        .{ .name = "NK", .value = .{ .int = @intCast(spec.nk) } },
        .{ .name = "SPLIT_K", .value = .{ .int = @intCast(spec.split_k) } },
    };
    const v1_ins = [_]qs.Tensor{ logits, xq, xs, wsg };
    const v1_outs = [_]qs.Tensor{ inds1.view, sc1.view, sg1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, hdr_full, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ m_rows * 32, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 32, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try pri8.encodeMoeRouterSplitNSoftmaxI8(ctx.dev, &ctx.pipelines, &enc, .{
        .logits = logits, .xq = xq, .xs = xs, .wsg_rot = wsg,
        .inds = inds2.view, .scores = sc2.view, .sg_logit = sg2.view, .split_k = spec.split_k,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    const outs = [_]OutputPair{
        .{ .name = "splitn_softmax.inds", .v1 = inds1, .v2 = inds2 },
        .{ .name = "splitn_softmax.scores", .v1 = sc1, .v2 = sc2 },
        .{ .name = "splitn_softmax.sg_logit", .v1 = sg1, .v2 = sg2 },
    };
    try verifyAllOutputsExact(&outs, "splitn_softmax");

    // Verify adversarial rows on M >= 4: row 0 = -50 tie (255..248), row 1 = -inf clamp tail (E-1),
    // row 2 = all-NaN clamp (E-1), row 3 = 4-way tie ({255, 49, 17, 0}).
    const got_i = inds2.view.hostSlice(u32).?;
    for (0..8) |k_i| try std.testing.expectEqual(@as(u32, @intCast(255 - k_i)), got_i[k_i]);
    try std.testing.expectEqual(@as(u32, 255), got_i[8 + 6]);
    try std.testing.expectEqual(@as(u32, 255), got_i[8 + 7]);
    for (0..8) |k_i| try std.testing.expectEqual(@as(u32, 255), got_i[16 + k_i]);
    try std.testing.expectEqual(@as(u32, 255), got_i[24 + 0]);
    try std.testing.expectEqual(@as(u32, 49), got_i[24 + 1]);
    try std.testing.expectEqual(@as(u32, 17), got_i[24 + 2]);
    try std.testing.expectEqual(@as(u32, 0), got_i[24 + 3]);

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [4]qs.Tensor, outs1: [3]qs.Tensor, outs2: [3]qs.Tensor, split_k: u32, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ inds2.view, sc2.view, sg2.view }, .split_k = spec.split_k, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_router_i8.encodeMoeRouterSplitNSoftmaxI8(x.c.dev, &x.c.pipelines, &enc_t, .{
                .logits = x.ins[0], .xq = x.ins[1], .xs = x.ins[2], .wsg_rot = x.ins[3],
                .inds = x.outs2[0], .scores = x.outs2[1], .sg_logit = x.outs2[2], .split_k = x.split_k,
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareB256TilesShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(RouteIndsBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_b256.?;
    const v2_graph_want = row.v2_graph.?;
    const mt = prs.b256MaxTiles(p);
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
    harness.fillRouteInds(inds.hostSlice(u32).?, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 64, .seed = seed }, tracker);

    const t1 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, false);
    const tc1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);
    const rm1_a = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const ord1_a = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const t1_b = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, false);
    const tc1_b = try allocGuardedTensor(arena, &.{1}, .uint32, false);
    const rm1_b = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const ord1_b = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const t2 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, true);
    const tc2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);
    const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
    const ord2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);

    const in_names = [_][]const u8{"INDS"};
    const out_names = [_][]const u8{ "TILES", "TCOUNT", "RMAP", "ORDER" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(spec.topk) } },
        .{ .name = "BM", .value = .{ .int = @intCast(spec.bm) } },
    };
    const v1_ins = [_]qs.Tensor{inds};
    const v1_outs_a = [_]qs.Tensor{ t1.view, tc1.view, rm1_a.view, ord1_a.view };
    const v1_outs_b = [_]qs.Tensor{ t1_b.view, tc1_b.view, rm1_b.view, ord1_b.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs_a, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ 512, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 512, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs_a, grid_v1, tg_v1, null);
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs_b, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteTilesB256(ctx.dev, &ctx.pipelines, &enc, .{
        .inds = inds, .tiles = t2.view, .tcount = tc2.view, .rmap = rm2.view, .order = ord2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    const used_t = tc2.view.hostSlice(u32).?[0];
    try verifyAllOutputsExact(&.{
        .{ .name = "L369.tcount", .v1 = tc1, .v2 = tc2 },
        .{ .name = "L369.tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
    }, "L369");
    try verifyB256TilesCpuOracle(inds.hostSlice(u32).?, t2.view.hostSlice(u32).?, used_t, "L369");
    const repro = try verifyB256ScatterAgainstV1(allocator, inds.hostSlice(u32).?, 1, rm1_a, ord1_a, rm1_b, ord1_b, rm2, ord2, "L369");
    if (!run_timing and want_grid != null) {
        std.debug.print("  [L369] route_tiles_b256 P={d} v1_reproducible={} EXACT\n", .{ p, repro });
    }

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [1]qs.Tensor, outs1: [4]qs.Tensor, outs2: [4]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs_a, .outs2 = .{ t2.view, tc2.view, rm2.view, ord2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteTilesB256(x.c.dev, &x.c.pipelines, &enc_t, .{
                .inds = x.ins[0], .tiles = x.outs2[0], .tcount = x.outs2[1], .rmap = x.outs2[2], .order = x.outs2[3],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareB256HistShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(RouteIndsBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_b256.?;
    const v2_graph_want = row.v2_graph.?;
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
    harness.fillRouteInds(inds.hostSlice(u32).?, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 64, .seed = seed }, tracker);

    const tgc1 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, false);
    const sgo1 = try allocGuardedTensor(arena, &.{16 * 16 * 256}, .uint32, false);
    const tgc2 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, true);
    const sgo2 = try allocGuardedTensor(arena, &.{16 * 16 * 256}, .uint32, true);

    const in_names = [_][]const u8{"INDS"};
    const out_names = [_][]const u8{ "TG_CNT", "SG_OFF" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
        .{ .name = "NTG", .value = .{ .int = @intCast(spec.ntg) } },
    };
    const v1_ins = [_]qs.Tensor{inds};
    const v1_outs = [_]qs.Tensor{ tgc1.view, sgo1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ 8192, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 512, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteHistB256(ctx.dev, &ctx.pipelines, &enc, .{
        .inds = inds, .tg_cnt = tgc2.view, .sg_off = sgo2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    try verifyAllOutputsExact(&.{
        .{ .name = "L159.tg_cnt", .v1 = tgc1, .v2 = tgc2 },
        .{ .name = "L159.sg_off", .v1 = sgo1, .v2 = sgo2 },
    }, "L159");

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [1]qs.Tensor, outs1: [2]qs.Tensor, outs2: [2]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ tgc2.view, sgo2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteHistB256(x.c.dev, &x.c.pipelines, &enc_t, .{
                .inds = x.ins[0], .tg_cnt = x.outs2[0], .sg_off = x.outs2[1],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareB256ScanShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p_pair: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(RouteIndsBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_b256.?;
    const v2_graph_want = row.v2_graph.?;
    const mt = prs.b256MaxTiles(p_pair);
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p_pair)}, .uint32);
    harness.fillRouteInds(inds.hostSlice(u32).?, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 64, .seed = seed }, tracker);
    const tg_cnt = try arena.allocTensor(&.{16 * 256}, .uint32);
    const sg_off = try arena.allocTensor(&.{16 * 16 * 256}, .uint32);
    {
        var cb_p = try ctx.beginCommandBuffer(false);
        var enc_p = try cb_p.beginCompute();
        _ = try prs.encodeMoeRouteHistB256(ctx.dev, &ctx.pipelines, &enc_p, .{ .inds = inds, .tg_cnt = tg_cnt, .sg_off = sg_off });
        enc_p.end();
        _ = try cb_p.commitAndWait();
    }

    const t1 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, false);
    const tc1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);
    const tb1 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, false);
    const t2 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, true);
    const tc2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);
    const tb2 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, true);

    const in_names = [_][]const u8{"TG_CNT"};
    const out_names = [_][]const u8{ "TILES", "TCOUNT", "TG_BASE" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
        .{ .name = "BM", .value = .{ .int = @intCast(spec.bm) } },
        .{ .name = "NTG", .value = .{ .int = @intCast(spec.ntg) } },
    };
    const v1_ins = [_]qs.Tensor{tg_cnt};
    const v1_outs = [_]qs.Tensor{ t1.view, tc1.view, tb1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ 512, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 512, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteScanB256(ctx.dev, &ctx.pipelines, &enc, .{
        .total_pairs = p_pair, .tg_cnt = tg_cnt, .tiles = t2.view, .tcount = tc2.view, .tg_base = tb2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    const used_t = tc2.view.hostSlice(u32).?[0];
    try verifyAllOutputsExact(&.{
        .{ .name = "L160.tcount", .v1 = tc1, .v2 = tc2 },
        .{ .name = "L160.tg_base", .v1 = tb1, .v2 = tb2 },
        .{ .name = "L160.tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
    }, "L160");
    try verifyB256TilesCpuOracle(inds.hostSlice(u32).?, t2.view.hostSlice(u32).?, used_t, "L160");

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, p_pair: u32, ins: [1]qs.Tensor, outs1: [3]qs.Tensor, outs2: [3]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .p_pair = p_pair, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ t2.view, tc2.view, tb2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteScanB256(x.c.dev, &x.c.pipelines, &enc_t, .{
                .total_pairs = x.p_pair, .tg_cnt = x.ins[0], .tiles = x.outs2[0], .tcount = x.outs2[1], .tg_base = x.outs2[2],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareB256ScatterShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(RouteIndsBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_b256.?;
    const v2_graph_want = row.v2_graph.?;
    const mt = prs.b256MaxTiles(p);
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
    harness.fillRouteInds(inds.hostSlice(u32).?, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 64, .seed = seed }, tracker);
    const tg_cnt = try arena.allocTensor(&.{16 * 256}, .uint32);
    const sg_off = try arena.allocTensor(&.{16 * 16 * 256}, .uint32);
    const tiles_s = try arena.allocTensor(&.{i32d(mt * 4)}, .uint32);
    const tcount_s = try arena.allocTensor(&.{1}, .uint32);
    const tg_base = try arena.allocTensor(&.{16 * 256}, .uint32);
    {
        var cb_p = try ctx.beginCommandBuffer(false);
        var enc_p = try cb_p.beginCompute();
        _ = try prs.encodeMoeRouteHistB256(ctx.dev, &ctx.pipelines, &enc_p, .{ .inds = inds, .tg_cnt = tg_cnt, .sg_off = sg_off });
        enc_p.memoryBarrierBuffers();
        _ = try prs.encodeMoeRouteScanB256(ctx.dev, &ctx.pipelines, &enc_p, .{ .total_pairs = p, .tg_cnt = tg_cnt, .tiles = tiles_s, .tcount = tcount_s, .tg_base = tg_base });
        enc_p.end();
        _ = try cb_p.commitAndWait();
    }

    const rm1_a = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const ord1_a = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const rm1_b = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const ord1_b = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
    const ord2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);

    const in_names = [_][]const u8{ "INDS", "TG_BASE", "SG_OFF" };
    const out_names = [_][]const u8{ "RMAP", "ORDER" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(spec.topk) } },
        .{ .name = "NTG", .value = .{ .int = @intCast(spec.ntg) } },
    };
    const v1_ins = [_]qs.Tensor{ inds, tg_base, sg_off };
    const v1_outs_a = [_]qs.Tensor{ rm1_a.view, ord1_a.view };
    const v1_outs_b = [_]qs.Tensor{ rm1_b.view, ord1_b.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs_a, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ 8192, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 512, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs_a, grid_v1, tg_v1, null);
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs_b, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteScatterB256(ctx.dev, &ctx.pipelines, &enc, .{
        .inds = inds, .tg_base = tg_base, .sg_off = sg_off, .rmap = rm2.view, .order = ord2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    const repro = try verifyB256ScatterAgainstV1(allocator, inds.hostSlice(u32).?, 16, rm1_a, ord1_a, rm1_b, ord1_b, rm2, ord2, "L161");
    if (!run_timing and want_grid != null) {
        std.debug.print("  [L161] route_scatter_b256 P={d} v1_reproducible={} EXACT\n", .{ p, repro });
    }

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [3]qs.Tensor, outs1: [2]qs.Tensor, outs2: [2]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs_a, .outs2 = .{ rm2.view, ord2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteScatterB256(x.c.dev, &x.c.pipelines, &enc_t, .{
                .inds = x.ins[0], .tg_base = x.ins[1], .sg_off = x.ins[2], .rmap = x.outs2[0], .order = x.outs2[1],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareParFastInvShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(ParRouteBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_par.?;
    const v2_graph_want = row.v2_graph.?;
    const mt = prs.parMaxTiles(p);
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
    var per_shape: BranchTracker(ParRouteBranch) = .{};
    fillParRouteInds(inds.hostSlice(u32).?, seed, false, &per_shape);
    tracker.merge(per_shape);
    if (p >= 224) {
        try per_shape.assertRequiredReached("L303.per_shape", &.{
            .r32_eq_15, .r32_eq_16_cold_edge, .r32_eq_17_hot_edge, .r32_eq_18, .three_plus_tiles, .count_tie_pair, .oob_present,
        });
    }

    const sp1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const rm1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const t1 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, false);
    const tm1 = try allocGuardedTensor(arena, &.{4}, .uint32, false);
    const ip1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const sp2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
    const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
    const t2 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, true);
    const tm2 = try allocGuardedTensor(arena, &.{4}, .uint32, true);
    const ip2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);

    const in_names = [_][]const u8{"INDS"};
    const out_names = [_][]const u8{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
        .{ .name = "TILE_BM", .value = .{ .int = @intCast(spec.tile_bm) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(spec.topk) } },
        .{ .name = "HOT_MIN_M", .value = .{ .int = @intCast(spec.hot_min_m) } },
    };
    const v1_ins = [_]qs.Tensor{inds};
    const v1_outs = [_]qs.Tensor{ sp1.view, rm1.view, t1.view, tm1.view, ip1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint4l_moe_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ 256, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 256, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteParFastInv(ctx.dev, &ctx.pipelines, &enc, .{
        .inds = inds, .sorted_pair = sp2.view, .rmap = rm2.view, .tiles = t2.view, .tile_meta = tm2.view, .inv_pair = ip2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);

    const ind_s = inds.hostSlice(u32).?;
    const valid_mask = try allocator.alloc(bool, p);
    defer allocator.free(valid_mask);
    var valid_cnt: usize = 0;
    for (ind_s, 0..) |ex, pi| {
        const ok = ex < 256;
        valid_mask[pi] = ok;
        if (ok) valid_cnt += 1;
    }
    const used_t = tm2.view.hostSlice(u32).?[1];
    try verifyAllOutputsExact(&.{
        .{ .name = "L303.tile_meta", .v1 = tm1, .v2 = tm2 },
        .{ .name = "L303.tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
        .{ .name = "L303.sorted_pair", .v1 = sp1, .v2 = sp2, .written_elems = valid_cnt },
        .{ .name = "L303.rmap", .v1 = rm1, .v2 = rm2, .written_elems = valid_cnt },
        .{ .name = "L303.inv_pair", .v1 = ip1, .v2 = ip2, .written_mask = valid_mask },
    }, "L303");
    try verifyParRouteCpuOracle(ind_s, sp2.view.hostSlice(u32).?, rm2.view.hostSlice(u32).?, t2.view.hostSlice(u32).?, tm2.view.hostSlice(u32).?, ip2.view.hostSlice(u32).?, "L303");

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [1]qs.Tensor, outs1: [5]qs.Tensor, outs2: [5]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ sp2.view, rm2.view, t2.view, tm2.view, ip2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteParFastInv(x.c.dev, &x.c.pipelines, &enc_t, .{
                .inds = x.ins[0], .sorted_pair = x.outs2[0], .rmap = x.outs2[1], .tiles = x.outs2[2], .tile_meta = x.outs2[3], .inv_pair = x.outs2[4],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareParPass1Shape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(ParRouteBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_par.?;
    const v2_graph_want = row.v2_graph.?;
    const nb = prs.parNumBlocks(p);
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
    var per_shape: BranchTracker(ParRouteBranch) = .{};
    fillParRouteInds(inds.hostSlice(u32).?, seed, false, &per_shape);
    tracker.merge(per_shape);
    try per_shape.assertAllReached("L313.per_shape");

    const lr1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint8, false);
    const bh1 = try allocGuardedTensor(arena, &.{ i32d(nb), 256 }, .uint32, false);
    const lr2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint8, true);
    const bh2 = try allocGuardedTensor(arena, &.{ i32d(nb), 256 }, .uint32, true);

    const in_names = [_][]const u8{"INDS"};
    const out_names = [_][]const u8{ "LOCAL_RANK", "BLOCK_HIST" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
    };
    const v1_ins = [_]qs.Tensor{inds};
    const v1_outs = [_]qs.Tensor{ lr1.view, bh1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint4l_moe_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ nb * 256, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 256, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteParPass1(ctx.dev, &ctx.pipelines, &enc, .{
        .inds = inds, .local_rank = lr2.view, .block_hist = bh2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);
    try verifyAllOutputsExact(&.{
        .{ .name = "L313.local_rank", .v1 = lr1, .v2 = lr2 },
        .{ .name = "L313.block_hist", .v1 = bh1, .v2 = bh2 },
    }, "L313");

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [1]qs.Tensor, outs1: [2]qs.Tensor, outs2: [2]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ lr2.view, bh2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteParPass1(x.c.dev, &x.c.pipelines, &enc_t, .{
                .inds = x.ins[0], .local_rank = x.outs2[0], .block_hist = x.outs2[1],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

fn compareParPass2InvShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    p: u32,
    seed: u64,
    want_grid: ?[3]u32,
    want_tg: ?[3]u32,
    run_timing: bool,
    tracker: *BranchTracker(ParRouteBranch),
) !?AbbaTiming {
    const prs = nax_int8.prefill_route_sort;
    const spec = row.route_par.?;
    const v2_graph_want = row.v2_graph.?;
    const nb = prs.parNumBlocks(p);
    const mt = prs.parMaxTiles(p);
    try arena.reset();

    const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
    var per_shape: BranchTracker(ParRouteBranch) = .{};
    fillParRouteInds(inds.hostSlice(u32).?, seed, false, &per_shape);
    tracker.merge(per_shape);
    try per_shape.assertAllReached("L314.per_shape");

    const lr = try arena.allocTensor(&.{i32d(p)}, .uint8);
    const bh = try arena.allocTensor(&.{ i32d(nb), 256 }, .uint32);
    {
        var cb_p = try ctx.beginCommandBuffer(false);
        var enc_p = try cb_p.beginCompute();
        _ = try prs.encodeMoeRouteParPass1(ctx.dev, &ctx.pipelines, &enc_p, .{ .inds = inds, .local_rank = lr, .block_hist = bh });
        enc_p.end();
        _ = try cb_p.commitAndWait();
    }

    const sp1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const rm1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const t1 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, false);
    const tm1 = try allocGuardedTensor(arena, &.{4}, .uint32, false);
    const ip1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
    const sp2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
    const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
    const t2 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, true);
    const tm2 = try allocGuardedTensor(arena, &.{4}, .uint32, true);
    const ip2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);

    const in_names = [_][]const u8{ "INDS", "LOCAL_RANK", "BLOCK_HIST" };
    const out_names = [_][]const u8{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(spec.e_cnt) } },
        .{ .name = "TILE_BM", .value = .{ .int = @intCast(spec.tile_bm) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(spec.topk) } },
        .{ .name = "HOT_MIN_M", .value = .{ .int = @intCast(spec.hot_min_m) } },
    };
    const v1_ins = [_]qs.Tensor{ inds, lr, bh };
    const v1_outs = [_]qs.Tensor{ sp1.view, rm1.view, t1.view, tm1.view, ip1.view };
    var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint4l_moe_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, want_grid != null);
    defer v1.deinit(allocator);

    const grid_v1: [3]u32 = want_grid orelse .{ nb * 256, 1, 1 };
    const tg_v1: [3]u32 = want_tg orelse .{ 256, 1, 1 };

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_v1, tg_v1, null);
    const res = try prs.encodeMoeRouteParPass2Inv(ctx.dev, &ctx.pipelines, &enc, .{
        .inds = inds, .local_rank = lr, .block_hist = bh,
        .sorted_pair = sp2.view, .rmap = rm2.view, .tiles = t2.view, .tile_meta = tm2.view, .inv_pair = ip2.view,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualStrings(v2_graph_want, res.graph_name);
    try std.testing.expectEqual(grid_v1[0], res.grid[0] * res.tg[0]);
    try std.testing.expectEqual(tg_v1, res.tg);

    const ind_s = inds.hostSlice(u32).?;
    const valid_mask = try allocator.alloc(bool, p);
    defer allocator.free(valid_mask);
    var valid_cnt: usize = 0;
    for (ind_s, 0..) |ex, pi| {
        const ok = ex < 256;
        valid_mask[pi] = ok;
        if (ok) valid_cnt += 1;
    }
    const used_t = tm2.view.hostSlice(u32).?[1];
    try verifyAllOutputsExact(&.{
        .{ .name = "L314.tile_meta", .v1 = tm1, .v2 = tm2 },
        .{ .name = "L314.tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
        .{ .name = "L314.sorted_pair", .v1 = sp1, .v2 = sp2, .written_elems = valid_cnt },
        .{ .name = "L314.rmap", .v1 = rm1, .v2 = rm2, .written_elems = valid_cnt },
        .{ .name = "L314.inv_pair", .v1 = ip1, .v2 = ip2, .written_mask = valid_mask },
    }, "L314");
    try verifyParRouteCpuOracle(ind_s, sp2.view.hostSlice(u32).?, rm2.view.hostSlice(u32).?, t2.view.hostSlice(u32).?, tm2.view.hostSlice(u32).?, ip2.view.hostSlice(u32).?, "L314");

    if (!run_timing) return null;
    const Ctx = struct { c: *qs.Context, v1p: *const V1Compiled, ins: [3]qs.Tensor, outs1: [5]qs.Tensor, outs2: [5]qs.Tensor, grid: [3]u32, tg: [3]u32 };
    const tc: Ctx = .{ .c = ctx, .v1p = &v1, .ins = v1_ins, .outs1 = v1_outs, .outs2 = .{ sp2.view, rm2.view, t2.view, tm2.view, ip2.view }, .grid = grid_v1, .tg = tg_v1 };
    return try runPairedAbba(Ctx, &tc, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(x.c.dev, &x.c.pipelines, &enc_t, x.v1p.pso, x.v1p.gen.shape_infos, &x.ins, &x.outs1, x.grid, x.tg, null);
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f, struct {
        fn f(x: *const Ctx) !f64 {
            var cb_t = try x.c.beginCommandBuffer(true);
            var enc_t = try cb_t.beginCompute();
            _ = try nax_int8.prefill_route_sort.encodeMoeRouteParPass2Inv(x.c.dev, &x.c.pipelines, &enc_t, .{
                .inds = x.ins[0], .local_rank = x.ins[1], .block_hist = x.ins[2],
                .sorted_pair = x.outs2[0], .rmap = x.outs2[1], .tiles = x.outs2[2], .tile_meta = x.outs2[3], .inv_pair = x.outs2[4],
            });
            enc_t.end();
            return (try cb_t.commitAndWait()).elapsedMs() * 1000.0;
        }
    }.f);
}

// ---------------------------------------------------------------------------
// Core-Math GPU Mutant Suites Across All 12 Kernels (via `harness.runGpuMutantSuite`)
// ---------------------------------------------------------------------------

fn runAllCoreMathGpuMutants(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
) !void {
    const pri8 = nax_int8.prefill_router_i8;
    const prs = nax_int8.prefill_route_sort;
    const graphs = nax_int8.graphs;

    // 1. L132 (`tnx_moe_router_topk_gate_prefill_i8`) at M=31 (partial tile, ties on rows 0 & 1) vs v1.
    {
        const row = try findRowByLine(132);
        const spec = row.prefill_router_i8.?;
        const hdr_full = try std.mem.concat(allocator, u8, &.{ spec.v1_defines, v1_mpp_header, "\n" });
        defer allocator.free(hdr_full);
        const m: u32 = 31;
        try arena.reset();
        const xq = try arena.allocTensor(&.{ i32d(m), 2048 }, .int8);
        const xs = try arena.allocTensor(&.{ 8, i32d(m) }, .float32);
        const wr_q = try arena.allocTensor(&.{ 256, 2048 }, .int8);
        const wr_s = try arena.allocTensor(&.{ 8, 256 }, .float32);
        const wsg = try arena.allocTensor(&.{2048}, .float32);
        var t_b: BranchTracker(PrefillRouterI8Branch) = .{};
        fillPrefillRouterI8Inputs(m, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wr_q.hostSlice(i8).?, wr_s.hostSlice(f32).?, wsg.hostSlice(f32).?, 95001, &t_b);

        const inds1 = try allocGuardedTensor(arena, &.{i32d(m * 8)}, .uint32, false);
        const sc1 = try allocGuardedTensor(arena, &.{ i32d(m), 8 }, .bfloat16, false);
        const sg1 = try allocGuardedTensor(arena, &.{i32d(m)}, .bfloat16, false);
        const inds2 = try allocGuardedTensor(arena, &.{i32d(m * 8)}, .uint32, true);
        const sc2 = try allocGuardedTensor(arena, &.{ i32d(m), 8 }, .bfloat16, true);
        const sg2 = try allocGuardedTensor(arena, &.{i32d(m)}, .bfloat16, true);

        const in_names = [_][]const u8{ "XQ", "XS", "WR_Q", "WR_S", "WSG_ROT" };
        const out_names = [_][]const u8{ "INDS", "SCORES", "SG_LOGIT" };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "TOUT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = 2048 } },
            .{ .name = "E", .value = .{ .int = 256 } },
            .{ .name = "NK", .value = .{ .int = 8 } },
            .{ .name = "BM_T", .value = .{ .int = 32 } },
            .{ .name = "NSG_T", .value = .{ .int = 8 } },
        };
        const v1_ins = [_]qs.Tensor{ xq, xs, wr_q, wr_s, wsg };
        const v1_outs = [_]qs.Tensor{ inds1.view, sc1.view, sg1.view };
        var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, hdr_full, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const f35: qs.op_contract.Facts(pri8.PrefillRouterI8Arg) = .init(.{
            .xq = xq.facts(), .xs = xs.facts(), .wr_q = wr_q.facts(), .wr_s = wr_s.facts(), .wsg_rot = wsg.facts(),
            .inds = inds2.view.facts(), .scores = sc2.view.facts(), .sg_logit = sg2.view.facts(),
        });
        const v35 = try qs.op_contract.validate(&pri8.PREFILL_ROUTER_I8_CONTRACT, .metal, &f35, {});
        const U = struct { xq: qs.Tensor, xs: qs.Tensor, wr_q: qs.Tensor, wr_s: qs.Tensor, wsg: qs.Tensor, inds: qs.Tensor, sc: qs.Tensor, sg: qs.Tensor, p: graphs.MoeRotRouterGateParams, ticket: @TypeOf(v35.ticket()) };
        const outs = [_]OutputPair{
            .{ .name = "inds", .v1 = inds1, .v2 = inds2 },
            .{ .name = "scores", .v1 = sc1, .v2 = sc2 },
            .{ .name = "sg_logit", .v1 = sg1, .v2 = sg2 },
        };
        try runGpuMutantSuite(
            U,
            allocator,
            ctx,
            "L132_prefill_router",
            fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_fn,
            fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_msl,
            fusion_gen.nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal_math_mode,
            &outs,
            &.{
                .{
                    .patch = .{
                        .name = "L132_topk_tie_break",
                        .site_class = .tie_break,
                        .needle = "        if (m7 >= best) { best = m7; bslot = 7u; }",
                        .replacement = "        if (m7 > best) { best = m7; bslot = 7u; }",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 4 }},
                    .unchanged_outputs = &.{2},
                },
                .{
                    .patch = .{
                        .name = "L132_scale_first_kblock",
                        .site_class = .sign_or_scale,
                        .needle = "                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {\n                        if (r_c < rows && n_c < E) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);",
                        .replacement = "                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {\n                        if (r_c < rows && n_c < E) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c] * 0.5f);",
                    },
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 4 }},
                    .unchanged_outputs = &.{2},
                },
                .{
                    .patch = .{
                        .name = "L132_sg_dot_reduce",
                        .site_class = .reduction,
                        .needle = "if (sg_row_valid) sg_acc = metal::fma(sg_dot0, sx[r_sg], sg_acc);",
                        .replacement = "if (sg_row_valid) sg_acc = metal::fma(sg_dot0, -sx[r_sg], sg_acc);",
                    },
                    .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 4 }},
                    .unchanged_outputs = &.{ 0, 1 },
                },
            },
            .{ .xq = xq, .xs = xs, .wr_q = wr_q, .wr_s = wr_s, .wsg = wsg, .inds = inds2.view, .sc = sc2.view, .sg = sg2.view, .p = .{ .m_rows = m }, .ticket = v35.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.xq, 0);
                    try enc_m.setTensorReadOnly(u.xs, 1);
                    try enc_m.setTensorReadOnly(u.wr_q, 2);
                    try enc_m.setTensorReadOnly(u.wr_s, 3);
                    try enc_m.setTensorReadOnly(u.wsg, 4);
                    try enc_m.setTensor(u.inds, 5);
                    try enc_m.setTensor(u.sc, 6);
                    try enc_m.setTensor(u.sg, 7);
                    try enc_m.setValue(graphs.MoeRotRouterGateParams, &u.p, 8);
                    try enc_m.launchThreadgroups(u.ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );
    }

    // 2. L300 (`SPLIT_K=4`, M=31) & L751 (`SPLIT_K=1`, M=33): scale grouping `c*(sx*sw) -> (c*sx)*sw` + stride vs v1.
    for ([_]struct { line: u32, m: u32, sk: u32 }{
        .{ .line = 300, .m = 31, .sk = 4 },
        .{ .line = 751, .m = 33, .sk = 1 },
    }) |cfg| {
        const row = try findRowByLine(cfg.line);
        const spec = row.prefill_router_i8.?;
        const hdr_full = try std.mem.concat(allocator, u8, &.{ spec.v1_defines, v1_mpp_header, "\n" });
        defer allocator.free(hdr_full);
        try arena.reset();
        const xq = try arena.allocTensor(&.{ i32d(cfg.m), 2048 }, .int8);
        const xs = try arena.allocTensor(&.{ 8, i32d(cfg.m) }, .float32);
        const wr_q = try arena.allocTensor(&.{ 256, 2048 }, .int8);
        const wr_s = try arena.allocTensor(&.{ 8, 256 }, .float32);
        var dummy_t: BranchTracker(PrefillRouterI8Branch) = .{};
        fillPrefillRouterI8Inputs(cfg.m, xq.hostSlice(i8).?, xs.hostSlice(f32).?, wr_q.hostSlice(i8).?, wr_s.hostSlice(f32).?, null, 95100 + cfg.line, &dummy_t);

        const log1 = if (cfg.sk > 1)
            try allocGuardedTensor(arena, &.{ i32d(cfg.sk), i32d(cfg.m), 256 }, .float32, false)
        else
            try allocGuardedTensor(arena, &.{ i32d(cfg.m), 256 }, .float32, false);
        const log2 = if (cfg.sk > 1)
            try allocGuardedTensor(arena, &.{ i32d(cfg.sk), i32d(cfg.m), 256 }, .float32, true)
        else
            try allocGuardedTensor(arena, &.{ i32d(cfg.m), 256 }, .float32, true);

        const in_names = [_][]const u8{ "XQ", "XS", "WR_Q", "WR_S" };
        const out_names = [_][]const u8{"LOGITS"};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "K", .value = .{ .int = 2048 } },
            .{ .name = "E", .value = .{ .int = 256 } },
            .{ .name = "BM_T", .value = .{ .int = 32 } },
            .{ .name = "BN_T", .value = .{ .int = 32 } },
            .{ .name = "NSG_T", .value = .{ .int = 4 } },
            .{ .name = "SPLIT_K", .value = .{ .int = @intCast(cfg.sk) } },
        };
        const v1_ins = [_]qs.Tensor{ xq, xs, wr_q, wr_s };
        const v1_outs = [_]qs.Tensor{log1.view};
        var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, hdr_full, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
        defer v1.deinit(allocator);
        const gm_y = (cfg.m + 31) / 32;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 8 * 128, gm_y, cfg.sk }, .{ 128, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const f51: qs.op_contract.Facts(pri8.RouterSplitNGemmArg) = .init(.{
            .xq = xq.facts(), .xs = xs.facts(), .wr_q = wr_q.facts(), .wr_s = wr_s.facts(), .logits = log2.view.facts(),
        });
        const v51 = try qs.op_contract.validate(&pri8.ROUTER_SPLITN_GEMM_CONTRACT, .metal, &f51, cfg.sk);
        const U = struct { xq: qs.Tensor, xs: qs.Tensor, wr_q: qs.Tensor, wr_s: qs.Tensor, log: qs.Tensor, p: graphs.MoeRotRouterGateParams, grid: [3]u32, ticket: @TypeOf(v51.ticket()) };
        const outs = [_]OutputPair{.{ .name = "logits", .v1 = log1, .v2 = log2 }};
        const fn_z = if (cfg.sk == 4) fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_fn else fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_fn;
        const msl = if (cfg.sk == 4) fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_msl else fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_msl;
        try runGpuMutantSuite(
            U,
            allocator,
            ctx,
            if (cfg.sk == 4) "L300_splitn_gemm_sk4" else "L751_splitn_gemm_sk1",
            fn_z,
            msl,
            if (cfg.sk == 4) fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal_math_mode else fusion_gen.nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1_metal_math_mode,
            &outs,
            &.{
                .{
                    .patch = .{
                        .name = "splitn_gemm_scale_grouping",
                        .site_class = .rounding,
                        .needle = "                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {\n                        if (r_c < rows && n_c < cols) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);",
                        .replacement = "                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {\n                        if (r_c < rows && n_c < cols) acc[i] = (float(c0[i]) * sx[r_c]) * sw[n_c];",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
                },
                .{
                    .patch = .{
                        .name = "splitn_gemm_kblock_stride",
                        .site_class = .stride,
                        .needle = "const int g_end = g_begin + KG_PER_SK;",
                        .replacement = "const int g_end = g_begin + (KG_PER_SK > 1 ? KG_PER_SK - 1 : 0);",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
                },
            },
            .{ .xq = xq, .xs = xs, .wr_q = wr_q, .wr_s = wr_s, .log = log2.view, .p = .{ .m_rows = cfg.m }, .grid = .{ 8, gm_y, cfg.sk }, .ticket = v51.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.xq, 0);
                    try enc_m.setTensorReadOnly(u.xs, 1);
                    try enc_m.setTensorReadOnly(u.wr_q, 2);
                    try enc_m.setTensorReadOnly(u.wr_s, 3);
                    try enc_m.setTensor(u.log, 4);
                    try enc_m.setValue(graphs.MoeRotRouterGateParams, &u.p, 5);
                    try enc_m.launchThreadgroups(u.ticket, u.grid, .{ 128, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );
    }

    // 3. L301 (`SPLIT_K=4`, M=16) & L752 (`SPLIT_K=1`, M=16): reversed SPLIT_K fold, tie-break, sg scale vs v1.
    for ([_]struct { line: u32, sk: u32 }{
        .{ .line = 301, .sk = 4 },
        .{ .line = 752, .sk = 1 },
    }) |cfg| {
        const row = try findRowByLine(cfg.line);
        const spec = row.prefill_router_i8.?;
        const m: u32 = 16;
        try arena.reset();
        const logits = if (cfg.sk > 1)
            try arena.allocTensor(&.{ i32d(cfg.sk), i32d(m), 256 }, .float32)
        else
            try arena.allocTensor(&.{ i32d(m), 256 }, .float32);
        const xq = try arena.allocTensor(&.{ i32d(m), 2048 }, .int8);
        const xs = try arena.allocTensor(&.{ 8, i32d(m) }, .float32);
        const wsg = try arena.allocTensor(&.{2048}, .float32);
        var rt: BranchTracker(RouterLogitBranch) = .{};
        try fillSplitNSoftmaxLogitsF32(allocator, logits.hostSlice(f32).?, m, cfg.sk, 95200 + cfg.line, &rt);
        fillDeterministicI8(xq.hostSlice(i8).?, 95210 + cfg.line);
        fillDeterministicF32Range(xs.hostSlice(f32).?, 95220 + cfg.line, 0.005, 0.03);
        fillDeterministicF32Range(wsg.hostSlice(f32).?, 95230 + cfg.line, -0.05, 0.05);

        const inds1 = try allocGuardedTensor(arena, &.{i32d(m * 8)}, .uint32, false);
        const sc1 = try allocGuardedTensor(arena, &.{ i32d(m), 8 }, .bfloat16, false);
        const sg1 = try allocGuardedTensor(arena, &.{i32d(m)}, .bfloat16, false);
        const inds2 = try allocGuardedTensor(arena, &.{i32d(m * 8)}, .uint32, true);
        const sc2 = try allocGuardedTensor(arena, &.{ i32d(m), 8 }, .bfloat16, true);
        const sg2 = try allocGuardedTensor(arena, &.{i32d(m)}, .bfloat16, true);

        const in_names = [_][]const u8{ "LOGITS", "XQ", "XS", "WSG_ROT" };
        const out_names = [_][]const u8{ "INDS", "SCORES", "SG_LOGIT" };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "TOUT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = 2048 } },
            .{ .name = "E", .value = .{ .int = 256 } },
            .{ .name = "NK", .value = .{ .int = 8 } },
            .{ .name = "SPLIT_K", .value = .{ .int = @intCast(cfg.sk) } },
        };
        const v1_ins = [_]qs.Tensor{ logits, xq, xs, wsg };
        const v1_outs = [_]qs.Tensor{ inds1.view, sc1.view, sg1.view };
        var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ m * 32, 1, 1 }, .{ 32, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const f52: qs.op_contract.Facts(pri8.RouterSplitNSoftmaxArg) = .init(.{
            .logits = logits.facts(), .xq = xq.facts(), .xs = xs.facts(), .wsg_rot = wsg.facts(),
            .inds = inds2.view.facts(), .scores = sc2.view.facts(), .sg_logit = sg2.view.facts(),
        });
        const v52 = try qs.op_contract.validate(&pri8.ROUTER_SPLITN_SOFTMAX_CONTRACT, .metal, &f52, cfg.sk);
        const U = struct { logits: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, wsg: qs.Tensor, inds: qs.Tensor, sc: qs.Tensor, sg: qs.Tensor, p: graphs.MoeRotRouterGateParams, ticket: @TypeOf(v52.ticket()) };
        const outs = [_]OutputPair{
            .{ .name = "inds", .v1 = inds1, .v2 = inds2 },
            .{ .name = "scores", .v1 = sc1, .v2 = sc2 },
            .{ .name = "sg_logit", .v1 = sg1, .v2 = sg2 },
        };
        const fn_z = if (cfg.sk == 4) fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_fn else fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_fn;
        const msl = if (cfg.sk == 4) fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_msl else fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_msl;
        const cases_sk4 = [_]MutantExpectation{
            .{
                .patch = .{
                    .name = "L301_reversed_splitk_fold",
                    .site_class = .reduction,
                    .needle = "        float m0 = rk[lane +   0u];\n        float m1 = rk[lane +  32u];\n        float m2 = rk[lane +  64u];\n        float m3 = rk[lane +  96u];\n        float m4 = rk[lane + 128u];\n        float m5 = rk[lane + 160u];\n        float m6 = rk[lane + 192u];\n        float m7 = rk[lane + 224u];\n        if constexpr (SPLIT_K > 1) {\n            #pragma clang loop unroll(full)\n            for (int sk = 1; sk < SPLIT_K; ++sk) {",
                    .replacement = "        const size_t sk_last = size_t(SPLIT_K - 1) * stride_sk;\n        float m0 = rk[sk_last + size_t(lane +   0u)];\n        float m1 = rk[sk_last + size_t(lane +  32u)];\n        float m2 = rk[sk_last + size_t(lane +  64u)];\n        float m3 = rk[sk_last + size_t(lane +  96u)];\n        float m4 = rk[sk_last + size_t(lane + 128u)];\n        float m5 = rk[sk_last + size_t(lane + 160u)];\n        float m6 = rk[sk_last + size_t(lane + 192u)];\n        float m7 = rk[sk_last + size_t(lane + 224u)];\n        if constexpr (SPLIT_K > 1) {\n            #pragma clang loop unroll(full)\n            for (int sk = SPLIT_K - 2; sk >= 0; --sk) {",
                },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                .unchanged_outputs = &.{2},
            },
            .{
                .patch = .{
                    .name = "L301_topk_tie_break",
                    .site_class = .tie_break,
                    .needle = "        if (m7 >= best) { best = m7; bslot = 7u; }",
                    .replacement = "        if (m7 > best) { best = m7; bslot = 7u; }",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 4 }},
                .unchanged_outputs = &.{2},
            },
            .{
                .patch = .{
                    .name = "L301_sg_dot_sign",
                    .site_class = .sign_or_scale,
                    .needle = "sg_acc = metal::fma(d, float(XS[size_t(g) * size_t(M) + size_t(tok)]), sg_acc);",
                    .replacement = "sg_acc = metal::fma(d, -float(XS[size_t(g) * size_t(M) + size_t(tok)]), sg_acc);",
                },
                .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 4 }},
                .unchanged_outputs = &.{ 0, 1 },
            },
        };
        const cases_sk1 = [_]MutantExpectation{
            .{
                .patch = .{
                    .name = "L752_topk_tie_break",
                    .site_class = .tie_break,
                    .needle = "        if (m7 >= best) { best = m7; bslot = 7u; }",
                    .replacement = "        if (m7 > best) { best = m7; bslot = 7u; }",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 4 }},
                .unchanged_outputs = &.{2},
            },
            .{
                .patch = .{
                    .name = "L752_softmax_renorm_skip",
                    .site_class = .reduction,
                    .needle = "    w = w / tot;",
                    .replacement = "    w = w * 0.5f;",
                },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 8 }},
                .unchanged_outputs = &.{ 0, 2 },
            },
            .{
                .patch = .{
                    .name = "L752_sg_dot_sign",
                    .site_class = .sign_or_scale,
                    .needle = "sg_acc = metal::fma(d, float(XS[size_t(g) * size_t(M) + size_t(tok)]), sg_acc);",
                    .replacement = "sg_acc = metal::fma(d, -float(XS[size_t(g) * size_t(M) + size_t(tok)]), sg_acc);",
                },
                .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 4 }},
                .unchanged_outputs = &.{ 0, 1 },
            },
        };
        try runGpuMutantSuite(
            U,
            allocator,
            ctx,
            if (cfg.sk == 4) "L301_splitn_softmax_sk4" else "L752_splitn_softmax_sk1",
            fn_z,
            msl,
            if (cfg.sk == 4) fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal_math_mode else fusion_gen.nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16_metal_math_mode,
            &outs,
            if (cfg.sk == 4) &cases_sk4 else &cases_sk1,
            .{ .logits = logits, .xq = xq, .xs = xs, .wsg = wsg, .inds = inds2.view, .sc = sc2.view, .sg = sg2.view, .p = .{ .m_rows = m }, .ticket = v52.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.logits, 0);
                    try enc_m.setTensorReadOnly(u.xq, 1);
                    try enc_m.setTensorReadOnly(u.xs, 2);
                    try enc_m.setTensorReadOnly(u.wsg, 3);
                    try enc_m.setTensor(u.inds, 4);
                    try enc_m.setTensor(u.sc, 5);
                    try enc_m.setTensor(u.sg, 6);
                    try enc_m.setValue(graphs.MoeRotRouterGateParams, &u.p, 7);
                    try enc_m.launchThreadgroups(u.ticket, .{ u.p.m_rows, 1, 1 }, .{ 32, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );
    }

    // 4. L369 (`tiles_b256`, P=1024): B256 comparator `oe < ex -> oe > ex` + E-1 bound vs v1.
    {
        const row = try findRowByLine(369);
        const spec = row.route_b256.?;
        const p: u32 = 1024;
        const mt = prs.b256MaxTiles(p);
        try arena.reset();
        const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
        var bt: BranchTracker(RouteIndsBranch) = .{};
        harness.fillRouteInds(inds.hostSlice(u32).?, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 64, .seed = 95369 }, &bt);

        const t1 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, false);
        const tc1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);
        const rm1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const ord1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const t2 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, true);
        const tc2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);
        const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
        const ord2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);

        const in_names = [_][]const u8{"INDS"};
        const out_names = [_][]const u8{ "TILES", "TCOUNT", "RMAP", "ORDER" };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "E", .value = .{ .int = 256 } },
            .{ .name = "TOPK", .value = .{ .int = 8 } },
            .{ .name = "BM", .value = .{ .int = 64 } },
        };
        const v1_ins = [_]qs.Tensor{inds};
        const v1_outs = [_]qs.Tensor{ t1.view, tc1.view, rm1.view, ord1.view };
        var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 512, 1, 1 }, .{ 512, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const used_t = tc1.view.hostSlice(u32).?[0];
        const f7: qs.op_contract.Facts(prs.RouteTilesB256Arg) = .init(.{
            .inds = inds.facts(), .tiles = t2.view.facts(), .tcount = tc2.view.facts(), .rmap = rm2.view.facts(), .order = ord2.view.facts(),
        });
        const v7 = try qs.op_contract.validate(&prs.ROUTE_TILES_B256_CONTRACT, .metal, &f7, {});
        const U = struct { inds: qs.Tensor, t: qs.Tensor, tc: qs.Tensor, rm: qs.Tensor, ord: qs.Tensor, p: graphs.MoeGroupSmallMParams, ticket: @TypeOf(v7.ticket()) };
        // Check deterministic outputs (tiles + tcount) in runGpuMutantSuite (rmap/order atomics checked by verifyB256ScatterAgainstV1).
        const outs = [_]OutputPair{
            .{ .name = "tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
            .{ .name = "tcount", .v1 = tc1, .v2 = tc2 },
        };
        try runGpuMutantSuite(
            U,
            allocator,
            ctx,
            "L369_route_tiles_b256",
            fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_fn,
            fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_msl,
            fusion_gen.nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal_math_mode,
            &outs,
            &.{
                .{
                    .patch = .{
                        .name = "L369_b256_comparator_tie_break",
                        .site_class = .tie_break,
                        .needle = "const uint oe = metal::simd_shuffle_xor(ex, ushort(j));\n                const uint ixj = tid ^ j;\n                const bool wb = ((tid & k) == 0u) != (tid > ixj);\n                const bool ob = (oc > cnt) || (oc == cnt && oe < ex);",
                        .replacement = "const uint oe = metal::simd_shuffle_xor(ex, ushort(j));\n                const uint ixj = tid ^ j;\n                const bool wb = ((tid & k) == 0u) != (tid > ixj);\n                const bool ob = (oc > cnt) || (oc == cnt && oe > ex);",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 2 }},
                    .unchanged_outputs = &.{1},
                },
                .{
                    .patch = .{
                        .name = "L369_b256_prefix_e_bound",
                        .site_class = .bounds,
                        .needle = "        if (int(tid) < E) {\n            my_nt = (my_cnt + BM - 1u) / BM;",
                        .replacement = "        if (int(tid) < E - 1) {\n            my_nt = (my_cnt + BM - 1u) / BM;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                },
            },
            .{ .inds = inds, .t = t2.view, .tc = tc2.view, .rm = rm2.view, .ord = ord2.view, .p = .{ .total_pairs = p }, .ticket = v7.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.inds, 0);
                    try enc_m.setTensor(u.t, 1);
                    try enc_m.setTensor(u.tc, 2);
                    try enc_m.setTensor(u.rm, 3);
                    try enc_m.setTensor(u.ord, 4);
                    try enc_m.setValue(graphs.MoeGroupSmallMParams, &u.p, 5);
                    try enc_m.launchThreadgroups(u.ticket, .{ 1, 1, 1 }, .{ 512, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );
    }

    // 5. L159 (`hist_b256`), L160 (`scan_b256`), L161 (`scatter_b256`) at P=8200 vs v1.
    {
        const p: u32 = 8200;
        const mt = prs.b256MaxTiles(p);
        try arena.reset();
        const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
        var bt: BranchTracker(RouteIndsBranch) = .{};
        harness.fillRouteInds(inds.hostSlice(u32).?, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 64, .seed = 95159 }, &bt);

        // 5a. L159 hist_b256: E-1 bound + reversed sg_off index.
        const tgc1 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, false);
        const sgo1 = try allocGuardedTensor(arena, &.{16 * 16 * 256}, .uint32, false);
        const tgc2 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, true);
        const sgo2 = try allocGuardedTensor(arena, &.{16 * 16 * 256}, .uint32, true);
        {
            const row = try findRowByLine(159);
            const spec = row.route_b256.?;
            const in_names = [_][]const u8{"INDS"};
            const out_names = [_][]const u8{ "TG_CNT", "SG_OFF" };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "E", .value = .{ .int = 256 } },
                .{ .name = "NTG", .value = .{ .int = 16 } },
            };
            const v1_ins = [_]qs.Tensor{inds};
            const v1_outs = [_]qs.Tensor{ tgc1.view, sgo1.view };
            var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
            defer v1.deinit(allocator);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 8192, 1, 1 }, .{ 512, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const f8: qs.op_contract.Facts(prs.RouteHistB256Arg) = .init(.{
            .inds = inds.facts(), .tg_cnt = tgc2.view.facts(), .sg_off = sgo2.view.facts(),
        });
        const v8 = try qs.op_contract.validate(&prs.ROUTE_HIST_B256_CONTRACT, .metal, &f8, {});
        const U8 = struct { inds: qs.Tensor, tgc: qs.Tensor, sgo: qs.Tensor, p: graphs.MoeGroupSmallMParams, ticket: @TypeOf(v8.ticket()) };
        const outs8 = [_]OutputPair{
            .{ .name = "tg_cnt", .v1 = tgc1, .v2 = tgc2 },
            .{ .name = "sg_off", .v1 = sgo1, .v2 = sgo2 },
        };
        try runGpuMutantSuite(
            U8,
            allocator,
            ctx,
            "L159_route_hist_b256",
            fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_fn,
            fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_msl,
            fusion_gen.nax_int8_moe_route_hist_b256_e256_ntg16_metal_math_mode,
            &outs8,
            &.{
                .{
                    .patch = .{
                        .name = "L159_hist_sg_off_index",
                        .site_class = .indexing,
                        .needle = "b.qs__op_sg_off[(int(tg) * NSG + k) * E + int(tid)] = cur;",
                        .replacement = "b.qs__op_sg_off[(int(tg) * NSG + (NSG - 1 - k)) * E + int(tid)] = cur;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 16 }},
                    .unchanged_outputs = &.{0},
                },
                .{
                    .patch = .{
                        .name = "L159_hist_e_bound",
                        .site_class = .bounds,
                        .needle = "        if (int(tid) < E) {\n            uint cur = 0u;\n            for (int k = 0; k < NSG; ++k) {\n                const uint c = metal::atomic_load_explicit(&sg_cnt[k * 256 + int(tid)], metal::memory_order_relaxed);\n                b.qs__op_sg_off[(int(tg) * NSG + k) * E + int(tid)] = cur;",
                        .replacement = "        if (int(tid) < E) {\n            uint cur = 0u;\n            for (int k = 1; k < NSG; ++k) {\n                const uint c = metal::atomic_load_explicit(&sg_cnt[k * 256 + int(tid)], metal::memory_order_relaxed);\n                b.qs__op_sg_off[(int(tg) * NSG + k) * E + int(tid)] = cur;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
                },
            },
            .{ .inds = inds, .tgc = tgc2.view, .sgo = sgo2.view, .p = .{ .total_pairs = p }, .ticket = v8.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U8) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.inds, 0);
                    try enc_m.setTensor(u.tgc, 1);
                    try enc_m.setTensor(u.sgo, 2);
                    try enc_m.setValue(graphs.MoeGroupSmallMParams, &u.p, 3);
                    try enc_m.launchThreadgroups(u.ticket, .{ 16, 1, 1 }, .{ 512, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );

        // 5b. L160 scan_b256: B256 comparator `oe < ex -> oe > ex` + tile stride vs v1.
        const t1 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, false);
        const tc1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);
        const tb1 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, false);
        const t2 = try allocGuardedTensor(arena, &.{i32d(mt * 4)}, .uint32, true);
        const tc2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);
        const tb2 = try allocGuardedTensor(arena, &.{16 * 256}, .uint32, true);
        {
            const row = try findRowByLine(160);
            const spec = row.route_b256.?;
            const in_names = [_][]const u8{"TG_CNT"};
            const out_names = [_][]const u8{ "TILES", "TCOUNT", "TG_BASE" };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "E", .value = .{ .int = 256 } },
                .{ .name = "BM", .value = .{ .int = 64 } },
                .{ .name = "NTG", .value = .{ .int = 16 } },
            };
            const v1_ins = [_]qs.Tensor{tgc1.view};
            const v1_outs = [_]qs.Tensor{ t1.view, tc1.view, tb1.view };
            var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
            defer v1.deinit(allocator);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 512, 1, 1 }, .{ 512, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const used_t = tc1.view.hostSlice(u32).?[0];
        const f9: qs.op_contract.Facts(prs.RouteScanB256Arg) = .init(.{
            .tg_cnt = tgc1.view.facts(), .tiles = t2.view.facts(), .tcount = tc2.view.facts(), .tg_base = tb2.view.facts(),
        });
        const v9 = try qs.op_contract.validate(&prs.ROUTE_SCAN_B256_CONTRACT, .metal, &f9, p);
        const U9 = struct { tgc: qs.Tensor, t: qs.Tensor, tc: qs.Tensor, tb: qs.Tensor, ticket: @TypeOf(v9.ticket()) };
        const outs9 = [_]OutputPair{
            .{ .name = "tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
            .{ .name = "tcount", .v1 = tc1, .v2 = tc2 },
            .{ .name = "tg_base", .v1 = tb1, .v2 = tb2 },
        };
        try runGpuMutantSuite(
            U9,
            allocator,
            ctx,
            "L160_route_scan_b256",
            fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_fn,
            fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_msl,
            fusion_gen.nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal_math_mode,
            &outs9,
            &.{
                .{
                    .patch = .{
                        .name = "L160_b256_comparator_tie_break",
                        .site_class = .tie_break,
                        .needle = "const uint oe = metal::simd_shuffle_xor(ex, ushort(j));\n                const uint ixj = tid ^ j;\n                const bool wb = ((tid & k) == 0u) != (tid > ixj);\n                const bool ob = (oc > cnt) || (oc == cnt && oe < ex);",
                        .replacement = "const uint oe = metal::simd_shuffle_xor(ex, ushort(j));\n                const uint ixj = tid ^ j;\n                const bool wb = ((tid & k) == 0u) != (tid > ixj);\n                const bool ob = (oc > cnt) || (oc == cnt && oe > ex);",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 0, .min_kills = 2 },
                        .{ .output_idx = 2, .min_kills = 2 },
                    },
                    .unchanged_outputs = &.{1},
                },
                .{
                    .patch = .{
                        .name = "L160_scan_tg_base_prefix",
                        .site_class = .reduction,
                        .needle = "                b.qs__op_tg_base[t * E + int(my_ex)] = cur;\n                cur += b.qs__op_tg_cnt[t * E + int(my_ex)];",
                        .replacement = "                cur += b.qs__op_tg_cnt[t * E + int(my_ex)];\n                b.qs__op_tg_base[t * E + int(my_ex)] = cur;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 16 }},
                    .unchanged_outputs = &.{ 0, 1 },
                },
            },
            .{ .tgc = tgc1.view, .t = t2.view, .tc = tc2.view, .tb = tb2.view, .ticket = v9.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U9) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.tgc, 0);
                    try enc_m.setTensor(u.t, 1);
                    try enc_m.setTensor(u.tc, 2);
                    try enc_m.setTensor(u.tb, 3);
                    try enc_m.launchThreadgroups(u.ticket, .{ 1, 1, 1 }, .{ 512, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );

        // 5c. L161 scatter_b256: build a contention-free fixture (each (tg, sg) hits each expert <= 1 time)
        // so scatter is 100% deterministic for runGpuMutantSuite's dual-fill positive control,
        // and test indexing (`pos0` sg_off index) + stride (`i / TOPK`) mutants vs v1!
        {
            const p_sc: u32 = 8200;
            const inds_sc = try arena.allocTensor(&.{i32d(p_sc)}, .uint32);
            const inds_sc_s = inds_sc.hostSlice(u32).?;
            // Distinct expert per position within each 32-element SG slice -> zero intra-SG atomic contention.
            // 4 OOB tail slots leave >= 4 unused logical slots so the reversed sg_off mutant stays strictly in-bounds.
            for (0..p_sc - 4) |i| inds_sc_s[i] = @intCast(i % 256);
            inds_sc_s[p_sc - 4] = 9999;
            inds_sc_s[p_sc - 3] = 256;
            inds_sc_s[p_sc - 2] = 7777;
            inds_sc_s[p_sc - 1] = 512;

            const tgc_sc = try arena.allocTensor(&.{16 * 256}, .uint32);
            const sgo_sc = try arena.allocTensor(&.{16 * 16 * 256}, .uint32);
            const tiles_sc = try arena.allocTensor(&.{i32d(prs.b256MaxTiles(p_sc) * 4)}, .uint32);
            const tcount_sc = try arena.allocTensor(&.{1}, .uint32);
            const tgb_sc = try arena.allocTensor(&.{16 * 256}, .uint32);
            {
                var cb_p = try ctx.beginCommandBuffer(false);
                var enc_p = try cb_p.beginCompute();
                _ = try prs.encodeMoeRouteHistB256(ctx.dev, &ctx.pipelines, &enc_p, .{ .inds = inds_sc, .tg_cnt = tgc_sc, .sg_off = sgo_sc });
                enc_p.memoryBarrierBuffers();
                _ = try prs.encodeMoeRouteScanB256(ctx.dev, &ctx.pipelines, &enc_p, .{ .total_pairs = p_sc, .tg_cnt = tgc_sc, .tiles = tiles_sc, .tcount = tcount_sc, .tg_base = tgb_sc });
                enc_p.end();
                _ = try cb_p.commitAndWait();
            }
            const rm1 = try allocGuardedTensor(arena, &.{i32d(p_sc)}, .uint32, false);
            const ord1 = try allocGuardedTensor(arena, &.{i32d(p_sc)}, .uint32, false);
            const rm2 = try allocGuardedTensor(arena, &.{i32d(p_sc)}, .uint32, true);
            const ord2 = try allocGuardedTensor(arena, &.{i32d(p_sc)}, .uint32, true);
            {
                const row = try findRowByLine(161);
                const spec = row.route_b256.?;
                const in_names = [_][]const u8{ "INDS", "TG_BASE", "SG_OFF" };
                const out_names = [_][]const u8{ "RMAP", "ORDER" };
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "E", .value = .{ .int = 256 } },
                    .{ .name = "TOPK", .value = .{ .int = 8 } },
                    .{ .name = "NTG", .value = .{ .int = 16 } },
                };
                const v1_ins = [_]qs.Tensor{ inds_sc, tgb_sc, sgo_sc };
                const v1_outs = [_]qs.Tensor{ rm1.view, ord1.view };
                var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint8_moe_fused_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
                defer v1.deinit(allocator);
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 8192, 1, 1 }, .{ 512, 1, 1 }, null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const f10: qs.op_contract.Facts(prs.RouteScatterB256Arg) = .init(.{
                .inds = inds_sc.facts(), .tg_base = tgb_sc.facts(), .sg_off = sgo_sc.facts(), .rmap = rm2.view.facts(), .order = ord2.view.facts(),
            });
            const v10 = try qs.op_contract.validate(&prs.ROUTE_SCATTER_B256_CONTRACT, .metal, &f10, {});
            const U10 = struct { inds: qs.Tensor, tgb: qs.Tensor, sgo: qs.Tensor, rm: qs.Tensor, ord: qs.Tensor, p: graphs.MoeGroupSmallMParams, ticket: @TypeOf(v10.ticket()) };
            const outs10 = [_]OutputPair{
                .{ .name = "rmap", .v1 = rm1, .v2 = rm2, .written_elems = p_sc - 4 },
                .{ .name = "order", .v1 = ord1, .v2 = ord2, .written_elems = p_sc - 4 },
            };
            try runGpuMutantSuite(
                U10,
                allocator,
                ctx,
                "L161_route_scatter_b256",
                fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_fn,
                fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_msl,
                fusion_gen.nax_int8_moe_route_scatter_b256_e256_k8_ntg16_metal_math_mode,
                &outs10,
                &.{
                    .{
                        .patch = .{
                            .name = "L161_scatter_sg_off_index",
                            .site_class = .indexing,
                            .needle = "const uint pos0 = b.qs__op_tg_base[int(tg) * E + ex] + b.qs__op_sg_off[(int(tg) * NSG + k) * E + ex];",
                            .replacement = "const uint pos0 = b.qs__op_tg_base[int(tg) * E + ex] + b.qs__op_sg_off[(int(tg) * NSG + (k ^ 8)) * E + ex];",
                        },
                        .killed_outputs = &.{
                            .{ .output_idx = 0, .min_kills = 16 },
                            .{ .output_idx = 1, .min_kills = 16 },
                        },
                    },
                    .{
                        .patch = .{
                            .name = "L161_scatter_rmap_topk_div",
                            .site_class = .stride,
                            .needle = "                const uint pos = metal::atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, metal::memory_order_relaxed);\n                b.qs__op_rmap[pos] = uint(i / TOPK);\n                b.qs__op_order[pos] = uint(i);\n            }\n        }\n#else\n        (void)b;\n        (void)p;\n        (void)sg_cnt;\n#endif\n    }\n};\n\n} // namespace qs_cores",
                            .replacement = "                const uint pos = metal::atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, metal::memory_order_relaxed);\n                b.qs__op_rmap[pos] = uint((i + TOPK) / TOPK);\n                b.qs__op_order[pos] = uint(i);\n            }\n        }\n#else\n        (void)b;\n        (void)p;\n        (void)sg_cnt;\n#endif\n    }\n};\n\n} // namespace qs_cores",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
                        .unchanged_outputs = &.{1},
                    },
                },
                .{ .inds = inds_sc, .tgb = tgb_sc, .sgo = sgo_sc, .rm = rm2.view, .ord = ord2.view, .p = .{ .total_pairs = p_sc }, .ticket = v10.ticket() },
                struct {
                    fn d(c: *qs.Context, pso: qs.Pipeline, u: U10) !void {
                        var cb_m = try c.beginCommandBuffer(false);
                        var enc_m = try cb_m.beginCompute();
                        try enc_m.bindPipeline(u.ticket, pso);
                        try enc_m.setTensorReadOnly(u.inds, 0);
                        try enc_m.setTensorReadOnly(u.tgb, 1);
                        try enc_m.setTensorReadOnly(u.sgo, 2);
                        try enc_m.setTensor(u.rm, 3);
                        try enc_m.setTensor(u.ord, 4);
                        try enc_m.setValue(graphs.MoeGroupSmallMParams, &u.p, 5);
                        try enc_m.launchThreadgroups(u.ticket, .{ 16, 1, 1 }, .{ 512, 1, 1 });
                        enc_m.end();
                        _ = try cb_m.commitAndWait();
                    }
                }.d,
            );
        }
    }

    // 6. L303 (`par_fast_inv`, P=512): `r32 >= hot_min_m -> >` + SG rank prefix vs v1.
    {
        const row = try findRowByLine(303);
        const spec = row.route_par.?;
        const p: u32 = 512;
        const mt = prs.parMaxTiles(p);
        try arena.reset();
        const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
        var pt: BranchTracker(ParRouteBranch) = .{};
        fillParRouteInds(inds.hostSlice(u32).?, 95303, false, &pt);
        try pt.assertAllReached("L303.mutant_fixture");

        const sp1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const rm1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const t1 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, false);
        const tm1 = try allocGuardedTensor(arena, &.{4}, .uint32, false);
        const ip1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const sp2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
        const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
        const t2 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, true);
        const tm2 = try allocGuardedTensor(arena, &.{4}, .uint32, true);
        const ip2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);

        const in_names = [_][]const u8{"INDS"};
        const out_names = [_][]const u8{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "E", .value = .{ .int = 256 } },
            .{ .name = "TILE_BM", .value = .{ .int = 32 } },
            .{ .name = "TOPK", .value = .{ .int = 8 } },
            .{ .name = "HOT_MIN_M", .value = .{ .int = 17 } },
        };
        const v1_ins = [_]qs.Tensor{inds};
        const v1_outs = [_]qs.Tensor{ sp1.view, rm1.view, t1.view, tm1.view, ip1.view };
        var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint4l_moe_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ind_s = inds.hostSlice(u32).?;
        const valid_mask = try allocator.alloc(bool, p);
        defer allocator.free(valid_mask);
        var valid_cnt: usize = 0;
        for (ind_s, 0..) |ex, pi| {
            valid_mask[pi] = ex < 256;
            if (ex < 256) valid_cnt += 1;
        }
        const used_t = tm1.view.hostSlice(u32).?[1];
        const f303: qs.op_contract.Facts(prs.RouteParFastInvArg) = .init(.{
            .inds = inds.facts(), .sorted_pair = sp2.view.facts(), .rmap = rm2.view.facts(),
            .tiles = t2.view.facts(), .tile_meta = tm2.view.facts(), .inv_pair = ip2.view.facts(),
        });
        const v303 = try qs.op_contract.validate(&prs.ROUTE_PAR_FAST_INV_CONTRACT, .metal, &f303, {});
        const U = struct { inds: qs.Tensor, sp: qs.Tensor, rm: qs.Tensor, t: qs.Tensor, tm: qs.Tensor, ip: qs.Tensor, p: graphs.MoeGroupSmallMParams, ticket: @TypeOf(v303.ticket()) };
        const outs = [_]OutputPair{
            .{ .name = "sorted_pair", .v1 = sp1, .v2 = sp2, .written_elems = valid_cnt },
            .{ .name = "rmap", .v1 = rm1, .v2 = rm2, .written_elems = valid_cnt },
            .{ .name = "tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
            .{ .name = "tile_meta", .v1 = tm1, .v2 = tm2 },
            .{ .name = "inv_pair", .v1 = ip1, .v2 = ip2, .written_mask = valid_mask },
        };
        try runGpuMutantSuite(
            U,
            allocator,
            ctx,
            "L303_route_par_fast_inv",
            fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_fn,
            fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_msl,
            fusion_gen.nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17_metal_math_mode,
            &outs,
            &.{
                .{
                    .patch = .{
                        .name = "L303_hot_min_m_threshold",
                        .site_class = .threshold,
                        .needle = "if (r32 >= hot_min_m) {",
                        .replacement = "if (r32 > hot_min_m) {",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 2, .min_kills = 2 },
                        .{ .output_idx = 3, .min_kills = 2 },
                    },
                    .unchanged_outputs = &.{ 0, 1, 4 },
                },
                .{
                    .patch = .{
                        .name = "L303_sg_rank_prefix",
                        .site_class = .indexing,
                        .needle = "                for (uint g = 0u; g < sg; ++g) {\n                    r0 += metal::popcount(metal::atomic_load_explicit(&masks[g * 256u + ex0], metal::memory_order_relaxed));",
                        .replacement = "                for (uint g = sg + 1u; g < 8u; ++g) {\n                    r0 += metal::popcount(metal::atomic_load_explicit(&masks[g * 256u + ex0], metal::memory_order_relaxed));",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 0, .min_kills = 4 },
                        .{ .output_idx = 4, .min_kills = 4 },
                    },
                    .unchanged_outputs = &.{ 2, 3 },
                },
            },
            .{ .inds = inds, .sp = sp2.view, .rm = rm2.view, .t = t2.view, .tm = tm2.view, .ip = ip2.view, .p = .{ .total_pairs = p }, .ticket = v303.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.inds, 0);
                    try enc_m.setTensor(u.sp, 1);
                    try enc_m.setTensor(u.rm, 2);
                    try enc_m.setTensor(u.t, 3);
                    try enc_m.setTensor(u.tm, 4);
                    try enc_m.setTensor(u.ip, 5);
                    try enc_m.setValue(graphs.MoeGroupSmallMParams, &u.p, 6);
                    try enc_m.launchThreadgroups(u.ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );
    }

    // 7. L313 (`par_pass1`) & L314 (`par_pass2_inv`) at P=514 (`nb=3`, valid elements span blk 0 & blk 1 so
    // `if (k < blk) -> if (k > blk)` reverses block order as a race-free in-bounds bijection) vs v1.
    {
        const p: u32 = 514;
        const nb = prs.parNumBlocks(p);
        const mt = prs.parMaxTiles(p);
        try arena.reset();
        const inds = try arena.allocTensor(&.{i32d(p)}, .uint32);
        var pt: BranchTracker(ParRouteBranch) = .{};
        fillParRouteInds(inds.hostSlice(u32).?, 95313, false, &pt);
        try pt.assertAllReached("L313+L314.mutant_fixture");

        // 7a. L313 pass1: E-1 hist bound + SG rank prefix vs v1.
        const lr1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint8, false);
        const bh1 = try allocGuardedTensor(arena, &.{ i32d(nb), 256 }, .uint32, false);
        const lr2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint8, true);
        const bh2 = try allocGuardedTensor(arena, &.{ i32d(nb), 256 }, .uint32, true);
        {
            const row = try findRowByLine(313);
            const spec = row.route_par.?;
            const in_names = [_][]const u8{"INDS"};
            const out_names = [_][]const u8{ "LOCAL_RANK", "BLOCK_HIST" };
            const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "E", .value = .{ .int = 256 } }};
            const v1_ins = [_]qs.Tensor{inds};
            const v1_outs = [_]qs.Tensor{ lr1.view, bh1.view };
            var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint4l_moe_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
            defer v1.deinit(allocator);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ nb * 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const f38: qs.op_contract.Facts(prs.RouteParPass1Arg) = .init(.{
            .inds = inds.facts(), .local_rank = lr2.view.facts(), .block_hist = bh2.view.facts(),
        });
        const v38 = try qs.op_contract.validate(&prs.ROUTE_PAR_PASS1_CONTRACT, .metal, &f38, {});
        const U38 = struct { inds: qs.Tensor, lr: qs.Tensor, bh: qs.Tensor, p: graphs.MoeGroupSmallMParams, nb: u32, ticket: @TypeOf(v38.ticket()) };
        const outs38 = [_]OutputPair{
            .{ .name = "local_rank", .v1 = lr1, .v2 = lr2 },
            .{ .name = "block_hist", .v1 = bh1, .v2 = bh2 },
        };
        try runGpuMutantSuite(
            U38,
            allocator,
            ctx,
            "L313_route_par_pass1",
            fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_fn,
            fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_msl,
            fusion_gen.nax_int8_moe_route_par_pass1_e256_metal_math_mode,
            &outs38,
            &.{
                .{
                    .patch = .{
                        .name = "L313_pass1_hist_e_bound",
                        .site_class = .bounds,
                        .needle = "        if (tid < E) {\n            #pragma clang loop unroll(full)\n            for (uint s_i = 0u; s_i < 8u; ++s_i) {",
                        .replacement = "        if (tid < E - 1u) {\n            #pragma clang loop unroll(full)\n            for (uint s_i = 0u; s_i < 8u; ++s_i) {",
                    },
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                    .unchanged_outputs = &.{0},
                },
                .{
                    .patch = .{
                        .name = "L313_pass1_sg_rank_reduce",
                        .site_class = .reduction,
                        .needle = "                for (uint s_i = 0u; s_i < sg; ++s_i) {",
                        .replacement = "                for (uint s_i = 1u; s_i < sg; ++s_i) {",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 4 }},
                    .unchanged_outputs = &.{1},
                },
            },
            .{ .inds = inds, .lr = lr2.view, .bh = bh2.view, .p = .{ .total_pairs = p }, .nb = nb, .ticket = v38.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U38) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.inds, 0);
                    try enc_m.setTensor(u.lr, 1);
                    try enc_m.setTensor(u.bh, 2);
                    try enc_m.setValue(graphs.MoeGroupSmallMParams, &u.p, 3);
                    try enc_m.launchThreadgroups(u.ticket, .{ u.nb, 1, 1 }, .{ 256, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );

        // 7b. L314 pass2_inv: `r32 >= hot_min_m -> >` + `k < blk -> k <= blk` vs v1.
        const sp1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const rm1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const t1 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, false);
        const tm1 = try allocGuardedTensor(arena, &.{4}, .uint32, false);
        const ip1 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, false);
        const sp2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
        const rm2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
        const t2 = try allocGuardedTensor(arena, &.{ i32d(mt), 4 }, .uint32, true);
        const tm2 = try allocGuardedTensor(arena, &.{4}, .uint32, true);
        const ip2 = try allocGuardedTensor(arena, &.{i32d(p)}, .uint32, true);
        {
            const row = try findRowByLine(314);
            const spec = row.route_par.?;
            const in_names = [_][]const u8{ "INDS", "LOCAL_RANK", "BLOCK_HIST" };
            const out_names = [_][]const u8{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "E", .value = .{ .int = 256 } },
                .{ .name = "TILE_BM", .value = .{ .int = 32 } },
                .{ .name = "TOPK", .value = .{ .int = 8 } },
                .{ .name = "HOT_MIN_M", .value = .{ .int = 17 } },
            };
            const v1_ins = [_]qs.Tensor{ inds, lr1.view, bh1.view };
            const v1_outs = [_]qs.Tensor{ sp1.view, rm1.view, t1.view, tm1.view, ip1.view };
            var v1 = try compileV1Kernel(allocator, ctx, row, v1_hint4l_moe_src, spec.v1_defines, &in_names, &out_names, &targs, &v1_ins, &v1_outs, true);
            defer v1.deinit(allocator);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ nb * 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ind_s = inds.hostSlice(u32).?;
        const valid_mask = try allocator.alloc(bool, p);
        defer allocator.free(valid_mask);
        var valid_cnt: usize = 0;
        for (ind_s, 0..) |ex, pi| {
            valid_mask[pi] = ex < 256;
            if (ex < 256) valid_cnt += 1;
        }
        const used_t = tm1.view.hostSlice(u32).?[1];
        const f39: qs.op_contract.Facts(prs.RouteParPass2InvArg) = .init(.{
            .inds = inds.facts(), .local_rank = lr1.view.facts(), .block_hist = bh1.view.facts(),
            .sorted_pair = sp2.view.facts(), .rmap = rm2.view.facts(), .tiles = t2.view.facts(),
            .tile_meta = tm2.view.facts(), .inv_pair = ip2.view.facts(),
        });
        const v39 = try qs.op_contract.validate(&prs.ROUTE_PAR_PASS2_INV_CONTRACT, .metal, &f39, {});
        const U39 = struct { inds: qs.Tensor, lr: qs.Tensor, bh: qs.Tensor, sp: qs.Tensor, rm: qs.Tensor, t: qs.Tensor, tm: qs.Tensor, ip: qs.Tensor, p: graphs.MoeGroupSmallMParams, nb: u32, ticket: @TypeOf(v39.ticket()) };
        const outs39 = [_]OutputPair{
            .{ .name = "sorted_pair", .v1 = sp1, .v2 = sp2, .written_elems = valid_cnt },
            .{ .name = "rmap", .v1 = rm1, .v2 = rm2, .written_elems = valid_cnt },
            .{ .name = "tiles", .v1 = t1, .v2 = t2, .written_elems = @as(usize, used_t) * 4 },
            .{ .name = "tile_meta", .v1 = tm1, .v2 = tm2 },
            .{ .name = "inv_pair", .v1 = ip1, .v2 = ip2, .written_mask = valid_mask },
        };
        try runGpuMutantSuite(
            U39,
            allocator,
            ctx,
            "L314_route_par_pass2_inv",
            fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_fn,
            fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_msl,
            fusion_gen.nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal_math_mode,
            &outs39,
            &.{
                .{
                    .patch = .{
                        .name = "L314_hot_min_m_threshold",
                        .site_class = .threshold,
                        .needle = "if (r32 >= hot_min_m) {",
                        .replacement = "if (r32 > hot_min_m) {",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 2, .min_kills = 2 },
                        .{ .output_idx = 3, .min_kills = 2 },
                    },
                    .unchanged_outputs = &.{ 0, 1, 4 },
                },
                .{
                    .patch = .{
                        .name = "L314_pass2_prev_block_bound",
                        .site_class = .indexing,
                        .needle = "if (k < blk) prev_b += c_k;",
                        .replacement = "if (k > blk) prev_b += c_k;",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 0, .min_kills = 8 },
                        .{ .output_idx = 1, .min_kills = 8 },
                        .{ .output_idx = 4, .min_kills = 8 },
                    },
                    .unchanged_outputs = &.{ 2, 3 },
                },
            },
            .{ .inds = inds, .lr = lr1.view, .bh = bh1.view, .sp = sp2.view, .rm = rm2.view, .t = t2.view, .tm = tm2.view, .ip = ip2.view, .p = .{ .total_pairs = p }, .nb = nb, .ticket = v39.ticket() },
            struct {
                fn d(c: *qs.Context, pso: qs.Pipeline, u: U39) !void {
                    var cb_m = try c.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    try enc_m.bindPipeline(u.ticket, pso);
                    try enc_m.setTensorReadOnly(u.inds, 0);
                    try enc_m.setTensorReadOnly(u.lr, 1);
                    try enc_m.setTensorReadOnly(u.bh, 2);
                    try enc_m.setTensor(u.sp, 3);
                    try enc_m.setTensor(u.rm, 4);
                    try enc_m.setTensor(u.t, 5);
                    try enc_m.setTensor(u.tm, 6);
                    try enc_m.setTensor(u.ip, 7);
                    try enc_m.setValue(graphs.MoeGroupSmallMParams, &u.p, 8);
                    try enc_m.launchThreadgroups(u.ticket, .{ u.nb, 1, 1 }, .{ 256, 1, 1 });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                }
            }.d,
        );
    }
}

// ---------------------------------------------------------------------------
// Main GPU Per-Row Verification & A/B/B/A Gate Entry Point
// ---------------------------------------------------------------------------

pub fn runPrefillRouterSortPerRowVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = qs.Context.init(allocator) catch |err| {
        std.debug.print("[PR8-GATE] Metal context unavailable: {}\n", .{err});
        return err;
    };
    defer ctx.deinit();

    // 192 MiB arena comfortably holds M=17724 XQ (35 MiB) + guard buffers + route buffers.
    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    var speed_tracker: SpeedGateTracker = .{};
    var ri8_branches: BranchTracker(PrefillRouterI8Branch) = .{};
    var rlog_branches: BranchTracker(RouterLogitBranch) = .{};
    var b256_branches: BranchTracker(RouteIndsBranch) = .{};
    var par_branches: BranchTracker(ParRouteBranch) = .{};

    var rows_checked: usize = 0;
    var shapes_checked: usize = 0;

    // ── 1. Recorded Served Rows (12 rows, 31 shapes) ────────────────────────
    for (table.ROWS) |row| {
        if (row.family == .moe_prefill_router_i8) {
            const spec = row.prefill_router_i8 orelse return error.MissingPrefillRouterI8Spec;
            const v2_graph_want = row.v2_graph orelse return error.MissingV2Graph;
            const hdr_full = if (spec.needs_mpp)
                try std.mem.concat(allocator, u8, &.{ spec.v1_defines, v1_mpp_header, "\n" })
            else
                try allocator.dupe(u8, spec.v1_defines);
            defer allocator.free(hdr_full);

            var row_w_v1: f64 = 0.0;
            var row_w_v2: f64 = 0.0;
            var row_calls: f64 = 0.0;
            for (row.shapes, 0..) |sh, sh_i| {
                const abba = if (std.mem.eql(u8, spec.kind, "fused"))
                    try compareL132Shape(allocator, &ctx, &arena, row, hdr_full, sh.n_dim, 81001 + sh_i, sh.grid, sh.tg, run_timing, &ri8_branches)
                else if (std.mem.eql(u8, spec.kind, "splitn_gemm"))
                    try compareSplitNGemmShape(allocator, &ctx, &arena, row, hdr_full, sh.n_dim, 82001 + sh_i, sh.grid, sh.tg, run_timing)
                else
                    try compareSplitNSoftmaxShape(allocator, &ctx, &arena, row, hdr_full, sh.n_dim, 83001 + sh_i, sh.grid, sh.tg, run_timing, &rlog_branches);
                if (abba) |t| {
                    const c = @as(f64, @floatFromInt(sh.count));
                    row_w_v1 += c * t.v1_med_us;
                    row_w_v2 += c * t.v2_med_us;
                    row_calls += c;
                    std.debug.print("  [L{d}] {s} sk={d} M={d:<5} cnt={d:<3} v1={d:7.2}us v2={d:7.2}us ratio={d:.3}x EXACT\n", .{ row.record_line, spec.kind, spec.split_k, sh.n_dim, sh.count, t.v1_med_us, t.v2_med_us, harness.computeSpeedRatio(t.v1_med_us, t.v2_med_us) });
                } else {
                    std.debug.print("  [L{d}] {s} sk={d} M={d:<5} cnt={d:<3} v1==v2 0-ULP EXACT\n", .{ row.record_line, spec.kind, spec.split_k, sh.n_dim, sh.count });
                }
                shapes_checked += 1;
            }
            if (run_timing) {
                _ = speed_tracker.recordRow(row.record_line, row.base_name, v2_graph_want, row_w_v1 / row_calls, row_w_v2 / row_calls, row_calls);
            }
            rows_checked += 1;
        } else if (row.family == .moe_route_b256) {
            const spec = row.route_b256 orelse return error.MissingRouteB256Spec;
            const v2_graph_want = row.v2_graph orelse return error.MissingV2Graph;
            var row_w_v1: f64 = 0.0;
            var row_w_v2: f64 = 0.0;
            var row_calls: f64 = 0.0;
            for (row.shapes, 0..) |sh, sh_i| {
                if (std.mem.eql(u8, spec.stage, "tiles")) {
                    const abba = try compareB256TilesShape(allocator, &ctx, &arena, row, sh.n_dim, 84001 + sh_i, sh.grid, sh.tg, run_timing, &b256_branches);
                    if (abba) |t| {
                        const c = @as(f64, @floatFromInt(sh.count));
                        row_w_v1 += c * t.v1_med_us;
                        row_w_v2 += c * t.v2_med_us;
                        row_calls += c;
                        std.debug.print("  [L{d}] route_tiles_b256 P={d:<6} cnt={d:<3} v1={d:7.2}us v2={d:7.2}us ratio={d:.3}x EXACT\n", .{ row.record_line, sh.n_dim, sh.count, t.v1_med_us, t.v2_med_us, harness.computeSpeedRatio(t.v1_med_us, t.v2_med_us) });
                    }
                } else if (std.mem.eql(u8, spec.stage, "hist")) {
                    const abba = try compareB256HistShape(allocator, &ctx, &arena, row, sh.n_dim, 85001 + sh_i, sh.grid, sh.tg, run_timing, &b256_branches);
                    if (abba) |t| {
                        const c = @as(f64, @floatFromInt(sh.count));
                        row_w_v1 += c * t.v1_med_us;
                        row_w_v2 += c * t.v2_med_us;
                        row_calls += c;
                        std.debug.print("  [L{d}] route_hist_b256 P={d:<6} cnt={d:<3} v1={d:7.2}us v2={d:7.2}us ratio={d:.3}x EXACT\n", .{ row.record_line, sh.n_dim, sh.count, t.v1_med_us, t.v2_med_us, harness.computeSpeedRatio(t.v1_med_us, t.v2_med_us) });
                    }
                } else if (std.mem.eql(u8, spec.stage, "scan")) {
                    // Explicitly cover BOTH paired endpoints (`P=8200 -> 385` AND `P=10232 -> 416` for bucket 0;
                    // `P=141792 -> 2472` for bucket 1) with exact paired counts (2 and 80; 40)!
                    const pairs: []const struct { p: u32, cnt: u32 } = if (sh.k_dim == 385)
                        &.{ .{ .p = 8200, .cnt = 2 }, .{ .p = 10232, .cnt = 80 } }
                    else
                        &.{.{ .p = 141792, .cnt = 40 }};
                    for (pairs, 0..) |pr, pi| {
                        const abba = try compareB256ScanShape(allocator, &ctx, &arena, row, pr.p, 86001 + sh_i * 10 + pi, sh.grid, sh.tg, run_timing, &b256_branches);
                        if (abba) |t| {
                            const c = @as(f64, @floatFromInt(pr.cnt));
                            row_w_v1 += c * t.v1_med_us;
                            row_w_v2 += c * t.v2_med_us;
                            row_calls += c;
                            std.debug.print("  [L{d}] route_scan_b256 P={d:<6} mt={d:<4} cnt={d:<3} v1={d:7.2}us v2={d:7.2}us ratio={d:.3}x EXACT\n", .{ row.record_line, pr.p, nax_int8.prefill_route_sort.b256MaxTiles(pr.p), pr.cnt, t.v1_med_us, t.v2_med_us, harness.computeSpeedRatio(t.v1_med_us, t.v2_med_us) });
                        }
                    }
                } else {
                    const abba = try compareB256ScatterShape(allocator, &ctx, &arena, row, sh.n_dim, 87001 + sh_i, sh.grid, sh.tg, run_timing, &b256_branches);
                    if (abba) |t| {
                        const c = @as(f64, @floatFromInt(sh.count));
                        row_w_v1 += c * t.v1_med_us;
                        row_w_v2 += c * t.v2_med_us;
                        row_calls += c;
                        std.debug.print("  [L{d}] route_scatter_b256 P={d:<6} cnt={d:<3} v1={d:7.2}us v2={d:7.2}us ratio={d:.3}x EXACT\n", .{ row.record_line, sh.n_dim, sh.count, t.v1_med_us, t.v2_med_us, harness.computeSpeedRatio(t.v1_med_us, t.v2_med_us) });
                    }
                }
                shapes_checked += 1;
            }
            if (run_timing) {
                _ = speed_tracker.recordRow(row.record_line, row.base_name, v2_graph_want, row_w_v1 / row_calls, row_w_v2 / row_calls, row_calls);
            }
            rows_checked += 1;
        } else if (row.family == .moe_route_par) {
            const spec = row.route_par orelse return error.MissingRouteParSpec;
            const v2_graph_want = row.v2_graph orelse return error.MissingV2Graph;
            var row_w_v1: f64 = 0.0;
            var row_w_v2: f64 = 0.0;
            var row_calls: f64 = 0.0;
            for (row.shapes, 0..) |sh, sh_i| {
                const abba = if (std.mem.eql(u8, spec.stage, "fast_inv"))
                    try compareParFastInvShape(allocator, &ctx, &arena, row, sh.n_dim, 88001 + sh_i, sh.grid, sh.tg, run_timing, &par_branches)
                else if (std.mem.eql(u8, spec.stage, "pass1"))
                    try compareParPass1Shape(allocator, &ctx, &arena, row, sh.n_dim, 88101 + sh_i, sh.grid, sh.tg, run_timing, &par_branches)
                else
                    try compareParPass2InvShape(allocator, &ctx, &arena, row, sh.n_dim, 88201 + sh_i, sh.grid, sh.tg, run_timing, &par_branches);
                if (abba) |t| {
                    const c = @as(f64, @floatFromInt(sh.count));
                    row_w_v1 += c * t.v1_med_us;
                    row_w_v2 += c * t.v2_med_us;
                    row_calls += c;
                    std.debug.print("  [L{d}] route_par_{s} P={d:<5} cnt={d:<3} v1={d:7.2}us v2={d:7.2}us ratio={d:.3}x EXACT\n", .{ row.record_line, spec.stage, sh.n_dim, sh.count, t.v1_med_us, t.v2_med_us, harness.computeSpeedRatio(t.v1_med_us, t.v2_med_us) });
                }
                shapes_checked += 1;
            }
            if (run_timing) {
                _ = speed_tracker.recordRow(row.record_line, row.base_name, v2_graph_want, row_w_v1 / row_calls, row_w_v2 / row_calls, row_calls);
            }
            rows_checked += 1;
        }
    }

    try std.testing.expectEqual(@as(usize, 12), rows_checked);
    try std.testing.expectEqual(@as(usize, 31), shapes_checked);

    // ── 2. Synthetic Contract Boundary v1-vs-v2 Compares (0-ULP vs v1, NOT oracle-only!) ──
    {
        // L132 synthetic boundaries: M in {1, 7, 16, 31, 33}
        const row132 = try findRowByLine(132);
        const hdr132 = try std.mem.concat(allocator, u8, &.{ row132.prefill_router_i8.?.v1_defines, v1_mpp_header, "\n" });
        defer allocator.free(hdr132);
        for ([_]u32{ 1, 7, 16, 31, 33 }) |m| {
            _ = compareL132Shape(allocator, &ctx, &arena, row132, hdr132, m, 91000 + m, null, null, false, &ri8_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L132 M={d}: {}\n", .{ m, err });
                return err;
            };
        }

        // L300 & L301 (SPLIT_K=4) synthetic boundaries: M in {16, 17, 31, 32, 33}
        const row300 = try findRowByLine(300);
        const hdr300 = try std.mem.concat(allocator, u8, &.{ row300.prefill_router_i8.?.v1_defines, v1_mpp_header, "\n" });
        defer allocator.free(hdr300);
        const row301 = try findRowByLine(301);
        for ([_]u32{ 16, 17, 31, 32, 33 }) |m| {
            _ = compareSplitNGemmShape(allocator, &ctx, &arena, row300, hdr300, m, 91100 + m, null, null, false) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L300 M={d}: {}\n", .{ m, err });
                return err;
            };
            _ = compareSplitNSoftmaxShape(allocator, &ctx, &arena, row301, row301.prefill_router_i8.?.v1_defines, m, 91200 + m, null, null, false, &rlog_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L301 M={d}: {}\n", .{ m, err });
                return err;
            };
        }

        // L751 & L752 (SPLIT_K=1) synthetic boundaries: M in {16, 17, 31, 33, 100, 1024}
        const row751 = try findRowByLine(751);
        const hdr751 = try std.mem.concat(allocator, u8, &.{ row751.prefill_router_i8.?.v1_defines, v1_mpp_header, "\n" });
        defer allocator.free(hdr751);
        const row752 = try findRowByLine(752);
        for ([_]u32{ 16, 17, 31, 33, 100, 1024 }) |m| {
            _ = compareSplitNGemmShape(allocator, &ctx, &arena, row751, hdr751, m, 91300 + m, null, null, false) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L751 M={d}: {}\n", .{ m, err });
                return err;
            };
            _ = compareSplitNSoftmaxShape(allocator, &ctx, &arena, row752, row752.prefill_router_i8.?.v1_defines, m, 91400 + m, null, null, false, &rlog_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L752 M={d}: {}\n", .{ m, err });
                return err;
            };
        }

        // L369 synthetic boundaries: P in {1, 2, 255, 256, 512, 1024, 8192}
        const row369 = try findRowByLine(369);
        for ([_]u32{ 1, 2, 255, 256, 512, 1024, 8192 }) |p| {
            _ = compareB256TilesShape(allocator, &ctx, &arena, row369, p, 92000 + p, null, null, false, &b256_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L369 P={d}: {}\n", .{ p, err });
                return err;
            };
        }

        // L159, L160, L161 synthetic floor boundary: P = 8193 (odd, 8192 + 1)
        const row159 = try findRowByLine(159);
        const row160 = try findRowByLine(160);
        const row161 = try findRowByLine(161);
        _ = compareB256HistShape(allocator, &ctx, &arena, row159, 8193, 92159, null, null, false, &b256_branches) catch |err| {
            std.debug.print("[PR8-SYN FAIL] L159 P=8193: {}\n", .{err});
            return err;
        };
        _ = compareB256ScanShape(allocator, &ctx, &arena, row160, 8193, 92160, null, null, false, &b256_branches) catch |err| {
            std.debug.print("[PR8-SYN FAIL] L160 P=8193: {}\n", .{err});
            return err;
        };
        _ = compareB256ScatterShape(allocator, &ctx, &arena, row161, 8193, 92161, null, null, false, &b256_branches) catch |err| {
            std.debug.print("[PR8-SYN FAIL] L161 P=8193: {}\n", .{err});
            return err;
        };

        // L303 synthetic boundaries: P in {1, 2, 31, 255, 256, 511}
        const row303 = try findRowByLine(303);
        for ([_]u32{ 1, 2, 31, 255, 256, 511 }) |p| {
            _ = compareParFastInvShape(allocator, &ctx, &arena, row303, p, 93000 + p, null, null, false, &par_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L303 P={d}: {}\n", .{ p, err });
                return err;
            };
        }

        // L313 & L314 synthetic boundaries: P in {513, 514, 1025, 8192} (partial last blocks + ceiling!)
        const row313 = try findRowByLine(313);
        const row314 = try findRowByLine(314);
        for ([_]u32{ 513, 514, 1025, 8192 }) |p| {
            _ = compareParPass1Shape(allocator, &ctx, &arena, row313, p, 93100 + p, null, null, false, &par_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L313 P={d}: {}\n", .{ p, err });
                return err;
            };
            _ = compareParPass2InvShape(allocator, &ctx, &arena, row314, p, 93200 + p, null, null, false, &par_branches) catch |err| {
                std.debug.print("[PR8-SYN FAIL] L314 P={d}: {}\n", .{ p, err });
                return err;
            };
        }
    }

    // Assert every single audited production branch across all 4 trackers was actually exercised!
    try ri8_branches.assertAllReached("PR8.prefill_router_i8");
    try rlog_branches.assertAllReached("PR8.splitn_softmax_f32");
    try b256_branches.assertAllReached("PR8.route_b256");
    try par_branches.assertAllReached("PR8.route_par");

    // ── 3. Real Compiled Core-Math GPU Mutants Across ALL 12 Kernels (vs v1) ─
    runAllCoreMathGpuMutants(allocator, &ctx, &arena) catch |err| {
        std.debug.print("[PR8-MUTANT FAIL] runAllCoreMathGpuMutants: {}\n", .{err});
        return err;
    };

    if (run_timing) {
        try speed_tracker.finish(12, "PR8.prefill_router_sort");
    } else {
        std.debug.print("[PR8-PARITY] 12/12 rows (31/31 served + 35 synthetic v1-compared boundaries) + all audited branches + 12/12 kernel core-math GPU mutants PASS\n", .{});
    }
}
