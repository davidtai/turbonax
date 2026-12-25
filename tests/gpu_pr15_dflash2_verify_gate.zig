// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Verification & 1-Process M5 Ultra Speed Gate for PR #15
//! (DFlash2 Drafter + Overlap Verdict + M=4..12 MoE + GDN Linear TL=5..8 / Tree TL=3..8 + Q2 LM-Head & Rerank):
//!
//!   Family A — HINT4L MoE M=4..12 (`groups/nax_int8/`, E=256, 38,000 calls, 18 timed rows):
//!     - L9  `hint4l_moe_grouped_gemv_fast` (M=4..12 at exact counts, max_u=32..96) + f64 oracle + sentinel mutant
//!     - L10 `hint4l_moe_s2_reuse2`         (M=4..12 at exact counts, max_u=32..96) + sentinel mutant
//!
//!   Family B — GDN Verify Linear TL=5..8 & Branching-Tree TL=3..8 (`groups/gdn/`, 7,670 calls, 10 timed rows):
//!     - Linear: L70 (TL=5, 1832), L88 (TL=6, 962), L108 (TL=7, 602), L98 (TL=8, 752) + sentinel mutant
//!     - Tree:   L87 (TL=3, 992), L85 (TL=4, 1052), L94 (TL=5, 812), L114 (TL=6, 392),
//!               L135 (TL=7, 212), L202 (TL=8, 62) + read-only live state + sentinel tree-parent mutant
//!
//!   Family C — DFlash2 Drafter, Selector & Overlap Verdict (`groups/dflash2/`, 29,687 calls, 394 timed rows):
//!     - L38/L39 `dyn_conv_v2` s0/s1 (L=2,3,4,8), L24 `kv_norm_rope` (all 16 served B values),
//!       L65 `qkv_norm_rope` (Q=2,3,4,8), L66 `swiglu` (B=2,3,4,8),
//!       L64 `attn_part` + L63 `attn_merge` (all 10 served (Q, splits) pairs incl. Q=2..4 & splits=44,45 window-mask)
//!       + L371 `attn_sp` (splits=1 + f64 SDPA oracle),
//!       L117 `edges_probs` (R=1,2,3,7 + TRUE_MASS=1), L172 `scatter_probs` (rows=1,2,3,7),
//!       L174 `sampled_select` (EFF=1,2,3 + batch=2 per-row seeds + all filter flags),
//!       `overlap_verdict` (all 330 served (W,P,Q) tuples from `qwen4-served-dispatches.tsv`, 1,021 calls,
//!       + stop/ok=0/len>P/cur_ctx_len=0/window-drop branches) + 12 sentinel mutants
//!
//!   Family D — Q2-G64 LM-Head & HINT8 Top-32 Rerank (`groups/nax_int8/`, full VOCAB=248320, 1,818 calls, 55 timed rows):
//!     - L750 `hint8_to_q2_g64`,
//!       L116/L292 `q2_g64_nax_smallm_lse1` (M=4..8, HAS_MASK=1/0),
//!       L126/L291 `q2_g64_nax_smallm_lse0` (M=4..12, HAS_MASK=1/0),
//!       L173/L177/L260/L261/L347/L348/L363/L754..L758 `q2_g64_gemv_top32` (all 12 (BM,HAS_MASK,LSE) rows),
//!       L115/L124 `q2_top32_rerank_blk` (NUM_TGS=3880, M=4..12),
//!       L153/L155 `q2_top32_rerank_blk` (NUM_TGS=1940, M=1..3) + 5 sentinel mutants
//!
//! Non-circular v1 provenance:
//!   - Families A, B, D compile verbatim in-tree `src/hint4l/moe.metal`, `src/qwen4/epilogue.metal`,
//!     and `src/w8a8/hint8_decode.metal`.
//!   - Family C extracts verbatim Metal sources from `-Dv1-dflash2=<dflash2.zig>` and
//!     `-Dv1-draft-overlap=<draft_overlap.zig>` pinned to the served plugin revision (14487ec6),
//!     verifying both SHA-256 digests and failing closed if missing or altered.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const gdn = @import("turbonax_gdn");
const dflash2 = @import("turbonax_dflash2");
const sign_lut = @import("v1_sign_lut");
const harness = @import("gpu_gate_harness.zig");

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_hint4l_moe_zig = @embedFile("v1_hint4l_moe_zig");
const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_hint8_decode_src = @embedFile("v1_hint8_decode_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");
const v1_dflash2_zig = @embedFile("v1_dflash2_zig");
const v1_draft_overlap_zig = @embedFile("v1_draft_overlap_zig");
const served_dispatches_tsv = @embedFile("data/qwen4-served-dispatches.tsv");

// Served plugin revision 14487ec6 digests (matches tests/data/qwen4-served-dispatches.tsv header)
const PINNED_DFLASH2_SHA256 = "6fe27c1ab8af7634ec4c8b70482fa142bf90518e91cf01b32a8227e01d438265";
const PINNED_DRAFT_OVERLAP_SHA256 = "02a2d4e5b1916add257debae567362bd7885c9bae395c4d202bdbad63acbda32";

const FAMILY_C_EXPECTED_TIMED_ROWS: usize = 394;
const EXPECTED_TIMED_ROWS: usize = 18 + 10 + FAMILY_C_EXPECTED_TIMED_ROWS + 55; // 477 exact (row, shape) entries (77,175 served calls)

const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

// ── Guarded Tensor Wrapper (owns qs.Buffer, interoperates natively with harness.runGpuMutantSuite) ──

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
    } else if (dt == .uint64) {
        if (buf.sliceAs(u64, total)) |u| {
            const pat: u64 = if (is_v2) 0xA55A_5AA5_A55A_5AA5 else 0x5AA5_A55A_5AA5_A55A;
            @memset(u[0..elems], 0);
            @memset(u[elems..total], pat);
        }
    } else if (buf.sliceAs(u8, total_bytes)) |b| {
        @memset(b, 0);
    }
    return .{ .buf = buf, .gt = gt, .t = view };
}

fn assertInputGuardUntouched(og: OwnedGuarded, label: []const u8) !void {
    const total = og.gt.elems + harness.GUARD_ELEMS;
    switch (og.gt.dtype) {
        .uint64 => {
            const u = og.buf.sliceAs(u64, total).?;
            const pat: u64 = if (og.gt.is_v2) 0xA55A_5AA5_A55A_5AA5 else 0x5AA5_A55A_5AA5_A55A;
            for (u[og.gt.elems..total], 0..) |v, gi| {
                if (v != pat) {
                    std.debug.print("[GUARD-CORRUPT {s}] u64 guard[{d}]=0x{x} want=0x{x}\n", .{ label, gi, v, pat });
                    return error.GuardCorrupted;
                }
            }
        },
        .bool_ => {},
        else => try harness.assertGuardTailUntouched(og.gt),
    }
}

fn splitmix64Mix(z_in: u64) u64 {
    var z = (z_in ^ (z_in >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn invertSplitmix64(target: u64) u64 {
    var x = target ^ (target >> 31);
    x = target ^ (x >> 31);
    x = target ^ (x >> 31);
    x *%= 0x319642B2D24D8EC3;
    var y = x ^ (x >> 27);
    y = x ^ (y >> 27);
    y = x ^ (y >> 27);
    y *%= 0x96DE1B173F119089;
    var z = y ^ (y >> 30);
    z = y ^ (z >> 30);
    z = y ^ (z >> 30);
    return z;
}

fn allocInput(ctx: *qs.Context, shape: []const i32, dt: qs.DType) !OwnedGuarded {
    return allocGuarded(ctx, shape, dt, false);
}

fn recordGateRow(
    tracker: ?*harness.SpeedGateTracker,
    row_line: u32,
    name: []const u8,
    v2_id: []const u8,
    calls: u64,
    v1_us: f64,
    v2_us: f64,
) void {
    if (tracker) |tr| {
        _ = tr.recordRow(row_line, name, v2_id, v1_us, v2_us, @floatFromInt(calls));
    }
}

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const MIN_WARMUP_US: f64 = 60_000.0;

// ── Deterministic Data Generators ──

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillF16(dst: []f16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = @floatCast((u * 2.0 - 1.0) * mag);
    }
}

fn fillF32(dst: []f32, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = (u * 2.0 - 1.0) * mag;
    }
}

fn fillU8(dst: []u8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = @truncate(s);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const q: i32 = @as(i32, @intCast(s % 251)) - 125;
        v.* = @intCast(q);
    }
}

fn fillU64(dst: []u64, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = s;
    }
}

fn scalarView(base: qs.Tensor) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), &.{}, base.dtype);
    v.owner = base.owner;
    return v;
}

const CompiledV1 = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,
    math_mode: qs.MathMode,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn dispatchV1Custom(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg: [3]u32,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        ins,
        outs,
        grid_threads,
        tg,
        null,
    );
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

const AbbaTiming = struct { v1_us: f64, v2_us: f64 };

fn runAbbaPairWithWarmup(
    v1_ctx: anytype,
    comptime runV1: fn (@TypeOf(v1_ctx), bool) anyerror!f64,
    v2_ctx: anytype,
    comptime runV2: fn (@TypeOf(v2_ctx), bool) anyerror!f64,
    min_warmup_us: f64,
) !AbbaTiming {
    var warm_us: f64 = 0.0;
    var warm_iters: usize = 0;
    while (warm_iters < ABBA_WARMUP or warm_us < min_warmup_us) : (warm_iters += 1) {
        warm_us += try runV1(v1_ctx, true);
        warm_us += try runV2(v2_ctx, true);
        if (warm_iters >= 4000) break;
    }
    var v1_samples: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var v2_samples: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var n1: usize = 0;
    var n2: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| { v1_samples[n1] = try runV1(v1_ctx, true); n1 += 1; }
        for (0..ABBA_ITERS_PER_ROUND) |_| { v2_samples[n2] = try runV2(v2_ctx, true); n2 += 1; }
        for (0..ABBA_ITERS_PER_ROUND) |_| { v2_samples[n2] = try runV2(v2_ctx, true); n2 += 1; }
        for (0..ABBA_ITERS_PER_ROUND) |_| { v1_samples[n1] = try runV1(v1_ctx, true); n1 += 1; }
    }
    return .{ .v1_us = medianUs(v1_samples[0..n1]), .v2_us = medianUs(v2_samples[0..n2]) };
}

fn runAbbaPair(
    v1_ctx: anytype,
    comptime runV1: fn (@TypeOf(v1_ctx), bool) anyerror!f64,
    v2_ctx: anytype,
    comptime runV2: fn (@TypeOf(v2_ctx), bool) anyerror!f64,
) !AbbaTiming {
    return runAbbaPairWithWarmup(v1_ctx, runV1, v2_ctx, runV2, MIN_WARMUP_US);
}

const RETRY_COPIES_PER_ARM: usize = 8;
const RETRY_PALINDROME_ROUNDS: usize = 6;
const RETRY_PALINDROME_ITERS: usize = 4;

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

/// Compile a fresh pipeline with a symmetric, uncalled dummy kernel appended so the timed kernel
/// body and `fn_name_z` stay untouched (all `op_contract` encoders run unmodified) while Metal
/// produces a genuinely distinct `MTLLibrary` & `MTLComputePipelineState`.
fn compileFreshRetryPipeline(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    base_src: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: qs.MathMode,
    use_static: bool,
    row_name: []const u8,
    arm_tag: []const u8,
    copy_idx: usize,
    order_idx: usize,
) !qs.Pipeline {
    const src_k = try std.fmt.allocPrint(
        allocator,
        "{s}\n// retry8x row={s} arm={s} copy={d} order={d}\nkernel void _qs_retry8x_pad_c{d}_o{d}(device int* p [[buffer(0)]]) {{ p[0] = {d}; }}\n",
        .{ base_src, row_name, arm_tag, copy_idx, order_idx, copy_idx, order_idx, order_idx },
    );
    defer allocator.free(src_k);
    if (use_static) {
        return cache.getOrCompileStatic(dev, .msl, src_k, fn_name_z, math_mode);
    }
    return cache.getOrCompile(dev, src_k, fn_name_z, math_mode);
}

/// First-pass ABBA timing, followed by an unbiased 8-compile-per-arm shuffled retry ONLY when pass 1
/// trips the single-row failure rule (`<0.98x` AND `>1.0ms` loss). Prints every single compiled
/// pipeline's median/p10/p90 and decides on the median-of-8 per arm under the exact same 0.98x / 1ms limits.
fn runAbbaOrRetry8xWithWarmup(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    tracker: ?*harness.SpeedGateTracker,
    record_line: u32,
    row_name: []const u8,
    calls: u64,
    v2_bundle: qs.KernelBundle,
    output_pairs: []const harness.OutputPair,
    v1_ctx: anytype,
    comptime runV1: fn (@TypeOf(v1_ctx), bool) anyerror!f64,
    v2_ctx: anytype,
    comptime runV2: fn (@TypeOf(v2_ctx), bool) anyerror!f64,
    min_warmup_us: f64,
) !void {
    const r1 = try runAbbaPairWithWarmup(v1_ctx, runV1, v2_ctx, runV2, min_warmup_us);
    const weight: f64 = @floatFromInt(calls);
    const cls1 = harness.classifyRowSpeed(r1.v1_us, r1.v2_us, weight);
    if (cls1 != .fail_row_loss_over_1ms) {
        recordGateRow(tracker, record_line, row_name, v2_bundle.fn_name_z, calls, r1.v1_us, r1.v2_us);
        return;
    }

    const ratio1 = harness.computeSpeedRatio(r1.v1_us, r1.v2_us);
    const delta1_ms = (r1.v2_us - r1.v1_us) * weight / 1000.0;
    std.debug.print(
        "[GATE-RETRY-8X] L{d} {s} pass1 FAIL v1={d:.2}us v2={d:.2}us ratio={d:.3}x delta={d:.3}ms -> compiling {d} fresh v1 + {d} fresh v2 pipelines in shuffled order\n",
        .{ record_line, row_name, r1.v1_us, r1.v2_us, ratio1, delta1_ms, RETRY_COPIES_PER_ARM, RETRY_COPIES_PER_ARM },
    );

    const TOTAL: usize = RETRY_COPIES_PER_ARM * 2;
    const Job = struct { is_v2: bool, copy_idx: usize };
    var jobs: [TOTAL]Job = undefined;
    for (0..RETRY_COPIES_PER_ARM) |c| {
        jobs[c] = .{ .is_v2 = false, .copy_idx = c };
        jobs[RETRY_COPIES_PER_ARM + c] = .{ .is_v2 = true, .copy_idx = c };
    }
    var rng = splitmix64((@as(u64, record_line) *% 0x9E3779B97F4A7C15) ^ fnv1a64(row_name));
    var sh_i: usize = TOTAL;
    while (sh_i > 1) {
        sh_i -= 1;
        rng = splitmix64(rng +% 0x9E3779B97F4A7C15);
        const sh_j: usize = @intCast(rng % (sh_i + 1));
        const tmp = jobs[sh_i];
        jobs[sh_i] = jobs[sh_j];
        jobs[sh_j] = tmp;
    }

    var retry_caches: [TOTAL]qs.PipelineCache = undefined;
    for (0..TOTAL) |ci| retry_caches[ci] = qs.PipelineCache.init(allocator);
    defer for (&retry_caches) |*rc| rc.deinit();

    const Inst = struct {
        is_v2: bool,
        copy_idx: usize,
        order_idx: usize,
        pso: qs.Pipeline,
        med_us: f64 = 0.0,
        p10_us: f64 = 0.0,
        p90_us: f64 = 0.0,
    };
    var insts: [TOTAL]Inst = undefined;
    for (jobs, 0..) |job, ord| {
        const pso = if (job.is_v2)
            try compileFreshRetryPipeline(allocator, ctx.dev, &retry_caches[ord], v2_bundle.msl_source.?, v2_bundle.fn_name_z, v2_bundle.math_mode, true, row_name, "v2", job.copy_idx, ord)
        else
            try compileFreshRetryPipeline(allocator, ctx.dev, &retry_caches[ord], v1_ctx.v1.gen.source, v1_ctx.v1.gen.fn_name_z, v1_ctx.v1.math_mode, false, row_name, "v1", job.copy_idx, ord);
        insts[ord] = .{ .is_v2 = job.is_v2, .copy_idx = job.copy_idx, .order_idx = ord, .pso = pso };
    }

    // Assert every compiled pipeline handle is pairwise distinct (no silent Metal cache dedup)
    for (0..TOTAL) |i| {
        for (i + 1..TOTAL) |j| {
            if (@intFromPtr(insts[i].pso.raw) == @intFromPtr(insts[j].pso.raw)) {
                return error.DuplicateRetryPipelineHandle;
            }
        }
    }

    const runInst = struct {
        fn call(inst: Inst, c1_in: @TypeOf(v1_ctx), c2_in: @TypeOf(v2_ctx)) !f64 {
            if (inst.is_v2) {
                var c2 = c2_in;
                c2.pso = inst.pso;
                return runV2(c2, true);
            } else {
                var v1_tmp = c1_in.v1.*;
                v1_tmp.pso = inst.pso;
                var c1 = c1_in;
                c1.v1 = &v1_tmp;
                return runV1(c1, true);
            }
        }
    }.call;

    // Verify 0-ULP output parity on all 16 freshly compiled retry pipelines (8 v1 + 8 v2)
    // before collecting timing samples.
    for (insts) |inst| {
        for (output_pairs) |op| {
            if (inst.is_v2) {
                try op.v2.resetSentinel();
            } else {
                try op.v1.resetSentinel();
            }
        }
        _ = try runInst(inst, v1_ctx, v2_ctx);
        try harness.verifyAllOutputsExact(output_pairs, row_name);
    }

    // Symmetric warmup across all 16 pipelines
    var warm_us: f64 = 0.0;
    var warm_iters: usize = 0;
    while (warm_iters < ABBA_WARMUP or warm_us < min_warmup_us) : (warm_iters += 1) {
        for (insts) |inst| warm_us += try runInst(inst, v1_ctx, v2_ctx);
        if (warm_iters >= 1000) break;
    }

    // Symmetric palindrome rounds across all 16 pipelines
    const N_SAMP: usize = RETRY_PALINDROME_ROUNDS * RETRY_PALINDROME_ITERS * 2;
    var samples: [TOTAL][N_SAMP]f64 = undefined;
    var counts: [TOTAL]usize = @splat(0);
    for (0..RETRY_PALINDROME_ROUNDS) |_| {
        for (insts, 0..) |inst, idx| {
            for (0..RETRY_PALINDROME_ITERS) |_| {
                samples[idx][counts[idx]] = try runInst(inst, v1_ctx, v2_ctx);
                counts[idx] += 1;
            }
        }
        var rev: usize = TOTAL;
        while (rev > 0) {
            rev -= 1;
            for (0..RETRY_PALINDROME_ITERS) |_| {
                samples[rev][counts[rev]] = try runInst(insts[rev], v1_ctx, v2_ctx);
                counts[rev] += 1;
            }
        }
    }

    var v1_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
    var v2_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
    var n_v1: usize = 0;
    var n_v2: usize = 0;
    for (&insts, 0..) |*inst, idx| {
        const sl = samples[idx][0..N_SAMP];
        std.mem.sort(f64, sl, {}, std.sort.asc(f64));
        inst.med_us = 0.5 * (sl[N_SAMP / 2 - 1] + sl[N_SAMP / 2]);
        inst.p10_us = sl[N_SAMP / 10];
        inst.p90_us = sl[(N_SAMP * 9) / 10];
        if (inst.is_v2) {
            v2_meds[n_v2] = inst.med_us;
            n_v2 += 1;
        } else {
            v1_meds[n_v1] = inst.med_us;
            n_v1 += 1;
        }
    }

    // Print every single pipeline's time (all 8 v1 and all 8 v2) so no lucky pick is possible
    for (0..2) |arm_i| {
        const want_v2 = (arm_i == 1);
        for (insts) |inst| {
            if (inst.is_v2 != want_v2) continue;
            std.debug.print(
                "  [RETRY-PIPE] {s} {s}[{d}] order={d:<2} ptr=0x{x} med={d:7.2}us (p10={d:6.2} p90={d:6.2})\n",
                .{ row_name, if (want_v2) "v2" else "v1", inst.copy_idx, inst.order_idx, @intFromPtr(inst.pso.raw), inst.med_us, inst.p10_us, inst.p90_us },
            );
        }
    }

    const v1_med8 = medianUs(&v1_meds);
    const v2_med8 = medianUs(&v2_meds);
    const v1_spread = (v1_meds[RETRY_COPIES_PER_ARM - 1] - v1_meds[0]) / v1_meds[0] * 100.0;
    const v2_spread = (v2_meds[RETRY_COPIES_PER_ARM - 1] - v2_meds[0]) / v2_meds[0] * 100.0;
    std.debug.print(
        "  [RETRY-SUMMARY] {s} v1_med8={d:.2}us (min={d:.2} max={d:.2} spread={d:.1}%) | v2_med8={d:.2}us (min={d:.2} max={d:.2} spread={d:.1}%) | ratio={d:.3}x\n",
        .{ row_name, v1_med8, v1_meds[0], v1_meds[RETRY_COPIES_PER_ARM - 1], v1_spread, v2_med8, v2_meds[0], v2_meds[RETRY_COPIES_PER_ARM - 1], v2_spread, harness.computeSpeedRatio(v1_med8, v2_med8) },
    );

    recordGateRow(tracker, record_line, row_name, v2_bundle.fn_name_z, calls, v1_med8, v2_med8);
}

fn runAbbaOrRetry8x(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    tracker: ?*harness.SpeedGateTracker,
    record_line: u32,
    row_name: []const u8,
    calls: u64,
    v2_bundle: qs.KernelBundle,
    output_pairs: []const harness.OutputPair,
    v1_ctx: anytype,
    comptime runV1: fn (@TypeOf(v1_ctx), bool) anyerror!f64,
    v2_ctx: anytype,
    comptime runV2: fn (@TypeOf(v2_ctx), bool) anyerror!f64,
) !void {
    return runAbbaOrRetry8xWithWarmup(allocator, ctx, tracker, record_line, row_name, calls, v2_bundle, output_pairs, v1_ctx, runV1, v2_ctx, runV2, MIN_WARMUP_US);
}

fn checkExactU16(name: []const u8, v1: []const u16, v2: []const u16) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[PR15 MISMATCH {s}] idx={d} v1=0x{x:0>4} ({d:.6}) v2=0x{x:0>4} ({d:.6})\n", .{
                name, i, a, bf16BitsToF32(a), b, bf16BitsToF32(b),
            });
            return error.BitMismatch;
        }
    }
}

// ── Verbatim Served Source Provenance Verification (Plugin 14487ec6) ──

fn verifyServedPluginDigests() !void {
    if (v1_dflash2_zig.len == 0) {
        std.debug.print("[PR15-GATE] FAIL: MissingV1Dflash2Source — pass -Dv1-dflash2=<dflash2.zig>\n", .{});
        return error.MissingV1Dflash2Source;
    }
    var d1: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(v1_dflash2_zig, &d1, .{});
    const h1 = std.fmt.bytesToHex(d1, .lower);
    if (!std.mem.eql(u8, &h1, PINNED_DFLASH2_SHA256)) {
        std.debug.print("[PR15-GATE] FAIL: V1Dflash2DigestMismatch got={s} want={s}\n", .{ h1, PINNED_DFLASH2_SHA256 });
        return error.V1Dflash2DigestMismatch;
    }

    if (v1_draft_overlap_zig.len == 0) {
        std.debug.print("[PR15-GATE] FAIL: MissingV1DraftOverlapSource — pass -Dv1-draft-overlap=<draft_overlap.zig>\n", .{});
        return error.MissingV1DraftOverlapSource;
    }
    var d2: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(v1_draft_overlap_zig, &d2, .{});
    const h2 = std.fmt.bytesToHex(d2, .lower);
    if (!std.mem.eql(u8, &h2, PINNED_DRAFT_OVERLAP_SHA256)) {
        std.debug.print("[PR15-GATE] FAIL: V1DraftOverlapDigestMismatch got={s} want={s}\n", .{ h2, PINNED_DRAFT_OVERLAP_SHA256 });
        return error.V1DraftOverlapDigestMismatch;
    }
}

fn extractZigMultilineAfter(allocator: std.mem.Allocator, src: []const u8, anchor: []const u8) ![]u8 {
    const pos = std.mem.indexOf(u8, src, anchor) orelse return error.MissingSourceAnchor;
    const rest = src[pos + anchor.len ..];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var started = false;
    var it = std.mem.splitScalar(u8, rest, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "\\\\")) {
            started = true;
            const body = std.mem.trimEnd(u8, trimmed[2..], "\r");
            try out.appendSlice(allocator, body);
            try out.append(allocator, '\n');
        } else if (started) {
            break;
        }
    }
    if (out.items.len == 0) return error.EmptyExtractedSource;
    return out.toOwnedSlice(allocator);
}

fn extractH4lFastHeader(allocator: std.mem.Allocator) ![]u8 {
    return extractZigMultilineAfter(allocator, v1_hint4l_moe_zig, "const H4L_FAST_HEADER");
}

fn compileV1Custom(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    header: []const u8,
    source: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    tmpls: []const qs.custom_kernel.TemplateBinding,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = name,
            .input_names = in_names,
            .output_names = out_names,
            .source = source,
            .header = header,
            .atomic_outputs = false,
        },
        ins,
        outs,
        tmpls,
    );
    errdefer gen.deinit(allocator);
    const v1_mm = try harness.servedMathModeForKernelName(name);
    const pso = ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, v1_mm) catch |err| {
        std.debug.print("[PR15-V1-COMPILE-FAIL] name={s} err={s}\n", .{ name, @errorName(err) });
        return err;
    };
    return .{ .gen = gen, .pso = pso, .math_mode = v1_mm };
}

// =============================================================================
// Family A: HINT4L MoE M=4..12 (`L9` S1, `L10` S2) — Full E=256, All 9 Served M Shapes
// =============================================================================

const H4_LUT_G16 = [256]f64{
    -36, -27, -21, -16, -12,  -9,  -5,  -2,   2,   5,   9,  12,  16,  21,  27,  36,
    -42, -32, -25, -19, -14, -10,  -6,  -2,   2,   6,  10,  14,  19,  25,  32,  42,
    -48, -36, -28, -22, -16, -11,  -7,  -2,   2,   7,  11,  16,  22,  28,  36,  48,
    -54, -41, -32, -25, -19, -13,  -8,  -3,   3,   8,  13,  19,  25,  32,  41,  54,
    -60, -45, -35, -28, -21, -14,  -9,  -3,   3,   9,  14,  21,  28,  35,  45,  60,
    -66, -50, -39, -30, -23, -16,  -9,  -3,   3,   9,  16,  23,  30,  39,  50,  66,
    -72, -55, -43, -33, -25, -17, -10,  -3,   3,  10,  17,  25,  33,  43,  55,  72,
    -78, -59, -46, -36, -27, -19, -11,  -4,   4,  11,  19,  27,  36,  46,  59,  78,
    -83, -64, -50, -39, -29, -20, -12,  -4,   4,  12,  20,  29,  39,  50,  64,  83,
    -90, -68, -54, -42, -31, -22, -13,  -4,   4,  13,  22,  31,  42,  54,  68,  90,
   -100, -71, -57, -44, -33, -23, -14,  -5,   5,  14,  23,  33,  44,  57,  71, 100,
    -94, -78, -61, -47, -35, -25, -15,  -5,   5,  15,  25,  35,  47,  61,  78,  94,
   -110, -76, -64, -50, -37, -26, -15,  -5,   5,  15,  26,  37,  50,  64,  76, 110,
   -104, -84, -68, -53, -40, -28, -16,  -5,   5,  16,  28,  40,  53,  68,  84, 104,
   -117, -88, -73, -56, -42, -29, -17,  -6,   6,  17,  29,  42,  56,  73,  88, 117,
   -127, -91, -75, -58, -44, -31, -18,  -6,   6,  18,  31,  44,  58,  75,  91, 127,
};

fn buildGroupedRouting(
    allocator: std.mem.Allocator,
    m: u32,
    e_cnt: u32,
    active_exp: []u32,
    exp_off: []u32,
    num_active: []u32,
    sorted_pair: []u32,
    seed: u64,
) !void {
    const k_top: u32 = 8;
    const total_pairs: usize = @as(usize, m) * k_top;
    // Production-like routing across E=256: expert 0 gets M pairs (exercises 8-pair loop when M>=8),
    // expert 1 gets 3 pairs (exercises 2..4 pair branch), and remaining pairs spread across E-2 experts
    // (creating mostly 1-pair experts plus realistic 2-pair collisions).
    var pair_exp = try allocator.alloc(u32, total_pairs);
    defer allocator.free(pair_exp);
    var s = seed;
    for (0..m) |tok| {
        for (0..k_top) |slot| {
            const p = tok * k_top + slot;
            if (slot == 0) {
                pair_exp[p] = 0;
            } else if (slot == 1 and tok < 3) {
                pair_exp[p] = 1;
            } else {
                s = splitmix64(s +% 0x9E3779B97F4A7C15);
                pair_exp[p] = @intCast((s % (e_cnt - 2)) + 2);
            }
        }
    }
    var counts = try allocator.alloc(u32, e_cnt);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (pair_exp) |ex| counts[ex] += 1;

    var u: u32 = 0;
    var off: u32 = 0;
    for (0..e_cnt) |ex| {
        if (counts[ex] == 0) continue;
        active_exp[u] = @intCast(ex);
        exp_off[u] = off;
        for (pair_exp, 0..) |pex, pid| {
            if (pex == ex) {
                sorted_pair[off] = @intCast(pid);
                off += 1;
            }
        }
        u += 1;
    }
    exp_off[u] = off;
    num_active[0] = u;
}

fn buildBalancedGroupedRouting(
    allocator: std.mem.Allocator,
    m: u32,
    e_cnt: u32,
    active_exp: []u32,
    exp_off: []u32,
    num_active: []u32,
    sorted_pair: []u32,
    seed: u64,
) !void {
    const k_top: u32 = 8;
    const total_pairs: usize = @as(usize, m) * k_top;
    // Multi-expert balanced distribution: distinct 4-pair, 2-pair, and 1-pair experts across E=256
    // with no M-pair single-expert concentration.
    var pair_exp = try allocator.alloc(u32, total_pairs);
    defer allocator.free(pair_exp);
    var s = seed;
    for (0..total_pairs) |p| {
        if (p < 4) {
            pair_exp[p] = 10;
        } else if (p < 8) {
            pair_exp[p] = 20;
        } else if (p < 14) {
            pair_exp[p] = @intCast(30 + (p - 8) / 2);
        } else {
            s = splitmix64(s +% 0x9E3779B97F4A7C15);
            pair_exp[p] = @intCast(40 + (s % (e_cnt - 40)));
        }
    }
    var counts = try allocator.alloc(u32, e_cnt);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (pair_exp) |ex| counts[ex] += 1;

    var u: u32 = 0;
    var off: u32 = 0;
    for (0..e_cnt) |ex| {
        if (counts[ex] == 0) continue;
        active_exp[u] = @intCast(ex);
        exp_off[u] = off;
        for (pair_exp, 0..) |pex, pid| {
            if (pex == ex) {
                sorted_pair[off] = @intCast(pid);
                off += 1;
            }
        }
        u += 1;
    }
    exp_off[u] = off;
    num_active[0] = u;
}

fn runFamilyA(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    h4l_hdr: []const u8,
    do_timing: bool,
    tracker: ?*harness.SpeedGateTracker,
) !void {
    const grp = nax_int8.hint4l_moe_grouped;
    const pso_s1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, grp.GROUPED_S1_BUNDLE);
    const pso_s2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, grp.GROUPED_S2_BUNDLE);

    const e_cnt: u32 = 256; // Full served 256-expert pool (max_u = M * 8 = 32..96)
    const s1_k: u32 = 2048;
    const s1_n: u32 = 1024;
    const s2_k: u32 = 512;
    const s2_n: u32 = 2048;

    var w1 = try allocInput(ctx, &.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 2) }, .uint8);
    defer w1.deinit();
    var ms1 = try allocInput(ctx, &.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 256) }, .uint64);
    defer ms1.deinit();
    var ws1 = try allocInput(ctx, &.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 256) }, .float32);
    defer ws1.deinit();
    fillU8(w1.slice(u8), 0xA101);
    fillU64(ms1.slice(u64), 0xA102);
    fillF32(ws1.slice(f32), 0xA103, 0.008);

    var w2 = try allocInput(ctx, &.{ @intCast(e_cnt), @intCast(s2_n), @intCast(s2_k / 2) }, .uint8);
    defer w2.deinit();
    var ms2 = try allocInput(ctx, &.{ @intCast(e_cnt), @intCast(s2_n), @intCast(s2_k / 256) }, .uint64);
    defer ms2.deinit();
    var ws2 = try allocInput(ctx, &.{ @intCast(e_cnt), @intCast(s2_n), @intCast(s2_k / 256) }, .float32);
    defer ws2.deinit();
    fillU8(w2.slice(u8), 0xA201);
    fillU64(ms2.slice(u64), 0xA202);
    fillF32(ws2.slice(f32), 0xA203, 0.008);

    const hdr_s1 = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n", .{h4l_hdr});
    defer allocator.free(hdr_s1);
    const hdr_s2 = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n{s}\n", .{h4l_hdr});
    defer allocator.free(hdr_s2);

    // Every served M in 4..12 with its exact recorded call count (sum = 19,000 each)
    const MoeCase = struct { m: u32, calls: u64, s1_tag: []const u8, s2_tag: []const u8 };
    const moe_cases = [_]MoeCase{
        .{ .m = 4, .calls = 8080, .s1_tag = "L9_grouped_s1_m4", .s2_tag = "L10_s2_reuse2_m4" },
        .{ .m = 5, .calls = 3520, .s1_tag = "L9_grouped_s1_m5", .s2_tag = "L10_s2_reuse2_m5" },
        .{ .m = 6, .calls = 1800, .s1_tag = "L9_grouped_s1_m6", .s2_tag = "L10_s2_reuse2_m6" },
        .{ .m = 7, .calls = 1080, .s1_tag = "L9_grouped_s1_m7", .s2_tag = "L10_s2_reuse2_m7" },
        .{ .m = 8, .calls = 1160, .s1_tag = "L9_grouped_s1_m8", .s2_tag = "L10_s2_reuse2_m8" },
        .{ .m = 9, .calls = 440, .s1_tag = "L9_grouped_s1_m9", .s2_tag = "L10_s2_reuse2_m9" },
        .{ .m = 10, .calls = 440, .s1_tag = "L9_grouped_s1_m10", .s2_tag = "L10_s2_reuse2_m10" },
        .{ .m = 11, .calls = 400, .s1_tag = "L9_grouped_s1_m11", .s2_tag = "L10_s2_reuse2_m11" },
        .{ .m = 12, .calls = 2080, .s1_tag = "L9_grouped_s1_m12", .s2_tag = "L10_s2_reuse2_m12" },
    };

    for (moe_cases) |mc| {
        const m = mc.m;
        const tp: u32 = m * 8;
        const max_u: u32 = @min(tp, e_cnt);
        var x1 = try allocInput(ctx, &.{ @intCast(m), @intCast(s1_k) }, .bfloat16);
        defer x1.deinit();
        var x2 = try allocInput(ctx, &.{ @intCast(tp), @intCast(s2_k) }, .bfloat16);
        defer x2.deinit();
        var active_exp = try allocInput(ctx, &.{@intCast(max_u)}, .uint32);
        defer active_exp.deinit();
        var exp_off = try allocInput(ctx, &.{@intCast(max_u + 1)}, .uint32);
        defer exp_off.deinit();
        var num_active = try allocInput(ctx, &.{1}, .uint32);
        defer num_active.deinit();
        var sorted_pair = try allocInput(ctx, &.{@intCast(tp)}, .uint32);
        defer sorted_pair.deinit();
        var scores_f32 = try allocInput(ctx, &.{1}, .float32);
        defer scores_f32.deinit();
        var scores_bf16 = try allocInput(ctx, &.{@intCast(tp)}, .bfloat16);
        defer scores_bf16.deinit();
        var y1_v1 = try allocGuarded(ctx, &.{ @intCast(tp), @intCast(s1_n) }, .bfloat16, false);
        defer y1_v1.deinit();
        var y1_v2 = try allocGuarded(ctx, &.{ @intCast(tp), @intCast(s1_n) }, .bfloat16, true);
        defer y1_v2.deinit();
        var y2_v1 = try allocGuarded(ctx, &.{ @intCast(tp), @intCast(s2_n) }, .bfloat16, false);
        defer y2_v1.deinit();
        var y2_v2 = try allocGuarded(ctx, &.{ @intCast(tp), @intCast(s2_n) }, .bfloat16, true);
        defer y2_v2.deinit();

        fillBf16(x1.slice(u16), 0xA300 + m, 0.5);
        fillBf16(x2.slice(u16), 0xA400 + m, 0.5);
        scores_f32.slice(f32)[0] = 1.0;
        fillBf16(scores_bf16.slice(u16), 0xA500 + m, 0.4);
        try buildGroupedRouting(allocator, m, e_cnt, active_exp.slice(u32), exp_off.slice(u32), num_active.slice(u32), sorted_pair.slice(u32), 0xA600 + m);

        const s1_ins = [_]qs.Tensor{ x1.t, w1.t, ms1.t, ws1.t, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, scores_f32.t };
        const s1_outs_v1 = [_]qs.Tensor{y1_v1.t};
        const s1_in_names = [_][]const u8{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" };
        var v1_s1 = try compileV1Custom(allocator, ctx, "hint4l_moe_grouped_gemv_fast", hdr_s1, v1_hint4l_moe_src, &s1_in_names, &.{"Y"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ST", .value = .{ .dtype = .float32 } },
            .{ .name = "K", .value = .{ .int = s1_k } },
            .{ .name = "N", .value = .{ .int = s1_n } },
            .{ .name = "K_TOP", .value = .{ .int = 8 } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 1 } },
            .{ .name = "APPLY_SCORE", .value = .{ .int = 0 } },
            .{ .name = "S2_ITERS", .value = .{ .int = 1 } },
        }, &s1_ins, &s1_outs_v1);
        defer v1_s1.deinit(allocator);

        const s1_spec: grp.Hint4lGroupedS1Spec = .{
            .x_rot = x1.t, .w = w1.t, .ms = ms1.t, .ws = ws1.t,
            .active_exp = active_exp.t, .exp_off = exp_off.t, .num_active = num_active.t, .sorted_pair = sorted_pair.t, .y = y1_v2.t,
        };
        const grid_th = [3]u32{ 32, 64 * 8, max_u };
        const tg = [3]u32{ 32, 8, 1 };
        _ = try dispatchV1Custom(ctx, &v1_s1, &s1_ins, &s1_outs_v1, grid_th, tg, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, pso_s1, s1_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const s1_pairs = [_]harness.OutputPair{.{ .name = mc.s1_tag, .v1 = y1_v1.gt, .v2 = y1_v2.gt }};
        const s2_pairs = [_]harness.OutputPair{.{ .name = mc.s2_tag, .v1 = y2_v1.gt, .v2 = y2_v2.gt }};
        try harness.verifyAllOutputsExact(&s1_pairs, mc.s1_tag);

        const s2_ins = [_]qs.Tensor{ x2.t, w2.t, ms2.t, ws2.t, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, scores_bf16.t };
        const s2_outs_v1 = [_]qs.Tensor{y2_v1.t};
        var v1_s2 = try compileV1Custom(allocator, ctx, "hint4l_moe_s2_reuse2", hdr_s2, v1_hint4l_moe_src, &s1_in_names, &.{"Y"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = s2_k } },
            .{ .name = "N", .value = .{ .int = s2_n } },
            .{ .name = "K_TOP", .value = .{ .int = 8 } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 0 } },
            .{ .name = "APPLY_SCORE", .value = .{ .int = 1 } },
            .{ .name = "S2_ITERS", .value = .{ .int = 2 } },
        }, &s2_ins, &s2_outs_v1);
        defer v1_s2.deinit(allocator);

        const s2_spec: grp.Hint4lGroupedS2Spec = .{
            .x_rot = x2.t, .w = w2.t, .ms = ms2.t, .ws = ws2.t,
            .active_exp = active_exp.t, .exp_off = exp_off.t, .num_active = num_active.t, .sorted_pair = sorted_pair.t, .scores = scores_bf16.t, .y = y2_v2.t,
        };
        _ = try dispatchV1Custom(ctx, &v1_s2, &s2_ins, &s2_outs_v1, grid_th, tg, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, pso_s2, s2_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try harness.verifyAllOutputsExact(&s2_pairs, mc.s2_tag);

        // Multi-expert balanced routing distribution (parity check alongside M-pair concentration)
        {
            try buildBalancedGroupedRouting(allocator, m, e_cnt, active_exp.slice(u32), exp_off.slice(u32), num_active.slice(u32), sorted_pair.slice(u32), 0xA700 + m);
            try y1_v1.gt.resetSentinel();
            try y1_v2.gt.resetSentinel();
            _ = try dispatchV1Custom(ctx, &v1_s1, &s1_ins, &s1_outs_v1, grid_th, tg, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, pso_s1, s1_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&s1_pairs, "L9_grouped_s1_balanced");
            try y2_v1.gt.resetSentinel();
            try y2_v2.gt.resetSentinel();
            _ = try dispatchV1Custom(ctx, &v1_s2, &s2_ins, &s2_outs_v1, grid_th, tg, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, pso_s2, s2_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&s2_pairs, "L10_s2_reuse2_balanced");

            // Restore concentrated routing + outputs for f64 oracle, mutants, retry smoke, and timing
            try buildGroupedRouting(allocator, m, e_cnt, active_exp.slice(u32), exp_off.slice(u32), num_active.slice(u32), sorted_pair.slice(u32), 0xA600 + m);
            try y1_v1.gt.resetSentinel();
            try y1_v2.gt.resetSentinel();
            _ = try dispatchV1Custom(ctx, &v1_s1, &s1_ins, &s1_outs_v1, grid_th, tg, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, pso_s1, s1_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try y2_v1.gt.resetSentinel();
            try y2_v2.gt.resetSentinel();
            _ = try dispatchV1Custom(ctx, &v1_s2, &s2_ins, &s2_outs_v1, grid_th, tg, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, pso_s2, s2_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }

        if (m == 4) {
            // f64 oracle spot-check on active expert 0, pair 0, rows 0..3
            const p0 = sorted_pair.slice(u32)[0];
            const tok = p0 / 8;
            const ex = active_exp.slice(u32)[0];
            for (0..4) |n_idx| {
                var acc: f64 = 0.0;
                for (0..8) |blk| {
                    const ms_val = ms1.slice(u64)[(@as(usize, ex) * s1_n + n_idx) * 8 + blk];
                    const ws_val: f64 = ws1.slice(f32)[(@as(usize, ex) * s1_n + n_idx) * 8 + blk];
                    var blk_dot: f64 = 0.0;
                    for (0..16) |g16| {
                        const m4: usize = @intCast((ms_val >> @intCast(g16 * 4)) & 0xF);
                        const w_off = (@as(usize, ex) * s1_n + n_idx) * (s1_k / 2) + blk * 128 + g16 * 8;
                        for (0..16) |jj| {
                            const bv = w1.slice(u8)[w_off + (jj >> 1)];
                            const nib: usize = if ((jj & 1) == 0) (bv & 0xF) else (bv >> 4);
                            const xv: f64 = bf16BitsToF32(x1.slice(u16)[tok * s1_k + blk * 256 + g16 * 16 + jj]);
                            blk_dot += H4_LUT_G16[m4 * 16 + nib] * xv;
                        }
                    }
                    acc += blk_dot * ws_val;
                }
                const got: f64 = bf16BitsToF32(y1_v2.slice(u16)[p0 * s1_n + n_idx]);
                try std.testing.expect(@abs(got - acc) <= @max(@as(f64, 0.05), @abs(acc) * 0.02));
            }

            // Sentinel-filled GPU mutants via harness.runGpuMutantSuite (strict non-sentinel kills)
            try harness.runGpuMutantSuite(
                grp.Hint4lGroupedS1Spec,
                allocator,
                ctx,
                "L9_grouped_s1",
                grp.GROUPED_S1_BUNDLE.fn_name_z,
                grp.GROUPED_S1_BUNDLE.msl_source.?,
                grp.GROUPED_S1_BUNDLE.math_mode,
                &.{.{ .name = "y1", .v1 = y1_v1.gt, .v2 = y1_v2.gt }},
                &.{.{
                    .patch = .{
                        .name = "L9_sign_x0",
                        .site_class = .sign_or_scale,
                        .needle = "x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));",
                        .replacement = "x0 = -float4(as_type<metal::vec<bfloat, 4>>(u0.xy));",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                }},
                s1_spec,
                struct {
                    fn run(c: *qs.Context, pso: qs.Pipeline, sp: grp.Hint4lGroupedS1Spec) !void {
                        var cb = try c.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, pso, sp);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run,
            );
            try harness.runGpuMutantSuite(
                grp.Hint4lGroupedS2Spec,
                allocator,
                ctx,
                "L10_s2_reuse2",
                grp.GROUPED_S2_BUNDLE.fn_name_z,
                grp.GROUPED_S2_BUNDLE.msl_source.?,
                grp.GROUPED_S2_BUNDLE.math_mode,
                &.{.{ .name = "y2", .v1 = y2_v1.gt, .v2 = y2_v2.gt }},
                &.{.{
                    .patch = .{
                        .name = "L10_score_half",
                        .site_class = .sign_or_scale,
                        .needle = "v_ *= float(SCORES[id_]);",
                        .replacement = "v_ *= float(SCORES[id_]) * 0.5f;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                }},
                s2_spec,
                struct {
                    fn run(c: *qs.Context, pso: qs.Pipeline, sp: grp.Hint4lGroupedS2Spec) !void {
                        var cb = try c.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, pso, sp);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run,
            );
        }

        if (m == 4 and !do_timing) {
            // Parity-mode smoke check of fresh retry pipeline compilation + distinct handles + 0-ULP dispatch on all 4 copies
            var rcs: [4]qs.PipelineCache = undefined;
            for (0..4) |ri| rcs[ri] = qs.PipelineCache.init(allocator);
            defer for (&rcs) |*rc| rc.deinit();
            const pv1_a = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[0], v1_s1.gen.source, v1_s1.gen.fn_name_z, v1_s1.math_mode, false, "smoke_s1", "v1", 0, 0);
            const pv1_b = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[1], v1_s1.gen.source, v1_s1.gen.fn_name_z, v1_s1.math_mode, false, "smoke_s1", "v1", 1, 1);
            const pv2_a = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[2], grp.GROUPED_S1_BUNDLE.msl_source.?, grp.GROUPED_S1_BUNDLE.fn_name_z, grp.GROUPED_S1_BUNDLE.math_mode, true, "smoke_s1", "v2", 0, 2);
            const pv2_b = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[3], grp.GROUPED_S1_BUNDLE.msl_source.?, grp.GROUPED_S1_BUNDLE.fn_name_z, grp.GROUPED_S1_BUNDLE.math_mode, true, "smoke_s1", "v2", 1, 3);
            const ptrs = [_]usize{ @intFromPtr(pv1_a.raw), @intFromPtr(pv1_b.raw), @intFromPtr(pv2_a.raw), @intFromPtr(pv2_b.raw) };
            for (0..4) |pi| for (pi + 1..4) |pj| try std.testing.expect(ptrs[pi] != ptrs[pj]);
            for ([_]qs.Pipeline{ pv2_a, pv2_b }) |p_v2| {
                try y1_v2.gt.resetSentinel();
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, p_v2, s1_spec);
                enc.end();
                _ = try cb.commitAndWait();
                try harness.verifyAllOutputsExact(&s1_pairs, "retry8x_smoke_v2_s1");
            }
            for ([_]qs.Pipeline{ pv1_a, pv1_b }) |p_v1| {
                var v1_tmp = v1_s1;
                v1_tmp.pso = p_v1;
                try y1_v1.gt.resetSentinel();
                _ = try dispatchV1Custom(ctx, &v1_tmp, &s1_ins, &s1_outs_v1, grid_th, tg, false);
                try harness.verifyAllOutputsExact(&s1_pairs, "retry8x_smoke_v1_s1");
            }
        }

        if (do_timing) {
            const V1Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
            const V2S1Ctx = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: grp.Hint4lGroupedS1Spec };
            const V2S2Ctx = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: grp.Hint4lGroupedS2Spec };
            try runAbbaOrRetry8x(
                allocator, ctx, tracker, 9, mc.s1_tag, mc.calls, grp.GROUPED_S1_BUNDLE, &s1_pairs,
                V1Ctx{ .ctx = ctx, .v1 = &v1_s1, .ins = &s1_ins, .outs = &s1_outs_v1, .g = grid_th, .tg = tg },
                struct { fn f(c: V1Ctx, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                V2S1Ctx{ .ctx = ctx, .pso = pso_s1, .spec = s1_spec },
                struct { fn f(c: V2S1Ctx, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, c.pso, c.spec);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );

            try runAbbaOrRetry8x(
                allocator, ctx, tracker, 10, mc.s2_tag, mc.calls, grp.GROUPED_S2_BUNDLE, &s2_pairs,
                V1Ctx{ .ctx = ctx, .v1 = &v1_s2, .ins = &s2_ins, .outs = &s2_outs_v1, .g = grid_th, .tg = tg },
                struct { fn f(c: V1Ctx, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                V2S2Ctx{ .ctx = ctx, .pso = pso_s2, .spec = s2_spec },
                struct { fn f(c: V2S2Ctx, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, c.pso, c.spec);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
        }
    }
    try assertInputGuardUntouched(w1, "L9_w1");
    try assertInputGuardUntouched(ms1, "L9_ms1");
    try assertInputGuardUntouched(ws1, "L9_ws1");
    try assertInputGuardUntouched(w2, "L10_w2");
    try assertInputGuardUntouched(ms2, "L10_ms2");
    try assertInputGuardUntouched(ws2, "L10_ws2");
    std.debug.print("[PR15-A] PASS: L9/L10 E=256 M=4..12 (18 shapes x 2 routing dists) 0-ULP + guarded W/MS/WS + f64 oracle + 2 sentinel mutants\n", .{});
}

// =============================================================================
// Family B: GDN Verify Linear TL=5..8 & Branching-Tree TL=3..8
// =============================================================================

const TreeTopology = enum { stride2, star, binary };

fn fillTreeParents(ps: []i32, tl: u32, topology: TreeTopology, causal_taps: bool) void {
    for (0..tl) |t| {
        ps[t] = if (t == 0)
            -1
        else switch (topology) {
            .stride2 => if (t <= 2) 0 else @intCast(t - 2),
            .star => 0,
            .binary => @intCast((t - 1) / 2),
        };
    }
    for (0..tl) |t| {
        var chain: [4]i32 = .{ 0, 1, 2, @intCast(3 + t) };
        var cur: i32 = ps[t];
        var slot: usize = 3;
        var hist_row: i32 = 2;
        while (slot > 0) {
            slot -= 1;
            if (cur >= 0) {
                chain[slot] = 3 + cur;
                cur = ps[@intCast(cur)];
            } else if (causal_taps) {
                chain[slot] = hist_row;
                hist_row -= 1;
            } else {
                chain[slot] = @intCast(slot);
            }
        }
        for (0..4) |k| ps[tl + t * 4 + k] = chain[k];
    }
    for (0..tl) |t| ps[5 * tl + t] = 0;
    for (1..tl) |t| {
        const par: usize = @intCast(ps[t]);
        ps[5 * tl + par] = 1;
    }
}

fn runOneGdnVerify(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    tl: u32,
    is_tree: bool,
    record_line: u32,
    row_name: []const u8,
    calls: u64,
    do_mutant: bool,
    do_timing: bool,
    tracker: ?*harness.SpeedGateTracker,
) !void {
    const k_dim: u32 = 2048;
    const c_dim: u32 = 8192;
    const qs_stride: u32 = 12288;
    const z_off: u32 = 8192;
    const z_stride: u32 = 12288;
    const eps: f32 = 1e-6;
    const eps_bits_i32: i32 = @bitCast(eps);

    var qkv = try allocInput(ctx, &.{ @intCast(tl), @intCast(qs_stride) }, .bfloat16);
    defer qkv.deinit();
    var x_in = try allocInput(ctx, &.{ @intCast(tl), @intCast(k_dim) }, .bfloat16);
    defer x_in.deinit();
    var w_ab = try allocInput(ctx, &.{ @intCast(k_dim), 64 }, .bfloat16);
    defer w_ab.deinit();
    var conv_state = try allocInput(ctx, &.{ 1, 3, @intCast(c_dim) }, .bfloat16);
    defer conv_state.deinit();
    var state_in = try allocInput(ctx, &.{ 1, 32, 128, 128 }, .bfloat16);
    defer state_in.deinit();
    var conv_w = try allocInput(ctx, &.{ @intCast(c_dim), 4 }, .bfloat16);
    defer conv_w.deinit();
    var a_log = try allocInput(ctx, &.{32}, .bfloat16);
    defer a_log.deinit();
    var dt_bias = try allocInput(ctx, &.{32}, .bfloat16);
    defer dt_bias.deinit();
    var q_sc = try allocInput(ctx, &.{1}, .bfloat16);
    defer q_sc.deinit();
    var k_sc = try allocInput(ctx, &.{1}, .bfloat16);
    defer k_sc.deinit();
    var parents = try allocInput(ctx, &.{@intCast(if (is_tree) 6 * tl else 1)}, .int32);
    defer parents.deinit();
    var norm_w = try allocInput(ctx, &.{128}, .bfloat16);
    defer norm_w.deinit();

    fillBf16(qkv.slice(u16), 0xB100 + tl, 0.3);
    fillBf16(x_in.slice(u16), 0xB200 + tl, 0.3);
    fillBf16(w_ab.slice(u16), 0xB300 + tl, 0.05);
    fillBf16(conv_state.slice(u16), 0xB400 + tl, 0.25);
    fillBf16(state_in.slice(u16), 0xB500 + tl, 0.15);
    fillBf16(conv_w.slice(u16), 0xB600 + tl, 0.2);
    fillBf16(a_log.slice(u16), 0xB700 + tl, 0.4);
    fillBf16(dt_bias.slice(u16), 0xB800 + tl, 0.3);
    q_sc.slice(u16)[0] = f32ToBf16Bits(0.08838835);
    k_sc.slice(u16)[0] = f32ToBf16Bits(0.08838835);
    fillBf16(norm_w.slice(u16), 0xB900 + tl, 1.0);

    if (is_tree) {
        // Primary served tree topology with causal conv tap rows (`{1, 2}` for depth-1 nodes).
        fillTreeParents(parents.slice(i32), tl, .stride2, true);
    } else {
        parents.slice(i32)[0] = -1;
    }

    const cs_snap = try allocator.dupe(u16, conv_state.slice(u16));
    defer allocator.free(cs_snap);
    const st_snap = try allocator.dupe(u16, state_in.slice(u16));
    defer allocator.free(st_snap);

    var xrot_v1 = try allocGuarded(ctx, &.{ @intCast(tl), 4096 }, .bfloat16, false);
    defer xrot_v1.deinit();
    var pk_v1 = try allocGuarded(ctx, &.{ @intCast(tl), 16, 128 }, .float32, false);
    defer pk_v1.deinit();
    var pv_v1 = try allocGuarded(ctx, &.{ @intCast(tl), 32, 128 }, .float32, false);
    defer pv_v1.deinit();
    var pg_v1 = try allocGuarded(ctx, &.{ @intCast(tl), 32, 2 }, .float32, false);
    defer pg_v1.deinit();
    var cin_v1 = try allocGuarded(ctx, &.{ 1, @intCast(3 + tl), @intCast(c_dim) }, .bfloat16, false);
    defer cin_v1.deinit();
    var cout_v1 = try allocGuarded(ctx, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);
    defer cout_v1.deinit();
    var sout_v1 = try allocGuarded(ctx, &.{ 1, 32, 128, 128 }, .bfloat16, false);
    defer sout_v1.deinit();

    var xrot_v2 = try allocGuarded(ctx, &.{ @intCast(tl), 4096 }, .bfloat16, true);
    defer xrot_v2.deinit();
    var pk_v2 = try allocGuarded(ctx, &.{ @intCast(tl), 16, 128 }, .float32, true);
    defer pk_v2.deinit();
    var pv_v2 = try allocGuarded(ctx, &.{ @intCast(tl), 32, 128 }, .float32, true);
    defer pv_v2.deinit();
    var pg_v2 = try allocGuarded(ctx, &.{ @intCast(tl), 32, 2 }, .float32, true);
    defer pg_v2.deinit();
    var cin_v2 = try allocGuarded(ctx, &.{ 1, @intCast(3 + tl), @intCast(c_dim) }, .bfloat16, true);
    defer cin_v2.deinit();
    var cout_v2 = try allocGuarded(ctx, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);
    defer cout_v2.deinit();
    var sout_v2 = try allocGuarded(ctx, &.{ 1, 32, 128, 128 }, .bfloat16, true);
    defer sout_v2.deinit();

    const q_sc_s = try scalarView(q_sc.t);
    const k_sc_s = try scalarView(k_sc.t);
    const v1_ins = [_]qs.Tensor{ qkv.t, x_in.t, w_ab.t, conv_state.t, state_in.t, conv_w.t, a_log.t, dt_bias.t, q_sc_s, k_sc_s, parents.t, qkv.t, norm_w.t };
    const v1_in_names = [_][]const u8{ "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w" };
    const v1_outs_lin = [_]qs.Tensor{ xrot_v1.t, pk_v1.t, pv_v1.t, pg_v1.t, cin_v1.t, cout_v1.t, sout_v1.t };
    const v1_outs_tree = [_]qs.Tensor{ xrot_v1.t, pk_v1.t, pv_v1.t, pg_v1.t, cin_v1.t };
    const v1_out_names_lin = [_][]const u8{ "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out" };
    const v1_out_names_tree = [_][]const u8{ "x_rot", "pk", "pv", "pg", "conv_in" };

    const v1_hdr = try std.fmt.allocPrint(allocator, "{s}#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT {d}\n", .{ sign_lut.SIGN_LUT_HEADER, if (is_tree) @as(u32, 0) else @as(u32, 2) });
    defer allocator.free(v1_hdr);
    var v1_k = try compileV1Custom(
        allocator,
        ctx,
        if (is_tree) "tnx_gdn_verify_1disp_fused_ab" else "tnx_gdn_verify_1disp_fused_ab_final",
        v1_hdr,
        v1_epilogue_src,
        &v1_in_names,
        if (is_tree) &v1_out_names_tree else &v1_out_names_lin,
        &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GT", .value = .{ .dtype = .float32 } },
            .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HK", .value = .{ .int = 16 } },
            .{ .name = "HV", .value = .{ .int = 32 } },
            .{ .name = "DK", .value = .{ .int = 128 } },
            .{ .name = "DV", .value = .{ .int = 128 } },
            .{ .name = "C", .value = .{ .int = c_dim } },
            .{ .name = "TL", .value = .{ .int = @intCast(tl) } },
            .{ .name = "QS", .value = .{ .int = qs_stride } },
            .{ .name = "LINEAR", .value = .{ .int = @intFromBool(!is_tree) } },
            .{ .name = "Z_OFF", .value = .{ .int = z_off } },
            .{ .name = "Z_STRIDE", .value = .{ .int = z_stride } },
            .{ .name = "EPS_BITS", .value = .{ .int = eps_bits_i32 } },
            .{ .name = "K", .value = .{ .int = k_dim } },
        },
        &v1_ins,
        if (is_tree) &v1_outs_tree else &v1_outs_lin,
    );
    defer v1_k.deinit(allocator);

    const grid_th = [3]u32{ 32, 16 * 32, 1 };
    const tg = [3]u32{ 32, 32, 1 };
    _ = try dispatchV1Custom(ctx, &v1_k, &v1_ins, if (is_tree) &v1_outs_tree else &v1_outs_lin, grid_th, tg, false);

    const bundle = if (is_tree) try gdn.verify_1disp.treeBundleForTl(tl) else try gdn.verify_1disp.bundleForTl(tl);
    const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);

    if (is_tree) {
        const spec: gdn.verify_1disp.Verify1DispTreeSpec = .{
            .qkv = qkv.t, .x_in = x_in.t, .w_ab = w_ab.t, .conv_state = conv_state.t, .state_in = state_in.t,
            .conv_w = conv_w.t, .a_log = a_log.t, .dt_bias = dt_bias.t, .q_scale = q_sc_s, .k_scale = k_sc_s,
            .parents = parents.t, .z_buf = qkv.t, .norm_w = norm_w.t,
            .x_rot = xrot_v2.t, .pk = pk_v2.t, .pv = pv_v2.t, .pg = pg_v2.t, .conv_in = cin_v2.t,
            .z_off = z_off, .eps = eps,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, pso_v2, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const tree_pairs = [_]harness.OutputPair{
            .{ .name = "x_rot", .v1 = xrot_v1.gt, .v2 = xrot_v2.gt },
            .{ .name = "pk", .v1 = pk_v1.gt, .v2 = pk_v2.gt },
            .{ .name = "pv", .v1 = pv_v1.gt, .v2 = pv_v2.gt },
            .{ .name = "pg", .v1 = pg_v1.gt, .v2 = pg_v2.gt },
            .{ .name = "conv_in", .v1 = cin_v1.gt, .v2 = cin_v2.gt },
        };
        try harness.verifyAllOutputsExact(&tree_pairs, row_name);
        try checkExactU16("gdn_tree_live_cs", cs_snap, conv_state.slice(u16));
        try checkExactU16("gdn_tree_live_st", st_snap, state_in.slice(u16));

        // Exercise additional branching parent topologies (.star, .binary) and legacy `{0, 1}` conv taps per TL.
        const ExtraTopo = struct { topo: TreeTopology, causal: bool, tag: []const u8 };
        const extra_topos = [_]ExtraTopo{
            .{ .topo = .star, .causal = true, .tag = "gdn_tree_star_taps12" },
            .{ .topo = .binary, .causal = true, .tag = "gdn_tree_binary_taps12" },
            .{ .topo = .stride2, .causal = false, .tag = "gdn_tree_stride2_taps01" },
        };
        for (extra_topos) |et| {
            fillTreeParents(parents.slice(i32), tl, et.topo, et.causal);
            for (tree_pairs) |op| {
                try op.v1.resetSentinel();
                try op.v2.resetSentinel();
            }
            _ = try dispatchV1Custom(ctx, &v1_k, &v1_ins, &v1_outs_tree, grid_th, tg, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, pso_v2, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&tree_pairs, et.tag);
            try checkExactU16("gdn_tree_extra_live_cs", cs_snap, conv_state.slice(u16));
            try checkExactU16("gdn_tree_extra_live_st", st_snap, state_in.slice(u16));
        }
        // Restore primary topology + outputs for mutant & timing checks
        fillTreeParents(parents.slice(i32), tl, .stride2, true);
        for (tree_pairs) |op| {
            try op.v1.resetSentinel();
            try op.v2.resetSentinel();
        }
        _ = try dispatchV1Custom(ctx, &v1_k, &v1_ins, &v1_outs_tree, grid_th, tg, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, pso_v2, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }

        if (do_mutant) {
            try harness.runGpuMutantSuite(
                gdn.verify_1disp.Verify1DispTreeSpec,
                allocator,
                ctx,
                row_name,
                bundle.fn_name_z,
                bundle.msl_source.?,
                bundle.math_mode,
                &tree_pairs,
                &.{.{
                    .patch = .{
                        .name = "gdn_tree_parent_zero",
                        .site_class = .indexing,
                        .needle = "const int par = parents[t];",
                        .replacement = "const int par = 0;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    .unchanged_outputs = &.{ 1, 2, 3, 4 },
                }},
                spec,
                struct {
                    fn run(c: *qs.Context, pso: qs.Pipeline, sp: gdn.verify_1disp.Verify1DispTreeSpec) !void {
                        var cb = try c.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, pso, sp);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run,
            );
        }

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: gdn.verify_1disp.Verify1DispTreeSpec };
            try runAbbaOrRetry8x(
                allocator, ctx, tracker, record_line, row_name, calls, bundle, &tree_pairs,
                V1C{ .ctx = ctx, .v1 = &v1_k, .ins = &v1_ins, .outs = &v1_outs_tree, .g = grid_th, .tg = tg },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, c.pso, c.spec);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
        }
    } else {
        const spec: gdn.verify_1disp.Verify1DispSpec = .{
            .qkv = qkv.t, .x_in = x_in.t, .w_ab = w_ab.t, .conv_state = conv_state.t, .state_in = state_in.t,
            .conv_w = conv_w.t, .a_log = a_log.t, .dt_bias = dt_bias.t, .q_scale = q_sc_s, .k_scale = k_sc_s,
            .z_buf = qkv.t, .norm_w = norm_w.t,
            .x_rot = xrot_v2.t, .pk = pk_v2.t, .pv = pv_v2.t, .pg = pg_v2.t, .conv_in = cin_v2.t,
            .conv_out = cout_v2.t, .state_out = sout_v2.t,
            .z_off = z_off, .eps = eps,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispWithPso(&enc, pso_v2, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const lin_pairs = [_]harness.OutputPair{
            .{ .name = "x_rot", .v1 = xrot_v1.gt, .v2 = xrot_v2.gt },
            .{ .name = "pk", .v1 = pk_v1.gt, .v2 = pk_v2.gt },
            .{ .name = "pv", .v1 = pv_v1.gt, .v2 = pv_v2.gt },
            .{ .name = "pg", .v1 = pg_v1.gt, .v2 = pg_v2.gt },
            .{ .name = "conv_in", .v1 = cin_v1.gt, .v2 = cin_v2.gt },
            .{ .name = "conv_out", .v1 = cout_v1.gt, .v2 = cout_v2.gt },
            .{ .name = "state_out", .v1 = sout_v1.gt, .v2 = sout_v2.gt },
        };
        try harness.verifyAllOutputsExact(&lin_pairs, row_name);
        try checkExactU16("gdn_lin_live_cs", cs_snap, conv_state.slice(u16));
        try checkExactU16("gdn_lin_live_st", st_snap, state_in.slice(u16));

        if (do_mutant) {
            try harness.runGpuMutantSuite(
                gdn.verify_1disp.Verify1DispSpec,
                allocator,
                ctx,
                row_name,
                bundle.fn_name_z,
                bundle.msl_source.?,
                bundle.math_mode,
                &lin_pairs,
                &.{.{
                    .patch = .{
                        .name = "gdn_lin_qk_scale",
                        .site_class = .sign_or_scale,
                        .needle = "const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f);",
                        .replacement = "const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f) * 0.5f;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 }},
                }},
                spec,
                struct {
                    fn run(c: *qs.Context, pso: qs.Pipeline, sp: gdn.verify_1disp.Verify1DispSpec) !void {
                        var cb = try c.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try gdn.verify_1disp.encodeVerify1DispWithPso(&enc, pso, sp);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run,
            );
        }

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: gdn.verify_1disp.Verify1DispSpec };
            try runAbbaOrRetry8x(
                allocator, ctx, tracker, record_line, row_name, calls, bundle, &lin_pairs,
                V1C{ .ctx = ctx, .v1 = &v1_k, .ins = &v1_ins, .outs = &v1_outs_lin, .g = grid_th, .tg = tg },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    _ = try gdn.verify_1disp.encodeVerify1DispWithPso(&enc, c.pso, c.spec);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
        }
    }
}

fn runFamilyB(allocator: std.mem.Allocator, ctx: *qs.Context, do_timing: bool, tracker: ?*harness.SpeedGateTracker) !void {
    const GdnCase = struct { tl: u32, is_tree: bool, line: u32, name: []const u8, calls: u64, do_mutant: bool };
    const cases = [_]GdnCase{
        .{ .tl = 5, .is_tree = false, .line = 70, .name = "gdn_verify_lin_tl5", .calls = 1832, .do_mutant = true },
        .{ .tl = 6, .is_tree = false, .line = 88, .name = "gdn_verify_lin_tl6", .calls = 962, .do_mutant = false },
        .{ .tl = 7, .is_tree = false, .line = 108, .name = "gdn_verify_lin_tl7", .calls = 602, .do_mutant = false },
        .{ .tl = 8, .is_tree = false, .line = 98, .name = "gdn_verify_lin_tl8", .calls = 752, .do_mutant = false },
        .{ .tl = 3, .is_tree = true, .line = 87, .name = "gdn_verify_tree_tl3", .calls = 992, .do_mutant = false },
        .{ .tl = 4, .is_tree = true, .line = 85, .name = "gdn_verify_tree_tl4", .calls = 1052, .do_mutant = true },
        .{ .tl = 5, .is_tree = true, .line = 94, .name = "gdn_verify_tree_tl5", .calls = 812, .do_mutant = false },
        .{ .tl = 6, .is_tree = true, .line = 114, .name = "gdn_verify_tree_tl6", .calls = 392, .do_mutant = false },
        .{ .tl = 7, .is_tree = true, .line = 135, .name = "gdn_verify_tree_tl7", .calls = 212, .do_mutant = false },
        .{ .tl = 8, .is_tree = true, .line = 202, .name = "gdn_verify_tree_tl8", .calls = 62, .do_mutant = true },
    };
    var first_err: ?anyerror = null;
    for (cases) |cs| {
        runOneGdnVerify(allocator, ctx, cs.tl, cs.is_tree, cs.line, cs.name, cs.calls, cs.do_mutant, do_timing, tracker) catch |err| {
            std.debug.print("[PR15-B] ROW FAIL {s}: {s}\n", .{ cs.name, @errorName(err) });
            if (first_err == null) first_err = err;
        };
    }
    if (first_err) |err| return err;
    std.debug.print("[PR15-B] PASS: GDN linear TL=5..8 + tree TL=3..8 (10 rows, 4 tree topologies/tap patterns per TL) 0-ULP + live-state RO + 3 sentinel mutants\n", .{});
}

// =============================================================================
// Family C: DFlash2 Drafter, Selector & Overlap Verdict (Served 14487ec6, 394 Timed Rows)
// =============================================================================

const OvServedCase = struct {
    line: u32,
    w: u32,
    p: u32,
    q: u32,
    calls: u64,
};

fn parseOverlapServedCases(allocator: std.mem.Allocator) ![]OvServedCase {
    var list: std.ArrayList(OvServedCase) = .empty;
    errdefer list.deinit(allocator);
    var total_calls: u64 = 0;
    var lines = std.mem.splitScalar(u8, served_dispatches_tsv, '\n');
    var line_no: u32 = 0;
    while (lines.next()) |raw_line| {
        line_no += 1;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        _ = cols.next() orelse continue; // PIPELINE
        const p01_s = cols.next() orelse continue;
        const sh_s = cols.next() orelse continue;
        const base_s = cols.next() orelse continue;
        const tmpl_s = cols.next() orelse continue;
        if (!std.mem.eql(u8, base_s, "msv_q4dflash2_overlap_verdict")) continue;
        const p01 = try std.fmt.parseInt(u64, p01_s, 10);
        const sh = try std.fmt.parseInt(u64, sh_s, 10);
        var w: u32 = 0;
        var p: u32 = 0;
        var q: u32 = 0;
        var kv_it = std.mem.splitScalar(u8, tmpl_s, ',');
        while (kv_it.next()) |kv| {
            if (std.mem.startsWith(u8, kv, "W=")) {
                w = try std.fmt.parseInt(u32, kv[2..], 10);
            } else if (std.mem.startsWith(u8, kv, "P=")) {
                p = try std.fmt.parseInt(u32, kv[2..], 10);
            } else if (std.mem.startsWith(u8, kv, "Q=")) {
                q = try std.fmt.parseInt(u32, kv[2..], 10);
            }
        }
        if (w == 0 or p == 0 or q == 0) return error.InvalidServedTable;
        const calls = p01 + sh;
        total_calls += calls;
        try list.append(allocator, .{ .line = line_no, .w = w, .p = p, .q = q, .calls = calls });
    }
    if (list.items.len != 330 or total_calls != 1021) {
        std.debug.print("[PR15-C] FAIL: overlap_verdict TSV rows={d} (want 330) calls={d} (want 1021)\n", .{ list.items.len, total_calls });
        return error.InvalidServedTable;
    }
    return list.toOwnedSlice(allocator);
}

fn runFamilyC(allocator: std.mem.Allocator, ctx: *qs.Context, do_timing: bool, tracker: ?*harness.SpeedGateTracker) !void {
    try verifyServedPluginDigests();

    const attn_hdr = "#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n";
    const simd_hdr = "#include <metal_simdgroup>\n";

    // 1. DynConv V2 (L38 stage=0, L39 stage=1): served L in {8, 4, 2, 3} + served templates (no L/LB template)
    {
        const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DYN_CONV_V2_SOURCE:");
        defer allocator.free(src);
        const DynCase = struct { l: u32, calls: u64, s0_tag: []const u8, s1_tag: []const u8 };
        const cases = [_]DynCase{
            .{ .l = 8, .calls = 3612, .s0_tag = "L38_dyn_s0_l8", .s1_tag = "L39_dyn_s1_l8" },
            .{ .l = 4, .calls = 920, .s0_tag = "L38_dyn_s0_l4", .s1_tag = "L39_dyn_s1_l4" },
            .{ .l = 2, .calls = 120, .s0_tag = "L38_dyn_s0_l2", .s1_tag = "L39_dyn_s1_l2" },
            .{ .l = 3, .calls = 120, .s0_tag = "L38_dyn_s0_l3", .s1_tag = "L39_dyn_s1_l3" },
        };
        var base = try allocInput(ctx, &.{ 2, 2, 2048 }, .bfloat16);
        defer base.deinit();
        fillBf16(base.slice(u16), 0xC103, 0.25);

        for (cases) |cs| {
            var x = try allocInput(ctx, &.{ 1, @intCast(cs.l), 2048 }, .bfloat16);
            defer x.deinit();
            var dyn = try allocInput(ctx, &.{ 1, @intCast(cs.l), 512 }, .bfloat16);
            defer dyn.deinit();
            var res = try allocInput(ctx, &.{ 1, @intCast(cs.l), 2048 }, .bfloat16);
            defer res.deinit();
            var y_v1 = try allocGuarded(ctx, &.{ 1, @intCast(cs.l), 2048 }, .bfloat16, false);
            defer y_v1.deinit();
            var y_v2 = try allocGuarded(ctx, &.{ 1, @intCast(cs.l), 2048 }, .bfloat16, true);
            defer y_v2.deinit();
            fillBf16(x.slice(u16), 0xC101 + cs.l, 0.5);
            fillBf16(dyn.slice(u16), 0xC102 + cs.l, 0.25);
            fillBf16(res.slice(u16), 0xC104 + cs.l, 0.5);

            const ins = [_]qs.Tensor{ x.t, dyn.t, base.t, res.t };
            const outs = [_]qs.Tensor{y_v1.t};
            inline for (.{ 0, 1 }) |st| {
                var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_dyn_conv_v2", "", src, &.{ "x", "dyn_flat", "base", "res" }, &.{"y"}, &.{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "H", .value = .{ .int = 2048 } },
                    .{ .name = "KS", .value = .{ .int = 2 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "STAGE", .value = .{ .int = st } },
                }, &ins, &outs);
                defer v1.deinit(allocator);
                const bundle = try dflash2.dynConvBundleFor(st, cs.l);
                const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
                const spec: dflash2.DynConvSpec = .{ .l_len = cs.l, .lb_len = cs.l, .stage = st };
                const res_opt: ?qs.Tensor = if (st == 1) res.t else null;
                const tag = if (st == 0) cs.s0_tag else cs.s1_tag;
                try y_v1.gt.resetSentinel();
                try y_v2.gt.resetSentinel();
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ cs.l * 2048, 1, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeDynConvWithPso(&enc, pso_v2, spec, x.t, dyn.t, base.t, res_opt, y_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try harness.verifyAllOutputsExact(&.{.{ .name = tag, .v1 = y_v1.gt, .v2 = y_v2.gt }}, tag);

                if (cs.l == 8) {
                    const MCtx = struct { spec: dflash2.DynConvSpec, x: qs.Tensor, d: qs.Tensor, b: qs.Tensor, r: ?qs.Tensor, y: qs.Tensor };
                    try harness.runGpuMutantSuite(
                        MCtx,
                        allocator,
                        ctx,
                        tag,
                        bundle.fn_name_z,
                        bundle.msl_source.?,
                        bundle.math_mode,
                        &.{.{ .name = "y", .v1 = y_v1.gt, .v2 = y_v2.gt }},
                        &.{.{
                            .patch = .{
                                .name = if (st == 0) "dyn_s0_sign" else "dyn_s1_sign",
                                .site_class = .sign_or_scale,
                                .needle = "acc += bv * v + dv * v;",
                                .replacement = "acc += bv * v - dv * v;",
                            },
                            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                        }},
                        .{ .spec = spec, .x = x.t, .d = dyn.t, .b = base.t, .r = res_opt, .y = y_v2.t },
                        struct {
                            fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try dflash2.encodeDynConvWithPso(&enc, pso, m.spec, m.x, m.d, m.b, m.r, m.y);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                        }.run,
                    );
                }

                if (do_timing) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, l: u32 };
                    const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.DynConvSpec, x: qs.Tensor, d: qs.Tensor, b: qs.Tensor, r: ?qs.Tensor, y: qs.Tensor };
                    const y_pairs = [_]harness.OutputPair{.{ .name = tag, .v1 = y_v1.gt, .v2 = y_v2.gt }};
                    try runAbbaOrRetry8x(
                        allocator, ctx, tracker, if (st == 0) 38 else 39, tag, cs.calls, bundle, &y_pairs,
                        V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .l = cs.l },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ c.l * 2048, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                        V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .x = x.t, .d = dyn.t, .b = base.t, .r = res_opt, .y = y_v2.t },
                        struct { fn f(c: V2C, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeDynConvWithPso(&enc, c.pso, c.spec, c.x, c.d, c.b, c.r, c.y);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                }
            }
        }

        // Unserved adaptive draft widths L in {5, 6, 7} + multi-block (L=10, LB=5 generic & L=8, LB=4 fixed):
        // Exercises both generic and fixed-L `lb_len < l_len` MapCore bundles (0-ULP vs v1).
        // When `do_timing == true`, prints informational v1 vs v2_generic timings (NOT booked in SpeedGateTracker)
        // so M5 Ultra data decides whether fixed-L {5,6,7} specializations are warranted.
        const GenericCase = struct { l: u32, lb: u32, tag: []const u8 };
        const generic_cases = [_]GenericCase{
            .{ .l = 5, .lb = 5, .tag = "dyn_gen_l5" },
            .{ .l = 6, .lb = 6, .tag = "dyn_gen_l6" },
            .{ .l = 7, .lb = 7, .tag = "dyn_gen_l7" },
            .{ .l = 10, .lb = 5, .tag = "dyn_gen_l10_lb5" },
            .{ .l = 8, .lb = 4, .tag = "dyn_fixed_l8_lb4" },
        };
        for (generic_cases) |gc| {
            var x = try allocInput(ctx, &.{ 1, @intCast(gc.l), 2048 }, .bfloat16);
            defer x.deinit();
            var dyn = try allocInput(ctx, &.{ 1, @intCast(gc.l), 512 }, .bfloat16);
            defer dyn.deinit();
            var res = try allocInput(ctx, &.{ 1, @intCast(gc.l), 2048 }, .bfloat16);
            defer res.deinit();
            var y_v1 = try allocGuarded(ctx, &.{ 1, @intCast(gc.l), 2048 }, .bfloat16, false);
            defer y_v1.deinit();
            var y_v2 = try allocGuarded(ctx, &.{ 1, @intCast(gc.l), 2048 }, .bfloat16, true);
            defer y_v2.deinit();
            fillBf16(x.slice(u16), 0xC150 + gc.l * 7 + gc.lb, 0.5);
            fillBf16(dyn.slice(u16), 0xC160 + gc.l * 7 + gc.lb, 0.25);
            fillBf16(res.slice(u16), 0xC170 + gc.l * 7 + gc.lb, 0.5);

            var x_v1 = try qs.Tensor.initContiguous(x.t.mtlBuf(), x.t.byteOffset(), x.t.hostPtr(), &.{ @intCast(gc.l / gc.lb), @intCast(gc.lb), 2048 }, .bfloat16);
            x_v1.owner = x.t.owner;
            const ins_mb = [_]qs.Tensor{ x_v1, dyn.t, base.t, res.t };
            const outs = [_]qs.Tensor{y_v1.t};
            inline for (.{ 0, 1 }) |st| {
                var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_dyn_conv_v2", "", src, &.{ "x", "dyn_flat", "base", "res" }, &.{"y"}, &.{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "H", .value = .{ .int = 2048 } },
                    .{ .name = "KS", .value = .{ .int = 2 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "STAGE", .value = .{ .int = st } },
                }, &ins_mb, &outs);
                defer v1.deinit(allocator);
                const bundle = try dflash2.dynConvBundleFor(st, gc.lb);
                const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
                const spec: dflash2.DynConvSpec = .{ .l_len = gc.l, .lb_len = gc.lb, .stage = st };
                const res_opt: ?qs.Tensor = if (st == 1) res.t else null;
                try y_v1.gt.resetSentinel();
                try y_v2.gt.resetSentinel();
                _ = try dispatchV1Custom(ctx, &v1, &ins_mb, &outs, .{ gc.lb * 2048, gc.l / gc.lb, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeDynConvWithPso(&enc, pso_v2, spec, x.t, dyn.t, base.t, res_opt, y_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try harness.verifyAllOutputsExact(&.{.{ .name = gc.tag, .v1 = y_v1.gt, .v2 = y_v2.gt }}, gc.tag);
                if (do_timing and gc.l == gc.lb) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, l: u32 };
                    const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.DynConvSpec, x: qs.Tensor, d: qs.Tensor, b: qs.Tensor, r: ?qs.Tensor, y: qs.Tensor };
                    const t = try runAbbaPair(
                        V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins_mb, .outs = &outs, .l = gc.l },
                        struct { fn f(c: V1C, tm: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ c.l * 2048, 1, 1 }, .{ 256, 1, 1 }, tm); } }.f,
                        V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .x = x.t, .d = dyn.t, .b = base.t, .r = res_opt, .y = y_v2.t },
                        struct { fn f(c: V2C, tm: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(tm);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeDynConvWithPso(&enc, c.pso, c.spec, c.x, c.d, c.b, c.r, c.y);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                    std.debug.print("  [DYN-CONV-GENERIC-PROBE] {s} stage={d} | v1={d:.2}us v2_gen={d:.2}us ratio={d:.3}x (unbooked info)\n", .{ gc.tag, st, t.v1_us, t.v2_us, t.v1_us / t.v2_us });
                }
            }
        }
    }

    // 2. KV Norm+RoPE (L24): ALL 16 served B values at exact counts (sum = 8,977)
    {
        const hdr_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const int B_len = pos_arr_shape[0];\n    else");
        defer allocator.free(hdr_part);
        const pos_part = "const int pos = pos_arr[0] + t;\n";
        const mid_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "return header ++ \"\\n\" ++");
        defer allocator.free(mid_part);
        const tail_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "++ \"\\n\" ++ pos_decl ++ \"\\n\" ++");
        defer allocator.free(tail_part);
        const src = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}\n{s}\n", .{ hdr_part, mid_part, pos_part, tail_part });
        defer allocator.free(src);

        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        const KvCase = struct { b: u32, calls: u64, tag: []const u8 };
        const kv_cases = [_]KvCase{
            .{ .b = 1, .calls = 3300, .tag = "L24_kv_b1" },
            .{ .b = 2, .calls = 1815, .tag = "L24_kv_b2" },
            .{ .b = 3, .calls = 1630, .tag = "L24_kv_b3" },
            .{ .b = 4, .calls = 1062, .tag = "L24_kv_b4" },
            .{ .b = 5, .calls = 600, .tag = "L24_kv_b5" },
            .{ .b = 6, .calls = 260, .tag = "L24_kv_b6" },
            .{ .b = 7, .calls = 145, .tag = "L24_kv_b7" },
            .{ .b = 8, .calls = 95, .tag = "L24_kv_b8" },
            .{ .b = 9, .calls = 10, .tag = "L24_kv_b9" },
            .{ .b = 10, .calls = 10, .tag = "L24_kv_b10" },
            .{ .b = 11, .calls = 10, .tag = "L24_kv_b11" },
            .{ .b = 12, .calls = 10, .tag = "L24_kv_b12" },
            .{ .b = 32, .calls = 10, .tag = "L24_kv_b32" },
            .{ .b = 49, .calls = 5, .tag = "L24_kv_b49" },
            .{ .b = 1279, .calls = 10, .tag = "L24_kv_b1279" },
            .{ .b = 2048, .calls = 5, .tag = "L24_kv_b2048" },
        };
        var kn = try allocInput(ctx, &.{128}, .bfloat16);
        defer kn.deinit();
        fillBf16(kn.slice(u16), 0xC210, 1.0);
        var pos_arr = try allocInput(ctx, &.{2}, .int32);
        defer pos_arr.deinit();
        var fmeta = try allocInput(ctx, &.{2}, .float32);
        defer fmeta.deinit();
        fmeta.slice(f32)[0] = eps;
        fmeta.slice(f32)[1] = @floatCast(@log(@as(f64, theta)));

        for (kv_cases) |kc| {
            const b_len = kc.b;
            var kv = try allocInput(ctx, &.{ 1, @intCast(b_len), 512 }, .bfloat16);
            defer kv.deinit();
            var ko_v1 = try allocGuarded(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16, false);
            defer ko_v1.deinit();
            var vo_v1 = try allocGuarded(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16, false);
            defer vo_v1.deinit();
            var ko_v2 = try allocGuarded(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16, true);
            defer ko_v2.deinit();
            var vo_v2 = try allocGuarded(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16, true);
            defer vo_v2.deinit();

            fillBf16(kv.slice(u16), 0xC200 + b_len, 0.5);
            pos_arr.slice(i32)[0] = 317;
            pos_arr.slice(i32)[1] = @intCast(b_len);

            const ins = [_]qs.Tensor{ kv.t, kn.t, pos_arr.t, fmeta.t };
            const outs = [_]qs.Tensor{ ko_v1.t, vo_v1.t };
            var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_kv_norm_rope", simd_hdr, src, &.{ "kv", "k_norm", "pos_arr", "fmeta" }, &.{ "k_out", "v_out" }, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "TRAD", .value = .{ .int = 0 } },
            }, &ins, &outs);
            defer v1.deinit(allocator);

            const spec: dflash2.KvNormRopeSpec = .{ .b_len = b_len, .eps = eps, .rope_theta = theta };
            _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 32, b_len, 4 }, .{ 32, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeKvNormRopeWithPso(&enc, pso_v2, spec, kv.t, kn.t, pos_arr.t, ko_v2.t, vo_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const pairs = [_]harness.OutputPair{
                .{ .name = "k_out", .v1 = ko_v1.gt, .v2 = ko_v2.gt },
                .{ .name = "v_out", .v1 = vo_v1.gt, .v2 = vo_v2.gt },
            };
            try harness.verifyAllOutputsExact(&pairs, kc.tag);

            if (b_len == 1) {
                const MCtx = struct { spec: dflash2.KvNormRopeSpec, kv: qs.Tensor, kn: qs.Tensor, pa: qs.Tensor, ko: qs.Tensor, vo: qs.Tensor };
                try harness.runGpuMutantSuite(
                    MCtx,
                    allocator,
                    ctx,
                    "L24_kv_norm_rope",
                    dflash2.kv_norm_rope_bundle.fn_name_z,
                    dflash2.kv_norm_rope_bundle.msl_source.?,
                    dflash2.kv_norm_rope_bundle.math_mode,
                    &pairs,
                    &.{.{
                        .patch = .{
                            .name = "kv_rope_pos_shift",
                            .site_class = .indexing,
                            .needle = "const int pos = b.qs__op_pos_arr[0] + t;",
                            .replacement = "const int pos = b.qs__op_pos_arr[0] + t + 7;",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                        .unchanged_outputs = &.{1},
                    }},
                    .{ .spec = spec, .kv = kv.t, .kn = kn.t, .pa = pos_arr.t, .ko = ko_v2.t, .vo = vo_v2.t },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeKvNormRopeWithPso(&enc, pso, m.spec, m.kv, m.kn, m.pa, m.ko, m.vo);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
            }

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, b: u32 };
                const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.KvNormRopeSpec, kv: qs.Tensor, kn: qs.Tensor, pa: qs.Tensor, ko: qs.Tensor, vo: qs.Tensor };
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, 24, kc.tag, kc.calls, dflash2.kv_norm_rope_bundle, &pairs,
                    V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .b = b_len },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 32, c.b, 4 }, .{ 32, 1, 1 }, t); } }.f,
                    V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .kv = kv.t, .kn = kn.t, .pa = pos_arr.t, .ko = ko_v2.t, .vo = vo_v2.t },
                    struct { fn f(c: V2C, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeKvNormRopeWithPso(&enc, c.pso, c.spec, c.kv, c.kn, c.pa, c.ko, c.vo);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }
        }
    }

    // 3. QKV Norm+RoPE (L65): served Q in {8, 4, 2, 3} with served templates (no B template)
    {
        const p_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const float pos = float(pos_arr[bi] + t);\n    else");
        defer allocator.free(p_part);
        const b_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const float pos = float(pos_arr[0] + t);\n    ;\n\n    const body =");
        defer allocator.free(b_part);
        const src = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ p_part, b_part });
        defer allocator.free(src);

        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_bundle);
        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        var qn = try allocInput(ctx, &.{128}, .bfloat16);
        defer qn.deinit();
        var kn = try allocInput(ctx, &.{128}, .bfloat16);
        defer kn.deinit();
        var pos_arr = try allocInput(ctx, &.{1}, .int32);
        defer pos_arr.deinit();
        var fmeta = try allocInput(ctx, &.{2}, .float32);
        defer fmeta.deinit();
        fillBf16(qn.slice(u16), 0xC302, 1.0);
        fillBf16(kn.slice(u16), 0xC303, 1.0);
        pos_arr.slice(i32)[0] = 512;
        fmeta.slice(f32)[0] = eps;
        fmeta.slice(f32)[1] = @floatCast(@log(@as(f64, theta)));

        const QkvCase = struct { q: u32, calls: u64, tag: []const u8 };
        const qkv_cases = [_]QkvCase{
            .{ .q = 8, .calls = 1807, .tag = "L65_qkv_q8" },
            .{ .q = 4, .calls = 460, .tag = "L65_qkv_q4" },
            .{ .q = 2, .calls = 60, .tag = "L65_qkv_q2" },
            .{ .q = 3, .calls = 60, .tag = "L65_qkv_q3" },
        };
        for (qkv_cases) |qc| {
            const q_len = qc.q;
            var qkv = try allocInput(ctx, &.{ 1, @intCast(q_len), 2560 }, .bfloat16);
            defer qkv.deinit();
            fillBf16(qkv.slice(u16), 0xC301 + q_len, 0.5);
            var qo_v1 = try allocGuarded(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16, false);
            defer qo_v1.deinit();
            var ko_v1 = try allocGuarded(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16, false);
            defer ko_v1.deinit();
            var vo_v1 = try allocGuarded(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16, false);
            defer vo_v1.deinit();
            var qo_v2 = try allocGuarded(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16, true);
            defer qo_v2.deinit();
            var ko_v2 = try allocGuarded(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16, true);
            defer ko_v2.deinit();
            var vo_v2 = try allocGuarded(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16, true);
            defer vo_v2.deinit();

            const ins = [_]qs.Tensor{ qkv.t, qn.t, kn.t, pos_arr.t, fmeta.t };
            const outs = [_]qs.Tensor{ qo_v1.t, ko_v1.t, vo_v1.t };
            var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_qkv_norm_rope", simd_hdr, src, &.{ "qkv", "q_norm", "k_norm", "pos_arr", "fmeta" }, &.{ "q_out", "k_out", "v_out" }, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "TRAD", .value = .{ .int = 0 } },
            }, &ins, &outs);
            defer v1.deinit(allocator);

            const spec: dflash2.QkvNormRopeSpec = .{ .q_len = q_len, .eps = eps, .rope_theta = theta };
            _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 32, q_len, 20 }, .{ 32, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeQkvNormRopeWithPso(&enc, pso_v2, spec, qkv.t, qn.t, kn.t, pos_arr.t, qo_v2.t, ko_v2.t, vo_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const pairs = [_]harness.OutputPair{
                .{ .name = "q_out", .v1 = qo_v1.gt, .v2 = qo_v2.gt },
                .{ .name = "k_out", .v1 = ko_v1.gt, .v2 = ko_v2.gt },
                .{ .name = "v_out", .v1 = vo_v1.gt, .v2 = vo_v2.gt },
            };
            try harness.verifyAllOutputsExact(&pairs, qc.tag);

            if (q_len == 8) {
                const MCtx = struct { spec: dflash2.QkvNormRopeSpec, qkv: qs.Tensor, qn: qs.Tensor, kn: qs.Tensor, pa: qs.Tensor, qo: qs.Tensor, ko: qs.Tensor, vo: qs.Tensor };
                try harness.runGpuMutantSuite(
                    MCtx,
                    allocator,
                    ctx,
                    "L65_qkv_norm_rope",
                    dflash2.qkv_norm_rope_bundle.fn_name_z,
                    dflash2.qkv_norm_rope_bundle.msl_source.?,
                    dflash2.qkv_norm_rope_bundle.math_mode,
                    &pairs,
                    &.{.{
                        .patch = .{
                            .name = "qkv_rope_pos_shift",
                            .site_class = .indexing,
                            .needle = "pos_i = b.qs__op_pos_arr[bi] + (qs_i32)t;",
                            .replacement = "pos_i = b.qs__op_pos_arr[bi] + (qs_i32)t + 7;",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 }},
                        .unchanged_outputs = &.{2},
                    }},
                    .{ .spec = spec, .qkv = qkv.t, .qn = qn.t, .kn = kn.t, .pa = pos_arr.t, .qo = qo_v2.t, .ko = ko_v2.t, .vo = vo_v2.t },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeQkvNormRopeWithPso(&enc, pso, m.spec, m.qkv, m.qn, m.kn, m.pa, m.qo, m.ko, m.vo);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
            }

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, q: u32 };
                const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.QkvNormRopeSpec, qkv: qs.Tensor, qn: qs.Tensor, kn: qs.Tensor, pa: qs.Tensor, qo: qs.Tensor, ko: qs.Tensor, vo: qs.Tensor };
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, 65, qc.tag, qc.calls, dflash2.qkv_norm_rope_bundle, &pairs,
                    V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .q = q_len },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 32, c.q, 20 }, .{ 32, 1, 1 }, t); } }.f,
                    V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .qkv = qkv.t, .qn = qn.t, .kn = kn.t, .pa = pos_arr.t, .qo = qo_v2.t, .ko = ko_v2.t, .vo = vo_v2.t },
                    struct { fn f(c: V2C, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeQkvNormRopeWithPso(&enc, c.pso, c.spec, c.qkv, c.qn, c.kn, c.pa, c.qo, c.ko, c.vo);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }
        }
    }

    // 4. SwiGLU (L66): served B in {8, 4, 2, 3} with served templates (no B template)
    {
        const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_SWIGLU_SOURCE:");
        defer allocator.free(src);
        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.swiglu_bundle);
        const SwCase = struct { b: u32, calls: u64, tag: []const u8 };
        const sw_cases = [_]SwCase{
            .{ .b = 8, .calls = 1807, .tag = "L66_swiglu_b8" },
            .{ .b = 4, .calls = 460, .tag = "L66_swiglu_b4" },
            .{ .b = 2, .calls = 60, .tag = "L66_swiglu_b2" },
            .{ .b = 3, .calls = 60, .tag = "L66_swiglu_b3" },
        };
        for (sw_cases) |sc| {
            const b_len = sc.b;
            var gu = try allocInput(ctx, &.{ 1, @intCast(b_len), 12288 }, .bfloat16);
            defer gu.deinit();
            var a_v1 = try allocGuarded(ctx, &.{ 1, @intCast(b_len), 6144 }, .bfloat16, false);
            defer a_v1.deinit();
            var a_v2 = try allocGuarded(ctx, &.{ 1, @intCast(b_len), 6144 }, .bfloat16, true);
            defer a_v2.deinit();
            fillBf16(gu.slice(u16), 0xC401 + b_len, 1.5);
            const ins = [_]qs.Tensor{gu.t};
            const outs = [_]qs.Tensor{a_v1.t};
            var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_swiglu", "", src, &.{"gu"}, &.{"act"}, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "I", .value = .{ .int = 6144 } },
            }, &ins, &outs);
            defer v1.deinit(allocator);
            _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ b_len * 6144, 1, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeSwigluWithPso(&enc, pso_v2, b_len, gu.t, a_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{.{ .name = sc.tag, .v1 = a_v1.gt, .v2 = a_v2.gt }}, sc.tag);

            if (b_len == 8) {
                const MCtx = struct { b: u32, gu: qs.Tensor, act: qs.Tensor };
                try harness.runGpuMutantSuite(
                    MCtx,
                    allocator,
                    ctx,
                    "L66_swiglu",
                    dflash2.swiglu_bundle.fn_name_z,
                    dflash2.swiglu_bundle.msl_source.?,
                    dflash2.swiglu_bundle.math_mode,
                    &.{.{ .name = "act", .v1 = a_v1.gt, .v2 = a_v2.gt }},
                    &.{.{
                        .patch = .{
                            .name = "swiglu_exp_sign",
                            .site_class = .sign_or_scale,
                            .needle = "return (g / (1.0f + qs_exp_f32(-g))) * u;",
                            .replacement = "return (g / (1.0f + qs_exp_f32(g))) * u;",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    }},
                    .{ .b = b_len, .gu = gu.t, .act = a_v2.t },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeSwigluWithPso(&enc, pso, m.b, m.gu, m.act);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
            }

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, b: u32 };
                const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, b: u32, gu: qs.Tensor, act: qs.Tensor };
                const a_pairs = [_]harness.OutputPair{.{ .name = sc.tag, .v1 = a_v1.gt, .v2 = a_v2.gt }};
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, 66, sc.tag, sc.calls, dflash2.swiglu_bundle, &a_pairs,
                    V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .b = b_len },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ c.b * 6144, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                    V2C{ .ctx = ctx, .pso = pso_v2, .b = b_len, .gu = gu.t, .act = a_v2.t },
                    struct { fn f(c: V2C, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeSwigluWithPso(&enc, c.pso, c.b, c.gu, c.act);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }
        }
    }

    // 5. Split-K Attention Part (L64 + L371 SP) & Merge (L63): ALL 10 served (Q, splits) + splits=1 SP
    {
        const p_pro = try extractZigMultilineAfter(allocator, v1_dflash2_zig, ".single, .single_dep =>");
        defer allocator.free(p_pro);
        const p_body = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const body =");
        defer allocator.free(p_body);
        const p_epi_sp = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const epilogue = if (single_pass) (if (is_batch)\n        \\\\\n        \\\\if (row_ok) {\n        \\\\  const size_t at = (size_t(bi) * Q_LEN + size_t(fm)) * HQ + head;\n        \\\\  const bool has_s = row_sum > 0.0f;\n        \\\\  for (int db = 0; db < D / 8; ++db) {\n        \\\\    const float o0 = acc[db].thread_elements()[0];\n        \\\\    const float o1 = acc[db].thread_elements()[1];\n        \\\\    out[at * D + db * 8 + fn] = T(has_s ? (o0 / row_sum) : 0.0f);\n        \\\\    out[at * D + db * 8 + fn + 1] = T(has_s ? (o1 / row_sum) : 0.0f);\n        \\\\  }\n        \\\\}\n    else");
        defer allocator.free(p_epi_sp);
        const p_epi_mp = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const size_t at = ((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(fm)) * HQ + head;\n        \\\\  for (int db = 0; db < D / 8; ++db) {\n        \\\\    part[at * D + db * 8 + fn] = acc[db].thread_elements()[0];\n        \\\\    part[at * D + db * 8 + fn + 1] = acc[db].thread_elements()[1];\n        \\\\  }\n        \\\\  if (fn == 0) {\n        \\\\    ml[at * 2] = row_max;\n        \\\\    ml[at * 2 + 1] = row_sum;\n        \\\\  }\n        \\\\}\n    else");
        defer allocator.free(p_epi_mp);
        const src_mp = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}\n", .{ p_pro, p_body, p_epi_mp });
        defer allocator.free(src_mp);
        const src_sp = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}\n", .{ p_pro, p_body, p_epi_sp });
        defer allocator.free(src_sp);
        const src_merge = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_ATTN_MERGE_SOURCE:");
        defer allocator.free(src_merge);

        const pso_part = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_bundle);
        const pso_sp = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_sp_bundle);
        const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);

        // 5a. L371 Single-Pass (`splits == 1`, Q=8, ctx_len=16, cap=32) + f64 SDPA oracle + sentinel mutant
        {
            const q_len: u32 = 8;
            const ctx_len: u32 = 16;
            const cap: u32 = 32;
            const sk = try dflash2.planAttnSplits(ctx_len + q_len, 0);
            try std.testing.expectEqual(@as(u32, 1), sk.splits);

            var q = try allocInput(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16);
            defer q.deinit();
            var kb = try allocInput(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
            defer kb.deinit();
            var vb = try allocInput(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
            defer vb.deinit();
            var k_ctx = try allocInput(ctx, &.{ 1, 2, @intCast(cap), 128 }, .bfloat16);
            defer k_ctx.deinit();
            var v_ctx = try allocInput(ctx, &.{ 1, 2, @intCast(cap), 128 }, .bfloat16);
            defer v_ctx.deinit();
            var meta = try allocInput(ctx, &.{5}, .int32);
            defer meta.deinit();
            var out_v1 = try allocGuarded(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16, false);
            defer out_v1.deinit();
            var out_v2 = try allocGuarded(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16, true);
            defer out_v2.deinit();

            fillBf16(q.slice(u16), 0xC501, 0.3);
            fillBf16(kb.slice(u16), 0xC502, 0.3);
            fillBf16(vb.slice(u16), 0xC503, 0.3);
            fillBf16(k_ctx.slice(u16), 0xC504, 0.3);
            fillBf16(v_ctx.slice(u16), 0xC505, 0.3);
            meta.slice(i32)[0] = 20;
            meta.slice(i32)[1] = @intCast(ctx_len);
            meta.slice(i32)[2] = @intCast(cap);
            meta.slice(i32)[3] = @intCast(sk.kps);
            meta.slice(i32)[4] = 2048;

            const ins = [_]qs.Tensor{ q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t };
            const outs = [_]qs.Tensor{out_v1.t};
            var v1_sp = try compileV1Custom(allocator, ctx, "msv_q4dflash2_attn_sp", attn_hdr, src_sp, &.{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" }, &.{"out"}, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "IS_CAUSAL", .value = .{ .int = 1 } },
            }, &ins, &outs);
            defer v1_sp.deinit(allocator);

            const spec: dflash2.AttnPartSpec = .{ .q_len = q_len, .cap = cap, .splits = 1, .is_causal = true };
            _ = try dispatchV1Custom(ctx, &v1_sp, &ins, &outs, .{ 256, 2, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeAttnPartSpWithPso(&enc, pso_sp, spec, q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t, out_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{.{ .name = "L371_attn_sp", .v1 = out_v1.gt, .v2 = out_v2.gt }}, "L371_attn_sp");

            // f64 SDPA oracle for head 0, row 0, dim 0
            var scores: [24]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            const scale: f64 = 1.0 / @sqrt(128.0);
            for (0..17) |key| {
                var dot: f64 = 0.0;
                for (0..128) |dd| {
                    const qv: f64 = bf16BitsToF32(q.slice(u16)[dd]);
                    const kv_val: f64 = if (key < ctx_len)
                        bf16BitsToF32(k_ctx.slice(u16)[((20 + key) % cap) * 128 + dd])
                    else
                        bf16BitsToF32(kb.slice(u16)[(key - ctx_len) * 128 + dd]);
                    dot += qv * kv_val;
                }
                scores[key] = dot * scale;
                if (scores[key] > max_s) max_s = scores[key];
            }
            var sum_e: f64 = 0.0;
            var acc_v: f64 = 0.0;
            for (0..17) |key| {
                const e = @exp(scores[key] - max_s);
                sum_e += e;
                const vv: f64 = if (key < ctx_len)
                    bf16BitsToF32(v_ctx.slice(u16)[((20 + key) % cap) * 128])
                else
                    bf16BitsToF32(vb.slice(u16)[(key - ctx_len) * 128]);
                acc_v += e * vv;
            }
            try std.testing.expect(@abs(bf16BitsToF32(out_v2.slice(u16)[0]) - acc_v / sum_e) <= 0.02);

            const MCtx = struct { spec: dflash2.AttnPartSpec, q: qs.Tensor, kb: qs.Tensor, vb: qs.Tensor, kc: qs.Tensor, vc: qs.Tensor, m: qs.Tensor, o: qs.Tensor };
            try harness.runGpuMutantSuite(
                MCtx,
                allocator,
                ctx,
                "L371_attn_sp",
                dflash2.attn_part_sp_bundle.fn_name_z,
                dflash2.attn_part_sp_bundle.msl_source.?,
                dflash2.attn_part_sp_bundle.math_mode,
                &.{.{ .name = "out", .v1 = out_v1.gt, .v2 = out_v2.gt }},
                &.{.{
                    .patch = .{
                        .name = "attn_sp_qscale",
                        .site_class = .sign_or_scale,
                        .needle = "const float qscale = rsqrt(float(D)) * LOG2E;",
                        .replacement = "const float qscale = rsqrt(float(D)) * LOG2E * 0.5f;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                }},
                .{ .spec = spec, .q = q.t, .kb = kb.t, .vb = vb.t, .kc = k_ctx.t, .vc = v_ctx.t, .m = meta.t, .o = out_v2.t },
                struct {
                    fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                        var cb = try c.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeAttnPartSpWithPso(&enc, pso, m.spec, m.q, m.kb, m.vb, m.kc, m.vc, m.m, m.o);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run,
            );

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.AttnPartSpec, q: qs.Tensor, kb: qs.Tensor, vb: qs.Tensor, kc: qs.Tensor, vc: qs.Tensor, m: qs.Tensor, o: qs.Tensor };
                const sp_pairs = [_]harness.OutputPair{.{ .name = "L371_attn_sp", .v1 = out_v1.gt, .v2 = out_v2.gt }};
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, 371, "L371_attn_sp_q8", 2, dflash2.attn_part_sp_bundle, &sp_pairs,
                    V1C{ .ctx = ctx, .v1 = &v1_sp, .ins = &ins, .outs = &outs },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 256, 2, 1 }, .{ 256, 1, 1 }, t); } }.f,
                    V2C{ .ctx = ctx, .pso = pso_sp, .spec = spec, .q = q.t, .kb = kb.t, .vb = vb.t, .kc = k_ctx.t, .vc = v_ctx.t, .m = meta.t, .o = out_v2.t },
                    struct { fn f(c: V2C, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeAttnPartSpWithPso(&enc, c.pso, c.spec, c.q, c.kb, c.vb, c.kc, c.vc, c.m, c.o);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }
        }

        // 5b. ALL 10 served (Q, splits) pairs for L64 attn_part & L63 attn_merge (sum = 2,389 each)
        // Includes Q=2,3,4 (row_ok=false lanes), splits=2..4 (start of req), and splits=44,45 (n>2048 window-mask + merge s_sp==0 skip!)
        const AttnCase = struct { q: u32, ctx_len: u32, cap: u32, want_splits: u32, calls: u64, p_tag: []const u8, m_tag: []const u8 };
        const attn_cases = [_]AttnCase{
            .{ .q = 8, .ctx_len = 2048, .cap = 2048, .want_splits = 43, .calls = 1742, .p_tag = "L64_part_q8_s43", .m_tag = "L63_merge_q8_s43" },
            .{ .q = 4, .ctx_len = 2080, .cap = 2112, .want_splits = 44, .calls = 250, .p_tag = "L64_part_q4_s44", .m_tag = "L63_merge_q4_s44" },
            .{ .q = 4, .ctx_len = 2128, .cap = 2176, .want_splits = 45, .calls = 200, .p_tag = "L64_part_q4_s45", .m_tag = "L63_merge_q4_s45" },
            .{ .q = 2, .ctx_len = 2048, .cap = 2048, .want_splits = 43, .calls = 60, .p_tag = "L64_part_q2_s43", .m_tag = "L63_merge_q2_s43" },
            .{ .q = 3, .ctx_len = 2080, .cap = 2112, .want_splits = 44, .calls = 50, .p_tag = "L64_part_q3_s44", .m_tag = "L63_merge_q3_s44" },
            .{ .q = 8, .ctx_len = 80, .cap = 2048, .want_splits = 3, .calls = 30, .p_tag = "L64_part_q8_s3", .m_tag = "L63_merge_q8_s3" },
            .{ .q = 8, .ctx_len = 112, .cap = 2048, .want_splits = 4, .calls = 30, .p_tag = "L64_part_q8_s4", .m_tag = "L63_merge_q8_s4" },
            .{ .q = 3, .ctx_len = 112, .cap = 2048, .want_splits = 4, .calls = 10, .p_tag = "L64_part_q3_s4", .m_tag = "L63_merge_q3_s4" },
            .{ .q = 4, .ctx_len = 2048, .cap = 2048, .want_splits = 43, .calls = 10, .p_tag = "L64_part_q4_s43", .m_tag = "L63_merge_q4_s43" },
            .{ .q = 8, .ctx_len = 40, .cap = 2048, .want_splits = 2, .calls = 7, .p_tag = "L64_part_q8_s2", .m_tag = "L63_merge_q8_s2" },
        };

        for (attn_cases, 0..) |ac, ci| {
            const sk = try dflash2.planAttnSplits(ac.ctx_len + ac.q, 0);
            try std.testing.expectEqual(ac.want_splits, sk.splits);
            const rows: u32 = ac.q * 16;

            var q = try allocInput(ctx, &.{ 1, 16, @intCast(ac.q), 128 }, .bfloat16);
            defer q.deinit();
            var kb = try allocInput(ctx, &.{ 1, 2, @intCast(ac.q), 128 }, .bfloat16);
            defer kb.deinit();
            var vb = try allocInput(ctx, &.{ 1, 2, @intCast(ac.q), 128 }, .bfloat16);
            defer vb.deinit();
            var k_ctx = try allocInput(ctx, &.{ 1, 2, @intCast(ac.cap), 128 }, .bfloat16);
            defer k_ctx.deinit();
            var v_ctx = try allocInput(ctx, &.{ 1, 2, @intCast(ac.cap), 128 }, .bfloat16);
            defer v_ctx.deinit();
            var meta = try allocInput(ctx, &.{5}, .int32);
            defer meta.deinit();
            var part_v1 = try allocGuarded(ctx, &.{ @intCast(sk.splits), @intCast(rows), 128 }, .float32, false);
            defer part_v1.deinit();
            var ml_v1 = try allocGuarded(ctx, &.{ @intCast(sk.splits), @intCast(rows), 2 }, .float32, false);
            defer ml_v1.deinit();
            var part_v2 = try allocGuarded(ctx, &.{ @intCast(sk.splits), @intCast(rows), 128 }, .float32, true);
            defer part_v2.deinit();
            var ml_v2 = try allocGuarded(ctx, &.{ @intCast(sk.splits), @intCast(rows), 2 }, .float32, true);
            defer ml_v2.deinit();
            var out_v1 = try allocGuarded(ctx, &.{ 1, @intCast(ac.q), 2048 }, .bfloat16, false);
            defer out_v1.deinit();
            var out_v2 = try allocGuarded(ctx, &.{ 1, @intCast(ac.q), 2048 }, .bfloat16, true);
            defer out_v2.deinit();

            fillBf16(q.slice(u16), 0xC601 + ci, 0.25);
            fillBf16(kb.slice(u16), 0xC602 + ci, 0.25);
            fillBf16(vb.slice(u16), 0xC603 + ci, 0.25);
            fillBf16(k_ctx.slice(u16), 0xC604 + ci, 0.25);
            fillBf16(v_ctx.slice(u16), 0xC605 + ci, 0.25);
            meta.slice(i32)[0] = @intCast((777 + ci * 13) % ac.cap);
            meta.slice(i32)[1] = @intCast(ac.ctx_len);
            meta.slice(i32)[2] = @intCast(ac.cap);
            meta.slice(i32)[3] = @intCast(sk.kps);
            meta.slice(i32)[4] = 2048;

            const p_ins = [_]qs.Tensor{ q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t };
            const p_outs = [_]qs.Tensor{ part_v1.t, ml_v1.t };
            var v1_part = try compileV1Custom(allocator, ctx, "msv_q4dflash2_attn_part", attn_hdr, src_mp, &.{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" }, &.{ "part", "ml" }, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "IS_CAUSAL", .value = .{ .int = 1 } },
            }, &p_ins, &p_outs);
            defer v1_part.deinit(allocator);

            const m_ins = [_]qs.Tensor{ part_v1.t, ml_v1.t };
            const m_outs = [_]qs.Tensor{out_v1.t};
            var v1_merge = try compileV1Custom(allocator, ctx, "msv_q4dflash2_attn_merge", "", src_merge, &.{ "part", "ml" }, &.{"out"}, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "D", .value = .{ .int = 128 } },
            }, &m_ins, &m_outs);
            defer v1_merge.deinit(allocator);

            const p_spec: dflash2.AttnPartSpec = .{ .q_len = ac.q, .cap = ac.cap, .splits = sk.splits, .is_causal = true };
            const m_spec: dflash2.AttnMergeSpec = .{ .splits = sk.splits, .rows = rows };
            _ = try dispatchV1Custom(ctx, &v1_part, &p_ins, &p_outs, .{ sk.splits * 256, 2, 1 }, .{ 256, 1, 1 }, false);
            _ = try dispatchV1Custom(ctx, &v1_merge, &m_ins, &m_outs, .{ 128, rows, 1 }, .{ 128, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeAttnPartWithPso(&enc, pso_part, p_spec, q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t, part_v2.t, ml_v2.t);
                enc.memoryBarrierBuffers();
                try dflash2.encodeAttnMergeWithPso(&enc, pso_merge, m_spec, part_v2.t, ml_v2.t, out_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const p_pairs = [_]harness.OutputPair{
                .{ .name = "part", .v1 = part_v1.gt, .v2 = part_v2.gt },
                .{ .name = "ml", .v1 = ml_v1.gt, .v2 = ml_v2.gt },
            };
            try harness.verifyAllOutputsExact(&p_pairs, ac.p_tag);
            try harness.verifyAllOutputsExact(&.{.{ .name = ac.m_tag, .v1 = out_v1.gt, .v2 = out_v2.gt }}, ac.m_tag);

            // Confirm splits==45 genuinely exercised whole-split window masking (row_sum == 0 on split 0)
            if (sk.splits == 45) {
                try std.testing.expectEqual(@as(f32, 0.0), ml_v2.slice(f32)[1]);
            }

            if (ci == 0) {
                const PMCtx = struct { spec: dflash2.AttnPartSpec, q: qs.Tensor, kb: qs.Tensor, vb: qs.Tensor, kc: qs.Tensor, vc: qs.Tensor, m: qs.Tensor, p: qs.Tensor, ml: qs.Tensor };
                try harness.runGpuMutantSuite(
                    PMCtx,
                    allocator,
                    ctx,
                    "L64_attn_part",
                    dflash2.attn_part_bundle.fn_name_z,
                    dflash2.attn_part_bundle.msl_source.?,
                    dflash2.attn_part_bundle.math_mode,
                    &p_pairs,
                    &.{.{
                        .patch = .{
                            .name = "attn_part_qscale",
                            .site_class = .sign_or_scale,
                            .needle = "const float qscale = rsqrt(float(D)) * LOG2E;",
                            .replacement = "const float qscale = rsqrt(float(D)) * LOG2E * 0.5f;",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 }},
                    }},
                    .{ .spec = p_spec, .q = q.t, .kb = kb.t, .vb = vb.t, .kc = k_ctx.t, .vc = v_ctx.t, .m = meta.t, .p = part_v2.t, .ml = ml_v2.t },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: PMCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeAttnPartWithPso(&enc, pso, m.spec, m.q, m.kb, m.vb, m.kc, m.vc, m.m, m.p, m.ml);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
                // Re-populate part_v2/ml_v2 cleanly before running merge mutant
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeAttnPartWithPso(&enc, pso_part, p_spec, q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t, part_v2.t, ml_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const MMCtx = struct { spec: dflash2.AttnMergeSpec, p: qs.Tensor, ml: qs.Tensor, o: qs.Tensor };
                try harness.runGpuMutantSuite(
                    MMCtx,
                    allocator,
                    ctx,
                    "L63_attn_merge",
                    dflash2.attn_merge_bundle.fn_name_z,
                    dflash2.attn_merge_bundle.msl_source.?,
                    dflash2.attn_merge_bundle.math_mode,
                    &.{.{ .name = "out", .v1 = out_v1.gt, .v2 = out_v2.gt }},
                    &.{.{
                        .patch = .{
                            .name = "attn_merge_bias",
                            .site_class = .reduction,
                            .needle = "num += ctx.qs__op_part[off * 128ull + (qs_u64)col] * w;",
                            .replacement = "num += ctx.qs__op_part[off * 128ull + (qs_u64)col] * w + 0.25f;",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    }},
                    .{ .spec = m_spec, .p = part_v2.t, .ml = ml_v2.t, .o = out_v2.t },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MMCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeAttnMergeWithPso(&enc, pso, m.spec, m.p, m.ml, m.o);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
            }

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                const V2PC = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.AttnPartSpec, q: qs.Tensor, kb: qs.Tensor, vb: qs.Tensor, kc: qs.Tensor, vc: qs.Tensor, m: qs.Tensor, p: qs.Tensor, ml: qs.Tensor };
                const V2MC = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.AttnMergeSpec, p: qs.Tensor, ml: qs.Tensor, o: qs.Tensor };
                const m_pairs = [_]harness.OutputPair{.{ .name = ac.m_tag, .v1 = out_v1.gt, .v2 = out_v2.gt }};
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, 64, ac.p_tag, ac.calls, dflash2.attn_part_bundle, &p_pairs,
                    V1C{ .ctx = ctx, .v1 = &v1_part, .ins = &p_ins, .outs = &p_outs, .g = .{ sk.splits * 256, 2, 1 }, .tg = .{ 256, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2PC{ .ctx = ctx, .pso = pso_part, .spec = p_spec, .q = q.t, .kb = kb.t, .vb = vb.t, .kc = k_ctx.t, .vc = v_ctx.t, .m = meta.t, .p = part_v2.t, .ml = ml_v2.t },
                    struct { fn f(c: V2PC, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeAttnPartWithPso(&enc, c.pso, c.spec, c.q, c.kb, c.vb, c.kc, c.vc, c.m, c.p, c.ml);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );

                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, 63, ac.m_tag, ac.calls, dflash2.attn_merge_bundle, &m_pairs,
                    V1C{ .ctx = ctx, .v1 = &v1_merge, .ins = &m_ins, .outs = &m_outs, .g = .{ 128, rows, 1 }, .tg = .{ 128, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2MC{ .ctx = ctx, .pso = pso_merge, .spec = m_spec, .p = part_v2.t, .ml = ml_v2.t, .o = out_v2.t },
                    struct { fn f(c: V2MC, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeAttnMergeWithPso(&enc, c.pso, c.spec, c.p, c.ml, c.o);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }
        }
    }

    // 6. Selector: Edges Probs (L117), Scatter Probs (L172), Sampled Select (L174), Overlap Verdict
    {
        const k_sel: u32 = 16;
        // Timing uses the full served 248,320-row pred/succ tables (~127 MiB each) so SLC/L2 cache pressure
        // matches production; parity uses 1,024 rows to keep non-timed checks fast.
        const cb_vocab: u32 = if (do_timing) 248320 else 1024;
        var pred = try allocInput(ctx, &.{ @intCast(cb_vocab), 256 }, .bfloat16);
        defer pred.deinit();
        var succ = try allocInput(ctx, &.{ @intCast(cb_vocab), 256 }, .bfloat16);
        defer succ.deinit();
        fillBf16(pred.slice(u16), 0xC704, 0.3);
        fillBf16(succ.slice(u16), 0xC705, 0.3);

        // 6a. L117 edges_probs: ALL 4 served R values {7, 1, 2, 3} (sum = 369) + TRUE_MASS=1 parity
        {
            const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_EDGES_PROBS_SOURCE:");
            defer allocator.free(src);
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_bundle);
            const EdgeCase = struct { r: u32, calls: u64, tag: []const u8 };
            const edge_cases = [_]EdgeCase{
                .{ .r = 7, .calls = 363, .tag = "L117_edges_r7" },
                .{ .r = 1, .calls = 2, .tag = "L117_edges_r1" },
                .{ .r = 2, .calls = 2, .tag = "L117_edges_r2" },
                .{ .r = 3, .calls = 2, .tag = "L117_edges_r3" },
            };
            var anchor = try allocInput(ctx, &.{1}, .int32);
            defer anchor.deinit();
            anchor.slice(i32)[0] = 42;

            for (edge_cases) |ec| {
                var cands = try allocInput(ctx, &.{@intCast(ec.r * k_sel)}, .int32);
                defer cands.deinit();
                var unary = try allocInput(ctx, &.{@intCast(ec.r * k_sel)}, .float32);
                defer unary.deinit();
                var hp = try allocInput(ctx, &.{ 1, @intCast(ec.r), 256 }, .bfloat16);
                defer hp.deinit();
                var probs_v1 = try allocGuarded(ctx, &.{ @intCast(ec.r), @intCast(k_sel), @intCast(k_sel) }, .float32, false);
                defer probs_v1.deinit();
                var probs_v2 = try allocGuarded(ctx, &.{ @intCast(ec.r), @intCast(k_sel), @intCast(k_sel) }, .float32, true);
                defer probs_v2.deinit();

                var s: u64 = 0xC701 + ec.r;
                for (cands.slice(i32)) |*cid| {
                    s = splitmix64(s +% 0x9E3779B97F4A7C15);
                    cid.* = @intCast(s % cb_vocab);
                }
                fillF32(unary.slice(f32), 0xC702 + ec.r, 2.5);
                for (unary.slice(f32)) |*uv| uv.* -= 3.5;
                if (ec.r == 3) {
                    // Exercise -INFINITY, NaN, and all-masked rows under served mlx_safe so any
                    // broken isfinite() folding is caught fail-closed (v2 == v1 == 0.0f).
                    const us = unary.slice(f32);
                    us[1 * k_sel + 0] = -std.math.inf(f32);
                    us[1 * k_sel + 1] = std.math.nan(f32);
                    for (0..k_sel) |jj| us[2 * k_sel + jj] = -std.math.inf(f32);
                }
                fillBf16(hp.slice(u16), 0xC703 + ec.r, 0.4);

                const ins = [_]qs.Tensor{ cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t };
                const outs = [_]qs.Tensor{probs_v1.t};

                inline for (.{ false, true }) |tm| {
                    if (!tm or ec.r == 7) {
                        var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_edges_probs", simd_hdr, src, &.{ "cands", "unary", "hp", "pred", "succ", "anchor" }, &.{"probs"}, &.{
                            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                            .{ .name = "K", .value = .{ .int = k_sel } },
                            .{ .name = "RANK", .value = .{ .int = 256 } },
                            .{ .name = "TRUE_MASS", .value = .{ .int = @intFromBool(tm) } },
                        }, &ins, &outs);
                        defer v1.deinit(allocator);
                        const spec: dflash2.EdgesProbsSpec = .{ .r = ec.r, .k_sel = k_sel, .vocab_size = cb_vocab, .true_mass = tm };
                        try probs_v1.gt.resetSentinel();
                        try probs_v2.gt.resetSentinel();
                        _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ k_sel * 32, ec.r, 1 }, .{ 32, 1, 1 }, false);
                        {
                            var cb = try ctx.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeEdgesProbsWithPso(&enc, pso_v2, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, probs_v2.t);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                        try harness.verifyAllOutputsExact(&.{.{ .name = ec.tag, .v1 = probs_v1.gt, .v2 = probs_v2.gt }}, ec.tag);
                        if (ec.r == 3) {
                            const ps = probs_v2.slice(f32);
                            for (0..k_sel) |pi| {
                                const r1 = (1 * k_sel + pi) * k_sel;
                                if (ps[r1 + 0] != 0.0 or ps[r1 + 1] != 0.0) return error.EdgesProbsInfNanGuardBroken;
                                const r2 = (2 * k_sel + pi) * k_sel;
                                for (0..k_sel) |jj| {
                                    if (ps[r2 + jj] != 0.0) return error.EdgesProbsAllMaskedGuardBroken;
                                }
                            }
                        }

                        if (!tm and ec.r == 7) {
                            const MCtx = struct { spec: dflash2.EdgesProbsSpec, c: qs.Tensor, u: qs.Tensor, hp: qs.Tensor, pr: qs.Tensor, su: qs.Tensor, an: qs.Tensor, out: qs.Tensor };
                            try harness.runGpuMutantSuite(
                                MCtx,
                                allocator,
                                ctx,
                                "L117_edges_probs",
                                dflash2.edges_probs_bundle.fn_name_z,
                                dflash2.edges_probs_bundle.msl_source.?,
                                dflash2.edges_probs_bundle.math_mode,
                                &.{.{ .name = "probs", .v1 = probs_v1.gt, .v2 = probs_v2.gt }},
                                &.{.{
                                    .patch = .{
                                        .name = "edges_sign",
                                        .site_class = .sign_or_scale,
                                        .needle = "if (lane == 0) sc[j] = b.qs__op_unary[t * K + j] + edge;",
                                        .replacement = "if (lane == 0) sc[j] = b.qs__op_unary[t * K + j] - edge;",
                                    },
                                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                                }},
                                .{ .spec = spec, .c = cands.t, .u = unary.t, .hp = hp.t, .pr = pred.t, .su = succ.t, .an = anchor.t, .out = probs_v2.t },
                                struct {
                                    fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                                        var cb = try c.beginCommandBuffer(false);
                                        var enc = try cb.beginCompute();
                                        try dflash2.encodeEdgesProbsWithPso(&enc, pso, m.spec, m.c, m.u, m.hp, m.pr, m.su, m.an, m.out);
                                        enc.end();
                                        _ = try cb.commitAndWait();
                                    }
                                }.run,
                            );
                        }

                        if (!tm and do_timing) {
                            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, r: u32 };
                            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.EdgesProbsSpec, c: qs.Tensor, u: qs.Tensor, hp: qs.Tensor, pr: qs.Tensor, su: qs.Tensor, an: qs.Tensor, out: qs.Tensor };
                            const pr_pairs = [_]harness.OutputPair{.{ .name = ec.tag, .v1 = probs_v1.gt, .v2 = probs_v2.gt }};
                            try runAbbaOrRetry8x(
                                allocator, ctx, tracker, 117, ec.tag, ec.calls, dflash2.edges_probs_bundle, &pr_pairs,
                                V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .r = ec.r },
                                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 16 * 32, c.r, 1 }, .{ 32, 1, 1 }, t); } }.f,
                                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .c = cands.t, .u = unary.t, .hp = hp.t, .pr = pred.t, .su = succ.t, .an = anchor.t, .out = probs_v2.t },
                                struct { fn f(c: V2C, t: bool) !f64 {
                                    var cb = try c.ctx.beginCommandBuffer(t);
                                    var enc = try cb.beginCompute();
                                    try dflash2.encodeEdgesProbsWithPso(&enc, c.pso, c.spec, c.c, c.u, c.hp, c.pr, c.su, c.an, c.out);
                                    enc.end();
                                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                                } }.f,
                            );
                        }
                    }
                }
            }
        }

        // 6b. L172 scatter_probs: ALL 4 served row counts {3, 2, 1, 7} (sum = 112), V=248320
        {
            const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_SCATTER_PROBS_SOURCE:");
            defer allocator.free(src);
            const vocab_s: u32 = 248320;
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.scatter_probs_bundle);
            const ScCase = struct { rows: u32, calls: u64, tag: []const u8 };
            const sc_cases = [_]ScCase{
                .{ .rows = 3, .calls = 90, .tag = "L172_scatter_r3" },
                .{ .rows = 2, .calls = 10, .tag = "L172_scatter_r2" },
                .{ .rows = 1, .calls = 10, .tag = "L172_scatter_r1" },
                .{ .rows = 7, .calls = 2, .tag = "L172_scatter_r7" },
            };
            for (sc_cases) |sc| {
                var sc_ids = try allocInput(ctx, &.{ 1, @intCast(sc.rows), @intCast(k_sel) }, .int32);
                defer sc_ids.deinit();
                var sc_pr = try allocInput(ctx, &.{ 1, @intCast(sc.rows), @intCast(k_sel) }, .float32);
                defer sc_pr.deinit();
                var sc_v1 = try allocGuarded(ctx, &.{ 1, @intCast(sc.rows), @intCast(vocab_s) }, .float32, false);
                defer sc_v1.deinit();
                var sc_v2 = try allocGuarded(ctx, &.{ 1, @intCast(sc.rows), @intCast(vocab_s) }, .float32, true);
                defer sc_v2.deinit();
                for (sc_ids.slice(i32), 0..) |*id, ii| id.* = @intCast((ii * 9973 + 17) % vocab_s);
                for (sc_pr.slice(f32), 0..) |*pr, ii| pr.* = @as(f32, @floatFromInt(ii % k_sel + 1)) / 136.0;

                const ins = [_]qs.Tensor{ sc_ids.t, sc_pr.t };
                const outs = [_]qs.Tensor{sc_v1.t};
                var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_scatter_probs", "", src, &.{ "ids", "probs" }, &.{"out"}, &.{
                    .{ .name = "K", .value = .{ .int = k_sel } },
                    .{ .name = "V", .value = .{ .int = vocab_s } },
                }, &ins, &outs);
                defer v1.deinit(allocator);
                const spec: dflash2.ScatterProbsSpec = .{ .rows = sc.rows, .k_sel = k_sel, .vocab_size = vocab_s };
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ vocab_s, sc.rows, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeScatterProbsWithPso(&enc, pso_v2, spec, sc_ids.t, sc_pr.t, sc_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try harness.verifyAllOutputsExact(&.{.{ .name = sc.tag, .v1 = sc_v1.gt, .v2 = sc_v2.gt }}, sc.tag);

                if (sc.rows == 3) {
                    const MCtx = struct { spec: dflash2.ScatterProbsSpec, ids: qs.Tensor, pr: qs.Tensor, out: qs.Tensor };
                    try harness.runGpuMutantSuite(
                        MCtx,
                        allocator,
                        ctx,
                        "L172_scatter_probs",
                        dflash2.scatter_probs_bundle.fn_name_z,
                        dflash2.scatter_probs_bundle.msl_source.?,
                        dflash2.scatter_probs_bundle.math_mode,
                        &.{.{ .name = "out", .v1 = sc_v1.gt, .v2 = sc_v2.gt }},
                        &.{.{
                            .patch = .{
                                .name = "scatter_prob_half",
                                .site_class = .sign_or_scale,
                                .needle = "pv = (sm.s_ids[j] == col) ? sm.s_probs[j] : pv;",
                                .replacement = "pv = (sm.s_ids[j] == col) ? (sm.s_probs[j] * 0.5f) : pv;",
                            },
                            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                        }},
                        .{ .spec = spec, .ids = sc_ids.t, .pr = sc_pr.t, .out = sc_v2.t },
                        struct {
                            fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try dflash2.encodeScatterProbsWithPso(&enc, pso, m.spec, m.ids, m.pr, m.out);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                        }.run,
                    );
                }

                if (do_timing) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, rows: u32 };
                    const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.ScatterProbsSpec, ids: qs.Tensor, pr: qs.Tensor, out: qs.Tensor };
                    const sc_pairs = [_]harness.OutputPair{.{ .name = sc.tag, .v1 = sc_v1.gt, .v2 = sc_v2.gt }};
                    try runAbbaOrRetry8x(
                        allocator, ctx, tracker, 172, sc.tag, sc.calls, dflash2.scatter_probs_bundle, &sc_pairs,
                        V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .rows = sc.rows },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 248320, c.rows, 1 }, .{ 256, 1, 1 }, t); } }.f,
                        V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .ids = sc_ids.t, .pr = sc_pr.t, .out = sc_v2.t },
                        struct { fn f(c: V2C, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeScatterProbsWithPso(&enc, c.pso, c.spec, c.ids, c.pr, c.out);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                }
            }
        }

        // 6c. L174 sampled_select: ALL 3 served EFF values {3, 1, 2} (sum = 110) + batch=2 per-row seeds + all filters
        {
            const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_SAMPLED_SELECT_SOURCE:");
            defer allocator.free(src);
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.sampled_select_bundle);

            const SelCase = struct { batch: u32, eff: u32, top_k: u32, top_p: f32, min_p: f32, softcap: f32, tm: bool, calls: u64, tag: []const u8 };
            const sel_cases = [_]SelCase{
                .{ .batch = 1, .eff = 3, .top_k = 0, .top_p = 1.0, .min_p = 0.0, .softcap = 0.0, .tm = false, .calls = 90, .tag = "L174_sampled_eff3" },
                .{ .batch = 1, .eff = 1, .top_k = 0, .top_p = 1.0, .min_p = 0.0, .softcap = 0.0, .tm = false, .calls = 10, .tag = "L174_sampled_eff1" },
                .{ .batch = 1, .eff = 2, .top_k = 0, .top_p = 1.0, .min_p = 0.0, .softcap = 0.0, .tm = false, .calls = 10, .tag = "L174_sampled_eff2" },
                // Extra parity-only cases: batch=2 with distinct per-row seeds + all filters active
                .{ .batch = 2, .eff = 3, .top_k = 8, .top_p = 0.9, .min_p = 0.05, .softcap = 30.0, .tm = true, .calls = 0, .tag = "L174_sampled_b2_filters" },
            };

            for (sel_cases, 0..) |cs, ci| {
                const b = cs.batch;
                const eff = cs.eff;
                var cands = try allocInput(ctx, &.{ @intCast(b), @intCast(eff), @intCast(k_sel) }, .int32);
                defer cands.deinit();
                var unary = try allocInput(ctx, &.{ @intCast(b), @intCast(eff), @intCast(k_sel) }, .float32);
                defer unary.deinit();
                var hp = try allocInput(ctx, &.{ @intCast(b), @intCast(eff), 256 }, .bfloat16);
                defer hp.deinit();
                var anchor = try allocInput(ctx, &.{@intCast(b)}, .int32);
                defer anchor.deinit();
                var inv_t = try allocInput(ctx, &.{@intCast(b)}, .float32);
                defer inv_t.deinit();
                var fmeta = try allocInput(ctx, &.{4}, .float32);
                defer fmeta.deinit();
                var seeds = try allocInput(ctx, &.{@intCast(b * 2)}, .uint32);
                defer seeds.deinit();
                var pk_v1 = try allocGuarded(ctx, &.{ @intCast(b), @intCast(eff) }, .int32, false);
                defer pk_v1.deinit();
                var op_v1 = try allocGuarded(ctx, &.{ @intCast(b), @intCast(eff), @intCast(k_sel) }, .float32, false);
                defer op_v1.deinit();
                var cq_v1 = try allocGuarded(ctx, &.{ @intCast(b), @intCast(eff) }, .float32, false);
                defer cq_v1.deinit();
                var pk_v2 = try allocGuarded(ctx, &.{ @intCast(b), @intCast(eff) }, .int32, true);
                defer pk_v2.deinit();
                var op_v2 = try allocGuarded(ctx, &.{ @intCast(b), @intCast(eff), @intCast(k_sel) }, .float32, true);
                defer op_v2.deinit();
                var cq_v2 = try allocGuarded(ctx, &.{ @intCast(b), @intCast(eff) }, .float32, true);
                defer cq_v2.deinit();

                var s: u64 = 0xC800 + ci * 17;
                for (cands.slice(i32)) |*cid| {
                    s = splitmix64(s +% 0x9E3779B97F4A7C15);
                    cid.* = @intCast(s % cb_vocab);
                }
                fillF32(unary.slice(f32), 0xC810 + ci, 2.5);
                for (unary.slice(f32)) |*uv| uv.* -= 3.5;
                fillBf16(hp.slice(u16), 0xC820 + ci, 0.4);
                for (0..b) |bi| {
                    anchor.slice(i32)[bi] = @intCast(42 + bi * 19);
                    inv_t.slice(f32)[bi] = 1.25 + @as(f32, @floatFromInt(bi)) * 0.25;
                    seeds.slice(u32)[bi * 2 + 0] = @intCast(0x12345678 +% bi * 0x55AA3311);
                    seeds.slice(u32)[bi * 2 + 1] = @intCast(0x9ABCDEF0 +% bi * 0x13572468);
                }
                fmeta.slice(f32)[0] = cs.softcap;
                fmeta.slice(f32)[1] = cs.top_p;
                fmeta.slice(f32)[2] = cs.min_p;
                fmeta.slice(f32)[3] = std.math.clamp(cs.top_p, 1e-6, 1.0);

                const ins = [_]qs.Tensor{ cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t };
                const outs = [_]qs.Tensor{ pk_v1.t, op_v1.t, cq_v1.t };
                var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_sampled_select", simd_hdr, src, &.{ "cands", "unary", "hp", "pred", "succ", "anchor", "inv_temps", "fmeta", "seeds" }, &.{ "picks", "out_probs", "chosen_q" }, &.{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "K", .value = .{ .int = k_sel } },
                    .{ .name = "RANK", .value = .{ .int = 256 } },
                    .{ .name = "TOP_K", .value = .{ .int = @intCast(cs.top_k) } },
                    .{ .name = "TRUE_MASS", .value = .{ .int = @intFromBool(cs.tm) } },
                }, &ins, &outs);
                defer v1.deinit(allocator);

                const spec: dflash2.SampledSelectSpec = .{ .batch = b, .eff = eff, .k_sel = k_sel, .top_k = cs.top_k, .vocab_size = cb_vocab, .true_mass = cs.tm };
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 256, b, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeSampledSelectWithPso(&enc, pso_v2, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t, pk_v2.t, op_v2.t, cq_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const pairs = [_]harness.OutputPair{
                    .{ .name = "picks", .v1 = pk_v1.gt, .v2 = pk_v2.gt },
                    .{ .name = "out_probs", .v1 = op_v1.gt, .v2 = op_v2.gt },
                    .{ .name = "chosen_q", .v1 = cq_v1.gt, .v2 = cq_v2.gt },
                };
                try harness.verifyAllOutputsExact(&pairs, cs.tag);

                if (ci == 0) {
                    const MCtx = struct { spec: dflash2.SampledSelectSpec, ins: [9]qs.Tensor, outs: [3]qs.Tensor };
                    try harness.runGpuMutantSuite(
                        MCtx,
                        allocator,
                        ctx,
                        "L174_sampled_select",
                        dflash2.sampled_select_bundle.fn_name_z,
                        dflash2.sampled_select_bundle.msl_source.?,
                        dflash2.sampled_select_bundle.math_mode,
                        &pairs,
                        &.{
                            .{
                                .patch = .{
                                    .name = "sampled_score_neg",
                                    .site_class = .sign_or_scale,
                                    .needle = "sm.tg_scores[j] = sc * inv_t;",
                                    .replacement = "sm.tg_scores[j] = -sc * inv_t;",
                                },
                                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                            },
                            .{
                                .patch = .{
                                    .name = "sampled_splitmix_const",
                                    .site_class = .quantization,
                                    .needle = "z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;",
                                    .replacement = "z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B8UL;",
                                },
                                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                            },
                        },
                        .{ .spec = spec, .ins = ins, .outs = .{ pk_v2.t, op_v2.t, cq_v2.t } },
                        struct {
                            fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try dflash2.encodeSampledSelectWithPso(&enc, pso, m.spec, m.ins[0], m.ins[1], m.ins[2], m.ins[3], m.ins[4], m.ins[5], m.ins[6], m.ins[7], m.ins[8], m.outs[0], m.outs[1], m.outs[2]);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                        }.run,
                    );
                }

                if (do_timing and cs.calls > 0) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, b: u32 };
                    const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.SampledSelectSpec, ins: [9]qs.Tensor, outs: [3]qs.Tensor };
                    try runAbbaOrRetry8x(
                        allocator, ctx, tracker, 174, cs.tag, cs.calls, dflash2.sampled_select_bundle, &pairs,
                        V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .b = b },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 256, c.b, 1 }, .{ 256, 1, 1 }, t); } }.f,
                        V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .ins = ins, .outs = .{ pk_v2.t, op_v2.t, cq_v2.t } },
                        struct { fn f(c: V2C, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeSampledSelectWithPso(&enc, c.pso, c.spec, c.ins[0], c.ins[1], c.ins[2], c.ins[3], c.ins[4], c.ins[5], c.ins[6], c.ins[7], c.ins[8], c.outs[0], c.outs[1], c.outs[2]);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                }
            }
            // Exact CDF tie boundary (`u_draw == cdf == 0.5f`) mutant killing `<` vs `<=` in L174 sampled_select.
            {
                const exact_target: u64 = @as(u64, 0x800000) << 40;
                const exact_seed = invertSplitmix64(exact_target);
                try std.testing.expectEqual(exact_target, splitmix64Mix(exact_seed));

                var cands = try allocInput(ctx, &.{ 1, 1, @intCast(k_sel) }, .int32);
                defer cands.deinit();
                var unary = try allocInput(ctx, &.{ 1, 1, @intCast(k_sel) }, .float32);
                defer unary.deinit();
                var hp = try allocInput(ctx, &.{ 1, 1, 256 }, .bfloat16);
                defer hp.deinit();
                var anchor = try allocInput(ctx, &.{1}, .int32);
                defer anchor.deinit();
                var inv_t = try allocInput(ctx, &.{1}, .float32);
                defer inv_t.deinit();
                var fmeta = try allocInput(ctx, &.{4}, .float32);
                defer fmeta.deinit();
                var seeds = try allocInput(ctx, &.{2}, .uint32);
                defer seeds.deinit();
                var pk_v1 = try allocGuarded(ctx, &.{ 1, 1 }, .int32, false);
                defer pk_v1.deinit();
                var op_v1 = try allocGuarded(ctx, &.{ 1, 1, @intCast(k_sel) }, .float32, false);
                defer op_v1.deinit();
                var cq_v1 = try allocGuarded(ctx, &.{ 1, 1 }, .float32, false);
                defer cq_v1.deinit();
                var pk_v2 = try allocGuarded(ctx, &.{ 1, 1 }, .int32, true);
                defer pk_v2.deinit();
                var op_v2 = try allocGuarded(ctx, &.{ 1, 1, @intCast(k_sel) }, .float32, true);
                defer op_v2.deinit();
                var cq_v2 = try allocGuarded(ctx, &.{ 1, 1 }, .float32, true);
                defer cq_v2.deinit();

                for (cands.slice(i32), 0..) |*cid, jj| cid.* = @intCast((10 + jj) % cb_vocab);
                for (unary.slice(f32), 0..) |*uv, jj| uv.* = if (jj < 2) 0.0 else -std.math.inf(f32);
                @memset(hp.slice(u16), 0);
                anchor.slice(i32)[0] = 5;
                inv_t.slice(f32)[0] = 1.0;
                fmeta.slice(f32)[0] = 0.0;
                fmeta.slice(f32)[1] = 1.0;
                fmeta.slice(f32)[2] = 0.0;
                fmeta.slice(f32)[3] = 1.0;
                seeds.slice(u32)[0] = @truncate(exact_seed);
                seeds.slice(u32)[1] = @truncate(exact_seed >> 32);

                const ins = [_]qs.Tensor{ cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t };
                const outs = [_]qs.Tensor{ pk_v1.t, op_v1.t, cq_v1.t };
                var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_sampled_select", simd_hdr, src, &.{ "cands", "unary", "hp", "pred", "succ", "anchor", "inv_temps", "fmeta", "seeds" }, &.{ "picks", "out_probs", "chosen_q" }, &.{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "K", .value = .{ .int = k_sel } },
                    .{ .name = "RANK", .value = .{ .int = 256 } },
                    .{ .name = "TOP_K", .value = .{ .int = 0 } },
                    .{ .name = "TRUE_MASS", .value = .{ .int = 0 } },
                }, &ins, &outs);
                defer v1.deinit(allocator);

                const spec: dflash2.SampledSelectSpec = .{ .batch = 1, .eff = 1, .k_sel = k_sel, .top_k = 0, .vocab_size = cb_vocab, .true_mass = false };
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 256, 1, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeSampledSelectWithPso(&enc, pso_v2, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t, pk_v2.t, op_v2.t, cq_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const tie_pairs = [_]harness.OutputPair{
                    .{ .name = "picks", .v1 = pk_v1.gt, .v2 = pk_v2.gt },
                    .{ .name = "out_probs", .v1 = op_v1.gt, .v2 = op_v2.gt },
                    .{ .name = "chosen_q", .v1 = cq_v1.gt, .v2 = cq_v2.gt },
                };
                try harness.verifyAllOutputsExact(&tie_pairs, "L174_sampled_cdf_tie");
                try std.testing.expectEqual(@as(i32, 11), pk_v2.slice(i32)[0]);

                const MCtx = struct { spec: dflash2.SampledSelectSpec, ins: [9]qs.Tensor, outs: [3]qs.Tensor };
                try harness.runGpuMutantSuite(
                    MCtx,
                    allocator,
                    ctx,
                    "L174_sampled_cdf_tie",
                    dflash2.sampled_select_bundle.fn_name_z,
                    dflash2.sampled_select_bundle.msl_source.?,
                    dflash2.sampled_select_bundle.math_mode,
                    &tie_pairs,
                    &.{.{
                        .patch = .{
                            .name = "sampled_cdf_lt_vs_le",
                            .site_class = .bounds,
                            .needle = "if (u_draw < cdf) {",
                            .replacement = "if (u_draw <= cdf) {",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    }},
                    .{ .spec = spec, .ins = ins, .outs = .{ pk_v2.t, op_v2.t, cq_v2.t } },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeSampledSelectWithPso(&enc, pso, m.spec, m.ins[0], m.ins[1], m.ins[2], m.ins[3], m.ins[4], m.ins[5], m.ins[6], m.ins[7], m.ins[8], m.outs[0], m.outs[1], m.outs[2]);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
            }
        }

        // 6d. Overlap Verdict (`msv_q4dflash2_overlap_verdict`, ALL 330 served (W,P,Q) tuples from TSV, 1,021 calls)
        {
            const src = try extractZigMultilineAfter(allocator, v1_draft_overlap_zig, "const VERDICT_SOURCE:");
            defer allocator.free(src);
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.overlap_verdict_bundle);

            const ov_cases = try parseOverlapServedCases(allocator);
            defer allocator.free(ov_cases);

            var ov_first_err: ?anyerror = null;
            for (ov_cases, 0..) |oc, oi| {
                var tag_buf: [48]u8 = undefined;
                const tag = std.fmt.bufPrint(&tag_buf, "ov_w{d}_p{d}_q{d}", .{ oc.w, oc.p, oc.q }) catch unreachable;
                // Deterministic branch coverage across all 330 tuples:
                // oi == 0 keeps mode 0 (full walk for mutant check); subsequent tuples cycle stop/len>P/ok=0/full
                const mode: u8 = if (oi == 0) 0 else @intCast(oi % 4);

                var want = try allocInput(ctx, &.{@intCast(oc.w)}, .int32);
                defer want.deinit();
                var tree = try allocInput(ctx, &.{@intCast(3 * oc.w)}, .int32);
                defer tree.deinit();
                var params = try allocInput(ctx, &.{12}, .int32);
                defer params.deinit();

                var path1 = try allocGuarded(ctx, &.{@intCast(oc.p)}, .int32, false);
                defer path1.deinit();
                var info1 = try allocGuarded(ctx, &.{4}, .int32, false);
                defer info1.deinit();
                var pos1 = try allocGuarded(ctx, &.{1}, .int32, false);
                defer pos1.deinit();
                var meta1 = try allocGuarded(ctx, &.{5}, .int32, false);
                defer meta1.deinit();
                var ids1 = try allocGuarded(ctx, &.{@intCast(oc.q)}, .int32, false);
                defer ids1.deinit();
                var aid1 = try allocGuarded(ctx, &.{1}, .int32, false);
                defer aid1.deinit();
                var vidx1 = try allocGuarded(ctx, &.{1}, .int32, false);
                defer vidx1.deinit();

                var path2 = try allocGuarded(ctx, &.{@intCast(oc.p)}, .int32, true);
                defer path2.deinit();
                var info2 = try allocGuarded(ctx, &.{4}, .int32, true);
                defer info2.deinit();
                var pos2 = try allocGuarded(ctx, &.{1}, .int32, true);
                defer pos2.deinit();
                var meta2 = try allocGuarded(ctx, &.{5}, .int32, true);
                defer meta2.deinit();
                var ids2 = try allocGuarded(ctx, &.{@intCast(oc.q)}, .int32, true);
                defer ids2.deinit();
                var aid2 = try allocGuarded(ctx, &.{1}, .int32, true);
                defer aid2.deinit();
                var vidx2 = try allocGuarded(ctx, &.{1}, .int32, true);
                defer vidx2.deinit();

                // Build deterministic chain tree where path 0 -> 1 -> 2 -> ... matches want[]
                const ts = tree.slice(i32);
                const ws = want.slice(i32);
                for (0..oc.w) |i| {
                    ts[i] = @intCast(100 + i * 7); // token
                    ts[oc.w + i] = if (i == 0) -1 else @intCast(i - 1); // parent chain
                    ts[2 * oc.w + i] = if (mode == 1 and oc.w >= 3 and i == 2) 1 else 0; // stop flag
                    ws[i] = if (i + 1 < oc.w) @intCast(100 + (i + 1) * 7) else 777;
                }
                if (mode == 3) ws[1] = 999999; // triggers ok=0 out-of-range vocab check

                const max_accept: u32 = if (mode == 2) oc.w else oc.p - 1; // mode 2 triggers len > P when P < W
                const vocab: u32 = 248320;
                const p0: i32 = 1000;
                const head: u32 = 512;
                const cap: u32 = 2048;
                const kps: i32 = 48;
                const window: u32 = 2048;
                const mask_token: u32 = 248319;
                const n_chains: u32 = oc.p;
                // Cycle cur_ctx_len across 0 (v1 full-window default), window (drop>0), and 64 (drop==0)
                const cur_ctx_len_raw: u32 = switch (oi % 3) {
                    0 => 0,
                    1 => window,
                    else => 64,
                };
                const cur_ctx_len_eff: u32 = if (cur_ctx_len_raw == 0) window else cur_ctx_len_raw;

                const ps = params.slice(i32);
                ps[0] = @intCast(max_accept);
                ps[1] = @intCast(vocab);
                ps[2] = p0;
                ps[3] = @intCast(head);
                ps[4] = @intCast(cap);
                ps[5] = 1; // skip (unused by kernel)
                ps[6] = 2047; // eff_ctx_len (unused by kernel)
                ps[7] = kps;
                ps[8] = @intCast(window);
                ps[9] = @intCast(mask_token);
                ps[10] = @intCast(n_chains);
                ps[11] = @intCast(cur_ctx_len_eff);

                const ins = [_]qs.Tensor{ want.t, tree.t, params.t };
                const outs = [_]qs.Tensor{ path1.t, info1.t, pos1.t, meta1.t, ids1.t, aid1.t, vidx1.t };
                var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_overlap_verdict", "", src, &.{ "want", "tree", "params" }, &.{ "path", "info", "pos", "meta", "ids", "aid", "vidx" }, &.{
                    .{ .name = "W", .value = .{ .int = @intCast(oc.w) } },
                    .{ .name = "P", .value = .{ .int = @intCast(oc.p) } },
                    .{ .name = "Q", .value = .{ .int = @intCast(oc.q) } },
                }, &ins, &outs);
                defer v1.deinit(allocator);

                const spec: dflash2.OverlapVerdictSpec = .{
                    .w_len = oc.w,
                    .p_len = oc.p,
                    .q_len = oc.q,
                    .max_accept = max_accept,
                    .vocab = vocab,
                    .p0 = p0,
                    .head = head,
                    .cap = cap,
                    .kps = kps,
                    .window = window,
                    .mask_token = mask_token,
                    .n_chains = n_chains,
                    .cur_ctx_len = cur_ctx_len_raw,
                };
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 32, 1, 1 }, .{ 32, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeOverlapVerdictWithPso(&enc, pso_v2, spec, want.t, tree.t, path2.t, info2.t, pos2.t, meta2.t, ids2.t, aid2.t, vidx2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const pairs = [_]harness.OutputPair{
                    .{ .name = "path", .v1 = path1.gt, .v2 = path2.gt },
                    .{ .name = "info", .v1 = info1.gt, .v2 = info2.gt },
                    .{ .name = "pos", .v1 = pos1.gt, .v2 = pos2.gt },
                    .{ .name = "meta", .v1 = meta1.gt, .v2 = meta2.gt },
                    .{ .name = "ids", .v1 = ids1.gt, .v2 = ids2.gt },
                    .{ .name = "aid", .v1 = aid1.gt, .v2 = aid2.gt },
                    .{ .name = "vidx", .v1 = vidx1.gt, .v2 = vidx2.gt },
                };
                harness.verifyAllOutputsExact(&pairs, tag) catch |err| {
                    std.debug.print("[PR15-C] OVERLAP TUPLE FAIL {s}: {s}\n", .{ tag, @errorName(err) });
                    if (ov_first_err == null) ov_first_err = err;
                };

                if (oi == 0) {
                    const MCtx = struct { spec: dflash2.OverlapVerdictSpec, ins: [2]qs.Tensor, outs: [7]qs.Tensor };
                    try harness.runGpuMutantSuite(
                        MCtx,
                        allocator,
                        ctx,
                        "overlap_verdict",
                        dflash2.overlap_verdict_bundle.fn_name_z,
                        dflash2.overlap_verdict_bundle.msl_source.?,
                        dflash2.overlap_verdict_bundle.math_mode,
                        &pairs,
                        &.{.{
                            .patch = .{
                                .name = "ov_verdict_no_match",
                                .site_class = .bounds,
                                .needle = "if (tree[W + c] == cur && tree[c] == nxt) {",
                                .replacement = "if (false) {",
                            },
                            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 }},
                        }},
                        .{ .spec = spec, .ins = .{ want.t, tree.t }, .outs = .{ path2.t, info2.t, pos2.t, meta2.t, ids2.t, aid2.t, vidx2.t } },
                        struct {
                            fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try dflash2.encodeOverlapVerdictWithPso(&enc, pso, m.spec, m.ins[0], m.ins[1], m.outs[0], m.outs[1], m.outs[2], m.outs[3], m.outs[4], m.outs[5], m.outs[6]);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                        }.run,
                    );
                }

                if (do_timing) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                    const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.OverlapVerdictSpec, ins: [2]qs.Tensor, outs: [7]qs.Tensor };
                    const warm_target: f64 = if (oi == 0) MIN_WARMUP_US else 2_000.0;
                    runAbbaOrRetry8xWithWarmup(
                        allocator, ctx, tracker, oc.line, tag, oc.calls, dflash2.overlap_verdict_bundle, &pairs,
                        V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 32, 1, 1 }, .{ 32, 1, 1 }, t); } }.f,
                        V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .ins = .{ want.t, tree.t }, .outs = .{ path2.t, info2.t, pos2.t, meta2.t, ids2.t, aid2.t, vidx2.t } },
                        struct { fn f(c: V2C, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeOverlapVerdictWithPso(&enc, c.pso, c.spec, c.ins[0], c.ins[1], c.outs[0], c.outs[1], c.outs[2], c.outs[3], c.outs[4], c.outs[5], c.outs[6]);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                        warm_target,
                    ) catch |err| {
                        std.debug.print("[PR15-C] OVERLAP TIMING FAIL {s}: {s}\n", .{ tag, @errorName(err) });
                        if (ov_first_err == null) ov_first_err = err;
                    };
                }
            }

            // Extra branching non-chain & edge-case 0-ULP parity checks (sibling ties, parent mismatches,
            // out-of-range want[0], and n_chains < lc clamping of vidx).
            {
                const EdgeOvCase = enum { branching_nchains_lt_lc, sibling_tie, parent_mismatch, want0_neg, want0_oob };
                const w: u32 = 8;
                const p_len: u32 = 8;
                const q_len: u32 = 8;
                const vocab: u32 = 248320;
                const edge_cases_ov = [_]struct { kind: EdgeOvCase, tag: []const u8, n_chains: u32 }{
                    .{ .kind = .branching_nchains_lt_lc, .tag = "ov_branch_nchains2", .n_chains = 2 },
                    .{ .kind = .sibling_tie, .tag = "ov_sibling_tie", .n_chains = 1 },
                    .{ .kind = .parent_mismatch, .tag = "ov_parent_mismatch", .n_chains = 4 },
                    .{ .kind = .want0_neg, .tag = "ov_want0_neg", .n_chains = 8 },
                    .{ .kind = .want0_oob, .tag = "ov_want0_oob", .n_chains = 8 },
                };
                for (edge_cases_ov) |ec_ov| {
                    var want = try allocInput(ctx, &.{w}, .int32);
                    defer want.deinit();
                    var tree = try allocInput(ctx, &.{3 * w}, .int32);
                    defer tree.deinit();
                    var params = try allocInput(ctx, &.{12}, .int32);
                    defer params.deinit();
                    var path1 = try allocGuarded(ctx, &.{p_len}, .int32, false);
                    defer path1.deinit();
                    var info1 = try allocGuarded(ctx, &.{4}, .int32, false);
                    defer info1.deinit();
                    var pos1 = try allocGuarded(ctx, &.{1}, .int32, false);
                    defer pos1.deinit();
                    var meta1 = try allocGuarded(ctx, &.{5}, .int32, false);
                    defer meta1.deinit();
                    var ids1 = try allocGuarded(ctx, &.{q_len}, .int32, false);
                    defer ids1.deinit();
                    var aid1 = try allocGuarded(ctx, &.{1}, .int32, false);
                    defer aid1.deinit();
                    var vidx1 = try allocGuarded(ctx, &.{1}, .int32, false);
                    defer vidx1.deinit();
                    var path2 = try allocGuarded(ctx, &.{p_len}, .int32, true);
                    defer path2.deinit();
                    var info2 = try allocGuarded(ctx, &.{4}, .int32, true);
                    defer info2.deinit();
                    var pos2 = try allocGuarded(ctx, &.{1}, .int32, true);
                    defer pos2.deinit();
                    var meta2 = try allocGuarded(ctx, &.{5}, .int32, true);
                    defer meta2.deinit();
                    var ids2 = try allocGuarded(ctx, &.{q_len}, .int32, true);
                    defer ids2.deinit();
                    var aid2 = try allocGuarded(ctx, &.{1}, .int32, true);
                    defer aid2.deinit();
                    var vidx2 = try allocGuarded(ctx, &.{1}, .int32, true);
                    defer vidx2.deinit();

                    // Branching tree: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}, 6 -> {7}
                    const toks_base = [8]i32{ 100, 200, 300, 400, 500, 600, 700, 800 };
                    const pars_base = [8]i32{ -1, 0, 0, 1, 1, 2, 2, 6 };
                    const ts = tree.slice(i32);
                    const ws = want.slice(i32);
                    for (0..w) |i| {
                        ts[i] = toks_base[i];
                        ts[w + i] = pars_base[i];
                        ts[2 * w + i] = 0;
                        ws[i] = 999;
                    }
                    switch (ec_ov.kind) {
                        .branching_nchains_lt_lc => {
                            // Walks 0 -> 2 -> 6 -> 7 (len = 4 > n_chains = 2 -> vidx = 1)
                            ws[0] = 300;
                            ws[2] = 700;
                            ws[6] = 800;
                            ws[7] = 888;
                        },
                        .sibling_tie => {
                            // Children 1 and 2 of root 0 both carry token 300 -> must pick lowest index (1)
                            ts[1] = 300;
                            ts[2] = 300;
                            ws[0] = 300;
                            ws[1] = 400; // continues to 3 (under 1), NOT 5/6 (under 2)
                            ws[3] = 777;
                        },
                        .parent_mismatch => {
                            // Node 3 has token 700 under parent 1 (wrong parent when cur=2); must skip 3 and pick 6 (parent 2)
                            ts[3] = 700;
                            ws[0] = 300;
                            ws[2] = 700;
                            ws[6] = 800;
                            ws[7] = 777;
                        },
                        .want0_neg => {
                            ws[0] = -1;
                        },
                        .want0_oob => {
                            ws[0] = @intCast(vocab);
                        },
                    }
                    const ps = params.slice(i32);
                    ps[0] = 7; // max_accept
                    ps[1] = @intCast(vocab);
                    ps[2] = 1000; // p0
                    ps[3] = 512; // head
                    ps[4] = 2048; // cap
                    ps[5] = 1;
                    ps[6] = 2047;
                    ps[7] = 48; // kps
                    ps[8] = 2048; // window
                    ps[9] = 248319; // mask_token
                    ps[10] = @intCast(ec_ov.n_chains);
                    ps[11] = 128; // cur_ctx_len

                    const ins = [_]qs.Tensor{ want.t, tree.t, params.t };
                    const outs = [_]qs.Tensor{ path1.t, info1.t, pos1.t, meta1.t, ids1.t, aid1.t, vidx1.t };
                    var v1 = try compileV1Custom(allocator, ctx, "msv_q4dflash2_overlap_verdict", "", src, &.{ "want", "tree", "params" }, &.{ "path", "info", "pos", "meta", "ids", "aid", "vidx" }, &.{
                        .{ .name = "W", .value = .{ .int = w } },
                        .{ .name = "P", .value = .{ .int = p_len } },
                        .{ .name = "Q", .value = .{ .int = q_len } },
                    }, &ins, &outs);
                    defer v1.deinit(allocator);
                    const spec: dflash2.OverlapVerdictSpec = .{
                        .w_len = w, .p_len = p_len, .q_len = q_len, .max_accept = 7, .vocab = vocab,
                        .p0 = 1000, .head = 512, .cap = 2048, .kps = 48, .window = 2048,
                        .mask_token = 248319, .n_chains = ec_ov.n_chains, .cur_ctx_len = 128,
                    };
                    _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 32, 1, 1 }, .{ 32, 1, 1 }, false);
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeOverlapVerdictWithPso(&enc, pso_v2, spec, want.t, tree.t, path2.t, info2.t, pos2.t, meta2.t, ids2.t, aid2.t, vidx2.t);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    const edge_pairs = [_]harness.OutputPair{
                        .{ .name = "path", .v1 = path1.gt, .v2 = path2.gt },
                        .{ .name = "info", .v1 = info1.gt, .v2 = info2.gt },
                        .{ .name = "pos", .v1 = pos1.gt, .v2 = pos2.gt },
                        .{ .name = "meta", .v1 = meta1.gt, .v2 = meta2.gt },
                        .{ .name = "ids", .v1 = ids1.gt, .v2 = ids2.gt },
                        .{ .name = "aid", .v1 = aid1.gt, .v2 = aid2.gt },
                        .{ .name = "vidx", .v1 = vidx1.gt, .v2 = vidx2.gt },
                    };
                    harness.verifyAllOutputsExact(&edge_pairs, ec_ov.tag) catch |err| {
                        std.debug.print("[PR15-C] OVERLAP EDGE FAIL {s}: {s}\n", .{ ec_ov.tag, @errorName(err) });
                        if (ov_first_err == null) ov_first_err = err;
                    };
                    if (ec_ov.kind == .branching_nchains_lt_lc) {
                        try std.testing.expectEqual(@as(i32, 4), info2.slice(i32)[0]);
                        try std.testing.expectEqual(@as(i32, 1), vidx2.slice(i32)[0]);
                    } else if (ec_ov.kind == .sibling_tie) {
                        try std.testing.expectEqual(@as(i32, 1), path2.slice(i32)[1]);
                        try std.testing.expectEqual(@as(i32, 3), path2.slice(i32)[2]);
                    } else if (ec_ov.kind == .parent_mismatch) {
                        try std.testing.expectEqual(@as(i32, 2), path2.slice(i32)[1]);
                        try std.testing.expectEqual(@as(i32, 6), path2.slice(i32)[2]);
                    } else {
                        try std.testing.expectEqual(@as(i32, 0), info2.slice(i32)[3]);
                    }
                }
            }
            if (ov_first_err) |err| return err;
        }
    }
    std.debug.print("[PR15-C] PASS: all 12 DFlash2 kernels (394 served shapes + branching/tie/n_chains<lc edge cases, 14487ec6) 0-ULP + f64 SDPA oracle + 14 sentinel mutants\n", .{});
}

// =============================================================================
// Family D: Q2-G64 LM-Head + HINT8 Top-32 Rerank (FULL VOCAB=248320, 55 Timed Rows)
// =============================================================================

fn runFamilyD(allocator: std.mem.Allocator, ctx: *qs.Context, do_timing: bool, tracker: ?*harness.SpeedGateTracker) !void {
    const q2 = nax_int8.q2_lm_head;
    const vocab: u32 = 248320; // Full served vocab in BOTH parity and timing!
    const k_dim: u32 = 2048;
    const ng64: u32 = k_dim / 64; // 32
    const nb: u32 = k_dim / 256; // 8

    var wq = try allocInput(ctx, &.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    defer wq.deinit();
    var ws = try allocInput(ctx, &.{ @intCast(nb), @intCast(vocab) }, .float32);
    defer ws.deinit();
    fillI8(wq.slice(i8), 0xD101);
    fillF32(ws.slice(f32), 0xD102, 0.01);

    var wq_q2_v1 = try allocGuarded(ctx, &.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8, false);
    defer wq_q2_v1.deinit();
    var ws_q2_v1 = try allocGuarded(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16, false);
    defer ws_q2_v1.deinit();
    var wb_q2_v1 = try allocGuarded(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16, false);
    defer wb_q2_v1.deinit();
    var wq_q2_v2 = try allocGuarded(ctx, &.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8, true);
    defer wq_q2_v2.deinit();
    var ws_q2_v2 = try allocGuarded(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16, true);
    defer ws_q2_v2.deinit();
    var wb_q2_v2 = try allocGuarded(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16, true);
    defer wb_q2_v2.deinit();

    // 1. L750 hint8_to_q2_g64 (2 calls)
    {
        const q2_ins = [_]qs.Tensor{ wq.t, ws.t };
        const q2_outs = [_]qs.Tensor{ wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t };
        var v1 = try compileV1Custom(allocator, ctx, "tnx_hint8_to_q2_g64", "#define HINT8_STEP 14\n", v1_hint8_decode_src, &.{ "wq", "ws" }, &.{ "wq_q2", "ws_q2", "wb_q2" }, &.{}, &q2_ins, &q2_outs);
        defer v1.deinit(allocator);
        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.hint8_to_q2_bundle);
        const spec: q2.Hint8ToQ2Spec = .{ .n_rows = vocab, .k_dim = k_dim };
        const total_g: u32 = vocab * ng64;
        _ = try dispatchV1Custom(ctx, &v1, &q2_ins, &q2_outs, .{ total_g, 1, 1 }, .{ 256, 1, 1 }, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeHint8ToQ2WithPso(&enc, pso_v2, spec, wq.t, ws.t, wq_q2_v2.t, ws_q2_v2.t, wb_q2_v2.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const pairs = [_]harness.OutputPair{
            .{ .name = "wq_q2", .v1 = wq_q2_v1.gt, .v2 = wq_q2_v2.gt },
            .{ .name = "ws_q2", .v1 = ws_q2_v1.gt, .v2 = ws_q2_v2.gt },
            .{ .name = "wb_q2", .v1 = wb_q2_v1.gt, .v2 = wb_q2_v2.gt },
        };
        try harness.verifyAllOutputsExact(&pairs, "L750_hint8_to_q2");

        const MCtx = struct { spec: q2.Hint8ToQ2Spec, wq: qs.Tensor, ws: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor };
        try harness.runGpuMutantSuite(
            MCtx,
            allocator,
            ctx,
            "L750_hint8_to_q2",
            q2.hint8_to_q2_bundle.fn_name_z,
            q2.hint8_to_q2_bundle.msl_source.?,
            q2.hint8_to_q2_bundle.math_mode,
            &pairs,
            &.{.{
                .patch = .{
                    .name = "q2_span_div4",
                    .site_class = .quantization,
                    .needle = "const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);",
                    .replacement = "const half qs_h = half((span > 0.0f) ? (span / 4.0f) : 0.0f);",
                },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
            }},
            .{ .spec = spec, .wq = wq.t, .ws = ws.t, .wqq = wq_q2_v2.t, .wsq = ws_q2_v2.t, .wbq = wb_q2_v2.t },
            struct {
                fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                    var cb = try c.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeHint8ToQ2WithPso(&enc, pso, m.spec, m.wq, m.ws, m.wqq, m.wsq, m.wbq);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run,
        );

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: u32 };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Hint8ToQ2Spec, wq: qs.Tensor, ws: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor };
            try runAbbaOrRetry8x(
                allocator, ctx, tracker, 750, "L750_hint8_to_q2_g64", 2, q2.hint8_to_q2_bundle, &pairs,
                V1C{ .ctx = ctx, .v1 = &v1, .ins = &q2_ins, .outs = &q2_outs, .g = total_g },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ c.g, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .wq = wq.t, .ws = ws.t, .wqq = wq_q2_v2.t, .wsq = ws_q2_v2.t, .wbq = wb_q2_v2.t },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    try q2.encodeHint8ToQ2WithPso(&enc, c.pso, c.spec, c.wq, c.ws, c.wqq, c.wsq, c.wbq);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
        }
    }

    var mask = try allocInput(ctx, &.{@intCast(vocab)}, .bool_);
    defer mask.deinit();
    for (mask.slice(u8), 0..) |*mv, ii| mv.* = if ((ii % 113) == 0) 1 else 0;

    const pso_rr_lse = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_lse_bundle);
    const pso_rr_k16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_nolse_k16_bundle);

    // 2. Q2 NAX SmallM (`L116/L292` lse1 M=4..8, `L126/L291` lse0 M=4..12) + Chained Rerank (`L115/L124`, NUM_TGS=3880)
    {
        const ntgs = q2.numTgsForNaxSmallM(vocab); // 3880
        const pso_nax_lse1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_nax_smallm_lse1_bundle);
        const pso_nax_lse0 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_nax_smallm_lse0_bundle);

        const NaxCase = struct {
            m: u32, lse: bool, has_mask: bool,
            p1_line: u32, p1_calls: u64, p1_tag: []const u8,
            p2_line: u32, p2_calls: u64, p2_tag: []const u8,
        };
        // Exact served counts from detail TSV:
        // L116 (lse1, mask=1): M=4(2),5(2),6(2),7(363),8(2) = 371
        // L292 (lse1, mask=0): M=4(2),5(2),6(2),7(2),8(2)   = 10
        // L115 (rr lse 3880):  M=4(4),5(4),6(4),7(365),8(4) = 381 (attached to mask=1 rows)
        // L126 (lse0, mask=1): M=4(104),5(80),6(37),7(19),8(19),9(1),10(1),12(2) = 263 (plus M=11 parity-only)
        // L291 (lse0, mask=0): M=4(2),5(2),6(2),7(2),8(2)   = 10
        // L124 (rr k16 3880):  M=4(106),5(82),6(39),7(21),8(21),9(1),10(1),12(2) = 273 (attached to mask=1 rows)
        const nax_cases = [_]NaxCase{
            .{ .m = 4, .lse = true, .has_mask = true, .p1_line = 116, .p1_calls = 2, .p1_tag = "L116_nax_lse1_m4", .p2_line = 115, .p2_calls = 4, .p2_tag = "L115_rr_lse_m4" },
            .{ .m = 5, .lse = true, .has_mask = true, .p1_line = 116, .p1_calls = 2, .p1_tag = "L116_nax_lse1_m5", .p2_line = 115, .p2_calls = 4, .p2_tag = "L115_rr_lse_m5" },
            .{ .m = 6, .lse = true, .has_mask = true, .p1_line = 116, .p1_calls = 2, .p1_tag = "L116_nax_lse1_m6", .p2_line = 115, .p2_calls = 4, .p2_tag = "L115_rr_lse_m6" },
            .{ .m = 7, .lse = true, .has_mask = true, .p1_line = 116, .p1_calls = 363, .p1_tag = "L116_nax_lse1_m7", .p2_line = 115, .p2_calls = 365, .p2_tag = "L115_rr_lse_m7" },
            .{ .m = 8, .lse = true, .has_mask = true, .p1_line = 116, .p1_calls = 2, .p1_tag = "L116_nax_lse1_m8", .p2_line = 115, .p2_calls = 4, .p2_tag = "L115_rr_lse_m8" },
            .{ .m = 4, .lse = true, .has_mask = false, .p1_line = 292, .p1_calls = 2, .p1_tag = "L292_nax_lse1_nm_m4", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 5, .lse = true, .has_mask = false, .p1_line = 292, .p1_calls = 2, .p1_tag = "L292_nax_lse1_nm_m5", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 6, .lse = true, .has_mask = false, .p1_line = 292, .p1_calls = 2, .p1_tag = "L292_nax_lse1_nm_m6", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 7, .lse = true, .has_mask = false, .p1_line = 292, .p1_calls = 2, .p1_tag = "L292_nax_lse1_nm_m7", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 8, .lse = true, .has_mask = false, .p1_line = 292, .p1_calls = 2, .p1_tag = "L292_nax_lse1_nm_m8", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },

            .{ .m = 4, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 104, .p1_tag = "L126_nax_lse0_m4", .p2_line = 124, .p2_calls = 106, .p2_tag = "L124_rr_k16_m4" },
            .{ .m = 5, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 80, .p1_tag = "L126_nax_lse0_m5", .p2_line = 124, .p2_calls = 82, .p2_tag = "L124_rr_k16_m5" },
            .{ .m = 6, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 37, .p1_tag = "L126_nax_lse0_m6", .p2_line = 124, .p2_calls = 39, .p2_tag = "L124_rr_k16_m6" },
            .{ .m = 7, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 19, .p1_tag = "L126_nax_lse0_m7", .p2_line = 124, .p2_calls = 21, .p2_tag = "L124_rr_k16_m7" },
            .{ .m = 8, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 19, .p1_tag = "L126_nax_lse0_m8", .p2_line = 124, .p2_calls = 21, .p2_tag = "L124_rr_k16_m8" },
            .{ .m = 9, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 1, .p1_tag = "L126_nax_lse0_m9", .p2_line = 124, .p2_calls = 1, .p2_tag = "L124_rr_k16_m9" },
            .{ .m = 10, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 1, .p1_tag = "L126_nax_lse0_m10", .p2_line = 124, .p2_calls = 1, .p2_tag = "L124_rr_k16_m10" },
            .{ .m = 11, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 0, .p1_tag = "L126_nax_lse0_m11", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 12, .lse = false, .has_mask = true, .p1_line = 126, .p1_calls = 2, .p1_tag = "L126_nax_lse0_m12", .p2_line = 124, .p2_calls = 2, .p2_tag = "L124_rr_k16_m12" },
            .{ .m = 4, .lse = false, .has_mask = false, .p1_line = 291, .p1_calls = 2, .p1_tag = "L291_nax_lse0_nm_m4", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 5, .lse = false, .has_mask = false, .p1_line = 291, .p1_calls = 2, .p1_tag = "L291_nax_lse0_nm_m5", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 6, .lse = false, .has_mask = false, .p1_line = 291, .p1_calls = 2, .p1_tag = "L291_nax_lse0_nm_m6", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 7, .lse = false, .has_mask = false, .p1_line = 291, .p1_calls = 2, .p1_tag = "L291_nax_lse0_nm_m7", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .m = 8, .lse = false, .has_mask = false, .p1_line = 291, .p1_calls = 2, .p1_tag = "L291_nax_lse0_nm_m8", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
        };

        for (nax_cases) |cs| {
            var x_rot = try allocInput(ctx, &.{ @intCast(cs.m), @intCast(k_dim) }, .float16);
            defer x_rot.deinit();
            fillF16(x_rot.slice(f16), 0xD200 + @as(u64, cs.m) * 4 + @as(u64, @intFromBool(cs.lse)) * 2 + @as(u64, @intFromBool(cs.has_mask)), 0.4);
            var ov1 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32, false);
            defer ov1.deinit();
            var oi1 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32, false);
            defer oi1.deinit();
            var om1 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32, false);
            defer om1.deinit();
            var os1 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32, false);
            defer os1.deinit();
            var ov2 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32, true);
            defer ov2.deinit();
            var oi2 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32, true);
            defer oi2.deinit();
            var om2 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32, true);
            defer om2.deinit();
            var os2 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32, true);
            defer os2.deinit();

            const p1_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define HINT8_STEP 15\n#define Q2_WIDE_NAX_SMALLM 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n", .{ v1_mpp_src, @intFromBool(cs.lse) });
            defer allocator.free(p1_hdr);
            const p1_ins = [_]qs.Tensor{ x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t };
            const p1_outs_l1 = [_]qs.Tensor{ ov1.t, oi1.t, om1.t, os1.t };
            const p1_outs_l0 = [_]qs.Tensor{ ov1.t, oi1.t };
            const p1_onames_l1 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
            const p1_onames_l0 = [_][]const u8{ "out_v", "out_i" };
            var v1_p1 = try compileV1Custom(allocator, ctx, if (cs.lse) "tnx_q2_g64_nax_smallm_lse1_k10" else "tnx_q2_g64_nax_smallm_lse0_k10", p1_hdr, v1_hint8_decode_src, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (cs.lse) &p1_onames_l1 else &p1_onames_l0, &.{
                .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(cs.has_mask) } },
                .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "XT", .value = .{ .dtype = .float16 } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            }, &p1_ins, if (cs.lse) &p1_outs_l1 else &p1_outs_l0);
            defer v1_p1.deinit(allocator);

            const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = cs.m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = cs.has_mask, .need_lse = cs.lse };
            const pso_p1 = if (cs.lse) pso_nax_lse1 else pso_nax_lse0;
            _ = try dispatchV1Custom(ctx, &v1_p1, &p1_ins, if (cs.lse) &p1_outs_l1 else &p1_outs_l0, .{ ntgs * 128, 1, 1 }, .{ 128, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2NaxSmallMWithPso(&enc, pso_p1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2.t, oi2.t, if (cs.lse) om2.t else null, if (cs.lse) os2.t else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const p1_pairs_l1 = [_]harness.OutputPair{
                .{ .name = "out_v", .v1 = ov1.gt, .v2 = ov2.gt },
                .{ .name = "out_i", .v1 = oi1.gt, .v2 = oi2.gt },
                .{ .name = "out_max", .v1 = om1.gt, .v2 = om2.gt },
                .{ .name = "out_sum", .v1 = os1.gt, .v2 = os2.gt },
            };
            const p1_pairs_l0 = p1_pairs_l1[0..2];
            try harness.verifyAllOutputsExact(if (cs.lse) &p1_pairs_l1 else p1_pairs_l0, cs.p1_tag);

            if ((cs.lse and cs.has_mask and cs.m == 7) or (!cs.lse and cs.has_mask and cs.m == 4)) {
                const nax_bnd = if (cs.lse) q2.q2_nax_smallm_lse1_bundle else q2.q2_nax_smallm_lse0_bundle;
                const MCtx = struct { spec: q2.Q2Pass1Spec, xr: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
                try harness.runGpuMutantSuite(
                    MCtx,
                    allocator,
                    ctx,
                    if (cs.lse) "L116_nax_lse1" else "L126_nax_lse0",
                    nax_bnd.fn_name_z,
                    nax_bnd.msl_source.?,
                    nax_bnd.math_mode,
                    if (cs.lse) &p1_pairs_l1 else p1_pairs_l0,
                    &.{.{
                        .patch = .{
                            .name = if (cs.lse) "q2_nax_lse1_qs_half" else "q2_nax_lse0_qs_half",
                            .site_class = .sign_or_scale,
                            .needle = "const half4 qs4 = half4(qs_cur);",
                            .replacement = "const half4 qs4 = half4(qs_cur * 0.5h);",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    }},
                    .{ .spec = p1_spec, .xr = x_rot.t, .wqq = wq_q2_v1.t, .wsq = ws_q2_v1.t, .wbq = wb_q2_v1.t, .m = mask.t, .ov = ov2.t, .oi = oi2.t, .om = if (cs.lse) om2.t else null, .os = if (cs.lse) os2.t else null },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try q2.encodeQ2NaxSmallMWithPso(&enc, pso, m.spec, m.xr, m.wqq, m.wsq, m.wbq, m.m, m.ov, m.oi, m.om, m.os);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
                // Restore clean ov2/oi2/(om2/os2) for chained rerank
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2NaxSmallMWithPso(&enc, pso_p1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2.t, oi2.t, if (cs.lse) om2.t else null, if (cs.lse) os2.t else null);
                enc.end();
                _ = try cb.commitAndWait();
            }

            if (do_timing and cs.p1_calls > 0) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                const V2P1 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2Pass1Spec, xr: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, cs.p1_line, cs.p1_tag, cs.p1_calls, if (cs.lse) q2.q2_nax_smallm_lse1_bundle else q2.q2_nax_smallm_lse0_bundle, if (cs.lse) &p1_pairs_l1 else p1_pairs_l0,
                    V1C{ .ctx = ctx, .v1 = &v1_p1, .ins = &p1_ins, .outs = if (cs.lse) &p1_outs_l1 else &p1_outs_l0, .g = .{ ntgs * 128, 1, 1 }, .tg = .{ 128, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2P1{ .ctx = ctx, .pso = pso_p1, .spec = p1_spec, .xr = x_rot.t, .wqq = wq_q2_v1.t, .wsq = ws_q2_v1.t, .wbq = wb_q2_v1.t, .m = mask.t, .ov = ov2.t, .oi = oi2.t, .om = if (cs.lse) om2.t else null, .os = if (cs.lse) os2.t else null },
                    struct { fn f(c: V2P1, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try q2.encodeQ2NaxSmallMWithPso(&enc, c.pso, c.spec, c.xr, c.wqq, c.wsq, c.wbq, c.m, c.ov, c.oi, c.om, c.os);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }

            // Chained Rerank (`L115` lse, `L124` nolse_k16) at NUM_TGS=3880 for every served M!
            if (cs.p2_line != 0) {
                const topk: u32 = if (cs.lse) 16 else 1;
                var tid1 = try allocGuarded(ctx, if (cs.lse) &.{ @intCast(cs.m), @intCast(topk) } else &.{@intCast(cs.m)}, .int32, false);
                defer tid1.deinit();
                var tlp1 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(topk) }, .float32, false);
                defer tlp1.deinit();
                var tid2 = try allocGuarded(ctx, if (cs.lse) &.{ @intCast(cs.m), @intCast(topk) } else &.{@intCast(cs.m)}, .int32, true);
                defer tid2.deinit();
                var tlp2 = try allocGuarded(ctx, &.{ @intCast(cs.m), @intCast(topk) }, .float32, true);
                defer tlp2.deinit();

                const p2_hdr = if (cs.lse)
                    "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n#define RETURN_TOPK 1\n#define RERANK_K 32\n"
                else
                    "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define RETURN_TOPK 0\n#define RERANK_K 16\n";
                const p2_ins_l1 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t, om1.t, os1.t };
                const p2_ins_l0 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t };
                const p2_in_l1 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
                const p2_in_l0 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
                const p2_outs_l1 = [_]qs.Tensor{ tid1.t, tlp1.t };
                const p2_outs_l0 = [_]qs.Tensor{tid1.t};
                const p2_on_l1 = [_][]const u8{ "top_ids", "top_lps" };
                const p2_on_l0 = [_][]const u8{"top_ids"};
                var v1_p2 = try compileV1Custom(allocator, ctx, if (cs.lse) "tnx_q2_top32_rerank_blk_lse" else "tnx_q2_top32_rerank_blk_nolse_k16", p2_hdr, v1_hint8_decode_src, if (cs.lse) &p2_in_l1 else &p2_in_l0, if (cs.lse) &p2_on_l1 else &p2_on_l0, &.{
                    .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                    .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                    .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                    .{ .name = "TOPK", .value = .{ .int = @intCast(topk) } },
                    .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "XT", .value = .{ .dtype = .float16 } },
                    .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
                }, if (cs.lse) &p2_ins_l1 else &p2_ins_l0, if (cs.lse) &p2_outs_l1 else &p2_outs_l0);
                defer v1_p2.deinit(allocator);

                const p2_spec: q2.Q2RerankBlkSpec = .{ .m_rows = cs.m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = ntgs, .topk = topk, .need_lse = cs.lse };
                const pso_p2 = if (cs.lse) pso_rr_lse else pso_rr_k16;
                _ = try dispatchV1Custom(ctx, &v1_p2, if (cs.lse) &p2_ins_l1 else &p2_ins_l0, if (cs.lse) &p2_outs_l1 else &p2_outs_l0, .{ 256, cs.m, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2RerankBlkWithPso(&enc, pso_p2, p2_spec, x_rot.t, wq.t, ws.t, ov2.t, oi2.t, if (cs.lse) om2.t else null, if (cs.lse) os2.t else null, tid2.t, if (cs.lse) tlp2.t else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const p2_pairs_l1 = [_]harness.OutputPair{
                    .{ .name = "top_ids", .v1 = tid1.gt, .v2 = tid2.gt },
                    .{ .name = "top_lps", .v1 = tlp1.gt, .v2 = tlp2.gt },
                };
                const p2_pairs_l0 = p2_pairs_l1[0..1];
                try harness.verifyAllOutputsExact(if (cs.lse) &p2_pairs_l1 else p2_pairs_l0, cs.p2_tag);

                if ((cs.lse and cs.m == 7) or (!cs.lse and cs.m == 4)) {
                    const bnd = if (cs.lse) q2.q2_rerank_blk_lse_bundle else q2.q2_rerank_blk_nolse_k16_bundle;
                    const MCtx = struct { spec: q2.Q2RerankBlkSpec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, tid: qs.Tensor, tlp: ?qs.Tensor };
                    try harness.runGpuMutantSuite(
                        MCtx,
                        allocator,
                        ctx,
                        cs.p2_tag,
                        bnd.fn_name_z,
                        bnd.msl_source.?,
                        bnd.math_mode,
                        if (cs.lse) &p2_pairs_l1 else p2_pairs_l0,
                        &.{.{
                            .patch = .{
                                .name = if (cs.lse) "rerank_lse_neg" else "rerank_k16_neg",
                                .site_class = .sign_or_scale,
                                .needle = "acc = fma(d, ws_cur, acc);",
                                .replacement = "acc = fma(-d, ws_cur, acc);",
                            },
                            .killed_outputs = &.{.{ .output_idx = if (cs.lse) @as(usize, 1) else @as(usize, 0), .min_kills = 1 }},
                        }},
                        .{ .spec = p2_spec, .xr = x_rot.t, .wq = wq.t, .ws = ws.t, .ov = ov2.t, .oi = oi2.t, .om = if (cs.lse) om2.t else null, .os = if (cs.lse) os2.t else null, .tid = tid2.t, .tlp = if (cs.lse) tlp2.t else null },
                        struct {
                            fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try q2.encodeQ2RerankBlkWithPso(&enc, pso, m.spec, m.xr, m.wq, m.ws, m.ov, m.oi, m.om, m.os, m.tid, m.tlp);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                        }.run,
                    );
                }

                if (do_timing and cs.p2_calls > 0) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                    const V2P2 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2RerankBlkSpec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, tid: qs.Tensor, tlp: ?qs.Tensor };
                    try runAbbaOrRetry8x(
                        allocator, ctx, tracker, cs.p2_line, cs.p2_tag, cs.p2_calls, if (cs.lse) q2.q2_rerank_blk_lse_bundle else q2.q2_rerank_blk_nolse_k16_bundle, if (cs.lse) &p2_pairs_l1 else p2_pairs_l0,
                        V1C{ .ctx = ctx, .v1 = &v1_p2, .ins = if (cs.lse) &p2_ins_l1 else &p2_ins_l0, .outs = if (cs.lse) &p2_outs_l1 else &p2_outs_l0, .g = .{ 256, cs.m, 1 }, .tg = .{ 256, 1, 1 } },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                        V2P2{ .ctx = ctx, .pso = pso_p2, .spec = p2_spec, .xr = x_rot.t, .wq = wq.t, .ws = ws.t, .ov = ov2.t, .oi = oi2.t, .om = if (cs.lse) om2.t else null, .os = if (cs.lse) os2.t else null, .tid = tid2.t, .tlp = if (cs.lse) tlp2.t else null },
                        struct { fn f(c: V2P2, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try q2.encodeQ2RerankBlkWithPso(&enc, c.pso, c.spec, c.xr, c.wq, c.ws, c.ov, c.oi, c.om, c.os, c.tid, c.tlp);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                }
            }
        }
    }

    // 3. Q2 GEMV Top-32 (ALL 12 served (BM, HAS_MASK, LSE) rows) + Chained Rerank (`L153/L155`, NUM_TGS=1940, M=1..3!)
    {
        const ntgs = q2.numTgsForGemv(vocab); // 1940
        const GemvCase = struct {
            bm: u32, lse: bool, has_mask: bool,
            p1_line: u32, p1_calls: u64, p1_tag: []const u8,
            p2_line: u32, p2_calls: u64, p2_tag: []const u8,
        };
        const gemv_cases = [_]GemvCase{
            .{ .bm = 1, .lse = false, .has_mask = true, .p1_line = 363, .p1_calls = 3, .p1_tag = "L363_gemv_bm1_l0_m1", .p2_line = 155, .p2_calls = 7, .p2_tag = "L155_rr_k16_m1" },
            .{ .bm = 2, .lse = false, .has_mask = true, .p1_line = 754, .p1_calls = 2, .p1_tag = "L754_gemv_bm2_l0_m1", .p2_line = 155, .p2_calls = 6, .p2_tag = "L155_rr_k16_m2" },
            .{ .bm = 3, .lse = false, .has_mask = true, .p1_line = 173, .p1_calls = 111, .p1_tag = "L173_gemv_bm3_l0_m1", .p2_line = 155, .p2_calls = 113, .p2_tag = "L155_rr_k16_m3" },
            .{ .bm = 1, .lse = false, .has_mask = false, .p1_line = 347, .p1_calls = 4, .p1_tag = "L347_gemv_bm1_l0_m0", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .bm = 2, .lse = false, .has_mask = false, .p1_line = 348, .p1_calls = 4, .p1_tag = "L348_gemv_bm2_l0_m0", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .bm = 3, .lse = false, .has_mask = false, .p1_line = 755, .p1_calls = 2, .p1_tag = "L755_gemv_bm3_l0_m0", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },

            .{ .bm = 1, .lse = true, .has_mask = true, .p1_line = 260, .p1_calls = 14, .p1_tag = "L260_gemv_bm1_l1_m1", .p2_line = 153, .p2_calls = 16, .p2_tag = "L153_rr_lse_m1" },
            .{ .bm = 2, .lse = true, .has_mask = true, .p1_line = 261, .p1_calls = 14, .p1_tag = "L261_gemv_bm2_l1_m1", .p2_line = 153, .p2_calls = 16, .p2_tag = "L153_rr_lse_m2" },
            .{ .bm = 3, .lse = true, .has_mask = true, .p1_line = 177, .p1_calls = 94, .p1_tag = "L177_gemv_bm3_l1_m1", .p2_line = 153, .p2_calls = 96, .p2_tag = "L153_rr_lse_m3" },
            .{ .bm = 1, .lse = true, .has_mask = false, .p1_line = 756, .p1_calls = 2, .p1_tag = "L756_gemv_bm1_l1_m0", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .bm = 2, .lse = true, .has_mask = false, .p1_line = 757, .p1_calls = 2, .p1_tag = "L757_gemv_bm2_l1_m0", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
            .{ .bm = 3, .lse = true, .has_mask = false, .p1_line = 758, .p1_calls = 2, .p1_tag = "L758_gemv_bm3_l1_m0", .p2_line = 0, .p2_calls = 0, .p2_tag = "" },
        };

        for (gemv_cases) |gc| {
            var x_rot = try allocInput(ctx, &.{ @intCast(gc.bm), @intCast(k_dim) }, .float16);
            defer x_rot.deinit();
            fillF16(x_rot.slice(f16), 0xD400 + @as(u64, gc.bm) * 4 + @as(u64, @intFromBool(gc.lse)) * 2 + @as(u64, @intFromBool(gc.has_mask)), 0.4);
            var ov1 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs), 4 }, .float32, false);
            defer ov1.deinit();
            var oi1 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs), 4 }, .int32, false);
            defer oi1.deinit();
            var om1 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs) }, .float32, false);
            defer om1.deinit();
            var os1 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs) }, .float32, false);
            defer os1.deinit();
            var ov2 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs), 4 }, .float32, true);
            defer ov2.deinit();
            var oi2 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs), 4 }, .int32, true);
            defer oi2.deinit();
            var om2 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs) }, .float32, true);
            defer om2.deinit();
            var os2 = try allocGuarded(ctx, &.{ @intCast(gc.bm), @intCast(ntgs) }, .float32, true);
            defer os2.deinit();

            const p1_hdr = try std.fmt.allocPrint(allocator, "#define HINT8_STEP 15\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n#define STAGE_X 1\n#define SUM64_TG 1\n", .{@intFromBool(gc.lse)});
            defer allocator.free(p1_hdr);
            const p1_ins = [_]qs.Tensor{ x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t };
            const p1_outs_l1 = [_]qs.Tensor{ ov1.t, oi1.t, om1.t, os1.t };
            const p1_outs_l0 = [_]qs.Tensor{ ov1.t, oi1.t };
            const p1_onames_l1 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
            const p1_onames_l0 = [_][]const u8{ "out_v", "out_i" };
            var v1_p1 = try compileV1Custom(allocator, ctx, if (gc.lse) "tnx_q2_g64_gemv_top32_lse1_k10_sx1_sg1" else "tnx_q2_g64_gemv_top32_lse0_k10_sx1_sg1", p1_hdr, v1_hint8_decode_src, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (gc.lse) &p1_onames_l1 else &p1_onames_l0, &.{
                .{ .name = "BM", .value = .{ .int = @intCast(gc.bm) } },
                .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(gc.has_mask) } },
                .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "XT", .value = .{ .dtype = .float16 } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            }, &p1_ins, if (gc.lse) &p1_outs_l1 else &p1_outs_l0);
            defer v1_p1.deinit(allocator);

            const bundle = try q2.q2GemvBundleFor(gc.bm, gc.lse);
            const pso_p1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
            const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = gc.bm, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = gc.has_mask, .need_lse = gc.lse };
            _ = try dispatchV1Custom(ctx, &v1_p1, &p1_ins, if (gc.lse) &p1_outs_l1 else &p1_outs_l0, .{ ntgs * 256, 1, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2GemvTop32WithPso(&enc, pso_p1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2.t, oi2.t, if (gc.lse) om2.t else null, if (gc.lse) os2.t else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const p1_pairs_l1 = [_]harness.OutputPair{
                .{ .name = "out_v", .v1 = ov1.gt, .v2 = ov2.gt },
                .{ .name = "out_i", .v1 = oi1.gt, .v2 = oi2.gt },
                .{ .name = "out_max", .v1 = om1.gt, .v2 = om2.gt },
                .{ .name = "out_sum", .v1 = os1.gt, .v2 = os2.gt },
            };
            const p1_pairs_l0 = p1_pairs_l1[0..2];
            try harness.verifyAllOutputsExact(if (gc.lse) &p1_pairs_l1 else p1_pairs_l0, gc.p1_tag);

            if (gc.has_mask and (!gc.lse or gc.bm == 3)) {
                const MCtx = struct { spec: q2.Q2Pass1Spec, xr: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
                const mut_name: []const u8 = if (gc.lse)
                    "q2_gemv_bm3_lse1_qs_half"
                else switch (gc.bm) {
                    1 => "q2_gemv_bm1_lse0_qs_half",
                    2 => "q2_gemv_bm2_lse0_qs_half",
                    else => "q2_gemv_bm3_lse0_qs_half",
                };
                try harness.runGpuMutantSuite(
                    MCtx,
                    allocator,
                    ctx,
                    gc.p1_tag,
                    bundle.fn_name_z,
                    bundle.msl_source.?,
                    bundle.math_mode,
                    if (gc.lse) &p1_pairs_l1 else p1_pairs_l0,
                    &.{.{
                        .patch = .{
                            .name = mut_name,
                            .site_class = .sign_or_scale,
                            .needle = "(ACC_) = fma(d_, qs_f, fma(sx_, qb_f, (ACC_)));",
                            .replacement = "(ACC_) = fma(d_, qs_f * 0.5f, fma(sx_, qb_f, (ACC_)));",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    }},
                    .{ .spec = p1_spec, .xr = x_rot.t, .wqq = wq_q2_v1.t, .wsq = ws_q2_v1.t, .wbq = wb_q2_v1.t, .m = mask.t, .ov = ov2.t, .oi = oi2.t, .om = if (gc.lse) om2.t else null, .os = if (gc.lse) os2.t else null },
                    struct {
                        fn run(c: *qs.Context, pso: qs.Pipeline, m: MCtx) !void {
                            var cb = try c.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try q2.encodeQ2GemvTop32WithPso(&enc, pso, m.spec, m.xr, m.wqq, m.wsq, m.wbq, m.m, m.ov, m.oi, m.om, m.os);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                    }.run,
                );
                // Restore clean ov2/oi2/(om2/os2) before chained rerank
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2GemvTop32WithPso(&enc, pso_p1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2.t, oi2.t, if (gc.lse) om2.t else null, if (gc.lse) os2.t else null);
                enc.end();
                _ = try cb.commitAndWait();
            }

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                const V2P1 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2Pass1Spec, xr: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
                try runAbbaOrRetry8x(
                    allocator, ctx, tracker, gc.p1_line, gc.p1_tag, gc.p1_calls, bundle, if (gc.lse) &p1_pairs_l1 else p1_pairs_l0,
                    V1C{ .ctx = ctx, .v1 = &v1_p1, .ins = &p1_ins, .outs = if (gc.lse) &p1_outs_l1 else &p1_outs_l0, .g = .{ ntgs * 256, 1, 1 }, .tg = .{ 256, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2P1{ .ctx = ctx, .pso = pso_p1, .spec = p1_spec, .xr = x_rot.t, .wqq = wq_q2_v1.t, .wsq = ws_q2_v1.t, .wbq = wb_q2_v1.t, .m = mask.t, .ov = ov2.t, .oi = oi2.t, .om = if (gc.lse) om2.t else null, .os = if (gc.lse) os2.t else null },
                    struct { fn f(c: V2P1, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try q2.encodeQ2GemvTop32WithPso(&enc, c.pso, c.spec, c.xr, c.wqq, c.wsq, c.wbq, c.m, c.ov, c.oi, c.om, c.os);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
            }

            // Chained Rerank (`L153` lse, `L155` nolse_k16) at NUM_TGS=1940 for ALL M=1,2,3 (0-ULP compared + timed!)
            if (gc.p2_line != 0) {
                const topk: u32 = if (gc.lse) 16 else 1;
                var tid1 = try allocGuarded(ctx, if (gc.lse) &.{ @intCast(gc.bm), 16 } else &.{@intCast(gc.bm)}, .int32, false);
                defer tid1.deinit();
                var tlp1 = try allocGuarded(ctx, &.{ @intCast(gc.bm), 16 }, .float32, false);
                defer tlp1.deinit();
                var tid2 = try allocGuarded(ctx, if (gc.lse) &.{ @intCast(gc.bm), 16 } else &.{@intCast(gc.bm)}, .int32, true);
                defer tid2.deinit();
                var tlp2 = try allocGuarded(ctx, &.{ @intCast(gc.bm), 16 }, .float32, true);
                defer tlp2.deinit();

                const p2_hdr = if (gc.lse)
                    "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n#define RETURN_TOPK 1\n#define RERANK_K 32\n"
                else
                    "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define RETURN_TOPK 0\n#define RERANK_K 16\n";
                const p2_ins_l1 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t, om1.t, os1.t };
                const p2_ins_l0 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t };
                const p2_in_l1 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
                const p2_in_l0 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
                const p2_outs_l1 = [_]qs.Tensor{ tid1.t, tlp1.t };
                const p2_outs_l0 = [_]qs.Tensor{tid1.t};
                const p2_on_l1 = [_][]const u8{ "top_ids", "top_lps" };
                const p2_on_l0 = [_][]const u8{"top_ids"};
                var v1_p2 = try compileV1Custom(allocator, ctx, if (gc.lse) "tnx_q2_top32_rerank_blk_lse" else "tnx_q2_top32_rerank_blk_nolse_k16", p2_hdr, v1_hint8_decode_src, if (gc.lse) &p2_in_l1 else &p2_in_l0, if (gc.lse) &p2_on_l1 else &p2_on_l0, &.{
                    .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                    .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                    .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                    .{ .name = "TOPK", .value = .{ .int = @intCast(topk) } },
                    .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "XT", .value = .{ .dtype = .float16 } },
                    .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
                }, if (gc.lse) &p2_ins_l1 else &p2_ins_l0, if (gc.lse) &p2_outs_l1 else &p2_outs_l0);
                defer v1_p2.deinit(allocator);

                const p2_spec: q2.Q2RerankBlkSpec = .{ .m_rows = gc.bm, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = ntgs, .topk = topk, .need_lse = gc.lse };
                const pso_p2 = if (gc.lse) pso_rr_lse else pso_rr_k16;
                _ = try dispatchV1Custom(ctx, &v1_p2, if (gc.lse) &p2_ins_l1 else &p2_ins_l0, if (gc.lse) &p2_outs_l1 else &p2_outs_l0, .{ 256, gc.bm, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2RerankBlkWithPso(&enc, pso_p2, p2_spec, x_rot.t, wq.t, ws.t, ov2.t, oi2.t, if (gc.lse) om2.t else null, if (gc.lse) os2.t else null, tid2.t, if (gc.lse) tlp2.t else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const p2_pairs_l1 = [_]harness.OutputPair{
                    .{ .name = "top_ids", .v1 = tid1.gt, .v2 = tid2.gt },
                    .{ .name = "top_lps", .v1 = tlp1.gt, .v2 = tlp2.gt },
                };
                const p2_pairs_l0 = p2_pairs_l1[0..1];
                try harness.verifyAllOutputsExact(if (gc.lse) &p2_pairs_l1 else p2_pairs_l0, gc.p2_tag);

                if (do_timing) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                    const V2P2 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2RerankBlkSpec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, tid: qs.Tensor, tlp: ?qs.Tensor };
                    try runAbbaOrRetry8x(
                        allocator, ctx, tracker, gc.p2_line, gc.p2_tag, gc.p2_calls, if (gc.lse) q2.q2_rerank_blk_lse_bundle else q2.q2_rerank_blk_nolse_k16_bundle, if (gc.lse) &p2_pairs_l1 else p2_pairs_l0,
                        V1C{ .ctx = ctx, .v1 = &v1_p2, .ins = if (gc.lse) &p2_ins_l1 else &p2_ins_l0, .outs = if (gc.lse) &p2_outs_l1 else &p2_outs_l0, .g = .{ 256, gc.bm, 1 }, .tg = .{ 256, 1, 1 } },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                        V2P2{ .ctx = ctx, .pso = pso_p2, .spec = p2_spec, .xr = x_rot.t, .wq = wq.t, .ws = ws.t, .ov = ov2.t, .oi = oi2.t, .om = if (gc.lse) om2.t else null, .os = if (gc.lse) os2.t else null, .tid = tid2.t, .tlp = if (gc.lse) tlp2.t else null },
                        struct { fn f(c: V2P2, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try q2.encodeQ2RerankBlkWithPso(&enc, c.pso, c.spec, c.xr, c.wq, c.ws, c.ov, c.oi, c.om, c.os, c.tid, c.tlp);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                }
            }
        }
    }
    std.debug.print("[PR15-D] PASS: L750 + Q2 NAX SmallM + Q2 GEMV (all 12 rows) + Rerank 3880/1940 (VOCAB=248320, 55 rows) 0-ULP + 9 sentinel mutants\n", .{});
}

// =============================================================================
// Entry points: parity (no timing) and 1-process A/B/B/A speed gate
// =============================================================================

fn runAll(do_timing: bool) !void {
    try verifyServedPluginDigests();

    const allocator = std.heap.c_allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const h4l_hdr = try extractH4lFastHeader(allocator);
    defer allocator.free(h4l_hdr);

    var tracker: harness.SpeedGateTracker = .{};
    const tr_opt: ?*harness.SpeedGateTracker = if (do_timing) &tracker else null;

    // Run every family before failing so a single gate run always reports all four families' results.
    var first_err: ?anyerror = null;
    runFamilyA(allocator, &ctx, h4l_hdr, do_timing, tr_opt) catch |err| {
        std.debug.print("[PR15-A] FAIL: {s}\n", .{@errorName(err)});
        if (first_err == null) first_err = err;
    };
    runFamilyB(allocator, &ctx, do_timing, tr_opt) catch |err| {
        std.debug.print("[PR15-B] FAIL: {s}\n", .{@errorName(err)});
        if (first_err == null) first_err = err;
    };
    runFamilyC(allocator, &ctx, do_timing, tr_opt) catch |err| {
        std.debug.print("[PR15-C] FAIL: {s}\n", .{@errorName(err)});
        if (first_err == null) first_err = err;
    };
    runFamilyD(allocator, &ctx, do_timing, tr_opt) catch |err| {
        std.debug.print("[PR15-D] FAIL: {s}\n", .{@errorName(err)});
        if (first_err == null) first_err = err;
    };

    if (do_timing) {
        tracker.finish(EXPECTED_TIMED_ROWS, "pr15_dflash2_verify") catch |err| {
            if (first_err == null) first_err = err;
        };
    }
    if (first_err) |err| return err;
}

fn runFamilyCOnly(do_timing: bool) !void {
    try verifyServedPluginDigests();

    const allocator = std.heap.c_allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var tracker: harness.SpeedGateTracker = .{};
    const tr_opt: ?*harness.SpeedGateTracker = if (do_timing) &tracker else null;

    try runFamilyC(allocator, &ctx, do_timing, tr_opt);
    if (do_timing) {
        try tracker.finish(FAMILY_C_EXPECTED_TIMED_ROWS, "dflash2_kgdag");
    }
}

test "gpu-pr15-dflash2-verify-parity: 0-ULP + oracles + 28 sentinel GPU mutants across all 4 families" {
    try runAll(false);
}

test "gpu-pr15-dflash2-verify-abba: 0-ULP + 1-process M5 Ultra speed gate across 477 served (row, shape) entries" {
    try runAll(true);
}

test "gpu-dflash2-kgdag-parity: 0-ULP + f64 SDPA oracle + 14 sentinel GPU mutants across Family C (DFlash2)" {
    try runFamilyCOnly(false);
}

test "gpu-dflash2-kgdag-abba: 0-ULP + 1-process M5 Ultra speed gate across 394 served DFlash2 (row, shape) entries" {
    try runFamilyCOnly(true);
}
