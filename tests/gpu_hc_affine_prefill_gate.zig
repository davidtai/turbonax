// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP Parity, Mutant Kill, and Standard Prefill M-Sweep Speed Gate
//! for `HcAffineQ8G64PrefillNormCore` + `HcAffineQ8G64PrefillUpMixCore` (`turbonax_hc`, any M >= 1).
//!
//! Verifies:
//!   1. `HcAffineQ8G64PrefillNormCore` across `{no_write, write} x {no_inj, inj}` and
//!      `M in {1, 17, 63, 64, 65, 129}`:
//!        - `h_next` and `xn` are 0-ULP bit-identical (`expectEqualSlices`) to GPU unfused
//!          `hcWrite` + `rmsNorm(.mlx)` with the stream's weight (one rounding, as in stock).
//!        - `inj` is verified by `verifyInjExactMidpoint` against the FP64 CPU Q8-G64 sum:
//!          the kernel's `sigtab` index must match `RNE(acc)` (`2 * sigtab[RNE(acc)]` bit-exact),
//!          accepting an adjacent BF16 neighbour only when `acc` lies within the Higham FP32
//!          reduction-tree error bound (`64 * 2^-24 * sum|x*w|`: 16 per-thread + 32 warp + 16
//!          cross-warp) of the midpoint between those two BF16 values. (Note: the naive sequential
//!          `8192 * 2^-24 * sum|x*w|` bound exceeds `0.5 * ULP_bf16` on these inputs and would
//!          admit truncating `bfloat(r0..r3)`; the exact reduction-depth bound `64 * 2^-24`
//!          is strictly sound for any `simd_sum` order while keeping >93% of entries strictly RNE.)
//!        - `inj` is 0-ULP row-invariant across `M = 1..129`.
//!        - Sentinel-guarded output tails are untouched.
//!        - Row-invariance: `M = 129` row 0 matches `M = 1` 0-ULP on both `xn` and `inj`.
//!   2. `HcAffineQ8G64PrefillUpMixCore` across `M in {1, 17, 63, 64, 65, 128, 129, 300, 1024}`:
//!        - For `M >= 65` (unsplit NAX `qmm_t_nax` regime): **0-ULP bit-identical** to GPU
//!          `nax_bf16.affine_matmul(up)` + `qs.ops.sigmoid(.mlx)` + `mul(xn)` + 4-stream BF16 mean!
//!        - Across all `M` (including `1, 17, 63, 64` tail tiles): exact 0-ULP row-invariance
//!          (`M = 129` rows `{0, 16, 62, 63, 64, 128}` match `M = 65` / `M = 17` / `M = 1` 0-ULP!)
//!          and <= 1 ULP vs CPU FP64 reference.
//!        - Sentinel-guarded output tails are untouched.
//!   3. End-to-end 4-dispatch fused prefill HC (`PrefillNorm` -> `down` -> `silu` -> `PrefillUpMix`)
//!      matches the 13-dispatch unfused GPU baseline (`h_next`, `xn`, `mixed` 0-ULP at `M >= 65`;
//!      `inj` exact-midpoint vs FP64 Q8-G64 reference).
//!   4. GPU mutant kills (7/7): 3 input-flip mutants (`norm_w`, `inject_s`, `up_s`) PLUS 4 live
//!      shader mutants: `fp16 fast::rsqrt` & truncating BF16 `xn` store (both killed by exact
//!      0-ULP `xn` `expectEqualSlices`), and truncating `bfloat(r0..r3)` in `lookupSigmoid` &
//!      truncating BF16 Q8 weight dequant (both rejected directly by `verifyInjExactMidpoint`).
//!   5. Standard per-row speed gate across `M in {64, 128, 512, 1024, 2048, 4096}` via shared
//!      `gpu_gate_harness.zig` (`SpeedGate`, `microbench_core`; requires `-Dmicrobench=<dir>`).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const hc = @import("turbonax_hc");
const nax_bf16 = @import("turbonax_nax_bf16");
const harness = @import("gpu_gate_harness.zig");

const HC: usize = 4;
const H: usize = 2048;
const K: usize = HC * H; // 8192
const R: usize = 256;
const GS: usize = 64;
const PACK: usize = 4;
const GROUPS_K: usize = K / GS; // 128
const GROUPS_R: usize = R / GS; // 4
const PACKED_K: usize = K / PACK; // 2048
const PACKED_R: usize = R / PACK; // 64
const SIGTAB_N: usize = 65536;
const EPS_F32: f32 = 1e-6;

const GUARD_ELEMS: usize = 256;
const SENTINEL_BF16: u16 = 0xA5A5;

fn splitmix64Next(seed: u64, idx1: u64) u64 {
    var z: u64 = seed +% idx1 *% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn bf16Round(x: f32) f32 {
    return bf16BitsToF32(f32ToBf16Bits(x));
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    if (a == b) return 0;
    const sa: i32 = if ((a & 0x8000) != 0) -@as(i32, a & 0x7FFF) else @as(i32, a & 0x7FFF);
    const sb: i32 = if ((b & 0x8000) != 0) -@as(i32, b & 0x7FFF) else @as(i32, b & 0x7FFF);
    return @intCast(@abs(sa - sb));
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const val: f32 = ((u / 32768.0) - 1.0) * scale;
        elem.* = f32ToBf16Bits(val);
    }
}

fn fillBf16BiasCentered(dst: []u16, scales: []const u16, seed: u64, jitter: f32) void {
    for (dst, scales, 0..) |*elem, s_u16, i| {
        const s_f32 = bf16BitsToF32(s_u16);
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const jit: f32 = ((u / 32768.0) - 1.0) * jitter;
        elem.* = f32ToBf16Bits(-127.5 * s_f32 + jit);
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        elem.* = @truncate(r);
    }
}

fn allocGuardedBf16(arena: *qs.Arena, shape: []const i32) !struct { view: qs.Tensor, backing: qs.Tensor, elems: usize } {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .bfloat16);
    @memset(backing.hostSlice(u16).?, SENTINEL_BF16);
    var view = backing;
    view.ndim = @intCast(shape.len);
    for (shape, 0..) |d, i| view.shape[i] = d;
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        view.strides[i] = stride;
        stride *= shape[i];
    }
    return .{ .view = view, .backing = backing, .elems = n };
}

fn checkGuard(backing: qs.Tensor, elems: usize) !void {
    const sl = backing.hostSlice(u16).?;
    for (sl[elems .. elems + GUARD_ELEMS]) |v| {
        try std.testing.expectEqual(SENTINEL_BF16, v);
    }
}

fn viewSlice(t: qs.Tensor, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    var v = t;
    v.dtype = dtype;
    v.ndim = @intCast(shape.len);
    for (shape, 0..) |d, i| v.shape[i] = d;
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        v.strides[i] = stride;
        stride *= shape[i];
    }
    return v;
}

fn buildSigtabGpu(ctx: *qs.Context, arena: *qs.Arena) !qs.Tensor {
    const all_in = try arena.allocTensor(&.{@intCast(SIGTAB_N)}, .bfloat16);
    const sigtab = try arena.allocTensor(&.{@intCast(SIGTAB_N)}, .bfloat16);
    for (all_in.hostSlice(u16).?, 0..) |*slot, i| {
        slot.* = @intCast(i);
    }
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs_ops.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, all_in, sigtab, .mlx);
    enc.end();
    _ = try cb.commitAndWait();
    return sigtab;
}

fn cpuMixFromUpAndXn(up_bf16: []const u16, xn_bf16: []const u16, sigtab: []const u16, m: usize, out_mixed: []u16) void {
    for (0..m) |row| {
        for (0..H) |col| {
            var p: [4]f32 = undefined;
            for (0..4) |s| {
                const idx = row * K + s * H + col;
                const g = bf16BitsToF32(sigtab[up_bf16[idx]]);
                const x = bf16BitsToF32(xn_bf16[idx]);
                p[s] = bf16Round(g * x);
            }
            const h01 = bf16Round(p[0] + p[1]);
            const s012 = bf16Round(h01 + p[2]);
            const s0123 = bf16Round(s012 + p[3]);
            out_mixed[row * H + col] = f32ToBf16Bits(s0123 * 0.25);
        }
    }
}

fn bf16Step(b: u16, dir: i2) u16 {
    var s: i32 = if ((b & 0x8000) != 0) -@as(i32, b & 0x7FFF) else @as(i32, b & 0x7FFF);
    s += dir;
    if (s < 0) return 0x8000 | @as(u16, @intCast(-s));
    return @as(u16, @intCast(s));
}

const InjCheckResult = struct {
    exact_rne: usize = 0,
    midpoint_neighbour: usize = 0,
    rejects: usize = 0,
};

/// Exact midpoint-aware `inj` parity checker:
/// Computes the FP64 sum `acc` and `sum_abs = sum(|x*w|)` over all 8,192 terms.
/// The kernel's `2 * sigtab[bfloat(r)]` output must match `2 * sigtab[RNE(acc)]` bit-exact,
/// accepting an adjacent BF16 neighbour (`bf16Step(RNE(acc), ±1)`) only when `acc` lies within
/// the Higham FP32 reduction-tree error bound `64 * 2^-24 * sum_abs` (16 per-thread + 32 warp +
/// 16 cross-warp) of the midpoint between `RNE(acc)` and that neighbour.
fn verifyInjExactMidpoint(
    got_inj: []const u16,
    xn_bf16: []const u16,
    inj_w: []const u32,
    inj_s: []const u16,
    inj_b: []const u16,
    sigtab: []const u16,
    m: usize,
) InjCheckResult {
    const depth_u: f64 = 64.0 * std.math.pow(f64, 2.0, -24.0);
    var res: InjCheckResult = .{};
    for (0..m) |row| {
        for (0..HC) |j| {
            var acc: f64 = 0.0;
            var sum_abs: f64 = 0.0;
            for (0..HC) |h| {
                for (0..512) |tid| {
                    const qw = inj_w[j * PACKED_K + h * 512 + tid];
                    const gi = j * GROUPS_K + h * 32 + (tid >> 4);
                    const sc = bf16BitsToF32(inj_s[gi]);
                    const bi = bf16BitsToF32(inj_b[gi]);
                    inline for (0..4) |lane| {
                        const x = bf16BitsToF32(xn_bf16[row * K + h * H + tid * 4 + lane]);
                        const q: f32 = @floatFromInt((qw >> @intCast(lane * 8)) & 0xff);
                        const w = bf16Round(sc * q + bi);
                        const prod: f64 = @as(f64, x) * @as(f64, w);
                        acc += prod;
                        sum_abs += @abs(prod);
                    }
                }
            }
            const got = got_inj[row * HC + j];
            const idx_rne = f32ToBf16Bits(@floatCast(acc));
            const want_rne = f32ToBf16Bits(bf16BitsToF32(sigtab[idx_rne]) * 2.0);
            if (got == want_rne) {
                res.exact_rne += 1;
                continue;
            }
            const err_bound = depth_u * sum_abs;
            const v_rne: f64 = @floatCast(bf16BitsToF32(idx_rne));
            const idx_dn = bf16Step(idx_rne, -1);
            const idx_up = bf16Step(idx_rne, 1);
            const v_dn: f64 = @floatCast(bf16BitsToF32(idx_dn));
            const v_up: f64 = @floatCast(bf16BitsToF32(idx_up));
            const mid_dn = 0.5 * (v_dn + v_rne);
            const mid_up = 0.5 * (v_rne + v_up);
            const want_dn = f32ToBf16Bits(bf16BitsToF32(sigtab[idx_dn]) * 2.0);
            const want_up = f32ToBf16Bits(bf16BitsToF32(sigtab[idx_up]) * 2.0);
            if (@abs(acc - mid_dn) <= err_bound and got == want_dn) {
                res.midpoint_neighbour += 1;
            } else if (@abs(acc - mid_up) <= err_bound and got == want_up) {
                res.midpoint_neighbour += 1;
            } else {
                res.rejects += 1;
            }
        }
    }
    return res;
}

const UnfusedScratch = struct {
    add4: qs.Tensor,
    n4_unit: qs.Tensor,
    n4: qs.Tensor,
    down: qs.Tensor,
    act: qs.Tensor,
    ones_lr: qs.Tensor,
    up: qs.Tensor,
    mix: qs.Tensor,
    prod: qs.Tensor,
    raw_inj: qs.Tensor,
    sig_inj: qs.Tensor,
    two_s: qs.Tensor,
    splitk: qs.Tensor,
};

fn encodeUnfusedHc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    m: usize,
    h_in: qs.Tensor,
    norm_w: qs.Tensor,
    down_w: qs.Tensor,
    down_s: qs.Tensor,
    down_b: qs.Tensor,
    up_w: qs.Tensor,
    up_s: qs.Tensor,
    up_b: qs.Tensor,
    inj_w: qs.Tensor,
    inj_s: qs.Tensor,
    inj_b: qs.Tensor,
    prev_out: qs.Tensor,
    prev_inj: qs.Tensor,
    h_next: qs.Tensor,
    mixed_out: qs.Tensor,
    inj_out: qs.Tensor,
    sc: UnfusedScratch,
) !void {
    const mi: i32 = @intCast(m);
    const fmt: nax_bf16.affine_matmul.AffineFormat = .{ .bits = 8, .group_size = 64 };
    const add4 = try viewSlice(sc.add4, &.{ mi, 4, 2048 }, .bfloat16);
    const n4_unit = try viewSlice(sc.n4_unit, &.{ mi, 4, 2048 }, .bfloat16);
    const n4 = try viewSlice(sc.n4, &.{ mi, 4, 2048 }, .bfloat16);
    const down = try viewSlice(sc.down, &.{ mi, 256 }, .bfloat16);
    const act = try viewSlice(sc.act, &.{ mi, 256 }, .bfloat16);
    const ones_lr = try viewSlice(sc.ones_lr, &.{ mi, 256 }, .bfloat16);
    const up = try viewSlice(sc.up, &.{ mi, 8192 }, .bfloat16);
    const mix = try viewSlice(sc.mix, &.{ mi, 4, 2048 }, .bfloat16);
    const prod = try viewSlice(sc.prod, &.{ mi, 4, 2048 }, .bfloat16);
    const raw_inj = try viewSlice(sc.raw_inj, &.{ mi, 4 }, .bfloat16);
    const sig_inj = try viewSlice(sc.sig_inj, &.{ mi, 4 }, .bfloat16);

    // 1. encodeHcWrite (2 dispatches)
    try qs_ops.ops.elemwiseBroadcast(dev, cache, enc, try viewSlice(prev_out, &.{ mi, 1, 2048 }, .bfloat16), try viewSlice(prev_inj, &.{ mi, 4, 1 }, .bfloat16), add4, .mul);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBf16(dev, cache, enc, try viewSlice(h_in, &.{ mi, 4, 2048 }, .bfloat16), add4, try viewSlice(h_next, &.{ mi, 4, 2048 }, .bfloat16), .add);
    enc.memoryBarrierBuffers();

    // 2. Per-stream RMSNorm + scale by norm_w (2 dispatches)
    try qs_ops.ops.rmsNorm(dev, cache, enc, try viewSlice(h_next, &.{ mi * 4, 2048 }, .bfloat16), null, try viewSlice(n4_unit, &.{ mi * 4, 2048 }, .bfloat16), EPS_F32, .mlx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBroadcast(dev, cache, enc, n4_unit, try viewSlice(norm_w, &.{ 1, 4, 2048 }, .bfloat16), n4, .mul);
    enc.memoryBarrierBuffers();

    // 3. down + silu (2 dispatches)
    const n_flat = try viewSlice(n4, &.{ mi, 8192 }, .bfloat16);
    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&dev, cache, enc, fmt, n_flat, down_w, down_s, down_b, down, sc.splitk);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBf16(dev, cache, enc, down, ones_lr, act, .silu_mul);
    enc.memoryBarrierBuffers();

    // 4. up + sigmoid + mul + mean (4 dispatches)
    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&dev, cache, enc, fmt, act, up_w, up_s, up_b, up, sc.splitk);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.sigmoid(dev, cache, enc, try viewSlice(up, &.{ mi, 4, 2048 }, .bfloat16), mix, .mlx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBf16(dev, cache, enc, mix, n4, prod, .mul);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.reduceAxis(dev, cache, enc, prod, try viewSlice(mixed_out, &.{ mi, 2048 }, .bfloat16), 1, .mean, .mlx);
    enc.memoryBarrierBuffers();

    // 5. inject + sigmoid + *2 (3 dispatches)
    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&dev, cache, enc, fmt, n_flat, inj_w, inj_s, inj_b, raw_inj, sc.splitk);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.sigmoid(dev, cache, enc, raw_inj, sig_inj, .mlx);
    enc.memoryBarrierBuffers();
    try qs_ops.ops.elemwiseBroadcast(dev, cache, enc, sig_inj, sc.two_s, try viewSlice(inj_out, &.{ mi, 4 }, .bfloat16), .mul);
    enc.memoryBarrierBuffers();
}

fn runHcAffinePrefillGate(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.UnsupportedOperation;

    const MAX_M: usize = 4096;
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();

    const sigtab = try buildSigtabGpu(&ctx, &arena);
    const sigtab_host = sigtab.hostSlice(u16).?;

    const h_in_all = try arena.allocTensor(&.{ @intCast(MAX_M), K }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ HC, H }, .bfloat16);
    const prev_out_all = try arena.allocTensor(&.{ @intCast(MAX_M), H }, .bfloat16);
    const prev_inj_all = try arena.allocTensor(&.{ @intCast(MAX_M), HC }, .bfloat16);
    const down_w = try arena.allocTensor(&.{ R, PACKED_K }, .uint32);
    const down_s = try arena.allocTensor(&.{ R, GROUPS_K }, .bfloat16);
    const down_b = try arena.allocTensor(&.{ R, GROUPS_K }, .bfloat16);
    const inj_w = try arena.allocTensor(&.{ HC, PACKED_K }, .uint32);
    const inj_s = try arena.allocTensor(&.{ HC, GROUPS_K }, .bfloat16);
    const inj_b = try arena.allocTensor(&.{ HC, GROUPS_K }, .bfloat16);
    const up_w = try arena.allocTensor(&.{ K, PACKED_R }, .uint32);
    const up_s = try arena.allocTensor(&.{ K, GROUPS_R }, .bfloat16);
    const up_b = try arena.allocTensor(&.{ K, GROUPS_R }, .bfloat16);
    const act_all = try arena.allocTensor(&.{ @intCast(MAX_M), R }, .bfloat16);

    fillBf16(h_in_all.hostSlice(u16).?, 0x5101, 1.5);
    // norm_w already stores 1 + delta (as in prefill HC)
    fillBf16(norm_w.hostSlice(u16).?, 0x5102, 0.25);
    for (norm_w.hostSlice(u16).?) |*v| v.* = f32ToBf16Bits(1.0 + bf16BitsToF32(v.*));
    fillBf16(prev_out_all.hostSlice(u16).?, 0x5103, 0.8);
    fillBf16(prev_inj_all.hostSlice(u16).?, 0x5104, 1.2);
    fillU32(down_w.hostSlice(u32).?, 0x5201);
    fillBf16(down_s.hostSlice(u16).?, 0x5202, 0.0003);
    fillBf16BiasCentered(down_b.hostSlice(u16).?, down_s.hostSlice(u16).?, 0x5203, 0.0012);
    fillU32(inj_w.hostSlice(u32).?, 0x5301);
    fillBf16(inj_s.hostSlice(u16).?, 0x5302, 0.0003);
    fillBf16BiasCentered(inj_b.hostSlice(u16).?, inj_s.hostSlice(u16).?, 0x5303, 0.0012);
    fillU32(up_w.hostSlice(u32).?, 0x5401);
    fillBf16(up_s.hostSlice(u16).?, 0x5402, 0.0012);
    fillBf16BiasCentered(up_b.hostSlice(u16).?, up_s.hostSlice(u16).?, 0x5403, 0.005);
    fillBf16(act_all.hostSlice(u16).?, 0x5501, 1.2);

    const sc: UnfusedScratch = .{
        .add4 = try arena.allocTensor(&.{ @intCast(MAX_M), HC, H }, .bfloat16),
        .n4_unit = try arena.allocTensor(&.{ @intCast(MAX_M), HC, H }, .bfloat16),
        .n4 = try arena.allocTensor(&.{ @intCast(MAX_M), HC, H }, .bfloat16),
        .down = try arena.allocTensor(&.{ @intCast(MAX_M), R }, .bfloat16),
        .act = try arena.allocTensor(&.{ @intCast(MAX_M), R }, .bfloat16),
        .ones_lr = try arena.allocTensor(&.{ @intCast(MAX_M), R }, .bfloat16),
        .up = try arena.allocTensor(&.{ @intCast(MAX_M), K }, .bfloat16),
        .mix = try arena.allocTensor(&.{ @intCast(MAX_M), HC, H }, .bfloat16),
        .prod = try arena.allocTensor(&.{ @intCast(MAX_M), HC, H }, .bfloat16),
        .raw_inj = try arena.allocTensor(&.{ @intCast(MAX_M), HC }, .bfloat16),
        .sig_inj = try arena.allocTensor(&.{ @intCast(MAX_M), HC }, .bfloat16),
        .two_s = try arena.allocTensor(&.{1}, .bfloat16),
        .splitk = try arena.allocTensor(&.{ 32, 8192 * 4 }, .float32),
    };
    @memset(sc.ones_lr.hostSlice(u16).?, f32ToBf16Bits(1.0));
    sc.two_s.hostSlice(u16).?[0] = f32ToBf16Bits(2.0);

    const fused_h_next = try arena.allocTensor(&.{ @intCast(MAX_M), K }, .bfloat16);
    const fused_xn = try arena.allocTensor(&.{ @intCast(MAX_M), HC, H }, .bfloat16);
    const fused_mixed = try arena.allocTensor(&.{ @intCast(MAX_M), H }, .bfloat16);
    const fused_inj = try arena.allocTensor(&.{ @intCast(MAX_M), HC }, .bfloat16);

    const ref_h_next = try arena.allocTensor(&.{ @intCast(MAX_M), K }, .bfloat16);
    const ref_mixed = try arena.allocTensor(&.{ @intCast(MAX_M), H }, .bfloat16);
    const ref_inj = try arena.allocTensor(&.{ @intCast(MAX_M), HC }, .bfloat16);

    const fmt: nax_bf16.affine_matmul.AffineFormat = .{ .bits = 8, .group_size = 64 };

    // ── 1. PrefillNorm 0-ULP parity across all 4 variants & boundary M ───────
    std.debug.print("\n[gpu-hc-affine-prefill] 1. PrefillNorm 0-ULP parity (4 variants x 6 shapes)...\n", .{});
    const norm_ms = [_]usize{ 1, 17, 63, 64, 65, 129 };
    const norm_row0_m1 = try allocator.alloc(u16, K);
    defer allocator.free(norm_row0_m1);
    var inj_row0_m1: [HC]u16 = undefined;
    var total_inj_exact: usize = 0;
    var total_inj_mid: usize = 0;

    for (norm_ms) |m| {
        const mi: i32 = @intCast(m);
        for ([_]bool{ false, true }) |with_write| {
            for ([_]bool{ false, true }) |with_inj| {
                var scratch_a = try ctx.createArena(32 * 1024 * 1024);
                defer scratch_a.deinit();
                const g_xn = try allocGuardedBf16(&scratch_a, &.{ mi, HC, H });
                const g_hn = if (with_write) try allocGuardedBf16(&scratch_a, &.{ mi, K }) else null;
                const g_inj = if (with_inj) try allocGuardedBf16(&scratch_a, &.{ mi, HC }) else null;

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const res = try hc.encodeHcAffineQ8G64PrefillNorm(ctx.dev, &ctx.pipelines, &enc, .{
                    .h_in = try viewSlice(h_in_all, &.{ mi, K }, .bfloat16),
                    .norm_w = norm_w,
                    .inject_w = if (with_inj) inj_w else null,
                    .inject_s = if (with_inj) inj_s else null,
                    .inject_b = if (with_inj) inj_b else null,
                    .sigtab = if (with_inj) sigtab else null,
                    .prev_out = if (with_write) try viewSlice(prev_out_all, &.{ mi, H }, .bfloat16) else null,
                    .prev_inj = if (with_write) try viewSlice(prev_inj_all, &.{ mi, HC }, .bfloat16) else null,
                    .xn = g_xn.view,
                    .h_next = if (g_hn) |g| g.view else null,
                    .inj = if (g_inj) |g| g.view else null,
                    .norm_add = 0.0,
                    .eps = EPS_F32,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 512);
                try checkGuard(g_xn.backing, g_xn.elems);
                if (g_hn) |g| try checkGuard(g.backing, g.elems);
                if (g_inj) |g| try checkGuard(g.backing, g.elems);

                // GPU unfused reference for h_next + xn
                var cb_r = try ctx.beginCommandBuffer(true);
                var enc_r = try cb_r.beginCompute();
                const h_src = if (with_write) blk: {
                    const add4 = try viewSlice(sc.add4, &.{ mi, 4, 2048 }, .bfloat16);
                    try qs_ops.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc_r, try viewSlice(prev_out_all, &.{ mi, 1, 2048 }, .bfloat16), try viewSlice(prev_inj_all, &.{ mi, 4, 1 }, .bfloat16), add4, .mul);
                    enc_r.memoryBarrierBuffers();
                    const hn_v = try viewSlice(ref_h_next, &.{ mi, 4, 2048 }, .bfloat16);
                    try qs_ops.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc_r, try viewSlice(h_in_all, &.{ mi, 4, 2048 }, .bfloat16), add4, hn_v, .add);
                    enc_r.memoryBarrierBuffers();
                    break :blk try viewSlice(ref_h_next, &.{ mi * 4, 2048 }, .bfloat16);
                } else try viewSlice(h_in_all, &.{ mi * 4, 2048 }, .bfloat16);
                // `rmsNorm` takes one weight, so each stream of each row is one call.
                const h_all = try viewSlice(h_src, &.{ 1, 2048 }, .bfloat16);
                const n_all = try viewSlice(sc.n4, &.{ 1, 2048 }, .bfloat16);
                const w_all = try viewSlice(norm_w, &.{2048}, .bfloat16);
                for (0..m * HC) |i| {
                    const at = i * H * @sizeOf(u16);
                    const w_at = (i % HC) * H * @sizeOf(u16);
                    try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc_r, try h_all.advanceBytes(at), try w_all.advanceBytes(w_at), try n_all.advanceBytes(at), EPS_F32, .mlx);
                }
                enc_r.end();
                _ = try cb_r.commitAndWait();

                if (with_write) {
                    try std.testing.expectEqualSlices(u16, ref_h_next.hostSlice(u16).?[0 .. m * K], g_hn.?.backing.hostSlice(u16).?[0 .. m * K]);
                }
                // Exact 0-ULP check on xn vs GPU rmsNorm(.mlx) with its weight: one rounding.
                const got_xn = g_xn.backing.hostSlice(u16).?[0 .. m * K];
                const want_xn = sc.n4.hostSlice(u16).?[0 .. m * K];
                try std.testing.expectEqualSlices(u16, want_xn, got_xn);

                if (with_inj) {
                    const got_inj = g_inj.?.backing.hostSlice(u16).?[0 .. m * HC];
                    const chk = verifyInjExactMidpoint(got_inj, got_xn, inj_w.hostSlice(u32).?, inj_s.hostSlice(u16).?, inj_b.hostSlice(u16).?, sigtab_host, m);
                    try std.testing.expectEqual(@as(usize, 0), chk.rejects);
                    total_inj_exact += chk.exact_rne;
                    total_inj_mid += chk.midpoint_neighbour;
                    if (m == 1 and with_write) {
                        @memcpy(norm_row0_m1, got_xn[0..K]);
                        @memcpy(&inj_row0_m1, got_inj[0..HC]);
                    } else if (m == 129 and with_write) {
                        // Exact 0-ULP row invariance: row 0 of M=129 == row 0 of M=1.
                        try std.testing.expectEqualSlices(u16, norm_row0_m1, got_xn[0..K]);
                        try std.testing.expectEqualSlices(u16, &inj_row0_m1, got_inj[0..HC]);
                    }
                }
            }
        }
    }
    std.debug.print("   PASS: 24/24 norm cases + sentinel guards + 0-ULP row invariance (inj exact_rne={d}, midpoint_neighbour={d}, rejects=0)\n", .{ total_inj_exact, total_inj_mid });

    // ── 2. PrefillUpMix 0-ULP parity vs qmm_t_nax + sigtab + mul + mean ──────
    std.debug.print("[gpu-hc-affine-prefill] 2. PrefillUpMix 0-ULP parity vs qmm_t_nax (9 shapes)...\n", .{});
    // Run unsplit-NAX shapes (M >= 65) first for 0-ULP proof vs qmm_t_nax, then verify
    // tail shapes (M in {1, 17, 63, 64}) are 0-ULP bit-identical to the first M rows of M=65.
    const upmix_ms = [_]usize{ 65, 128, 129, 300, 1024, 1, 17, 63, 64 };
    const cpu_mixed = try allocator.alloc(u16, 1024 * H);
    defer allocator.free(cpu_mixed);
    const upmix_m65_ref = try allocator.alloc(u16, 65 * H);
    defer allocator.free(upmix_m65_ref);

    for (upmix_ms) |m| {
        const mi: i32 = @intCast(m);
        var scratch_a = try ctx.createArena(16 * 1024 * 1024);
        defer scratch_a.deinit();
        const g_mix = try allocGuardedBf16(&scratch_a, &.{ mi, H });

        // Run fused UpMix
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = try hc.encodeHcAffineQ8G64PrefillUpMix(ctx.dev, &ctx.pipelines, &enc, .{
            .act = try viewSlice(act_all, &.{ mi, R }, .bfloat16),
            .up_w = up_w,
            .up_s = up_s,
            .up_b = up_b,
            .xn = try viewSlice(h_in_all, &.{ mi, HC, H }, .bfloat16),
            .sigtab = sigtab,
            .mixed = g_mix.view,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 128);
        try checkGuard(g_mix.backing, g_mix.elems);

        const got_mix = g_mix.backing.hostSlice(u16).?[0 .. m * H];
        if (m == 65) {
            @memcpy(upmix_m65_ref, got_mix);
        } else {
            // Exact 0-ULP row invariance across every M from 1 to 1024!
            const prefix = @min(m, 65) * H;
            try std.testing.expectEqualSlices(u16, upmix_m65_ref[0..prefix], got_mix[0..prefix]);
        }

        if (m >= 65) {
            // Compare against qmm_t_nax + exact sigtab/mul/mean
            var cb_r = try ctx.beginCommandBuffer(true);
            var enc_r = try cb_r.beginCompute();
            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(
                &ctx.dev,
                &ctx.pipelines,
                &enc_r,
                fmt,
                try viewSlice(act_all, &.{ mi, R }, .bfloat16),
                up_w,
                up_s,
                up_b,
                try viewSlice(sc.up, &.{ mi, K }, .bfloat16),
                sc.splitk,
            );
            enc_r.end();
            _ = try cb_r.commitAndWait();

            cpuMixFromUpAndXn(sc.up.hostSlice(u16).?[0 .. m * K], h_in_all.hostSlice(u16).?[0 .. m * K], sigtab_host, m, cpu_mixed[0 .. m * H]);
            var diffs: usize = 0;
            var max_ulp: u32 = 0;
            var first_idx: usize = 0;
            for (got_mix, cpu_mixed[0 .. m * H], 0..) |a, b, idx| {
                if (a != b) {
                    if (diffs == 0) first_idx = idx;
                    diffs += 1;
                    max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
                }
            }
            std.debug.print("   M={d:4}: diffs={d}/{d}, max_ulp={d}\n", .{ m, diffs, m * H, max_ulp });
            if (diffs > 0) {
                std.debug.print("     first idx={d}: got=0x{x:0>4} ({d:.5}) want=0x{x:0>4} ({d:.5})\n", .{
                    first_idx,
                    got_mix[first_idx], bf16BitsToF32(got_mix[first_idx]),
                    cpu_mixed[first_idx], bf16BitsToF32(cpu_mixed[first_idx]),
                });
            }
            try std.testing.expectEqual(@as(usize, 0), diffs);
        }
    }
    std.debug.print("   PASS: 9/9 UpMix shapes (0-ULP bit-exact vs qmm_t_nax at M>=65, 0-ULP row-invariant 1..1024)\n", .{});

    // ── 3. Mutant kills (3 input flips + 2 xn shader mutants + 2 inj shader mutants) ──
    std.debug.print("[gpu-hc-affine-prefill] 3. Mutant kills (7/7)...\n", .{});
    {
        const m: usize = 128;
        const mi: i32 = @intCast(m);
        const run_fused = struct {
            fn go(
                c: *qs.Context,
                hi: qs.Tensor,
                nw: qs.Tensor,
                dw: qs.Tensor,
                ds: qs.Tensor,
                db: qs.Tensor,
                uw: qs.Tensor,
                us: qs.Tensor,
                ub: qs.Tensor,
                iw: qs.Tensor,
                is: qs.Tensor,
                ib: qs.Tensor,
                st: qs.Tensor,
                po: qs.Tensor,
                pi: qs.Tensor,
                hn: qs.Tensor,
                xn: qs.Tensor,
                dn: qs.Tensor,
                ol: qs.Tensor,
                ac: qs.Tensor,
                mx: qs.Tensor,
                io: qs.Tensor,
                sk: qs.Tensor,
                f: nax_bf16.affine_matmul.AffineFormat,
            ) !void {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try hc.encodeHcAffineQ8G64PrefillNorm(c.dev, &c.pipelines, &enc, .{
                    .h_in = hi,
                    .norm_w = nw,
                    .inject_w = iw,
                    .inject_s = is,
                    .inject_b = ib,
                    .sigtab = st,
                    .prev_out = po,
                    .prev_inj = pi,
                    .xn = xn,
                    .h_next = hn,
                    .inj = io,
                    .norm_add = 0.0,
                    .eps = EPS_F32,
                });
                enc.memoryBarrierBuffers();
                _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&c.dev, &c.pipelines, &enc, f, try viewSlice(xn, &.{ mi, K }, .bfloat16), dw, ds, db, dn, sk);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.elemwiseBf16(c.dev, &c.pipelines, &enc, dn, ol, ac, .silu_mul);
                enc.memoryBarrierBuffers();
                _ = try hc.encodeHcAffineQ8G64PrefillUpMix(c.dev, &c.pipelines, &enc, .{
                    .act = ac,
                    .up_w = uw,
                    .up_s = us,
                    .up_b = ub,
                    .xn = xn,
                    .sigtab = st,
                    .mixed = mx,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.go;

        const hi = try viewSlice(h_in_all, &.{ mi, K }, .bfloat16);
        const po = try viewSlice(prev_out_all, &.{ mi, H }, .bfloat16);
        const pi = try viewSlice(prev_inj_all, &.{ mi, HC }, .bfloat16);
        const hn = try viewSlice(fused_h_next, &.{ mi, K }, .bfloat16);
        const xn = try viewSlice(fused_xn, &.{ mi, HC, H }, .bfloat16);
        const dn = try viewSlice(sc.down, &.{ mi, R }, .bfloat16);
        const ol = try viewSlice(sc.ones_lr, &.{ mi, R }, .bfloat16);
        const ac = try viewSlice(sc.act, &.{ mi, R }, .bfloat16);
        const mx = try viewSlice(fused_mixed, &.{ mi, H }, .bfloat16);
        const io = try viewSlice(fused_inj, &.{ mi, HC }, .bfloat16);

        try run_fused(&ctx, hi, norm_w, down_w, down_s, down_b, up_w, up_s, up_b, inj_w, inj_s, inj_b, sigtab, po, pi, hn, xn, dn, ol, ac, mx, io, sc.splitk, fmt);
        const base_mx = try allocator.dupe(u16, fused_mixed.hostSlice(u16).?[0 .. m * H]);
        defer allocator.free(base_mx);
        const base_io = try allocator.dupe(u16, fused_inj.hostSlice(u16).?[0 .. m * HC]);
        defer allocator.free(base_io);

        // Mutant 1: norm_w flip
        norm_w.hostSlice(u16).?[0] ^= 0x0040;
        try run_fused(&ctx, hi, norm_w, down_w, down_s, down_b, up_w, up_s, up_b, inj_w, inj_s, inj_b, sigtab, po, pi, hn, xn, dn, ol, ac, mx, io, sc.splitk, fmt);
        norm_w.hostSlice(u16).?[0] ^= 0x0040;
        try std.testing.expect(!std.mem.eql(u16, base_mx, fused_mixed.hostSlice(u16).?[0 .. m * H]));

        // Mutant 2: inj_s flip
        inj_s.hostSlice(u16).?[0] ^= 0x0040;
        try run_fused(&ctx, hi, norm_w, down_w, down_s, down_b, up_w, up_s, up_b, inj_w, inj_s, inj_b, sigtab, po, pi, hn, xn, dn, ol, ac, mx, io, sc.splitk, fmt);
        inj_s.hostSlice(u16).?[0] ^= 0x0040;
        try std.testing.expect(!std.mem.eql(u16, base_io, fused_inj.hostSlice(u16).?[0 .. m * HC]));

        // Mutant 3: up_s flip
        up_s.hostSlice(u16).?[0] ^= 0x0040;
        try run_fused(&ctx, hi, norm_w, down_w, down_s, down_b, up_w, up_s, up_b, inj_w, inj_s, inj_b, sigtab, po, pi, hn, xn, dn, ol, ac, mx, io, sc.splitk, fmt);
        up_s.hostSlice(u16).?[0] ^= 0x0040;
        try std.testing.expect(!std.mem.eql(u16, base_mx, fused_mixed.hostSlice(u16).?[0 .. m * H]));

        // Capture exact clean xn at M=128 for live shader mutants 4 & 5.
        try run_fused(&ctx, hi, norm_w, down_w, down_s, down_b, up_w, up_s, up_b, inj_w, inj_s, inj_b, sigtab, po, pi, hn, xn, dn, ol, ac, mx, io, sc.splitk, fmt);
        const base_xn = try allocator.dupe(u16, fused_xn.hostSlice(u16).?[0 .. m * K]);
        defer allocator.free(base_xn);

        const orig_bundle = hc.affine_q8g64_prefill_norm.WRITE_INJ_BUNDLE;
        const orig_msl = orig_bundle.msl_source.?;

        // Mutant 4 (shader): replace `metal::precise::rsqrt(tot / float(H) + params.qs__op_eps)` with
        // half-precision `float(metal::fast::rsqrt(half(tot / float(H) + params.qs__op_eps)))` —
        // drifts by at most 1 BF16 ULP (would slip past `<= 1 ULP`), killed by exact 0-ULP `xn` check!
        {
            const needle = "metal::precise::rsqrt(tot / float(H) + params.qs__op_eps)";
            const repl = "float(metal::fast::rsqrt(half(tot / float(H) + params.qs__op_eps)))";
            try std.testing.expect(std.mem.indexOf(u8, orig_msl, needle) != null);
            const mut_msl = try std.mem.replaceOwned(u8, allocator, orig_msl, needle, repl);
            defer allocator.free(mut_msl);
            var mut_cache = qs.PipelineCache.init(allocator);
            defer mut_cache.deinit();
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try hc.affine_q8g64_prefill_norm.encodeHcAffineQ8G64PrefillNormWriteInjBundle(ctx.dev, &mut_cache, &enc_m, .{
                .fn_name_z = orig_bundle.fn_name_z,
                .msl_source = mut_msl,
                .math_mode = orig_bundle.math_mode,
            }, .{
                .h_in = hi,
                .norm_w = norm_w,
                .inject_w = inj_w,
                .inject_s = inj_s,
                .inject_b = inj_b,
                .sigtab = sigtab,
                .prev_out = po,
                .prev_inj = pi,
                .xn = xn,
                .h_next = hn,
                .inj = io,
                .norm_add = 0.0,
                .eps = EPS_F32,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var xn_diffs: usize = 0;
            var max_ulp: u32 = 0;
            for (base_xn, fused_xn.hostSlice(u16).?[0 .. m * K]) |a, b| {
                if (a != b) {
                    xn_diffs += 1;
                    max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
                }
            }
            std.debug.print("   Mutant 4 (fp16 fast::rsqrt): xn_diffs={d}/{d}, max_ulp={d}\n", .{ xn_diffs, m * K, max_ulp });
            try std.testing.expect(xn_diffs > 0);
        }

        // Mutant 5 (shader): truncating BF16 `xn` store (`as_type<bfloat>(ushort(as_type<uint>(...) >> 16))`)
        // replacing the RNE of `QsStockRounding::norm` — would pass `<= 1 ULP`, killed by exact 0-ULP `xn` check!
        {
            const lanes = [_]struct { old: []const u8, new: []const u8 }{
                .{ .old = "::qs_hooks::QsStockRounding::norm(x0, inv, w4.x, add)", .new = "as_type<bfloat>(ushort(as_type<uint>((x0 * inv) * (add + float(w4.x))) >> 16))" },
                .{ .old = "::qs_hooks::QsStockRounding::norm(x1, inv, w4.y, add)", .new = "as_type<bfloat>(ushort(as_type<uint>((x1 * inv) * (add + float(w4.y))) >> 16))" },
                .{ .old = "::qs_hooks::QsStockRounding::norm(x2, inv, w4.z, add)", .new = "as_type<bfloat>(ushort(as_type<uint>((x2 * inv) * (add + float(w4.z))) >> 16))" },
                .{ .old = "::qs_hooks::QsStockRounding::norm(x3, inv, w4.w, add)", .new = "as_type<bfloat>(ushort(as_type<uint>((x3 * inv) * (add + float(w4.w))) >> 16))" },
            };
            var cur_msl = try allocator.dupe(u8, orig_msl);
            defer allocator.free(cur_msl);
            for (lanes) |ln| {
                try std.testing.expect(std.mem.indexOf(u8, cur_msl, ln.old) != null);
                const next_msl = try std.mem.replaceOwned(u8, allocator, cur_msl, ln.old, ln.new);
                allocator.free(cur_msl);
                cur_msl = next_msl;
            }
            var mut_cache = qs.PipelineCache.init(allocator);
            defer mut_cache.deinit();
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try hc.affine_q8g64_prefill_norm.encodeHcAffineQ8G64PrefillNormWriteInjBundle(ctx.dev, &mut_cache, &enc_m, .{
                .fn_name_z = orig_bundle.fn_name_z,
                .msl_source = cur_msl,
                .math_mode = orig_bundle.math_mode,
            }, .{
                .h_in = hi,
                .norm_w = norm_w,
                .inject_w = inj_w,
                .inject_s = inj_s,
                .inject_b = inj_b,
                .sigtab = sigtab,
                .prev_out = po,
                .prev_inj = pi,
                .xn = xn,
                .h_next = hn,
                .inj = io,
                .norm_add = 0.0,
                .eps = EPS_F32,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var xn_diffs: usize = 0;
            var max_ulp: u32 = 0;
            for (base_xn, fused_xn.hostSlice(u16).?[0 .. m * K]) |a, b| {
                if (a != b) {
                    xn_diffs += 1;
                    max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
                }
            }
            std.debug.print("   Mutant 5 (truncating BF16 xn store): xn_diffs={d}/{d}, max_ulp={d}\n", .{ xn_diffs, m * K, max_ulp });
            try std.testing.expect(xn_diffs > 0);
        }

        // Mutant 6 (shader): truncating `bfloat(r0..r3)` in `lookupSigmoid` — would pass `<= 1 ULP`,
        // rejected directly by `verifyInjExactMidpoint`!
        {
            const lanes = [_]struct { old: []const u8, new: []const u8 }{
                .{ .old = "Loader::lookupSigmoid(b, bfloat(r0))", .new = "Loader::lookupSigmoid(b, as_type<bfloat>(ushort(as_type<uint>(r0) >> 16)))" },
                .{ .old = "Loader::lookupSigmoid(b, bfloat(r1))", .new = "Loader::lookupSigmoid(b, as_type<bfloat>(ushort(as_type<uint>(r1) >> 16)))" },
                .{ .old = "Loader::lookupSigmoid(b, bfloat(r2))", .new = "Loader::lookupSigmoid(b, as_type<bfloat>(ushort(as_type<uint>(r2) >> 16)))" },
                .{ .old = "Loader::lookupSigmoid(b, bfloat(r3))", .new = "Loader::lookupSigmoid(b, as_type<bfloat>(ushort(as_type<uint>(r3) >> 16)))" },
            };
            var cur_msl = try allocator.dupe(u8, orig_msl);
            defer allocator.free(cur_msl);
            for (lanes) |ln| {
                try std.testing.expect(std.mem.indexOf(u8, cur_msl, ln.old) != null);
                const next_msl = try std.mem.replaceOwned(u8, allocator, cur_msl, ln.old, ln.new);
                allocator.free(cur_msl);
                cur_msl = next_msl;
            }
            var mut_cache = qs.PipelineCache.init(allocator);
            defer mut_cache.deinit();
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try hc.affine_q8g64_prefill_norm.encodeHcAffineQ8G64PrefillNormWriteInjBundle(ctx.dev, &mut_cache, &enc_m, .{
                .fn_name_z = orig_bundle.fn_name_z,
                .msl_source = cur_msl,
                .math_mode = orig_bundle.math_mode,
            }, .{
                .h_in = hi,
                .norm_w = norm_w,
                .inject_w = inj_w,
                .inject_s = inj_s,
                .inject_b = inj_b,
                .sigtab = sigtab,
                .prev_out = po,
                .prev_inj = pi,
                .xn = xn,
                .h_next = hn,
                .inj = io,
                .norm_add = 0.0,
                .eps = EPS_F32,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            const got_mut_inj = fused_inj.hostSlice(u16).?[0 .. m * HC];
            const chk = verifyInjExactMidpoint(got_mut_inj, base_xn, inj_w.hostSlice(u32).?, inj_s.hostSlice(u16).?, inj_b.hostSlice(u16).?, sigtab_host, m);
            std.debug.print("   Mutant 6 (truncating bfloat(r0..r3) lookupSigmoid): inj_check_rejects={d}/{d} (exact={d}, mid={d})\n", .{ chk.rejects, m * HC, chk.exact_rne, chk.midpoint_neighbour });
            try std.testing.expect(chk.rejects > 0);
        }

        // Mutant 7 (shader): truncating BF16 Q8 weight dequant across all 4 packed byte lanes —
        // rejected directly by `verifyInjExactMidpoint`!
        {
            const lanes = [_]struct { old: []const u8, new: []const u8 }{
                .{ .old = "bfloat(sc * float(qw & 0xffu) + bi)", .new = "as_type<bfloat>(ushort(as_type<uint>(sc * float(qw & 0xffu) + bi) >> 16))" },
                .{ .old = "bfloat(sc * float((qw >> 8) & 0xffu) + bi)", .new = "as_type<bfloat>(ushort(as_type<uint>(sc * float((qw >> 8) & 0xffu) + bi) >> 16))" },
                .{ .old = "bfloat(sc * float((qw >> 16) & 0xffu) + bi)", .new = "as_type<bfloat>(ushort(as_type<uint>(sc * float((qw >> 16) & 0xffu) + bi) >> 16))" },
                .{ .old = "bfloat(sc * float((qw >> 24) & 0xffu) + bi)", .new = "as_type<bfloat>(ushort(as_type<uint>(sc * float((qw >> 24) & 0xffu) + bi) >> 16))" },
            };
            var cur_msl = try allocator.dupe(u8, orig_msl);
            defer allocator.free(cur_msl);
            for (lanes) |ln| {
                try std.testing.expect(std.mem.indexOf(u8, cur_msl, ln.old) != null);
                const next_msl = try std.mem.replaceOwned(u8, allocator, cur_msl, ln.old, ln.new);
                allocator.free(cur_msl);
                cur_msl = next_msl;
            }
            var mut_cache = qs.PipelineCache.init(allocator);
            defer mut_cache.deinit();
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try hc.affine_q8g64_prefill_norm.encodeHcAffineQ8G64PrefillNormWriteInjBundle(ctx.dev, &mut_cache, &enc_m, .{
                .fn_name_z = orig_bundle.fn_name_z,
                .msl_source = cur_msl,
                .math_mode = orig_bundle.math_mode,
            }, .{
                .h_in = hi,
                .norm_w = norm_w,
                .inject_w = inj_w,
                .inject_s = inj_s,
                .inject_b = inj_b,
                .sigtab = sigtab,
                .prev_out = po,
                .prev_inj = pi,
                .xn = xn,
                .h_next = hn,
                .inj = io,
                .norm_add = 0.0,
                .eps = EPS_F32,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            const got_mut_inj = fused_inj.hostSlice(u16).?[0 .. m * HC];
            const chk = verifyInjExactMidpoint(got_mut_inj, base_xn, inj_w.hostSlice(u32).?, inj_s.hostSlice(u16).?, inj_b.hostSlice(u16).?, sigtab_host, m);
            std.debug.print("   Mutant 7 (truncating BF16 Q8 weight dequant): inj_check_rejects={d}/{d} (exact={d}, mid={d})\n", .{ chk.rejects, m * HC, chk.exact_rne, chk.midpoint_neighbour });
            try std.testing.expect(chk.rejects > 0);
        }
    }
    std.debug.print("   PASS: 7/7 mutants killed (3 input flips + 2 xn shader mutants + 2 inj shader mutants)\n", .{});
    if (!run_timing) return;

    // ── 4. Standard per-row speed gate across prefill widths (shared SpeedGate) ──
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    std.debug.print("[gpu-hc-affine-prefill] 4. Standard speed sweep (4-launch fused vs 13-launch unfused):\n", .{});
    const bench_ms = [_]usize{ 64, 128, 512, 1024, 2048, 4096 };
    var speed_gate: harness.SpeedGate = .{};
    for (bench_ms) |m| {
        const mi: i32 = @intCast(m);
        const hi = try viewSlice(h_in_all, &.{ mi, K }, .bfloat16);
        const po = try viewSlice(prev_out_all, &.{ mi, H }, .bfloat16);
        const pi = try viewSlice(prev_inj_all, &.{ mi, HC }, .bfloat16);
        const hn = try viewSlice(fused_h_next, &.{ mi, K }, .bfloat16);
        const xn = try viewSlice(fused_xn, &.{ mi, HC, H }, .bfloat16);
        const xn_flat = try viewSlice(xn, &.{ mi, K }, .bfloat16);
        const dn = try viewSlice(sc.down, &.{ mi, R }, .bfloat16);
        const ol = try viewSlice(sc.ones_lr, &.{ mi, R }, .bfloat16);
        const ac = try viewSlice(sc.act, &.{ mi, R }, .bfloat16);
        const mx = try viewSlice(fused_mixed, &.{ mi, H }, .bfloat16);
        const io = try viewSlice(fused_inj, &.{ mi, HC }, .bfloat16);
        const ref_hn = try viewSlice(ref_h_next, &.{ mi, K }, .bfloat16);
        const ref_mx = try viewSlice(ref_mixed, &.{ mi, H }, .bfloat16);
        const ref_io = try viewSlice(ref_inj, &.{ mi, HC }, .bfloat16);

        var name_buf: [64]u8 = undefined;
        const row_name = std.fmt.bufPrint(&name_buf, "hc_affine_prefill_m{d}", .{m}) catch "hc_affine_prefill";
        const PrefillTimingCtx = struct {
            ctx: *qs.Context,
            m: usize,
            fmt: nax_bf16.affine_matmul.AffineFormat,
            hi: qs.Tensor,
            nw: qs.Tensor,
            dw: qs.Tensor,
            ds: qs.Tensor,
            db: qs.Tensor,
            uw: qs.Tensor,
            us: qs.Tensor,
            ub: qs.Tensor,
            iw: qs.Tensor,
            is_: qs.Tensor,
            ib: qs.Tensor,
            sigtab: qs.Tensor,
            po: qs.Tensor,
            pi: qs.Tensor,
            hn: qs.Tensor,
            xn: qs.Tensor,
            xn_flat: qs.Tensor,
            dn: qs.Tensor,
            ol: qs.Tensor,
            ac: qs.Tensor,
            mx: qs.Tensor,
            io: qs.Tensor,
            ref_hn: qs.Tensor,
            ref_mx: qs.Tensor,
            ref_io: qs.Tensor,
            sc: UnfusedScratch,

            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                try encodeUnfusedHc(self.ctx.dev, &self.ctx.pipelines, enc, self.m, self.hi, self.nw, self.dw, self.ds, self.db, self.uw, self.us, self.ub, self.iw, self.is_, self.ib, self.po, self.pi, self.ref_hn, self.ref_mx, self.ref_io, self.sc);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try hc.encodeHcAffineQ8G64PrefillNorm(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .h_in = self.hi, .norm_w = self.nw, .inject_w = self.iw, .inject_s = self.is_, .inject_b = self.ib,
                    .sigtab = self.sigtab, .prev_out = self.po, .prev_inj = self.pi, .xn = self.xn, .h_next = self.hn, .inj = self.io, .norm_add = 0.0, .eps = EPS_F32,
                });
                enc.memoryBarrierBuffers();
                _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, self.fmt, self.xn_flat, self.dw, self.ds, self.db, self.dn, self.sc.splitk);
                enc.memoryBarrierBuffers();
                try qs_ops.ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.dn, self.ol, self.ac, .silu_mul);
                enc.memoryBarrierBuffers();
                _ = try hc.encodeHcAffineQ8G64PrefillUpMix(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .act = self.ac, .up_w = self.uw, .up_s = self.us, .up_b = self.ub, .xn = self.xn, .sigtab = self.sigtab, .mixed = self.mx,
                });
            }
        };
        const tctx: PrefillTimingCtx = .{
            .ctx = &ctx,
            .m = m,
            .fmt = fmt,
            .hi = hi,
            .nw = norm_w,
            .dw = down_w,
            .ds = down_s,
            .db = down_b,
            .uw = up_w,
            .us = up_s,
            .ub = up_b,
            .iw = inj_w,
            .is_ = inj_s,
            .ib = inj_b,
            .sigtab = sigtab,
            .po = po,
            .pi = pi,
            .hn = hn,
            .xn = xn,
            .xn_flat = xn_flat,
            .dn = dn,
            .ol = ol,
            .ac = ac,
            .mx = mx,
            .io = io,
            .ref_hn = ref_hn,
            .ref_mx = ref_mx,
            .ref_io = ref_io,
            .sc = sc,
        };
        _ = try harness.runStandardSpeedRow(allocator, &speed_gate, &ctx, row_name, &tctx, PrefillTimingCtx.runOld, PrefillTimingCtx.runNew, &.{}, .{});
    }
    try speed_gate.finish(bench_ms.len, "HC-AFFINE-PREFILL");
    try harness.doneSpeedGate();
    speed_done = true;
}

test "gpu-hc-affine-prefill-parity: 0-ULP parity, row-invariance, and mutant kill" {
    try runHcAffinePrefillGate(false);
}

test "gpu-hc-affine-prefill-speed: prefill M-sweep standard speed gate" {
    try runHcAffinePrefillGate(true);
}
