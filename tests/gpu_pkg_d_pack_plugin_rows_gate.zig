// SPDX-License-Identifier: Apache-2.0
//! Package D GPU 0-ULP Parity, Compiled Mutant, and Paired A/B/B/A Speed Gate
//! for all 29 legacy plugin rows (17 HC + 6 QSA + 6 MoE) against verbatim v1 Metal sources.
//!
//! Coverage:
//!   - HC (17 rows):
//!       L280/L281/L282 (+ no-write/no-inj): `encodeHcSmallMNormQuant` vs `HC_MODE 21`
//!       L268/L269/L307:                     `encodeHcSmallMDownSplitKF16` vs `HC_MODE 22 PART_F16=1`
//!       L283/L245:                          `encodeHcSmallMSiluQuantRfF16` vs `HC_MODE 23 PART_F16=1`
//!       L749/L346/L196/L144:                `encodeHcNormRotDown` vs `HC_MODE 8`
//!       L225/L205/L61/L44:                  `encodeHcSiluRotUpMix2` vs `HC_MODE 3 HC_SUM_PARTIALS=1`
//!       L270 (Rule-7 0-ULP proof):          `encodeHcUpMixPrefillFromH` vs `HC_MODE 6 FROM_H=1 HC6_DB_MT1=1`
//!   - QSA (6 rows):
//!       L222: `encodeAttnPrefillQkvPrepBf16` (contiguous + strided) vs `QSA_KERNEL 26 K26_QUANT_Q=0`
//!       L353: `encodeSmallSParts` vs `QSA_KERNEL 9` (`NSG=1, BK=16, NSPLIT=16`)
//!       L275: `encodeTreeDecodeParts` (tree `nb_blk_limit=0/>0` + linear) vs `QSA_KERNEL 16`
//!       L351: `encodeSelectSplitLocal` (ties, `-inf`, `NaN`, `nvalid<=512`) vs `QSA_KERNEL 3`
//!       L352: `encodeSelectSplitMerge` (chained from L351) vs `QSA_KERNEL 4`
//!       L760: `encodeDenseCausalNaxI8Paired` (even & odd `qL`, `offset>0`) vs `QSA_KERNEL 27`
//!   - MoE (6 rows):
//!       L366: `encodeMoeAddSharedGate` vs `FUSED_MOE_MODE 14`
//!       L368: `encodeMoeGatherX` vs `FUSED_MOE_MODE 19`
//!       L370: `encodeMoeSwigluQuant` vs `FUSED_MOE_MODE 3`
//!       L367: `encodeMoeCoopStage1PreB256` vs `FUSED_MOE_MODE 20` (`HALF_REG=1`)
//!       L277: `encodeHint4lMoeRegdirectS1` vs `HINT4_MOE_MODE 36`
//!       L278: `encodeHint4lMoeRegdirectS2` vs `HINT4_MOE_MODE 37`
//!   - Compiled GPU mutants across HC, QSA, and MoE (swapped slot, dropped last row, core math)
//!     verified via `harness.runGpuMutantSuite` with dual-sentinel positive controls.
//!   - Paired A/B/B/A speed gate across all 29 rows via `harness.SpeedGateTracker`.
//!   - Zero `SkipZigTest`, zero `catch {}`, zero early returns.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const qsa = @import("turbonax_qsa");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const sign_lut = @import("sign_lut");

const v1_hc_src = @embedFile("v1_hc_metal");
const v1_qsa_src = @embedFile("v1_qsa_metal");
const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");

const HINT4_LUT_G16 = [16][16]i8{
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ -42, -32, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ -48, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ -60, -45, -35, -28, -21, -14, -9, -3, 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ -66, -50, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ -72, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ -78, -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ -83, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ -90, -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ -94, -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127 },
};

fn buildH4lPairLutHeader(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "constant ushort HINT4_LUT_G16_PAIR[4096] __attribute__((aligned(16))) = {\n");
    var buf: [32]u8 = undefined;
    for (0..16) |lvl| {
        for (0..16) |hi| {
            for (0..16) |lo| {
                const b_lo: u8 = @bitCast(HINT4_LUT_G16[lvl][lo]);
                const b_hi: u8 = @bitCast(HINT4_LUT_G16[lvl][hi]);
                const val: u16 = (@as(u16, b_hi) << 8) | @as(u16, b_lo);
                const s = std.fmt.bufPrint(&buf, "0x{x:0>4}u,", .{val}) catch unreachable;
                try out.appendSlice(allocator, s);
            }
            try out.append(allocator, '\n');
        }
    }
    try out.appendSlice(allocator,
        \\};
        \\inline uint h4_decode4_pair(uint m4_off, uint w16) {
        \\  return uint(HINT4_LUT_G16_PAIR[m4_off | (w16 & 0xFFu)])
        \\       | (uint(HINT4_LUT_G16_PAIR[m4_off | ((w16 >> 8) & 0xFFu)]) << 16);
        \\}
        \\
    );
    return out.toOwnedSlice(allocator);
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    source: []const u8,
    header: []const u8,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    targs: []const qs.custom_kernel.TemplateBinding,
) !V1Compiled {
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn dispatchV1Once(
    ctx: *qs.Context,
    v1: *const V1Compiled,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, outs, grid_threads, tg_threads, null);
    enc.end();
    _ = try cb.commitAndWait();
}

const AbbaTiming = struct { v1_us: f64, v2_us: f64 };

fn timePairedAbba(
    ctx: *qs.Context,
    v1_ctx: anytype,
    comptime runV1: fn (*qs.Context, *qs.Encoder, @TypeOf(v1_ctx)) anyerror!void,
    v2_ctx: anytype,
    comptime runV2: fn (*qs.Context, *qs.Encoder, @TypeOf(v2_ctx)) anyerror!void,
) !AbbaTiming {
    const reps: usize = 8;
    for (0..harness.ABBA_WARMUP) |_| {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try runV1(ctx, &enc, v1_ctx);
        try runV2(ctx, &enc, v2_ctx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    var v1_samples: [harness.ABBA_ROUNDS * 2]f64 = undefined;
    var v2_samples: [harness.ABBA_ROUNDS * 2]f64 = undefined;
    var n1: usize = 0;
    var n2: usize = 0;

    for (0..harness.ABBA_ROUNDS) |_| {
        inline for (.{ 0, 1, 1, 0 }) |arm| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..reps) |_| {
                if (arm == 0) try runV1(ctx, &enc, v1_ctx) else try runV2(ctx, &enc, v2_ctx);
            }
            enc.end();
            const t = try cb.commitAndWait();
            const per_us = (t.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(reps));
            if (arm == 0) {
                v1_samples[n1] = per_us;
                n1 += 1;
            } else {
                v2_samples[n2] = per_us;
                n2 += 1;
            }
        }
    }
    return .{
        .v1_us = harness.medianUs(v1_samples[0..n1]),
        .v2_us = harness.medianUs(v2_samples[0..n2]),
    };
}

fn fillBf16(t: qs.Tensor, rnd: std.Random, scale: f32) void {
    for (t.hostSlice(u16).?) |*x| {
        const v = (rnd.float(f32) * 2.0 - 1.0) * scale;
        x.* = harness.f32ToBf16Bits(v);
    }
}

fn fillF16(t: qs.Tensor, rnd: std.Random, scale: f32) void {
    for (t.hostSlice(u16).?) |*x| {
        const v: f16 = @floatCast((rnd.float(f32) * 2.0 - 1.0) * scale);
        x.* = @bitCast(v);
    }
}

fn fillF32(t: qs.Tensor, rnd: std.Random, lo: f32, hi: f32) void {
    for (t.hostSlice(f32).?) |*x| {
        x.* = lo + rnd.float(f32) * (hi - lo);
    }
}

fn fillI8(t: qs.Tensor, rnd: std.Random) void {
    for (t.hostSlice(i8).?) |*x| {
        const v: i32 = @intCast(rnd.uintLessThan(u32, 255));
        x.* = @intCast(v - 127);
    }
}

fn fillU8(t: qs.Tensor, rnd: std.Random) void {
    for (t.hostSlice(u8).?) |*x| x.* = rnd.int(u8);
}

fn fillU64(t: qs.Tensor, rnd: std.Random) void {
    for (t.hostSlice(u64).?) |*x| x.* = rnd.int(u64);
}

fn makeI32Params(arena: *qs.Arena, vals: []const i32) !qs.Tensor {
    const t = try arena.allocTensor(&.{@intCast(vals.len)}, .int32);
    @memcpy(t.hostSlice(i32).?, vals);
    return t;
}

const OFFSET_PAD_BYTES: usize = 128;

fn fillPoisonPrefix(raw: qs.Tensor, pad_elems: usize) void {
    switch (raw.dtype) {
        .bfloat16, .float16 => @memset(raw.hostSlice(u16).?[0..pad_elems], 0x5A5A),
        .uint32 => @memset(raw.hostSlice(u32).?[0..pad_elems], 0x5A5A5A5A),
        .int32 => @memset(raw.hostSlice(i32).?[0..pad_elems], @bitCast(@as(u32, 0x5A5A5A5A))),
        .float32 => @memset(raw.hostSlice(u32).?[0..pad_elems], 0x7FC15A5A),
        .int8 => @memset(raw.hostSlice(i8).?[0..pad_elems], 0x5A),
        .uint8 => @memset(raw.hostSlice(u8).?[0..pad_elems], 0x5A),
        .uint64 => @memset(raw.hostSlice(u64).?[0..pad_elems], 0x5A5A5A5A5A5A5A5A),
        else => {},
    }
}

fn allocInputTensor(
    arena: *qs.Arena,
    logical_shape: []const i32,
    dtype: qs.DType,
    use_offset: bool,
) !qs.Tensor {
    if (!use_offset) return arena.allocTensor(logical_shape, dtype);
    var elems: usize = 1;
    for (logical_shape) |d| elems *= @intCast(d);
    const elem_bytes = dtype.byteSize();
    const pad_elems = OFFSET_PAD_BYTES / elem_bytes;
    const raw = try arena.allocTensor(&.{@intCast(pad_elems + elems)}, dtype);
    fillPoisonPrefix(raw, pad_elems);
    const adv = try raw.advanceBytes(OFFSET_PAD_BYTES);
    var view = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), logical_shape, dtype);
    view.owner = raw.owner;
    return view;
}

/// Allocates a tensor whose logical shape is `logical_shape`, backed by at least `min_backing_bytes`
/// so swapped-slot negative tests never read past logical allocation bounds.
fn allocPaddedTensor(
    arena: *qs.Arena,
    logical_shape: []const i32,
    dtype: qs.DType,
    min_backing_bytes: usize,
) !qs.Tensor {
    var elems: usize = 1;
    for (logical_shape) |d| elems *= @intCast(d);
    const elem_bytes = dtype.byteSize();
    const min_elems = (min_backing_bytes + elem_bytes - 1) / elem_bytes;
    const alloc_elems = @max(elems, min_elems);
    const raw = try arena.allocTensor(&.{@intCast(alloc_elems)}, dtype);
    if (alloc_elems > elems) {
        switch (dtype) {
            .bfloat16, .float16 => @memset(raw.hostSlice(u16).?[elems..], 0x3F80),
            .uint32 => @memset(raw.hostSlice(u32).?[elems..], 1),
            .int32 => @memset(raw.hostSlice(i32).?[elems..], 1),
            .float32 => @memset(raw.hostSlice(f32).?[elems..], 0.125),
            .int8 => @memset(raw.hostSlice(i8).?[elems..], 7),
            .uint8 => @memset(raw.hostSlice(u8).?[elems..], 7),
            .uint64 => @memset(raw.hostSlice(u64).?[elems..], 1),
            else => {},
        }
    }
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), logical_shape, dtype);
    view.owner = raw.owner;
    return view;
}

fn allocGuardedMaybeOffset(
    arena: *qs.Arena,
    logical_shape: []const i32,
    dtype: qs.DType,
    is_v2: bool,
    use_offset: bool,
) !harness.GuardedTensor {
    if (!use_offset) return harness.allocGuardedTensor(arena, logical_shape, dtype, is_v2);
    var elems: usize = 1;
    for (logical_shape) |d| elems *= @intCast(d);
    const elem_bytes = dtype.byteSize();
    const pad_elems = OFFSET_PAD_BYTES / elem_bytes;
    const total = pad_elems + elems + harness.GUARD_ELEMS;
    const backing = try arena.allocTensor(&.{@intCast(total)}, dtype);
    fillPoisonPrefix(backing, pad_elems);
    const adv = try backing.advanceBytes(OFFSET_PAD_BYTES);
    var raw = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{@intCast(elems + harness.GUARD_ELEMS)}, dtype);
    raw.owner = backing.owner;
    var view = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), logical_shape, dtype);
    view.owner = backing.owner;
    const gt: harness.GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dtype,
        .is_v2 = is_v2,
    };
    try gt.resetSentinel();
    return gt;
}

fn applyUniquePatch(
    allocator: std.mem.Allocator,
    msl_source: []const u8,
    name: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    if (needle.len == 0) return error.EmptyMutantNeedle;
    if (std.mem.eql(u8, needle, replacement)) return error.MutantNoOpReplacement;
    var hits: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, msl_source, pos, needle)) |found| {
        hits += 1;
        pos = found + 1;
    }
    if (hits != 1) {
        std.debug.print("[MUTANT {s}] FAIL: needle matched {d} times (must be 1)\n", .{ name, hits });
        return if (hits == 0) error.MutantNeedleNotFound else error.MutantNeedleAmbiguous;
    }
    const loc = std.mem.indexOf(u8, msl_source, needle).?;
    const out = try allocator.alloc(u8, msl_source.len - needle.len + replacement.len);
    @memcpy(out[0..loc], msl_source[0..loc]);
    @memcpy(out[loc .. loc + replacement.len], replacement);
    @memcpy(out[loc + replacement.len ..], msl_source[loc + needle.len ..]);
    return out;
}

const DroppedWriteReport = struct {
    provably_written: usize = 0,
    provably_unwritten: usize = 0,
};

fn countDualSentinelDroppedSlice(
    comptime T: type,
    run1: []const T,
    run2: []const T,
    elems: usize,
    s_pri: T,
    s_alt: T,
) !DroppedWriteReport {
    for (run2[elems..]) |v| {
        if (v != s_alt) return error.GuardTailCorrupted;
    }
    var rep: DroppedWriteReport = .{};
    for (0..elems) |i| {
        if (run1[i] == s_pri and run2[i] == s_alt) {
            rep.provably_unwritten += 1;
        } else {
            rep.provably_written += 1;
        }
    }
    return rep;
}

fn countDualSentinelDropped(run1_bytes: []align(4) const u8, run2_gt: harness.GuardedTensor) !DroppedWriteReport {
    const elems = run2_gt.elems;
    return switch (run2_gt.dtype) {
        .bfloat16, .float16 => try countDualSentinelDroppedSlice(
            u16,
            std.mem.bytesAsSlice(u16, run1_bytes)[0..elems],
            run2_gt.raw.hostSlice(u16).?,
            elems,
            harness.SENTINEL_BF16_V2,
            harness.SENTINEL_BF16_V2_ALT,
        ),
        .uint32 => try countDualSentinelDroppedSlice(
            u32,
            std.mem.bytesAsSlice(u32, run1_bytes)[0..elems],
            run2_gt.raw.hostSlice(u32).?,
            elems,
            harness.SENTINEL_U32_V2,
            harness.SENTINEL_U32_V2_ALT,
        ),
        .int32 => try countDualSentinelDroppedSlice(
            i32,
            std.mem.bytesAsSlice(i32, run1_bytes)[0..elems],
            run2_gt.raw.hostSlice(i32).?,
            elems,
            harness.SENTINEL_I32_V2,
            harness.SENTINEL_I32_V2_ALT,
        ),
        .float32 => try countDualSentinelDroppedSlice(
            u32,
            std.mem.bytesAsSlice(u32, run1_bytes)[0..elems],
            run2_gt.raw.hostSlice(u32).?,
            elems,
            harness.SENTINEL_F32_BITS_V2,
            harness.SENTINEL_F32_BITS_V2_ALT,
        ),
        .int8 => try countDualSentinelDroppedSlice(
            i8,
            std.mem.bytesAsSlice(i8, run1_bytes)[0..elems],
            run2_gt.raw.hostSlice(i8).?,
            elems,
            harness.SENTINEL_I8_V2,
            harness.SENTINEL_I8_V2_ALT,
        ),
        .uint8 => try countDualSentinelDroppedSlice(
            u8,
            std.mem.bytesAsSlice(u8, run1_bytes)[0..elems],
            run2_gt.raw.hostSlice(u8).?,
            elems,
            harness.SENTINEL_U8_V2,
            harness.SENTINEL_U8_V2_ALT,
        ),
        else => error.UnsupportedDType,
    };
}

fn assertDroppedWriteCaught(
    comptime CtxT: type,
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    needle: []const u8,
    replacement: []const u8,
    ref: harness.GuardedTensor,
    mut: harness.GuardedTensor,
    min_dropped: usize,
    user_ctx: CtxT,
    dispatch_fn: *const fn (*qs.Context, qs.Pipeline, CtxT) anyerror!void,
) !void {
    const patched = try applyUniquePatch(allocator, msl_source, name, needle, replacement);
    defer allocator.free(patched);
    const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, fn_name_z, math_mode);

    // Run 1 with primary sentinel: confirm parity comparator catches unwritten cells RED.
    try mut.resetSentinelWith(.primary);
    try dispatch_fn(ctx, mut_pso, user_ctx);
    const diffs_pri = try harness.assertGuardedEqualAndUntouched(ref, mut, name);
    const byte_len = mut.elems * mut.dtype.byteSize();
    const run1_copy = try allocator.alignedAlloc(u8, .@"4", byte_len);
    defer allocator.free(run1_copy);
    const raw_bytes: [*]const u8 = @ptrCast(mut.raw.hostPtr().?);
    @memcpy(run1_copy, raw_bytes[0..byte_len]);

    // Run 2 with alt sentinel: cells matching (S_PRI, S_ALT) across both runs are provably unwritten
    // with zero sentinel-collision ambiguity on int8/bf16/f16/f32/i32.
    try mut.resetSentinelWith(.alt);
    try dispatch_fn(ctx, mut_pso, user_ctx);
    const rep = try countDualSentinelDropped(run1_copy, mut);

    if (rep.provably_written == 0 or rep.provably_unwritten < min_dropped or diffs_pri == 0) {
        std.debug.print(
            "[DROPPED-WRITE-MUTANT {s}] FAIL: written={d} unwritten={d} (need >= {d}) diffs_pri={d}\n",
            .{ name, rep.provably_written, rep.provably_unwritten, min_dropped, diffs_pri },
        );
        return error.MutantSurvived;
    }
}

const V1DispatchCtx = struct {
    v1: *const V1Compiled,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid: [3]u32,
    tg: [3]u32,
};

fn v1DispatchCb(ctx: *qs.Context, enc: *qs.Encoder, d: V1DispatchCtx) !void {
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, d.v1.pso, d.v1.gen.shape_infos, d.ins, d.outs, d.grid, d.tg, null);
}

// ============================================================================
// SECTION 1: HC 17 LEGACY PLUGIN ROWS
// ============================================================================

fn runHcSmallMNormQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hc_c: u32 = 4;
    const hid: u32 = 2048;
    const k_tot: u32 = hc_c * hid;
    const h_in = try allocInputTensor(arena, &.{ @intCast(m_rows), hc_c, hid }, .bfloat16, use_offset);
    const norm_w = try allocInputTensor(arena, &.{ hc_c, hid }, .bfloat16, use_offset);
    const inj_w: ?qs.Tensor = if (with_inj) try allocInputTensor(arena, &.{ k_tot, hc_c }, .bfloat16, use_offset) else null;
    const prev_out: ?qs.Tensor = if (with_write) try allocInputTensor(arena, &.{ @intCast(m_rows), hid }, .bfloat16, use_offset) else null;
    const prev_inj: ?qs.Tensor = if (with_write) try allocInputTensor(arena, &.{ @intCast(m_rows), hc_c }, .bfloat16, use_offset) else null;
    fillBf16(h_in, rnd, 1.5);
    fillBf16(norm_w, rnd, 1.2);
    if (inj_w) |t| fillBf16(t, rnd, 0.4);
    if (prev_out) |t| fillBf16(t, rnd, 1.0);
    if (prev_inj) |t| fillBf16(t, rnd, 0.5);

    const h_next_v1 = if (with_write) try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), hc_c, hid }, .bfloat16, false, use_offset) else null;
    const h_next_v2 = if (with_write) try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), hc_c, hid }, .bfloat16, true, use_offset) else null;
    const inv_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), hc_c }, .float32, false, use_offset);
    const inv_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), hc_c }, .float32, true, use_offset);
    const xq_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), k_tot }, .int8, false, use_offset);
    const xq_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), k_tot }, .int8, true, use_offset);
    const xs_v1 = try allocGuardedMaybeOffset(arena, &.{ k_tot / 256, @intCast(m_rows) }, .float32, false, use_offset);
    const xs_v2 = try allocGuardedMaybeOffset(arena, &.{ k_tot / 256, @intCast(m_rows) }, .float32, true, use_offset);
    const injp_v1 = if (with_inj) try allocGuardedMaybeOffset(arena, &.{ hc_c, @intCast(m_rows), hc_c }, .float32, false, use_offset) else null;
    const injp_v2 = if (with_inj) try allocGuardedMaybeOffset(arena, &.{ hc_c, @intCast(m_rows), hc_c }, .float32, true, use_offset) else null;

    const spec: hc.legacy_hc.HcSmallMNormQuantSpec = .{
        .h_in = h_in,
        .norm_w = norm_w,
        .inj_w = inj_w,
        .prev_out = prev_out,
        .prev_inj = prev_inj,
        .h_next = if (h_next_v2) |g| g.view else null,
        .inv_rms = inv_v2.view,
        .xq = xq_v2.view,
        .xs = xs_v2.view,
        .inj_part = if (injp_v2) |g| g.view else null,
    };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSmallMNormQuant(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const mode_idx: usize = (@as(usize, @intFromBool(with_write)) << 1) | @as(usize, @intFromBool(with_inj));
    const v1_names = [4][]const u8{
        "tnx_hc_smallm_norm_quant",
        "tnx_hc_smallm_norm_quant_inj",
        "tnx_hc_smallm_norm_quant_write",
        "tnx_hc_smallm_norm_quant_write_inj",
    };
    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 21\n#define HC_WITH_WRITE {d}\n#define HC_WITH_INJ_OUT {d}\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_write), @intFromBool(with_inj) },
    );
    defer allocator.free(hdr);

    var in_names_buf: [5][]const u8 = undefined;
    var ins_buf: [5]qs.Tensor = undefined;
    var n_in: usize = 0;
    in_names_buf[n_in] = "h_in";
    ins_buf[n_in] = h_in;
    n_in += 1;
    in_names_buf[n_in] = "norm_w";
    ins_buf[n_in] = norm_w;
    n_in += 1;
    if (with_inj) {
        in_names_buf[n_in] = "inj_w";
        ins_buf[n_in] = inj_w.?;
        n_in += 1;
    }
    if (with_write) {
        in_names_buf[n_in] = "prev_out";
        ins_buf[n_in] = prev_out.?;
        n_in += 1;
        in_names_buf[n_in] = "prev_inj";
        ins_buf[n_in] = prev_inj.?;
        n_in += 1;
    }

    var out_names_buf: [5][]const u8 = undefined;
    var outs_buf: [5]qs.Tensor = undefined;
    var n_out: usize = 0;
    if (with_write) {
        out_names_buf[n_out] = "h_next";
        outs_buf[n_out] = h_next_v1.?.view;
        n_out += 1;
    }
    out_names_buf[n_out] = "inv_rms";
    outs_buf[n_out] = inv_v1.view;
    n_out += 1;
    out_names_buf[n_out] = "xq";
    outs_buf[n_out] = xq_v1.view;
    n_out += 1;
    out_names_buf[n_out] = "xs";
    outs_buf[n_out] = xs_v1.view;
    n_out += 1;
    if (with_inj) {
        out_names_buf[n_out] = "inj_part";
        outs_buf[n_out] = injp_v1.?.view;
        n_out += 1;
    }

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "EPS_BITS", .value = .{ .int = 897988541 } },
    };
    var v1 = try compileV1(allocator, ctx, v1_names[mode_idx], in_names_buf[0..n_in], out_names_buf[0..n_out], v1_hc_src, hdr, ins_buf[0..n_in], outs_buf[0..n_out], &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ hc_c * 256, m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins_buf[0..n_in], outs_buf[0..n_out], grid, tg);

    if (with_write) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(h_next_v1.?, h_next_v2.?, "hc21.h_next"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(inv_v1, inv_v2, "hc21.inv_rms"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xq_v1, xq_v2, "hc21.xq"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xs_v1, xs_v2, "hc21.xs"));
    if (with_inj) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(injp_v1.?, injp_v2.?, "hc21.inj_part"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins_buf[0..n_in], .outs = outs_buf[0..n_out], .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSmallMNormQuantSpec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMNormQuant(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcSmallMDownSplitK(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    bm: u32,
    split_k: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const k_tot: u32 = 8192;
    const n_down: u32 = 256;
    const xq = try allocInputTensor(arena, &.{ @intCast(m_rows), k_tot }, .int8, use_offset);
    const xs = try allocInputTensor(arena, &.{ k_tot / 256, @intCast(m_rows) }, .float32, use_offset);
    const down_q = try allocInputTensor(arena, &.{ n_down, k_tot }, .int8, use_offset);
    const down_s = try allocInputTensor(arena, &.{ k_tot / 256, n_down }, .float32, use_offset);
    fillI8(xq, rnd);
    fillF32(xs, rnd, 0.01, 0.25);
    fillI8(down_q, rnd);
    fillF32(down_s, rnd, 0.01, 0.25);

    const dp_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(split_k), @intCast(m_rows), n_down }, .float16, false, use_offset);
    const dp_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(split_k), @intCast(m_rows), n_down }, .float16, true, use_offset);
    const spec: hc.legacy_hc.HcSmallMDownSplitKF16Spec = .{
        .xq = xq,
        .xs = xs,
        .down_q = down_q,
        .down_s = down_s,
        .down_part = dp_v2.view,
        .bm = bm,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSmallMDownSplitKF16(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "{s}\n#define HC_MODE 22\n#define PART_F16 1\n", .{v1_mpp_src});
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ xq, xs, down_q, down_s };
    const outs = [_]qs.Tensor{dp_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 8192 } },
        .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
        .{ .name = "BN", .value = .{ .int = 32 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "SPLIT_K", .value = .{ .int = @intCast(split_k) } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_hc_smallm_down_splitk_f16", &.{ "xq", "xs", "down_q", "down_s" }, &.{"down_part"}, v1_hc_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ (n_down / 32) * 128, (m_rows + bm - 1) / bm, split_k };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(dp_v1, dp_v2, "hc22.down_part"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSmallMDownSplitKF16Spec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMDownSplitKF16(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcSmallMSiluQuantRf(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    split_k: u32,
    with_inj: bool,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const down_part = try allocInputTensor(arena, &.{ @intCast(split_k), @intCast(m_rows), 256 }, .float16, use_offset);
    const inj_part: ?qs.Tensor = if (with_inj) try allocInputTensor(arena, &.{ 4, @intCast(m_rows), 4 }, .float32, use_offset) else null;
    fillF16(down_part, rnd, 0.5);
    if (inj_part) |t| fillF32(t, rnd, -1.5, 1.5);

    const aq_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 256 }, .int8, false, use_offset);
    const aq_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 256 }, .int8, true, use_offset);
    const as_v1 = try allocGuardedMaybeOffset(arena, &.{@intCast(m_rows)}, .float32, false, use_offset);
    const as_v2 = try allocGuardedMaybeOffset(arena, &.{@intCast(m_rows)}, .float32, true, use_offset);
    const inj_v1 = if (with_inj) try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, false, use_offset) else null;
    const inj_v2 = if (with_inj) try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, true, use_offset) else null;

    const spec: hc.legacy_hc.HcSmallMSiluQuantRfF16Spec = .{
        .down_part = down_part,
        .inj_part = inj_part,
        .act_q = aq_v2.view,
        .act_s = as_v2.view,
        .inj = if (inj_v2) |g| g.view else null,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 23\n#define HC_WITH_INJ_PART {d}\n#define PART_F16 1\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_inj) },
    );
    defer allocator.free(hdr);

    const ins_0 = [_]qs.Tensor{down_part};
    const ins_1 = [_]qs.Tensor{ down_part, inj_part orelse down_part };
    const outs_0 = [_]qs.Tensor{ aq_v1.view, as_v1.view };
    const outs_1 = [_]qs.Tensor{ aq_v1.view, as_v1.view, if (inj_v1) |g| g.view else as_v1.view };
    const ins: []const qs.Tensor = if (with_inj) &ins_1 else &ins_0;
    const outs: []const qs.Tensor = if (with_inj) &outs_1 else &outs_0;
    const in_names: []const []const u8 = if (with_inj) &.{ "down_part", "inj_part" } else &.{"down_part"};
    const out_names: []const []const u8 = if (with_inj) &.{ "act_q", "act_s", "inj" } else &.{ "act_q", "act_s" };
    const kname = if (with_inj) "tnx_hc_smallm_silu_quant_rf_inj_f16" else "tnx_hc_smallm_silu_quant_rf_f16";

    var v1 = try compileV1(allocator, ctx, kname, in_names, out_names, v1_hc_src, hdr, ins, outs, &.{});
    defer v1.deinit(allocator);

    const grid = [3]u32{ m_rows * 32, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins, outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(aq_v1, aq_v2, "hc23.act_q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(as_v1, as_v2, "hc23.act_s"));
    if (with_inj) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(inj_v1.?, inj_v2.?, "hc23.inj"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins, .outs = outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSmallMSiluQuantRfF16Spec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcNormRotDown(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    bm: u32,
    with_write: bool,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const h_in = try allocInputTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, use_offset);
    const norm_w = try allocInputTensor(arena, &.{ 4, 2048 }, .bfloat16, use_offset);
    const down_q = try allocInputTensor(arena, &.{ 256, 8192 }, .int8, use_offset);
    const down_s = try allocInputTensor(arena, &.{ 32, 256 }, .float32, use_offset);
    const inj_w = try allocInputTensor(arena, &.{ 8192, 4 }, .bfloat16, use_offset);
    const prev_out: ?qs.Tensor = if (with_write) try allocInputTensor(arena, &.{ @intCast(m_rows), 2048 }, .bfloat16, use_offset) else null;
    const prev_inj: ?qs.Tensor = if (with_write) try allocInputTensor(arena, &.{ @intCast(m_rows), 4 }, .bfloat16, use_offset) else null;
    fillBf16(h_in, rnd, 1.5);
    fillBf16(norm_w, rnd, 1.2);
    fillI8(down_q, rnd);
    fillF32(down_s, rnd, 0.01, 0.25);
    fillBf16(inj_w, rnd, 0.4);
    if (prev_out) |t| fillBf16(t, rnd, 1.0);
    if (prev_inj) |t| fillBf16(t, rnd, 0.5);

    const h_next_v1 = if (with_write) try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, false, use_offset) else null;
    const h_next_v2 = if (with_write) try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, true, use_offset) else null;
    const n4_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, false, use_offset);
    const n4_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, true, use_offset);
    const dp_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 256 }, .float32, false, use_offset);
    const dp_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 256 }, .float32, true, use_offset);
    const ip_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 4 }, .float32, false, use_offset);
    const ip_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), 4, 4 }, .float32, true, use_offset);

    const spec: hc.legacy_hc.HcNormRotDownSpec = .{
        .h_in = h_in,
        .norm_w = norm_w,
        .down_q = down_q,
        .down_s = down_s,
        .inj_w = inj_w,
        .prev_out = prev_out,
        .prev_inj = prev_inj,
        .h_next = if (h_next_v2) |g| g.view else null,
        .n4 = n4_v2.view,
        .down_part = dp_v2.view,
        .inj_part = ip_v2.view,
        .bm = bm,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcNormRotDown(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 8\n#define HC_WITH_WRITE {d}\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_write) },
    );
    defer allocator.free(hdr);

    const ins_0 = [_]qs.Tensor{ h_in, norm_w, down_q, down_s, inj_w };
    const ins_1 = [_]qs.Tensor{ h_in, norm_w, down_q, down_s, inj_w, prev_out orelse h_in, prev_inj orelse h_in };
    const outs_0 = [_]qs.Tensor{ n4_v1.view, dp_v1.view, ip_v1.view };
    const outs_1 = [_]qs.Tensor{ if (h_next_v1) |g| g.view else n4_v1.view, n4_v1.view, dp_v1.view, ip_v1.view };
    const ins: []const qs.Tensor = if (with_write) &ins_1 else &ins_0;
    const outs: []const qs.Tensor = if (with_write) &outs_1 else &outs_0;
    const in_names: []const []const u8 = if (with_write) &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" } else &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w" };
    const out_names: []const []const u8 = if (with_write) &.{ "h_next", "n4", "down_part", "inj_part" } else &.{ "n4", "down_part", "inj_part" };
    const kname = if (with_write) "tnx_hc_norm_rot_down_write" else "tnx_hc_norm_rot_down";

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "N_DOWN", .value = .{ .int = 256 } },
        .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
        .{ .name = "ROWS_SG", .value = .{ .int = 2 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "KSPLIT", .value = .{ .int = 1 } },
        .{ .name = "EPS_BITS", .value = .{ .int = 897988541 } },
        .{ .name = "WITH_INJ", .value = .{ .int = 1 } },
        .{ .name = "DEC_V2", .value = .{ .int = 1 } },
        .{ .name = "L1_V3", .value = .{ .int = 0 } },
        .{ .name = "L1_NTG", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, kname, in_names, out_names, v1_hc_src, hdr, ins, outs, &targs);
    defer v1.deinit(allocator);

    // total_tgs = HC * (N_DOWN / (NSG * ROWS_SG) + 1) = 4 * 33 = 132; nt = NSG * 32 = 128
    const grid = [3]u32{ 132 * 128, (m_rows + bm - 1) / bm, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins, outs, grid, tg);

    if (with_write) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(h_next_v1.?, h_next_v2.?, "hc8.h_next"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(n4_v1, n4_v2, "hc8.n4"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(dp_v1, dp_v2, "hc8.down_part"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(ip_v1, ip_v2, "hc8.inj_part"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins, .outs = outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcNormRotDownSpec) !void {
            _ = try hc.legacy_hc.encodeHcNormRotDown(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcSiluRotUpMix2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    bm: u32,
    with_inj: bool,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const down_part = try allocInputTensor(arena, &.{ @intCast(m_rows), 4, 256 }, .float32, use_offset);
    const up_q = try allocInputTensor(arena, &.{ 8192, 256 }, .int8, use_offset);
    const up_s = try allocInputTensor(arena, &.{8192}, .float32, use_offset);
    const n4 = try allocInputTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, use_offset);
    const inj_part: ?qs.Tensor = if (with_inj) try allocInputTensor(arena, &.{ @intCast(m_rows), 4, 4 }, .float32, use_offset) else null;
    fillF32(down_part, rnd, -1.0, 1.0);
    fillI8(up_q, rnd);
    fillF32(up_s, rnd, 0.01, 0.25);
    fillBf16(n4, rnd, 1.5);
    if (inj_part) |t| fillF32(t, rnd, -1.0, 1.0);

    const mix_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, false, use_offset);
    const mix_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, true, use_offset);
    const inj_v1 = if (with_inj) try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, false, use_offset) else null;
    const inj_v2 = if (with_inj) try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, true, use_offset) else null;

    const spec: hc.legacy_hc.HcSiluRotUpMix2Spec = .{
        .down_part = down_part,
        .up_q = up_q,
        .up_s = up_s,
        .n4 = n4,
        .inj_part = inj_part,
        .mixed = mix_v2.view,
        .inj = if (inj_v2) |g| g.view else null,
        .bm = bm,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSiluRotUpMix2(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE {d}\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_inj) },
    );
    defer allocator.free(hdr);

    const ins_0 = [_]qs.Tensor{ down_part, up_q, up_s, n4 };
    const ins_1 = [_]qs.Tensor{ down_part, up_q, up_s, n4, inj_part orelse down_part };
    const outs_0 = [_]qs.Tensor{mix_v1.view};
    const outs_1 = [_]qs.Tensor{ mix_v1.view, if (inj_v1) |g| g.view else mix_v1.view };
    const ins: []const qs.Tensor = if (with_inj) &ins_1 else &ins_0;
    const outs: []const qs.Tensor = if (with_inj) &outs_1 else &outs_0;
    const in_names: []const []const u8 = if (with_inj) &.{ "down_part", "up_q", "up_s", "n4", "inj_part" } else &.{ "down_part", "up_q", "up_s", "n4" };
    const out_names: []const []const u8 = if (with_inj) &.{ "mixed", "inj" } else &.{"mixed"};
    const kname = if (with_inj) "tnx_hc_silu_rot_up_mix2_inj" else "tnx_hc_silu_rot_up_mix2";

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "UP_VEC", .value = .{ .int = 1 } },
        .{ .name = "UP_JHS", .value = .{ .int = 1 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "COL_SG", .value = .{ .int = 1 } },
        .{ .name = "DEC_V2", .value = .{ .int = 1 } },
        .{ .name = "L2_NTG", .value = .{ .int = 0 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
    };
    var v1 = try compileV1(allocator, ctx, kname, in_names, out_names, v1_hc_src, hdr, ins, outs, &targs);
    defer v1.deinit(allocator);

    // n_groups = 2048 / (8 * 1) = 256, nt = 8 * 32 = 256
    const grid = [3]u32{ 256 * 256, (m_rows + bm - 1) / bm, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins, outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(mix_v1, mix_v2, "hc3.mixed"));
    if (with_inj) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(inj_v1.?, inj_v2.?, "hc3.inj"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins, .outs = outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSiluRotUpMix2Spec) !void {
            _ = try hc.legacy_hc.encodeHcSiluRotUpMix2(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcUpMixPrefillFromHDbRule7(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const act_q = try allocInputTensor(arena, &.{ @intCast(m_rows), 256 }, .int8, use_offset);
    const act_s = try allocInputTensor(arena, &.{@intCast(m_rows)}, .float32, use_offset);
    const up_q = try allocInputTensor(arena, &.{ 8192, 256 }, .int8, use_offset);
    const up_s = try allocInputTensor(arena, &.{8192}, .float32, use_offset);
    const h_cur = try allocInputTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, use_offset);
    const norm_w = try allocInputTensor(arena, &.{ 4, 2048 }, .bfloat16, use_offset);
    const inv_rms = try allocInputTensor(arena, &.{ @intCast(m_rows), 4 }, .float32, use_offset);
    fillI8(act_q, rnd);
    fillF32(act_s, rnd, 0.01, 0.25);
    fillI8(up_q, rnd);
    fillF32(up_s, rnd, 0.01, 0.25);
    fillBf16(h_cur, rnd, 1.5);
    fillBf16(norm_w, rnd, 1.2);
    fillF32(inv_rms, rnd, 0.2, 2.0);

    const mix_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, false, use_offset);
    const mix_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, true, use_offset);

    const spec: hc.up_mix_prefill.HcUpMixPrefillFromHSpec = .{
        .act_q = act_q,
        .act_s = act_s,
        .up_q = up_q,
        .up_s = up_s,
        .h_cur = h_cur,
        .norm_w = norm_w,
        .inv_rms = inv_rms,
        .mixed = mix_v2.view,
        .variant = .bn32_swz0,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.up_mix_prefill.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "{s}\n#define HC_MODE 6\n#define FROM_H 1\n#define HC6_DB_MT1 1\n", .{v1_mpp_src});
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms };
    const outs = [_]qs.Tensor{mix_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "BM", .value = .{ .int = 64 } },
        .{ .name = "BN", .value = .{ .int = 32 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "UP_V2", .value = .{ .int = 1 } },
        .{ .name = "Q_USE_HTILE", .value = .{ .int = 0 } },
        .{ .name = "Q_OT_ROWS", .value = .{ .int = 16 } },
        .{ .name = "HC6_SWZ", .value = .{ .int = 1 } },
        .{ .name = "HC6_SWZ_W_OVR", .value = .{ .int = 0 } },
        .{ .name = "UP_FAST", .value = .{ .int = 0 } },
        .{ .name = "MT_UP", .value = .{ .int = 1 } },
        .{ .name = "UP_EXP2", .value = .{ .int = 0 } },
        .{ .name = "UP_VEC4", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_hc_up_mix_prefill_from_h_db", &.{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms" }, &.{"mixed"}, v1_hc_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const tn: u32 = 2048 / 32;
    const tm: u32 = (m_rows + 63) / 64;
    const grid = [3]u32{ tn * tm * 128, 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(mix_v1, mix_v2, "hc6_db_L270.mixed"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.up_mix_prefill.HcUpMixPrefillFromHSpec) !void {
            _ = try hc.up_mix_prefill.encodeHcUpMixPrefillFromH(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

// ============================================================================
// SECTION 2: QSA 6 LEGACY PLUGIN ROWS
// ============================================================================

const QsaViewMode = enum { contig, strided_offset, non_vec16 };

fn runQsaPrefillQkvPrep(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    strided: bool,
    strided_w: bool,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hq: u32 = 16;
    const hk: u32 = 2;
    const hd: u32 = 256;
    const q_cols: u32 = hq * 2 * hd; // 8192
    const kv_cols: u32 = hk * hd; // 512

    var q_proj: qs.Tensor = undefined;
    var k_proj: qs.Tensor = undefined;
    var v_proj: qs.Tensor = undefined;
    if (!strided) {
        q_proj = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), q_cols }, .bfloat16, use_offset);
        k_proj = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), kv_cols }, .bfloat16, use_offset);
        v_proj = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), kv_cols }, .bfloat16, use_offset);
        fillBf16(q_proj, rnd, 1.5);
        fillBf16(k_proj, rnd, 1.5);
        fillBf16(v_proj, rnd, 1.5);
    } else {
        const joined_cols: u32 = q_cols + 2 * kv_cols;
        const joined = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), joined_cols }, .bfloat16, use_offset);
        fillBf16(joined, rnd, 1.5);
        q_proj = joined;
        q_proj.shape[2] = q_cols;
        q_proj.strides[0] = @as(i64, seq_len) * @as(i64, joined_cols);
        q_proj.strides[1] = @intCast(joined_cols);
        q_proj.strides[2] = 1;

        k_proj = try joined.advanceBytes(@as(usize, q_cols) * 2);
        k_proj.shape[2] = kv_cols;
        k_proj.strides[0] = @as(i64, seq_len) * @as(i64, joined_cols);
        k_proj.strides[1] = @intCast(joined_cols);
        k_proj.strides[2] = 1;

        v_proj = try joined.advanceBytes(@as(usize, q_cols + kv_cols) * 2);
        v_proj.shape[2] = kv_cols;
        v_proj.strides[0] = @as(i64, seq_len) * @as(i64, joined_cols);
        v_proj.strides[1] = @intCast(joined_cols);
        v_proj.strides[2] = 1;
    }

    var qw: qs.Tensor = undefined;
    var kw: qs.Tensor = undefined;
    if (!strided_w) {
        qw = try allocInputTensor(arena, &.{hd}, .bfloat16, use_offset);
        kw = try allocInputTensor(arena, &.{hd}, .bfloat16, use_offset);
        fillBf16(qw, rnd, 1.2);
        fillBf16(kw, rnd, 1.2);
    } else {
        const qw_buf = try allocInputTensor(arena, &.{hd * 2}, .bfloat16, true);
        const kw_buf = try allocInputTensor(arena, &.{hd * 2}, .bfloat16, true);
        fillBf16(qw_buf, rnd, 1.2);
        fillBf16(kw_buf, rnd, 1.2);
        qw = qw_buf;
        qw.shape[0] = hd;
        qw.strides[0] = 2;
        kw = kw_buf;
        kw.shape[0] = hd;
        kw.strides[0] = 2;
    }

    const oq_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, hq, @intCast(seq_len), hd }, .bfloat16, false, use_offset);
    const oq_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, hq, @intCast(seq_len), hd }, .bfloat16, true, use_offset);
    const ok_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, false, use_offset);
    const ok_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, true, use_offset);
    const ov_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, false, use_offset);
    const ov_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, true, use_offset);

    const offset: i32 = 123;
    const rope_dim: u32 = 64;
    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1e-6;

    const spec: qsa.legacy_qsa.AttnPrefillQkvPrepBf16Spec = .{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .qw = qw,
        .kw = kw,
        .oq = oq_v2.view,
        .ok = ok_v2.view,
        .ov = ov_v2.view,
        .offset = offset,
        .rope_dim = rope_dim,
        .rope_theta = rope_theta,
        .eps = eps,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{
        @intCast(seq_len),
        offset,
        @intCast(rope_dim),
        @bitCast(rope_theta),
        @bitCast(eps),
        @intCast(hq),
        @intCast(hk),
        0,
    });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 26\n#define K26_QUANT_Q 0\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);

    const ins = [_]qs.Tensor{ q_proj, k_proj, v_proj, qw, kw, params_arr };
    const outs = [_]qs.Tensor{ oq_v1.view, ok_v1.view, ov_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_attn_prefill_qkv_prep", &.{ "q_proj", "k_proj", "v_proj", "qw", "kw", "params" }, &.{ "oq", "ok", "ov" }, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ (hq + 2 * hk) * seq_len * 32, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(oq_v1, oq_v2, "qsa26.oq"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(ok_v1, ok_v2, "qsa26.ok"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(ov_v1, ov_v2, "qsa26.ov"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.AttnPrefillQkvPrepBf16Spec) !void {
            _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runQsaSmallSParts(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    kv_len: u32,
    kb: u32,
    view_mode: QsaViewMode,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hq: u32 = 16;
    const hk: u32 = 2;
    const hd: u32 = 256;
    const nsplit: u32 = 16;
    const ratio: u32 = 4;
    const offset: i32 = @intCast(kv_len - seq_len);
    const scale: f32 = 1.0 / 16.0;
    const use_offset = (view_mode != .contig);

    const q = try allocInputTensor(arena, &.{ 1, hq, @intCast(seq_len), hd }, .bfloat16, use_offset);
    fillBf16(q, rnd, 0.8);

    var k: qs.Tensor = undefined;
    var v: qs.Tensor = undefined;
    var blocks: qs.Tensor = undefined;
    const n_blks: u32 = kv_len / ratio;
    switch (view_mode) {
        .contig => {
            k = try arena.allocTensor(&.{ 1, hk, @intCast(kv_len), hd }, .bfloat16);
            v = try arena.allocTensor(&.{ 1, hk, @intCast(kv_len), hd }, .bfloat16);
            blocks = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(kb) }, .int32);
            fillBf16(k, rnd, 0.8);
            fillBf16(v, rnd, 0.8);
            const blk_sl = blocks.hostSlice(i32).?;
            for (0..seq_len) |qi| {
                const vis = @min(n_blks, (@as(u32, @intCast(offset)) + @as(u32, @intCast(qi))) / ratio + 1);
                for (0..kb) |bi| {
                    blk_sl[qi * kb + bi] = if (bi < vis) @intCast(bi) else std.math.maxInt(i32);
                }
            }
        },
        .strided_offset => {
            const k_cap: u32 = kv_len + 64;
            const k_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(k_cap), hd }, .bfloat16, true);
            const v_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(k_cap), hd }, .bfloat16, true);
            fillBf16(k_full, rnd, 0.8);
            fillBf16(v_full, rnd, 0.8);
            k = try k_full.advanceBytes(@as(usize, 8) * hd * 2);
            k.shape[2] = @intCast(kv_len);
            k.strides[1] = @as(i64, k_cap) * hd;
            k.strides[2] = hd;
            k.strides[3] = 1;
            v = try v_full.advanceBytes(@as(usize, 8) * hd * 2);
            v.shape[2] = @intCast(kv_len);
            v.strides[1] = @as(i64, k_cap) * hd;
            v.strides[2] = hd;
            v.strides[3] = 1;

            const kb_cap: u32 = kb + 16;
            const bl_full = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), @intCast(kb_cap) }, .int32, true);
            const bsl = bl_full.hostSlice(i32).?;
            @memset(bsl, std.math.maxInt(i32));
            for (0..seq_len) |qi| {
                const vis = @min(n_blks, (@as(u32, @intCast(offset)) + @as(u32, @intCast(qi))) / ratio + 1);
                for (0..kb) |bi| {
                    bsl[qi * kb_cap + bi] = if (bi < vis) @intCast(bi) else std.math.maxInt(i32);
                }
            }
            blocks = bl_full;
            blocks.shape[2] = @intCast(kb);
            blocks.strides[1] = @intCast(kb_cap);
            blocks.strides[2] = 1;
        },
        .non_vec16 => {
            const k_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(kv_len), hd * 2 }, .bfloat16, true);
            const v_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(kv_len), hd * 2 }, .bfloat16, true);
            fillBf16(k_full, rnd, 0.8);
            fillBf16(v_full, rnd, 0.8);
            k = k_full;
            k.shape[3] = hd;
            k.strides[1] = @as(i64, kv_len) * (hd * 2);
            k.strides[2] = hd * 2;
            k.strides[3] = 2; // non-unit inner stride forces scalar fallback path
            v = v_full;
            v.shape[3] = hd;
            v.strides[1] = @as(i64, kv_len) * (hd * 2);
            v.strides[2] = hd * 2;
            v.strides[3] = 2;

            blocks = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), @intCast(kb) }, .int32, true);
            const blk_sl = blocks.hostSlice(i32).?;
            for (0..seq_len) |qi| {
                const vis = @min(n_blks, (@as(u32, @intCast(offset)) + @as(u32, @intCast(qi))) / ratio + 1);
                for (0..kb) |bi| {
                    blk_sl[qi * kb + bi] = if (bi < vis) @intCast(bi) else std.math.maxInt(i32);
                }
            }
        },
    }

    const pacc_v1 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), nsplit, hd }, .float32, false, use_offset);
    const pacc_v2 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), nsplit, hd }, .float32, true, use_offset);
    const pml_v1 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), nsplit, 2 }, .float32, false, use_offset);
    const pml_v2 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), nsplit, 2 }, .float32, true, use_offset);

    const spec: qsa.legacy_qsa.SmallSPartsSpec = .{
        .q = q,
        .k = k,
        .v = v,
        .blocks = blocks,
        .pacc = pacc_v2.view,
        .pml = pml_v2.view,
        .offset = offset,
        .ratio = ratio,
        .scale = scale,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeSmallSParts(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ offset, @intCast(ratio), @intCast(kv_len), @intCast(kb), @bitCast(scale), 0 });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 9\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);
    const ins = [_]qs.Tensor{ q, k, v, blocks, params_arr };
    const outs = [_]qs.Tensor{ pacc_v1.view, pml_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 1 } },
        .{ .name = "BK", .value = .{ .int = 16 } },
        .{ .name = "NSPLIT", .value = .{ .int = 16 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_qsa_small_s_parts", &.{ "q", "k", "v", "blocks", "params" }, &.{ "pacc", "pml" }, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ seq_len * 32, hk, nsplit };
    const tg = [3]u32{ 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pacc_v1, pacc_v2, "qsa9.pacc"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pml_v1, pml_v2, "qsa9.pml"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.SmallSPartsSpec) !void {
            _ = try qsa.legacy_qsa.encodeSmallSParts(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runQsaTreeDecodeParts(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    p0: u32,
    kb: u32,
    ns: u32,
    tree_mode: bool,
    nb_blk_limit: i32,
    view_mode: QsaViewMode,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hk: u32 = 2;
    const hq: u32 = 16;
    const hd: u32 = 256;
    const ratio: u32 = 4;
    const ch: u32 = 32;
    const scale: f32 = 1.0 / 16.0;
    const use_offset = (view_mode != .contig);

    const q = try allocInputTensor(arena, &.{ 1, hq, @intCast(seq_len), hd }, .bfloat16, use_offset);
    fillBf16(q, rnd, 0.8);

    var hk_t: qs.Tensor = undefined;
    var hv_t: qs.Tensor = undefined;
    var nk_t: qs.Tensor = undefined;
    var nv_t: qs.Tensor = undefined;
    var blocks: qs.Tensor = undefined;
    const n_hist_blks = p0 / ratio;
    switch (view_mode) {
        .contig => {
            hk_t = try arena.allocTensor(&.{ 1, hk, @intCast(p0 + 16), hd }, .bfloat16);
            hv_t = try arena.allocTensor(&.{ 1, hk, @intCast(p0 + 16), hd }, .bfloat16);
            nk_t = try arena.allocTensor(&.{ 1, hk, @intCast(seq_len), hd }, .bfloat16);
            nv_t = try arena.allocTensor(&.{ 1, hk, @intCast(seq_len), hd }, .bfloat16);
            blocks = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(kb) }, .int32);
            fillBf16(hk_t, rnd, 0.8);
            fillBf16(hv_t, rnd, 0.8);
            fillBf16(nk_t, rnd, 0.8);
            fillBf16(nv_t, rnd, 0.8);
            const bsl = blocks.hostSlice(i32).?;
            for (0..seq_len) |qi| {
                for (0..kb) |bi| {
                    bsl[qi * kb + bi] = if (bi < n_hist_blks) @intCast(bi) else std.math.maxInt(i32);
                }
            }
        },
        .strided_offset => {
            const h_cap: u32 = p0 + 64;
            const hk_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(h_cap), hd }, .bfloat16, true);
            const hv_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(h_cap), hd }, .bfloat16, true);
            fillBf16(hk_full, rnd, 0.8);
            fillBf16(hv_full, rnd, 0.8);
            hk_t = try hk_full.advanceBytes(@as(usize, 8) * hd * 2);
            hk_t.shape[2] = @intCast(p0 + 16);
            hk_t.strides[1] = @as(i64, h_cap) * hd;
            hk_t.strides[2] = hd;
            hk_t.strides[3] = 1;
            hv_t = try hv_full.advanceBytes(@as(usize, 8) * hd * 2);
            hv_t.shape[2] = @intCast(p0 + 16);
            hv_t.strides[1] = @as(i64, h_cap) * hd;
            hv_t.strides[2] = hd;
            hv_t.strides[3] = 1;

            const nk_cap: u32 = seq_len + 8;
            const nk_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(nk_cap), hd }, .bfloat16, true);
            const nv_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(nk_cap), hd }, .bfloat16, true);
            fillBf16(nk_full, rnd, 0.8);
            fillBf16(nv_full, rnd, 0.8);
            nk_t = nk_full;
            nk_t.shape[2] = @intCast(seq_len);
            nk_t.strides[1] = @as(i64, nk_cap) * hd;
            nv_t = nv_full;
            nv_t.shape[2] = @intCast(seq_len);
            nv_t.strides[1] = @as(i64, nk_cap) * hd;

            const kb_cap: u32 = kb + 8;
            const bl_full = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), @intCast(kb_cap) }, .int32, true);
            const bsl = bl_full.hostSlice(i32).?;
            @memset(bsl, std.math.maxInt(i32));
            for (0..seq_len) |qi| {
                for (0..kb) |bi| {
                    bsl[qi * kb_cap + bi] = if (bi < n_hist_blks) @intCast(bi) else std.math.maxInt(i32);
                }
            }
            blocks = bl_full;
            blocks.shape[2] = @intCast(kb);
            blocks.strides[1] = @intCast(kb_cap);
            blocks.strides[2] = 1;
        },
        .non_vec16 => {
            const hk_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(p0 + 16), hd * 2 }, .bfloat16, true);
            const hv_full = try allocInputTensor(arena, &.{ 1, hk, @intCast(p0 + 16), hd * 2 }, .bfloat16, true);
            fillBf16(hk_full, rnd, 0.8);
            fillBf16(hv_full, rnd, 0.8);
            hk_t = hk_full;
            hk_t.shape[3] = hd;
            hk_t.strides[1] = @as(i64, p0 + 16) * (hd * 2);
            hk_t.strides[2] = hd * 2;
            hk_t.strides[3] = 2; // forces rolled 4-iter scalar load_vec8_u4 path
            hv_t = hv_full;
            hv_t.shape[3] = hd;
            hv_t.strides[1] = @as(i64, p0 + 16) * (hd * 2);
            hv_t.strides[2] = hd * 2;
            hv_t.strides[3] = 2;

            nk_t = try allocInputTensor(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, true);
            nv_t = try allocInputTensor(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, true);
            blocks = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), @intCast(kb) }, .int32, true);
            fillBf16(nk_t, rnd, 0.8);
            fillBf16(nv_t, rnd, 0.8);
            const bsl = blocks.hostSlice(i32).?;
            for (0..seq_len) |qi| {
                for (0..kb) |bi| {
                    bsl[qi * kb + bi] = if (bi < n_hist_blks) @intCast(bi) else std.math.maxInt(i32);
                }
            }
        },
    }
    const anc_mask = try allocInputTensor(arena, &.{@intCast(seq_len)}, .uint32, use_offset);
    const am = anc_mask.hostSlice(u32).?;
    for (0..seq_len) |qi| {
        am[qi] = (@as(u32, 1) << @intCast(qi)) | 1 | (if (qi >= 2) (@as(u32, 1) << @intCast(qi / 2)) else 0);
    }

    const pacc_v1 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), @intCast(ns), hd }, .float32, false, use_offset);
    const pacc_v2 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), @intCast(ns), hd }, .float32, true, use_offset);
    const pml_v1 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), @intCast(ns), 2 }, .float32, false, use_offset);
    const pml_v2 = try allocGuardedMaybeOffset(arena, &.{ hq, @intCast(seq_len), @intCast(ns), 2 }, .float32, true, use_offset);

    const spec: qsa.legacy_qsa.TreeDecodePartsSpec = .{
        .q = q,
        .hk = hk_t,
        .hv = hv_t,
        .nk = nk_t,
        .nv = nv_t,
        .blocks = blocks,
        .anc_mask = anc_mask,
        .pacc = pacc_v2.view,
        .pml = pml_v2.view,
        .p0 = @intCast(p0),
        .ratio = ratio,
        .scale = scale,
        .nb_blk_limit = nb_blk_limit,
        .ns = ns,
        .ch = ch,
        .tree_mode = tree_mode,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeTreeDecodeParts(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ @intCast(p0), @intCast(ratio), @intCast(seq_len), @intCast(kb), @bitCast(scale), nb_blk_limit });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 16\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);
    const ins = [_]qs.Tensor{ q, hk_t, hv_t, nk_t, nv_t, blocks, anc_mask, params_arr };
    const outs = [_]qs.Tensor{ pacc_v1.view, pml_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GQA", .value = .{ .int = 8 } },
        .{ .name = "CH", .value = .{ .int = @intCast(ch) } },
        .{ .name = "NS", .value = .{ .int = @intCast(ns) } },
        .{ .name = "TREE_MODE", .value = .{ .int = @intFromBool(tree_mode) } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_qsa_tree_decode_parts", &.{ "q", "hk", "hv", "nk", "nv", "blocks", "anc_mask", "params" }, &.{ "pacc", "pml" }, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ ns * 8 * 32, hk, seq_len };
    const tg = [3]u32{ 8 * 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pacc_v1, pacc_v2, "qsa16.pacc"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pml_v1, pml_v2, "qsa16.pml"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.TreeDecodePartsSpec) !void {
            _ = try qsa.legacy_qsa.encodeTreeDecodeParts(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runQsaSelectSplitPair(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    nb: u32,
    n_groups: u32,
    offset: i32,
    use_offset: bool,
    do_abba: bool,
) !?struct { local: AbbaTiming, merge: AbbaTiming } {
    try arena.reset();
    const ratio: u32 = 4;
    const kb: u32 = 512;
    const scores = try allocInputTensor(arena, &.{ 1, @intCast(seq_len), @intCast(nb) }, .float32, use_offset);
    const sc_sl = scores.hostSlice(f32).?;
    for (sc_sl, 0..) |*x, i| {
        const r = i % nb;
        if (r == 7 or r == 19 or r == 513) {
            x.* = 3.5; // Exact ties across slices
        } else if (r == 13) {
            x.* = -std.math.inf(f32);
        } else if (r == 29) {
            x.* = std.math.nan(f32);
        } else {
            x.* = (rnd.float(f32) * 2.0 - 1.0) * 10.0;
        }
    }

    const loc_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(seq_len), @intCast(n_groups * kb) }, .int32, false, use_offset);
    const loc_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(seq_len), @intCast(n_groups * kb) }, .int32, true, use_offset);
    const mrg_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(seq_len), kb }, .int32, false, use_offset);
    const mrg_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, @intCast(seq_len), kb }, .int32, true, use_offset);

    const loc_spec: qsa.legacy_qsa.SelectSplitLocalSpec = .{
        .scores = scores,
        .local_ids = loc_v2.view,
        .offset = offset,
        .ratio = ratio,
        .n_groups = n_groups,
    };
    const mrg_spec: qsa.legacy_qsa.SelectSplitMergeSpec = .{
        .scores = scores,
        .local_ids = loc_v2.view,
        .ids = mrg_v2.view,
    };

    // v2 local + merge
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeSelectSplitLocal(ctx.dev, &ctx.pipelines, &enc, loc_spec);
        enc.memoryBarrierBuffers();
        _ = try qsa.legacy_qsa.encodeSelectSplitMerge(ctx.dev, &ctx.pipelines, &enc, mrg_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ offset, @intCast(ratio), @intCast(nb), @intCast(n_groups), 0, 0 });
    const src_loc = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 3\n{s}", .{v1_qsa_src});
    defer allocator.free(src_loc);
    const src_mrg = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 4\n{s}", .{v1_qsa_src});
    defer allocator.free(src_mrg);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);

    const loc_ins = [_]qs.Tensor{ scores, params_arr };
    const loc_outs = [_]qs.Tensor{loc_v1.view};
    const loc_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "TGS", .value = .{ .int = 512 } },
        .{ .name = "K", .value = .{ .int = 512 } },
        .{ .name = "DIGITS", .value = .{ .int = 8 } },
    };
    var v1_loc = try compileV1(allocator, ctx, "tnx_qsa_select_split_local", &.{ "scores", "params" }, &.{"ids"}, src_loc, hdr_v1, &loc_ins, &loc_outs, &loc_targs);
    defer v1_loc.deinit(allocator);

    const mrg_ins = [_]qs.Tensor{ scores, loc_v1.view };
    const mrg_outs = [_]qs.Tensor{mrg_v1.view};
    const mrg_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "TGS", .value = .{ .int = 1024 } },
        .{ .name = "K", .value = .{ .int = 512 } },
        .{ .name = "DIGITS", .value = .{ .int = 8 } },
    };
    var v1_mrg = try compileV1(allocator, ctx, "tnx_qsa_select_split_merge", &.{ "scores", "local_ids" }, &.{"ids"}, src_mrg, hdr_v1, &mrg_ins, &mrg_outs, &mrg_targs);
    defer v1_mrg.deinit(allocator);

    const loc_grid = [3]u32{ 512 * n_groups, seq_len, 1 };
    const loc_tg = [3]u32{ 512, 1, 1 };
    const mrg_grid = [3]u32{ 1024, seq_len, 1 };
    const mrg_tg = [3]u32{ 1024, 1, 1 };
    try dispatchV1Once(ctx, &v1_loc, &loc_ins, &loc_outs, loc_grid, loc_tg);
    try dispatchV1Once(ctx, &v1_mrg, &mrg_ins, &mrg_outs, mrg_grid, mrg_tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(loc_v1, loc_v2, "qsa3.local_ids"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(mrg_v1, mrg_v2, "qsa4.ids"));

    if (!do_abba) return null;
    const loc_v1d: V1DispatchCtx = .{ .v1 = &v1_loc, .ins = &loc_ins, .outs = &loc_outs, .grid = loc_grid, .tg = loc_tg };
    const mrg_v1d: V1DispatchCtx = .{ .v1 = &v1_mrg, .ins = &mrg_ins, .outs = &mrg_outs, .grid = mrg_grid, .tg = mrg_tg };
    const t_loc = try timePairedAbba(ctx, loc_v1d, v1DispatchCb, loc_spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.SelectSplitLocalSpec) !void {
            _ = try qsa.legacy_qsa.encodeSelectSplitLocal(c.dev, &c.pipelines, e, s);
        }
    }.f);
    const t_mrg = try timePairedAbba(ctx, mrg_v1d, v1DispatchCb, mrg_spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.SelectSplitMergeSpec) !void {
            _ = try qsa.legacy_qsa.encodeSelectSplitMerge(c.dev, &c.pipelines, e, s);
        }
    }.f);
    return .{ .local = t_loc, .merge = t_mrg };
}

fn runQsaDenseCausalNaxI8Paired(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    q_len: u32,
    k_len: u32,
    offset: i32,
    strided_vm_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hk: u32 = 2;
    const hq: u32 = 16;
    const hd: u32 = 256;
    const scale: f32 = 1.0 / 16.0;

    const q_q = try allocInputTensor(arena, &.{ 1, hq, @intCast(q_len), hd }, .int8, strided_vm_offset);
    const q_s = try allocInputTensor(arena, &.{@intCast(hq * q_len)}, .float32, strided_vm_offset);
    const k_q = try allocInputTensor(arena, &.{ 1, hk, @intCast(k_len), hd }, .int8, strided_vm_offset);
    const k_s = try allocInputTensor(arena, &.{@intCast(hk * k_len)}, .float32, strided_vm_offset);
    const v_q = try allocInputTensor(arena, &.{ 1, hk, @intCast(k_len), hd }, .int8, strided_vm_offset);
    fillI8(q_q, rnd);
    fillF32(q_s, rnd, 0.01, 0.15);
    fillI8(k_q, rnd);
    fillF32(k_s, rnd, 0.01, 0.15);
    fillI8(v_q, rnd);

    var vm: qs.Tensor = undefined;
    if (!strided_vm_offset) {
        vm = try arena.allocTensor(&.{ 1, hk, hd }, .float32);
        fillF32(vm, rnd, 0.01, 0.25);
    } else {
        const vm_full = try allocInputTensor(arena, &.{ 1, hk, 544 }, .float32, true);
        fillF32(vm_full, rnd, 0.01, 0.25);
        vm = vm_full;
        vm.shape[2] = hd;
        vm.strides[1] = 544;
        vm.strides[2] = 2; // non-unit vm inner stride + non-zero head padding + non-zero byteOffset
    }

    const out_v1 = try allocGuardedMaybeOffset(arena, &.{ 1, hq, @intCast(q_len), hd }, .bfloat16, false, strided_vm_offset);
    const out_v2 = try allocGuardedMaybeOffset(arena, &.{ 1, hq, @intCast(q_len), hd }, .bfloat16, true, strided_vm_offset);

    const spec: qsa.legacy_qsa.DenseCausalNaxI8PairedSpec = .{
        .q_q = q_q,
        .q_s = q_s,
        .k_q = k_q,
        .k_s = k_s,
        .v_q = v_q,
        .vm = vm,
        .out = out_v2.view,
        .offset = offset,
        .scale = scale,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeDenseCausalNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ offset, @intCast(k_len), @bitCast(scale), 0, 0, 0, 0, 0 });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 27\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_NAX\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);
    const ins = [_]qs.Tensor{ q_q, q_s, k_q, k_s, v_q, vm, params_arr };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GQA", .value = .{ .int = 8 } },
        .{ .name = "K27_MODE", .value = .{ .int = 0 } },
        .{ .name = "XCHG_I16", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_qsa_dense_causal_nax_i8_paired", &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "params" }, &.{"out"}, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const n_pairs = (q_len + 1) / 2;
    const grid = [3]u32{ n_pairs * 64, hk, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "qsa27.out"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.DenseCausalNaxI8PairedSpec) !void {
            _ = try qsa.legacy_qsa.encodeDenseCausalNaxI8Paired(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

// ============================================================================
// SECTION 3: MOE 6 LEGACY PLUGIN ROWS
// ============================================================================

fn runMoeAddSharedGate(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const k_dim: u32 = 2048;
    const routed = try allocInputTensor(arena, &.{ @intCast(m_rows), k_dim }, .float32, use_offset);
    const shared = try allocInputTensor(arena, &.{ @intCast(m_rows), k_dim }, .bfloat16, use_offset);
    const gate = try allocInputTensor(arena, &.{@intCast(m_rows)}, .bfloat16, use_offset);
    fillF32(routed, rnd, -2.0, 2.0);
    fillBf16(shared, rnd, 2.0);
    fillBf16(gate, rnd, 3.0);

    const out_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), k_dim }, .bfloat16, false, use_offset);
    const out_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(m_rows), k_dim }, .bfloat16, true, use_offset);

    const spec: nax_int8.legacy_moe.MoeAddSharedGateSpec = .{
        .routed = routed,
        .shared = shared,
        .gate = gate,
        .out = out_v2.view,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ins = [_]qs.Tensor{ routed, shared, gate };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RT_T", .value = .{ .dtype = .float32 } },
        .{ .name = "SH_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K_DIM", .value = .{ .int = 2048 } },
        .{ .name = "VEC_W", .value = .{ .int = 8 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_add_shared_gate", &.{ "ROUTED", "SHARED", "GATE" }, &.{"OUT"}, v1_hint8_moe_fused_src, "#define FUSED_MOE_MODE 14\n", &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ 256, m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "moe14.out"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeAddSharedGateSpec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runMoeGatherX(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    total_pairs: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const k_dim: u32 = 2048;
    const kg: u32 = 8;
    const xq = try allocInputTensor(arena, &.{ @intCast(m_rows), k_dim }, .int8, use_offset);
    const xs = try allocInputTensor(arena, &.{ kg, @intCast(m_rows) }, .float32, use_offset);
    const rmap = try allocInputTensor(arena, &.{@intCast(total_pairs)}, .uint32, use_offset);
    fillI8(xq, rnd);
    fillF32(xs, rnd, 0.01, 0.25);
    for (rmap.hostSlice(u32).?) |*r| r.* = rnd.uintLessThan(u32, m_rows);

    const xqs_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), k_dim }, .int8, false, use_offset);
    const xqs_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), k_dim }, .int8, true, use_offset);
    const xss_v1 = try allocGuardedMaybeOffset(arena, &.{ kg, @intCast(total_pairs) }, .float32, false, use_offset);
    const xss_v2 = try allocGuardedMaybeOffset(arena, &.{ kg, @intCast(total_pairs) }, .float32, true, use_offset);

    const spec: nax_int8.legacy_moe.MoeGatherXSpec = .{
        .xq = xq,
        .xs = xs,
        .rmap = rmap,
        .xq_s = xqs_v2.view,
        .xs_s = xss_v2.view,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeGatherX(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ins = [_]qs.Tensor{ xq, xs, rmap };
    const outs = [_]qs.Tensor{ xqs_v1.view, xss_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 2048 } },
        .{ .name = "KG", .value = .{ .int = 8 } },
        .{ .name = "M_ROWS", .value = .{ .int = @intCast(m_rows) } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_gather_x", &.{ "XQ", "XS", "RMAP" }, &.{ "XQ_S", "XS_S" }, v1_hint8_moe_fused_src, "#define FUSED_MOE_MODE 19\n", &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ ((total_pairs + 7) / 8) * 256, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xqs_v1, xqs_v2, "moe19.xq_s"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xss_v1, xss_v2, "moe19.xs_s"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeGatherXSpec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeGatherX(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runMoeSwigluQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    total_rows: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const inter: u32 = 512;
    const y1 = try allocInputTensor(arena, &.{ @intCast(total_rows), 2 * inter }, .bfloat16, use_offset);
    fillBf16(y1, rnd, 2.5);
    // Zero last row to exercise FLOOR_S = 1e-20f.
    @memset(y1.hostSlice(u16).?[(total_rows - 1) * 2 * inter ..][0 .. 2 * inter], 0);

    const aq_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_rows), inter }, .int8, false, use_offset);
    const aq_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_rows), inter }, .int8, true, use_offset);
    const as_v1 = try allocGuardedMaybeOffset(arena, &.{ 2, @intCast(total_rows) }, .float32, false, use_offset);
    const as_v2 = try allocGuardedMaybeOffset(arena, &.{ 2, @intCast(total_rows) }, .float32, true, use_offset);

    const spec: nax_int8.legacy_moe.MoeSwigluQuantSpec = .{
        .y1 = y1,
        .act_q = aq_v2.view,
        .act_s = as_v2.view,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeSwigluQuant(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "#define FUSED_MOE_MODE 3\n{s}", .{sign_lut.SIGN_LUT_HEADER});
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{y1};
    const outs = [_]qs.Tensor{ aq_v1.view, as_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "IN_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "INTER", .value = .{ .int = 512 } },
        .{ .name = "H", .value = .{ .int = 256 } },
        .{ .name = "B", .value = .{ .int = 256 } },
        .{ .name = "INVB", .value = .{ .int = 1031798784 } },
        .{ .name = "SWQ_4ROW", .value = .{ .int = 0 } },
        .{ .name = "SWQ_FAST", .value = .{ .int = 0 } },
        .{ .name = "SWQ_RPS", .value = .{ .int = 1 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_swiglu_quant", &.{"Y1"}, &.{ "ACT_Q", "ACT_S" }, v1_hint8_moe_fused_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ total_rows * 256, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(aq_v1, aq_v2, "moe3.act_q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(as_v1, as_v2, "moe3.act_s"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeSwigluQuantSpec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeSwigluQuant(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runMoeCoopStage1PreB256(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    n_tiles: u32,
    max_tiles_in: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const n_exp: u32 = 8;
    const k_dim: u32 = 2048;
    const inter: u32 = 512;
    const max_tiles = @max(max_tiles_in, n_tiles + 2);

    // Build deterministic tiles with varying counts (<=32 and 33..64).
    var total_pairs: u32 = 0;
    var tile_starts: [128]u32 = undefined;
    var tile_cnts: [128]u32 = undefined;
    var tile_exps: [128]u32 = undefined;
    for (0..n_tiles) |ti| {
        const cnt: u32 = if (ti % 3 == 0) 19 else if (ti % 3 == 1) 45 else 64;
        tile_starts[ti] = total_pairs;
        tile_cnts[ti] = cnt;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }

    const xq = try allocInputTensor(arena, &.{ @intCast(total_pairs), k_dim }, .int8, use_offset);
    const w_gu = try allocInputTensor(arena, &.{ n_exp, 2 * inter, k_dim }, .int8, use_offset);
    const xs = try allocInputTensor(arena, &.{ 8, @intCast(total_pairs) }, .float32, use_offset);
    const ws_gu = try allocInputTensor(arena, &.{ n_exp, 2 * inter, 8 }, .float32, use_offset);
    const tiles = try allocInputTensor(arena, &.{ @intCast(max_tiles), 4 }, .uint32, use_offset);
    const tcount = try allocInputTensor(arena, &.{1}, .uint32, use_offset);
    fillI8(xq, rnd);
    fillI8(w_gu, rnd);
    fillF32(xs, rnd, 0.01, 0.2);
    fillF32(ws_gu, rnd, 0.01, 0.2);
    @memset(tiles.hostSlice(u32).?, 0);
    const tsl = tiles.hostSlice(u32).?;
    for (0..n_tiles) |ti| {
        tsl[ti * 4 + 0] = tile_starts[ti];
        tsl[ti * 4 + 1] = tile_exps[ti];
        tsl[ti * 4 + 2] = tile_cnts[ti];
        tsl[ti * 4 + 3] = 0;
    }
    tcount.hostSlice(u32).?[0] = n_tiles;

    const aq_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), inter }, .int8, false, use_offset);
    const aq_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), inter }, .int8, true, use_offset);
    const as_v1 = try allocGuardedMaybeOffset(arena, &.{ 2, @intCast(total_pairs) }, .float32, false, use_offset);
    const as_v2 = try allocGuardedMaybeOffset(arena, &.{ 2, @intCast(total_pairs) }, .float32, true, use_offset);

    const spec: nax_int8.legacy_moe.MoeCoopStage1PreB256Spec = .{
        .xq = xq,
        .w_gu = w_gu,
        .xs = xs,
        .ws_gu = ws_gu,
        .tiles = tiles,
        .tcount = tcount,
        .act_q = aq_v2.view,
        .act_s = as_v2.view,
        .max_tiles = max_tiles,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeCoopStage1PreB256(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "{s}#define FUSED_MOE_MODE 20\n{s}", .{ sign_lut.SIGN_LUT_HEADER, v1_mpp_src });
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ xq, w_gu, xs, ws_gu, tiles, tcount };
    const outs = [_]qs.Tensor{ aq_v1.view, as_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 2048 } },
        .{ .name = "INTER", .value = .{ .int = 512 } },
        .{ .name = "TILE_X", .value = .{ .int = 0 } },
        .{ .name = "BM_SUB", .value = .{ .int = 32 } },
        .{ .name = "BM_IN", .value = .{ .int = 64 } },
        .{ .name = "BN_T", .value = .{ .int = 256 } },
        .{ .name = "NSG_T", .value = .{ .int = 8 } },
        .{ .name = "OT_ROWS_T", .value = .{ .int = 16 } },
        .{ .name = "SG_B_MAX", .value = .{ .int = 8 } },
        .{ .name = "EXPERT_PERSIST", .value = .{ .int = 0 } },
        .{ .name = "TILE_PAIR_T", .value = .{ .int = 1 } },
        .{ .name = "HALF_REG", .value = .{ .int = 1 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_coop_stage1_pre_b256", &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" }, &.{ "ACT_Q", "ACT_S" }, v1_hint8_moe_fused_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    // nb_inter = 2, nt = 256, sub_n = 64/32 = 2
    const grid = [3]u32{ 2 * 256, max_tiles * 2, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(aq_v1, aq_v2, "moe20.act_q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(as_v1, as_v2, "moe20.act_s"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeCoopStage1PreB256Spec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeCoopStage1PreB256(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHint4lRegdirectS1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    pair_lut_hdr: []const u8,
    m_rows: u32,
    n_tiles: u32,
    max_tiles_in: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const n_exp: u32 = 8;
    const max_tiles = @max(max_tiles_in, n_tiles + 2);

    var total_pairs: u32 = 0;
    var tile_starts: [256]u32 = undefined;
    var tile_cnts: [256]u32 = undefined;
    var tile_exps: [256]u32 = undefined;
    for (0..n_tiles) |ti| {
        const cnt: u32 = if (ti % 2 == 0) 11 else 27; // covers both <=16 and 17..32 M-steps
        tile_starts[ti] = total_pairs;
        tile_cnts[ti] = cnt;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }

    const xq = try allocInputTensor(arena, &.{ @intCast(m_rows), 2048 }, .int8, use_offset);
    const w_q = try allocInputTensor(arena, &.{ n_exp, 1024, 1024 }, .uint8, use_offset);
    const w_m = try allocInputTensor(arena, &.{ n_exp, 1024, 8 }, .uint64, use_offset);
    const xs = try allocInputTensor(arena, &.{ 8, @intCast(m_rows) }, .float32, use_offset);
    const ws = try allocInputTensor(arena, &.{ n_exp, 1024, 8 }, .float32, use_offset);
    const tiles = try allocInputTensor(arena, &.{ @intCast(max_tiles), 4 }, .uint32, use_offset);
    const tile_meta = try allocInputTensor(arena, &.{4}, .uint32, use_offset);
    const rmap = try allocInputTensor(arena, &.{@intCast(total_pairs)}, .uint32, use_offset);
    fillI8(xq, rnd);
    fillU8(w_q, rnd);
    fillU64(w_m, rnd);
    fillF32(xs, rnd, 0.01, 0.15);
    fillF32(ws, rnd, 0.01, 0.15);
    @memset(tiles.hostSlice(u32).?, 0);
    const tsl = tiles.hostSlice(u32).?;
    for (0..n_tiles) |ti| {
        tsl[ti * 4 + 0] = tile_exps[ti];
        tsl[ti * 4 + 1] = tile_starts[ti];
        tsl[ti * 4 + 2] = tile_cnts[ti];
        tsl[ti * 4 + 3] = 0;
    }
    const tm = tile_meta.hostSlice(u32).?;
    tm[0] = total_pairs;
    tm[1] = n_tiles;
    tm[2] = 0;
    tm[3] = n_tiles;
    for (rmap.hostSlice(u32).?) |*r| r.* = rnd.uintLessThan(u32, m_rows);

    const out_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), 512 }, .bfloat16, false, use_offset);
    const out_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), 512 }, .bfloat16, true, use_offset);

    const spec: nax_int8.legacy_moe.Hint4lMoeRegdirectS1Spec = .{
        .xq = xq,
        .w_q = w_q,
        .w_m = w_m,
        .xs = xs,
        .ws = ws,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .rmap = rmap,
        .act_sw = out_v2.view,
        .max_tiles = max_tiles,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 36\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n{s}", .{ v1_mpp_src, pair_lut_hdr });
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ xq, w_q, w_m, xs, ws, tiles, tile_meta, rmap };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 2048 } },
        .{ .name = "INTER", .value = .{ .int = 512 } },
        .{ .name = "TILE_BM_T", .value = .{ .int = 32 } },
        .{ .name = "BN_SG_T", .value = .{ .int = 16 } },
        .{ .name = "W_PREF_T", .value = .{ .int = 0 } },
        .{ .name = "NSG_T", .value = .{ .int = 4 } },
        .{ .name = "GRID_SWAP_T", .value = .{ .int = 1 } },
        .{ .name = "BUCKET_MODE_T", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint4l_moe_regdirect_s1_swiglu", &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TILE_META", "RMAP" }, &.{"ACT_SW"}, v1_hint4l_moe_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    // GRID_SWAP_T=1: grid_x = max_tiles * 128, grid_y = inter / (NSG * (BN_SG/2)) = 512 / 32 = 16
    const grid = [3]u32{ max_tiles * 128, 16, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "h4_36.act_sw"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.Hint4lMoeRegdirectS1Spec) !void {
            _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS1(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHint4lRegdirectS2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    pair_lut_hdr: []const u8,
    n_tiles: u32,
    max_tiles_in: u32,
    use_offset: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const n_exp: u32 = 8;
    const max_tiles = @max(max_tiles_in, n_tiles + 2);

    var total_pairs: u32 = 0;
    var tile_starts: [256]u32 = undefined;
    var tile_cnts: [256]u32 = undefined;
    var tile_exps: [256]u32 = undefined;
    for (0..n_tiles) |ti| {
        const cnt: u32 = if (ti % 2 == 0) 11 else 27;
        tile_starts[ti] = total_pairs;
        tile_cnts[ti] = cnt;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }

    const act_q = try allocInputTensor(arena, &.{ @intCast(total_pairs), 512 }, .int8, use_offset);
    const w_dn_q = try allocInputTensor(arena, &.{ n_exp, 2048, 256 }, .uint8, use_offset);
    const w_dn_m = try allocInputTensor(arena, &.{ n_exp, 2048, 2 }, .uint64, use_offset);
    const act_s = try allocInputTensor(arena, &.{ 2, @intCast(total_pairs) }, .float32, use_offset);
    const ws_dn = try allocInputTensor(arena, &.{ n_exp, 2048, 2 }, .float32, use_offset);
    const tiles = try allocInputTensor(arena, &.{ @intCast(max_tiles), 4 }, .uint32, use_offset);
    const tile_meta = try allocInputTensor(arena, &.{4}, .uint32, use_offset);
    const sorted_pair = try allocInputTensor(arena, &.{@intCast(total_pairs)}, .uint32, use_offset);
    const scores = try allocInputTensor(arena, &.{@intCast(total_pairs)}, .bfloat16, use_offset);
    fillI8(act_q, rnd);
    fillU8(w_dn_q, rnd);
    fillU64(w_dn_m, rnd);
    fillF32(act_s, rnd, 0.01, 0.15);
    fillF32(ws_dn, rnd, 0.01, 0.15);
    @memset(tiles.hostSlice(u32).?, 0);
    const tsl = tiles.hostSlice(u32).?;
    for (0..n_tiles) |ti| {
        tsl[ti * 4 + 0] = tile_exps[ti];
        tsl[ti * 4 + 1] = tile_starts[ti];
        tsl[ti * 4 + 2] = tile_cnts[ti];
        tsl[ti * 4 + 3] = 0;
    }
    const tm = tile_meta.hostSlice(u32).?;
    tm[0] = total_pairs;
    tm[1] = n_tiles;
    tm[2] = 0;
    tm[3] = n_tiles;
    for (sorted_pair.hostSlice(u32).?, 0..) |*sp, i| sp.* = @intCast((i * 7 + 3) % total_pairs);
    fillBf16(scores, rnd, 1.0);

    const out_v1 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), 2048 }, .bfloat16, false, use_offset);
    const out_v2 = try allocGuardedMaybeOffset(arena, &.{ @intCast(total_pairs), 2048 }, .bfloat16, true, use_offset);

    const spec: nax_int8.legacy_moe.Hint4lMoeRegdirectS2Spec = .{
        .act_q = act_q,
        .w_dn_q = w_dn_q,
        .w_dn_m = w_dn_m,
        .act_s = act_s,
        .ws_dn = ws_dn,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .sorted_pair = sorted_pair,
        .scores = scores,
        .y2_sorted = out_v2.view,
        .max_tiles = max_tiles,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 37\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n{s}", .{ v1_mpp_src, pair_lut_hdr });
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, tiles, tile_meta, sorted_pair, scores };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K_IN", .value = .{ .int = 512 } },
        .{ .name = "N_OUT", .value = .{ .int = 2048 } },
        .{ .name = "TILE_BM_T", .value = .{ .int = 32 } },
        .{ .name = "BN_SG_T", .value = .{ .int = 16 } },
        .{ .name = "W_PREF_T", .value = .{ .int = 0 } },
        .{ .name = "NSG_T", .value = .{ .int = 4 } },
        .{ .name = "GRID_SWAP_T", .value = .{ .int = 1 } },
        .{ .name = "BUCKET_MODE_T", .value = .{ .int = 0 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint4l_moe_regdirect_s2_sorted", &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TILE_META", "SORTED_PAIR", "SCORES" }, &.{"Y2_SORTED"}, v1_hint4l_moe_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    // GRID_SWAP_T=1: grid_x = max_tiles * 128, grid_y = 2048 / 64 = 32
    const grid = [3]u32{ max_tiles * 128, 32, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "h4_37.y2_sorted"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.Hint4lMoeRegdirectS2Spec) !void {
            _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS2(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

// ============================================================================
// SECTION 4: TESTS (PARITY + MUTANTS + 29-ROW ABBA SPEED GATE)
// ============================================================================

test "gpu-pkg-d-parity: HC 17 legacy plugin rows 0-ULP vs verbatim v1 hc.metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(384 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD100_0001);
    const rnd = prng.random();

    // L280/L281/L282 (+ base): all 5 TSV shapes M in {28, 40, 64, 256, 512} + offset views
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 28, false, false, false, false);
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, false, true, false, false);
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 256, true, false, false, false);
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 40, true, true, true, false); // offset view
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 512, true, true, false, false);

    // L268 (BM=64, SK=16: M=40, 64), L269 (BM=64, SK=8: M=256, 512), L307 (BM=32, SK=16: M=28, 32) + offset
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 40, 64, 16, false, false);
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 64, 64, 16, true, false); // offset view
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 256, 64, 8, false, false);
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 512, 64, 8, false, false);
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 28, 32, 16, true, false); // offset view
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 32, 32, 16, false, false);

    // L283 (no inj) & L245 (with inj): all TSV shapes (SK=16 M=28,40,64; SK=8 M=256,512) + SK=4, 6 + offset
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 28, 16, false, false, false);
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 40, 16, true, true, false); // offset view
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 64, 16, false, true, false); // offset view
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 256, 8, true, false, false);
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 512, 8, false, false, false);
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 17, 4, true, false, false);
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 17, 6, false, false, false);

    // L749 (BM=1: M=49), L346 (BM=2: M=32), L196 (write BM=1: M=49), L144 (write BM=2: M=32) + offset
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 1, 1, false, false, false);
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 49, 1, false, false, false);
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 32, 2, false, true, false); // offset view
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 49, 1, true, true, false); // offset view
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 32, 2, true, false, false);

    // L225 (BM=1: M=9,10,11), L205 (BM=4: M=12), L61 (inj BM=1: M=9,10,11,49), L44 (inj BM=4: M=12,32) + offset
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 9, 1, false, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 10, 1, false, true, false); // offset view
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 11, 1, false, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 12, 4, false, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 9, 1, true, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 49, 1, true, true, false); // offset view
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 12, 4, true, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 32, 4, true, true, false); // offset view

    // L270 (Rule-7 0-ULP proof vs existing encodeHcUpMixPrefillFromH): TSV M=256, 512 + partial M=100 + offset
    _ = try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 100, true, false); // partial + offset
    _ = try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 256, false, false);
    _ = try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 512, false, false);

    std.debug.print("[PKG-D-PARITY] HC 17/17 legacy plugin rows (all TSV shapes + offset views) 0-ULP PASS\n", .{});
}

test "gpu-pkg-d-parity: QSA 6 legacy plugin rows 0-ULP vs verbatim v1 qsa.metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(384 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD200_0002);
    const rnd = prng.random();

    // L222: all 3 TSV shapes S=49 (joined strided + strided qw/kw + offset), S=64 (separate + offset), S=1279 (joined strided)
    _ = try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 49, true, true, true, false);
    _ = try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 64, false, false, true, false);
    _ = try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 1279, true, false, false, false);

    // L353: TSV shape qL=3 kL=2504 (contig), strided KV-cache slice + offset, and non-vec16 fallback (s3=2)
    _ = try runQsaSmallSParts(allocator, &ctx, &arena, rnd, 3, 2504, 64, .contig, false);
    _ = try runQsaSmallSParts(allocator, &ctx, &arena, rnd, 11, 192, 64, .strided_offset, false);
    _ = try runQsaSmallSParts(allocator, &ctx, &arena, rnd, 5, 128, 32, .non_vec16, false);

    // L275: TSV shape qL=1 p0=2048 NS=65, tree nb_blk_limit=0/8, linear, strided KV-cache + offset, and non-vec16 fallback
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 1, 2048, 512, 65, true, 0, .contig, false);
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 256, 64, 65, true, 8, .strided_offset, false);
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 256, 64, 65, true, 0, .non_vec16, false);
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 256, 64, 65, false, 0, .strided_offset, false);

    // L351 + L352: exact TSV shapes seq_len=1 and seq_len=12 (nb=24576, n_groups=16), ties/-inf/NaN, nvalid<=512, + offset
    _ = try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 1, 24576, 16, 90000, false, false);
    _ = try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 12, 24576, 16, 90000, true, false);
    _ = try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 2, 1024, 2, 200, true, false);

    // L760: exact TSV shape qL=64 kL=64 offset=0 (contig) + odd qL=17 kL=48 offset=31 (strided vm s2=2 + offset)
    _ = try runQsaDenseCausalNaxI8Paired(allocator, &ctx, &arena, rnd, 64, 64, 0, false, false);
    _ = try runQsaDenseCausalNaxI8Paired(allocator, &ctx, &arena, rnd, 17, 48, 31, true, false);

    std.debug.print("[PKG-D-PARITY] QSA 6/6 legacy plugin rows (all TSV shapes + strided/non-vec16/offset) 0-ULP PASS\n", .{});
}

test "gpu-pkg-d-parity: MoE 6 legacy plugin rows 0-ULP vs verbatim v1 moe metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(384 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD300_0003);
    const rnd = prng.random();
    const pair_lut_hdr = try buildH4lPairLutHeader(allocator);
    defer allocator.free(pair_lut_hdr);

    // L366: add_shared_gate (exact TSV M=8 + M=1 + M=17 offset)
    _ = try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 1, false, false);
    _ = try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 8, false, false);
    _ = try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 17, true, false);

    // L368: gather_x (exact TSV M=8 P=64 + M=9 P=72 offset)
    _ = try runMoeGatherX(allocator, &ctx, &arena, rnd, 8, 64, false, false);
    _ = try runMoeGatherX(allocator, &ctx, &arena, rnd, 9, 72, true, false);

    // L370: swiglu_quant (exact TSV R=64 + R=33 offset with all-zero FLOOR_S row)
    _ = try runMoeSwigluQuant(allocator, &ctx, &arena, rnd, 64, false, false);
    _ = try runMoeSwigluQuant(allocator, &ctx, &arena, rnd, 33, true, false);

    // L367: coop_stage1_pre_b256 (exact TSV max_tiles=65 grid_y=130 + offset)
    _ = try runMoeCoopStage1PreB256(allocator, &ctx, &arena, rnd, 6, 65, false, false);
    _ = try runMoeCoopStage1PreB256(allocator, &ctx, &arena, rnd, 4, 65, true, false);

    // L277: hint4l regdirect S1 (TSV M=28/64/512, max_tiles=231/272/384 + offset; cnt<=16 & 17..32)
    _ = try runHint4lRegdirectS1(allocator, &ctx, &arena, rnd, pair_lut_hdr, 28, 6, 231, false, false);
    _ = try runHint4lRegdirectS1(allocator, &ctx, &arena, rnd, pair_lut_hdr, 64, 6, 272, true, false);
    _ = try runHint4lRegdirectS1(allocator, &ctx, &arena, rnd, pair_lut_hdr, 512, 8, 384, false, false);

    // L278: hint4l regdirect S2 (TSV max_tiles=231/272/320 + large pair counts + offset)
    _ = try runHint4lRegdirectS2(allocator, &ctx, &arena, rnd, pair_lut_hdr, 12, 231, false, false);
    _ = try runHint4lRegdirectS2(allocator, &ctx, &arena, rnd, pair_lut_hdr, 28, 272, true, false);
    _ = try runHint4lRegdirectS2(allocator, &ctx, &arena, rnd, pair_lut_hdr, 64, 320, false, false);

    std.debug.print("[PKG-D-PARITY] MoE 6/6 legacy plugin rows (all TSV shapes + offset views) 0-ULP PASS\n", .{});
}

test "gpu-pkg-d-parity: compiled GPU mutants across HC, QSA, and MoE" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD400_0004);
    const rnd = prng.random();

    // 1. HC HcSmallMNormQuantCore mutants (core math, dropped last row, swapped output slots)
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const h_in = try arena.allocTensor(&.{ m_rows, 4, 2048 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        fillBf16(h_in, rnd, 1.5);
        fillBf16(norm_w, rnd, 1.2);

        const inv_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4 }, .float32, false);
        const xq_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 8192 }, .int8, false);
        const xs_ref = try harness.allocGuardedTensor(&arena, &.{ 32, m_rows }, .float32, false);
        const inv_mut = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4 }, .float32, true);
        const xq_mut = try harness.allocGuardedTensor(&arena, &.{ m_rows, 8192 }, .int8, true);
        const xs_mut = try harness.allocGuardedTensor(&arena, &.{ 32, m_rows }, .float32, true);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcSmallMNormQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = h_in,
                .norm_w = norm_w,
                .inv_rms = inv_ref.view,
                .xq = xq_ref.view,
                .xs = xs_ref.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const HcMutCtx = struct {
            h_in: qs.Tensor,
            norm_w: qs.Tensor,
            inv_rms: qs.Tensor,
            xq: qs.Tensor,
            xs: qs.Tensor,
            m_rows: u32,
        };
        const root = hc.graphs.graph_hc_smallm_norm_quant_bf16.single;
        const dispatchHc = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: HcMutCtx) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.SmallMNormQuantArg).init(.{
                    .h_in = mc.h_in.facts(),
                    .norm_w = mc.norm_w.facts(),
                    .inj_w = null,
                    .prev_out = null,
                    .prev_inj = null,
                    .h_next = null,
                    .inv_rms = mc.inv_rms.facts(),
                    .xq = mc.xq.facts(),
                    .xs = mc.xs.facts(),
                    .inj_part = null,
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.SMALLM_NORM_QUANT_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(mc.h_in, comptime hc.common.bufSlot(root, "h_in"));
                try enc.setTensorReadOnly(mc.norm_w, comptime hc.common.bufSlot(root, "norm_w"));
                try enc.setTensor(mc.inv_rms, comptime hc.common.bufSlot(root, "inv_rms"));
                try enc.setTensor(mc.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensor(mc.xs, comptime hc.common.bufSlot(root, "xs"));
                const prm: hc.graphs.HcSmallMNormQuantParams = .{ .m_rows = mc.m_rows };
                try enc.setValue(hc.graphs.HcSmallMNormQuantParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 4, mc.m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const outputs = [_]harness.OutputPair{
            .{ .name = "inv_rms", .v1 = inv_ref, .v2 = inv_mut },
            .{ .name = "xq", .v1 = xq_ref, .v2 = xq_mut },
            .{ .name = "xs", .v1 = xs_ref, .v2 = xs_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "hc21_sign_flip", .site_class = .sign_or_scale, .needle = "const float inv_rms = metal::fast::rsqrt(metal::fma(total_sq, 1.0f / float(HIDDEN), eps));", .replacement = "const float inv_rms = metal::fast::rsqrt(metal::fma(total_sq, 0.5f / float(HIDDEN), eps));" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 2, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "hc21_last_row_wrap", .site_class = .bounds, .needle = "const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);", .replacement = "const size_t stream_off = (size_t((m_idx + 1 == m_rows) ? 0 : m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            HcMutCtx,
            allocator,
            &ctx,
            "hc_smallm_norm_quant",
            fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_bf16_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{ .h_in = h_in, .norm_w = norm_w, .inv_rms = inv_mut.view, .xq = xq_mut.view, .xs = xs_mut.view, .m_rows = m_rows },
            dispatchHc,
        );
    }

    // 2. QSA QsaAttnPrefillQkvPrepBf16Core mutants (core math + dropped last row)
    {
        try arena.reset();
        const seq_len: u32 = 8;
        const q_proj = try arena.allocTensor(&.{ 1, seq_len, 8192 }, .bfloat16);
        const k_proj = try arena.allocTensor(&.{ 1, seq_len, 512 }, .bfloat16);
        const v_proj = try arena.allocTensor(&.{ 1, seq_len, 512 }, .bfloat16);
        const qw = try arena.allocTensor(&.{256}, .bfloat16);
        const kw = try arena.allocTensor(&.{256}, .bfloat16);
        fillBf16(q_proj, rnd, 1.5);
        fillBf16(k_proj, rnd, 1.5);
        fillBf16(v_proj, rnd, 1.5);
        fillBf16(qw, rnd, 1.2);
        fillBf16(kw, rnd, 1.2);

        const oq_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 16, seq_len, 256 }, .bfloat16, false);
        const ok_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, false);
        const ov_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, false);
        const oq_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 16, seq_len, 256 }, .bfloat16, true);
        const ok_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, true);
        const ov_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, true);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .qw = qw,
                .kw = kw,
                .oq = oq_ref.view,
                .ok = ok_ref.view,
                .ov = ov_ref.view,
                .offset = 17,
                .rope_dim = 64,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const QsaMutCtx = struct {
            q_proj: qs.Tensor,
            k_proj: qs.Tensor,
            v_proj: qs.Tensor,
            qw: qs.Tensor,
            kw: qs.Tensor,
            oq: qs.Tensor,
            ok: qs.Tensor,
            ov: qs.Tensor,
            seq_len: u32,
        };
        const root = qsa.legacy_qsa_graphs.graph_qsa_attn_prefill_qkv_prep_bf16.single;
        const dispatchQsa = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: QsaMutCtx) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.QkvPrepArg).init(.{
                    .q_proj = mc.q_proj.facts(),
                    .k_proj = mc.k_proj.facts(),
                    .v_proj = mc.v_proj.facts(),
                    .qw = mc.qw.facts(),
                    .kw = mc.kw.facts(),
                    .oq = mc.oq.facts(),
                    .ok = mc.ok.facts(),
                    .ov = mc.ov.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.QKV_PREP_BF16_CONTRACT, .metal, &facts, .{
                    .rope_dim = 64,
                    .rope_theta = 10_000_000.0,
                    .eps = 1e-6,
                })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(mc.q_proj, comptime hc.common.bufSlot(root, "q_proj"));
                try enc.setTensorReadOnly(mc.k_proj, comptime hc.common.bufSlot(root, "k_proj"));
                try enc.setTensorReadOnly(mc.v_proj, comptime hc.common.bufSlot(root, "v_proj"));
                try enc.setTensorReadOnly(mc.qw, comptime hc.common.bufSlot(root, "qw"));
                try enc.setTensorReadOnly(mc.kw, comptime hc.common.bufSlot(root, "kw"));
                try enc.setTensor(mc.oq, comptime hc.common.bufSlot(root, "oq"));
                try enc.setTensor(mc.ok, comptime hc.common.bufSlot(root, "ok"));
                try enc.setTensor(mc.ov, comptime hc.common.bufSlot(root, "ov"));
                const prm: qsa.legacy_qsa_graphs.AttnPrefillQkvPrepBf16Params = .{
                    .seq_len = mc.seq_len,
                    .offset = 17,
                    .rope_dim = 64,
                    .rope_theta = 10_000_000.0,
                    .eps = 1e-6,
                    .hq = 16,
                    .hk = 2,
                    .q_s1 = 8192,
                    .q_s2 = 1,
                    .k_s1 = 512,
                    .k_s2 = 1,
                    .v_s1 = 512,
                    .v_s2 = 1,
                    .qw_s0 = 1,
                    .kw_s0 = 1,
                };
                try enc.setValue(qsa.legacy_qsa_graphs.AttnPrefillQkvPrepBf16Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 20 * mc.seq_len, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const outputs = [_]harness.OutputPair{
            .{ .name = "oq", .v1 = oq_ref, .v2 = oq_mut },
            .{ .name = "ok", .v1 = ok_ref, .v2 = ok_mut },
            .{ .name = "ov", .v1 = ov_ref, .v2 = ov_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "qsa26_rope_sign", .site_class = .sign_or_scale, .needle = "r = bfloat(float(nrm[j]) * cs - float(nrm[j + half_rd]) * sn);", .replacement = "r = bfloat(float(nrm[j]) * cs + float(nrm[j + half_rd]) * sn);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "qsa26_v_last_row_wrap", .site_class = .bounds, .needle = "const device bfloat* src = LoaderT::v_src(b, t, head, v_s1, v_s2);", .replacement = "const device bfloat* src = LoaderT::v_src(b, (t + 1u == S) ? 0u : t, head, v_s1, v_s2);" },
                .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            QsaMutCtx,
            allocator,
            &ctx,
            "qsa_attn_prefill_qkv_prep_bf16",
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn,
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{ .q_proj = q_proj, .k_proj = k_proj, .v_proj = v_proj, .qw = qw, .kw = kw, .oq = oq_mut.view, .ok = ok_mut.view, .ov = ov_mut.view, .seq_len = seq_len },
            dispatchQsa,
        );
    }

    // 3. MoE MoeAddSharedGateCore mutants (sigmoid sign + dropped last row + swapped input slots)
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const routed = try arena.allocTensor(&.{ m_rows, 2048 }, .float32);
        const shared = try arena.allocTensor(&.{ m_rows, 2048 }, .bfloat16);
        const gate = try arena.allocTensor(&.{m_rows}, .bfloat16);
        fillF32(routed, rnd, -2.0, 2.0);
        fillBf16(shared, rnd, 2.0);
        fillBf16(gate, rnd, 3.0);

        const out_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, false);
        const out_mut = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(ctx.dev, &ctx.pipelines, &enc, .{ .routed = routed, .shared = shared, .gate = gate, .out = out_ref.view });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const MoeMutCtx = struct {
            routed: qs.Tensor,
            shared: qs.Tensor,
            gate: qs.Tensor,
            out: qs.Tensor,
            m_rows: u32,
        };
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_moe_add_shared_gate_bf16.single;
        const dispatchMoe = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MoeMutCtx) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.AddSharedArg).init(.{
                    .routed = mc.routed.facts(),
                    .shared = mc.shared.facts(),
                    .gate = mc.gate.facts(),
                    .out = mc.out.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.ADD_SHARED_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(mc.routed, comptime hc.common.bufSlot(root, "routed"));
                try enc.setTensorReadOnly(mc.shared, comptime hc.common.bufSlot(root, "shared"));
                try enc.setTensorReadOnly(mc.gate, comptime hc.common.bufSlot(root, "gate"));
                try enc.setTensor(mc.out, comptime hc.common.bufSlot(root, "out"));
                const prm: nax_int8.legacy_moe_graphs.MoeAddSharedGateParams = .{ .m_rows = mc.m_rows, .k_dim = 2048 };
                try enc.setValue(nax_int8.legacy_moe_graphs.MoeAddSharedGateParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 1, mc.m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const outputs = [_]harness.OutputPair{
            .{ .name = "out", .v1 = out_ref, .v2 = out_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "moe14_sigmoid_sign", .site_class = .sign_or_scale, .needle = "? (1.0f / (1.0f + metal::exp(-LoaderT::load_gate(b, row))))", .replacement = "? (1.0f / (1.0f + metal::exp(LoaderT::load_gate(b, row))))" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "moe14_last_row_wrap", .site_class = .bounds, .needle = "LoaderT::load_vec8(b, base, r0, r1, s0, s1);", .replacement = "LoaderT::load_vec8(b, (row + 1u == p.qs__op_m_rows) ? (size_t(c_idx) * 8ul) : base, r0, r1, s0, s1);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            MoeMutCtx,
            allocator,
            &ctx,
            "moe_add_shared_gate",
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{ .routed = routed, .shared = shared, .gate = gate, .out = out_mut.view, .m_rows = m_rows },
            dispatchMoe,
        );

        // Swapped buffer-slot mutant: bind `shared` to `gate` slot and verify parity catches it.
        const out_swap = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, true);
        {
            const facts = qs.op_contract.Facts(nax_int8.legacy_moe.AddSharedArg).init(.{
                .routed = routed.facts(),
                .shared = shared.facts(),
                .gate = gate.facts(),
                .out = out_swap.view.facts(),
            });
            const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.ADD_SHARED_CONTRACT, .metal, &facts, {})).ticket();
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
                .math_mode = .mlx_safe,
            });
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(routed, comptime hc.common.bufSlot(root, "routed"));
            try enc.setTensorReadOnly(gate, comptime hc.common.bufSlot(root, "shared")); // swapped!
            try enc.setTensorReadOnly(shared, comptime hc.common.bufSlot(root, "gate")); // swapped!
            try enc.setTensor(out_swap.view, comptime hc.common.bufSlot(root, "out"));
            const prm: nax_int8.legacy_moe_graphs.MoeAddSharedGateParams = .{ .m_rows = m_rows, .k_dim = 2048 };
            try enc.setValue(nax_int8.legacy_moe_graphs.MoeAddSharedGateParams, &prm, comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ 1, m_rows, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const swap_diffs = try harness.assertGuardedEqualAndUntouched(out_ref, out_swap, "moe14.swapped_slot");
        try std.testing.expect(swap_diffs > 0);
    }

    std.debug.print("[PKG-D-MUTANTS] All 7 core-math/slot GPU mutants KILLED PASS\n", .{});
}

test "gpu-pkg-d-parity: per-core swapped-slot and dropped-last-row/col mutants across all 18 cores" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD418_0018);
    const rnd = prng.random();

    // ── Core 1/18: HcSmallMNormQuantCore (swap h_in<->norm_w, drop last row, drop last 8 cols) ──
    {
        try arena.reset();
        const m_rows: u32 = 4;
        const h_in = try arena.allocTensor(&.{ m_rows, 4, 2048 }, .bfloat16);
        const norm_w = try allocPaddedTensor(&arena, &.{ 4, 2048 }, .bfloat16, @as(usize, m_rows) * 4 * 2048 * 2);
        fillBf16(h_in, rnd, 1.5);
        fillBf16(norm_w, rnd, 1.2);
        const inv_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4 }, .float32, false);
        const xq_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 8192 }, .int8, false);
        const xs_ref = try harness.allocGuardedTensor(&arena, &.{ 32, m_rows }, .float32, false);
        const inv_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4 }, .float32, true);
        const xq_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 8192 }, .int8, true);
        const xs_m = try harness.allocGuardedTensor(&arena, &.{ 32, m_rows }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcSmallMNormQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = h_in,
                .norm_w = norm_w,
                .inv_rms = inv_ref.view,
                .xq = xq_ref.view,
                .xs = xs_ref.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = hc.graphs.graph_hc_smallm_norm_quant_bf16.single;
        const Ctx1 = struct { h_in: qs.Tensor, norm_w: qs.Tensor, inv: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx1) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.SmallMNormQuantArg).init(.{
                    .h_in = x.h_in.facts(),
                    .norm_w = x.norm_w.facts(),
                    .inj_w = null,
                    .prev_out = null,
                    .prev_inj = null,
                    .h_next = null,
                    .inv_rms = x.inv.facts(),
                    .xq = x.xq.facts(),
                    .xs = x.xs.facts(),
                    .inj_part = null,
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.SMALLM_NORM_QUANT_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.norm_w else x.h_in, comptime hc.common.bufSlot(root, "h_in"));
                try enc.setTensorReadOnly(if (x.swap) x.h_in else x.norm_w, comptime hc.common.bufSlot(root, "norm_w"));
                try enc.setTensor(x.inv, comptime hc.common.bufSlot(root, "inv_rms"));
                try enc.setTensor(x.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensor(x.xs, comptime hc.common.bufSlot(root, "xs"));
                const prm: hc.graphs.HcSmallMNormQuantParams = .{ .m_rows = m_rows };
                try enc.setValue(hc.graphs.HcSmallMNormQuantParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 4, m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_norm_quant_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .h_in = h_in, .norm_w = norm_w, .inv = inv_m.view, .xq = xq_m.view, .xs = xs_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(xq_ref, xq_m, "c01.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx1,
            allocator,
            &ctx,
            "c01_drop_last_row",
            fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_bf16_metal_msl,
            .mlx_safe,
            "if (s_idx >= HC || m_idx >= m_rows) return;",
            "if (s_idx >= HC || m_idx + 1 >= m_rows) return;",
            xq_ref,
            xq_m,
            8192,
            .{ .h_in = h_in, .norm_w = norm_w, .inv = inv_m.view, .xq = xq_m.view, .xs = xs_m.view, .swap = false },
            disp,
        );
        // Point 1 explicit unwritten-last-columns proof
        try assertDroppedWriteCaught(
            Ctx1,
            allocator,
            &ctx,
            "c01_drop_last_cols",
            fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_bf16_metal_msl,
            .mlx_safe,
            "Store::storeXq(b, stream_off + k_loc, uint2(as_type<uint>(q0), as_type<uint>(q1)));",
            "if (k_loc + 8u < size_t(HIDDEN)) Store::storeXq(b, stream_off + k_loc, uint2(as_type<uint>(q0), as_type<uint>(q1)));",
            xq_ref,
            xq_m,
            128,
            .{ .h_in = h_in, .norm_w = norm_w, .inv = inv_m.view, .xq = xq_m.view, .xs = xs_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 2/18: HcSmallMDownSplitKCore (swap xq<->down_q, drop last M-tile) ──
    {
        try arena.reset();
        const m_rows: u32 = 64;
        const sk: u32 = 8;
        const xq = try allocPaddedTensor(&arena, &.{ m_rows, 8192 }, .int8, 256 * 8192);
        const xs = try arena.allocTensor(&.{ 32, m_rows }, .float32);
        const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
        const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
        fillI8(xq, rnd);
        fillF32(xs, rnd, 0.01, 0.25);
        fillI8(down_q, rnd);
        fillF32(down_s, rnd, 0.01, 0.25);
        const dp_ref = try harness.allocGuardedTensor(&arena, &.{ sk, m_rows, 256 }, .float16, false);
        const dp_m = try harness.allocGuardedTensor(&arena, &.{ sk, m_rows, 256 }, .float16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcSmallMDownSplitKF16(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq,
                .xs = xs,
                .down_q = down_q,
                .down_s = down_s,
                .down_part = dp_ref.view,
                .bm = 32,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = hc.graphs.graph_hc_smallm_down_splitk_f16_bm32.single;
        const Ctx2 = struct { xq: qs.Tensor, xs: qs.Tensor, dq: qs.Tensor, ds: qs.Tensor, dp: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx2) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.SmallMDownArg).init(.{
                    .xq = x.xq.facts(),
                    .xs = x.xs.facts(),
                    .down_q = x.dq.facts(),
                    .down_s = x.ds.facts(),
                    .down_part = x.dp.facts(),
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.SMALLM_DOWN_SPLITK_F16_CONTRACT, .metal, &facts, 32)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.dq else x.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensorReadOnly(x.xs, comptime hc.common.bufSlot(root, "xs"));
                try enc.setTensorReadOnly(if (x.swap) x.xq else x.dq, comptime hc.common.bufSlot(root, "down_q"));
                try enc.setTensorReadOnly(x.ds, comptime hc.common.bufSlot(root, "down_s"));
                try enc.setTensor(x.dp, comptime hc.common.bufSlot(root, "down_part"));
                const prm: hc.graphs.HcSmallMDownSplitKParams = .{ .m_rows = m_rows, .split_k = sk };
                try enc.setValue(hc.graphs.HcSmallMDownSplitKParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 8, 2, sk }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_fn,
            .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .xq = xq, .xs = xs, .dq = down_q, .ds = down_s, .dp = dp_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(dp_ref, dp_m, "c02.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx2,
            allocator,
            &ctx,
            "c02_drop_last_row",
            fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_msl,
            .mlx_safe,
            "if (m_live <= 0 || n0 >= N_DOWN || sk_idx >= split_k) return;",
            "if (m_live <= 0 || m0 + BM >= m_rows || n0 >= N_DOWN || sk_idx >= split_k) return;",
            dp_ref,
            dp_m,
            sk * 32 * 256,
            .{ .xq = xq, .xs = xs, .dq = down_q, .ds = down_s, .dp = dp_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 3/18: HcSmallMSiluQuantRfCore (swap down_part<->inj_part, drop last row) ──
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const sk: u32 = 4;
        const dp = try arena.allocTensor(&.{ sk, m_rows, 256 }, .float16);
        const ip = try allocPaddedTensor(&arena, &.{ 4, m_rows, 4 }, .float32, @as(usize, sk) * m_rows * 256 * 2);
        fillF16(dp, rnd, 0.5);
        fillF32(ip, rnd, -1.5, 1.5);
        const aq_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 256 }, .int8, false);
        const as_ref = try harness.allocGuardedTensor(&arena, &.{m_rows}, .float32, false);
        const inj_ref = try harness.allocGuardedTensor(&arena, &.{ 1, m_rows, 4, 1 }, .bfloat16, false);
        const aq_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 256 }, .int8, true);
        const as_m = try harness.allocGuardedTensor(&arena, &.{m_rows}, .float32, true);
        const inj_m = try harness.allocGuardedTensor(&arena, &.{ 1, m_rows, 4, 1 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(ctx.dev, &ctx.pipelines, &enc, .{
                .down_part = dp,
                .inj_part = ip,
                .act_q = aq_ref.view,
                .act_s = as_ref.view,
                .inj = inj_ref.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = hc.graphs.graph_hc_smallm_silu_quant_rf_inj_f16.single;
        const Ctx3 = struct { dp: qs.Tensor, ip: qs.Tensor, aq: qs.Tensor, as: qs.Tensor, inj: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx3) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.SmallMSiluArg).init(.{
                    .down_part = x.dp.facts(),
                    .inj_part = x.ip.facts(),
                    .act_q = x.aq.facts(),
                    .act_s = x.as.facts(),
                    .inj = x.inj.facts(),
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.SMALLM_SILU_QUANT_RF_F16_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.ip else x.dp, comptime hc.common.bufSlot(root, "down_part"));
                try enc.setTensorReadOnly(if (x.swap) x.dp else x.ip, comptime hc.common.bufSlot(root, "inj_part"));
                try enc.setTensor(x.aq, comptime hc.common.bufSlot(root, "act_q"));
                try enc.setTensor(x.as, comptime hc.common.bufSlot(root, "act_s"));
                try enc.setTensor(x.inj, comptime hc.common.bufSlot(root, "inj"));
                const prm: hc.graphs.HcSmallMSiluQuantRfParams = .{ .m_rows = m_rows, .sk_cnt = sk };
                try enc.setValue(hc.graphs.HcSmallMSiluQuantRfParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ m_rows, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .dp = dp, .ip = ip, .aq = aq_m.view, .as = as_m.view, .inj = inj_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(aq_ref, aq_m, "c03.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx3,
            allocator,
            &ctx,
            "c03_drop_last_row",
            fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_fn,
            fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_msl,
            .mlx_safe,
            "if (m_idx >= m_rows) return;",
            "if (m_idx + 1 >= m_rows) return;",
            aq_ref,
            aq_m,
            256,
            .{ .dp = dp, .ip = ip, .aq = aq_m.view, .as = as_m.view, .inj = inj_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 4/18: HcNormRotDownCore (swap h_in<->norm_w, drop last row) ──
    {
        try arena.reset();
        const m_rows: u32 = 4;
        const h_in = try arena.allocTensor(&.{ m_rows, 4, 2048 }, .bfloat16);
        const norm_w = try allocPaddedTensor(&arena, &.{ 4, 2048 }, .bfloat16, @as(usize, m_rows) * 4 * 2048 * 2);
        const dq = try arena.allocTensor(&.{ 256, 8192 }, .int8);
        const ds = try arena.allocTensor(&.{ 32, 256 }, .float32);
        const iw = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        fillBf16(h_in, rnd, 1.5);
        fillBf16(norm_w, rnd, 1.2);
        fillI8(dq, rnd);
        fillF32(ds, rnd, 0.01, 0.25);
        fillBf16(iw, rnd, 0.4);
        const n4_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4, 2048 }, .bfloat16, false);
        const dp_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4, 256 }, .float32, false);
        const ip_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4, 4 }, .float32, false);
        const n4_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4, 2048 }, .bfloat16, true);
        const dp_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4, 256 }, .float32, true);
        const ip_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4, 4 }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcNormRotDown(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = h_in,
                .norm_w = norm_w,
                .down_q = dq,
                .down_s = ds,
                .inj_w = iw,
                .n4 = n4_ref.view,
                .down_part = dp_ref.view,
                .inj_part = ip_ref.view,
                .bm = 1,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = hc.graphs.graph_hc_norm_rot_down_bm1_bf16.single;
        const Ctx4 = struct { h_in: qs.Tensor, nw: qs.Tensor, dq: qs.Tensor, ds: qs.Tensor, iw: qs.Tensor, n4: qs.Tensor, dp: qs.Tensor, ip: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx4) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.NormRotDownArg).init(.{
                    .h_in = x.h_in.facts(),
                    .norm_w = x.nw.facts(),
                    .down_q = x.dq.facts(),
                    .down_s = x.ds.facts(),
                    .inj_w = x.iw.facts(),
                    .prev_out = null,
                    .prev_inj = null,
                    .h_next = null,
                    .n4 = x.n4.facts(),
                    .down_part = x.dp.facts(),
                    .inj_part = x.ip.facts(),
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.NORM_ROT_DOWN_CONTRACT, .metal, &facts, 1)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.nw else x.h_in, comptime hc.common.bufSlot(root, "h_in"));
                try enc.setTensorReadOnly(if (x.swap) x.h_in else x.nw, comptime hc.common.bufSlot(root, "norm_w"));
                try enc.setTensorReadOnly(x.dq, comptime hc.common.bufSlot(root, "down_q"));
                try enc.setTensorReadOnly(x.ds, comptime hc.common.bufSlot(root, "down_s"));
                try enc.setTensorReadOnly(x.iw, comptime hc.common.bufSlot(root, "inj_w"));
                try enc.setTensor(x.n4, comptime hc.common.bufSlot(root, "n4"));
                try enc.setTensor(x.dp, comptime hc.common.bufSlot(root, "down_part"));
                try enc.setTensor(x.ip, comptime hc.common.bufSlot(root, "inj_part"));
                const prm: hc.graphs.HcNormRotDownParams = .{ .m_rows = m_rows };
                try enc.setValue(hc.graphs.HcNormRotDownParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ hc.graphs.SUPPORTED_L1_TOTAL_TGS, m_rows, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.hc_norm_rot_down_bm1_bf16_metal_fn,
            .msl_source = fusion_gen.hc_norm_rot_down_bm1_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .h_in = h_in, .nw = norm_w, .dq = dq, .ds = ds, .iw = iw, .n4 = n4_m.view, .dp = dp_m.view, .ip = ip_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(n4_ref, n4_m, "c04.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx4,
            allocator,
            &ctx,
            "c04_drop_last_row",
            fusion_gen.hc_norm_rot_down_bm1_bf16_metal_fn,
            fusion_gen.hc_norm_rot_down_bm1_bf16_metal_msl,
            .mlx_safe,
            "if (tg_x >= HC * (N_RG + 1) || m_base >= int(p.qs__op_m_rows)) return;",
            "if (tg_x >= HC * (N_RG + 1) || m_base + BM >= int(p.qs__op_m_rows)) return;",
            n4_ref,
            n4_m,
            8192,
            .{ .h_in = h_in, .nw = norm_w, .dq = dq, .ds = ds, .iw = iw, .n4 = n4_m.view, .dp = dp_m.view, .ip = ip_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 5/18: HcSiluRotUpMix2Core (swap down_part<->up_s, drop last row) ──
    {
        try arena.reset();
        const m_rows: u32 = 4;
        const dp = try allocPaddedTensor(&arena, &.{ m_rows, 4, 256 }, .float32, 8192 * 4);
        const uq = try arena.allocTensor(&.{ 8192, 256 }, .int8);
        const us = try arena.allocTensor(&.{8192}, .float32);
        const n4 = try arena.allocTensor(&.{ m_rows, 4, 2048 }, .bfloat16);
        fillF32(dp, rnd, -1.0, 1.0);
        fillI8(uq, rnd);
        fillF32(us, rnd, 0.01, 0.25);
        fillBf16(n4, rnd, 1.5);
        const mix_ref = try harness.allocGuardedTensor(&arena, &.{ 1, m_rows, 2048 }, .bfloat16, false);
        const mix_m = try harness.allocGuardedTensor(&arena, &.{ 1, m_rows, 2048 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcSiluRotUpMix2(ctx.dev, &ctx.pipelines, &enc, .{
                .down_part = dp,
                .up_q = uq,
                .up_s = us,
                .n4 = n4,
                .mixed = mix_ref.view,
                .bm = 1,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = hc.graphs.graph_hc_silu_rot_up_mix2_bm1_bf16.single;
        const Ctx5 = struct { dp: qs.Tensor, uq: qs.Tensor, us: qs.Tensor, n4: qs.Tensor, mixed: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx5) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.SiluRotUpMix2Arg).init(.{
                    .down_part = x.dp.facts(),
                    .up_q = x.uq.facts(),
                    .up_s = x.us.facts(),
                    .n4 = x.n4.facts(),
                    .inj_part = null,
                    .mixed = x.mixed.facts(),
                    .inj = null,
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.SILU_ROT_UP_MIX2_CONTRACT, .metal, &facts, 1)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.us else x.dp, comptime hc.common.bufSlot(root, "down_part"));
                try enc.setTensorReadOnly(x.uq, comptime hc.common.bufSlot(root, "up_q"));
                try enc.setTensorReadOnly(if (x.swap) x.dp else x.us, comptime hc.common.bufSlot(root, "up_s"));
                try enc.setTensorReadOnly(x.n4, comptime hc.common.bufSlot(root, "n4"));
                try enc.setTensor(x.mixed, comptime hc.common.bufSlot(root, "mixed"));
                const prm: hc.graphs.HcSiluRotUpMix2Params = .{ .m_rows = m_rows, .n_parts = 4, .inj_dim2 = 4 };
                try enc.setValue(hc.graphs.HcSiluRotUpMix2Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 256, m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_fn,
            .msl_source = fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .dp = dp, .uq = uq, .us = us, .n4 = n4, .mixed = mix_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(mix_ref, mix_m, "c05.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx5,
            allocator,
            &ctx,
            "c05_drop_last_row",
            fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_fn,
            fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_msl,
            .mlx_safe,
            "if (m_base >= int(params.qs__op_m_rows)) return;",
            "if (m_base + BM >= int(params.qs__op_m_rows)) return;",
            mix_ref,
            mix_m,
            2048,
            .{ .dp = dp, .uq = uq, .us = us, .n4 = n4, .mixed = mix_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 6/18: HcUpMixPrefillFromHCore (L270 Rule-7: swap h_cur<->norm_w, drop last M-tile, drop last N-tile cols) ──
    {
        try arena.reset();
        const m_rows: u32 = 64;
        const act_q = try arena.allocTensor(&.{ m_rows, 256 }, .int8);
        const act_s = try arena.allocTensor(&.{m_rows}, .float32);
        const up_q = try arena.allocTensor(&.{ 8192, 256 }, .int8);
        const up_s = try arena.allocTensor(&.{8192}, .float32);
        const h_cur = try arena.allocTensor(&.{ m_rows, 4, 2048 }, .bfloat16);
        const norm_w = try allocPaddedTensor(&arena, &.{ 4, 2048 }, .bfloat16, @as(usize, m_rows) * 4 * 2048 * 2);
        const inv_rms = try arena.allocTensor(&.{ m_rows, 4 }, .float32);
        fillI8(act_q, rnd);
        fillF32(act_s, rnd, 0.01, 0.25);
        fillI8(up_q, rnd);
        fillF32(up_s, rnd, 0.01, 0.25);
        fillBf16(h_cur, rnd, 1.5);
        fillBf16(norm_w, rnd, 1.2);
        fillF32(inv_rms, rnd, 0.2, 2.0);
        const mix_ref = try harness.allocGuardedTensor(&arena, &.{ 1, m_rows, 2048 }, .bfloat16, false);
        const mix_m = try harness.allocGuardedTensor(&arena, &.{ 1, m_rows, 2048 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.up_mix_prefill.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, .{
                .act_q = act_q,
                .act_s = act_s,
                .up_q = up_q,
                .up_s = up_s,
                .h_cur = h_cur,
                .norm_w = norm_w,
                .inv_rms = inv_rms,
                .mixed = mix_ref.view,
                .variant = .bn32_swz0,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = hc.graphs.graph_hc_up_mix_prefill_from_h_bn32_swz0.single;
        const Ctx6 = struct { aq: qs.Tensor, as: qs.Tensor, uq: qs.Tensor, us: qs.Tensor, hc: qs.Tensor, nw: qs.Tensor, ir: qs.Tensor, mx: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx6) !void {
                const facts = qs.op_contract.Facts(hc.up_mix_prefill.HcUpMixArg).init(.{
                    .act_q = x.aq.facts(),
                    .act_s = x.as.facts(),
                    .up_q = x.uq.facts(),
                    .up_s = x.us.facts(),
                    .h_cur = x.hc.facts(),
                    .norm_w = x.nw.facts(),
                    .inv_rms = x.ir.facts(),
                    .mixed = x.mx.facts(),
                });
                const ticket = (try qs.op_contract.validate(&hc.up_mix_prefill.HC_UP_MIX_PREFILL_CONTRACT, .metal, &facts, .bn32_swz0)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.aq, comptime hc.common.bufSlot(root, "act_q"));
                try enc.setTensorReadOnly(x.as, comptime hc.common.bufSlot(root, "act_s"));
                try enc.setTensorReadOnly(x.uq, comptime hc.common.bufSlot(root, "up_q"));
                try enc.setTensorReadOnly(x.us, comptime hc.common.bufSlot(root, "up_s"));
                try enc.setTensorReadOnly(if (x.swap) x.nw else x.hc, comptime hc.common.bufSlot(root, "h_cur"));
                try enc.setTensorReadOnly(if (x.swap) x.hc else x.nw, comptime hc.common.bufSlot(root, "norm_w"));
                try enc.setTensorReadOnly(x.ir, comptime hc.common.bufSlot(root, "inv_rms"));
                try enc.setTensor(x.mx, comptime hc.common.bufSlot(root, "mixed"));
                const prm: hc.graphs.HcUpMixPrefillParams = .{ .m_rows = m_rows };
                try enc.setValue(hc.graphs.HcUpMixPrefillParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 64, 2, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_fn,
            .msl_source = fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .aq = act_q, .as = act_s, .uq = up_q, .us = up_s, .hc = h_cur, .nw = norm_w, .ir = inv_rms, .mx = mix_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(mix_ref, mix_m, "c06.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx6,
            allocator,
            &ctx,
            "c06_drop_last_row",
            fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_fn,
            fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_msl,
            .mlx_safe,
            "if (m0 >= M || d0 >= HIDDEN) return;",
            "if (m0 + BM >= M || d0 >= HIDDEN) return;",
            mix_ref,
            mix_m,
            32 * 2048,
            .{ .aq = act_q, .as = act_s, .uq = up_q, .us = up_s, .hc = h_cur, .nw = norm_w, .ir = inv_rms, .mx = mix_m.view, .swap = false },
            disp,
        );
        try assertDroppedWriteCaught(
            Ctx6,
            allocator,
            &ctx,
            "c06_drop_last_cols",
            fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_fn,
            fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_msl,
            .mlx_safe,
            "if (m0 >= M || d0 >= HIDDEN) return;",
            "if (m0 >= M || d0 + BN >= HIDDEN) return;",
            mix_ref,
            mix_m,
            m_rows * 32,
            .{ .aq = act_q, .as = act_s, .uq = up_q, .us = up_s, .hc = h_cur, .nw = norm_w, .ir = inv_rms, .mx = mix_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 7/18: QsaAttnPrefillQkvPrepBf16Core (L222: swap k_proj<->v_proj, drop last row, drop last 8 cols) ──
    {
        try arena.reset();
        const s_len: u32 = 8;
        const qp = try arena.allocTensor(&.{ 1, s_len, 8192 }, .bfloat16);
        const kp = try arena.allocTensor(&.{ 1, s_len, 512 }, .bfloat16);
        const vp = try arena.allocTensor(&.{ 1, s_len, 512 }, .bfloat16);
        const qw = try arena.allocTensor(&.{256}, .bfloat16);
        const kw = try arena.allocTensor(&.{256}, .bfloat16);
        fillBf16(qp, rnd, 1.5);
        fillBf16(kp, rnd, 1.5);
        fillBf16(vp, rnd, 1.5);
        fillBf16(qw, rnd, 1.2);
        fillBf16(kw, rnd, 1.2);
        const oq_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 16, s_len, 256 }, .bfloat16, false);
        const ok_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 2, s_len, 256 }, .bfloat16, false);
        const ov_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 2, s_len, 256 }, .bfloat16, false);
        const oq_m = try harness.allocGuardedTensor(&arena, &.{ 1, 16, s_len, 256 }, .bfloat16, true);
        const ok_m = try harness.allocGuardedTensor(&arena, &.{ 1, 2, s_len, 256 }, .bfloat16, true);
        const ov_m = try harness.allocGuardedTensor(&arena, &.{ 1, 2, s_len, 256 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = qp,
                .k_proj = kp,
                .v_proj = vp,
                .qw = qw,
                .kw = kw,
                .oq = oq_ref.view,
                .ok = ok_ref.view,
                .ov = ov_ref.view,
                .offset = 17,
                .rope_dim = 64,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = qsa.legacy_qsa_graphs.graph_qsa_attn_prefill_qkv_prep_bf16.single;
        const Ctx7 = struct { qp: qs.Tensor, kp: qs.Tensor, vp: qs.Tensor, qw: qs.Tensor, kw: qs.Tensor, oq: qs.Tensor, ok: qs.Tensor, ov: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx7) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.QkvPrepArg).init(.{
                    .q_proj = x.qp.facts(),
                    .k_proj = x.kp.facts(),
                    .v_proj = x.vp.facts(),
                    .qw = x.qw.facts(),
                    .kw = x.kw.facts(),
                    .oq = x.oq.facts(),
                    .ok = x.ok.facts(),
                    .ov = x.ov.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.QKV_PREP_BF16_CONTRACT, .metal, &facts, .{ .rope_dim = 64, .rope_theta = 10_000_000.0, .eps = 1e-6 })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.qp, comptime hc.common.bufSlot(root, "q_proj"));
                try enc.setTensorReadOnly(if (x.swap) x.vp else x.kp, comptime hc.common.bufSlot(root, "k_proj"));
                try enc.setTensorReadOnly(if (x.swap) x.kp else x.vp, comptime hc.common.bufSlot(root, "v_proj"));
                try enc.setTensorReadOnly(x.qw, comptime hc.common.bufSlot(root, "qw"));
                try enc.setTensorReadOnly(x.kw, comptime hc.common.bufSlot(root, "kw"));
                try enc.setTensor(x.oq, comptime hc.common.bufSlot(root, "oq"));
                try enc.setTensor(x.ok, comptime hc.common.bufSlot(root, "ok"));
                try enc.setTensor(x.ov, comptime hc.common.bufSlot(root, "ov"));
                const prm: qsa.legacy_qsa_graphs.AttnPrefillQkvPrepBf16Params = .{
                    .seq_len = s_len,
                    .offset = 17,
                    .rope_dim = 64,
                    .rope_theta = 10_000_000.0,
                    .eps = 1e-6,
                    .hq = 16,
                    .hk = 2,
                    .q_s1 = 8192,
                    .q_s2 = 1,
                    .k_s1 = 512,
                    .k_s2 = 1,
                    .v_s1 = 512,
                    .v_s2 = 1,
                    .qw_s0 = 1,
                    .kw_s0 = 1,
                };
                try enc.setValue(qsa.legacy_qsa_graphs.AttnPrefillQkvPrepBf16Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 20 * s_len, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .qp = qp, .kp = kp, .vp = vp, .qw = qw, .kw = kw, .oq = oq_m.view, .ok = ok_m.view, .ov = ov_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(ov_ref, ov_m, "c07.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx7,
            allocator,
            &ctx,
            "c07_drop_last_row",
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn,
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_msl,
            .mlx_safe,
            "if (row >= q_rows + k_rows + v_rows) return;",
            "if (row + 1u >= q_rows + k_rows + v_rows) return;",
            ov_ref,
            ov_m,
            256,
            .{ .qp = qp, .kp = kp, .vp = vp, .qw = qw, .kw = kw, .oq = oq_m.view, .ok = ok_m.view, .ov = ov_m.view, .swap = false },
            disp,
        );
        try assertDroppedWriteCaught(
            Ctx7,
            allocator,
            &ctx,
            "c07_drop_last_cols",
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn,
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_msl,
            .mlx_safe,
            "StoreT::store_o_vec8(b, is_q, local_row, base, out_v0, out_v1);",
            "if (base + 8u < HD) StoreT::store_o_vec8(b, is_q, local_row, base, out_v0, out_v1);",
            oq_ref,
            oq_m,
            16 * s_len * 8,
            .{ .qp = qp, .kp = kp, .vp = vp, .qw = qw, .kw = kw, .oq = oq_m.view, .ok = ok_m.view, .ov = ov_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 8/18: QsaSmallSPartsCore (L353: swap k<->v, drop last row) ──
    {
        try arena.reset();
        const q_len: u32 = 3;
        const k_len: u32 = 64;
        const kb: u32 = 16;
        const q = try arena.allocTensor(&.{ 1, 16, q_len, 256 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 2, k_len, 256 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 2, k_len, 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, q_len, kb }, .int32);
        fillBf16(q, rnd, 0.8);
        fillBf16(k, rnd, 0.8);
        fillBf16(v, rnd, 0.8);
        for (blocks.hostSlice(i32).?, 0..) |*b_el, idx| b_el.* = @intCast(idx % kb);
        const pa_ref = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, 16, 256 }, .float32, false);
        const pm_ref = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, 16, 2 }, .float32, false);
        const pa_m = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, 16, 256 }, .float32, true);
        const pm_m = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, 16, 2 }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeSmallSParts(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q,
                .k = k,
                .v = v,
                .blocks = blocks,
                .pacc = pa_ref.view,
                .pml = pm_ref.view,
                .offset = @intCast(k_len - q_len),
                .ratio = 4,
                .scale = 1.0 / 16.0,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = qsa.legacy_qsa_graphs.graph_qsa_small_s_parts_bf16_nsg1_bk16_ns16.single;
        const Ctx8 = struct { q: qs.Tensor, k: qs.Tensor, v: qs.Tensor, bl: qs.Tensor, pa: qs.Tensor, pm: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx8) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.SmallSPartsArg).init(.{
                    .q = x.q.facts(),
                    .k = x.k.facts(),
                    .v = x.v.facts(),
                    .blocks = x.bl.facts(),
                    .pacc = x.pa.facts(),
                    .pml = x.pm.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.SMALL_S_PARTS_CONTRACT, .metal, &facts, .{ .ratio = 4, .scale = 1.0 / 16.0 })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.q, comptime hc.common.bufSlot(root, "q"));
                try enc.setTensorReadOnly(if (x.swap) x.v else x.k, comptime hc.common.bufSlot(root, "k"));
                try enc.setTensorReadOnly(if (x.swap) x.k else x.v, comptime hc.common.bufSlot(root, "v"));
                try enc.setTensorReadOnly(x.bl, comptime hc.common.bufSlot(root, "blocks"));
                try enc.setTensor(x.pa, comptime hc.common.bufSlot(root, "pacc"));
                try enc.setTensor(x.pm, comptime hc.common.bufSlot(root, "pml"));
                const prm: qsa.legacy_qsa_graphs.SmallSPartsParams = .{
                    .q_len = q_len,
                    .hq = 16,
                    .hk = 2,
                    .offset = @intCast(k_len - q_len),
                    .ratio = 4,
                    .k_len = k_len,
                    .kb = kb,
                    .scale = 1.0 / 16.0,
                    .q_s1 = q_len * 256,
                    .q_s2 = 256,
                    .q_s3 = 1,
                    .k_s1 = k_len * 256,
                    .k_s2 = 256,
                    .k_s3 = 1,
                    .v_s1 = k_len * 256,
                    .v_s2 = 256,
                    .v_s3 = 1,
                    .bl_s1 = kb,
                    .bl_s2 = 1,
                };
                try enc.setValue(qsa.legacy_qsa_graphs.SmallSPartsParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ q_len, 2, 16 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_fn,
            .msl_source = fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .q = q, .k = k, .v = v, .bl = blocks, .pa = pa_m.view, .pm = pm_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(pa_ref, pa_m, "c08.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx8,
            allocator,
            &ctx,
            "c08_drop_last_row",
            fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_fn,
            fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_msl,
            .mlx_safe,
            "if (s >= qL || hk >= Hk || jsp >= NSPLIT) return;",
            "if (s + 1 >= qL || hk >= Hk || jsp >= NSPLIT) return;",
            pa_ref,
            pa_m,
            16 * 16 * 256,
            .{ .q = q, .k = k, .v = v, .bl = blocks, .pa = pa_m.view, .pm = pm_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 9/18: QsaTreeDecodePartsCore (L275: swap hk<->hv, drop last row) ──
    {
        try arena.reset();
        const q_len: u32 = 4;
        const p0: u32 = 128;
        const kb: u32 = 32;
        const ns: u32 = 65;
        const q = try arena.allocTensor(&.{ 1, 16, q_len, 256 }, .bfloat16);
        const hk_t = try arena.allocTensor(&.{ 1, 2, p0 + 16, 256 }, .bfloat16);
        const hv_t = try arena.allocTensor(&.{ 1, 2, p0 + 16, 256 }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, 2, q_len, 256 }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, 2, q_len, 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, q_len, kb }, .int32);
        const anc_mask = try arena.allocTensor(&.{q_len}, .uint32);
        fillBf16(q, rnd, 0.8);
        fillBf16(hk_t, rnd, 0.8);
        fillBf16(hv_t, rnd, 0.8);
        fillBf16(nk_t, rnd, 0.8);
        fillBf16(nv_t, rnd, 0.8);
        for (blocks.hostSlice(i32).?, 0..) |*b_el, idx| b_el.* = @intCast(idx % kb);
        for (anc_mask.hostSlice(u32).?, 0..) |*a, qi| a.* = (@as(u32, 1) << @intCast(qi)) | 1;
        const pa_ref = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, ns, 256 }, .float32, false);
        const pm_ref = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, ns, 2 }, .float32, false);
        const pa_m = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, ns, 256 }, .float32, true);
        const pm_m = try harness.allocGuardedTensor(&arena, &.{ 16, q_len, ns, 2 }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeTreeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q,
                .hk = hk_t,
                .hv = hv_t,
                .nk = nk_t,
                .nv = nv_t,
                .blocks = blocks,
                .anc_mask = anc_mask,
                .pacc = pa_ref.view,
                .pml = pm_ref.view,
                .p0 = @intCast(p0),
                .ratio = 4,
                .scale = 1.0 / 16.0,
                .ns = ns,
                .ch = 32,
                .tree_mode = true,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = qsa.legacy_qsa_graphs.graph_qsa_tree_decode_parts_tree_bf16.single;
        const Ctx9 = struct { q: qs.Tensor, hk: qs.Tensor, hv: qs.Tensor, nk: qs.Tensor, nv: qs.Tensor, bl: qs.Tensor, am: qs.Tensor, pa: qs.Tensor, pm: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx9) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.TreeDecArg).init(.{
                    .q = x.q.facts(),
                    .hk = x.hk.facts(),
                    .hv = x.hv.facts(),
                    .nk = x.nk.facts(),
                    .nv = x.nv.facts(),
                    .blocks = x.bl.facts(),
                    .anc_mask = x.am.facts(),
                    .pacc = x.pa.facts(),
                    .pml = x.pm.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.TREE_DEC_PARTS_CONTRACT, .metal, &facts, .{ .p0 = @intCast(p0), .ratio = 4, .scale = 1.0 / 16.0, .ns = ns, .ch = 32, .tree_mode = true })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.q, comptime hc.common.bufSlot(root, "q"));
                try enc.setTensorReadOnly(if (x.swap) x.hv else x.hk, comptime hc.common.bufSlot(root, "hk"));
                try enc.setTensorReadOnly(if (x.swap) x.hk else x.hv, comptime hc.common.bufSlot(root, "hv"));
                try enc.setTensorReadOnly(x.nk, comptime hc.common.bufSlot(root, "nk"));
                try enc.setTensorReadOnly(x.nv, comptime hc.common.bufSlot(root, "nv"));
                try enc.setTensorReadOnly(x.bl, comptime hc.common.bufSlot(root, "blocks"));
                try enc.setTensorReadOnly(x.am, comptime hc.common.bufSlot(root, "anc_mask"));
                try enc.setTensor(x.pa, comptime hc.common.bufSlot(root, "pacc"));
                try enc.setTensor(x.pm, comptime hc.common.bufSlot(root, "pml"));
                const prm: qsa.legacy_qsa_graphs.TreeDecodePartsParams = .{
                    .q_len = q_len,
                    .nk_len = q_len,
                    .p0 = @intCast(p0),
                    .ratio = 4,
                    .kb = kb,
                    .scale = 1.0 / 16.0,
                    .nb_blk_limit = 0,
                    .ns = ns,
                    .ch = 32,
                    .q_s1 = q_len * 256,
                    .q_s2 = 256,
                    .q_s3 = 1,
                    .hk_s1 = (p0 + 16) * 256,
                    .hk_s2 = 256,
                    .hk_s3 = 1,
                    .hv_s1 = (p0 + 16) * 256,
                    .hv_s2 = 256,
                    .hv_s3 = 1,
                    .nk_s1 = q_len * 256,
                    .nk_s2 = 256,
                    .nk_s3 = 1,
                    .nv_s1 = q_len * 256,
                    .nv_s2 = 256,
                    .nv_s3 = 1,
                    .bl_s1 = kb,
                    .bl_s2 = 1,
                };
                try enc.setValue(qsa.legacy_qsa_graphs.TreeDecodePartsParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ ns, 2, q_len }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .q = q, .hk = hk_t, .hv = hv_t, .nk = nk_t, .nv = nv_t, .bl = blocks, .am = anc_mask, .pa = pa_m.view, .pm = pm_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(pa_ref, pa_m, "c09.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx9,
            allocator,
            &ctx,
            "c09_drop_last_row",
            fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_fn,
            fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_msl,
            .mlx_safe,
            "if (split >= NS || s >= qL || int(p.qs__op_ch) != CH) return;",
            "if (split >= NS || s + 1 >= qL || int(p.qs__op_ch) != CH) return;",
            pa_ref,
            pa_m,
            16 * ns * 256,
            .{ .q = q, .hk = hk_t, .hv = hv_t, .nk = nk_t, .nv = nv_t, .bl = blocks, .am = anc_mask, .pa = pa_m.view, .pm = pm_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 10/18 & Core 11/18: QsaSelectSplitLocalCore (L351) & QsaSelectSplitMergeCore (L352) ──
    {
        try arena.reset();
        const s_len: u32 = 4;
        const nb: u32 = 4096;
        const ng: u32 = 4;
        const scores = try arena.allocTensor(&.{ 1, s_len, nb }, .float32);
        fillF32(scores, rnd, -10.0, 10.0);
        const loc_ref = try harness.allocGuardedTensor(&arena, &.{ 1, s_len, ng * 512 }, .int32, false);
        const loc_m = try harness.allocGuardedTensor(&arena, &.{ 1, s_len, ng * 512 }, .int32, true);
        const mrg_ref = try harness.allocGuardedTensor(&arena, &.{ 1, s_len, 512 }, .int32, false);
        const mrg_m = try harness.allocGuardedTensor(&arena, &.{ 1, s_len, 512 }, .int32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeSelectSplitLocal(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = scores,
                .local_ids = loc_ref.view,
                .offset = 16384,
                .ratio = 4,
                .n_groups = ng,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.legacy_qsa.encodeSelectSplitMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = scores,
                .local_ids = loc_ref.view,
                .ids = mrg_ref.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        // Core 10: Local (swap scores slot with negated scores buffer of same backing size, drop last row)
        const loc_root = qsa.legacy_qsa_graphs.graph_qsa_select_split_local_f32_t512_k512_d8.single;
        const alt_scores = try arena.allocTensor(&.{ 1, s_len, nb }, .float32);
        for (alt_scores.hostSlice(f32).?, scores.hostSlice(f32).?) |*dst, src| dst.* = -src;
        const Ctx10 = struct { sc: qs.Tensor, alt: qs.Tensor, ids: qs.Tensor, swap: bool };
        const disp10 = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx10) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.SelectSplitLocalArg).init(.{
                    .scores = x.sc.facts(),
                    .local_ids = x.ids.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.SELECT_SPLIT_LOCAL_CONTRACT, .metal, &facts, .{ .ratio = 4, .n_groups = ng })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.alt else x.sc, comptime hc.common.bufSlot(loc_root, "scores"));
                try enc.setTensor(x.ids, comptime hc.common.bufSlot(loc_root, "ids"));
                const prm: qsa.legacy_qsa_graphs.SelectSplitParams = .{ .seq_len = s_len, .nb = nb, .offset = 16384, .ratio = 4, .n_groups = ng, .nc = 0 };
                try enc.setValue(qsa.legacy_qsa_graphs.SelectSplitParams, &prm, comptime hc.common.paramsSlot(loc_root));
                try enc.launchThreadgroups(ticket, .{ ng, s_len, 1 }, .{ 512, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso10 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_fn,
            .msl_source = fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp10(&ctx, pso10, .{ .sc = scores, .alt = alt_scores, .ids = loc_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(loc_ref, loc_m, "c10.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx10,
            allocator,
            &ctx,
            "c10_drop_last_row",
            fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_fn,
            fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_msl,
            .mlx_safe,
            "constexpr int SENTINEL = 2147483647;\n\n        const uint row = QS_BLOCK_IDX_Y();\n        if (row >= p.qs__op_seq_len) return;",
            "constexpr int SENTINEL = 2147483647;\n\n        const uint row = QS_BLOCK_IDX_Y();\n        if (row + 1u >= p.qs__op_seq_len) return;",
            loc_ref,
            loc_m,
            ng * 512,
            .{ .sc = scores, .alt = alt_scores, .ids = loc_m.view, .swap = false },
            disp10,
        );

        // Core 11: Merge (swap local_ids <-> ids slots safely with SENTINEL-filled buffer + wrong scores slot, drop last row)
        const mrg_root = qsa.legacy_qsa_graphs.graph_qsa_select_split_merge_f32_t1024_k512_d8.single;
        const ids_as_loc = try arena.allocTensor(&.{ 1, s_len, ng * 512 }, .int32);
        @memset(ids_as_loc.hostSlice(i32).?, std.math.maxInt(i32));
        const Ctx11 = struct { sc: qs.Tensor, loc: qs.Tensor, ids_as_loc: qs.Tensor, ids: qs.Tensor, swap: bool };
        const disp11 = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx11) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.SelectSplitMergeArg).init(.{
                    .scores = x.sc.facts(),
                    .local_ids = x.loc.facts(),
                    .ids = x.ids.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.SELECT_SPLIT_MERGE_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.sc, comptime hc.common.bufSlot(mrg_root, "scores"));
                try enc.setTensorReadOnly(if (x.swap) x.ids_as_loc else x.loc, comptime hc.common.bufSlot(mrg_root, "local_ids"));
                try enc.setTensor(x.ids, comptime hc.common.bufSlot(mrg_root, "ids"));
                const prm: qsa.legacy_qsa_graphs.SelectSplitParams = .{ .seq_len = s_len, .nb = nb, .offset = 0, .ratio = 1, .n_groups = 1, .nc = ng * 512 };
                try enc.setValue(qsa.legacy_qsa_graphs.SelectSplitParams, &prm, comptime hc.common.paramsSlot(mrg_root));
                try enc.launchThreadgroups(ticket, .{ 1, s_len, 1 }, .{ 1024, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso11 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_fn,
            .msl_source = fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp11(&ctx, pso11, .{ .sc = scores, .loc = loc_ref.view, .ids_as_loc = ids_as_loc, .ids = mrg_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(mrg_ref, mrg_m, "c11.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx11,
            allocator,
            &ctx,
            "c11_drop_last_row",
            fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_fn,
            fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_msl,
            .mlx_safe,
            "constexpr int SENTINEL = 2147483647;\n\n        const uint row = QS_BLOCK_IDX_Y();\n        if (row >= p.qs__op_seq_len) return;",
            "constexpr int SENTINEL = 2147483647;\n\n        const uint row = QS_BLOCK_IDX_Y();\n        if (row + 1u >= p.qs__op_seq_len) return;",
            mrg_ref,
            mrg_m,
            512,
            .{ .sc = scores, .loc = loc_ref.view, .ids_as_loc = ids_as_loc, .ids = mrg_m.view, .swap = false },
            disp11,
        );
    }

    // ── Core 12/18: QsaDenseCausalNaxI8PairedCore (L760: swap k_q<->v_q, drop last query pair) ──
    {
        try arena.reset();
        const q_len: u32 = 16;
        const k_len: u32 = 16;
        const qq = try arena.allocTensor(&.{ 1, 16, q_len, 256 }, .int8);
        const qs_t = try arena.allocTensor(&.{16 * q_len}, .float32);
        const kq = try arena.allocTensor(&.{ 1, 2, k_len, 256 }, .int8);
        const ks = try arena.allocTensor(&.{2 * k_len}, .float32);
        const vq = try arena.allocTensor(&.{ 1, 2, k_len, 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        fillI8(qq, rnd);
        fillF32(qs_t, rnd, 0.01, 0.15);
        fillI8(kq, rnd);
        fillF32(ks, rnd, 0.01, 0.15);
        fillI8(vq, rnd);
        fillF32(vm, rnd, 0.01, 0.25);
        const out_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 16, q_len, 256 }, .bfloat16, false);
        const out_m = try harness.allocGuardedTensor(&arena, &.{ 1, 16, q_len, 256 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeDenseCausalNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
                .q_q = qq,
                .q_s = qs_t,
                .k_q = kq,
                .k_s = ks,
                .v_q = vq,
                .vm = vm,
                .out = out_ref.view,
                .offset = 0,
                .scale = 1.0 / 16.0,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = qsa.legacy_qsa_graphs.graph_qsa_dense_causal_nax_i8_paired_m0_bf16.single;
        const Ctx12 = struct { qq: qs.Tensor, qs_t: qs.Tensor, kq: qs.Tensor, ks: qs.Tensor, vq: qs.Tensor, vm: qs.Tensor, out: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx12) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.DenseCausalArg).init(.{
                    .q_q = x.qq.facts(),
                    .q_s = x.qs_t.facts(),
                    .k_q = x.kq.facts(),
                    .k_s = x.ks.facts(),
                    .v_q = x.vq.facts(),
                    .vm = x.vm.facts(),
                    .out = x.out.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.DENSE_CAUSAL_CONTRACT, .metal, &facts, .{ .offset = 0, .scale = 1.0 / 16.0 })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.qq, comptime hc.common.bufSlot(root, "q_q"));
                try enc.setTensorReadOnly(x.qs_t, comptime hc.common.bufSlot(root, "q_s"));
                try enc.setTensorReadOnly(if (x.swap) x.vq else x.kq, comptime hc.common.bufSlot(root, "k_q"));
                try enc.setTensorReadOnly(x.ks, comptime hc.common.bufSlot(root, "k_s"));
                try enc.setTensorReadOnly(if (x.swap) x.kq else x.vq, comptime hc.common.bufSlot(root, "v_q"));
                try enc.setTensorReadOnly(x.vm, comptime hc.common.bufSlot(root, "vm"));
                try enc.setTensor(x.out, comptime hc.common.bufSlot(root, "out"));
                const prm: qsa.legacy_qsa_graphs.DenseCausalNaxI8PairedParams = .{ .q_len = q_len, .offset = 0, .k_len = k_len, .scale = 1.0 / 16.0, .vm_s1 = 256, .vm_s2 = 1 };
                try enc.setValue(qsa.legacy_qsa_graphs.DenseCausalNaxI8PairedParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 8, 2, 1 }, .{ 64, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .qq = qq, .qs_t = qs_t, .kq = kq, .ks = ks, .vq = vq, .vm = vm, .out = out_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(out_ref, out_m, "c12.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx12,
            allocator,
            &ctx,
            "c12_drop_last_row",
            fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_fn,
            fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_msl,
            .mlx_safe,
            "if (tq_raw >= n_tq) return;",
            "if (tq_raw + 1 >= n_tq) return;",
            out_ref,
            out_m,
            16 * 2 * 256,
            .{ .qq = qq, .qs_t = qs_t, .kq = kq, .ks = ks, .vq = vq, .vm = vm, .out = out_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 13/18: MoeAddSharedGateCore (L366: swap routed<->shared, drop last row, drop last 8 cols) ──
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const routed = try arena.allocTensor(&.{ m_rows, 2048 }, .float32);
        const shared = try allocPaddedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, @as(usize, m_rows) * 2048 * 4);
        const gate = try arena.allocTensor(&.{m_rows}, .bfloat16);
        fillF32(routed, rnd, -2.0, 2.0);
        fillBf16(shared, rnd, 2.0);
        fillBf16(gate, rnd, 3.0);
        const out_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, false);
        const out_m = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(ctx.dev, &ctx.pipelines, &enc, .{ .routed = routed, .shared = shared, .gate = gate, .out = out_ref.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_moe_add_shared_gate_bf16.single;
        const Ctx13 = struct { r: qs.Tensor, s: qs.Tensor, g: qs.Tensor, o: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx13) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.AddSharedArg).init(.{
                    .routed = x.r.facts(),
                    .shared = x.s.facts(),
                    .gate = x.g.facts(),
                    .out = x.o.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.ADD_SHARED_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.s else x.r, comptime hc.common.bufSlot(root, "routed"));
                try enc.setTensorReadOnly(if (x.swap) x.r else x.s, comptime hc.common.bufSlot(root, "shared"));
                try enc.setTensorReadOnly(x.g, comptime hc.common.bufSlot(root, "gate"));
                try enc.setTensor(x.o, comptime hc.common.bufSlot(root, "out"));
                const prm: nax_int8.legacy_moe_graphs.MoeAddSharedGateParams = .{ .m_rows = m_rows, .k_dim = 2048 };
                try enc.setValue(nax_int8.legacy_moe_graphs.MoeAddSharedGateParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 1, m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .r = routed, .s = shared, .g = gate, .o = out_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(out_ref, out_m, "c13.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx13,
            allocator,
            &ctx,
            "c13_drop_last_row",
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
            .mlx_safe,
            "if (row >= p.qs__op_m_rows) return;",
            "if (row + 1u >= p.qs__op_m_rows) return;",
            out_ref,
            out_m,
            2048,
            .{ .r = routed, .s = shared, .g = gate, .o = out_m.view, .swap = false },
            disp,
        );
        try assertDroppedWriteCaught(
            Ctx13,
            allocator,
            &ctx,
            "c13_drop_last_cols",
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
            .mlx_safe,
            "if (c_idx * 8u >= p.qs__op_k_dim) return;",
            "if ((c_idx + 1u) * 8u >= p.qs__op_k_dim) return;",
            out_ref,
            out_m,
            m_rows * 8,
            .{ .r = routed, .s = shared, .g = gate, .o = out_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 14/18: MoeGatherXCore (L368: swap xq<->xs, drop last row) ──
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const pairs: u32 = 16;
        const xq = try arena.allocTensor(&.{ m_rows, 2048 }, .int8);
        const xs = try allocPaddedTensor(&arena, &.{ 8, m_rows }, .float32, @as(usize, m_rows) * 2048);
        const rmap = try arena.allocTensor(&.{pairs}, .uint32);
        fillI8(xq, rnd);
        fillF32(xs, rnd, 0.01, 0.25);
        for (rmap.hostSlice(u32).?, 0..) |*r, i| r.* = @intCast(i % m_rows);
        const xqs_ref = try harness.allocGuardedTensor(&arena, &.{ pairs, 2048 }, .int8, false);
        const xss_ref = try harness.allocGuardedTensor(&arena, &.{ 8, pairs }, .float32, false);
        const xqs_m = try harness.allocGuardedTensor(&arena, &.{ pairs, 2048 }, .int8, true);
        const xss_m = try harness.allocGuardedTensor(&arena, &.{ 8, pairs }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeMoeGatherX(ctx.dev, &ctx.pipelines, &enc, .{ .xq = xq, .xs = xs, .rmap = rmap, .xq_s = xqs_ref.view, .xs_s = xss_ref.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_moe_gather_x_i8.single;
        const Ctx14 = struct { xq: qs.Tensor, xs: qs.Tensor, rmap: qs.Tensor, xqs: qs.Tensor, xss: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx14) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.GatherXArg).init(.{
                    .xq = x.xq.facts(),
                    .xs = x.xs.facts(),
                    .rmap = x.rmap.facts(),
                    .xq_s = x.xqs.facts(),
                    .xs_s = x.xss.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.GATHER_X_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(if (x.swap) x.xs else x.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensorReadOnly(if (x.swap) x.xq else x.xs, comptime hc.common.bufSlot(root, "xs"));
                try enc.setTensorReadOnly(x.rmap, comptime hc.common.bufSlot(root, "rmap"));
                try enc.setTensor(x.xqs, comptime hc.common.bufSlot(root, "xq_s"));
                try enc.setTensor(x.xss, comptime hc.common.bufSlot(root, "xs_s"));
                const prm: nax_int8.legacy_moe_graphs.MoeGatherXParams = .{ .total_pairs = pairs, .k_dim = 2048, .kg = 8, .m_rows = m_rows };
                try enc.setValue(nax_int8.legacy_moe_graphs.MoeGatherXParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 2, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_moe_gather_x_i8_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_gather_x_i8_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .xq = xq, .xs = xs, .rmap = rmap, .xqs = xqs_m.view, .xss = xss_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(xqs_ref, xqs_m, "c14.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx14,
            allocator,
            &ctx,
            "c14_drop_last_row",
            fusion_gen.nax_int8_moe_gather_x_i8_metal_fn,
            fusion_gen.nax_int8_moe_gather_x_i8_metal_msl,
            .mlx_safe,
            "if (row < total_pairs) {",
            "if (row + 1u < total_pairs) {",
            xqs_ref,
            xqs_m,
            2048,
            .{ .xq = xq, .xs = xs, .rmap = rmap, .xqs = xqs_m.view, .xss = xss_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 15/18: MoeSwigluQuantCore (L370: swap act_q<->act_s output slots, drop last row) ──
    {
        try arena.reset();
        const rows: u32 = 8;
        const y1 = try arena.allocTensor(&.{ rows, 1024 }, .bfloat16);
        fillBf16(y1, rnd, 2.5);
        const aq_ref = try harness.allocGuardedTensor(&arena, &.{ rows, 512 }, .int8, false);
        const as_ref = try harness.allocGuardedTensor(&arena, &.{ 2, rows }, .float32, false);
        const aq_m = try harness.allocGuardedTensor(&arena, &.{ rows, 512 }, .int8, true);
        const as_m = try harness.allocGuardedTensor(&arena, &.{ 2, rows }, .float32, true);
        const as_big = try allocPaddedTensor(&arena, &.{ 2, rows }, .float32, @as(usize, rows) * 512);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeMoeSwigluQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = y1, .act_q = aq_ref.view, .act_s = as_ref.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_moe_swiglu_quant_bf16.single;
        const Ctx15 = struct { y1: qs.Tensor, aq: qs.Tensor, as: qs.Tensor, as_big: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx15) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.SwigluQuantArg).init(.{
                    .y1 = x.y1.facts(),
                    .act_q = x.aq.facts(),
                    .act_s = x.as.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.SWIGLU_QUANT_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.y1, comptime hc.common.bufSlot(root, "y1"));
                try enc.setTensor(if (x.swap) x.as_big else x.aq, comptime hc.common.bufSlot(root, "act_q"));
                try enc.setTensor(if (x.swap) x.aq else x.as, comptime hc.common.bufSlot(root, "act_s"));
                const prm: nax_int8.legacy_moe_graphs.MoeSwigluQuantParams = .{ .total_rows = rows, .inter = 512, .invb_bits = 0x3D800000 };
                try enc.setValue(nax_int8.legacy_moe_graphs.MoeSwigluQuantParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ rows, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .y1 = y1, .aq = aq_m.view, .as = as_m.view, .as_big = as_big, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(aq_ref, aq_m, "c15.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx15,
            allocator,
            &ctx,
            "c15_drop_last_row",
            fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_fn,
            fusion_gen.nax_int8_moe_swiglu_quant_bf16_metal_msl,
            .mlx_safe,
            "if (m >= total_rows) return;",
            "if (m + 1u >= total_rows) return;",
            aq_ref,
            aq_m,
            512,
            .{ .y1 = y1, .aq = aq_m.view, .as = as_m.view, .as_big = as_big, .swap = false },
            disp,
        );
    }

    // ── Core 16/18: MoeCoopStage1PreB256Core (L367: swap xs<->ws_gu, drop last tile) ──
    {
        try arena.reset();
        const n_exp: u32 = 8;
        const n_tiles: u32 = 4;
        const max_tiles: u32 = 6;
        const rows: u32 = n_tiles * 19;
        const xq = try arena.allocTensor(&.{ rows, 2048 }, .int8);
        const w_gu = try arena.allocTensor(&.{ n_exp, 1024, 2048 }, .int8);
        const xs = try allocPaddedTensor(&arena, &.{ 8, rows }, .float32, @as(usize, n_exp) * 1024 * 8 * 4);
        const ws_gu = try arena.allocTensor(&.{ n_exp, 1024, 8 }, .float32);
        const tiles = try arena.allocTensor(&.{ max_tiles, 4 }, .uint32);
        const tcount = try arena.allocTensor(&.{1}, .uint32);
        fillI8(xq, rnd);
        fillI8(w_gu, rnd);
        fillF32(xs, rnd, 0.01, 0.2);
        fillF32(ws_gu, rnd, 0.01, 0.2);
        @memset(tiles.hostSlice(u32).?, 0);
        for (0..n_tiles) |ti| {
            tiles.hostSlice(u32).?[ti * 4 + 0] = @intCast(ti * 19);
            tiles.hostSlice(u32).?[ti * 4 + 1] = @intCast(ti % n_exp);
            tiles.hostSlice(u32).?[ti * 4 + 2] = 19;
        }
        tcount.hostSlice(u32).?[0] = n_tiles;
        const aq_ref = try harness.allocGuardedTensor(&arena, &.{ rows, 512 }, .int8, false);
        const as_ref = try harness.allocGuardedTensor(&arena, &.{ 2, rows }, .float32, false);
        const aq_m = try harness.allocGuardedTensor(&arena, &.{ rows, 512 }, .int8, true);
        const as_m = try harness.allocGuardedTensor(&arena, &.{ 2, rows }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeMoeCoopStage1PreB256(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq,
                .w_gu = w_gu,
                .xs = xs,
                .ws_gu = ws_gu,
                .tiles = tiles,
                .tcount = tcount,
                .act_q = aq_ref.view,
                .act_s = as_ref.view,
                .max_tiles = max_tiles,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_moe_coop_stage1_pre_b256.single;
        const Ctx16 = struct { xq: qs.Tensor, wg: qs.Tensor, xs: qs.Tensor, ws: qs.Tensor, tl: qs.Tensor, tc: qs.Tensor, aq: qs.Tensor, as: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx16) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.CoopS1PreArg).init(.{
                    .xq = x.xq.facts(),
                    .w_gu = x.wg.facts(),
                    .xs = x.xs.facts(),
                    .ws_gu = x.ws.facts(),
                    .tiles = x.tl.facts(),
                    .tcount = x.tc.facts(),
                    .act_q = x.aq.facts(),
                    .act_s = x.as.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.COOP_S1_PRE_CONTRACT, .metal, &facts, max_tiles)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensorReadOnly(x.wg, comptime hc.common.bufSlot(root, "w_gu"));
                try enc.setTensorReadOnly(if (x.swap) x.ws else x.xs, comptime hc.common.bufSlot(root, "xs"));
                try enc.setTensorReadOnly(if (x.swap) x.xs else x.ws, comptime hc.common.bufSlot(root, "ws_gu"));
                try enc.setTensorReadOnly(x.tl, comptime hc.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(x.tc, comptime hc.common.bufSlot(root, "tcount"));
                try enc.setTensor(x.aq, comptime hc.common.bufSlot(root, "act_q"));
                try enc.setTensor(x.as, comptime hc.common.bufSlot(root, "act_s"));
                const prm: nax_int8.legacy_moe_graphs.MoeCoopStage1PreB256Params = .{ .total_rows = rows, .xs_rows = rows };
                try enc.setValue(nax_int8.legacy_moe_graphs.MoeCoopStage1PreB256Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 2, max_tiles * 2, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .xq = xq, .wg = w_gu, .xs = xs, .ws = ws_gu, .tl = tiles, .tc = tcount, .aq = aq_m.view, .as = as_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(aq_ref, aq_m, "c16.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx16,
            allocator,
            &ctx,
            "c16_drop_last_row",
            fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_fn,
            fusion_gen.nax_int8_moe_coop_stage1_pre_b256_metal_msl,
            .mlx_safe,
            "if (tile >= tc) return;",
            "if (tile + 1u >= tc) return;",
            aq_ref,
            aq_m,
            19 * 512,
            .{ .xq = xq, .wg = w_gu, .xs = xs, .ws = ws_gu, .tl = tiles, .tc = tcount, .aq = aq_m.view, .as = as_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 17/18: Hint4lMoeRegdirectS1Core (L277: swap xs<->ws, drop last tile) ──
    {
        try arena.reset();
        const n_exp: u32 = 8;
        const m_rows: u32 = 32;
        const n_tiles: u32 = 4;
        const max_tiles: u32 = 6;
        const pairs: u32 = n_tiles * 11;
        const xq = try arena.allocTensor(&.{ m_rows, 2048 }, .int8);
        const wq = try arena.allocTensor(&.{ n_exp, 1024, 1024 }, .uint8);
        const wm = try arena.allocTensor(&.{ n_exp, 1024, 8 }, .uint64);
        const xs = try allocPaddedTensor(&arena, &.{ 8, m_rows }, .float32, @as(usize, n_exp) * 1024 * 8 * 4);
        const ws = try arena.allocTensor(&.{ n_exp, 1024, 8 }, .float32);
        const tiles = try arena.allocTensor(&.{ max_tiles, 4 }, .uint32);
        const tmeta = try arena.allocTensor(&.{4}, .uint32);
        const rmap = try arena.allocTensor(&.{pairs}, .uint32);
        fillI8(xq, rnd);
        fillU8(wq, rnd);
        fillU64(wm, rnd);
        fillF32(xs, rnd, 0.01, 0.15);
        fillF32(ws, rnd, 0.01, 0.15);
        @memset(tiles.hostSlice(u32).?, 0);
        for (0..n_tiles) |ti| {
            tiles.hostSlice(u32).?[ti * 4 + 0] = @intCast(ti % n_exp);
            tiles.hostSlice(u32).?[ti * 4 + 1] = @intCast(ti * 11);
            tiles.hostSlice(u32).?[ti * 4 + 2] = 11;
        }
        tmeta.hostSlice(u32).?[0] = pairs;
        tmeta.hostSlice(u32).?[1] = n_tiles;
        tmeta.hostSlice(u32).?[2] = 0;
        tmeta.hostSlice(u32).?[3] = n_tiles;
        for (rmap.hostSlice(u32).?, 0..) |*r, i| r.* = @intCast(i % m_rows);
        const out_ref = try harness.allocGuardedTensor(&arena, &.{ pairs, 512 }, .bfloat16, false);
        const out_m = try harness.allocGuardedTensor(&arena, &.{ pairs, 512 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq,
                .w_q = wq,
                .w_m = wm,
                .xs = xs,
                .ws = ws,
                .tiles = tiles,
                .tile_meta = tmeta,
                .rmap = rmap,
                .act_sw = out_ref.view,
                .max_tiles = max_tiles,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16.single;
        const Ctx17 = struct { xq: qs.Tensor, wq: qs.Tensor, wm: qs.Tensor, xs: qs.Tensor, ws: qs.Tensor, tl: qs.Tensor, tm: qs.Tensor, rm: qs.Tensor, out: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx17) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.RegdirS1Arg).init(.{
                    .xq = x.xq.facts(),
                    .w_q = x.wq.facts(),
                    .w_m = x.wm.facts(),
                    .xs = x.xs.facts(),
                    .ws = x.ws.facts(),
                    .tiles = x.tl.facts(),
                    .tile_meta = x.tm.facts(),
                    .rmap = x.rm.facts(),
                    .act_sw = x.out.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.REGDIR_S1_CONTRACT, .metal, &facts, max_tiles)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensorReadOnly(x.wq, comptime hc.common.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(x.wm, comptime hc.common.bufSlot(root, "w_m"));
                try enc.setTensorReadOnly(if (x.swap) x.ws else x.xs, comptime hc.common.bufSlot(root, "xs"));
                try enc.setTensorReadOnly(if (x.swap) x.xs else x.ws, comptime hc.common.bufSlot(root, "ws"));
                try enc.setTensorReadOnly(x.tl, comptime hc.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(x.tm, comptime hc.common.bufSlot(root, "tile_meta"));
                try enc.setTensorReadOnly(x.rm, comptime hc.common.bufSlot(root, "rmap"));
                try enc.setTensor(x.out, comptime hc.common.bufSlot(root, "act_sw"));
                const prm: nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS1Params = .{ .xs_rows = m_rows };
                try enc.setValue(nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS1Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ max_tiles, 16, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .xq = xq, .wq = wq, .wm = wm, .xs = xs, .ws = ws, .tl = tiles, .tm = tmeta, .rm = rmap, .out = out_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(out_ref, out_m, "c17.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx17,
            allocator,
            &ctx,
            "c17_drop_last_row",
            fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_fn,
            fusion_gen.nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16_metal_msl,
            .mlx_safe,
            "if (n_blk >= uint(INTER / INTER_TG) || tile_idx >= tile_cnt) return;",
            "if (n_blk >= uint(INTER / INTER_TG) || tile_idx + 1u >= tile_cnt) return;",
            out_ref,
            out_m,
            11 * 512,
            .{ .xq = xq, .wq = wq, .wm = wm, .xs = xs, .ws = ws, .tl = tiles, .tm = tmeta, .rm = rmap, .out = out_m.view, .swap = false },
            disp,
        );
    }

    // ── Core 18/18: Hint4lMoeRegdirectS2Core (L278: swap act_s<->ws_dn, drop last tile) ──
    {
        try arena.reset();
        const n_exp: u32 = 8;
        const n_tiles: u32 = 4;
        const max_tiles: u32 = 6;
        const pairs: u32 = n_tiles * 11;
        const aq = try arena.allocTensor(&.{ pairs, 512 }, .int8);
        const wq = try arena.allocTensor(&.{ n_exp, 2048, 256 }, .uint8);
        const wm = try arena.allocTensor(&.{ n_exp, 2048, 2 }, .uint64);
        const as = try allocPaddedTensor(&arena, &.{ 2, pairs }, .float32, @as(usize, n_exp) * 2048 * 2 * 4);
        const ws = try arena.allocTensor(&.{ n_exp, 2048, 2 }, .float32);
        const tiles = try arena.allocTensor(&.{ max_tiles, 4 }, .uint32);
        const tmeta = try arena.allocTensor(&.{4}, .uint32);
        const sp = try arena.allocTensor(&.{pairs}, .uint32);
        const sc = try arena.allocTensor(&.{pairs}, .bfloat16);
        fillI8(aq, rnd);
        fillU8(wq, rnd);
        fillU64(wm, rnd);
        fillF32(as, rnd, 0.01, 0.15);
        fillF32(ws, rnd, 0.01, 0.15);
        @memset(tiles.hostSlice(u32).?, 0);
        for (0..n_tiles) |ti| {
            tiles.hostSlice(u32).?[ti * 4 + 0] = @intCast(ti % n_exp);
            tiles.hostSlice(u32).?[ti * 4 + 1] = @intCast(ti * 11);
            tiles.hostSlice(u32).?[ti * 4 + 2] = 11;
        }
        tmeta.hostSlice(u32).?[0] = pairs;
        tmeta.hostSlice(u32).?[1] = n_tiles;
        tmeta.hostSlice(u32).?[2] = 0;
        tmeta.hostSlice(u32).?[3] = n_tiles;
        for (sp.hostSlice(u32).?, 0..) |*x, i| x.* = @intCast((i * 7 + 3) % pairs);
        fillBf16(sc, rnd, 1.0);
        const out_ref = try harness.allocGuardedTensor(&arena, &.{ pairs, 2048 }, .bfloat16, false);
        const out_m = try harness.allocGuardedTensor(&arena, &.{ pairs, 2048 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, .{
                .act_q = aq,
                .w_dn_q = wq,
                .w_dn_m = wm,
                .act_s = as,
                .ws_dn = ws,
                .tiles = tiles,
                .tile_meta = tmeta,
                .sorted_pair = sp,
                .scores = sc,
                .y2_sorted = out_ref.view,
                .max_tiles = max_tiles,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_hint4l_moe_regdirect_s2_sorted_bf16.single;
        const Ctx18 = struct { aq: qs.Tensor, wq: qs.Tensor, wm: qs.Tensor, as: qs.Tensor, ws: qs.Tensor, tl: qs.Tensor, tm: qs.Tensor, sp: qs.Tensor, sc: qs.Tensor, out: qs.Tensor, swap: bool };
        const disp = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, x: Ctx18) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.RegdirS2Arg).init(.{
                    .act_q = x.aq.facts(),
                    .w_dn_q = x.wq.facts(),
                    .w_dn_m = x.wm.facts(),
                    .act_s = x.as.facts(),
                    .ws_dn = x.ws.facts(),
                    .tiles = x.tl.facts(),
                    .tile_meta = x.tm.facts(),
                    .sorted_pair = x.sp.facts(),
                    .scores = x.sc.facts(),
                    .y2_sorted = x.out.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.REGDIR_S2_CONTRACT, .metal, &facts, max_tiles)).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(x.aq, comptime hc.common.bufSlot(root, "act_q"));
                try enc.setTensorReadOnly(x.wq, comptime hc.common.bufSlot(root, "w_dn_q"));
                try enc.setTensorReadOnly(x.wm, comptime hc.common.bufSlot(root, "w_dn_m"));
                try enc.setTensorReadOnly(if (x.swap) x.ws else x.as, comptime hc.common.bufSlot(root, "act_s"));
                try enc.setTensorReadOnly(if (x.swap) x.as else x.ws, comptime hc.common.bufSlot(root, "ws_dn"));
                try enc.setTensorReadOnly(x.tl, comptime hc.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(x.tm, comptime hc.common.bufSlot(root, "tile_meta"));
                try enc.setTensorReadOnly(x.sp, comptime hc.common.bufSlot(root, "sorted_pair"));
                try enc.setTensorReadOnly(x.sc, comptime hc.common.bufSlot(root, "scores"));
                try enc.setTensor(x.out, comptime hc.common.bufSlot(root, "y2_sorted"));
                const prm: nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS2Params = .{ .as_stride = pairs };
                try enc.setValue(nax_int8.legacy_moe_graphs.Hint4lMoeRegdirectS2Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ max_tiles, 32, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_msl,
            .math_mode = .mlx_safe,
        });
        try disp(&ctx, pso, .{ .aq = aq, .wq = wq, .wm = wm, .as = as, .ws = ws, .tl = tiles, .tm = tmeta, .sp = sp, .sc = sc, .out = out_m.view, .swap = true });
        try std.testing.expect((try harness.assertGuardedEqualAndUntouched(out_ref, out_m, "c18.swap")) > 0);
        try assertDroppedWriteCaught(
            Ctx18,
            allocator,
            &ctx,
            "c18_drop_last_row",
            fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_fn,
            fusion_gen.nax_int8_hint4l_moe_regdirect_s2_sorted_bf16_metal_msl,
            .mlx_safe,
            "if (n_blk >= uint(N_OUT / BN_TG) || tile_idx >= tile_cnt) return;",
            "if (n_blk >= uint(N_OUT / BN_TG) || tile_idx + 1u >= tile_cnt) return;",
            out_ref,
            out_m,
            11 * 2048,
            .{ .aq = aq, .wq = wq, .wm = wm, .as = as, .ws = ws, .tl = tiles, .tm = tmeta, .sp = sp, .sc = sc, .out = out_m.view, .swap = false },
            disp,
        );
    }

    std.debug.print("[PKG-D-MUTANTS-18CORES] 18/18 swapped-slot + 18/18 dropped-last-row + 4/4 dropped-last-col KILLED PASS\n", .{});
}

test "gpu-pkg-d-abba: paired A/B/B/A speed gate across all 29 legacy plugin rows vs verbatim v1" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD500_0005);
    const rnd = prng.random();
    const pair_lut_hdr = try buildH4lPairLutHeader(allocator);
    defer allocator.free(pair_lut_hdr);

    var tracker: harness.SpeedGateTracker = .{};

    // HC 17 rows
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 4, 4, true, false, true)).?;
        _ = tracker.recordRow(44, "tnx_hc_silu_rot_up_mix2_inj_bm4", "hc_silu_rot_up_mix2_inj_bm4_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 1, 1, true, false, true)).?;
        _ = tracker.recordRow(61, "tnx_hc_silu_rot_up_mix2_inj_bm1", "hc_silu_rot_up_mix2_inj_bm1_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 4, 2, true, false, true)).?;
        _ = tracker.recordRow(144, "tnx_hc_norm_rot_down_write_bm2", "hc_norm_rot_down_write_bm2_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 1, 1, true, false, true)).?;
        _ = tracker.recordRow(196, "tnx_hc_norm_rot_down_write_bm1", "hc_norm_rot_down_write_bm1_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 4, 4, false, false, true)).?;
        _ = tracker.recordRow(205, "tnx_hc_silu_rot_up_mix2_bm4", "hc_silu_rot_up_mix2_bm4_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 1, 1, false, false, true)).?;
        _ = tracker.recordRow(225, "tnx_hc_silu_rot_up_mix2_bm1", "hc_silu_rot_up_mix2_bm1_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 64, 16, true, false, true)).?;
        _ = tracker.recordRow(245, "tnx_hc_smallm_silu_quant_rf_inj_f16", "hc_smallm_silu_quant_rf_inj_f16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 64, 64, 16, false, true)).?;
        _ = tracker.recordRow(268, "tnx_hc_smallm_down_splitk_f16_bm64_sk16", "hc_smallm_down_splitk_f16_bm64", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 64, 64, 8, false, true)).?;
        _ = tracker.recordRow(269, "tnx_hc_smallm_down_splitk_f16_bm64_sk8", "hc_smallm_down_splitk_f16_bm64", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 128, false, true)).?;
        _ = tracker.recordRow(270, "tnx_hc_up_mix_prefill_from_h_db", "hc_up_mix_prefill_from_h_bn32_swz0", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, false, true, false, true)).?;
        _ = tracker.recordRow(280, "tnx_hc_smallm_norm_quant_inj", "hc_smallm_norm_quant_inj_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, true, false, false, true)).?;
        _ = tracker.recordRow(281, "tnx_hc_smallm_norm_quant_write", "hc_smallm_norm_quant_write_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, true, true, false, true)).?;
        _ = tracker.recordRow(282, "tnx_hc_smallm_norm_quant_write_inj", "hc_smallm_norm_quant_write_inj_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 64, 16, false, false, true)).?;
        _ = tracker.recordRow(283, "tnx_hc_smallm_silu_quant_rf_f16", "hc_smallm_silu_quant_rf_f16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 32, 32, 16, false, true)).?;
        _ = tracker.recordRow(307, "tnx_hc_smallm_down_splitk_f16_bm32_sk16", "hc_smallm_down_splitk_f16_bm32", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 4, 2, false, false, true)).?;
        _ = tracker.recordRow(346, "tnx_hc_norm_rot_down_bm2", "hc_norm_rot_down_bm2_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 1, 1, false, false, true)).?;
        _ = tracker.recordRow(749, "tnx_hc_norm_rot_down_bm1", "hc_norm_rot_down_bm1_bf16", t.v1_us, t.v2_us, 100);
    }

    // QSA 6 rows
    {
        const t = (try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 128, false, false, false, true)).?;
        _ = tracker.recordRow(222, "tnx_attn_prefill_qkv_prep", "qsa_attn_prefill_qkv_prep_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 2048, 512, 65, true, 0, .contig, true)).?;
        _ = tracker.recordRow(275, "tnx_qsa_tree_decode_parts", "qsa_tree_decode_parts_tree_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const tp = (try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 4, 4096, 8, 16384, false, true)).?;
        _ = tracker.recordRow(351, "tnx_qsa_select_split_local", "qsa_select_split_local_f32_t512_k512_d8", tp.local.v1_us, tp.local.v2_us, 100);
        _ = tracker.recordRow(352, "tnx_qsa_select_split_merge", "qsa_select_split_merge_f32_t1024_k512_d8", tp.merge.v1_us, tp.merge.v2_us, 100);
    }
    {
        const t = (try runQsaSmallSParts(allocator, &ctx, &arena, rnd, 16, 1024, 256, .contig, true)).?;
        _ = tracker.recordRow(353, "tnx_qsa_small_s_parts", "qsa_small_s_parts_bf16_nsg1_bk16_ns16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runQsaDenseCausalNaxI8Paired(allocator, &ctx, &arena, rnd, 64, 128, 64, false, true)).?;
        _ = tracker.recordRow(760, "tnx_qsa_dense_causal_nax_i8_paired", "qsa_dense_causal_nax_i8_paired_m0_bf16", t.v1_us, t.v2_us, 100);
    }

    // MoE 6 rows
    {
        const t = (try runHint4lRegdirectS1(allocator, &ctx, &arena, rnd, pair_lut_hdr, 64, 32, 34, false, true)).?;
        _ = tracker.recordRow(277, "hint4l_moe_regdirect_s1_swiglu", "nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHint4lRegdirectS2(allocator, &ctx, &arena, rnd, pair_lut_hdr, 32, 34, false, true)).?;
        _ = tracker.recordRow(278, "hint4l_moe_regdirect_s2_sorted", "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 64, false, true)).?;
        _ = tracker.recordRow(366, "hint8_moe_add_shared_gate", "nax_int8_moe_add_shared_gate_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeCoopStage1PreB256(allocator, &ctx, &arena, rnd, 24, 26, false, true)).?;
        _ = tracker.recordRow(367, "hint8_moe_coop_stage1_pre_b256", "nax_int8_moe_coop_stage1_pre_b256", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeGatherX(allocator, &ctx, &arena, rnd, 64, 512, false, true)).?;
        _ = tracker.recordRow(368, "hint8_moe_gather_x", "nax_int8_moe_gather_x_i8", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeSwigluQuant(allocator, &ctx, &arena, rnd, 512, false, true)).?;
        _ = tracker.recordRow(370, "hint8_moe_swiglu_quant", "nax_int8_moe_swiglu_quant_bf16", t.v1_us, t.v2_us, 100);
    }

    try tracker.finish(29, "pkg_d_29rows");
}
