// SPDX-License-Identifier: Apache-2.0
//! Shared Served-Dispatch GPU Gate Harness (Mutant Runner, Guarded Buffers, & Branch-Tracked Inputs).
//!
//! Single-owner test infrastructure shared across TurboNAX v2 per-row GPU verification gates:
//!   1. `GuardedTensor`: allocates `+ GUARD_ELEMS` tail elements filled with distinct V1/V2
//!      non-zero sentinels across all gate dtypes (`uint32`, `int32`, `bfloat16`, `float32`,
//!      `int8`, `uint8`), verifies bit-exact prefixes, verifies every unwritten logical slot stays
//!      at its sentinel, and verifies every guard tail stays untouched.
//!   2. Core-math GPU mutant runner (`MutantPatch`, `applyUniqueMutation`, `compileMutatedV2Pso`,
//!      `countStrictNonSentinelKills`, `verifyAllOutputsPositiveControl`, `runGpuMutantSuite`):
//!        - Rejects empty/no-op patches and requires `std.mem.count(u8, msl, needle) == 1`.
//!        - Requires an unmutated positive control checking ALL outputs (written prefix,
//!          unwritten logical slots, and guard tails) before running any mutant.
//!        - Counts a kill strictly on cells written by BOTH v1 (`!= V1_SENTINEL`) and the mutant
//!          (`!= V2_SENTINEL`) where the two values differ; a no-write / failed launch produces
//!          0 kills and fails with `error.MutantSurvived`.
//!   3. `BranchTracker(Enum)` + shared router-logit (`bf16`/`f32`) and route-index (`u32`)
//!      input generators & buffer auditors:
//!        - Generators plant every required edge branch without random-background dilution.
//!        - Auditors inspect the actual generated buffer (never trusting the generator blindly)
//!          to increment `BranchTracker` counts, and `assertAllReached` fails the gate if ANY
//!          branch count is `0`.
//!   4. Shared A/B/B/A median & speed-ratio classification (`< 0.95x` hard fail, `[0.95x, 0.98x)`
//!      warn without aborting Process 2, `>= 0.98x` pass).

const std = @import("std");
const qs = @import("quicksilver");

pub const GUARD_ELEMS: usize = 256;

pub const SENTINEL_U32_V1: u32 = 0x5A5A5A5A;
pub const SENTINEL_U32_V2: u32 = 0xA5A5A5A5;
pub const SENTINEL_I32_V1: i32 = @bitCast(SENTINEL_U32_V1);
pub const SENTINEL_I32_V2: i32 = @bitCast(SENTINEL_U32_V2);
pub const SENTINEL_BF16_V1: u16 = 0x5A5A;
pub const SENTINEL_BF16_V2: u16 = 0xA5A5;
// Distinct quiet-NaN bit patterns so any uninitialized float32 cell is unambiguous.
pub const SENTINEL_F32_BITS_V1: u32 = 0x7FC15A5A;
pub const SENTINEL_F32_BITS_V2: u32 = 0x7FC2A5A5;
pub const SENTINEL_U8_V1: u8 = 0x5A;
pub const SENTINEL_U8_V2: u8 = 0xA5;
pub const SENTINEL_I8_V1: i8 = @bitCast(SENTINEL_U8_V1);
pub const SENTINEL_I8_V2: i8 = @bitCast(SENTINEL_U8_V2);

pub const ABBA_WARMUP: usize = 2;
pub const ABBA_ROUNDS: usize = 3;
pub const ABBA_ITERS_PER_ROUND: usize = 7;
pub const ABBA_CALLS_PER_ARM: usize = ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2; // 42 calls/arm

pub const SpeedClass = enum {
    pass,
    warn_under_098,
    fail_under_095,
};

pub fn classifySpeedRatio(ratio: f64) SpeedClass {
    if (ratio < 0.95) return .fail_under_095;
    if (ratio < 0.98) return .warn_under_098;
    return .pass;
}

pub fn medianUs(samples: []f64) f64 {
    std.debug.assert(samples.len > 0);
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    if (samples.len % 2 == 1) return samples[mid];
    return 0.5 * (samples[mid - 1] + samples[mid]);
}

pub fn splitmix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return 0x7FC0;
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn fillDeterministicBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = f32ToBf16Bits(u * scale);
    }
}

pub fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = u * scale;
    }
}

// ============================================================================
// 1. Guarded Buffers, Bitwise Comparisons, & Unwritten-Slot Verification
// ============================================================================

pub const GuardedTensor = struct {
    raw: qs.Tensor,
    view: qs.Tensor,
    elems: usize,
    dtype: qs.DType,
    is_v2: bool,

    pub fn resetSentinel(self: GuardedTensor) !void {
        switch (self.dtype) {
            .bfloat16 => @memset(self.raw.hostSlice(u16).?, if (self.is_v2) SENTINEL_BF16_V2 else SENTINEL_BF16_V1),
            .uint32 => @memset(self.raw.hostSlice(u32).?, if (self.is_v2) SENTINEL_U32_V2 else SENTINEL_U32_V1),
            .int32 => @memset(self.raw.hostSlice(i32).?, if (self.is_v2) SENTINEL_I32_V2 else SENTINEL_I32_V1),
            .float32 => @memset(self.raw.hostSlice(u32).?, if (self.is_v2) SENTINEL_F32_BITS_V2 else SENTINEL_F32_BITS_V1),
            .int8 => @memset(self.raw.hostSlice(i8).?, if (self.is_v2) SENTINEL_I8_V2 else SENTINEL_I8_V1),
            .uint8 => @memset(self.raw.hostSlice(u8).?, if (self.is_v2) SENTINEL_U8_V2 else SENTINEL_U8_V1),
            else => return error.UnsupportedDType,
        }
    }
};

pub fn allocGuardedTensor(
    arena: *qs.Arena,
    logical_shape: []const i32,
    dtype: qs.DType,
    is_v2: bool,
) !GuardedTensor {
    var elems: usize = 1;
    for (logical_shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const total = elems + GUARD_ELEMS;
    const raw = try arena.allocTensor(&.{@intCast(total)}, dtype);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), logical_shape, dtype);
    view.owner = raw.owner;
    const gt: GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dtype,
        .is_v2 = is_v2,
    };
    try gt.resetSentinel();
    return gt;
}

pub fn checkGuardTailSlice(comptime T: type, full_raw: []const T, logical_elems: usize, sentinel: T) !void {
    if (full_raw.len < logical_elems) return error.GuardTailCorrupted;
    for (full_raw[logical_elems..]) |v| {
        if (v != sentinel) return error.GuardTailCorrupted;
    }
}

pub fn assertGuardTailUntouched(gt: GuardedTensor) !void {
    switch (gt.dtype) {
        .bfloat16 => try checkGuardTailSlice(u16, gt.raw.hostSlice(u16).?, gt.elems, if (gt.is_v2) SENTINEL_BF16_V2 else SENTINEL_BF16_V1),
        .uint32 => try checkGuardTailSlice(u32, gt.raw.hostSlice(u32).?, gt.elems, if (gt.is_v2) SENTINEL_U32_V2 else SENTINEL_U32_V1),
        .int32 => try checkGuardTailSlice(i32, gt.raw.hostSlice(i32).?, gt.elems, if (gt.is_v2) SENTINEL_I32_V2 else SENTINEL_I32_V1),
        .float32 => try checkGuardTailSlice(u32, gt.raw.hostSlice(u32).?, gt.elems, if (gt.is_v2) SENTINEL_F32_BITS_V2 else SENTINEL_F32_BITS_V1),
        .int8 => try checkGuardTailSlice(i8, gt.raw.hostSlice(i8).?, gt.elems, if (gt.is_v2) SENTINEL_I8_V2 else SENTINEL_I8_V1),
        .uint8 => try checkGuardTailSlice(u8, gt.raw.hostSlice(u8).?, gt.elems, if (gt.is_v2) SENTINEL_U8_V2 else SENTINEL_U8_V1),
        else => return error.UnsupportedDType,
    }
}

pub fn compareSlicesPrefixAndUnwritten(
    comptime T: type,
    v1_raw: []const T,
    v2_raw: []const T,
    logical_elems: usize,
    written_elems: usize,
    v1_sentinel: T,
    v2_sentinel: T,
    label: []const u8,
) !usize {
    if (written_elems > logical_elems) return error.InvalidWrittenLength;
    if (v1_raw.len < logical_elems or v2_raw.len < logical_elems) return error.GuardTailCorrupted;
    var mis: usize = 0;
    for (0..written_elems) |idx| {
        if (v1_raw[idx] != v2_raw[idx]) {
            if (mis < 3) {
                std.debug.print("  [MISMATCH {s}] idx={d} v1={any} v2={any}\n", .{ label, idx, v1_raw[idx], v2_raw[idx] });
            }
            mis += 1;
        }
    }
    for (written_elems..logical_elems) |idx| {
        if (v1_raw[idx] != v1_sentinel or v2_raw[idx] != v2_sentinel) {
            std.debug.print(
                "  [UNWRITTEN-SLOT {s}] idx={d} v1={any} (want {any}) v2={any} (want {any})\n",
                .{ label, idx, v1_raw[idx], v1_sentinel, v2_raw[idx], v2_sentinel },
            );
            return error.UnwrittenLogicalSlotModified;
        }
    }
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, v2_raw, logical_elems, v2_sentinel);
    return mis;
}

pub fn compareSlicesMaskedAndUnwritten(
    comptime T: type,
    v1_raw: []const T,
    v2_raw: []const T,
    logical_elems: usize,
    written_mask: []const bool,
    v1_sentinel: T,
    v2_sentinel: T,
    label: []const u8,
) !usize {
    if (written_mask.len != logical_elems) return error.InvalidWrittenMask;
    if (v1_raw.len < logical_elems or v2_raw.len < logical_elems) return error.GuardTailCorrupted;
    var mis: usize = 0;
    for (0..logical_elems) |idx| {
        if (written_mask[idx]) {
            if (v1_raw[idx] != v2_raw[idx]) {
                if (mis < 3) {
                    std.debug.print("  [MISMATCH {s}] idx={d} v1={any} v2={any}\n", .{ label, idx, v1_raw[idx], v2_raw[idx] });
                }
                mis += 1;
            }
        } else {
            if (v1_raw[idx] != v1_sentinel or v2_raw[idx] != v2_sentinel) {
                std.debug.print(
                    "  [UNWRITTEN-SLOT {s}] idx={d} v1={any} (want {any}) v2={any} (want {any})\n",
                    .{ label, idx, v1_raw[idx], v1_sentinel, v2_raw[idx], v2_sentinel },
                );
                return error.UnwrittenLogicalSlotModified;
            }
        }
    }
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, v2_raw, logical_elems, v2_sentinel);
    return mis;
}

pub fn assertGuardedEqualAndUntouched(
    a: GuardedTensor,
    b: GuardedTensor,
    label: []const u8,
) !usize {
    return assertPrefixAndUnwrittenSentinels(a, b, a.elems, label);
}

pub fn assertPrefixAndUnwrittenSentinels(
    v1: GuardedTensor,
    v2: GuardedTensor,
    written_elems: usize,
    label: []const u8,
) !usize {
    if (v1.elems != v2.elems or v1.dtype != v2.dtype) return error.GuardedShapeMismatch;
    if (v1.is_v2 or !v2.is_v2) return error.GuardedArmMismatch;
    return switch (v1.dtype) {
        .bfloat16 => compareSlicesPrefixAndUnwritten(u16, v1.raw.hostSlice(u16).?, v2.raw.hostSlice(u16).?, v1.elems, written_elems, SENTINEL_BF16_V1, SENTINEL_BF16_V2, label),
        .uint32 => compareSlicesPrefixAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_elems, SENTINEL_U32_V1, SENTINEL_U32_V2, label),
        .int32 => compareSlicesPrefixAndUnwritten(i32, v1.raw.hostSlice(i32).?, v2.raw.hostSlice(i32).?, v1.elems, written_elems, SENTINEL_I32_V1, SENTINEL_I32_V2, label),
        .float32 => compareSlicesPrefixAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_elems, SENTINEL_F32_BITS_V1, SENTINEL_F32_BITS_V2, label),
        .int8 => compareSlicesPrefixAndUnwritten(i8, v1.raw.hostSlice(i8).?, v2.raw.hostSlice(i8).?, v1.elems, written_elems, SENTINEL_I8_V1, SENTINEL_I8_V2, label),
        .uint8 => compareSlicesPrefixAndUnwritten(u8, v1.raw.hostSlice(u8).?, v2.raw.hostSlice(u8).?, v1.elems, written_elems, SENTINEL_U8_V1, SENTINEL_U8_V2, label),
        else => error.UnsupportedDType,
    };
}

pub fn assertMaskedAndUnwrittenSentinels(
    v1: GuardedTensor,
    v2: GuardedTensor,
    written_mask: []const bool,
    label: []const u8,
) !usize {
    if (v1.elems != v2.elems or v1.dtype != v2.dtype) return error.GuardedShapeMismatch;
    if (v1.is_v2 or !v2.is_v2) return error.GuardedArmMismatch;
    return switch (v1.dtype) {
        .bfloat16 => compareSlicesMaskedAndUnwritten(u16, v1.raw.hostSlice(u16).?, v2.raw.hostSlice(u16).?, v1.elems, written_mask, SENTINEL_BF16_V1, SENTINEL_BF16_V2, label),
        .uint32 => compareSlicesMaskedAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_mask, SENTINEL_U32_V1, SENTINEL_U32_V2, label),
        .int32 => compareSlicesMaskedAndUnwritten(i32, v1.raw.hostSlice(i32).?, v2.raw.hostSlice(i32).?, v1.elems, written_mask, SENTINEL_I32_V1, SENTINEL_I32_V2, label),
        .float32 => compareSlicesMaskedAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_mask, SENTINEL_F32_BITS_V1, SENTINEL_F32_BITS_V2, label),
        .int8 => compareSlicesMaskedAndUnwritten(i8, v1.raw.hostSlice(i8).?, v2.raw.hostSlice(i8).?, v1.elems, written_mask, SENTINEL_I8_V1, SENTINEL_I8_V2, label),
        .uint8 => compareSlicesMaskedAndUnwritten(u8, v1.raw.hostSlice(u8).?, v2.raw.hostSlice(u8).?, v1.elems, written_mask, SENTINEL_U8_V1, SENTINEL_U8_V2, label),
        else => error.UnsupportedDType,
    };
}

// ============================================================================
// 2. Core-Math GPU Mutant Runner (Strict count == 1, Positive Control, Non-Sentinel Kills)
// ============================================================================

/// Allowed core-math / control-flow mutation site classes (final-store-only needles are excluded).
pub const MutantSiteClass = enum {
    tie_break,
    reduction,
    rounding,
    threshold,
    bounds,
    stride,
    indexing,
    quantization,
    sign_or_scale,
};

pub const MutantPatch = struct {
    name: []const u8,
    site_class: MutantSiteClass,
    needle: []const u8,
    replacement: []const u8,
};

pub const StrictKillReport = struct {
    strict_kills: usize = 0,
    mut_written_cells: usize = 0,
    v1_written_mut_dropped: usize = 0,
};

/// Applies a single core-math mutation to `msl_source`, failing if `needle` is empty,
/// identical to `replacement`, missing (`0` hits), or ambiguous (`> 1` hits).
pub fn applyUniqueMutation(
    allocator: std.mem.Allocator,
    msl_source: []const u8,
    patch: MutantPatch,
) ![]u8 {
    if (patch.needle.len == 0) return error.EmptyMutantNeedle;
    if (std.mem.eql(u8, patch.needle, patch.replacement)) return error.MutantNoOpReplacement;
    const hits = std.mem.count(u8, msl_source, patch.needle);
    if (hits == 0) {
        std.debug.print("[MUTANT {s}] FAIL: needle not found in shader source\n", .{patch.name});
        return error.MutantNeedleNotFound;
    }
    if (hits != 1) {
        std.debug.print("[MUTANT {s}] FAIL: needle matched {d} times (must be exactly 1)\n", .{ patch.name, hits });
        return error.MutantNeedleAmbiguous;
    }
    const pos = std.mem.indexOf(u8, msl_source, patch.needle).?;
    const out = try allocator.alloc(u8, msl_source.len - patch.needle.len + patch.replacement.len);
    @memcpy(out[0..pos], msl_source[0..pos]);
    @memcpy(out[pos .. pos + patch.replacement.len], patch.replacement);
    @memcpy(out[pos + patch.replacement.len ..], msl_source[pos + patch.needle.len ..]);
    return out;
}

pub fn compileMutatedV2Pso(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    patch: MutantPatch,
) !qs.Pipeline {
    const mutated = try applyUniqueMutation(allocator, msl_source, patch);
    defer allocator.free(mutated);
    return ctx.pipelines.getOrCompile(ctx.dev, mutated, fn_name_z, math_mode);
}

/// Counts kills strictly on cells written by BOTH v1 (`va != v1_sentinel`) and the mutant
/// (`vb != v2_sentinel`) where `va != vb`, while asserting guard tails are untouched.
/// A silent no-write / failed launch leaves `vb == v2_sentinel` everywhere and yields `strict_kills == 0`.
pub fn countStrictKillsSlice(
    comptime T: type,
    v1_raw: []const T,
    mut_raw: []const T,
    logical_elems: usize,
    v1_sentinel: T,
    v2_sentinel: T,
) !StrictKillReport {
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, mut_raw, logical_elems, v2_sentinel);
    var rep: StrictKillReport = .{};
    for (0..logical_elems) |i| {
        const va = v1_raw[i];
        const vb = mut_raw[i];
        const v1_w = (va != v1_sentinel);
        const mut_w = (vb != v2_sentinel);
        if (mut_w) rep.mut_written_cells += 1;
        if (v1_w and mut_w and va != vb) {
            rep.strict_kills += 1;
        } else if (v1_w and !mut_w) {
            rep.v1_written_mut_dropped += 1;
        }
    }
    return rep;
}

pub fn countStrictNonSentinelKills(v1_out: GuardedTensor, mut_out: GuardedTensor) !StrictKillReport {
    if (v1_out.elems != mut_out.elems or v1_out.dtype != mut_out.dtype) return error.GuardedShapeMismatch;
    if (v1_out.is_v2 or !mut_out.is_v2) return error.GuardedArmMismatch;
    return switch (v1_out.dtype) {
        .bfloat16 => countStrictKillsSlice(u16, v1_out.raw.hostSlice(u16).?, mut_out.raw.hostSlice(u16).?, v1_out.elems, SENTINEL_BF16_V1, SENTINEL_BF16_V2),
        .uint32 => countStrictKillsSlice(u32, v1_out.raw.hostSlice(u32).?, mut_out.raw.hostSlice(u32).?, v1_out.elems, SENTINEL_U32_V1, SENTINEL_U32_V2),
        .int32 => countStrictKillsSlice(i32, v1_out.raw.hostSlice(i32).?, mut_out.raw.hostSlice(i32).?, v1_out.elems, SENTINEL_I32_V1, SENTINEL_I32_V2),
        .float32 => countStrictKillsSlice(u32, v1_out.raw.hostSlice(u32).?, mut_out.raw.hostSlice(u32).?, v1_out.elems, SENTINEL_F32_BITS_V1, SENTINEL_F32_BITS_V2),
        .int8 => countStrictKillsSlice(i8, v1_out.raw.hostSlice(i8).?, mut_out.raw.hostSlice(i8).?, v1_out.elems, SENTINEL_I8_V1, SENTINEL_I8_V2),
        .uint8 => countStrictKillsSlice(u8, v1_out.raw.hostSlice(u8).?, mut_out.raw.hostSlice(u8).?, v1_out.elems, SENTINEL_U8_V1, SENTINEL_U8_V2),
        else => error.UnsupportedDType,
    };
}

pub const OutputPair = struct {
    name: []const u8,
    v1: GuardedTensor,
    v2: GuardedTensor,
    /// When set, checks `0..written_elems` bit-exact and `written_elems..elems` still at sentinels.
    written_elems: ?usize = null,
    /// When set, checks `written_mask[i] == true` bit-exact and `false` still at sentinels.
    written_mask: ?[]const bool = null,
};

pub fn resetAllV2Outputs(outputs: []const OutputPair) !void {
    for (outputs) |out| try out.v2.resetSentinel();
}

/// Verifies every output in `outputs` matches v1 bit-for-bit on written cells and leaves every
/// unwritten logical slot and guard tail untouched at its distinct sentinel.
pub fn verifyAllOutputsPositiveControl(outputs: []const OutputPair, label: []const u8) !void {
    if (outputs.len == 0) return error.EmptyOutputList;
    for (outputs) |out| {
        const mis = if (out.written_mask) |mask|
            try assertMaskedAndUnwrittenSentinels(out.v1, out.v2, mask, out.name)
        else if (out.written_elems) |we|
            try assertPrefixAndUnwrittenSentinels(out.v1, out.v2, we, out.name)
        else
            try assertGuardedEqualAndUntouched(out.v1, out.v2, out.name);
        if (mis != 0) {
            std.debug.print("[POSITIVE-CTRL {s}] FAIL: output '{s}' had {d} mismatches\n", .{ label, out.name, mis });
            return error.PositiveControlMismatch;
        }
    }
}

pub const MutantExpectation = struct {
    patch: MutantPatch,
    /// Output indices in `outputs` whose sum of strict non-sentinel kills must be `>= min_kills`.
    killed_outputs: []const usize,
    /// Minimum required strict non-sentinel kills across `killed_outputs` (must be >= 1).
    min_kills: usize = 1,
    /// Output indices that must remain 0-mismatch bit-exact (and guard-untouched) under this mutant.
    unchanged_outputs: []const usize = &.{},
};

/// Evaluates strict non-sentinel kills on `killed_outputs`, 0-mismatch preservation on
/// `unchanged_outputs`, and untouched guard tails on EVERY output in `outputs`.
pub fn evaluateMutantOutputs(
    outputs: []const OutputPair,
    exp: MutantExpectation,
) !StrictKillReport {
    if (exp.killed_outputs.len == 0 or exp.min_kills == 0) return error.InvalidMutantExpectation;
    var agg: StrictKillReport = .{};
    for (exp.killed_outputs) |idx| {
        if (idx >= outputs.len) return error.InvalidMutantExpectation;
        const rep = try countStrictNonSentinelKills(outputs[idx].v1, outputs[idx].v2);
        agg.strict_kills += rep.strict_kills;
        agg.mut_written_cells += rep.mut_written_cells;
        agg.v1_written_mut_dropped += rep.v1_written_mut_dropped;
    }
    for (exp.unchanged_outputs) |idx| {
        if (idx >= outputs.len) return error.InvalidMutantExpectation;
        const out = outputs[idx];
        const mis = if (out.written_mask) |mask|
            try assertMaskedAndUnwrittenSentinels(out.v1, out.v2, mask, out.name)
        else if (out.written_elems) |we|
            try assertPrefixAndUnwrittenSentinels(out.v1, out.v2, we, out.name)
        else
            try assertGuardedEqualAndUntouched(out.v1, out.v2, out.name);
        if (mis != 0) {
            std.debug.print("[MUTANT {s}] FAIL: expected unchanged output '{s}' had {d} mismatches\n", .{ exp.patch.name, out.name, mis });
            return error.UnexpectedMutantSideEffect;
        }
    }
    for (outputs) |out| {
        try assertGuardTailUntouched(out.v1);
        try assertGuardTailUntouched(out.v2);
    }
    if (agg.mut_written_cells == 0 or agg.strict_kills < exp.min_kills) {
        std.debug.print(
            "[MUTANT {s} ({s})] FAIL: strict_kills={d} (need >= {d}), mut_written={d}, dropped={d}\n",
            .{ exp.patch.name, @tagName(exp.patch.site_class), agg.strict_kills, exp.min_kills, agg.mut_written_cells, agg.v1_written_mut_dropped },
        );
        return error.MutantSurvived;
    }
    return agg;
}

/// Runs the mandatory all-output unmutated positive control followed by every core-math mutant
/// case through `dispatch_fn(ctx, pso, user_ctx)`.
pub fn runGpuMutantSuite(
    comptime UserCtx: type,
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    label: []const u8,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    outputs: []const OutputPair,
    cases: []const MutantExpectation,
    user_ctx: UserCtx,
    dispatch_fn: *const fn (*qs.Context, qs.Pipeline, UserCtx) anyerror!void,
) !void {
    if (cases.len == 0) return error.EmptyMutantSuite;

    // 1. Mandatory all-output positive control with the unmutated v2 PSO.
    const ctrl_pso = try ctx.pipelines.getOrCompile(ctx.dev, msl_source, fn_name_z, math_mode);
    try resetAllV2Outputs(outputs);
    try dispatch_fn(ctx, ctrl_pso, user_ctx);
    try verifyAllOutputsPositiveControl(outputs, label);

    // 2. Compiled core-math GPU mutants (each needle unique: count == 1; strict non-sentinel kills).
    for (cases) |c| {
        const mut_pso = try compileMutatedV2Pso(allocator, ctx, fn_name_z, msl_source, math_mode, c.patch);
        try resetAllV2Outputs(outputs);
        try dispatch_fn(ctx, mut_pso, user_ctx);
        _ = try evaluateMutantOutputs(outputs, c);
    }
}

// ============================================================================
// 3. Branch-Coverage Tracker & Shared Input Generators / Buffer Auditors
// ============================================================================

pub fn BranchTracker(comptime E: type) type {
    const field_names = @typeInfo(E).@"enum".field_names;
    return struct {
        const Self = @This();
        pub const NUM_BRANCHES: usize = field_names.len;
        counts: [NUM_BRANCHES]usize = @splat(0),

        pub fn record(self: *Self, b: E) void {
            self.counts[@intFromEnum(b)] += 1;
        }

        pub fn recordN(self: *Self, b: E, n: usize) void {
            self.counts[@intFromEnum(b)] += n;
        }

        pub fn get(self: *const Self, b: E) usize {
            return self.counts[@intFromEnum(b)];
        }

        pub fn merge(self: *Self, other: Self) void {
            for (&self.counts, other.counts) |*dst, src| dst.* += src;
        }

        pub fn assertAllReached(self: *const Self, label: []const u8) !void {
            var missing: usize = 0;
            inline for (field_names, 0..) |fname, i| {
                if (self.counts[i] == 0) {
                    std.debug.print("[GATE-BRANCH] FAIL ({s}): branch '{s}' reached 0 times\n", .{ label, fname });
                    missing += 1;
                }
            }
            if (missing > 0) return error.UncoveredGateBranch;
        }

        pub fn assertRequiredReached(self: *const Self, label: []const u8, required: []const E) !void {
            var missing: usize = 0;
            for (required) |b| {
                if (self.get(b) == 0) {
                    std.debug.print("[GATE-BRANCH] FAIL ({s}): required branch '{s}' reached 0 times\n", .{ label, @tagName(b) });
                    missing += 1;
                }
            }
            if (missing > 0) return error.UncoveredGateBranch;
        }
    };
}

pub const RouterLogitBranch = enum {
    normal_spread,
    exact_tie_top_k,
    extreme_negative_tie,
    neg_inf_clamp_tail,
    all_nan_clamp,
    boundary_expert_zero,
    boundary_expert_last,
};

pub const RouterFillMode = enum {
    recorded_with_ties,
    adversarial_all_edges,
};

/// Audits a `bf16` router logits buffer (`[m_rows, ne]`) and records ONLY branches genuinely
/// present in the buffer into `tracker`.
pub fn auditRouterLogitsBf16(
    logits: []const u16,
    m_rows: usize,
    ne: usize,
    nk: usize,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(logits.len >= m_rows * ne and ne >= nk and nk >= 1);
    for (0..m_rows) |r| {
        const row = logits[r * ne .. (r + 1) * ne];
        var nan_cnt: usize = 0;
        var neg_inf_cnt: usize = 0;
        var fin_cnt: usize = 0;
        var max_v: f32 = -std.math.inf(f32);
        var min_v: f32 = std.math.inf(f32);
        for (row) |bits| {
            const v = bf16BitsToF32(bits);
            if (std.math.isNan(v)) {
                nan_cnt += 1;
            } else if (std.math.isNegativeInf(v)) {
                neg_inf_cnt += 1;
            } else {
                fin_cnt += 1;
                if (v > max_v) max_v = v;
                if (v < min_v) min_v = v;
            }
        }
        if (nan_cnt == ne) {
            tracker.record(.all_nan_clamp);
            continue;
        }
        if (neg_inf_cnt > 0 and fin_cnt < nk) {
            tracker.record(.neg_inf_clamp_tail);
        }
        if (fin_cnt == ne and max_v == min_v and max_v <= -40.0) {
            tracker.record(.extreme_negative_tie);
        }
        if (fin_cnt == ne and max_v > min_v + 1.0) {
            tracker.record(.normal_spread);
        }
        if (fin_cnt > 0) {
            var tie_at_max: usize = 0;
            for (row) |bits| {
                const v = bf16BitsToF32(bits);
                if (!std.math.isNan(v) and v == max_v) tie_at_max += 1;
            }
            if (tie_at_max >= 4) tracker.record(.exact_tie_top_k);
            if (!std.math.isNan(bf16BitsToF32(row[0])) and bf16BitsToF32(row[0]) == max_v) {
                tracker.record(.boundary_expert_zero);
            }
            if (!std.math.isNan(bf16BitsToF32(row[ne - 1])) and bf16BitsToF32(row[ne - 1]) == max_v) {
                tracker.record(.boundary_expert_last);
            }
        }
    }
}

/// Audits an `f32` router logits buffer (`[m_rows, ne]`) and records ONLY branches genuinely
/// present in the buffer into `tracker`.
pub fn auditRouterLogitsF32(
    logits: []const f32,
    m_rows: usize,
    ne: usize,
    nk: usize,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(logits.len >= m_rows * ne and ne >= nk and nk >= 1);
    for (0..m_rows) |r| {
        const row = logits[r * ne .. (r + 1) * ne];
        var nan_cnt: usize = 0;
        var neg_inf_cnt: usize = 0;
        var fin_cnt: usize = 0;
        var max_v: f32 = -std.math.inf(f32);
        var min_v: f32 = std.math.inf(f32);
        for (row) |v| {
            if (std.math.isNan(v)) {
                nan_cnt += 1;
            } else if (std.math.isNegativeInf(v)) {
                neg_inf_cnt += 1;
            } else {
                fin_cnt += 1;
                if (v > max_v) max_v = v;
                if (v < min_v) min_v = v;
            }
        }
        if (nan_cnt == ne) {
            tracker.record(.all_nan_clamp);
            continue;
        }
        if (neg_inf_cnt > 0 and fin_cnt < nk) {
            tracker.record(.neg_inf_clamp_tail);
        }
        if (fin_cnt == ne and max_v == min_v and max_v <= -40.0) {
            tracker.record(.extreme_negative_tie);
        }
        if (fin_cnt == ne and max_v > min_v + 1.0) {
            tracker.record(.normal_spread);
        }
        if (fin_cnt > 0) {
            var tie_at_max: usize = 0;
            for (row) |v| {
                if (!std.math.isNan(v) and v == max_v) tie_at_max += 1;
            }
            if (tie_at_max >= 4) tracker.record(.exact_tie_top_k);
            if (!std.math.isNan(row[0]) and row[0] == max_v) {
                tracker.record(.boundary_expert_zero);
            }
            if (!std.math.isNan(row[ne - 1]) and row[ne - 1] == max_v) {
                tracker.record(.boundary_expert_last);
            }
        }
    }
}

/// Fills `[m_rows, ne]` bf16 router logits and updates `tracker` by auditing the resulting buffer.
pub fn fillRouterLogitsBf16(
    dst: []u16,
    m_rows: usize,
    ne: usize,
    nk: usize,
    seed: u64,
    mode: RouterFillMode,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(dst.len >= m_rows * ne and ne >= 64 and nk >= 1);
    fillDeterministicBf16(dst[0 .. m_rows * ne], seed, 4.0);
    switch (mode) {
        .recorded_with_ties => {
            // Row 0: 4-way exact tie at 9.5 across distinct lanes including expert 0 and expert NE-1
            // (kills tie-break mutants), plus 4 sub-dominant experts at 4.25 (> background max 4.0,
            // exp(-5.25) ~= 0.00525 so per-step bf16 addition absorbs each small weight while f32
            // sum advances by > 1 bf16 ULP — guaranteed to kill bf16-rounding mutants even at M=1).
            const tie_val = f32ToBf16Bits(9.5);
            const sub_val = f32ToBf16Bits(4.25);
            dst[0] = tie_val;
            dst[17] = tie_val;
            dst[49] = tie_val;
            dst[ne - 1] = tie_val;
            dst[3] = sub_val;
            dst[21] = sub_val;
            dst[88 % ne] = sub_val;
            dst[140 % ne] = sub_val;
        },
        .adversarial_all_edges => {
            // Row 0: all-equal -50.0 (extreme negative, 256-way tie -> lowest IDs 0..NK-1).
            @memset(dst[0..ne], f32ToBf16Bits(-50.0));
            // Row 1: (NE - 6) experts at -inf + 6 finite experts -> tail slots clamp to NE-1.
            if (m_rows >= 2) {
                const neg_inf_bf16: u16 = 0xFF80;
                @memset(dst[ne .. 2 * ne], neg_inf_bf16);
                dst[ne + 5] = f32ToBf16Bits(1.0);
                dst[ne + 40] = f32ToBf16Bits(2.0);
                dst[ne + 100 % ne] = f32ToBf16Bits(3.0);
                dst[ne + 150 % ne] = f32ToBf16Bits(4.0);
                dst[ne + 200 % ne] = f32ToBf16Bits(5.0);
                dst[ne + (ne - 2)] = f32ToBf16Bits(6.0);
            }
            // Row 2: all NaN (0x7FC0) -> every slot clamps to NE-1.
            if (m_rows >= 3) {
                const qnan_bf16: u16 = 0x7FC0;
                @memset(dst[2 * ne .. 3 * ne], qnan_bf16);
            }
            // Row 3: 4-way exact tie at 3.5 (with normal spread across other rows).
            if (m_rows >= 4) {
                const tie_val = f32ToBf16Bits(3.5);
                dst[3 * ne + 0] = tie_val;
                dst[3 * ne + 17] = tie_val;
                dst[3 * ne + 49] = tie_val;
                dst[3 * ne + (ne - 1)] = tie_val;
            }
        },
    }
    auditRouterLogitsBf16(dst, m_rows, ne, nk, tracker);
}

/// Fills `[m_rows, ne]` f32 router logits and updates `tracker` by auditing the resulting buffer.
pub fn fillRouterLogitsF32(
    dst: []f32,
    m_rows: usize,
    ne: usize,
    nk: usize,
    seed: u64,
    mode: RouterFillMode,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(dst.len >= m_rows * ne and ne >= 64 and nk >= 1);
    fillDeterministicF32(dst[0 .. m_rows * ne], seed, 4.0);
    switch (mode) {
        .recorded_with_ties => {
            dst[0] = 9.5;
            dst[17] = 9.5;
            dst[49] = 9.5;
            dst[ne - 1] = 9.5;
            dst[3] = 4.25;
            dst[21] = 4.25;
            dst[88 % ne] = 4.25;
            dst[140 % ne] = 4.25;
        },
        .adversarial_all_edges => {
            @memset(dst[0..ne], -50.0);
            if (m_rows >= 2) {
                @memset(dst[ne .. 2 * ne], -std.math.inf(f32));
                dst[ne + 5] = 1.0;
                dst[ne + 40] = 2.0;
                dst[ne + 100 % ne] = 3.0;
                dst[ne + 150 % ne] = 4.0;
                dst[ne + 200 % ne] = 5.0;
                dst[ne + (ne - 2)] = 6.0;
            }
            if (m_rows >= 3) {
                @memset(dst[2 * ne .. 3 * ne], std.math.nan(f32));
            }
            if (m_rows >= 4) {
                dst[3 * ne + 0] = 3.5;
                dst[3 * ne + 17] = 3.5;
                dst[3 * ne + 49] = 3.5;
                dst[3 * ne + (ne - 1)] = 3.5;
            }
        },
    }
    auditRouterLogitsF32(dst, m_rows, ne, nk, tracker);
}

pub const RouteIndsBranch = enum {
    expert_zero_active,
    expert_last_active,
    expert_last_hot,
    all_experts_active,
    hot_exact_thresh,
    cold_exact_thresh_m1,
    count_tie_distinct_exp,
    single_full_tile,
    multi_tile_two,
    multi_tile_three_plus,
    oob_small_p,
    oob_large_p,
};

pub const RouteIndsConfig = struct {
    e_cnt: u32 = 256,
    hot_thresh: u32 = 4,
    tile_bm: u32 = 64,
    seed: u64 = 0,
};

fn isReservedExpert(cand: u32, reserved: []const u32) bool {
    for (reserved) |r| {
        if (cand == r) return true;
    }
    return false;
}

fn nextUnreservedExpert(raw: u32, e_cnt: u32, reserved: []const u32) u32 {
    var cand = raw % e_cnt;
    var steps: u32 = 0;
    while (isReservedExpert(cand, reserved) and steps < e_cnt) : (steps += 1) {
        cand = (cand + 1) % e_cnt;
    }
    return cand;
}

/// Audits a `u32` routing expert-index buffer against `cfg` and records ONLY branches genuinely
/// present in the buffer into `tracker`.
pub fn auditRouteInds(
    inds: []const u32,
    cfg: RouteIndsConfig,
    tracker: *BranchTracker(RouteIndsBranch),
) void {
    std.debug.assert(cfg.e_cnt >= 1 and cfg.e_cnt <= 256 and cfg.tile_bm >= 1 and cfg.hot_thresh >= 1);
    var hist: [256]u32 = @splat(0);
    var oob_cnt: usize = 0;
    for (inds) |ex| {
        if (ex < cfg.e_cnt) {
            hist[ex] += 1;
        } else {
            oob_cnt += 1;
        }
    }
    if (hist[0] > 0) tracker.record(.expert_zero_active);
    if (hist[cfg.e_cnt - 1] > 0) tracker.record(.expert_last_active);
    if (hist[cfg.e_cnt - 1] >= cfg.hot_thresh) tracker.record(.expert_last_hot);

    var active: u32 = 0;
    var has_hot_exact = false;
    var has_cold_m1 = false;
    var has_single_tile = false;
    var has_two_tile = false;
    var has_three_tile = false;
    for (0..cfg.e_cnt) |e| {
        const c = hist[e];
        if (c > 0) active += 1;
        if (c == cfg.hot_thresh) has_hot_exact = true;
        if (c == cfg.hot_thresh - 1) has_cold_m1 = true;
        if (c == cfg.tile_bm) has_single_tile = true;
        if (c > cfg.tile_bm and c <= 2 * cfg.tile_bm) has_two_tile = true;
        if (c > 2 * cfg.tile_bm) has_three_tile = true;
    }
    if (active == cfg.e_cnt) tracker.record(.all_experts_active);
    if (has_hot_exact) tracker.record(.hot_exact_thresh);
    if (has_cold_m1) tracker.record(.cold_exact_thresh_m1);
    if (has_single_tile) tracker.record(.single_full_tile);
    if (has_two_tile) tracker.record(.multi_tile_two);
    if (has_three_tile) tracker.record(.multi_tile_three_plus);

    // Check for at least one exact count tie (>= 2) across distinct active experts.
    var has_tie = false;
    outer: for (0..cfg.e_cnt) |a| {
        if (hist[a] < 2) continue;
        for (a + 1..cfg.e_cnt) |b| {
            if (hist[a] == hist[b]) {
                has_tie = true;
                break :outer;
            }
        }
    }
    if (has_tie) tracker.record(.count_tie_distinct_exp);

    if (oob_cnt > 0) {
        if (inds.len < cfg.e_cnt) {
            tracker.record(.oob_small_p);
        } else {
            tracker.record(.oob_large_p);
        }
    }
}

/// Fills a `u32` routing expert-index buffer across the full `0..e_cnt-1` range (never truncating
/// with `r % 251`), keeping planted boundary experts (`hot_thresh`, `hot_thresh - 1`, count ties,
/// 1/2/3-tile hot experts, expert `0` and `e_cnt - 1`, and OOB IDs) strictly undiluted by the
/// background fill, then audits the resulting buffer into `tracker`.
pub fn fillRouteInds(
    dst: []u32,
    cfg: RouteIndsConfig,
    tracker: *BranchTracker(RouteIndsBranch),
) void {
    const p = dst.len;
    const e_cnt = cfg.e_cnt;
    const last_e = e_cnt - 1;
    std.debug.assert(e_cnt >= 32 and e_cnt <= 256 and p >= 1);

    if (p == 1) {
        dst[0] = last_e;
        auditRouteInds(dst, cfg, tracker);
        return;
    }
    if (p == 2) {
        dst[0] = last_e;
        dst[1] = e_cnt;
        auditRouteInds(dst, cfg, tracker);
        return;
    }

    // Reserve planted IDs so background random fill NEVER dilutes exact threshold / tie counts.
    const exp_hot_exact: u32 = 11;
    const exp_cold_m1: u32 = 13;
    const exp_tie_a: u32 = 20;
    const exp_tie_b: u32 = 25;
    const exp_single_tile: u32 = 7;
    const exp_two_tile: u32 = 0;
    const exp_three_tile: u32 = last_e;

    const min_for_full_large: usize = @as(usize, e_cnt) +
        @as(usize, cfg.hot_thresh) + @as(usize, cfg.hot_thresh - 1) +
        @as(usize, cfg.tile_bm) + @as(usize, cfg.tile_bm + 1) + @as(usize, 2 * cfg.tile_bm + 7) + 16;

    if (p >= min_for_full_large) {
        // Large P: EVERY expert 0..E-1 active, PLUS exact undiluted hot_thresh, hot_thresh-1,
        // 1-tile, 2-tile, 3-tile (on expert E-1), count tie (20 & 25), and 2 OOB IDs.
        const reserved = [_]u32{ exp_two_tile, exp_single_tile, exp_hot_exact, exp_cold_m1, exp_tie_a, exp_tie_b, exp_three_tile };
        for (0..e_cnt) |e| dst[e] = @intCast(e);
        var pos: usize = e_cnt;

        // Each expert already has count 1 from the 0..E-1 prefix; add (target - 1) more.
        const add_3t = 2 * cfg.tile_bm + 7 - 1; // 3 tiles on expert E-1 (also >= hot_thresh)
        for (0..add_3t) |_| {
            dst[pos] = exp_three_tile;
            pos += 1;
        }
        const add_1t = cfg.tile_bm - 1; // exact 1 full tile on expert 7
        for (0..add_1t) |_| {
            dst[pos] = exp_single_tile;
            pos += 1;
        }
        const add_2t = cfg.tile_bm; // exact tile_bm + 1 (2 tiles) on expert 0
        for (0..add_2t) |_| {
            dst[pos] = exp_two_tile;
            pos += 1;
        }
        const add_hot = cfg.hot_thresh - 1; // exact hot_thresh on expert 11
        for (0..add_hot) |_| {
            dst[pos] = exp_hot_exact;
            pos += 1;
        }
        if (cfg.hot_thresh >= 2) {
            const add_cold = cfg.hot_thresh - 2; // exact hot_thresh - 1 on expert 13
            for (0..add_cold) |_| {
                dst[pos] = exp_cold_m1;
                pos += 1;
            }
        }
        // Count tie: experts 20 and 25 both get count = 6 (add 5 each).
        for (0..5) |_| {
            dst[pos] = exp_tie_b;
            pos += 1;
        }
        for (0..5) |_| {
            dst[pos] = exp_tie_a;
            pos += 1;
        }
        while (pos + 2 < p) : (pos += 1) {
            const raw: u32 = @intCast(splitmix64(cfg.seed ^ (@as(u64, p) * 131 +% @as(u64, pos))));
            dst[pos] = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        dst[p - 2] = 9999;
        dst[p - 1] = e_cnt;
    } else if (p >= 512) {
        // Medium-large P (512..min_for_full_large-1): all E experts active + 1-tile + 2-tile +
        // expert E-1 hot + OOB IDs, with exact tie/threshold when room allows.
        const reserved = [_]u32{ exp_two_tile, exp_single_tile, exp_hot_exact, exp_cold_m1, exp_tie_a, exp_tie_b, exp_three_tile };
        for (0..e_cnt) |e| dst[e] = @intCast(e);
        var pos: usize = e_cnt;
        const add_e_last: usize = @min(@as(usize, cfg.tile_bm), (p - 2 - pos) / 3);
        for (0..add_e_last) |_| {
            dst[pos] = exp_three_tile;
            pos += 1;
        }
        if (pos + cfg.tile_bm - 1 + 2 <= p) {
            for (0..cfg.tile_bm - 1) |_| {
                dst[pos] = exp_single_tile;
                pos += 1;
            }
        }
        if (pos + cfg.tile_bm + 2 <= p) {
            for (0..cfg.tile_bm) |_| {
                dst[pos] = exp_two_tile;
                pos += 1;
            }
        }
        if (pos + cfg.hot_thresh - 1 + 2 <= p) {
            for (0..cfg.hot_thresh - 1) |_| {
                dst[pos] = exp_hot_exact;
                pos += 1;
            }
        }
        if (cfg.hot_thresh >= 2 and pos + cfg.hot_thresh - 2 + 2 <= p) {
            for (0..cfg.hot_thresh - 2) |_| {
                dst[pos] = exp_cold_m1;
                pos += 1;
            }
        }
        if (pos + 10 + 2 <= p) {
            for (0..5) |_| {
                dst[pos] = exp_tie_b;
                pos += 1;
            }
            for (0..5) |_| {
                dst[pos] = exp_tie_a;
                pos += 1;
            }
        }
        while (pos + 2 < p) : (pos += 1) {
            const raw: u32 = @intCast(splitmix64(cfg.seed ^ (@as(u64, p) * 131 +% @as(u64, pos))));
            dst[pos] = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        dst[p - 2] = 9999;
        dst[p - 1] = e_cnt;
    } else if (p >= 256) {
        // Recorded P=256..511: exact planted boundary experts so every mutant is guaranteed killed!
        const reserved = [_]u32{ exp_two_tile, exp_hot_exact, exp_cold_m1, exp_tie_a, exp_tie_b, exp_three_tile };
        for (dst, 0..) |*slot, i| {
            const raw: u32 = @intCast(splitmix64(cfg.seed ^ (@as(u64, p) * 97 +% @as(u64, i))));
            slot.* = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        var pos: usize = 0;
        const e_last_c: usize = @min(@as(usize, cfg.tile_bm + 1), p / 3);
        for (0..e_last_c) |_| {
            dst[pos] = exp_three_tile;
            pos += 1;
        }
        if (pos + cfg.hot_thresh + 2 <= p) {
            for (0..cfg.hot_thresh) |_| {
                dst[pos] = exp_hot_exact;
                pos += 1;
            }
        }
        if (cfg.hot_thresh >= 2 and pos + cfg.hot_thresh - 1 + 2 <= p) {
            for (0..cfg.hot_thresh - 1) |_| {
                dst[pos] = exp_cold_m1;
                pos += 1;
            }
        }
        if (pos + 12 + 2 <= p) {
            for (0..6) |_| {
                dst[pos] = exp_tie_b;
                pos += 1;
            }
            for (0..6) |_| {
                dst[pos] = exp_tie_a;
                pos += 1;
            }
        }
        if (pos + 2 + 2 <= p) {
            dst[pos] = exp_two_tile;
            pos += 1;
        }
        dst[p - 2] = 9999;
        dst[p - 1] = e_cnt;
    } else {
        // Small P (< 256): full 0..E-1 range, expert 0 and E-1 active, hot/cold threshold when
        // P fits, count tie, and 2 OOB IDs.
        const reserved = [_]u32{ exp_two_tile, exp_hot_exact, exp_cold_m1, exp_tie_a, exp_tie_b, exp_three_tile };
        for (dst, 0..) |*slot, i| {
            const raw: u32 = @intCast(splitmix64(cfg.seed ^ (@as(u64, p) * 101 +% @as(u64, i))));
            slot.* = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        if (p >= 20) {
            var pos: usize = 0;
            const hot_c: usize = @min(@as(usize, cfg.hot_thresh + 1), p / 4);
            for (0..hot_c) |_| {
                dst[pos] = exp_three_tile;
                pos += 1;
            }
            if (pos + cfg.hot_thresh + 2 <= p) {
                for (0..cfg.hot_thresh) |_| {
                    dst[pos] = exp_hot_exact;
                    pos += 1;
                }
            }
            if (cfg.hot_thresh >= 2 and pos + cfg.hot_thresh - 1 + 2 <= p) {
                for (0..cfg.hot_thresh - 1) |_| {
                    dst[pos] = exp_cold_m1;
                    pos += 1;
                }
            }
            if (pos + 4 + 2 <= p) {
                dst[pos] = exp_tie_b;
                dst[pos + 1] = exp_tie_b;
                dst[pos + 2] = exp_two_tile;
                dst[pos + 3] = exp_two_tile;
            }
            dst[p - 2] = 9999;
            dst[p - 1] = e_cnt;
        }
    }

    auditRouteInds(dst, cfg, tracker);
}

// ============================================================================
// 4. Host Unit Tests (Negative & Positive Proofs for Every Failure Mode)
// ============================================================================

test "host: applyUniqueMutation enforces count == 1 and rejects empty or no-op patches" {
    const allocator = std.testing.allocator;
    const src = "const uint a = x + 1u;\nconst uint b = y + 1u;\nconst uint c = z * 2u;\n";

    // Unique match succeeds cleanly.
    const ok = try applyUniqueMutation(allocator, src, .{
        .name = "unique_mul",
        .site_class = .stride,
        .needle = "z * 2u",
        .replacement = "z * 4u",
    });
    defer allocator.free(ok);
    try std.testing.expect(std.mem.indexOf(u8, ok, "z * 4u") != null);
    try std.testing.expect(std.mem.indexOf(u8, ok, "z * 2u") == null);

    // 0 hits fails with MutantNeedleNotFound.
    try std.testing.expectError(error.MutantNeedleNotFound, applyUniqueMutation(allocator, src, .{
        .name = "missing",
        .site_class = .bounds,
        .needle = "does_not_exist",
        .replacement = "x",
    }));

    // 2 hits fails with MutantNeedleAmbiguous.
    try std.testing.expectError(error.MutantNeedleAmbiguous, applyUniqueMutation(allocator, src, .{
        .name = "ambiguous",
        .site_class = .indexing,
        .needle = "+ 1u",
        .replacement = "+ 2u",
    }));

    // Empty needle fails.
    try std.testing.expectError(error.EmptyMutantNeedle, applyUniqueMutation(allocator, src, .{
        .name = "empty",
        .site_class = .rounding,
        .needle = "",
        .replacement = "x",
    }));

    // Identical replacement fails.
    try std.testing.expectError(error.MutantNoOpReplacement, applyUniqueMutation(allocator, src, .{
        .name = "noop",
        .site_class = .tie_break,
        .needle = "z * 2u",
        .replacement = "z * 2u",
    }));
}

test "host: countStrictKillsSlice rejects no-write sentinel launches and counts only real diffs" {
    var v1: [4 + 4]u32 = .{ 10, 20, SENTINEL_U32_V1, 40, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var mut_nowrite: [4 + 4]u32 = .{ SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };

    // A mutant that never writes output leaves V2 sentinels everywhere -> 0 strict kills!
    const r0 = try countStrictKillsSlice(u32, &v1, &mut_nowrite, 4, SENTINEL_U32_V1, SENTINEL_U32_V2);
    try std.testing.expectEqual(@as(usize, 0), r0.strict_kills);
    try std.testing.expectEqual(@as(usize, 0), r0.mut_written_cells);
    try std.testing.expectEqual(@as(usize, 3), r0.v1_written_mut_dropped);

    // A mutant that writes a real distinct value on index 1, matches index 0, drops index 3,
    // and writes index 2 (where v1 did NOT write) -> strictly 1 kill!
    var mut_real: [4 + 4]u32 = .{ 10, 99, 77, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };
    const r1 = try countStrictKillsSlice(u32, &v1, &mut_real, 4, SENTINEL_U32_V1, SENTINEL_U32_V2);
    try std.testing.expectEqual(@as(usize, 1), r1.strict_kills);
    try std.testing.expectEqual(@as(usize, 3), r1.mut_written_cells);
    try std.testing.expectEqual(@as(usize, 1), r1.v1_written_mut_dropped);

    // Corrupted guard tail fails loudly.
    mut_real[5] = 123;
    try std.testing.expectError(
        error.GuardTailCorrupted,
        countStrictKillsSlice(u32, &v1, &mut_real, 4, SENTINEL_U32_V1, SENTINEL_U32_V2),
    );
}

test "host: prefix and masked unwritten-slot checks catch unwritten writes and guard corruption" {
    var v1: [4 + 4]u32 = .{ 1, 2, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var v2: [4 + 4]u32 = .{ 1, 2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };

    // Clean prefix + untouched unwritten slots + untouched guard tail -> 0 mismatches.
    try std.testing.expectEqual(@as(usize, 0), try compareSlicesPrefixAndUnwritten(u32, &v1, &v2, 4, 2, SENTINEL_U32_V1, SENTINEL_U32_V2, "clean"));

    // Writing into an unwritten logical slot fails loudly.
    v2[2] = 0;
    try std.testing.expectError(
        error.UnwrittenLogicalSlotModified,
        compareSlicesPrefixAndUnwritten(u32, &v1, &v2, 4, 2, SENTINEL_U32_V1, SENTINEL_U32_V2, "dirty_unwritten"),
    );
    v2[2] = SENTINEL_U32_V2;

    // Masked check for sparse OOB slots: indices {0, 2} written, {1, 3} unwritten.
    const mask = [_]bool{ true, false, true, false };
    var mv1: [4 + 2]u32 = .{ 5, SENTINEL_U32_V1, 9, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var mv2: [4 + 2]u32 = .{ 5, SENTINEL_U32_V2, 9, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };
    try std.testing.expectEqual(@as(usize, 0), try compareSlicesMaskedAndUnwritten(u32, &mv1, &mv2, 4, &mask, SENTINEL_U32_V1, SENTINEL_U32_V2, "masked_clean"));

    mv2[3] = 42;
    try std.testing.expectError(
        error.UnwrittenLogicalSlotModified,
        compareSlicesMaskedAndUnwritten(u32, &mv1, &mv2, 4, &mask, SENTINEL_U32_V1, SENTINEL_U32_V2, "masked_dirty"),
    );
    mv2[3] = SENTINEL_U32_V2;
    mv1[5] = 0;
    try std.testing.expectError(
        error.GuardTailCorrupted,
        compareSlicesMaskedAndUnwritten(u32, &mv1, &mv2, 4, &mask, SENTINEL_U32_V1, SENTINEL_U32_V2, "masked_guard"),
    );
}

test "host: BranchTracker fails at zero and shared router/route generators reach every branch" {
    // 1. Zero-count failure proof.
    var empty_rt: BranchTracker(RouterLogitBranch) = .{};
    empty_rt.record(.normal_spread);
    try std.testing.expectError(error.UncoveredGateBranch, empty_rt.assertAllReached("empty_check"));

    // 2. Shared bf16 router logit generator reaches ALL 7 branches (verified by buffer audit).
    var bf_tracker: BranchTracker(RouterLogitBranch) = .{};
    var bf_buf: [5 * 256]u16 = undefined;
    fillRouterLogitsBf16(&bf_buf, 5, 256, 8, 1234, .adversarial_all_edges, &bf_tracker);
    try bf_tracker.assertAllReached("router_bf16_all");

    // Prove recorded_with_ties row 0 diverges between sequential bf16 sum and f32 sum even at M=1.
    var rec_bf_tracker: BranchTracker(RouterLogitBranch) = .{};
    var rec_bf_buf: [256]u16 = undefined;
    fillRouterLogitsBf16(&rec_bf_buf, 1, 256, 8, 999, .recorded_with_ties, &rec_bf_tracker);
    var rec_sum_exp: f32 = 0.0;
    for (rec_bf_buf) |b| rec_sum_exp += @exp(bf16BitsToF32(b) - 9.5);
    const inv_se: f32 = 1.0 / rec_sum_exp;
    const top8_idx = [8]usize{ 0, 17, 49, 255, 3, 21, 88, 140 };
    var tot_bf: f32 = 0.0;
    var tot_f32: f32 = 0.0;
    for (top8_idx) |idx| {
        const w = bf16BitsToF32(f32ToBf16Bits(@exp(bf16BitsToF32(rec_bf_buf[idx]) - 9.5) * inv_se));
        tot_bf = bf16BitsToF32(f32ToBf16Bits(tot_bf + w));
        tot_f32 += w;
    }
    try std.testing.expect(f32ToBf16Bits(tot_bf) != f32ToBf16Bits(tot_f32));

    // 3. Shared f32 router logit generator reaches ALL 7 branches (verified by buffer audit).
    var f32_tracker: BranchTracker(RouterLogitBranch) = .{};
    var f32_buf: [5 * 256]f32 = undefined;
    fillRouterLogitsF32(&f32_buf, 5, 256, 8, 5678, .adversarial_all_edges, &f32_tracker);
    try f32_tracker.assertAllReached("router_f32_all");

    // 4. Shared route-index generator reaches ALL 12 branches for BOTH hybrid (th=4, bm=64)
    //    and prefill par (th=64, bm=32) without background dilution!
    const configs = [_]RouteIndsConfig{
        .{ .e_cnt = 256, .hot_thresh = 4, .tile_bm = 64, .seed = 101 },
        .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 32, .seed = 202 },
    };
    const ps = [_]usize{ 1, 2, 31, 99, 255, 256, 512, 1024, 2048, 4096 };
    const allocator = std.testing.allocator;
    for (configs) |cfg| {
        var ind_tracker: BranchTracker(RouteIndsBranch) = .{};
        for (ps) |p| {
            const buf = try allocator.alloc(u32, p);
            defer allocator.free(buf);
            fillRouteInds(buf, cfg, &ind_tracker);
        }
        try ind_tracker.assertAllReached("route_inds_all");
    }
}

test "host: classifySpeedRatio enforces 0.95x hard fail and 0.98x warn band" {
    try std.testing.expectEqual(SpeedClass.fail_under_095, classifySpeedRatio(0.949));
    try std.testing.expectEqual(SpeedClass.warn_under_098, classifySpeedRatio(0.950));
    try std.testing.expectEqual(SpeedClass.warn_under_098, classifySpeedRatio(0.979));
    try std.testing.expectEqual(SpeedClass.pass, classifySpeedRatio(0.980));
    try std.testing.expectEqual(SpeedClass.pass, classifySpeedRatio(1.154));
}
