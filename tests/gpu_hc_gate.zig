// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate for `turbonax_hc`.
//!
//! Covers all 29 recorded served Qwen4 Hyper-Connection (HC) pipeline rows across all 5 target
//! kernels directly from `tests/generated_served_dispatch_table.zig` (101,135 / 108,282 = 93.4%
//! of all served HC calls, including 100% of single-stream prefill `m=17786` and single-stream
//! decode/verify `m=1..8`):
//!   1. `tnx_hc_l1_fast[_write]` (`HC_MODE 18`, 8 rows: L4, L58, L82, L106, L197, L218, L295, L748)
//!   2. `tnx_hc_silu_rot_up_mix2_u2v[_inj]` (`HC_MODE 17 U2V=3`, 16 rows: `BM=1..8 x {no_inj, inj}`)
//!   3. `tnx_hc15_norm_[write_]down_silu_quant_rf_prefill_split_inj_f16` (`HC_MODE 15`, 2 rows: L133, L298)
//!   4. `tnx_hc_silu_quant_rf_part_inj_f16` (`HC_MODE 5`, 1 row: L130)
//!   5. `tnx_hc_up_mix_prefill_from_h` (`HC_MODE 6 FROM_H=1`, 2 rows: L131 `BN=128 SWZ=1`, L252 `BN=32 SWZ=0`)
//!
//! For EVERY covered HC row:
//!   - Compiles verbatim v1 via `qs.custom_kernel.generateSource` over `src/qwen4/hc.metal`,
//!     asserting `gen.fn_name_z == row.pipeline` (exact recorded pipeline identity).
//!   - Runs v1 and v2 into distinct-sentinel guarded outputs (`0x5A5A` vs `0xA5A5` for bf16/f16,
//!     `0x5A` vs `0xA5` for i8, `0x5A5A5A5A` vs `0xA5A5A5A5` for f32), asserts 0-ULP bit-exact
//!     equality across ALL output tensors and untouched guard tails (`+256` elements).
//!   - Runs independent pure-Zig `f64` oracles for both the full Decode HC pipeline (`L1 + L2`)
//!     and the full Prefill HC pipeline (`PrefillDown + SiluQuantRfPart + UpMixPrefillFromH`).
//!   - Compiles and kills real GPU v2 kernel-source mutants across all 5 cores.
//!   - When `run_timing == true`, runs paired interleaved `A/B/B/A` (42 timed calls/arm) and
//!     reports per-shape, per-row, and count-weighted ratios.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");
const v1_hc_src = @embedFile("v1_hc_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");
const v1_sign_lut = @import("v1_sign_lut");

const SENTINEL_BF16_V1: u16 = 0x5A5A;
const SENTINEL_BF16_V2: u16 = 0xA5A5;
const SENTINEL_F16_V1: u16 = 0x5A5A;
const SENTINEL_F16_V2: u16 = 0xA5A5;
const SENTINEL_I8_V1: i8 = 0x5A;
const SENTINEL_I8_V2: i8 = -91; // 0xA5
const SENTINEL_F32_V1: u32 = 0x5A5A5A5A;
const SENTINEL_F32_V2: u32 = 0xA5A5A5A5;
const GUARD_ELEMS: usize = 256;

const ABBA_WARMUP: usize = 2;
const ABBA_ROUNDS: usize = 3;
const ABBA_ITERS_PER_ROUND: usize = 7;
const ABBA_CALLS_PER_ARM: usize = ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2; // 42 timed calls/arm

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7fff +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

fn fillDeterministicBf16Scale(dst: []u16, seed: u64, scale: f32) void {
    var st = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const val: f32 = ((u / 32768.0) - 1.0) * scale;
        elem.* = f32ToBf16Bits(val);
    }
}

fn fillDeterministicF16Scale(dst: []u16, seed: u64, scale: f32) void {
    var st = seed +% 0xD1B54A32D192ED03;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const val: f32 = ((u / 32768.0) - 1.0) * scale;
        elem.* = f32ToF16Bits(val);
    }
}

fn fillDeterministicI8(dst: []i8, seed: u64) void {
    var st = seed +% 0xBF58476D1CE4E5B9;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x94D049BB133111EB;
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        elem.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillDeterministicF32Range(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var st = seed +% 0x94D049BB133111EB;
    const span = hi - lo;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = lo + (u / 65535.0) * span;
    }
}

const GuardedTensor = struct {
    view: qs.Tensor,
    raw: qs.Tensor,
    elems: usize,
};

fn allocGuardedTensor(
    arena: *qs.Arena,
    shape: []const i32,
    dtype: qs.DType,
    is_v2: bool,
) !GuardedTensor {
    var elems: usize = 1;
    for (shape) |d| elems *= @intCast(d);
    const total_i: i32 = @intCast(elems + GUARD_ELEMS);
    const raw = try arena.allocTensor(&.{total_i}, dtype);
    switch (dtype) {
        .bfloat16 => @memset(raw.hostSlice(u16).?, if (is_v2) SENTINEL_BF16_V2 else SENTINEL_BF16_V1),
        .float16 => @memset(raw.hostSlice(u16).?, if (is_v2) SENTINEL_F16_V2 else SENTINEL_F16_V1),
        .int8 => @memset(raw.hostSlice(i8).?, if (is_v2) SENTINEL_I8_V2 else SENTINEL_I8_V1),
        .float32 => @memset(raw.hostSlice(u32).?, if (is_v2) SENTINEL_F32_V2 else SENTINEL_F32_V1),
        else => return error.UnsupportedDType,
    }
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), shape, dtype);
    view.owner = raw.owner;
    return .{ .view = view, .raw = raw, .elems = elems };
}

fn assertGuardedEqualAndUntouched(a: GuardedTensor, b: GuardedTensor, dtype: qs.DType, label: []const u8) !usize {
    try std.testing.expectEqual(a.elems, b.elems);
    var mismatches: usize = 0;
    switch (dtype) {
        .bfloat16 => {
            const sa = a.view.hostSlice(u16).?;
            const sb = b.view.hostSlice(u16).?;
            for (sa, sb, 0..) |va, vb, i| {
                if (va != vb) {
                    if (mismatches < 4) {
                        std.debug.print("  [MISMATCH {s}] idx={d} v1=0x{x:0>4} ({d:.6}) v2=0x{x:0>4} ({d:.6})\n", .{
                            label, i, va, bf16BitsToF32(va), vb, bf16BitsToF32(vb),
                        });
                    }
                    mismatches += 1;
                }
            }
            for (a.raw.hostSlice(u16).?[a.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V1, v);
            for (b.raw.hostSlice(u16).?[b.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);
        },
        .float16 => {
            const sa = a.view.hostSlice(u16).?;
            const sb = b.view.hostSlice(u16).?;
            for (sa, sb, 0..) |va, vb, i| {
                if (va != vb) {
                    if (mismatches < 4) {
                        std.debug.print("  [MISMATCH {s}] idx={d} v1=0x{x:0>4} ({d:.6}) v2=0x{x:0>4} ({d:.6})\n", .{
                            label, i, va, f16BitsToF32(va), vb, f16BitsToF32(vb),
                        });
                    }
                    mismatches += 1;
                }
            }
            for (a.raw.hostSlice(u16).?[a.elems..]) |v| try std.testing.expectEqual(SENTINEL_F16_V1, v);
            for (b.raw.hostSlice(u16).?[b.elems..]) |v| try std.testing.expectEqual(SENTINEL_F16_V2, v);
        },
        .int8 => {
            const sa = a.view.hostSlice(i8).?;
            const sb = b.view.hostSlice(i8).?;
            for (sa, sb, 0..) |va, vb, i| {
                if (va != vb) {
                    if (mismatches < 4) {
                        std.debug.print("  [MISMATCH {s}] idx={d} v1={d} v2={d}\n", .{ label, i, va, vb });
                    }
                    mismatches += 1;
                }
            }
            for (a.raw.hostSlice(i8).?[a.elems..]) |v| try std.testing.expectEqual(SENTINEL_I8_V1, v);
            for (b.raw.hostSlice(i8).?[b.elems..]) |v| try std.testing.expectEqual(SENTINEL_I8_V2, v);
        },
        .float32 => {
            const sa = a.view.hostSlice(u32).?;
            const sb = b.view.hostSlice(u32).?;
            for (sa, sb, 0..) |va, vb, i| {
                if (va != vb) {
                    if (mismatches < 4) {
                        std.debug.print("  [MISMATCH {s}] idx={d} v1=0x{x:0>8} ({d:.6}) v2=0x{x:0>8} ({d:.6})\n", .{
                            label, i, va, @as(f32, @bitCast(va)), vb, @as(f32, @bitCast(vb)),
                        });
                    }
                    mismatches += 1;
                }
            }
            for (a.raw.hostSlice(u32).?[a.elems..]) |v| try std.testing.expectEqual(SENTINEL_F32_V1, v);
            for (b.raw.hostSlice(u32).?[b.elems..]) |v| try std.testing.expectEqual(SENTINEL_F32_V2, v);
        },
        else => return error.UnsupportedDType,
    }
    return mismatches;
}

fn countNonSentinelMutantKills(
    v1_out: GuardedTensor,
    mut_out: GuardedTensor,
    dtype: qs.DType,
) !usize {
    try std.testing.expectEqual(v1_out.elems, mut_out.elems);
    var kills: usize = 0;
    switch (dtype) {
        .bfloat16 => {
            const sa = v1_out.view.hostSlice(u16).?;
            const sb = mut_out.view.hostSlice(u16).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_BF16_V1 and vb != SENTINEL_BF16_V2 and va != vb) kills += 1;
            }
            for (v1_out.raw.hostSlice(u16).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V1, v);
            for (mut_out.raw.hostSlice(u16).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);
        },
        .float16 => {
            const sa = v1_out.view.hostSlice(u16).?;
            const sb = mut_out.view.hostSlice(u16).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_F16_V1 and vb != SENTINEL_F16_V2 and va != vb) kills += 1;
            }
            for (v1_out.raw.hostSlice(u16).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_F16_V1, v);
            for (mut_out.raw.hostSlice(u16).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_F16_V2, v);
        },
        .int8 => {
            const sa = v1_out.view.hostSlice(i8).?;
            const sb = mut_out.view.hostSlice(i8).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_I8_V1 and vb != SENTINEL_I8_V2 and va != vb) kills += 1;
            }
            for (v1_out.raw.hostSlice(i8).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_I8_V1, v);
            for (mut_out.raw.hostSlice(i8).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_I8_V2, v);
        },
        .float32 => {
            const sa = v1_out.view.hostSlice(u32).?;
            const sb = mut_out.view.hostSlice(u32).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_F32_V1 and vb != SENTINEL_F32_V2 and va != vb) kills += 1;
            }
            for (v1_out.raw.hostSlice(u32).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_F32_V1, v);
            for (mut_out.raw.hostSlice(u32).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_F32_V2, v);
        },
        else => return error.UnsupportedDType,
    }
    return kills;
}

fn compileMutatedV2Pso(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const hits = std.mem.count(u8, msl_source, needle);
    if (hits != 1) return error.NonUniqueMutantAnchor;
    const mut_src = try std.mem.replaceOwned(u8, allocator, msl_source, needle, replacement);
    defer allocator.free(mut_src);
    return try ctx.pipelines.getOrCompile(ctx.dev, mut_src, fn_name_z, math_mode);
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn isHcFamily(f: table.Family) bool {
    return switch (f) {
        .hc_l1_fast,
        .hc_l2_u2v,
        .hc_prefill_down,
        .hc_silu_quant_rf_part,
        .hc_up_mix_prefill_from_h,
        => true,
        else => false,
    };
}

pub const ABBA_HARD_FLOOR: f64 = 0.95;
pub const ABBA_WARN_FLOOR: f64 = 0.98;

pub const AbbaRowVerdict = enum {
    pass,
    warn_under_98,
    fail_under_95,

    pub fn label(self: AbbaRowVerdict) []const u8 {
        return switch (self) {
            .pass => "PASS",
            .warn_under_98 => "WARN(<0.98x)",
            .fail_under_95 => "FAIL(<0.95x)",
        };
    }
};

pub const AbbaRowRecord = struct {
    record_line: u32,
    v1_us: f64,
    v2_us: f64,
    weight: f64,

    pub fn ratio(self: AbbaRowRecord) f64 {
        return self.v1_us / self.v2_us;
    }

    pub fn verdict(self: AbbaRowRecord) AbbaRowVerdict {
        if (!std.math.isFinite(self.v1_us) or !std.math.isFinite(self.v2_us) or self.v1_us <= 0.0 or self.v2_us <= 0.0) {
            return .fail_under_95;
        }
        const r = self.ratio();
        if (!std.math.isFinite(r) or r < ABBA_HARD_FLOOR) return .fail_under_95;
        if (r < ABBA_WARN_FLOOR) return .warn_under_98;
        return .pass;
    }
};

pub const AbbaGateSummary = struct {
    total_rows: usize,
    warn_rows: usize,
    failed_rows: usize,
    weighted_ratio: f64,
};

/// Evaluates every per-row A/B/B/A ratio and fails closed (`error.SpeedRegressionBelowFloor`)
/// whenever ANY single row falls below `0.95x`, regardless of count-weighted average.
pub fn enforceAbbaGateRows(rows: []const AbbaRowRecord) error{SpeedRegressionBelowFloor}!AbbaGateSummary {
    var w1: f64 = 0.0;
    var w2: f64 = 0.0;
    var warn_rows: usize = 0;
    var failed_rows: usize = 0;
    for (rows) |rec| {
        w1 += rec.v1_us * rec.weight;
        w2 += rec.v2_us * rec.weight;
        switch (rec.verdict()) {
            .pass => {},
            .warn_under_98 => warn_rows += 1,
            .fail_under_95 => failed_rows += 1,
        }
    }
    if (failed_rows > 0) return error.SpeedRegressionBelowFloor;
    return .{
        .total_rows = rows.len,
        .warn_rows = warn_rows,
        .failed_rows = failed_rows,
        .weighted_ratio = if (w2 > 0.0) w1 / w2 else 0.0,
    };
}

pub fn runHcHostContractTests() !void {
    // Self-test: ABBA gate MUST fail closed when ANY single row is <0.95x even if weighted average is >1.05x!
    {
        const one_slow_row = [_]AbbaRowRecord{
            .{ .record_line = 4, .v1_us = 30.0, .v2_us = 25.0, .weight = 50000.0 }, // 1.20x
            .{ .record_line = 48, .v1_us = 37.6, .v2_us = 40.0, .weight = 100.0 }, // 0.94x (< 0.95x)
        };
        try std.testing.expectError(error.SpeedRegressionBelowFloor, enforceAbbaGateRows(&one_slow_row));
        try std.testing.expectEqual(AbbaRowVerdict.fail_under_95, one_slow_row[1].verdict());
        try std.testing.expectEqualStrings("FAIL(<0.95x)", one_slow_row[1].verdict().label());

        const warn_only_rows = [_]AbbaRowRecord{
            .{ .record_line = 4, .v1_us = 30.0, .v2_us = 27.0, .weight = 50000.0 }, // 1.11x
            .{ .record_line = 32, .v1_us = 36.0, .v2_us = 37.5, .weight = 7000.0 }, // 0.96x (WARN)
        };
        const sum = try enforceAbbaGateRows(&warn_only_rows);
        try std.testing.expectEqual(@as(usize, 2), sum.total_rows);
        try std.testing.expectEqual(@as(usize, 1), sum.warn_rows);
        try std.testing.expectEqual(@as(usize, 0), sum.failed_rows);
        try std.testing.expectEqualStrings("WARN(<0.98x)", warn_only_rows[1].verdict().label());

        // Non-finite (NaN / Inf) or non-positive timings MUST fail closed too!
        const nan_row = [_]AbbaRowRecord{.{ .record_line = 1, .v1_us = std.math.nan(f64), .v2_us = 10.0, .weight = 1.0 }};
        try std.testing.expectError(error.SpeedRegressionBelowFloor, enforceAbbaGateRows(&nan_row));
        const inf_row = [_]AbbaRowRecord{.{ .record_line = 2, .v1_us = std.math.inf(f64), .v2_us = 10.0, .weight = 1.0 }};
        try std.testing.expectError(error.SpeedRegressionBelowFloor, enforceAbbaGateRows(&inf_row));
        const zero_row = [_]AbbaRowRecord{.{ .record_line = 3, .v1_us = 10.0, .v2_us = 0.0, .weight = 1.0 }};
        try std.testing.expectError(error.SpeedRegressionBelowFloor, enforceAbbaGateRows(&zero_row));
    }
    var hc_rows: usize = 0;
    var covered_hc_rows: usize = 0;
    var validated_shapes: usize = 0;
    var l1_rows: usize = 0;
    var l2_rows: usize = 0;
    var pd_rows: usize = 0;
    var sq_rows: usize = 0;
    var um_rows: usize = 0;

    for (table.ROWS) |row| {
        if (!isHcFamily(row.family)) continue;
        hc_rows += 1;
        try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
        try std.testing.expect(row.shapes.len > 0);
        if (row.v2_graph != null) covered_hc_rows += 1;
        switch (row.family) {
            .hc_l1_fast => {
                l1_rows += 1;
                const s = row.hc_l1_fast orelse return error.MissingHcSpec;
                try std.testing.expectEqualStrings("src/qwen4/hc.metal", s.v1_source);
                for (row.shapes) |sh| {
                    const m_u: usize = @intCast(sh.n_dim);
                    const facts: qs.op_contract.Facts(hc.l1_fast.HcL1Arg) = .init(.{
                        .h_in = hc.common.makeFakeFacts(&.{ 1, m_u, 8192 }, .bfloat16, 1),
                        .norm_w = hc.common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
                        .down_q = hc.common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
                        .down_s = hc.common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
                        .inj_w = if (s.with_inj) hc.common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5) else null,
                        .prev_out = if (s.with_write) hc.common.makeFakeFacts(&.{ 1, m_u, 2048 }, .bfloat16, 6) else null,
                        .prev_inj = if (s.with_write) (if (sh.n_dim == 1) hc.common.makeFakeFacts(&.{4}, .bfloat16, 7) else hc.common.makeFakeFacts(&.{ 1, m_u, 4, 1 }, .bfloat16, 7)) else null,
                        .h_next = if (s.with_write) hc.common.makeFakeFacts(&.{ 1, m_u, 8192 }, .bfloat16, 8) else null,
                        .n4 = hc.common.makeFakeFacts(&.{ 1, m_u, 4, 2048 }, .bfloat16, 9),
                        .down_part = hc.common.makeFakeFacts(&.{ m_u, 4, 256 }, .float32, 10),
                        .inj_part = hc.common.makeFakeFacts(&.{ m_u, 4, 4 }, .float32, 11),
                    });
                    const v = try qs.op_contract.validate(&hc.l1_fast.HC_L1_FAST_CONTRACT, .metal, &facts, .{ .row_par = s.row_par });
                    try std.testing.expectEqual(@as(u32, @intCast(sh.n_dim)), v.dims.m_rows);
                    validated_shapes += 1;
                }
            },
            .hc_l2_u2v => {
                l2_rows += 1;
                const s = row.hc_l2_u2v orelse return error.MissingHcSpec;
                try std.testing.expectEqualStrings("src/qwen4/hc.metal", s.v1_source);
                for (row.shapes) |sh| {
                    const m_u: usize = @intCast(sh.n_dim);
                    const facts: qs.op_contract.Facts(hc.l2_u2v.HcL2Arg) = .init(.{
                        .down_part = hc.common.makeFakeFacts(&.{ m_u, 4, 256 }, .float32, 1),
                        .up_q = hc.common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
                        .up_s = hc.common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
                        .n4 = hc.common.makeFakeFacts(&.{ 1, m_u, 4, 2048 }, .bfloat16, 4),
                        .inj_part = if (s.with_inj) hc.common.makeFakeFacts(&.{ m_u, 4, 4 }, .float32, 5) else null,
                        .mixed = hc.common.makeFakeFacts(&.{ 1, m_u, 2048 }, .bfloat16, 6),
                        .inj = if (s.with_inj) hc.common.makeFakeFacts(&.{ 1, m_u, 4, 1 }, .bfloat16, 7) else null,
                    });
                    const v = try qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &facts, s.bm);
                    try std.testing.expectEqual(@as(u32, s.bm), v.dims.bm);
                    validated_shapes += 1;
                }
            },
            .hc_prefill_down => {
                pd_rows += 1;
                const s = row.hc_prefill_down orelse return error.MissingHcSpec;
                try std.testing.expectEqualStrings("src/qwen4/hc.metal", s.v1_source);
                for (row.shapes) |sh| {
                    const m_u: usize = @intCast(sh.n_dim);
                    const facts: qs.op_contract.Facts(hc.prefill_down.HcPrefillDownArg) = .init(.{
                        .h_in = hc.common.makeFakeFacts(&.{ m_u, 8192 }, .bfloat16, 1),
                        .norm_w = hc.common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
                        .down_q = hc.common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
                        .down_s = hc.common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
                        .inj_w = hc.common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
                        .prev_out = if (s.with_write) hc.common.makeFakeFacts(&.{ m_u, 2048 }, .bfloat16, 6) else null,
                        .prev_inj = if (s.with_write) hc.common.makeFakeFacts(&.{ 1, m_u, 4, 1 }, .bfloat16, 7) else null,
                        .h_next = if (s.with_write) hc.common.makeFakeFacts(&.{ m_u, 8192 }, .bfloat16, 8) else null,
                        .inv_rms = hc.common.makeFakeFacts(&.{ m_u, 4 }, .float32, 9),
                        .down_part = hc.common.makeFakeFacts(&.{ 4, m_u, 256 }, .float16, 10),
                        .inj_part = hc.common.makeFakeFacts(&.{ 4, m_u, 4 }, .float32, 11),
                    });
                    const v = try qs.op_contract.validate(&hc.prefill_down.HC_PREFILL_DOWN_CONTRACT, .metal, &facts, @bitCast(hc.graphs.SUPPORTED_EPS_BITS));
                    try std.testing.expectEqual(@as(u32, @intCast(sh.n_dim)), v.dims.m_rows);
                    validated_shapes += 1;
                }
            },
            .hc_silu_quant_rf_part => {
                sq_rows += 1;
                const s = row.hc_silu_quant_rf_part orelse return error.MissingHcSpec;
                try std.testing.expectEqualStrings("src/qwen4/hc.metal", s.v1_source);
                for (row.shapes) |sh| {
                    const m_u: usize = @intCast(sh.n_dim);
                    const facts: qs.op_contract.Facts(hc.silu_quant_rf_part.HcSiluQuantArg) = .init(.{
                        .down_part = hc.common.makeFakeFacts(&.{ 4, m_u, 256 }, .float16, 1),
                        .inj_part = hc.common.makeFakeFacts(&.{ 4, m_u, 4 }, .float32, 2),
                        .act_q = hc.common.makeFakeFacts(&.{ m_u, 256 }, .int8, 3),
                        .act_s = hc.common.makeFakeFacts(&.{m_u}, .float32, 4),
                        .inj = hc.common.makeFakeFacts(&.{ 1, m_u, 4, 1 }, .bfloat16, 5),
                    });
                    const v = try qs.op_contract.validate(&hc.silu_quant_rf_part.HC_SILU_QUANT_RF_PART_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(sh.n_dim)), v.dims.m_rows);
                    validated_shapes += 1;
                }
            },
            .hc_up_mix_prefill_from_h => {
                um_rows += 1;
                const s = row.hc_up_mix_prefill_from_h orelse return error.MissingHcSpec;
                try std.testing.expectEqualStrings("src/qwen4/hc.metal", s.v1_source);
                const variant: hc.up_mix_prefill.TileVariant = if (s.bn == 128) .bn128_swz1 else .bn32_swz0;
                for (row.shapes) |sh| {
                    const m_u: usize = @intCast(sh.n_dim);
                    const facts: qs.op_contract.Facts(hc.up_mix_prefill.HcUpMixArg) = .init(.{
                        .act_q = hc.common.makeFakeFacts(&.{ m_u, 256 }, .int8, 1),
                        .act_s = hc.common.makeFakeFacts(&.{m_u}, .float32, 2),
                        .up_q = hc.common.makeFakeFacts(&.{ 4, 2048, 256 }, .int8, 3),
                        .up_s = hc.common.makeFakeFacts(&.{ 4, 2048 }, .float32, 4),
                        .h_cur = hc.common.makeFakeFacts(&.{ m_u, 8192 }, .bfloat16, 5),
                        .norm_w = hc.common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 6),
                        .inv_rms = hc.common.makeFakeFacts(&.{ m_u, 4 }, .float32, 7),
                        .mixed = hc.common.makeFakeFacts(&.{ 1, m_u, 2048 }, .bfloat16, 8),
                    });
                    const v = try qs.op_contract.validate(&hc.up_mix_prefill.HC_UP_MIX_PREFILL_CONTRACT, .metal, &facts, variant);
                    try std.testing.expectEqual(@as(u32, @intCast(sh.n_dim)), v.dims.m_rows);
                    validated_shapes += 1;
                }
            },
            else => unreachable,
        }
    }
    try std.testing.expectEqual(@as(usize, 71), validated_shapes);

    // Negative contract refusal checks for tightened domains, JHS orientation, eps, and 16-byte alignment.
    {
        // L1: M=17 refused, inverted row_par refused, unsupported eps refused, misaligned offset refused.
        const l1_m17: qs.op_contract.Facts(hc.l1_fast.HcL1Arg) = .init(.{
            .h_in = hc.common.makeFakeFacts(&.{ 1, 17, 8192 }, .bfloat16, 1),
            .norm_w = hc.common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .down_q = hc.common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
            .down_s = hc.common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
            .inj_w = null,
            .prev_out = null,
            .prev_inj = null,
            .h_next = null,
            .n4 = hc.common.makeFakeFacts(&.{ 1, 17, 4, 2048 }, .bfloat16, 9),
            .down_part = hc.common.makeFakeFacts(&.{ 17, 4, 256 }, .float32, 10),
            .inj_part = hc.common.makeFakeFacts(&.{ 17, 4, 4 }, .float32, 11),
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l1_fast.HC_L1_FAST_CONTRACT, .metal, &l1_m17, .{ .row_par = true }));

        var l1_m1: qs.op_contract.Facts(hc.l1_fast.HcL1Arg) = .init(.{
            .h_in = hc.common.makeFakeFacts(&.{ 1, 1, 8192 }, .bfloat16, 1),
            .norm_w = hc.common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .down_q = hc.common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
            .down_s = hc.common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
            .inj_w = null,
            .prev_out = null,
            .prev_inj = null,
            .h_next = null,
            .n4 = hc.common.makeFakeFacts(&.{ 1, 1, 4, 2048 }, .bfloat16, 9),
            .down_part = hc.common.makeFakeFacts(&.{ 1, 4, 256 }, .float32, 10),
            .inj_part = hc.common.makeFakeFacts(&.{ 1, 4, 4 }, .float32, 11),
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l1_fast.HC_L1_FAST_CONTRACT, .metal, &l1_m1, .{ .row_par = true }));
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l1_fast.HC_L1_FAST_CONTRACT, .metal, &l1_m1, .{ .row_par = false, .eps = 1e-5 }));
        var bad_h = hc.common.makeFakeFacts(&.{ 1, 1, 8192 }, .bfloat16, 1);
        bad_h.byte_offset = 4;
        l1_m1.set(.h_in, bad_h);
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l1_fast.HC_L1_FAST_CONTRACT, .metal, &l1_m1, .{ .row_par = false }));

        // L2: non-JHS [4, 2048] / flat [8192] up_s and flat [8192, 256] / [4, 2048, 256] up_q MUST be refused;
        // M=9, bm!=M, n_parts=2, inj_dim2=32 MUST be refused.
        const l2_bad_ups: qs.op_contract.Facts(hc.l2_u2v.HcL2Arg) = .init(.{
            .down_part = hc.common.makeFakeFacts(&.{ 2, 4, 256 }, .float32, 1),
            .up_q = hc.common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
            .up_s = hc.common.makeFakeFacts(&.{ 4, 2048 }, .float32, 3),
            .n4 = hc.common.makeFakeFacts(&.{ 1, 2, 4, 2048 }, .bfloat16, 4),
            .inj_part = null,
            .mixed = hc.common.makeFakeFacts(&.{ 1, 2, 2048 }, .bfloat16, 6),
            .inj = null,
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &l2_bad_ups, null));
        var l2_flat_ups = l2_bad_ups;
        l2_flat_ups.set(.up_s, hc.common.makeFakeFacts(&.{8192}, .float32, 3));
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &l2_flat_ups, null));
        var l2_flat_upq = l2_bad_ups;
        l2_flat_upq.set(.up_q, hc.common.makeFakeFacts(&.{ 8192, 256 }, .int8, 2));
        l2_flat_upq.set(.up_s, hc.common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3));
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &l2_flat_upq, null));

        const l2_m9: qs.op_contract.Facts(hc.l2_u2v.HcL2Arg) = .init(.{
            .down_part = hc.common.makeFakeFacts(&.{ 9, 4, 256 }, .float32, 1),
            .up_q = hc.common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
            .up_s = hc.common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
            .n4 = hc.common.makeFakeFacts(&.{ 1, 9, 4, 2048 }, .bfloat16, 4),
            .inj_part = null,
            .mixed = hc.common.makeFakeFacts(&.{ 1, 9, 2048 }, .bfloat16, 6),
            .inj = null,
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &l2_m9, null));

        const l2_nparts2: qs.op_contract.Facts(hc.l2_u2v.HcL2Arg) = .init(.{
            .down_part = hc.common.makeFakeFacts(&.{ 2, 2, 256 }, .float32, 1),
            .up_q = hc.common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
            .up_s = hc.common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
            .n4 = hc.common.makeFakeFacts(&.{ 1, 2, 4, 2048 }, .bfloat16, 4),
            .inj_part = null,
            .mixed = hc.common.makeFakeFacts(&.{ 1, 2, 2048 }, .bfloat16, 6),
            .inj = null,
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &l2_nparts2, null));

        const l2_inj32: qs.op_contract.Facts(hc.l2_u2v.HcL2Arg) = .init(.{
            .down_part = hc.common.makeFakeFacts(&.{ 2, 4, 256 }, .float32, 1),
            .up_q = hc.common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
            .up_s = hc.common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
            .n4 = hc.common.makeFakeFacts(&.{ 1, 2, 4, 2048 }, .bfloat16, 4),
            .inj_part = hc.common.makeFakeFacts(&.{ 2, 4, 32 }, .float32, 5),
            .mixed = hc.common.makeFakeFacts(&.{ 1, 2, 2048 }, .bfloat16, 6),
            .inj = hc.common.makeFakeFacts(&.{ 1, 2, 4, 1 }, .bfloat16, 7),
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.l2_u2v.HC_L2_U2V_CONTRACT, .metal, &l2_inj32, null));

        // SQ: sk_cnt != 4 refused, misaligned down_part refused.
        const sq_sk2: qs.op_contract.Facts(hc.silu_quant_rf_part.HcSiluQuantArg) = .init(.{
            .down_part = hc.common.makeFakeFacts(&.{ 2, 16, 256 }, .float16, 1),
            .inj_part = null,
            .act_q = hc.common.makeFakeFacts(&.{ 16, 256 }, .int8, 3),
            .act_s = hc.common.makeFakeFacts(&.{16}, .float32, 4),
            .inj = null,
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.silu_quant_rf_part.HC_SILU_QUANT_RF_PART_CONTRACT, .metal, &sq_sk2, {}));

        // PrefillDown: unsupported eps refused.
        const pd_bad_eps: qs.op_contract.Facts(hc.prefill_down.HcPrefillDownArg) = .init(.{
            .h_in = hc.common.makeFakeFacts(&.{ 32, 8192 }, .bfloat16, 1),
            .norm_w = hc.common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .down_q = hc.common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
            .down_s = hc.common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
            .inj_w = null,
            .prev_out = null,
            .prev_inj = null,
            .h_next = null,
            .inv_rms = hc.common.makeFakeFacts(&.{ 32, 4 }, .float32, 9),
            .down_part = hc.common.makeFakeFacts(&.{ 4, 32, 256 }, .float16, 10),
            .inj_part = null,
        });
        try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&hc.prefill_down.HC_PREFILL_DOWN_CONTRACT, .metal, &pd_bad_eps, 1e-5));
    }

    try std.testing.expectEqual(table.HC_SUPPORTED_COUNT, hc.graphs.SUPPORTED_HC);
    try std.testing.expectEqual(table.HC_SUPPORTED_HIDDEN, hc.graphs.SUPPORTED_HIDDEN);
    try std.testing.expectEqual(table.HC_SUPPORTED_N_DOWN, hc.graphs.SUPPORTED_N_DOWN);
    try std.testing.expectEqual(table.HC_SUPPORTED_EPS_BITS, hc.graphs.SUPPORTED_EPS_BITS);
    try std.testing.expectEqual(@as(usize, 8), l1_rows);
    try std.testing.expectEqual(@as(usize, 16), l2_rows);
    try std.testing.expectEqual(@as(usize, 2), pd_rows);
    try std.testing.expectEqual(@as(usize, 1), sq_rows);
    try std.testing.expectEqual(@as(usize, 2), um_rows);
    try std.testing.expectEqual(@as(usize, 29), hc_rows);
    try std.testing.expectEqual(@as(usize, 29), covered_hc_rows);
}

// =============================================================================
// Verbatim v1 Compilers (src/qwen4/hc.metal via qs.custom_kernel.generateSource)
// =============================================================================

fn compileV1HcL1Fast(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const s = row.hc_l1_fast orelse return error.MissingHcSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, s.v1_defines });
    defer allocator.free(hdr);

    const in_nw = [_][]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w" };
    const in_wr = [_][]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" };
    const out_nw = [_][]const u8{ "n4", "down_part", "inj_part" };
    const out_wr = [_][]const u8{ "h_next", "n4", "down_part", "inj_part" };

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (s.with_write) &in_wr else &in_nw,
        .output_names = if (s.with_write) &out_wr else &out_nw,
        .source = v1_hc_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(s.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(s.hidden) } },
        .{ .name = "N_DOWN", .value = .{ .int = @intCast(s.n_down) } },
        .{ .name = "BM", .value = .{ .int = @intCast(s.bm) } },
        .{ .name = "NSG", .value = .{ .int = @intCast(s.nsg) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(s.eps_bits) } },
        .{ .name = "WITH_INJ", .value = .{ .int = @intFromBool(s.with_inj) } },
        .{ .name = "FAST3", .value = .{ .int = @intCast(s.fast3) } },
        .{ .name = "ROW_PAR", .value = .{ .int = @intFromBool(s.row_par) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, desc.math_mode);
    return .{ .gen = gen, .pso = pso };
}

fn compileV1HcL2U2v(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const s = row.hc_l2_u2v orelse return error.MissingHcSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, s.v1_defines });
    defer allocator.free(hdr);

    const in_ni = [_][]const u8{ "down_part", "up_q", "up_s", "n4" };
    const in_ij = [_][]const u8{ "down_part", "up_q", "up_s", "n4", "inj_part" };
    const out_ni = [_][]const u8{"mixed"};
    const out_ij = [_][]const u8{ "mixed", "inj" };

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (s.with_inj) &in_ij else &in_ni,
        .output_names = if (s.with_inj) &out_ij else &out_ni,
        .source = v1_hc_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(s.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(s.hidden) } },
        .{ .name = "BM", .value = .{ .int = @intCast(s.bm) } },
        .{ .name = "NSG", .value = .{ .int = @intCast(s.nsg) } },
        .{ .name = "UP_JHS", .value = .{ .int = @intCast(s.up_jhs) } },
        .{ .name = "U2V_MODE", .value = .{ .int = @intCast(s.u2v_mode) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, desc.math_mode);
    return .{ .gen = gen, .pso = pso };
}

fn compileV1HcPrefillDown(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const s = row.hc_prefill_down orelse return error.MissingHcSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, v1_mpp_header, s.v1_defines });
    defer allocator.free(hdr);

    const in_nw = [_][]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w" };
    const in_wr = [_][]const u8{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" };
    const out_nw = [_][]const u8{ "inv_rms", "down_part", "inj_part" };
    const out_wr = [_][]const u8{ "h_next", "inv_rms", "down_part", "inj_part" };

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (s.with_write) &in_wr else &in_nw,
        .output_names = if (s.with_write) &out_wr else &out_nw,
        .source = v1_hc_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "MEGA_SWZ_SK", .value = .{ .int = @intCast(s.mega_swz_sk) } },
        .{ .name = "HC", .value = .{ .int = @intCast(s.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(s.hidden) } },
        .{ .name = "BM", .value = .{ .int = @intCast(s.bm) } },
        .{ .name = "NSG", .value = .{ .int = @intCast(s.nsg) } },
        .{ .name = "MT_DOWN", .value = .{ .int = @intCast(s.mt_down) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(s.eps_bits) } },
        .{ .name = "WITH_INJ", .value = .{ .int = @intFromBool(s.with_inj) } },
        .{ .name = "SPLIT_K", .value = .{ .int = @intCast(s.split_k) } },
        .{ .name = "MEGA_FAST", .value = .{ .int = @intCast(s.mega_fast) } },
        .{ .name = "MEGA_1PASS", .value = .{ .int = @intCast(s.mega_1pass) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, desc.math_mode);
    return .{ .gen = gen, .pso = pso };
}

fn compileV1HcSiluQuantRfPart(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const s = row.hc_silu_quant_rf_part orelse return error.MissingHcSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, s.v1_defines });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "down_part", "inj_part" };
    const out_names = [_][]const u8{ "act_q", "act_s", "inj" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hc_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &.{});
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, desc.math_mode);
    return .{ .gen = gen, .pso = pso };
}

fn compileV1HcUpMixPrefillFromH(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const s = row.hc_up_mix_prefill_from_h orelse return error.MissingHcSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, v1_mpp_header, s.v1_defines });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms" };
    const out_names = [_][]const u8{"mixed"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hc_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = @intCast(s.hc) } },
        .{ .name = "HIDDEN", .value = .{ .int = @intCast(s.hidden) } },
        .{ .name = "BM", .value = .{ .int = @intCast(s.bm) } },
        .{ .name = "BN", .value = .{ .int = @intCast(s.bn) } },
        .{ .name = "NSG", .value = .{ .int = @intCast(s.nsg) } },
        .{ .name = "UP_V2", .value = .{ .int = @intCast(s.up_v2) } },
        .{ .name = "Q_USE_HTILE", .value = .{ .int = @intCast(s.q_use_htile) } },
        .{ .name = "Q_OT_ROWS", .value = .{ .int = @intCast(s.q_ot_rows) } },
        .{ .name = "HC6_SWZ", .value = .{ .int = @intCast(s.hc6_swz) } },
        .{ .name = "HC6_SWZ_W_OVR", .value = .{ .int = @intCast(s.hc6_swz_w_ovr) } },
        .{ .name = "UP_FAST", .value = .{ .int = @intCast(s.up_fast) } },
        .{ .name = "MT_UP", .value = .{ .int = @intCast(s.mt_up) } },
        .{ .name = "UP_EXP2", .value = .{ .int = @intCast(s.up_exp2) } },
        .{ .name = "UP_VEC4", .value = .{ .int = @intCast(s.up_vec4) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, desc.math_mode);
    return .{ .gen = gen, .pso = pso };
}

// =============================================================================
// Paired A/B/B/A Timing Helper
// =============================================================================

fn runPairedAbba(
    ctx: *qs.Context,
    comptime Runner: type,
    runner: Runner,
) !struct { v1_us: f64, v2_us: f64, ratio: f64 } {
    for (0..ABBA_WARMUP) |_| {
        try runner.runV1(ctx);
        try runner.runV2(ctx);
    }
    var t1_buf: [ABBA_CALLS_PER_ARM]f64 = undefined;
    var t2_buf: [ABBA_CALLS_PER_ARM]f64 = undefined;
    var idx1: usize = 0;
    var idx2: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            t1_buf[idx1] = try runner.timeV1(ctx);
            idx1 += 1;
            t2_buf[idx2] = try runner.timeV2(ctx);
            idx2 += 1;
        }
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            t2_buf[idx2] = try runner.timeV2(ctx);
            idx2 += 1;
            t1_buf[idx1] = try runner.timeV1(ctx);
            idx1 += 1;
        }
    }
    const v1_us = medianUs(&t1_buf);
    const v2_us = medianUs(&t2_buf);
    return .{ .v1_us = v1_us, .v2_us = v2_us, .ratio = v1_us / v2_us };
}

// =============================================================================
// Independent pure-Zig f64 Oracles (Full Decode L1+L2 and Full Prefill Down+SQ+Up)
// =============================================================================

fn fwht256F64(buf: *[256]f64) void {
    var stride: usize = 1;
    while (stride < 256) : (stride <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += stride * 2) {
            for (0..stride) |j| {
                const a = buf[i + j];
                const b = buf[i + j + stride];
                buf[i + j] = a + b;
                buf[i + j + stride] = a - b;
            }
        }
    }
    for (buf) |*v| v.* *= 0.0625;
}

fn runHcF64Oracles(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const hc_n: usize = 4;
    const hidden: usize = 2048;
    const k_tot: usize = hc_n * hidden;
    const n_down: usize = 256;
    const eps: f64 = @floatCast(@as(f32, @bitCast(hc.graphs.SUPPORTED_EPS_BITS)));

    // 1. Decode end-to-end oracle: HcL1Fast (M=4, write=true, inj=true) -> HcL2U2v (BM=4, inj=true)
    {
        const m: usize = 4;
        const m_i: i32 = @intCast(m);
        try arena.reset();
        const h_in = try arena.allocTensor(&.{ 1, m_i, @intCast(k_tot) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ @intCast(hc_n), @intCast(hidden) }, .bfloat16);
        const down_q = try arena.allocTensor(&.{ @intCast(n_down), @intCast(k_tot) }, .int8);
        const down_s = try arena.allocTensor(&.{ @intCast(k_tot / 256), @intCast(n_down) }, .float32);
        const inj_w = try arena.allocTensor(&.{ @intCast(k_tot), @intCast(hc_n) }, .bfloat16);
        const prev_out = try arena.allocTensor(&.{ 1, m_i, @intCast(hidden) }, .bfloat16);
        const prev_inj = try arena.allocTensor(&.{ 1, m_i, @intCast(hc_n), 1 }, .bfloat16);
        const up_q_jhs = try arena.allocTensor(&.{ @intCast(hidden), @intCast(hc_n), @intCast(n_down) }, .int8);
        const up_s_jhs = try arena.allocTensor(&.{ @intCast(hidden), @intCast(hc_n) }, .float32);

        const h_next = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(k_tot) }, .bfloat16, true);
        const n4 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(hc_n), @intCast(hidden) }, .bfloat16, true);
        const down_part = try allocGuardedTensor(arena, &.{ m_i, @intCast(hc_n), @intCast(n_down) }, .float32, true);
        const inj_part = try allocGuardedTensor(arena, &.{ m_i, @intCast(hc_n), @intCast(hc_n) }, .float32, true);
        const mixed = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(hidden) }, .bfloat16, true);
        const inj = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(hc_n), 1 }, .bfloat16, true);

        fillDeterministicBf16Scale(h_in.hostSlice(u16).?, 1001, 0.5);
        fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, 1002, 1.0);
        fillDeterministicI8(down_q.hostSlice(i8).?, 1003);
        fillDeterministicF32Range(down_s.hostSlice(f32).?, 1004, 0.001, 0.004);
        fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, 1005, 0.05);
        fillDeterministicBf16Scale(prev_out.hostSlice(u16).?, 1006, 0.25);
        fillDeterministicBf16Scale(prev_inj.hostSlice(u16).?, 1007, 0.5);
        fillDeterministicI8(up_q_jhs.hostSlice(i8).?, 1008);
        fillDeterministicF32Range(up_s_jhs.hostSlice(f32).?, 1009, 0.001, 0.004);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcL1Fast(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .norm_w = norm_w,
            .down_q = down_q,
            .down_s = down_s,
            .inj_w = inj_w,
            .prev_out = prev_out,
            .prev_inj = prev_inj,
            .h_next = h_next.view,
            .n4 = n4.view,
            .down_part = down_part.view,
            .inj_part = inj_part.view,
        });
        enc.memoryBarrierBuffers();
        _ = try hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, .{
            .down_part = down_part.view,
            .up_q = up_q_jhs,
            .up_s = up_s_jhs,
            .n4 = n4.view,
            .inj_part = inj_part.view,
            .mixed = mixed.view,
            .inj = inj.view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Compute pure-Zig f64 reference
        const n4_ref = try allocator.alloc(f64, m * k_tot);
        defer allocator.free(n4_ref);
        var max_h_err: f64 = 0.0;
        var max_n4_err: f64 = 0.0;
        var max_inj_err: f64 = 0.0;
        var max_mix_err: f64 = 0.0;

        const h_in_s = h_in.hostSlice(u16).?;
        const nw_s = norm_w.hostSlice(u16).?;
        const dq_s = down_q.hostSlice(i8).?;
        const ds_s = down_s.hostSlice(f32).?;
        const iw_s = inj_w.hostSlice(u16).?;
        const po_s = prev_out.hostSlice(u16).?;
        const pi_s = prev_inj.hostSlice(u16).?;
        const uq_s = up_q_jhs.hostSlice(i8).?;
        const us_s = up_s_jhs.hostSlice(f32).?;

        const hn_got = h_next.view.hostSlice(u16).?;
        const n4_got = n4.view.hostSlice(u16).?;
        const ij_got = inj.view.hostSlice(u16).?;
        const mx_got = mixed.view.hostSlice(u16).?;

        for (0..m) |mi| {
            var down_acc: [n_down]f64 = @splat(0.0);
            var inj_acc: [hc_n]f64 = @splat(0.0);
            for (0..hc_n) |si| {
                const base = mi * k_tot + si * hidden;
                const pi_v: f64 = @floatCast(bf16BitsToF32(pi_s[mi * hc_n + si]));
                var sum_sq: f64 = 0.0;
                var hx: [hidden]f64 = undefined;
                for (0..hidden) |j| {
                    const po_v: f64 = @floatCast(bf16BitsToF32(po_s[mi * hidden + j]));
                    const hi_v: f64 = @floatCast(bf16BitsToF32(h_in_s[base + j]));
                    const hn_v = hi_v + po_v * pi_v;
                    hx[j] = hn_v;
                    sum_sq += hn_v * hn_v;
                    const err = @abs(@as(f64, @floatCast(bf16BitsToF32(hn_got[base + j]))) - hn_v);
                    if (err > max_h_err) max_h_err = err;
                }
                const inv_r = 1.0 / @sqrt(sum_sq / @as(f64, hidden) + eps);
                for (0..hidden) |j| {
                    const nw_v: f64 = @floatCast(bf16BitsToF32(nw_s[si * hidden + j]));
                    const nv = hx[j] * inv_r * nw_v;
                    n4_ref[base + j] = nv;
                    const err = @abs(@as(f64, @floatCast(bf16BitsToF32(n4_got[base + j]))) - nv);
                    if (err > max_n4_err) max_n4_err = err;
                    for (0..hc_n) |o| {
                        const iwv: f64 = @floatCast(bf16BitsToF32(iw_s[(si * hidden + j) * hc_n + o]));
                        inj_acc[o] += nv * iwv;
                    }
                }
                for (0..8) |b| {
                    var blk: [256]f64 = undefined;
                    const k_off = si * hidden + b * 256;
                    for (0..256) |kk| {
                        const sgn: f64 = if (v1_sign_lut.splitmixSignBit(@intCast(k_off + kk)) == 0) 1.0 else -1.0;
                        blk[kk] = n4_ref[mi * k_tot + k_off + kk] * sgn;
                    }
                    fwht256F64(&blk);
                    const gb = si * 8 + b;
                    for (0..n_down) |r| {
                        var dot: f64 = 0.0;
                        for (0..256) |kk| {
                            dot += blk[kk] * @as(f64, @floatFromInt(dq_s[r * k_tot + k_off + kk]));
                        }
                        down_acc[r] += dot * @as(f64, @floatCast(ds_s[gb * n_down + r]));
                    }
                }
            }
            for (0..hc_n) |o| {
                const want_ij = 2.0 / (1.0 + @exp(-inj_acc[o]));
                const err = @abs(@as(f64, @floatCast(bf16BitsToF32(ij_got[mi * hc_n + o]))) - want_ij);
                if (err > max_inj_err) max_inj_err = err;
            }
            var act: [256]f64 = undefined;
            for (0..256) |kk| {
                const a = down_acc[kk];
                const sgn: f64 = if (v1_sign_lut.splitmixSignBit(@intCast(kk)) == 0) 1.0 else -1.0;
                act[kk] = (a / (1.0 + @exp(-a))) * sgn;
            }
            fwht256F64(&act);
            for (0..hidden) |j| {
                var acc: f64 = 0.0;
                for (0..hc_n) |si| {
                    var dot: f64 = 0.0;
                    const w_off = (j * hc_n + si) * n_down;
                    for (0..256) |kk| dot += act[kk] * @as(f64, @floatFromInt(uq_s[w_off + kk]));
                    const u = dot * @as(f64, @floatCast(us_s[j * hc_n + si]));
                    const g = 1.0 / (1.0 + @exp(-u));
                    acc += g * n4_ref[mi * k_tot + si * hidden + j];
                }
                const want_mx = acc * 0.25;
                const err = @abs(@as(f64, @floatCast(bf16BitsToF32(mx_got[mi * hidden + j]))) - want_mx);
                if (err > max_mix_err) max_mix_err = err;
            }
        }
        try std.testing.expect(max_h_err < 0.02);
        try std.testing.expect(max_n4_err < 0.02);
        try std.testing.expect(max_inj_err < 0.03);
        try std.testing.expect(max_mix_err < 0.03);
        std.debug.print(
            "[HC-F64-ORACLE DECODE] M=4 max_err(h_next={e:.2}, n4={e:.2}, inj={e:.2}, mixed={e:.2}) PASS\n",
            .{ max_h_err, max_n4_err, max_inj_err, max_mix_err },
        );
    }

    // 2. Prefill end-to-end oracle: HcPrefillDown -> HcSiluQuantRfPart -> HcUpMixPrefillFromH (M=33 unaligned tail, both BN=128 & BN=32)
    {
        const m: usize = 33;
        const m_i: i32 = @intCast(m);
        try arena.reset();
        const h_in = try arena.allocTensor(&.{ m_i, @intCast(k_tot) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ @intCast(hc_n), @intCast(hidden) }, .bfloat16);
        const down_q = try arena.allocTensor(&.{ @intCast(n_down), @intCast(k_tot) }, .int8);
        const down_s = try arena.allocTensor(&.{ @intCast(k_tot / 256), @intCast(n_down) }, .float32);
        const inj_w = try arena.allocTensor(&.{ @intCast(k_tot), @intCast(hc_n) }, .bfloat16);
        const prev_out = try arena.allocTensor(&.{ m_i, @intCast(hidden) }, .bfloat16);
        const prev_inj = try arena.allocTensor(&.{ 1, m_i, @intCast(hc_n), 1 }, .bfloat16);
        const up_q = try arena.allocTensor(&.{ @intCast(hc_n), @intCast(hidden), @intCast(n_down) }, .int8);
        const up_s = try arena.allocTensor(&.{ @intCast(hc_n), @intCast(hidden) }, .float32);

        const h_next = try allocGuardedTensor(arena, &.{ m_i, @intCast(k_tot) }, .bfloat16, true);
        const inv_rms = try allocGuardedTensor(arena, &.{ m_i, @intCast(hc_n) }, .float32, true);
        const down_part = try allocGuardedTensor(arena, &.{ 4, m_i, @intCast(n_down) }, .float16, true);
        const inj_part = try allocGuardedTensor(arena, &.{ 4, m_i, @intCast(hc_n) }, .float32, true);
        const act_q = try allocGuardedTensor(arena, &.{ m_i, @intCast(n_down) }, .int8, true);
        const act_s = try allocGuardedTensor(arena, &.{m_i}, .float32, true);
        const inj = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(hc_n), 1 }, .bfloat16, true);
        const mixed_128 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(hidden) }, .bfloat16, true);
        const mixed_32 = try allocGuardedTensor(arena, &.{ 1, m_i, @intCast(hidden) }, .bfloat16, true);

        fillDeterministicBf16Scale(h_in.hostSlice(u16).?, 2001, 0.5);
        fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, 2002, 1.0);
        fillDeterministicI8(down_q.hostSlice(i8).?, 2003);
        fillDeterministicF32Range(down_s.hostSlice(f32).?, 2004, 0.001, 0.004);
        fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, 2005, 0.05);
        fillDeterministicBf16Scale(prev_out.hostSlice(u16).?, 2006, 0.25);
        fillDeterministicBf16Scale(prev_inj.hostSlice(u16).?, 2007, 0.5);
        fillDeterministicI8(up_q.hostSlice(i8).?, 2008);
        fillDeterministicF32Range(up_s.hostSlice(f32).?, 2009, 0.001, 0.004);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcPrefillDown(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .norm_w = norm_w,
            .down_q = down_q,
            .down_s = down_s,
            .inj_w = inj_w,
            .prev_out = prev_out,
            .prev_inj = prev_inj,
            .h_next = h_next.view,
            .inv_rms = inv_rms.view,
            .down_part = down_part.view,
            .inj_part = inj_part.view,
        });
        enc.memoryBarrierBuffers();
        _ = try hc.encodeHcSiluQuantRfPart(ctx.dev, &ctx.pipelines, &enc, .{
            .down_part = down_part.view,
            .inj_part = inj_part.view,
            .act_q = act_q.view,
            .act_s = act_s.view,
            .inj = inj.view,
        });
        enc.memoryBarrierBuffers();
        _ = try hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = act_q.view,
            .act_s = act_s.view,
            .up_q = up_q,
            .up_s = up_s,
            .h_cur = h_next.view,
            .norm_w = norm_w,
            .inv_rms = inv_rms.view,
            .mixed = mixed_128.view,
            .variant = .bn128_swz1,
        });
        _ = try hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = act_q.view,
            .act_s = act_s.view,
            .up_q = up_q,
            .up_s = up_s,
            .h_cur = h_next.view,
            .norm_w = norm_w,
            .inv_rms = inv_rms.view,
            .mixed = mixed_32.view,
            .variant = .bn32_swz0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Check row 0 and unaligned tail row 32 against pure-Zig f64 oracle; also check BN=128 == BN=32 bit-exact!
        const mx128_s = mixed_128.view.hostSlice(u16).?;
        const mx32_s = mixed_32.view.hostSlice(u16).?;
        var bn_diffs: usize = 0;
        for (mx128_s, mx32_s) |a, b| {
            if (a != b) bn_diffs += 1;
        }
        if (bn_diffs != 0) {
            std.debug.print("[HC-F64-ORACLE PREFILL] FAIL bn128 vs bn32 diffs={d}\n", .{bn_diffs});
            try std.testing.expectEqual(@as(usize, 0), bn_diffs);
        }

        var max_ir_err: f64 = 0.0;
        var max_mix_err: f64 = 0.0;
        const h_in_s = h_in.hostSlice(u16).?;
        const nw_s = norm_w.hostSlice(u16).?;
        const dq_s = down_q.hostSlice(i8).?;
        const ds_s = down_s.hostSlice(f32).?;
        const po_s = prev_out.hostSlice(u16).?;
        const pi_s = prev_inj.hostSlice(u16).?;
        const uq_s = up_q.hostSlice(i8).?;
        const us_s = up_s.hostSlice(f32).?;
        const ir_got = inv_rms.view.hostSlice(f32).?;

        for ([_]usize{ 0, 31, 32 }) |mi| {
            var down_acc: [n_down]f64 = @splat(0.0);
            var n4_row: [k_tot]f64 = undefined;
            for (0..hc_n) |si| {
                const base = mi * k_tot + si * hidden;
                const pi_v: f64 = @floatCast(bf16BitsToF32(pi_s[mi * hc_n + si]));
                var sum_sq: f64 = 0.0;
                var hx: [hidden]f64 = undefined;
                for (0..hidden) |j| {
                    const po_v: f64 = @floatCast(bf16BitsToF32(po_s[mi * hidden + j]));
                    const hi_v: f64 = @floatCast(bf16BitsToF32(h_in_s[base + j]));
                    hx[j] = hi_v + po_v * pi_v;
                    sum_sq += hx[j] * hx[j];
                }
                const inv_r = 1.0 / @sqrt(sum_sq / @as(f64, hidden) + eps);
                const ir_err = @abs(@as(f64, @floatCast(ir_got[mi * hc_n + si])) - inv_r);
                if (ir_err > max_ir_err) max_ir_err = ir_err;
                for (0..hidden) |j| {
                    const nw_v: f64 = @floatCast(bf16BitsToF32(nw_s[si * hidden + j]));
                    n4_row[si * hidden + j] = hx[j] * inv_r * nw_v;
                }
                for (0..8) |b| {
                    var blk: [256]f64 = undefined;
                    const k_off = si * hidden + b * 256;
                    for (0..256) |kk| {
                        const sgn: f64 = if (v1_sign_lut.splitmixSignBit(@intCast(k_off + kk)) == 0) 1.0 else -1.0;
                        blk[kk] = n4_row[k_off + kk] * sgn;
                    }
                    fwht256F64(&blk);
                    const gb = si * 8 + b;
                    for (0..n_down) |r| {
                        var dot: f64 = 0.0;
                        for (0..256) |kk| dot += blk[kk] * @as(f64, @floatFromInt(dq_s[r * k_tot + k_off + kk]));
                        down_acc[r] += dot * @as(f64, @floatCast(ds_s[gb * n_down + r]));
                    }
                }
            }
            var act: [256]f64 = undefined;
            for (0..256) |kk| {
                const a = down_acc[kk];
                const sgn: f64 = if (v1_sign_lut.splitmixSignBit(@intCast(kk)) == 0) 1.0 else -1.0;
                act[kk] = (a / (1.0 + @exp(-a))) * sgn;
            }
            fwht256F64(&act);
            for (0..hidden) |j| {
                var acc: f64 = 0.0;
                for (0..hc_n) |si| {
                    var dot: f64 = 0.0;
                    const w_off = (si * hidden + j) * n_down;
                    for (0..256) |kk| dot += act[kk] * @as(f64, @floatFromInt(uq_s[w_off + kk]));
                    const u = dot * @as(f64, @floatCast(us_s[si * hidden + j]));
                    acc += (1.0 / (1.0 + @exp(-u))) * n4_row[si * hidden + j];
                }
                const want_mx = acc * 0.25;
                const err = @abs(@as(f64, @floatCast(bf16BitsToF32(mx128_s[mi * hidden + j]))) - want_mx);
                if (err > max_mix_err) max_mix_err = err;
            }
        }
        std.debug.print(
            "[HC-F64-ORACLE PREFILL] M=33 (tail) bn128==bn32 max_err(inv_rms={e:.2}, mixed={e:.2})\n",
            .{ max_ir_err, max_mix_err },
        );
        try std.testing.expect(max_ir_err < 1e-3);
        try std.testing.expect(max_mix_err < 0.08); // includes W8A8 down_q (int8) + down_part (f16) + act_q (int8) quantization steps
        std.debug.print("[HC-F64-ORACLE PREFILL] PASS\n", .{});
    }
}

// =============================================================================
// Real Compiled GPU v2 Core-Math Mutants on Served Graphs (with Positive Controls)
// =============================================================================

fn runHcGpuKernelMutants(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    // 1. HcL1FastCore (served graph `hc_l1_fast_write_inj_row1`, M=2):
    //    Positive control (raw unmutated PSO == encodeHcL1Fast across all 4 outputs)
    //    + core-math 1-hit mutant on FWHT Stage-3 butterfly subtraction.
    {
        try arena.reset();
        const m: i32 = 2;
        const h_in = try arena.allocTensor(&.{ 1, m, 8192 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
        const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
        const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const prev_out = try arena.allocTensor(&.{ 1, m, 2048 }, .bfloat16);
        const prev_inj = try arena.allocTensor(&.{ 1, m, 4, 1 }, .bfloat16);
        const hn_clean = try allocGuardedTensor(arena, &.{ 1, m, 8192 }, .bfloat16, false);
        const n4_clean = try allocGuardedTensor(arena, &.{ 1, m, 4, 2048 }, .bfloat16, false);
        const dp_clean = try allocGuardedTensor(arena, &.{ m, 4, 256 }, .float32, false);
        const ip_clean = try allocGuardedTensor(arena, &.{ m, 4, 4 }, .float32, false);
        const hn_ctrl = try allocGuardedTensor(arena, &.{ 1, m, 8192 }, .bfloat16, true);
        const n4_ctrl = try allocGuardedTensor(arena, &.{ 1, m, 4, 2048 }, .bfloat16, true);
        const dp_ctrl = try allocGuardedTensor(arena, &.{ m, 4, 256 }, .float32, true);
        const ip_ctrl = try allocGuardedTensor(arena, &.{ m, 4, 4 }, .float32, true);
        const hn_mut = try allocGuardedTensor(arena, &.{ 1, m, 8192 }, .bfloat16, true);
        const n4_mut = try allocGuardedTensor(arena, &.{ 1, m, 4, 2048 }, .bfloat16, true);
        const dp_mut = try allocGuardedTensor(arena, &.{ m, 4, 256 }, .float32, true);
        const ip_mut = try allocGuardedTensor(arena, &.{ m, 4, 4 }, .float32, true);
        fillDeterministicBf16Scale(h_in.hostSlice(u16).?, 3001, 0.5);
        fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, 3002, 1.0);
        fillDeterministicI8(down_q.hostSlice(i8).?, 3003);
        fillDeterministicF32Range(down_s.hostSlice(f32).?, 3004, 0.002, 0.005);
        fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, 3005, 0.05);
        fillDeterministicBf16Scale(prev_out.hostSlice(u16).?, 3006, 0.25);
        fillDeterministicBf16Scale(prev_inj.hostSlice(u16).?, 3007, 0.5);

        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_msl,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_fn,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_math_mode,
        );
        const mut_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_fn,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_msl,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_math_mode,
            "v[r + bit] = p - q;",
            "v[r + bit] = p + q;",
        );
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcL1Fast(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .norm_w = norm_w,
            .down_q = down_q,
            .down_s = down_s,
            .inj_w = inj_w,
            .prev_out = prev_out,
            .prev_inj = prev_inj,
            .h_next = hn_clean.view,
            .n4 = n4_clean.view,
            .down_part = dp_clean.view,
            .inj_part = ip_clean.view,
            .row_par = true,
        });
        const root = hc.graphs.graph_hc_l1_fast_write_inj_row1.single;
        const p: hc.graphs.HcL1Params = .{ .m_rows = @intCast(m) };
        inline for (.{
            .{ ctrl_pso, hn_ctrl, n4_ctrl, dp_ctrl, ip_ctrl },
            .{ mut_pso, hn_mut, n4_mut, dp_mut, ip_mut },
        }) |arm| {
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, arm[0]);
            try enc.setTensorReadOnly(h_in, comptime hc.common.bufSlot(root, "h_in"));
            try enc.setTensorReadOnly(norm_w, comptime hc.common.bufSlot(root, "norm_w"));
            try enc.setTensorReadOnly(down_q, comptime hc.common.bufSlot(root, "down_q"));
            try enc.setTensorReadOnly(down_s, comptime hc.common.bufSlot(root, "down_s"));
            try enc.setTensorReadOnly(inj_w, comptime hc.common.bufSlot(root, "inj_w"));
            try enc.setTensorReadOnly(prev_out, comptime hc.common.bufSlot(root, "prev_out"));
            try enc.setTensorReadOnly(prev_inj, comptime hc.common.bufSlot(root, "prev_inj"));
            try enc.setTensor(arm[1].view, comptime hc.common.bufSlot(root, "h_next"));
            try enc.setTensor(arm[2].view, comptime hc.common.bufSlot(root, "n4"));
            try enc.setTensor(arm[3].view, comptime hc.common.bufSlot(root, "down_part"));
            try enc.setTensor(arm[4].view, comptime hc.common.bufSlot(root, "inj_part"));
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ @intCast(m), 132, 1 }, .{ 256, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(hn_clean, hn_ctrl, .bfloat16, "hc_l1_ctrl.h_next"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(n4_clean, n4_ctrl, .bfloat16, "hc_l1_ctrl.n4"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(dp_clean, dp_ctrl, .float32, "hc_l1_ctrl.down_part"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip_clean, ip_ctrl, .float32, "hc_l1_ctrl.inj_part"));
        const kills = try countNonSentinelMutantKills(dp_clean, dp_mut, .float32);
        try std.testing.expect(kills > 1000);
        std.debug.print("[HC-GPU-MUTANT 1/5] HcL1FastCore (served write_inj_row1, fwht butterfly) ctrl=0-diff kills={d} PASS\n", .{kills});
    }

    // 2. HcL2U2vCore (served graph `hc_l2_u2v_bm4_inj`, M=4):
    //    Positive control (raw unmutated PSO == encodeHcL2U2v on mixed + inj)
    //    + core-math 1-hit mutant on SIMD shuffle reduction xor(2) -> xor(1).
    {
        try arena.reset();
        const m: i32 = 4;
        const dp = try arena.allocTensor(&.{ m, 4, 256 }, .float32);
        const uq = try arena.allocTensor(&.{ 2048, 4, 256 }, .int8);
        const us = try arena.allocTensor(&.{ 2048, 4 }, .float32);
        const n4 = try arena.allocTensor(&.{ 1, m, 4, 2048 }, .bfloat16);
        const ip = try arena.allocTensor(&.{ m, 4, 4 }, .float32);
        const mx_clean = try allocGuardedTensor(arena, &.{ 1, m, 2048 }, .bfloat16, false);
        const ij_clean = try allocGuardedTensor(arena, &.{ 1, m, 4, 1 }, .bfloat16, false);
        const mx_ctrl = try allocGuardedTensor(arena, &.{ 1, m, 2048 }, .bfloat16, true);
        const ij_ctrl = try allocGuardedTensor(arena, &.{ 1, m, 4, 1 }, .bfloat16, true);
        const mx_mut = try allocGuardedTensor(arena, &.{ 1, m, 2048 }, .bfloat16, true);
        const ij_mut = try allocGuardedTensor(arena, &.{ 1, m, 4, 1 }, .bfloat16, true);
        fillDeterministicF32Range(dp.hostSlice(f32).?, 3101, -0.5, 0.5);
        fillDeterministicI8(uq.hostSlice(i8).?, 3102);
        fillDeterministicF32Range(us.hostSlice(f32).?, 3103, 0.002, 0.005);
        fillDeterministicBf16Scale(n4.hostSlice(u16).?, 3104, 0.5);
        fillDeterministicF32Range(ip.hostSlice(f32).?, 3105, -0.5, 0.5);

        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_msl,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_math_mode,
        );
        const mut_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_msl,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_math_mode,
            "a_ += metal::simd_shuffle_xor(a_, ushort(2));",
            "a_ += metal::simd_shuffle_xor(a_, ushort(1));",
        );
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, .{
            .down_part = dp,
            .up_q = uq,
            .up_s = us,
            .n4 = n4,
            .inj_part = ip,
            .mixed = mx_clean.view,
            .inj = ij_clean.view,
        });
        const root = hc.graphs.graph_hc_l2_u2v_bm4_inj.single;
        const p: hc.graphs.HcL2U2vParams = .{ .n_parts = 4, .inj_dim2 = 4 };
        inline for (.{
            .{ ctrl_pso, mx_ctrl, ij_ctrl },
            .{ mut_pso, mx_mut, ij_mut },
        }) |arm| {
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, arm[0]);
            try enc.setTensorReadOnly(dp, comptime hc.common.bufSlot(root, "down_part"));
            try enc.setTensorReadOnly(uq, comptime hc.common.bufSlot(root, "up_q"));
            try enc.setTensorReadOnly(us, comptime hc.common.bufSlot(root, "up_s"));
            try enc.setTensorReadOnly(n4, comptime hc.common.bufSlot(root, "n4"));
            try enc.setTensorReadOnly(ip, comptime hc.common.bufSlot(root, "inj_part"));
            try enc.setTensor(arm[1].view, comptime hc.common.bufSlot(root, "mixed"));
            try enc.setTensor(arm[2].view, comptime hc.common.bufSlot(root, "inj"));
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 128, 1, 1 }, .{ 256, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(mx_clean, mx_ctrl, .bfloat16, "hc_l2_ctrl.mixed"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ij_clean, ij_ctrl, .bfloat16, "hc_l2_ctrl.inj"));
        const kills = try countNonSentinelMutantKills(mx_clean, mx_mut, .bfloat16);
        try std.testing.expect(kills > 1000);
        std.debug.print("[HC-GPU-MUTANT 2/5] HcL2U2vCore (served bm4_inj, simd_shuffle_xor) ctrl=0-diff kills={d} PASS\n", .{kills});
    }

    // 3. HcPrefillDownCore (served graph `hc_prefill_write_down_split_inj_f16`, M=33):
    //    Positive control (raw unmutated PSO == encodeHcPrefillDown on all 4 outputs)
    //    + core-math 1-hit mutant changing INT8 quant `metal::rint` -> `metal::trunc`.
    {
        try arena.reset();
        const m: i32 = 33;
        const h_in = try arena.allocTensor(&.{ m, 8192 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
        const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
        const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const prev_out = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
        const prev_inj = try arena.allocTensor(&.{ 1, m, 4, 1 }, .bfloat16);
        const hn_clean = try allocGuardedTensor(arena, &.{ m, 8192 }, .bfloat16, false);
        const ir_clean = try allocGuardedTensor(arena, &.{ m, 4 }, .float32, false);
        const dp_clean = try allocGuardedTensor(arena, &.{ 4, m, 256 }, .float16, false);
        const ip_clean = try allocGuardedTensor(arena, &.{ 4, m, 4 }, .float32, false);
        const hn_ctrl = try allocGuardedTensor(arena, &.{ m, 8192 }, .bfloat16, true);
        const ir_ctrl = try allocGuardedTensor(arena, &.{ m, 4 }, .float32, true);
        const dp_ctrl = try allocGuardedTensor(arena, &.{ 4, m, 256 }, .float16, true);
        const ip_ctrl = try allocGuardedTensor(arena, &.{ 4, m, 4 }, .float32, true);
        const hn_mut = try allocGuardedTensor(arena, &.{ m, 8192 }, .bfloat16, true);
        const ir_mut = try allocGuardedTensor(arena, &.{ m, 4 }, .float32, true);
        const dp_mut = try allocGuardedTensor(arena, &.{ 4, m, 256 }, .float16, true);
        const ip_mut = try allocGuardedTensor(arena, &.{ 4, m, 4 }, .float32, true);
        fillDeterministicBf16Scale(h_in.hostSlice(u16).?, 3201, 0.5);
        fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, 3202, 1.0);
        fillDeterministicI8(down_q.hostSlice(i8).?, 3203);
        fillDeterministicF32Range(down_s.hostSlice(f32).?, 3204, 0.002, 0.005);
        fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, 3205, 0.05);
        fillDeterministicBf16Scale(prev_out.hostSlice(u16).?, 3206, 0.25);
        fillDeterministicBf16Scale(prev_inj.hostSlice(u16).?, 3207, 0.5);

        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_msl,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_fn,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_math_mode,
        );
        const mut_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_fn,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_msl,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_math_mode,
            "q0[i] = char(metal::clamp(metal::rint(rot_v[i] * inv), -127.0f, 127.0f));",
            "q0[i] = char(metal::clamp(metal::trunc(rot_v[i] * inv), -127.0f, 127.0f));",
        );
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcPrefillDown(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .norm_w = norm_w,
            .down_q = down_q,
            .down_s = down_s,
            .inj_w = inj_w,
            .prev_out = prev_out,
            .prev_inj = prev_inj,
            .h_next = hn_clean.view,
            .inv_rms = ir_clean.view,
            .down_part = dp_clean.view,
            .inj_part = ip_clean.view,
        });
        const root = hc.graphs.graph_hc_prefill_write_down_split_inj_f16.single;
        const p: hc.graphs.HcPrefillDownParams = .{ .m_rows = @intCast(m) };
        inline for (.{
            .{ ctrl_pso, hn_ctrl, ir_ctrl, dp_ctrl, ip_ctrl },
            .{ mut_pso, hn_mut, ir_mut, dp_mut, ip_mut },
        }) |arm| {
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, arm[0]);
            try enc.setTensorReadOnly(h_in, comptime hc.common.bufSlot(root, "h_in"));
            try enc.setTensorReadOnly(norm_w, comptime hc.common.bufSlot(root, "norm_w"));
            try enc.setTensorReadOnly(down_q, comptime hc.common.bufSlot(root, "down_q"));
            try enc.setTensorReadOnly(down_s, comptime hc.common.bufSlot(root, "down_s"));
            try enc.setTensorReadOnly(inj_w, comptime hc.common.bufSlot(root, "inj_w"));
            try enc.setTensorReadOnly(prev_out, comptime hc.common.bufSlot(root, "prev_out"));
            try enc.setTensorReadOnly(prev_inj, comptime hc.common.bufSlot(root, "prev_inj"));
            try enc.setTensor(arm[1].view, comptime hc.common.bufSlot(root, "h_next"));
            try enc.setTensor(arm[2].view, comptime hc.common.bufSlot(root, "inv_rms"));
            try enc.setTensor(arm[3].view, comptime hc.common.bufSlot(root, "down_part"));
            try enc.setTensor(arm[4].view, comptime hc.common.bufSlot(root, "inj_part"));
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 8, 1, 1 }, .{ 256, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(hn_clean, hn_ctrl, .bfloat16, "hc_pd_ctrl.h_next"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ir_clean, ir_ctrl, .float32, "hc_pd_ctrl.inv_rms"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(dp_clean, dp_ctrl, .float16, "hc_pd_ctrl.down_part"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip_clean, ip_ctrl, .float32, "hc_pd_ctrl.inj_part"));
        const kills = try countNonSentinelMutantKills(dp_clean, dp_mut, .float16);
        try std.testing.expect(kills > 1000);
        std.debug.print("[HC-GPU-MUTANT 3/5] HcPrefillDownCore (served write_inj_f16, rint->trunc) ctrl=0-diff kills={d} PASS\n", .{kills});
    }

    // 4. HcSiluQuantRfPartCore (served graph `hc_silu_quant_rf_part_inj_f16`, M=16):
    //    Positive control (raw unmutated PSO == encodeHcSiluQuantRfPart on act_q + act_s + inj)
    //    + core-math 1-hit mutant dropping partial u3.xy in sk_cnt==4 pairwise sum tree (checked on act_q).
    {
        try arena.reset();
        const m: i32 = 16;
        const dp = try arena.allocTensor(&.{ 4, m, 256 }, .float16);
        const ip = try arena.allocTensor(&.{ 4, m, 4 }, .float32);
        const aq_clean = try allocGuardedTensor(arena, &.{ m, 256 }, .int8, false);
        const as_clean = try allocGuardedTensor(arena, &.{m}, .float32, false);
        const ij_clean = try allocGuardedTensor(arena, &.{ 1, m, 4, 1 }, .bfloat16, false);
        const aq_ctrl = try allocGuardedTensor(arena, &.{ m, 256 }, .int8, true);
        const as_ctrl = try allocGuardedTensor(arena, &.{m}, .float32, true);
        const ij_ctrl = try allocGuardedTensor(arena, &.{ 1, m, 4, 1 }, .bfloat16, true);
        const aq_mut = try allocGuardedTensor(arena, &.{ m, 256 }, .int8, true);
        const as_mut = try allocGuardedTensor(arena, &.{m}, .float32, true);
        const ij_mut = try allocGuardedTensor(arena, &.{ 1, m, 4, 1 }, .bfloat16, true);
        fillDeterministicF16Scale(dp.hostSlice(u16).?, 3301, 0.5);
        fillDeterministicF32Range(ip.hostSlice(f32).?, 3302, -0.5, 0.5);

        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_msl,
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_fn,
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_math_mode,
        );
        const mut_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_fn,
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_msl,
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_math_mode,
            "(float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)))",
            "(float4(as_type<half4>(u2.xy)) + float4(0.0f))",
        );
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcSiluQuantRfPart(ctx.dev, &ctx.pipelines, &enc, .{
            .down_part = dp,
            .inj_part = ip,
            .act_q = aq_clean.view,
            .act_s = as_clean.view,
            .inj = ij_clean.view,
        });
        const root = hc.graphs.graph_hc_silu_quant_rf_part_inj_f16.single;
        const p: hc.graphs.HcSiluQuantRfPartParams = .{ .m_rows = @intCast(m), .sk_cnt = 4 };
        inline for (.{
            .{ ctrl_pso, aq_ctrl, as_ctrl, ij_ctrl },
            .{ mut_pso, aq_mut, as_mut, ij_mut },
        }) |arm| {
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, arm[0]);
            try enc.setTensorReadOnly(dp, comptime hc.common.bufSlot(root, "down_part"));
            try enc.setTensorReadOnly(ip, comptime hc.common.bufSlot(root, "inj_part"));
            try enc.setTensor(arm[1].view, comptime hc.common.bufSlot(root, "act_q"));
            try enc.setTensor(arm[2].view, comptime hc.common.bufSlot(root, "act_s"));
            try enc.setTensor(arm[3].view, comptime hc.common.bufSlot(root, "inj"));
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 4, 1, 1 }, .{ 128, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(aq_clean, aq_ctrl, .int8, "hc_sq_ctrl.act_q"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(as_clean, as_ctrl, .float32, "hc_sq_ctrl.act_s"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ij_clean, ij_ctrl, .bfloat16, "hc_sq_ctrl.inj"));
        const kills = try countNonSentinelMutantKills(aq_clean, aq_mut, .int8);
        try std.testing.expect(kills > 1000);
        std.debug.print("[HC-GPU-MUTANT 4/5] HcSiluQuantRfPartCore (served inj_f16, sk4 sum tree -> act_q) ctrl=0-diff kills={d} PASS\n", .{kills});
    }

    // 5. HcUpMixPrefillFromHCore (served graph `hc_up_mix_prefill_from_h_bn128_swz1`, M=32):
    //    Positive control (raw unmutated PSO == encodeHcUpMixPrefillFromH on mixed)
    //    + core-math 1-hit mutant removing BF16 rounding point on `n_norm_`.
    {
        try arena.reset();
        const m: i32 = 32;
        const aq = try arena.allocTensor(&.{ m, 256 }, .int8);
        const as = try arena.allocTensor(&.{m}, .float32);
        const uq = try arena.allocTensor(&.{ 4, 2048, 256 }, .int8);
        const us = try arena.allocTensor(&.{ 4, 2048 }, .float32);
        const hc_buf = try arena.allocTensor(&.{ m, 8192 }, .bfloat16);
        const nw = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const ir = try arena.allocTensor(&.{ m, 4 }, .float32);
        const mx_clean = try allocGuardedTensor(arena, &.{ 1, m, 2048 }, .bfloat16, false);
        const mx_ctrl = try allocGuardedTensor(arena, &.{ 1, m, 2048 }, .bfloat16, true);
        const mx_mut = try allocGuardedTensor(arena, &.{ 1, m, 2048 }, .bfloat16, true);
        fillDeterministicI8(aq.hostSlice(i8).?, 3401);
        fillDeterministicF32Range(as.hostSlice(f32).?, 3402, 0.005, 0.02);
        fillDeterministicI8(uq.hostSlice(i8).?, 3403);
        fillDeterministicF32Range(us.hostSlice(f32).?, 3404, 0.002, 0.005);
        fillDeterministicBf16Scale(hc_buf.hostSlice(u16).?, 3405, 0.5);
        fillDeterministicBf16Scale(nw.hostSlice(u16).?, 3406, 1.0);
        fillDeterministicF32Range(ir.hostSlice(f32).?, 3407, 0.8, 1.2);

        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_msl,
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_fn,
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_math_mode,
        );
        const mut_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_fn,
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_msl,
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_math_mode,
            "const float n_norm_ = float(bfloat(float(h_val_) * ir_s_ptr[r_idx_]));",
            "const float n_norm_ = float(h_val_) * ir_s_ptr[r_idx_];",
        );
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = aq,
            .act_s = as,
            .up_q = uq,
            .up_s = us,
            .h_cur = hc_buf,
            .norm_w = nw,
            .inv_rms = ir,
            .mixed = mx_clean.view,
            .variant = .bn128_swz1,
        });
        const root = hc.graphs.graph_hc_up_mix_prefill_from_h_bn128_swz1.single;
        const p: hc.graphs.HcUpMixPrefillParams = .{ .m_rows = @intCast(m) };
        inline for (.{
            .{ ctrl_pso, mx_ctrl },
            .{ mut_pso, mx_mut },
        }) |arm| {
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, arm[0]);
            try enc.setTensorReadOnly(aq, comptime hc.common.bufSlot(root, "act_q"));
            try enc.setTensorReadOnly(as, comptime hc.common.bufSlot(root, "act_s"));
            try enc.setTensorReadOnly(uq, comptime hc.common.bufSlot(root, "up_q"));
            try enc.setTensorReadOnly(us, comptime hc.common.bufSlot(root, "up_s"));
            try enc.setTensorReadOnly(hc_buf, comptime hc.common.bufSlot(root, "h_cur"));
            try enc.setTensorReadOnly(nw, comptime hc.common.bufSlot(root, "norm_w"));
            try enc.setTensorReadOnly(ir, comptime hc.common.bufSlot(root, "inv_rms"));
            try enc.setTensor(arm[1].view, comptime hc.common.bufSlot(root, "mixed"));
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 16, 1, 1 }, .{ 128, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(mx_clean, mx_ctrl, .bfloat16, "hc_um_ctrl.mixed"));
        const kills = try countNonSentinelMutantKills(mx_clean, mx_mut, .bfloat16);
        try std.testing.expect(kills > 1000);
        std.debug.print("[HC-GPU-MUTANT 5/5] HcUpMixPrefillFromHCore (served bn128_swz1, bf16 rounding) ctrl=0-diff kills={d} PASS\n", .{kills});
    }
}

// =============================================================================
// Accepted Non-Recorded Edge Cases & Zero-Row FLOOR_S Guards vs Verbatim v1
// =============================================================================

fn runHcEdgeCaseV1Comparisons(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    // 1. MODE 15 no_inj at M=17 (< BM=32 tail) with row 0 all-zero (FLOOR_S guard).
    {
        try arena.reset();
        const m: i32 = 17;
        const h_in = try arena.allocTensor(&.{ m, 8192 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
        const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
        const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        fillDeterministicBf16Scale(h_in.hostSlice(u16).?, 4101, 0.5);
        @memset(h_in.hostSlice(u16).?[0..8192], 0); // row 0 all-zero -> exercises FLOOR_S
        fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, 4102, 1.0);
        fillDeterministicI8(down_q.hostSlice(i8).?, 4103);
        fillDeterministicF32Range(down_s.hostSlice(f32).?, 4104, 0.001, 0.005);
        fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, 4105, 0.05);

        const ir1 = try allocGuardedTensor(arena, &.{ m, 4 }, .float32, false);
        const ir2 = try allocGuardedTensor(arena, &.{ m, 4 }, .float32, true);
        const dp1 = try allocGuardedTensor(arena, &.{ 4, m, 256 }, .float16, false);
        const dp2 = try allocGuardedTensor(arena, &.{ 4, m, 256 }, .float16, true);

        const ins = [_]qs.Tensor{ h_in, norm_w, down_q, down_s, inj_w };
        const outs = [_]qs.Tensor{ ir1.view, dp1.view };
        const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}", .{
            v1_sign_lut.SIGN_LUT_HEADER,
            v1_mpp_header,
            "#define MEGA_REGH 0\n#define HC_MODE 15\n#define HC_WITH_WRITE 0\n#define SPLIT_K_PART 1\n#define HC_WITH_INJ 0\n#define PART_F16 1\n#define HC15_DB2 0\n",
        });
        defer allocator.free(hdr);
        // Unmapped non-served no-inj variant: read served _inj sibling's TSV math_mode.
        const pd_mm = try harness.servedMathModeForBaseName("tnx_hc15_norm_down_silu_quant_rf_prefill_split_inj_f16");
        const desc: qs.custom_kernel.KernelDesc = .{
            .name = "tnx_hc15_norm_down_silu_quant_rf_prefill_split_f16",
            .input_names = &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w" },
            .output_names = &.{ "inv_rms", "down_part" },
            .source = v1_hc_src,
            .header = hdr,
            .atomic_outputs = false,
            .math_mode = pd_mm,
        };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "MEGA_SWZ_SK", .value = .{ .int = 1 } },
            .{ .name = "HC", .value = .{ .int = 4 } },
            .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
            .{ .name = "BM", .value = .{ .int = 32 } },
            .{ .name = "NSG", .value = .{ .int = 8 } },
            .{ .name = "MT_DOWN", .value = .{ .int = 1 } },
            .{ .name = "EPS_BITS", .value = .{ .int = 897988541 } },
            .{ .name = "WITH_INJ", .value = .{ .int = 0 } },
            .{ .name = "SPLIT_K", .value = .{ .int = 4 } },
            .{ .name = "MEGA_FAST", .value = .{ .int = 1 } },
            .{ .name = "MEGA_1PASS", .value = .{ .int = 1 } },
        };
        var gen = try qs.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
        defer gen.deinit(allocator);
        const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, pd_mm);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_pso, gen.shape_infos, &ins, &outs, .{ 4 * 256, 1, 1 }, .{ 256, 1, 1 }, null);
        _ = try hc.encodeHcPrefillDown(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .norm_w = norm_w,
            .down_q = down_q,
            .down_s = down_s,
            .inv_rms = ir2.view,
            .down_part = dp2.view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ir1, ir2, .float32, "edge_pd_noinj.inv_rms"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(dp1, dp2, .float16, "edge_pd_noinj.down_part"));
        std.debug.print("[HC-EDGE 1/4] MODE15 no_inj M=17 tail + zero-row FLOOR_S 0-ULP PASS\n", .{});
    }

    // 2. MODE 5 no_inj at M=17 (unaligned % 4 tail) with row 0 all-zero (FLOOR_S guard).
    {
        try arena.reset();
        const m: i32 = 17;
        const dp = try arena.allocTensor(&.{ 4, m, 256 }, .float16);
        fillDeterministicF16Scale(dp.hostSlice(u16).?, 4201, 0.5);
        for (0..4) |sk| {
            const off = sk * @as(usize, @intCast(m)) * 256;
            @memset(dp.hostSlice(u16).?[off .. off + 256], 0); // row 0 all-zero -> FLOOR_S
        }

        const aq1 = try allocGuardedTensor(arena, &.{ m, 256 }, .int8, false);
        const aq2 = try allocGuardedTensor(arena, &.{ m, 256 }, .int8, true);
        const as1 = try allocGuardedTensor(arena, &.{m}, .float32, false);
        const as2 = try allocGuardedTensor(arena, &.{m}, .float32, true);

        const ins = [_]qs.Tensor{dp};
        const outs = [_]qs.Tensor{ aq1.view, as1.view };
        const hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{
            v1_sign_lut.SIGN_LUT_HEADER,
            "#define HC_MODE 5\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_PART 0\n#define PART_F16 1\n#define HC5_FAST 0\n",
        });
        defer allocator.free(hdr);
        // Unmapped non-served no-inj variant: read served _inj sibling's TSV math_mode.
        const sq_mm = try harness.servedMathModeForBaseName("tnx_hc_silu_quant_rf_part_inj_f16");
        const desc: qs.custom_kernel.KernelDesc = .{
            .name = "tnx_hc_silu_quant_rf_part_f16",
            .input_names = &.{"down_part"},
            .output_names = &.{ "act_q", "act_s" },
            .source = v1_hc_src,
            .header = hdr,
            .atomic_outputs = false,
            .math_mode = sq_mm,
        };
        var gen = try qs.custom_kernel.generateSource(allocator, desc, &ins, &outs, &.{});
        defer gen.deinit(allocator);
        const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, sq_mm);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_pso, gen.shape_infos, &ins, &outs, .{ 5 * 128, 1, 1 }, .{ 128, 1, 1 }, null);
        _ = try hc.encodeHcSiluQuantRfPart(ctx.dev, &ctx.pipelines, &enc, .{
            .down_part = dp,
            .act_q = aq2.view,
            .act_s = as2.view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(aq1, aq2, .int8, "edge_sq_noinj.act_q"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(as1, as2, .float32, "edge_sq_noinj.act_s"));
        try std.testing.expectEqual(@as(f32, 1e-20), as2.view.hostSlice(f32).?[0]);
        std.debug.print("[HC-EDGE 2/4] MODE5 no_inj M=17 tail + zero-row FLOOR_S 0-ULP PASS\n", .{});
    }

    // 3 & 4. MODE 6 cross-boundary shapes: BN=128 at M=17 (< BM=32 tail) and BN=32 at M=77 (> 64 multi-tile + tail).
    const um_cases = [_]struct { record_line: u32, m: i32, variant: hc.up_mix_prefill.TileVariant, label: []const u8 }{
        .{ .record_line = 131, .m = 17, .variant = .bn128_swz1, .label = "[HC-EDGE 3/4] MODE6 BN=128 SWZ=1 M=17 (<32 tail)" },
        .{ .record_line = 252, .m = 77, .variant = .bn32_swz0, .label = "[HC-EDGE 4/4] MODE6 BN=32 SWZ=0 M=77 (>64 multi-tile+tail)" },
    };
    for (um_cases, 0..) |uc, ci| {
        var found_row: ?table.DispatchRow = null;
        for (table.ROWS) |r| {
            if (r.record_line == uc.record_line) {
                found_row = r;
                break;
            }
        }
        const row = found_row orelse return error.MissingHcSpec;
        try arena.reset();
        const aq = try arena.allocTensor(&.{ uc.m, 256 }, .int8);
        const as = try arena.allocTensor(&.{uc.m}, .float32);
        const uq = try arena.allocTensor(&.{ 4, 2048, 256 }, .int8);
        const us = try arena.allocTensor(&.{ 4, 2048 }, .float32);
        const hc_buf = try arena.allocTensor(&.{ uc.m, 8192 }, .bfloat16);
        const nw = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const ir = try arena.allocTensor(&.{ uc.m, 4 }, .float32);
        fillDeterministicI8(aq.hostSlice(i8).?, 4301 + ci * 10);
        fillDeterministicF32Range(as.hostSlice(f32).?, 4302 + ci * 10, 0.005, 0.02);
        fillDeterministicI8(uq.hostSlice(i8).?, 4303 + ci * 10);
        fillDeterministicF32Range(us.hostSlice(f32).?, 4304 + ci * 10, 0.001, 0.005);
        fillDeterministicBf16Scale(hc_buf.hostSlice(u16).?, 4305 + ci * 10, 0.5);
        fillDeterministicBf16Scale(nw.hostSlice(u16).?, 4306 + ci * 10, 1.0);
        fillDeterministicF32Range(ir.hostSlice(f32).?, 4307 + ci * 10, 0.8, 1.2);

        const mx1 = try allocGuardedTensor(arena, &.{ 1, uc.m, 2048 }, .bfloat16, false);
        const mx2 = try allocGuardedTensor(arena, &.{ 1, uc.m, 2048 }, .bfloat16, true);
        const ins = [_]qs.Tensor{ aq, as, uq, us, hc_buf, nw, ir };
        const outs = [_]qs.Tensor{mx1.view};
        var v1 = try compileV1HcUpMixPrefillFromH(allocator, ctx, row, &ins, &outs);
        defer v1.deinit(allocator);

        const m_tiles: u32 = (@as(u32, @intCast(uc.m)) + 31) / 32;
        const d_tiles: u32 = if (uc.variant == .bn128_swz1) 16 else 64;
        const grid_th: [3]u32 = .{ d_tiles * 128, m_tiles, 1 };

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid_th, .{ 128, 1, 1 }, null);
        _ = try hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = aq,
            .act_s = as,
            .up_q = uq,
            .up_s = us,
            .h_cur = hc_buf,
            .norm_w = nw,
            .inv_rms = ir,
            .mixed = mx2.view,
            .variant = uc.variant,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(mx1, mx2, .bfloat16, uc.label));
        std.debug.print("{s} 0-ULP PASS\n", .{uc.label});
    }

    // 5. L1 accepted domain closure (M = 2..16 across all 4 row1 variants vs verbatim v1).
    const l1_rows = [_]u32{ 4, 82, 106, 748 };
    const l1_ms = [_]i32{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var l1_domain_checked: usize = 0;
    for (l1_rows) |rec_line| {
        var found_row: ?table.DispatchRow = null;
        for (table.ROWS) |r| {
            if (r.record_line == rec_line) {
                found_row = r;
                break;
            }
        }
        const row = found_row orelse return error.MissingHcSpec;
        const s = row.hc_l1_fast orelse return error.MissingHcSpec;
        for (l1_ms) |m_i| {
            const m_u: u32 = @intCast(m_i);
            const seed: u64 = @as(u64, rec_line) * 20011 + m_u;
            try arena.reset();
            const h_in = try arena.allocTensor(&.{ 1, m_i, 8192 }, .bfloat16);
            const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
            const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
            const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
            const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
            const prev_out = if (s.with_write) try arena.allocTensor(&.{ 1, m_i, 2048 }, .bfloat16) else null;
            const prev_inj = if (s.with_write) try arena.allocTensor(&.{ 1, m_i, 4, 1 }, .bfloat16) else null;

            fillDeterministicBf16Scale(h_in.hostSlice(u16).?, seed + 1, 0.5);
            fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, seed + 2, 1.0);
            fillDeterministicI8(down_q.hostSlice(i8).?, seed + 3);
            fillDeterministicF32Range(down_s.hostSlice(f32).?, seed + 4, 0.001, 0.005);
            fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, seed + 5, 0.05);
            if (prev_out) |po| fillDeterministicBf16Scale(po.hostSlice(u16).?, seed + 6, 0.25);
            if (prev_inj) |pi| fillDeterministicBf16Scale(pi.hostSlice(u16).?, seed + 7, 0.5);

            const hn1 = if (s.with_write) try allocGuardedTensor(arena, &.{ 1, m_i, 8192 }, .bfloat16, false) else null;
            const hn2 = if (s.with_write) try allocGuardedTensor(arena, &.{ 1, m_i, 8192 }, .bfloat16, true) else null;
            const n4_1 = try allocGuardedTensor(arena, &.{ 1, m_i, 4, 2048 }, .bfloat16, false);
            const n4_2 = try allocGuardedTensor(arena, &.{ 1, m_i, 4, 2048 }, .bfloat16, true);
            const dp1 = try allocGuardedTensor(arena, &.{ m_i, 4, 256 }, .float32, false);
            const dp2 = try allocGuardedTensor(arena, &.{ m_i, 4, 256 }, .float32, true);
            const ip1 = try allocGuardedTensor(arena, &.{ m_i, 4, 4 }, .float32, false);
            const ip2 = try allocGuardedTensor(arena, &.{ m_i, 4, 4 }, .float32, true);

            var in_arr: [7]qs.Tensor = undefined;
            var out_arr: [4]qs.Tensor = undefined;
            const ins: []const qs.Tensor = if (s.with_write) blk: {
                in_arr = .{ h_in, norm_w, down_q, down_s, inj_w, prev_out.?, prev_inj.? };
                break :blk in_arr[0..7];
            } else blk: {
                in_arr[0..5].* = .{ h_in, norm_w, down_q, down_s, inj_w };
                break :blk in_arr[0..5];
            };
            const outs: []const qs.Tensor = if (s.with_write) blk: {
                out_arr = .{ hn1.?.view, n4_1.view, dp1.view, ip1.view };
                break :blk out_arr[0..4];
            } else blk: {
                out_arr[0..3].* = .{ n4_1.view, dp1.view, ip1.view };
                break :blk out_arr[0..3];
            };

            var v1 = try compileV1HcL1Fast(allocator, ctx, row, ins, outs);
            defer v1.deinit(allocator);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, outs, .{ m_u * 256, hc.l1_fast.TOTAL_TGS, 1 }, .{ 256, 1, 1 }, null);
            _ = try hc.encodeHcL1Fast(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = h_in,
                .norm_w = norm_w,
                .down_q = down_q,
                .down_s = down_s,
                .inj_w = if (s.with_inj) inj_w else null,
                .prev_out = prev_out,
                .prev_inj = prev_inj,
                .h_next = if (hn2) |g| g.view else null,
                .n4 = n4_2.view,
                .down_part = dp2.view,
                .inj_part = ip2.view,
                .row_par = true,
            });
            enc.end();
            _ = try cb.commitAndWait();

            if (s.with_write) try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(hn1.?, hn2.?, .bfloat16, "edge_l1_m2_16.h_next"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(n4_1, n4_2, .bfloat16, "edge_l1_m2_16.n4"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(dp1, dp2, .float32, "edge_l1_m2_16.down_part"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip1, ip2, .float32, "edge_l1_m2_16.inj_part"));
            l1_domain_checked += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 60), l1_domain_checked);
    std.debug.print("[HC-EDGE 5/5] L1 M=2..16 x all 4 row1 variants (60/60 shapes) 0-ULP PASS\n", .{});
}

// =============================================================================
// Per-Row Verification & Paired A/B/B/A over all 29 Recorded Served HC Rows
// =============================================================================

pub fn runHcPerRowVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = qs.Context.init(allocator) catch |err| {
        std.debug.print("Metal init failed: {s}\n", .{@errorName(err)});
        return err;
    };
    defer ctx.deinit();

    // 1.5 GiB arena accommodates M=17724 prefill write shapes (h_in + 2x h_next + prev_out + 2x down_part).
    var arena = try ctx.createArena(1536 * 1024 * 1024);
    defer arena.deinit();

    var covered_rows: usize = 0;
    var total_shapes: usize = 0;
    var weighted_v1: f64 = 0.0;
    var weighted_v2: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    var abba_rows_buf: [64]AbbaRowRecord = undefined;
    var abba_row_count: usize = 0;

    for (table.ROWS) |row| {
        if (!isHcFamily(row.family)) continue;
        const v2_id = row.v2_graph orelse return error.UncoveredHcRow;
        covered_rows += 1;

        var row_w_v1: f64 = 0.0;
        var row_w_v2: f64 = 0.0;
        var row_w_sum: f64 = 0.0;

        for (row.shapes) |shape| {
            total_shapes += 1;
            const m: u32 = shape.n_dim;
            const m_i: i32 = @intCast(m);
            const seed: u64 = @as(u64, row.record_line) * 10007 + m;
            try arena.reset();

            switch (row.family) {
                .hc_l1_fast => {
                    const s = row.hc_l1_fast.?;
                    const h_in = try arena.allocTensor(&.{ 1, m_i, 8192 }, .bfloat16);
                    const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
                    const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
                    const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
                    const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
                    const prev_out = if (s.with_write) try arena.allocTensor(&.{ 1, m_i, 2048 }, .bfloat16) else null;
                    // On M=1 (ROW_PAR=0) v1 recorded prev_inj with 1D-contiguous suffix `bfloat16_tc`;
                    // pass shape [4] when M==1 and [1, M, 4, 1] when M>=2 so gen.fn_name_z == row.pipeline.
                    const prev_inj = if (s.with_write)
                        (if (m == 1)
                            try arena.allocTensor(&.{4}, .bfloat16)
                        else
                            try arena.allocTensor(&.{ 1, m_i, 4, 1 }, .bfloat16))
                    else
                        null;

                    fillDeterministicBf16Scale(h_in.hostSlice(u16).?, seed + 1, 0.5);
                    fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, seed + 2, 1.0);
                    fillDeterministicI8(down_q.hostSlice(i8).?, seed + 3);
                    fillDeterministicF32Range(down_s.hostSlice(f32).?, seed + 4, 0.001, 0.005);
                    fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, seed + 5, 0.05);
                    if (prev_out) |po| fillDeterministicBf16Scale(po.hostSlice(u16).?, seed + 6, 0.25);
                    if (prev_inj) |pi| fillDeterministicBf16Scale(pi.hostSlice(u16).?, seed + 7, 0.5);

                    const hn1 = if (s.with_write) try allocGuardedTensor(&arena, &.{ 1, m_i, 8192 }, .bfloat16, false) else null;
                    const hn2 = if (s.with_write) try allocGuardedTensor(&arena, &.{ 1, m_i, 8192 }, .bfloat16, true) else null;
                    const n4_1 = try allocGuardedTensor(&arena, &.{ 1, m_i, 4, 2048 }, .bfloat16, false);
                    const n4_2 = try allocGuardedTensor(&arena, &.{ 1, m_i, 4, 2048 }, .bfloat16, true);
                    const dp1 = try allocGuardedTensor(&arena, &.{ m_i, 4, 256 }, .float32, false);
                    const dp2 = try allocGuardedTensor(&arena, &.{ m_i, 4, 256 }, .float32, true);
                    const ip1 = try allocGuardedTensor(&arena, &.{ m_i, 4, 4 }, .float32, false);
                    const ip2 = try allocGuardedTensor(&arena, &.{ m_i, 4, 4 }, .float32, true);

                    var in_arr: [7]qs.Tensor = undefined;
                    var out_arr: [4]qs.Tensor = undefined;
                    const ins: []const qs.Tensor = if (s.with_write) blk: {
                        in_arr = .{ h_in, norm_w, down_q, down_s, inj_w, prev_out.?, prev_inj.? };
                        break :blk in_arr[0..7];
                    } else blk: {
                        in_arr[0..5].* = .{ h_in, norm_w, down_q, down_s, inj_w };
                        break :blk in_arr[0..5];
                    };
                    const outs: []const qs.Tensor = if (s.with_write) blk: {
                        out_arr = .{ hn1.?.view, n4_1.view, dp1.view, ip1.view };
                        break :blk out_arr[0..4];
                    } else blk: {
                        out_arr[0..3].* = .{ n4_1.view, dp1.view, ip1.view };
                        break :blk out_arr[0..3];
                    };

                    var v1 = try compileV1HcL1Fast(allocator, &ctx, row, ins, outs);
                    defer v1.deinit(allocator);

                    const v2_spec: hc.HcL1FastSpec = .{
                        .h_in = h_in,
                        .norm_w = norm_w,
                        .down_q = down_q,
                        .down_s = down_s,
                        .inj_w = if (s.with_inj) inj_w else null,
                        .prev_out = prev_out,
                        .prev_inj = prev_inj,
                        .h_next = if (hn2) |g| g.view else null,
                        .n4 = n4_2.view,
                        .down_part = dp2.view,
                        .inj_part = ip2.view,
                        .row_par = s.row_par,
                    };

                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, outs, shape.grid, shape.tg, null);
                        const res = try hc.encodeHcL1Fast(ctx.dev, &ctx.pipelines, &enc, v2_spec);
                        try std.testing.expectEqualStrings(v2_id, res.graph_name);
                        try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1] / shape.tg[1], shape.grid[2] / shape.tg[2] }, res.grid);
                        try std.testing.expectEqual(shape.tg, res.tg);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    if (s.with_write) try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(hn1.?, hn2.?, .bfloat16, "hc_l1.h_next"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(n4_1, n4_2, .bfloat16, "hc_l1.n4"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(dp1, dp2, .float32, "hc_l1.down_part"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip1, ip2, .float32, "hc_l1.inj_part"));

                    if (run_timing) {
                        const Runner = struct {
                            v1p: *const V1Compiled,
                            ins_: []const qs.Tensor,
                            outs_: []const qs.Tensor,
                            sh: table.RecordedShape,
                            v2s: hc.HcL1FastSpec,
                            fn runV1(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn runV2(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcL1Fast(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn timeV1(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                            fn timeV2(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcL1Fast(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                        };
                        const t = try runPairedAbba(&ctx, Runner, .{ .v1p = &v1, .ins_ = ins, .outs_ = outs, .sh = shape, .v2s = v2_spec });
                        const w: f64 = @floatFromInt(shape.count);
                        row_w_v1 += t.v1_us * w;
                        row_w_v2 += t.v2_us * w;
                        row_w_sum += w;
                    }
                },

                .hc_l2_u2v => {
                    const s = row.hc_l2_u2v.?;
                    const dp = try arena.allocTensor(&.{ m_i, 4, 256 }, .float32);
                    const uq = try arena.allocTensor(&.{ 2048, 4, 256 }, .int8);
                    const us = try arena.allocTensor(&.{ 2048, 4 }, .float32);
                    const n4 = try arena.allocTensor(&.{ 1, m_i, 4, 2048 }, .bfloat16);
                    const ip = if (s.with_inj) try arena.allocTensor(&.{ m_i, 4, 4 }, .float32) else null;

                    fillDeterministicF32Range(dp.hostSlice(f32).?, seed + 1, -0.5, 0.5);
                    fillDeterministicI8(uq.hostSlice(i8).?, seed + 2);
                    fillDeterministicF32Range(us.hostSlice(f32).?, seed + 3, 0.001, 0.005);
                    fillDeterministicBf16Scale(n4.hostSlice(u16).?, seed + 4, 0.5);
                    if (ip) |t| fillDeterministicF32Range(t.hostSlice(f32).?, seed + 5, -0.5, 0.5);

                    const mx1 = try allocGuardedTensor(&arena, &.{ 1, m_i, 2048 }, .bfloat16, false);
                    const mx2 = try allocGuardedTensor(&arena, &.{ 1, m_i, 2048 }, .bfloat16, true);
                    const ij1 = if (s.with_inj) try allocGuardedTensor(&arena, &.{ 1, m_i, 4, 1 }, .bfloat16, false) else null;
                    const ij2 = if (s.with_inj) try allocGuardedTensor(&arena, &.{ 1, m_i, 4, 1 }, .bfloat16, true) else null;

                    var in_arr: [5]qs.Tensor = undefined;
                    var out_arr: [2]qs.Tensor = undefined;
                    const ins: []const qs.Tensor = if (s.with_inj) blk: {
                        in_arr = .{ dp, uq, us, n4, ip.? };
                        break :blk in_arr[0..5];
                    } else blk: {
                        in_arr[0..4].* = .{ dp, uq, us, n4 };
                        break :blk in_arr[0..4];
                    };
                    const outs: []const qs.Tensor = if (s.with_inj) blk: {
                        out_arr = .{ mx1.view, ij1.?.view };
                        break :blk out_arr[0..2];
                    } else blk: {
                        out_arr[0] = mx1.view;
                        break :blk out_arr[0..1];
                    };

                    var v1 = try compileV1HcL2U2v(allocator, &ctx, row, ins, outs);
                    defer v1.deinit(allocator);

                    const v2_spec: hc.HcL2U2vSpec = .{
                        .down_part = dp,
                        .up_q = uq,
                        .up_s = us,
                        .n4 = n4,
                        .inj_part = ip,
                        .mixed = mx2.view,
                        .inj = if (ij2) |g| g.view else null,
                        .bm_override = s.bm,
                    };

                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, outs, shape.grid, shape.tg, null);
                        const res = try hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, v2_spec);
                        try std.testing.expectEqualStrings(v2_id, res.graph_name);
                        try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1] / shape.tg[1], shape.grid[2] / shape.tg[2] }, res.grid);
                        try std.testing.expectEqual(shape.tg, res.tg);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(mx1, mx2, .bfloat16, "hc_l2.mixed"));
                    if (s.with_inj) try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ij1.?, ij2.?, .bfloat16, "hc_l2.inj"));

                    if (run_timing) {
                        const Runner = struct {
                            v1p: *const V1Compiled,
                            ins_: []const qs.Tensor,
                            outs_: []const qs.Tensor,
                            sh: table.RecordedShape,
                            v2s: hc.HcL2U2vSpec,
                            fn runV1(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn runV2(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcL2U2v(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn timeV1(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                            fn timeV2(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcL2U2v(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                        };
                        const t = try runPairedAbba(&ctx, Runner, .{ .v1p = &v1, .ins_ = ins, .outs_ = outs, .sh = shape, .v2s = v2_spec });
                        const w: f64 = @floatFromInt(shape.count);
                        row_w_v1 += t.v1_us * w;
                        row_w_v2 += t.v2_us * w;
                        row_w_sum += w;
                    }
                },

                .hc_prefill_down => {
                    const s = row.hc_prefill_down.?;
                    const h_in = try arena.allocTensor(&.{ m_i, 8192 }, .bfloat16);
                    const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
                    const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
                    const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
                    const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
                    const prev_out = if (s.with_write) try arena.allocTensor(&.{ m_i, 2048 }, .bfloat16) else null;
                    const prev_inj = if (s.with_write) try arena.allocTensor(&.{ 1, m_i, 4, 1 }, .bfloat16) else null;

                    fillDeterministicBf16Scale(h_in.hostSlice(u16).?, seed + 1, 0.5);
                    fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, seed + 2, 1.0);
                    fillDeterministicI8(down_q.hostSlice(i8).?, seed + 3);
                    fillDeterministicF32Range(down_s.hostSlice(f32).?, seed + 4, 0.001, 0.005);
                    fillDeterministicBf16Scale(inj_w.hostSlice(u16).?, seed + 5, 0.05);
                    if (prev_out) |po| fillDeterministicBf16Scale(po.hostSlice(u16).?, seed + 6, 0.25);
                    if (prev_inj) |pi| fillDeterministicBf16Scale(pi.hostSlice(u16).?, seed + 7, 0.5);

                    const hn1 = if (s.with_write) try allocGuardedTensor(&arena, &.{ m_i, 8192 }, .bfloat16, false) else null;
                    const hn2 = if (s.with_write) try allocGuardedTensor(&arena, &.{ m_i, 8192 }, .bfloat16, true) else null;
                    const ir1 = try allocGuardedTensor(&arena, &.{ m_i, 4 }, .float32, false);
                    const ir2 = try allocGuardedTensor(&arena, &.{ m_i, 4 }, .float32, true);
                    const dp1 = try allocGuardedTensor(&arena, &.{ 4, m_i, 256 }, .float16, false);
                    const dp2 = try allocGuardedTensor(&arena, &.{ 4, m_i, 256 }, .float16, true);
                    const ip1 = try allocGuardedTensor(&arena, &.{ 4, m_i, 4 }, .float32, false);
                    const ip2 = try allocGuardedTensor(&arena, &.{ 4, m_i, 4 }, .float32, true);

                    var in_arr: [7]qs.Tensor = undefined;
                    var out_arr: [4]qs.Tensor = undefined;
                    const ins: []const qs.Tensor = if (s.with_write) blk: {
                        in_arr = .{ h_in, norm_w, down_q, down_s, inj_w, prev_out.?, prev_inj.? };
                        break :blk in_arr[0..7];
                    } else blk: {
                        in_arr[0..5].* = .{ h_in, norm_w, down_q, down_s, inj_w };
                        break :blk in_arr[0..5];
                    };
                    const outs: []const qs.Tensor = if (s.with_write) blk: {
                        out_arr = .{ hn1.?.view, ir1.view, dp1.view, ip1.view };
                        break :blk out_arr[0..4];
                    } else blk: {
                        out_arr[0..3].* = .{ ir1.view, dp1.view, ip1.view };
                        break :blk out_arr[0..3];
                    };

                    var v1 = try compileV1HcPrefillDown(allocator, &ctx, row, ins, outs);
                    defer v1.deinit(allocator);

                    const v2_spec: hc.HcPrefillDownSpec = .{
                        .h_in = h_in,
                        .norm_w = norm_w,
                        .down_q = down_q,
                        .down_s = down_s,
                        .inj_w = inj_w,
                        .prev_out = prev_out,
                        .prev_inj = prev_inj,
                        .h_next = if (hn2) |g| g.view else null,
                        .inv_rms = ir2.view,
                        .down_part = dp2.view,
                        .inj_part = ip2.view,
                    };

                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, outs, shape.grid, shape.tg, null);
                        const res = try hc.encodeHcPrefillDown(ctx.dev, &ctx.pipelines, &enc, v2_spec);
                        try std.testing.expectEqualStrings(v2_id, res.graph_name);
                        try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1] / shape.tg[1], shape.grid[2] / shape.tg[2] }, res.grid);
                        try std.testing.expectEqual(shape.tg, res.tg);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    if (s.with_write) try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(hn1.?, hn2.?, .bfloat16, "hc_pd.h_next"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ir1, ir2, .float32, "hc_pd.inv_rms"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(dp1, dp2, .float16, "hc_pd.down_part"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip1, ip2, .float32, "hc_pd.inj_part"));

                    if (run_timing) {
                        const Runner = struct {
                            v1p: *const V1Compiled,
                            ins_: []const qs.Tensor,
                            outs_: []const qs.Tensor,
                            sh: table.RecordedShape,
                            v2s: hc.HcPrefillDownSpec,
                            fn runV1(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn runV2(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcPrefillDown(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn timeV1(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                            fn timeV2(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcPrefillDown(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                        };
                        const t = try runPairedAbba(&ctx, Runner, .{ .v1p = &v1, .ins_ = ins, .outs_ = outs, .sh = shape, .v2s = v2_spec });
                        const w: f64 = @floatFromInt(shape.count);
                        row_w_v1 += t.v1_us * w;
                        row_w_v2 += t.v2_us * w;
                        row_w_sum += w;
                    }
                },

                .hc_silu_quant_rf_part => {
                    const sk_i: i32 = @intCast(shape.k_dim);
                    const dp = try arena.allocTensor(&.{ sk_i, m_i, 256 }, .float16);
                    const ip = try arena.allocTensor(&.{ sk_i, m_i, 4 }, .float32);
                    fillDeterministicF16Scale(dp.hostSlice(u16).?, seed + 1, 0.5);
                    fillDeterministicF32Range(ip.hostSlice(f32).?, seed + 2, -0.5, 0.5);

                    const aq1 = try allocGuardedTensor(&arena, &.{ m_i, 256 }, .int8, false);
                    const aq2 = try allocGuardedTensor(&arena, &.{ m_i, 256 }, .int8, true);
                    const as1 = try allocGuardedTensor(&arena, &.{m_i}, .float32, false);
                    const as2 = try allocGuardedTensor(&arena, &.{m_i}, .float32, true);
                    const ij1 = try allocGuardedTensor(&arena, &.{ 1, m_i, 4, 1 }, .bfloat16, false);
                    const ij2 = try allocGuardedTensor(&arena, &.{ 1, m_i, 4, 1 }, .bfloat16, true);

                    const ins = [_]qs.Tensor{ dp, ip };
                    const outs = [_]qs.Tensor{ aq1.view, as1.view, ij1.view };
                    var v1 = try compileV1HcSiluQuantRfPart(allocator, &ctx, row, &ins, &outs);
                    defer v1.deinit(allocator);

                    const v2_spec: hc.HcSiluQuantRfPartSpec = .{
                        .down_part = dp,
                        .inj_part = ip,
                        .act_q = aq2.view,
                        .act_s = as2.view,
                        .inj = ij2.view,
                    };

                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, shape.grid, shape.tg, null);
                        const res = try hc.encodeHcSiluQuantRfPart(ctx.dev, &ctx.pipelines, &enc, v2_spec);
                        try std.testing.expectEqualStrings(v2_id, res.graph_name);
                        try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1] / shape.tg[1], shape.grid[2] / shape.tg[2] }, res.grid);
                        try std.testing.expectEqual(shape.tg, res.tg);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(aq1, aq2, .int8, "hc_sq.act_q"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(as1, as2, .float32, "hc_sq.act_s"));
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ij1, ij2, .bfloat16, "hc_sq.inj"));

                    if (run_timing) {
                        const Runner = struct {
                            v1p: *const V1Compiled,
                            ins_: []const qs.Tensor,
                            outs_: []const qs.Tensor,
                            sh: table.RecordedShape,
                            v2s: hc.HcSiluQuantRfPartSpec,
                            fn runV1(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn runV2(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcSiluQuantRfPart(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn timeV1(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                            fn timeV2(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcSiluQuantRfPart(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                        };
                        const t = try runPairedAbba(&ctx, Runner, .{ .v1p = &v1, .ins_ = &ins, .outs_ = &outs, .sh = shape, .v2s = v2_spec });
                        const w: f64 = @floatFromInt(shape.count);
                        row_w_v1 += t.v1_us * w;
                        row_w_v2 += t.v2_us * w;
                        row_w_sum += w;
                    }
                },

                .hc_up_mix_prefill_from_h => {
                    const s = row.hc_up_mix_prefill_from_h.?;
                    const aq = try arena.allocTensor(&.{ m_i, 256 }, .int8);
                    const as = try arena.allocTensor(&.{m_i}, .float32);
                    const uq = try arena.allocTensor(&.{ 4, 2048, 256 }, .int8);
                    const us = try arena.allocTensor(&.{ 4, 2048 }, .float32);
                    const hc_buf = try arena.allocTensor(&.{ m_i, 8192 }, .bfloat16);
                    const nw = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
                    const ir = try arena.allocTensor(&.{ m_i, 4 }, .float32);

                    fillDeterministicI8(aq.hostSlice(i8).?, seed + 1);
                    fillDeterministicF32Range(as.hostSlice(f32).?, seed + 2, 0.005, 0.02);
                    fillDeterministicI8(uq.hostSlice(i8).?, seed + 3);
                    fillDeterministicF32Range(us.hostSlice(f32).?, seed + 4, 0.001, 0.005);
                    fillDeterministicBf16Scale(hc_buf.hostSlice(u16).?, seed + 5, 0.5);
                    fillDeterministicBf16Scale(nw.hostSlice(u16).?, seed + 6, 1.0);
                    fillDeterministicF32Range(ir.hostSlice(f32).?, seed + 7, 0.8, 1.2);

                    const mx1 = try allocGuardedTensor(&arena, &.{ 1, m_i, 2048 }, .bfloat16, false);
                    const mx2 = try allocGuardedTensor(&arena, &.{ 1, m_i, 2048 }, .bfloat16, true);

                    const ins = [_]qs.Tensor{ aq, as, uq, us, hc_buf, nw, ir };
                    const outs = [_]qs.Tensor{mx1.view};
                    var v1 = try compileV1HcUpMixPrefillFromH(allocator, &ctx, row, &ins, &outs);
                    defer v1.deinit(allocator);

                    const variant: hc.up_mix_prefill.TileVariant = if (s.bn == 128) .bn128_swz1 else .bn32_swz0;
                    const v2_spec: hc.HcUpMixPrefillFromHSpec = .{
                        .act_q = aq,
                        .act_s = as,
                        .up_q = uq,
                        .up_s = us,
                        .h_cur = hc_buf,
                        .norm_w = nw,
                        .inv_rms = ir,
                        .mixed = mx2.view,
                        .variant = variant,
                    };

                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, shape.grid, shape.tg, null);
                        const res = try hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, v2_spec);
                        try std.testing.expectEqualStrings(v2_id, res.graph_name);
                        try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1] / shape.tg[1], shape.grid[2] / shape.tg[2] }, res.grid);
                        try std.testing.expectEqual(shape.tg, res.tg);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(mx1, mx2, .bfloat16, "hc_um.mixed"));

                    if (run_timing) {
                        const Runner = struct {
                            v1p: *const V1Compiled,
                            ins_: []const qs.Tensor,
                            outs_: []const qs.Tensor,
                            sh: table.RecordedShape,
                            v2s: hc.HcUpMixPrefillFromHSpec,
                            fn runV1(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn runV2(self: @This(), c: *qs.Context) !void {
                                var cb = try c.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcUpMixPrefillFromH(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            fn timeV1(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.sh.grid, self.sh.tg, null);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                            fn timeV2(self: @This(), c: *qs.Context) !f64 {
                                var cb = try c.beginCommandBuffer(true);
                                var enc = try cb.beginCompute();
                                _ = try hc.encodeHcUpMixPrefillFromH(c.dev, &c.pipelines, &enc, self.v2s);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            }
                        };
                        const t = try runPairedAbba(&ctx, Runner, .{ .v1p = &v1, .ins_ = &ins, .outs_ = &outs, .sh = shape, .v2s = v2_spec });
                        const w: f64 = @floatFromInt(shape.count);
                        row_w_v1 += t.v1_us * w;
                        row_w_v2 += t.v2_us * w;
                        row_w_sum += w;
                    }
                },

                else => unreachable,
            }
        }

        if (run_timing and row_w_sum > 0.0) {
            const r_v1 = row_w_v1 / row_w_sum;
            const r_v2 = row_w_v2 / row_w_sum;
            const rec: AbbaRowRecord = .{
                .record_line = row.record_line,
                .v1_us = r_v1,
                .v2_us = r_v2,
                .weight = row_w_sum,
            };
            const ratio = rec.ratio();
            const verdict = rec.verdict();
            if (abba_row_count < abba_rows_buf.len) {
                abba_rows_buf[abba_row_count] = rec;
                abba_row_count += 1;
            }
            weighted_v1 += row_w_v1;
            weighted_v2 += row_w_v2;
            weight_sum += row_w_sum;
            std.debug.print(
                "[HC-ABBA] L{d:<3} calls={d:<6} {s:<38} v1={d:>7.2}us v2={d:>7.2}us ratio={d:.3}x | {s} (0-ULP)\n",
                .{ row.record_line, row.p01_cnt + row.short_cnt, v2_id, r_v1, r_v2, ratio, verdict.label() },
            );
        } else {
            std.debug.print(
                "[HC-PARITY] L{d:<3} shapes={d:<2} {s:<38} 0-ULP PASS\n",
                .{ row.record_line, row.shapes.len, v2_id },
            );
        }
    }

    try std.testing.expectEqual(@as(usize, 29), covered_rows);
    try runHcEdgeCaseV1Comparisons(allocator, &ctx, &arena);
    try runHcF64Oracles(allocator, &ctx, &arena);
    try runHcGpuKernelMutants(allocator, &ctx, &arena);

    if (run_timing) {
        try std.testing.expectEqual(@as(usize, 29), abba_row_count);
        try std.testing.expect(weight_sum > 0.0);
        const tot_ratio = weighted_v1 / weighted_v2;
        var warn_n: usize = 0;
        var fail_n: usize = 0;
        for (abba_rows_buf[0..abba_row_count]) |rec| {
            switch (rec.verdict()) {
                .pass => {},
                .warn_under_98 => warn_n += 1,
                .fail_under_95 => fail_n += 1,
            }
        }
        std.debug.print(
            "\n[HC-ABBA SUMMARY] covered_rows={d}/29 shapes={d} count_weighted_ratio={d:.3}x warn_rows={d} failed_rows={d} (v1_sum={d:.1}us v2_sum={d:.1}us)\n",
            .{ covered_rows, total_shapes, tot_ratio, warn_n, fail_n, weighted_v1, weighted_v2 },
        );
        _ = try enforceAbbaGateRows(abba_rows_buf[0..abba_row_count]);
    } else {
        std.debug.print(
            "\n[HC-PARITY SUMMARY] covered_rows={d}/29 shapes={d} f64_oracles=2/2 gpu_mutants=5/5 PASS\n",
            .{ covered_rows, total_shapes },
        );
    }
}

fn hcTieF32ToBf16U16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7f800000) == 0x7f800000) return @intCast(bits >> 16);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn hcTieF32RoundBf16(x: f32) f32 {
    return @bitCast(@as(u32, hcTieF32ToBf16U16(x)) << 16);
}

test "gpu-hc-parity: 1ff1b38 HC_MODE 6 1000 adversarial tie sets are bit-equal across all 32 rows" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const n_sets: usize = 1000;
    const n_pat: usize = 16;
    const m_rows: usize = 32;
    const hc_dim: usize = 4;
    const hidden: usize = 2048;
    const ak: usize = 256;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const up_q = try arena.allocTensor(&.{ @intCast(hc_dim * hidden), @intCast(ak) }, .int8);
    const up_s = try arena.allocTensor(&.{@intCast(hc_dim * hidden)}, .float32);
    const norm_w = try arena.allocTensor(&.{ @intCast(hc_dim), @intCast(hidden) }, .bfloat16);
    const inv_rms = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hc_dim) }, .float32);
    const act_q = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(ak) }, .int8);
    const act_s = try arena.allocTensor(&.{@intCast(m_rows)}, .float32);
    const h_cur = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(hc_dim * hidden) }, .bfloat16);
    const mixed = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hidden) }, .bfloat16);

    var prng = std.Random.DefaultPrng.init(0x51a7_2026_beef);
    const rnd = prng.random();

    const up_q_sl = up_q.hostSlice(i8).?;
    const up_s_sl = up_s.hostSlice(f32).?;
    for (up_q_sl) |*v| v.* = @intCast(rnd.intRangeAtMost(i32, -120, 120));
    for (up_s_sl) |*v| v.* = 0.0005 + 0.02 * rnd.float(f32);

    const nw_sl = norm_w.hostSlice(u16).?;
    @memset(nw_sl, hcTieF32ToBf16U16(1.0));
    const ir_sl = inv_rms.hostSlice(f32).?;
    @memset(ir_sl, 1.0);

    const pat_aq = try allocator.alloc(i8, n_pat * ak);
    defer allocator.free(pat_aq);
    const pat_as = try allocator.alloc(f32, n_pat);
    defer allocator.free(pat_as);
    const pat_sig = try allocator.alloc(f32, n_pat * hc_dim * hidden);
    defer allocator.free(pat_sig);
    for (0..n_pat) |pi| {
        pat_as[pi] = 0.015 + 0.04 * rnd.float(f32);
        for (0..ak) |k| pat_aq[pi * ak + k] = @intCast(rnd.intRangeAtMost(i32, -120, 120));
        for (0..hc_dim) |si| {
            for (0..hidden) |col| {
                const w_row = (si * hidden + col) * ak;
                var dot: i32 = 0;
                for (0..ak) |k| dot += @as(i32, pat_aq[pi * ak + k]) * @as(i32, up_q_sl[w_row + k]);
                const u = (@as(f32, @floatFromInt(dot)) * pat_as[pi]) * up_s_sl[si * hidden + col];
                pat_sig[(pi * hc_dim + si) * hidden + col] = 1.0 / (1.0 + @exp(-u));
            }
        }
    }

    const aq_sl = act_q.hostSlice(i8).?;
    const as_sl = act_s.hostSlice(f32).?;
    const h_sl = h_cur.hostSlice(u16).?;
    const out_sl = mixed.hostSlice(u16).?;

    const spec: hc.HcUpMixPrefillFromHSpec = .{
        .act_q = act_q,
        .act_s = act_s,
        .up_q = up_q,
        .up_s = up_s,
        .h_cur = h_cur,
        .norm_w = norm_w,
        .inv_rms = inv_rms,
        .mixed = mixed,
        .variant = .bn32_swz0,
    };

    var fail_sets: usize = 0;
    var fail_cols: usize = 0;
    var first_set: usize = 0;
    var first_col: usize = 0;
    var first_row: usize = 0;
    var first_r0_bits: u16 = 0;
    var first_rk_bits: u16 = 0;

    for (0..n_sets) |set_i| {
        const pi = set_i % n_pat;
        const is_cancel = (set_i >= n_sets / 2);
        for (0..m_rows) |r| {
            @memcpy(aq_sl[r * ak ..][0..ak], pat_aq[pi * ak ..][0..ak]);
            as_sl[r] = pat_as[pi];
        }
        for (0..hidden) |col| {
            const sig0 = pat_sig[(pi * hc_dim + 0) * hidden + col];
            const sig1 = pat_sig[(pi * hc_dim + 1) * hidden + col];
            const sig2 = pat_sig[(pi * hc_dim + 2) * hidden + col];
            const sig3 = pat_sig[(pi * hc_dim + 3) * hidden + col];
            const h0 = hcTieF32RoundBf16((rnd.float(f32) - 0.5) * 0.8);
            const h1 = hcTieF32RoundBf16((rnd.float(f32) - 0.5) * 0.8);
            const h2 = hcTieF32RoundBf16((rnd.float(f32) - 0.5) * 0.8);
            var acc = @mulAdd(f32, sig0, h0, 0.0);
            acc = @mulAdd(f32, sig1, h1, acc);
            acc = @mulAdd(f32, sig2, h2, acc);
            const h3: f32 = if (is_cancel)
                (if (sig3 > 1e-4) hcTieF32RoundBf16(-acc / sig3) else hcTieF32RoundBf16((rnd.float(f32) - 0.5) * 0.4))
            else blk_mid: {
                const raw_t = acc + sig3 * hcTieF32RoundBf16((rnd.float(f32) - 0.5) * 0.4);
                const bits: u32 = @bitCast(raw_t);
                const mid_f: f32 = @bitCast((bits & 0xffff0000) | 0x00008000);
                break :blk_mid if (sig3 > 1e-3) hcTieF32RoundBf16((mid_f - acc) / sig3) else hcTieF32RoundBf16((rnd.float(f32) - 0.5) * 0.4);
            };
            h_sl[0 * hidden + col] = hcTieF32ToBf16U16(h0);
            h_sl[1 * hidden + col] = hcTieF32ToBf16U16(h1);
            h_sl[2 * hidden + col] = hcTieF32ToBf16U16(h2);
            h_sl[3 * hidden + col] = hcTieF32ToBf16U16(h3);
        }
        for (1..m_rows) |r| {
            @memcpy(h_sl[r * hc_dim * hidden ..][0 .. hc_dim * hidden], h_sl[0 .. hc_dim * hidden]);
        }

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();

        var set_failed = false;
        for (0..hidden) |col| {
            const ref = out_sl[col];
            var col_diff = false;
            for (1..m_rows) |r| {
                const got = out_sl[r * hidden + col];
                if (got != ref) {
                    if (!col_diff) {
                        fail_cols += 1;
                        col_diff = true;
                    }
                    if (!set_failed) {
                        set_failed = true;
                        if (fail_sets == 0) {
                            first_set = set_i;
                            first_col = col;
                            first_row = r;
                            first_r0_bits = ref;
                            first_rk_bits = got;
                        }
                    }
                }
            }
        }
        if (set_failed) fail_sets += 1;
    }

    if (fail_sets != 0) {
        std.debug.print(
            "[HC-TIE1000] FAIL: fail_sets={d}/{d} fail_cols={d}/{d} first=(set={d} col={d} row={d} r0=0x{x:0>4} rk=0x{x:0>4})\n",
            .{ fail_sets, n_sets, fail_cols, n_sets * hidden, first_set, first_col, first_row, first_r0_bits, first_rk_bits },
        );
        return error.ParityMismatch;
    }
    std.debug.print("[HC-TIE1000] 1000 adversarial tie sets (32 identical rows x 2048 cols) on hc_up_mix_prefill_from_h_bn32_swz0: PASS\n", .{});
}
