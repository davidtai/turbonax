// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate for `turbonax_gdn` (PR #6).
//!
//! Covers all 12 recorded served Qwen4 GDN pipeline rows across the 5 target kernels directly
//! from `tests/generated_served_dispatch_table.zig`:
//!   1. `msv_gdn_decode_replay`                  (L16,  1 row, 8 recorded (b1,b6) T buckets + T=1..12 & n_path=12 parity)
//!   2. `tnx_gdn_rot_and_ab`                     (L91,  1 row, M in {1, 8} + synthetic M in {2, 512})
//!   3. `tnx_gdn_norm_gate_quant_prefill`        (L179 RPS=4, L183 RPS=1; 2 rows + synthetic M in {1, 31, 33}, rank-2 z_buf, auto-RPS)
//!   4. `tnx_gdn_wy_prep_prework_fused_v6`       (L184, L344, L345; 3 rows, mixed ok/!ok decay & +-softplus clamps)
//!   5. `tnx_gdn_wy_state_out_fused_v6_dv8_smem` (L185, L744..L747; 5 rows + synthetic f32_tail_init S=1279)
//!
//! For EVERY GDN kernel (including L16 `decode_replay` from the SHA-256 verified pinned kit):
//!   - Compiles verbatim v1 via `qs.custom_kernel.generateSource` over the in-tree `.metal` or
//!     SHA-256 verified kit `decode_k1r.metal` + `log1p.metal`, asserting `gen.fn_name_z == row.pipeline`
//!     (or exact 255-byte prefix match for the 255-char truncated `wy_prep_v6` names).
//!   - Fails closed if the pinned kit `decode_k1r.metal` / `log1p.metal` / `digests.txt` is absent
//!     or fails SHA-256 verification (never skips L16 0-ULP comparison or A/B/B/A).
//!   - Runs v1 and v2 into distinct-sentinel guarded outputs (`0x5A5A` vs `0xA5A5` for bf16,
//!     `0x5A` vs `0xA5` for i8, `0x5A5A5A5A` vs `0xA5A5A5A5` for f32), asserts 0-ULP bit-exact
//!     equality across ALL output tensors and untouched guard tails.
//!   - Runs independent `f64` oracles (`decode_replay`, `rot_and_ab`, `norm_gate_quant`) and real
//!     compiled GPU v2 kernel-source mutants across all 5 kernels.
//!   - When `run_timing == true`, runs paired interleaved `A/B/B/A` (42 timed calls/arm) and
//!     reports per-shape and count-weighted per-row ratios.

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");
const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_gdn_chunk_src = @embedFile("v1_gdn_chunk_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");
const v1_decode_k1r_src = @embedFile("v1_decode_k1r_metal");
const v1_log1p_src = @embedFile("v1_log1p_metal");
const v1_kit_digests_txt = @embedFile("v1_kit_digests_txt");
const v1_sign_lut = @import("v1_sign_lut");

// Pinned mlx_serve_kit-26.11.4 (build.zig.zon) SHA-256 digests from src/kernels/digests.txt.
const PINNED_DECODE_K1R_SHA256 = "ce240e36858ca17ebf1f6e63b339c9bb484bb0b1a7c7864a7e67e054abd334ad";
const PINNED_LOG1P_SHA256 = "d75a6d23e5d91f83a10edcdf255f6850316ec28e1e3f74e214d935ffc3dfe95c";

const SENTINEL_BF16_V1: u16 = 0x5A5A;
const SENTINEL_BF16_V2: u16 = 0xA5A5;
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
    return error.UnsupportedDType;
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

fn fillDeterministicF32Range(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var st = seed +% 0xBF58476D1CE4E5B9;
    const span = hi - lo;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x94D049BB133111EB;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = lo + (u / 65535.0) * span;
    }
}

fn fillDeterministicBf16Range(dst: []u16, seed: u64, lo: f32, hi: f32) void {
    var st = seed +% 0xD1B54A32D192ED03;
    const span = hi - lo;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = f32ToBf16Bits(lo + (u / 65535.0) * span);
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

fn scalarView(base: qs.Tensor) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), &.{}, base.dtype);
    v.owner = base.owner;
    return v;
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn assertPipelineMatches(recorded: []const u8, generated: []const u8) !void {
    if (recorded.len == 255) {
        try std.testing.expect(std.mem.startsWith(u8, generated, recorded));
    } else {
        try std.testing.expectEqualStrings(recorded, generated);
    }
}

/// Verifies a kit Metal source file against both the kit's `src/kernels/digests.txt` AND the
/// pinned SHA-256 digest matching `build.zig.zon`. Fails closed on missing or mismatched bytes.
fn verifyKitKernelDigest(
    digests_txt: []const u8,
    rel_path: []const u8,
    source: []const u8,
    pinned_hex: []const u8,
) !void {
    if (source.len == 0 or digests_txt.len == 0) return error.MissingV1DecodeK1rSource;
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &h, .{});
    const hex = std.fmt.bytesToHex(h, .lower);
    if (!std.mem.eql(u8, &hex, pinned_hex)) return error.KitKernelDigestMismatch;

    var found = false;
    var lines = std.mem.tokenizeScalar(u8, digests_txt, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 67 or line[64] != ' ' or line[65] != ' ') continue;
        if (std.mem.eql(u8, line[66..], rel_path)) {
            if (!std.mem.eql(u8, line[0..64], &hex)) return error.KitKernelDigestMismatch;
            found = true;
            break;
        }
    }
    if (!found) return error.KitKernelDigestMismatch;
}

/// Counts mutant kills strictly on output cells written by v1 (ignoring V1 sentinel) where the
/// mutant wrote a distinct non-sentinel value (never counting unwritten V2 sentinel bytes as kills),
/// while still verifying guard tails remain untouched.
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
                if (va != SENTINEL_BF16_V1 and vb != SENTINEL_BF16_V2 and va != vb) {
                    kills += 1;
                }
            }
            for (v1_out.raw.hostSlice(u16).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V1, v);
            for (mut_out.raw.hostSlice(u16).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);
        },
        .int8 => {
            const sa = v1_out.view.hostSlice(i8).?;
            const sb = mut_out.view.hostSlice(i8).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_I8_V1 and vb != SENTINEL_I8_V2 and va != vb) {
                    kills += 1;
                }
            }
            for (v1_out.raw.hostSlice(i8).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_I8_V1, v);
            for (mut_out.raw.hostSlice(i8).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_I8_V2, v);
        },
        .float32 => {
            const sa = v1_out.view.hostSlice(u32).?;
            const sb = mut_out.view.hostSlice(u32).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_F32_V1 and vb != SENTINEL_F32_V2 and va != vb) {
                    kills += 1;
                }
            }
            for (v1_out.raw.hostSlice(u32).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_F32_V1, v);
            for (mut_out.raw.hostSlice(u32).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_F32_V2, v);
        },
        else => return error.UnsupportedDType,
    }
    return kills;
}

/// Compiles a real perturbed v2 Metal 4.0 kernel source (replacing `needle` with `replacement`)
/// into a distinct PSO entry via full-source hashing (`PipelineCache.getOrCompile`). Fails closed
/// if `needle` is absent in `msl_source`.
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
    if (hits == 0) return error.MissingMutantAnchor;
    const mut_src = try std.mem.replaceOwned(u8, allocator, msl_source, needle, replacement);
    defer allocator.free(mut_src);
    return try ctx.pipelines.getOrCompile(ctx.dev, mut_src, fn_name_z, math_mode);
}

pub fn runGdnHostContractTests() !void {
    var gdn_rows: usize = 0;
    var covered_gdn_rows: usize = 0;

    for (table.ROWS) |row| {
        const is_gdn = switch (row.family) {
            .gdn_decode_replay,
            .gdn_decode_1disp_strided,
            .gdn_rot_and_ab,
            .gdn_norm_gate_quant,
            .gdn_wy_prep_v6,
            .gdn_wy_state_out_v6_dv8,
            => true,
            else => false,
        };
        if (!is_gdn) continue;
        gdn_rows += 1;
        try std.testing.expectEqual(@as(u32, 0), row.shape_count_remainder);
        try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
        try std.testing.expect(row.shapes.len > 0);
        if (row.v2_graph != null) covered_gdn_rows += 1;

        switch (row.family) {
            .gdn_decode_replay => {
                const sp = row.gdn_decode_replay orelse return error.MissingGdnSpec;
                const st_dt = try parseDType(sp.st_t);
                for (row.shapes) |sh| {
                    const t_nodes: usize = sh.n_dim;
                    const facts: qs.op_contract.Facts(gdn.decode_replay.DecodeReplayArg) = .init(.{
                        .state_in = gdn.common.makeFakeFacts(&.{ 1, sp.hv, sp.dv, sp.dk }, st_dt, 1),
                        .pk = gdn.common.makeFakeFacts(&.{ t_nodes, sp.hk, sp.dk }, .float32, 2),
                        .pv = gdn.common.makeFakeFacts(&.{ t_nodes, sp.hv, sp.dv }, .float32, 3),
                        .pg = gdn.common.makeFakeFacts(&.{ t_nodes, sp.hv, 2 }, .float32, 4),
                        .path = gdn.common.makeFakeFacts(&.{t_nodes}, .int32, 5),
                        .n_path = gdn.common.makeFakeFacts(&.{1}, .int32, 6),
                        .conv_in = gdn.common.makeFakeFacts(&.{ 1, t_nodes + 3, sp.conv_c }, .bfloat16, 7),
                        .conv_rows = gdn.common.makeFakeFacts(&.{3}, .int32, 8),
                        .state_out = gdn.common.makeFakeFacts(&.{ 1, sp.hv, sp.dv, sp.dk }, st_dt, 9),
                        .conv_out = gdn.common.makeFakeFacts(&.{ 1, 3, sp.conv_c }, .bfloat16, 10),
                    });
                    _ = try qs.op_contract.validate(&gdn.decode_replay.DECODE_REPLAY_CONTRACT, .metal, &facts, {});
                }
            },
            .gdn_decode_1disp_strided => {
                const sp = row.gdn_decode_1disp_strided orelse return error.MissingGdnSpec;
                const st_dt = try parseDType(sp.st_t);
                for (row.shapes) |sh| {
                    const tl: usize = sh.n_dim;
                    const facts: qs.op_contract.Facts(gdn.decode_1disp.Decode1DispArg) = .init(.{
                        .qkv = gdn.common.makeFakeFacts(&.{ 1, tl, sp.qs_stride }, .bfloat16, 1),
                        .a_in = gdn.common.makeFakeFacts(&.{ 1, tl, sp.ab_stride }, .bfloat16, 2),
                        .b_in = gdn.common.makeFakeFacts(&.{ 1, tl, sp.ab_stride }, .bfloat16, 3),
                        .conv_state = gdn.common.makeFakeFacts(&.{ 1, 3, sp.conv_c }, .bfloat16, 4),
                        .state_in = gdn.common.makeFakeFacts(&.{ 1, sp.hv, sp.dv, sp.dk }, st_dt, 5),
                        .conv_w = gdn.common.makeFakeFacts(&.{ sp.conv_c, 4 }, .bfloat16, 6),
                        .a_log = gdn.common.makeFakeFacts(&.{sp.hv}, .bfloat16, 7),
                        .dt_bias = gdn.common.makeFakeFacts(&.{sp.hv}, .bfloat16, 8),
                        .q_scale = gdn.common.makeFakeFacts(&.{1}, .bfloat16, 9),
                        .k_scale = gdn.common.makeFakeFacts(&.{1}, .bfloat16, 10),
                        .z_buf = gdn.common.makeFakeFacts(&.{ 1, tl, sp.z_stride }, .bfloat16, 1),
                        .norm_w = gdn.common.makeFakeFacts(&.{sp.dv}, .bfloat16, 11),
                        .x_rot = gdn.common.makeFakeFacts(&.{ tl, sp.hv * sp.dv }, .bfloat16, 12),
                        .conv_out = gdn.common.makeFakeFacts(&.{ 1, 3, sp.conv_c }, .bfloat16, 13),
                        .state_out = gdn.common.makeFakeFacts(&.{ 1, sp.hv, sp.dv, sp.dk }, st_dt, 14),
                    });
                    const v = try qs.op_contract.validate(&gdn.decode_1disp.DECODE_1DISP_CONTRACT, .metal, &facts, .{
                        .a_off = sp.a_off,
                        .b_off = sp.b_off,
                        .z_off = sp.z_off,
                        .eps = @bitCast(sp.eps_bits),
                    });
                    try std.testing.expectEqual(@as(u32, @intCast(tl)), v.dims.tl);
                }
            },
            .gdn_rot_and_ab => {
                const sp = row.gdn_rot_and_ab orelse return error.MissingGdnSpec;
                for (row.shapes) |sh| {
                    const m: usize = sh.n_dim;
                    const facts: qs.op_contract.Facts(gdn.rot_and_ab.RotAndAbArg) = .init(.{
                        .x = gdn.common.makeFakeFacts(&.{ m, sp.k_dim }, .bfloat16, 1),
                        .w_ab = gdn.common.makeFakeFacts(&.{ sp.k_dim, 2 * sp.hv }, .bfloat16, 2),
                        .x_rot = gdn.common.makeFakeFacts(&.{ m, sp.k_dim }, .bfloat16, 3),
                        .a_out = gdn.common.makeFakeFacts(&.{ 1, m, sp.hv }, .bfloat16, 4),
                        .b_out = gdn.common.makeFakeFacts(&.{ 1, m, sp.hv }, .bfloat16, 5),
                    });
                    const v = try qs.op_contract.validate(&gdn.rot_and_ab.ROT_AND_AB_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                }
            },
            .gdn_norm_gate_quant => {
                const sp = row.gdn_norm_gate_quant orelse return error.MissingGdnSpec;
                for (row.shapes) |sh| {
                    const m: usize = sh.n_dim;
                    const facts: qs.op_contract.Facts(gdn.norm_gate_quant.NormGateQuantArg) = .init(.{
                        .y = gdn.common.makeFakeFacts(&.{ 1, m, sp.hv, 128 }, .bfloat16, 1),
                        .z_buf = gdn.common.makeFakeFacts(&.{ 1, m, sp.z_stride }, .bfloat16, 2),
                        .norm_w = gdn.common.makeFakeFacts(&.{128}, .bfloat16, 3),
                        .xq = gdn.common.makeFakeFacts(&.{ m, sp.hv * 128 }, .int8, 4),
                        .xs = gdn.common.makeFakeFacts(&.{ sp.hv / 2, m }, .float32, 5),
                    });
                    const rps_arg: ?gdn.norm_gate_quant.RowsPerSg = if (sp.rows_per_sg == 4) .rps4 else .rps1;
                    const v = try qs.op_contract.validate(&gdn.norm_gate_quant.NORM_GATE_QUANT_CONTRACT, .metal, &facts, rps_arg);
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                }
            },
            .gdn_wy_prep_v6 => {
                const sp = row.gdn_wy_prep orelse return error.MissingGdnSpec;
                const alog_dt = try parseDType(sp.a_log_t);
                for (row.shapes) |sh| {
                    const s: usize = sh.n_dim;
                    const nc: usize = sh.k_dim;
                    const c_dim: usize = (2 * sp.hk + sp.hv) * 128;
                    const facts: qs.op_contract.Facts(gdn.wy_prep.WyPrepArg) = .init(.{
                        .qkv = gdn.common.makeFakeFacts(&.{ 1, s, sp.qkv_stride }, .bfloat16, 1),
                        .conv_state = if (sp.has_conv_init) gdn.common.makeFakeFacts(&.{ 1, 3, c_dim }, .bfloat16, 2) else null,
                        .conv_w = gdn.common.makeFakeFacts(&.{ c_dim, 4 }, .bfloat16, 3),
                        .a_in = gdn.common.makeFakeFacts(&.{ 1, s, sp.a_stride }, .bfloat16, 4),
                        .b_in = gdn.common.makeFakeFacts(&.{ 1, s, sp.b_stride }, .bfloat16, 4),
                        .a_log = gdn.common.makeFakeFacts(&.{sp.hv}, alog_dt, 5),
                        .dt_bias = gdn.common.makeFakeFacts(&.{sp.hv}, .bfloat16, 6),
                        .q_scale = gdn.common.makeFakeFacts(&.{1}, .bfloat16, 7),
                        .k_scale = gdn.common.makeFakeFacts(&.{1}, .bfloat16, 8),
                        .w = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64, 128 }, .bfloat16, 9),
                        .u = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64, 128 }, .bfloat16, 10),
                        .a = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64, 64 }, .bfloat16, 11),
                        .g_cum = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64 }, .float32, 12),
                        .q_out = gdn.common.makeFakeFacts(&.{ 1, nc * 64, sp.hk, 128 }, .bfloat16, 13),
                        .k_out = gdn.common.makeFakeFacts(&.{ 1, nc * 64, sp.hk, 128 }, .bfloat16, 14),
                        .conv_out = gdn.common.makeFakeFacts(&.{ 1, 3, c_dim }, .bfloat16, 15),
                    });
                    const v = try qs.op_contract.validate(&gdn.wy_prep.WY_PREP_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(s)), v.dims.seq_len);
                    try std.testing.expectEqual(@as(u32, @intCast(nc)), v.dims.n_chunks);
                }
            },
            .gdn_wy_state_out_v6_dv8 => {
                const sp = row.gdn_wy_state_out orelse return error.MissingGdnSpec;
                const st_dt = try parseDType(sp.st_t);
                for (row.shapes) |sh| {
                    const s: usize = sh.n_dim;
                    const nc: usize = sh.k_dim;
                    const facts: qs.op_contract.Facts(gdn.wy_state_out.WyStateOutArg) = .init(.{
                        .q = gdn.common.makeFakeFacts(&.{ 1, nc * 64, sp.hk, 128 }, .bfloat16, 1),
                        .k = gdn.common.makeFakeFacts(&.{ 1, nc * 64, sp.hk, 128 }, .bfloat16, 2),
                        .w = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64, 128 }, .bfloat16, 3),
                        .u = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64, 128 }, .bfloat16, 4),
                        .a = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64, 64 }, .bfloat16, 5),
                        .g_cum = gdn.common.makeFakeFacts(&.{ 1, sp.hv, nc, 64 }, .float32, 6),
                        .state_in = if (sp.has_ssm_init) gdn.common.makeFakeFacts(&.{ 1, sp.hv, 128, 128 }, st_dt, 7) else null,
                        .y = gdn.common.makeFakeFacts(&.{ 1, s, sp.hv, 128 }, .bfloat16, 8),
                        .state_out = gdn.common.makeFakeFacts(&.{ 1, sp.hv, 128, 128 }, st_dt, 9),
                    });
                    const v = try qs.op_contract.validate(&gdn.wy_state_out.WY_STATE_OUT_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(s)), v.dims.seq_len);
                    try std.testing.expectEqual(@as(u32, @intCast(nc)), v.dims.n_chunks);
                }
            },
            else => unreachable,
        }
    }

    try std.testing.expectEqual(table.GDN_SUPPORTED_HK, gdn.graphs.SUPPORTED_HK);
    try std.testing.expectEqual(table.GDN_SUPPORTED_HV, gdn.graphs.SUPPORTED_HV);
    try std.testing.expectEqual(table.GDN_SUPPORTED_DK, gdn.graphs.SUPPORTED_DK);
    try std.testing.expectEqual(table.GDN_SUPPORTED_DV, gdn.graphs.SUPPORTED_DV);
    try std.testing.expectEqual(table.GDN_SUPPORTED_ROT_K, gdn.graphs.SUPPORTED_ROT_K);
    try std.testing.expectEqual(@as(usize, 14), gdn_rows);
    try std.testing.expectEqual(@as(usize, 14), covered_gdn_rows);

    // Host proof that verifyKitKernelDigest fails closed on empty/tampered kit sources or digests.
    try std.testing.expectError(
        error.MissingV1DecodeK1rSource,
        verifyKitKernelDigest("", "kernels/gdn/decode_k1r.metal", "", PINNED_DECODE_K1R_SHA256),
    );
    const fake_src = "kernel void fake() {}";
    var fake_h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fake_src, &fake_h, .{});
    const fake_hex = std.fmt.bytesToHex(fake_h, .lower);
    const fake_digests = fake_hex ++ "  kernels/gdn/decode_k1r.metal\n";
    try verifyKitKernelDigest(fake_digests, "kernels/gdn/decode_k1r.metal", fake_src, &fake_hex);
    try std.testing.expectError(
        error.KitKernelDigestMismatch,
        verifyKitKernelDigest(fake_digests, "kernels/gdn/decode_k1r.metal", "kernel void fake2() {}", &fake_hex),
    );
    try std.testing.expectError(
        error.KitKernelDigestMismatch,
        verifyKitKernelDigest(fake_digests, "kernels/gdn/decode_k1r.metal", fake_src, PINNED_DECODE_K1R_SHA256),
    );
    // If built with -Dsuite or -Dv1-kit, verify the embedded kit files right on the host too.
    if (v1_decode_k1r_src.len > 0) {
        try verifyKitKernelDigest(v1_kit_digests_txt, "kernels/gdn/decode_k1r.metal", v1_decode_k1r_src, PINNED_DECODE_K1R_SHA256);
        try verifyKitKernelDigest(v1_kit_digests_txt, "kernels/gdn/log1p.metal", v1_log1p_src, PINNED_LOG1P_SHA256);
    }
}

// ============================================================================
// 1. msv_gdn_decode_replay (L16): exact bitwise reference + f64 oracle + GPU mutant
// ============================================================================

fn compileV1DecodeReplay(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    check_pipeline_name: bool,
) !V1Compiled {
    const sp = row.gdn_decode_replay orelse return error.MissingGdnSpec;
    const in_names = [_][]const u8{ "state_in", "pk", "pv", "pg", "path", "n_path", "conv_in", "conv_rows" };
    const out_names = [_][]const u8{ "state_out", "conv_out" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_decode_k1r_src,
        .header = v1_log1p_src,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "StT", .value = .{ .dtype = try parseDType(sp.st_t) } },
        .{ .name = "HK", .value = .{ .int = @intCast(sp.hk) } },
        .{ .name = "HV", .value = .{ .int = @intCast(sp.hv) } },
        .{ .name = "DK", .value = .{ .int = @intCast(sp.dk) } },
        .{ .name = "DV", .value = .{ .int = @intCast(sp.dv) } },
        .{ .name = "C", .value = .{ .int = @intCast(sp.conv_c) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
    errdefer gen.deinit(allocator);
    if (check_pipeline_name) try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn timeDecodeReplayUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    v1_ins: []const qs.Tensor,
    v1_outs: []const qs.Tensor,
    v2_spec: gdn.decode_replay.DecodeReplaySpec,
    grid: [3]u32,
    tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc, v2_spec);
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchMutatedDecodeReplay(
    ctx: *qs.Context,
    mut_pso: qs.Pipeline,
    spec: gdn.decode_replay.DecodeReplaySpec,
) !void {
    const facts: qs.op_contract.Facts(gdn.decode_replay.DecodeReplayArg) = .init(.{
        .state_in = spec.state_in.facts(),
        .pk = spec.pk.facts(),
        .pv = spec.pv.facts(),
        .pg = spec.pg.facts(),
        .path = spec.path.facts(),
        .n_path = spec.n_path.facts(),
        .conv_in = spec.conv_in.facts(),
        .conv_rows = spec.conv_rows.facts(),
        .state_out = spec.state_out.facts(),
        .conv_out = spec.conv_out.facts(),
    });
    const v = try qs.op_contract.validate(&gdn.decode_replay.DECODE_REPLAY_CONTRACT, .metal, &facts, {});
    const root = gdn.graphs.graph_gdn_decode_replay_bf16.single;
    const grid: [3]u32 = .{ 1, gdn.graphs.SUPPORTED_DV / 4, gdn.graphs.SUPPORTED_HV };
    const tg: [3]u32 = .{ 32, 4, 1 };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), mut_pso);
    try enc.setTensorReadOnly(spec.state_in, comptime gdn.common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.pk, comptime gdn.common.bufSlot(root, "pk"));
    try enc.setTensorReadOnly(spec.pv, comptime gdn.common.bufSlot(root, "pv"));
    try enc.setTensorReadOnly(spec.pg, comptime gdn.common.bufSlot(root, "pg"));
    try enc.setTensorReadOnly(spec.path, comptime gdn.common.bufSlot(root, "path"));
    try enc.setTensorReadOnly(spec.n_path, comptime gdn.common.bufSlot(root, "n_path"));
    try enc.setTensorReadOnly(spec.conv_in, comptime gdn.common.bufSlot(root, "conv_in"));
    try enc.setTensorReadOnly(spec.conv_rows, comptime gdn.common.bufSlot(root, "conv_rows"));
    try enc.setTensor(spec.state_out, comptime gdn.common.bufSlot(root, "state_out"));
    try enc.setTensor(spec.conv_out, comptime gdn.common.bufSlot(root, "conv_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    enc.end();
    _ = try cb.commitAndWait();
}

fn verifyDecodeReplayCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    shape_grid: [3]u32,
    shape_tg: [3]u32,
    t_nodes: usize,
    path_cap: usize,
    n_steps: usize,
    run_oracle: bool,
    run_mutant: bool,
    comptime run_timing: bool,
    shape_count: u32,
    row_w_v1: *f64,
    row_w_v2: *f64,
    row_w_sum: *f64,
    label: []const u8,
) !void {
    const sp = row.gdn_decode_replay orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    const hk: usize = sp.hk;
    const hv: usize = sp.hv;
    const dk: usize = sp.dk;
    const dv: usize = sp.dv;
    const c_dim: usize = sp.conv_c;

    try arena.reset();

    const state_in = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(dv), @intCast(dk) }, .bfloat16);
    const pk = try arena.allocTensor(&.{ @intCast(t_nodes), @intCast(hk), @intCast(dk) }, .float32);
    const pv = try arena.allocTensor(&.{ @intCast(t_nodes), @intCast(hv), @intCast(dv) }, .float32);
    const pg = try arena.allocTensor(&.{ @intCast(t_nodes), @intCast(hv), 2 }, .float32);
    const path = try arena.allocTensor(&.{@intCast(path_cap)}, .int32);
    const n_path = try arena.allocTensor(&.{1}, .int32);
    const conv_in = try arena.allocTensor(&.{ 1, @intCast(t_nodes + 3), @intCast(c_dim) }, .bfloat16);
    const conv_rows = try arena.allocTensor(&.{3}, .int32);

    const state_out_v1 = try allocGuardedTensor(arena, &.{ 1, @intCast(hv), @intCast(dv), @intCast(dk) }, .bfloat16, false);
    const conv_out_v1 = try allocGuardedTensor(arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);
    const state_out = try allocGuardedTensor(arena, &.{ 1, @intCast(hv), @intCast(dv), @intCast(dk) }, .bfloat16, true);
    const conv_out = try allocGuardedTensor(arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);

    const seed = @as(u64, row.record_line) * 1009 + t_nodes * 17 + n_steps * 31;
    fillDeterministicBf16Scale(state_in.hostSlice(u16).?, seed + 1, 0.5);
    fillDeterministicF32Range(pk.hostSlice(f32).?, seed + 2, -0.15, 0.15);
    fillDeterministicF32Range(pv.hostSlice(f32).?, seed + 3, -0.5, 0.5);
    const pg_s = pg.hostSlice(f32).?;
    var i_pg: usize = 0;
    while (i_pg < pg_s.len) : (i_pg += 2) {
        pg_s[i_pg] = 0.85 + 0.01 * @as(f32, @floatFromInt((i_pg / 2) % 10)); // g
        pg_s[i_pg + 1] = 0.12 + 0.02 * @as(f32, @floatFromInt((i_pg / 2) % 7)); // beta
    }
    fillDeterministicBf16Scale(conv_in.hostSlice(u16).?, seed + 4, 0.5);

    const path_s = path.hostSlice(i32).?;
    for (0..path_cap) |ti| path_s[ti] = @intCast((ti * 3 + 1) % t_nodes);
    n_path.hostSlice(i32).?[0] = @intCast(n_steps);
    const cr_s = conv_rows.hostSlice(i32).?;
    cr_s[0] = @intCast(t_nodes);
    cr_s[1] = @intCast(t_nodes + 1);
    cr_s[2] = @intCast(t_nodes + 2);

    const v1_ins = [_]qs.Tensor{ state_in, pk, pv, pg, path, n_path, conv_in, conv_rows };
    const v1_outs = [_]qs.Tensor{ state_out_v1.view, conv_out_v1.view };
    const v2_spec: gdn.decode_replay.DecodeReplaySpec = .{
        .state_in = state_in,
        .pk = pk,
        .pv = pv,
        .pg = pg,
        .path = path,
        .n_path = n_path,
        .conv_in = conv_in,
        .conv_rows = conv_rows,
        .state_out = state_out.view,
        .conv_out = conv_out.view,
    };

    var v1c = try compileV1DecodeReplay(allocator, ctx, row, &v1_ins, &v1_outs, path_cap <= 6);
    defer v1c.deinit(allocator);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1c.pso, v1c.gen.shape_infos, &v1_ins, &v1_outs, shape_grid, shape_tg, null);
        const res = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc, v2_spec);
        try std.testing.expectEqualStrings(v2_id, res.graph_name);
        try std.testing.expectEqual([3]u32{ shape_grid[0] / shape_tg[0], shape_grid[1] / shape_tg[1], shape_grid[2] / shape_tg[2] }, res.grid);
        try std.testing.expectEqual(shape_tg, res.tg);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const mis = (try assertGuardedEqualAndUntouched(state_out_v1, state_out, .bfloat16, "decode_replay.state_out")) +
        (try assertGuardedEqualAndUntouched(conv_out_v1, conv_out, .bfloat16, "decode_replay.conv_out"));
    try std.testing.expectEqual(@as(usize, 0), mis);

    // Exact conv_out verification + guard check.
    const ci_s = conv_in.hostSlice(u16).?;
    const co_s = conv_out.view.hostSlice(u16).?;
    for (0..3) |r| {
        const src_r: usize = @intCast(cr_s[r]);
        for (0..c_dim) |c| {
            try std.testing.expectEqual(ci_s[src_r * c_dim + c], co_s[r * c_dim + c]);
        }
    }
    for (conv_out.raw.hostSlice(u16).?[conv_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);

    var worst_err: f64 = 0.0;
    if (run_oracle) {
        // Independent pure-Zig f64 interval oracle on state_out (all HV*DV*DK elements):
        // Derived bounds: 1u for st*g, 12u for 4 sequential FMAs + 5-level simd_sum tree,
        // 4u for delta and step update, rounded to bf16 at each step.
        const si_s = state_in.hostSlice(u16).?;
        const so_s = state_out.view.hostSlice(u16).?;
        const pk_s = pk.hostSlice(f32).?;
        const pv_s = pv.hostSlice(f32).?;
        const grp = hv / hk;
        const f32_u: f64 = std.math.ldexp(@as(f64, 1.0), -24);
        for (0..hv) |h| {
            const h_k = h / grp;
            for (0..dv) |d_v| {
                var st_lo: [128]f64 = undefined;
                var st_hi: [128]f64 = undefined;
                const base = (h * dv + d_v) * dk;
                for (0..dk) |k| {
                    const v0: f64 = @floatCast(bf16BitsToF32(si_s[base + k]));
                    st_lo[k] = v0;
                    st_hi[k] = v0;
                }
                for (0..n_steps) |step| {
                    const t: usize = @intCast(path_s[step]);
                    const g_val: f64 = @floatCast(pg_s[(t * hv + h) * 2]);
                    const beta_val: f64 = @floatCast(pg_s[(t * hv + h) * 2 + 1]);
                    var kv_lo: f64 = 0.0;
                    var kv_hi: f64 = 0.0;
                    var kv_abs: f64 = 0.0;
                    for (0..dk) |k| {
                        const kk: f64 = @floatCast(pk_s[(t * hk + h_k) * dk + k]);
                        const a = st_lo[k] * g_val;
                        const b = st_hi[k] * g_val;
                        const s_lo = @min(a, b) - 1.0 * f32_u * @max(@abs(a), @abs(b));
                        const s_hi = @max(a, b) + 1.0 * f32_u * @max(@abs(a), @abs(b));
                        st_lo[k] = s_lo;
                        st_hi[k] = s_hi;
                        const p0 = s_lo * kk;
                        const p1 = s_hi * kk;
                        kv_lo += @min(p0, p1);
                        kv_hi += @max(p0, p1);
                        kv_abs += @max(@abs(p0), @abs(p1));
                    }
                    const kv_eps = 12.0 * f32_u * kv_abs;
                    kv_lo -= kv_eps;
                    kv_hi += kv_eps;
                    const vv: f64 = @floatCast(pv_s[(t * hv + h) * dv + d_v]);
                    const d0 = (vv - kv_hi) * beta_val;
                    const d1 = (vv - kv_lo) * beta_val;
                    const d_eps = 4.0 * f32_u * (@abs(vv) + @max(@abs(kv_lo), @abs(kv_hi))) * @abs(beta_val);
                    const delta_lo = @min(d0, d1) - d_eps;
                    const delta_hi = @max(d0, d1) + d_eps;
                    for (0..dk) |k| {
                        const kk: f64 = @floatCast(pk_s[(t * hk + h_k) * dk + k]);
                        const kd0 = kk * delta_lo;
                        const kd1 = kk * delta_hi;
                        const n_lo = st_lo[k] + @min(kd0, kd1);
                        const n_hi = st_hi[k] + @max(kd0, kd1);
                        const step_eps = 4.0 * f32_u * (@max(@abs(st_lo[k]), @abs(st_hi[k])) + @max(@abs(kd0), @abs(kd1)));
                        const r_lo: f32 = @floatCast(n_lo - step_eps);
                        const r_hi: f32 = @floatCast(n_hi + step_eps);
                        st_lo[k] = @floatCast(bf16BitsToF32(f32ToBf16Bits(r_lo)));
                        st_hi[k] = @floatCast(bf16BitsToF32(f32ToBf16Bits(r_hi)));
                    }
                }
                for (0..dk) |k| {
                    const got: f64 = @floatCast(bf16BitsToF32(so_s[base + k]));
                    const mid = 0.5 * (st_lo[k] + st_hi[k]);
                    const err = @abs(got - mid);
                    if (err > worst_err) worst_err = err;
                    if (got < st_lo[k] or got > st_hi[k]) {
                        std.debug.print(
                            "  [REPLAY-ORACLE FAIL] T={d} n_steps={d} h={d} dv={d} k={d} got={d:.6} outside [{d:.6}, {d:.6}]\n",
                            .{ t_nodes, n_steps, h, d_v, k, got, st_lo[k], st_hi[k] },
                        );
                        return error.OracleBoundExceeded;
                    }
                }
            }
        }
    }
    for (state_out.raw.hostSlice(u16).?[state_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);

    if (run_mutant) {
        // Positive control: run the UNMUTATED v2 PSO through the exact same mutant dispatcher and require 0 mismatches.
        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.gdn_decode_replay_bf16_metal_msl,
            fusion_gen.gdn_decode_replay_bf16_metal_fn,
            fusion_gen.gdn_decode_replay_bf16_metal_math_mode,
        );
        @memset(state_out.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
        try dispatchMutatedDecodeReplay(ctx, ctrl_pso, v2_spec);
        const ctrl_mis = try assertGuardedEqualAndUntouched(state_out_v1, state_out, .bfloat16, "decode_replay.control");
        try std.testing.expectEqual(@as(usize, 0), ctrl_mis);

        // Real compiled GPU v2 kernel mutant: perturb st0 store by +1.0f and count kills strictly on non-sentinel cells.
        const mut_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fusion_gen.gdn_decode_replay_bf16_metal_fn,
            fusion_gen.gdn_decode_replay_bf16_metal_msl,
            fusion_gen.gdn_decode_replay_bf16_metal_math_mode,
            "state_out[base + 0u] = static_cast<bfloat>(st0);",
            "state_out[base + 0u] = static_cast<bfloat>(st0 + 1.0f);",
        );
        @memset(state_out.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
        try dispatchMutatedDecodeReplay(ctx, mut_pso, v2_spec);
        const mut_kills = try countNonSentinelMutantKills(state_out_v1, state_out, .bfloat16);
        try std.testing.expect(mut_kills > 0);
    }

    if (run_timing and shape_count > 0) {
        for (0..ABBA_WARMUP) |_| {
            _ = try timeDecodeReplayUs(ctx, false, &v1c, &v1_ins, &v1_outs, v2_spec, shape_grid, shape_tg);
            _ = try timeDecodeReplayUs(ctx, true, &v1c, &v1_ins, &v1_outs, v2_spec, shape_grid, shape_tg);
        }
        var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
        var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
        var si: usize = 0;
        for (0..ABBA_ROUNDS) |_| {
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                s_v1[si] = try timeDecodeReplayUs(ctx, false, &v1c, &v1_ins, &v1_outs, v2_spec, shape_grid, shape_tg);
                s_v2[si] = try timeDecodeReplayUs(ctx, true, &v1c, &v1_ins, &v1_outs, v2_spec, shape_grid, shape_tg);
                s_v2[si + 1] = try timeDecodeReplayUs(ctx, true, &v1c, &v1_ins, &v1_outs, v2_spec, shape_grid, shape_tg);
                s_v1[si + 1] = try timeDecodeReplayUs(ctx, false, &v1c, &v1_ins, &v1_outs, v2_spec, shape_grid, shape_tg);
                si += 2;
            }
        }
        const v1_us = medianUs(&s_v1);
        const v2_us = medianUs(&s_v2);
        const w: f64 = @floatFromInt(shape_count);
        row_w_v1.* += v1_us * w;
        row_w_v2.* += v2_us * w;
        row_w_sum.* += w;
        std.debug.print(
            "  [GDN-ABBA] L{d:<4} {s:<38} T={d:<3} n={d:<2} cnt={d:<5} v1={d:>7.2}us v2={d:>7.2}us ratio={d:.3}x mis=0\n",
            .{ row.record_line, row.base_name, t_nodes, n_steps, shape_count, v1_us, v2_us, v1_us / v2_us },
        );
    } else {
        std.debug.print(
            "  [GDN-0ULP] L{d:<4} {s:<38} {s:<9} T={d:<2} n={d:<2} cnt={d:<5} worst_st_err={e:.2} guard=OK mis=0 PASS\n",
            .{ row.record_line, row.base_name, label, t_nodes, n_steps, shape_count, worst_err },
        );
    }
}

fn verifyDecodeReplayRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    warn_rows: *usize,
    tot_w_v1: *f64,
    tot_w_v2: *f64,
    tot_w_sum: *f64,
) !void {
    // Fail closed if the pinned kit's decode_k1r.metal or log1p.metal is missing or fails SHA-256.
    // Never skip L16 0-ULP comparison or report PASS without v1.
    verifyKitKernelDigest(v1_kit_digests_txt, "kernels/gdn/decode_k1r.metal", v1_decode_k1r_src, PINNED_DECODE_K1R_SHA256) catch |e| {
        std.debug.print(
            "  [GDN-FAIL] L{d} decode_replay requires SHA-256 verified pinned mlx_serve_kit decode_k1r.metal (pass -Dsuite or -Dv1-kit=<dir>): {t}\n",
            .{ row.record_line, e },
        );
        return e;
    };
    verifyKitKernelDigest(v1_kit_digests_txt, "kernels/gdn/log1p.metal", v1_log1p_src, PINNED_LOG1P_SHA256) catch |e| {
        std.debug.print(
            "  [GDN-FAIL] L{d} decode_replay requires SHA-256 verified pinned mlx_serve_kit log1p.metal (pass -Dsuite or -Dv1-kit=<dir>): {t}\n",
            .{ row.record_line, e },
        );
        return e;
    };

    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;
    var shapes_seen: usize = 0;

    for (row.shapes) |shape| {
        shapes_seen += 1;
        const t_min: usize = shape.k_dim;
        const t_max: usize = shape.n_dim;
        try std.testing.expect(t_min >= 1 and t_min <= t_max);
        // Verify every candidate T inside the recorded (b1, b6) bucket against v1 0-ULP.
        var t_cur = t_min;
        while (t_cur <= t_max) : (t_cur += 1) {
            const is_primary = (t_cur == t_max);
            const path_cap: usize = @min(t_cur, 6);
            const n_steps: usize = @min(path_cap, 4);
            const do_mut = !mut_done and is_primary;
            if (do_mut) mut_done = true;
            try verifyDecodeReplayCase(
                allocator,
                ctx,
                &arena,
                row,
                shape.grid,
                shape.tg,
                t_cur,
                path_cap,
                n_steps,
                true,
                do_mut,
                run_timing,
                if (is_primary) shape.count else 0,
                &row_w_v1,
                &row_w_v2,
                &row_w_sum,
                if (is_primary) "recorded" else "bucket-T",
            );
        }
    }
    try std.testing.expectEqual(@as(usize, 8), shapes_seen);
    try std.testing.expect(mut_done);

    // Synthetic domain-boundary cases vs v1: T=1 (min window) and T=12 with n_path=path.len=12 (n_path >= 5).
    const base_grid = row.shapes[0].grid;
    const base_tg = row.shapes[0].tg;
    try verifyDecodeReplayCase(allocator, ctx, &arena, row, base_grid, base_tg, 1, 1, 1, true, false, false, 0, &row_w_v1, &row_w_v2, &row_w_sum, "synth-T1");
    try verifyDecodeReplayCase(allocator, ctx, &arena, row, base_grid, base_tg, 12, 12, 12, true, false, false, 0, &row_w_v1, &row_w_v2, &row_w_sum, "synth-n12");

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        tot_w_v1.* += row_w_v1;
        tot_w_v2.* += row_w_v2;
        tot_w_sum.* += row_w_sum;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [GDN-ROW] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

// ============================================================================
// 2. tnx_gdn_rot_and_ab (L91)
// ============================================================================

fn compileV1RotAndAb(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    x: qs.Tensor,
    w_ab: qs.Tensor,
    x_rot: qs.Tensor,
    a_out: qs.Tensor,
    b_out: qs.Tensor,
) !V1Compiled {
    const sp = row.gdn_rot_and_ab orelse return error.MissingGdnSpec;
    const rot_dt = try parseDType(sp.rot_t);
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, sp.v1_defines });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "X", "W_AB" };
    const out_names = [_][]const u8{ "X_ROT", "A_OUT", "B_OUT" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_epilogue_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(sp.k_dim) } },
        .{ .name = "HV", .value = .{ .int = @intCast(sp.hv) } },
        .{ .name = "ROT_T", .value = .{ .dtype = rot_dt } },
    };
    const ins = [_]qs.Tensor{ x, w_ab };
    const outs = [_]qs.Tensor{ x_rot, a_out, b_out };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
    errdefer gen.deinit(allocator);
    try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn timeRotAndAbUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    x: qs.Tensor,
    w_ab: qs.Tensor,
    x_rot: qs.Tensor,
    a_out: qs.Tensor,
    b_out: qs.Tensor,
    grid: [3]u32,
    tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .w_ab = w_ab,
            .x_rot = x_rot,
            .a_out = a_out,
            .b_out = b_out,
        });
    } else {
        const ins = [_]qs.Tensor{ x, w_ab };
        const outs = [_]qs.Tensor{ x_rot, a_out, b_out };
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchMutatedRotAndAb(
    ctx: *qs.Context,
    mut_pso: qs.Pipeline,
    spec: gdn.rot_and_ab.RotAndAbSpec,
) !void {
    const facts: qs.op_contract.Facts(gdn.rot_and_ab.RotAndAbArg) = .init(.{
        .x = spec.x.facts(),
        .w_ab = spec.w_ab.facts(),
        .x_rot = spec.x_rot.facts(),
        .a_out = spec.a_out.facts(),
        .b_out = spec.b_out.facts(),
    });
    const v = try qs.op_contract.validate(&gdn.rot_and_ab.ROT_AND_AB_CONTRACT, .metal, &facts, {});
    const root = gdn.graphs.graph_gdn_rot_and_ab_2048_32_bf16.single;
    const p: gdn.graphs.RotAndAbParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ 1 + (2 * gdn.graphs.SUPPORTED_HV) / 16, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), mut_pso);
    try enc.setTensorReadOnly(spec.x, comptime gdn.common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w_ab, comptime gdn.common.bufSlot(root, "w_ab"));
    try enc.setTensor(spec.x_rot, comptime gdn.common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.a_out, comptime gdn.common.bufSlot(root, "a_out"));
    try enc.setTensor(spec.b_out, comptime gdn.common.bufSlot(root, "b_out"));
    try enc.setValue(gdn.graphs.RotAndAbParams, &p, comptime gdn.common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    enc.end();
    _ = try cb.commitAndWait();
}

fn verifyRotAndAbRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    warn_rows: *usize,
) !void {
    const sp = row.gdn_rot_and_ab orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;

    for (row.shapes) |shape| {
        const m_rows = shape.n_dim;
        const k_dim = sp.k_dim;
        const hv = sp.hv;
        try arena.reset();

        const x = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(k_dim), @intCast(2 * hv) }, .bfloat16);
        const xr1 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16, false);
        const a1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(m_rows), @intCast(hv) }, .bfloat16, false);
        const b1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(m_rows), @intCast(hv) }, .bfloat16, false);
        const xr2 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16, true);
        const a2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(m_rows), @intCast(hv) }, .bfloat16, true);
        const b2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(m_rows), @intCast(hv) }, .bfloat16, true);

        fillDeterministicBf16Scale(x.hostSlice(u16).?, @as(u64, row.record_line) * 1013 + m_rows, 0.5);
        fillDeterministicBf16Scale(w_ab.hostSlice(u16).?, @as(u64, row.record_line) * 2027 + m_rows, 0.25);

        var v1 = try compileV1RotAndAb(allocator, ctx, row, x, w_ab, xr1.view, a1.view, b1.view);
        defer v1.deinit(allocator);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const ins = [_]qs.Tensor{ x, w_ab };
            const outs = [_]qs.Tensor{ xr1.view, a1.view, b1.view };
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, shape.grid, shape.tg, null);
            const res = try gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x,
                .w_ab = w_ab,
                .x_rot = xr2.view,
                .a_out = a2.view,
                .b_out = b2.view,
            });
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, res.grid);
            try std.testing.expectEqual(shape.tg, res.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const mis = (try assertGuardedEqualAndUntouched(xr1, xr2, .bfloat16, "rot_and_ab.x_rot")) +
            (try assertGuardedEqualAndUntouched(a1, a2, .bfloat16, "rot_and_ab.a_out")) +
            (try assertGuardedEqualAndUntouched(b1, b2, .bfloat16, "rot_and_ab.b_out"));
        try std.testing.expectEqual(@as(usize, 0), mis);

        // Independent f64 oracle check on a_out & b_out for every recorded shape (M=1 and M=8):
        // Derived bound: 128-FMA chain + 16 sequential adds <= 144u; 160u leaves headroom without 14x slack.
        {
            const x_s = x.hostSlice(u16).?;
            const w_s = w_ab.hostSlice(u16).?;
            const a2_s = a2.view.hostSlice(u16).?;
            const b2_s = b2.view.hostSlice(u16).?;
            for (0..m_rows) |mi| {
                for (0..2 * hv) |col| {
                    var acc: f64 = 0.0;
                    var abs_acc: f64 = 0.0;
                    for (0..k_dim) |k| {
                        const xv: f64 = @floatCast(bf16BitsToF32(x_s[mi * k_dim + k]));
                        const wv: f64 = @floatCast(bf16BitsToF32(w_s[k * (2 * hv) + col]));
                        acc += xv * wv;
                        abs_acc += @abs(xv * wv);
                    }
                    const got_bits = if (col < hv) a2_s[mi * hv + col] else b2_s[mi * hv + (col - hv)];
                    const got: f64 = @floatCast(bf16BitsToF32(got_bits));
                    const bound = 0.5 * @max(bf16Ulp(acc), bf16Ulp(got)) + 160.0 * std.math.ldexp(@as(f64, 1.0), -24) * abs_acc;
                    try std.testing.expect(@abs(got - acc) <= bound);
                }
            }
        }

        if (!mut_done) {
            mut_done = true;
            const rot_spec: gdn.rot_and_ab.RotAndAbSpec = .{
                .x = x,
                .w_ab = w_ab,
                .x_rot = xr2.view,
                .a_out = a2.view,
                .b_out = b2.view,
            };
            // Positive control: run UNMUTATED v2 PSO through the exact same mutant dispatcher -> 0 mismatches.
            const ctrl_pso = try ctx.pipelines.getOrCompile(
                ctx.dev,
                fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_msl,
                fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_fn,
                fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_math_mode,
            );
            @memset(xr2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            try dispatchMutatedRotAndAb(ctx, ctrl_pso, rot_spec);
            const ctrl_mis = try assertGuardedEqualAndUntouched(xr1, xr2, .bfloat16, "rot_and_ab.control");
            try std.testing.expectEqual(@as(usize, 0), ctrl_mis);

            // Real compiled GPU v2 kernel mutant: perturb v0 store by +1.0f and count kills strictly on non-sentinel cells.
            const mut_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_fn,
                fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_msl,
                fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_math_mode,
                "bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3)",
                "bfloat(v0 + 1.0f), bfloat(v1), bfloat(v2), bfloat(v3)",
            );
            @memset(xr2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            try dispatchMutatedRotAndAb(ctx, mut_pso, rot_spec);
            const mut_kills = try countNonSentinelMutantKills(xr1, xr2, .bfloat16);
            try std.testing.expect(mut_kills > 0);
        }

        if (run_timing) {
            for (0..ABBA_WARMUP) |_| {
                _ = try timeRotAndAbUs(ctx, false, &v1, x, w_ab, xr1.view, a1.view, b1.view, shape.grid, shape.tg);
                _ = try timeRotAndAbUs(ctx, true, &v1, x, w_ab, xr2.view, a2.view, b2.view, shape.grid, shape.tg);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    s_v1[si] = try timeRotAndAbUs(ctx, false, &v1, x, w_ab, xr1.view, a1.view, b1.view, shape.grid, shape.tg);
                    s_v2[si] = try timeRotAndAbUs(ctx, true, &v1, x, w_ab, xr2.view, a2.view, b2.view, shape.grid, shape.tg);
                    s_v2[si + 1] = try timeRotAndAbUs(ctx, true, &v1, x, w_ab, xr2.view, a2.view, b2.view, shape.grid, shape.tg);
                    s_v1[si + 1] = try timeRotAndAbUs(ctx, false, &v1, x, w_ab, xr1.view, a1.view, b1.view, shape.grid, shape.tg);
                    si += 2;
                }
            }
            const v1_us = medianUs(&s_v1);
            const v2_us = medianUs(&s_v2);
            const w: f64 = @floatFromInt(shape.count);
            row_w_v1 += v1_us * w;
            row_w_v2 += v2_us * w;
            row_w_sum += w;
            std.debug.print(
                "  [GDN-ABBA] L{d:<4} {s:<38} M={d:<5} cnt={d:<5} v1={d:>7.2}us v2={d:>7.2}us ratio={d:.3}x mis=0\n",
                .{ row.record_line, row.base_name, m_rows, shape.count, v1_us, v2_us, v1_us / v2_us },
            );
        } else {
            std.debug.print(
                "  [GDN-0ULP] L{d:<4} {s:<38} M={d:<5} cnt={d:<5} guard=OK mismatches=0 PASS\n",
                .{ row.record_line, row.base_name, m_rows, shape.count },
            );
        }
    }
    try std.testing.expect(mut_done);

    // Synthetic contract-domain boundary shapes vs v1: M=2 and M=MAX_M_ROWS (512).
    for ([_]u32{ 2, gdn.rot_and_ab.MAX_M_ROWS }) |synth_m| {
        const k_dim = sp.k_dim;
        const hv = sp.hv;
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(synth_m), @intCast(k_dim) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(k_dim), @intCast(2 * hv) }, .bfloat16);
        const xr1 = try allocGuardedTensor(&arena, &.{ @intCast(synth_m), @intCast(k_dim) }, .bfloat16, false);
        const a1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(synth_m), @intCast(hv) }, .bfloat16, false);
        const b1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(synth_m), @intCast(hv) }, .bfloat16, false);
        const xr2 = try allocGuardedTensor(&arena, &.{ @intCast(synth_m), @intCast(k_dim) }, .bfloat16, true);
        const a2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(synth_m), @intCast(hv) }, .bfloat16, true);
        const b2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(synth_m), @intCast(hv) }, .bfloat16, true);
        fillDeterministicBf16Scale(x.hostSlice(u16).?, @as(u64, synth_m) * 7001 + 1, 0.5);
        fillDeterministicBf16Scale(w_ab.hostSlice(u16).?, @as(u64, synth_m) * 7001 + 2, 0.25);

        var v1 = try compileV1RotAndAb(allocator, ctx, row, x, w_ab, xr1.view, a1.view, b1.view);
        defer v1.deinit(allocator);
        const s_grid: [3]u32 = .{ (1 + (2 * hv) / 16) * 256, synth_m, 1 };
        const s_tg: [3]u32 = .{ 256, 1, 1 };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const ins = [_]qs.Tensor{ x, w_ab };
        const outs = [_]qs.Tensor{ xr1.view, a1.view, b1.view };
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, s_grid, s_tg, null);
        _ = try gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .w_ab = w_ab,
            .x_rot = xr2.view,
            .a_out = a2.view,
            .b_out = b2.view,
        });
        enc.end();
        _ = try cb.commitAndWait();
        const s_mis = (try assertGuardedEqualAndUntouched(xr1, xr2, .bfloat16, "rot_and_ab.synth.x_rot")) +
            (try assertGuardedEqualAndUntouched(a1, a2, .bfloat16, "rot_and_ab.synth.a_out")) +
            (try assertGuardedEqualAndUntouched(b1, b2, .bfloat16, "rot_and_ab.synth.b_out"));
        try std.testing.expectEqual(@as(usize, 0), s_mis);
    }

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [GDN-ROW] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

// ============================================================================
// 3. tnx_gdn_norm_gate_quant_prefill (L179 RPS=4, L183 RPS=1)
// ============================================================================

fn compileV1NormGateQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    y: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    xq: qs.Tensor,
    xs: qs.Tensor,
) !V1Compiled {
    const sp = row.gdn_norm_gate_quant orelse return error.MissingGdnSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ v1_sign_lut.SIGN_LUT_HEADER, sp.v1_defines });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "y", "z_buf", "norm_w" };
    const out_names = [_][]const u8{ "xq", "xs" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_epilogue_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "YT", .value = .{ .dtype = try parseDType(sp.yt) } },
        .{ .name = "ZT", .value = .{ .dtype = try parseDType(sp.zt) } },
        .{ .name = "NT", .value = .{ .dtype = try parseDType(sp.nt) } },
        .{ .name = "HV", .value = .{ .int = @intCast(sp.hv) } },
        .{ .name = "Z_OFF", .value = .{ .int = @intCast(sp.z_off) } },
        .{ .name = "Z_STRIDE", .value = .{ .int = @intCast(sp.z_stride) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(sp.eps_bits)) } },
        .{ .name = "ROWS_PER_SG", .value = .{ .int = @intCast(sp.rows_per_sg) } },
        .{ .name = "NGQ_FAST", .value = .{ .int = @intCast(sp.ngq_fast) } },
    };
    const ins = [_]qs.Tensor{ y, z_buf, norm_w };
    const outs = [_]qs.Tensor{ xq, xs };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
    errdefer gen.deinit(allocator);
    try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn timeNgqUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    rps: u32,
    y: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    xq: qs.Tensor,
    xs: qs.Tensor,
    grid: [3]u32,
    tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .y = y,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .xq = xq,
            .xs = xs,
            .rows_per_sg = if (rps == 4) .rps4 else .rps1,
        });
    } else {
        const ins = [_]qs.Tensor{ y, z_buf, norm_w };
        const outs = [_]qs.Tensor{ xq, xs };
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn verifyNormGateQuantRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    warn_rows: *usize,
) !void {
    const sp = row.gdn_norm_gate_quant orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;

    for (row.shapes) |shape| {
        const m_rows = shape.n_dim;
        const hv = sp.hv;
        const z_stride = sp.z_stride;
        const needed: usize = @as(usize, m_rows) * (hv * 128 * 2 + z_stride * 2 + hv * 128 * 2 + (hv / 2) * 8) + 64 * 1024 * 1024;
        var arena = try ctx.createArena(needed);
        defer arena.deinit();

        const y = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(hv), 128 }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(z_stride) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const xq1 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(hv * 128) }, .int8, false);
        const xs1 = try allocGuardedTensor(&arena, &.{ @intCast(hv / 2), @intCast(m_rows) }, .float32, false);
        const xq2 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(hv * 128) }, .int8, true);
        const xs2 = try allocGuardedTensor(&arena, &.{ @intCast(hv / 2), @intCast(m_rows) }, .float32, true);

        const seed = @as(u64, row.record_line) * 3001 + m_rows;
        fillDeterministicBf16Scale(y.hostSlice(u16).?, seed + 1, 0.75);
        fillDeterministicBf16Scale(z_buf.hostSlice(u16).?, seed + 2, 1.0);
        fillDeterministicBf16Range(norm_w.hostSlice(u16).?, seed + 3, 0.5, 1.5);

        var v1 = try compileV1NormGateQuant(allocator, ctx, row, y, z_buf, norm_w, xq1.view, xs1.view);
        defer v1.deinit(allocator);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const ins = [_]qs.Tensor{ y, z_buf, norm_w };
            const outs = [_]qs.Tensor{ xq1.view, xs1.view };
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, shape.grid, shape.tg, null);
            const res = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .y = y,
                .z_buf = z_buf,
                .norm_w = norm_w,
                .xq = xq2.view,
                .xs = xs2.view,
                .rows_per_sg = if (sp.rows_per_sg == 4) .rps4 else .rps1,
            });
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, res.grid);
            try std.testing.expectEqual(shape.tg, res.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const mis = (try assertGuardedEqualAndUntouched(xq1, xq2, .int8, "ngq.xq")) +
            (try assertGuardedEqualAndUntouched(xs1, xs2, .float32, "ngq.xs"));
        try std.testing.expectEqual(@as(usize, 0), mis);

        if (!mut_done and m_rows <= 64) {
            mut_done = true;
            // Independent f64 oracle check on xs (block max / 127) for row 0, blk 0 + GPU mutant zeroing norm_w.
            const y_s = y.hostSlice(u16).?;
            const z_s = z_buf.hostSlice(u16).?;
            const nw_s = norm_w.hostSlice(u16).?;
            const eps: f64 = @floatCast(@as(f32, @bitCast(sp.eps_bits)));
            var fwht_buf: [256]f64 = undefined;
            for (0..2) |hh| {
                var sum_sq: f64 = 0.0;
                for (0..128) |d| {
                    const yv: f64 = @floatCast(bf16BitsToF32(y_s[hh * 128 + d]));
                    sum_sq += yv * yv;
                }
                const inv_rms = 1.0 / @sqrt(sum_sq / 128.0 + eps);
                for (0..128) |d| {
                    const yv: f64 = @floatCast(bf16BitsToF32(y_s[hh * 128 + d]));
                    const nw: f64 = @floatCast(bf16BitsToF32(nw_s[d]));
                    const zv: f64 = @floatCast(bf16BitsToF32(z_s[sp.z_off + hh * 128 + d]));
                    const n_val: f64 = @as(f64, @floatCast(bf16BitsToF32(f32ToBf16Bits(@floatCast(yv * inv_rms))))) * nw;
                    const g_val: f64 = 1.0 / (1.0 + @exp(-zv));
                    const prod: f64 = @floatCast(bf16BitsToF32(f32ToBf16Bits(@floatCast(n_val * g_val))));
                    const k_idx: u32 = @intCast(hh * 128 + d);
                    const sgn: f64 = if (v1_sign_lut.splitmixSignBit(k_idx) == 0) 1.0 else -1.0;
                    fwht_buf[k_idx] = prod * sgn;
                }
            }
            var stride: usize = 1;
            while (stride < 256) : (stride <<= 1) {
                var i: usize = 0;
                while (i < 256) : (i += stride * 2) {
                    for (0..stride) |j| {
                        const va = fwht_buf[i + j];
                        const vb = fwht_buf[i + j + stride];
                        fwht_buf[i + j] = va + vb;
                        fwht_buf[i + j + stride] = va - vb;
                    }
                }
            }
            var amax: f64 = 0.0;
            for (0..256) |k| amax = @max(amax, @abs(fwht_buf[k] * 0.0625));
            const want_sv = @max(amax / 127.0, 1e-20);
            const got_sv: f64 = @floatCast(xs2.view.hostSlice(f32).?[0]);
            // Derived error bound: fast::rsqrt (~2^-22) + fast::exp/divide (~2^-21) + bf16 rounding across 256-pt FWHT / 16.
            try std.testing.expect(@abs(got_sv - want_sv) <= 2e-4 * want_sv + 1e-6);
            // Verify quantized xq elements on row 0, blk 0 against the f64 oracle within +-1 (fast::rint ties/rounding).
            const xq2_s = xq2.view.hostSlice(i8).?;
            const inv_sv = 1.0 / want_sv;
            for (0..256) |k| {
                const want_q = std.math.clamp(@round((fwht_buf[k] * 0.0625) * inv_sv), -127.0, 127.0);
                const got_q: f64 = @floatFromInt(xq2_s[k]);
                try std.testing.expect(@abs(got_q - want_q) <= 1.0);
            }

            // Positive control + real compiled GPU v2 kernel mutant through one shared dispatch path.
            const mut_fn = if (sp.rows_per_sg == 4)
                fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_fn
            else
                fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_fn;
            const mut_msl = if (sp.rows_per_sg == 4)
                fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_msl
            else
                fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_msl;
            const mut_mm = if (sp.rows_per_sg == 4)
                fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_math_mode
            else
                fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_math_mode;
            const ctrl_pso = try ctx.pipelines.getOrCompile(ctx.dev, mut_msl, mut_fn, mut_mm);
            const mut_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                mut_fn,
                mut_msl,
                mut_mm,
                "metal::fast::clamp(metal::fast::rint(v0 * inv), -127.0f, 127.0f)",
                "metal::fast::clamp(metal::fast::rint((v0 + 1.0f) * inv), -127.0f, 127.0f)",
            );
            const m_facts: qs.op_contract.Facts(gdn.norm_gate_quant.NormGateQuantArg) = .init(.{
                .y = y.facts(),
                .z_buf = z_buf.facts(),
                .norm_w = norm_w.facts(),
                .xq = xq2.view.facts(),
                .xs = xs2.view.facts(),
            });
            const m_rps: ?gdn.norm_gate_quant.RowsPerSg = if (sp.rows_per_sg == 4) .rps4 else .rps1;
            const m_v = try qs.op_contract.validate(&gdn.norm_gate_quant.NORM_GATE_QUANT_CONTRACT, .metal, &m_facts, m_rps);
            const m_root = gdn.graphs.graph_gdn_norm_gate_quant_prefill_rps4_bf16.single;
            const m_p: gdn.graphs.NormGateQuantParams = .{ .m_rows = m_v.dims.m_rows };
            // 1. Positive control (unmutated PSO -> 0 mismatches).
            @memset(xq2.raw.hostSlice(i8).?, SENTINEL_I8_V2);
            {
                var cb_c = try ctx.beginCommandBuffer(false);
                var enc_c = try cb_c.beginCompute();
                try enc_c.bindPipeline(m_v.ticket(), ctrl_pso);
                try enc_c.setTensorReadOnly(y, comptime gdn.common.bufSlot(m_root, "y"));
                try enc_c.setTensorReadOnly(z_buf, comptime gdn.common.bufSlot(m_root, "z_buf"));
                try enc_c.setTensorReadOnly(norm_w, comptime gdn.common.bufSlot(m_root, "norm_w"));
                try enc_c.setTensor(xq2.view, comptime gdn.common.bufSlot(m_root, "xq"));
                try enc_c.setTensor(xs2.view, comptime gdn.common.bufSlot(m_root, "xs"));
                try enc_c.setValue(gdn.graphs.NormGateQuantParams, &m_p, comptime gdn.common.paramsSlot(m_root));
                try enc_c.launchThreadgroups(m_v.ticket(), .{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, shape.tg);
                enc_c.end();
                _ = try cb_c.commitAndWait();
                try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(xq1, xq2, .int8, "ngq.control"));
            }
            // 2. Mutated PSO -> non-sentinel kills > 0.
            @memset(xq2.raw.hostSlice(i8).?, SENTINEL_I8_V2);
            {
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                try enc_m.bindPipeline(m_v.ticket(), mut_pso);
                try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(m_root, "y"));
                try enc_m.setTensorReadOnly(z_buf, comptime gdn.common.bufSlot(m_root, "z_buf"));
                try enc_m.setTensorReadOnly(norm_w, comptime gdn.common.bufSlot(m_root, "norm_w"));
                try enc_m.setTensor(xq2.view, comptime gdn.common.bufSlot(m_root, "xq"));
                try enc_m.setTensor(xs2.view, comptime gdn.common.bufSlot(m_root, "xs"));
                try enc_m.setValue(gdn.graphs.NormGateQuantParams, &m_p, comptime gdn.common.paramsSlot(m_root));
                try enc_m.launchThreadgroups(m_v.ticket(), .{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, shape.tg);
                enc_m.end();
                _ = try cb_m.commitAndWait();
                const mut_kills = try countNonSentinelMutantKills(xq1, xq2, .int8);
                try std.testing.expect(mut_kills > 0);
            }
        }

        if (run_timing) {
            for (0..ABBA_WARMUP) |_| {
                _ = try timeNgqUs(ctx, false, &v1, sp.rows_per_sg, y, z_buf, norm_w, xq1.view, xs1.view, shape.grid, shape.tg);
                _ = try timeNgqUs(ctx, true, &v1, sp.rows_per_sg, y, z_buf, norm_w, xq2.view, xs2.view, shape.grid, shape.tg);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    s_v1[si] = try timeNgqUs(ctx, false, &v1, sp.rows_per_sg, y, z_buf, norm_w, xq1.view, xs1.view, shape.grid, shape.tg);
                    s_v2[si] = try timeNgqUs(ctx, true, &v1, sp.rows_per_sg, y, z_buf, norm_w, xq2.view, xs2.view, shape.grid, shape.tg);
                    s_v2[si + 1] = try timeNgqUs(ctx, true, &v1, sp.rows_per_sg, y, z_buf, norm_w, xq2.view, xs2.view, shape.grid, shape.tg);
                    s_v1[si + 1] = try timeNgqUs(ctx, false, &v1, sp.rows_per_sg, y, z_buf, norm_w, xq1.view, xs1.view, shape.grid, shape.tg);
                    si += 2;
                }
            }
            const v1_us = medianUs(&s_v1);
            const v2_us = medianUs(&s_v2);
            const w: f64 = @floatFromInt(shape.count);
            row_w_v1 += v1_us * w;
            row_w_v2 += v2_us * w;
            row_w_sum += w;
            std.debug.print(
                "  [GDN-ABBA] L{d:<4} {s:<38} RPS={d} M={d:<5} cnt={d:<4} v1={d:>8.2}us v2={d:>8.2}us ratio={d:.3}x mis=0\n",
                .{ row.record_line, row.base_name, sp.rows_per_sg, m_rows, shape.count, v1_us, v2_us, v1_us / v2_us },
            );
        } else {
            std.debug.print(
                "  [GDN-0ULP] L{d:<4} {s:<38} RPS={d} M={d:<5} cnt={d:<4} guard=OK mismatches=0 PASS\n",
                .{ row.record_line, row.base_name, sp.rows_per_sg, m_rows, shape.count },
            );
        }
    }
    try std.testing.expect(mut_done);

    // Synthetic contract-domain coverage vs v1:
    //   - partial-SG early return (M=1 on both rps1 & rps4; M=31 and M=33 on rps4)
    //   - rank-2 z_buf [M, 12288]
    //   - automatic RPS selection (rows_per_sg = null: M=31 -> rps1, M=64 -> rps4)
    {
        const synth_ms: []const u32 = if (sp.rows_per_sg == 4) &.{ 1, 31, 33, 64 } else &.{ 1, 31 };
        const hv = sp.hv;
        const z_stride = sp.z_stride;
        var s_arena = try ctx.createArena(32 * 1024 * 1024);
        defer s_arena.deinit();
        for (synth_ms) |sm| {
            try s_arena.reset();
            const y = try s_arena.allocTensor(&.{ 1, @intCast(sm), @intCast(hv), 128 }, .bfloat16);
            const z3 = try s_arena.allocTensor(&.{ 1, @intCast(sm), @intCast(z_stride) }, .bfloat16);
            var z2 = try qs.Tensor.initContiguous(z3.mtlBuf(), z3.byteOffset(), z3.hostPtr(), &.{ @intCast(sm), @intCast(z_stride) }, .bfloat16);
            z2.owner = z3.owner;
            const norm_w = try s_arena.allocTensor(&.{128}, .bfloat16);
            const xq1 = try allocGuardedTensor(&s_arena, &.{ @intCast(sm), @intCast(hv * 128) }, .int8, false);
            const xs1 = try allocGuardedTensor(&s_arena, &.{ @intCast(hv / 2), @intCast(sm) }, .float32, false);
            const xq2 = try allocGuardedTensor(&s_arena, &.{ @intCast(sm), @intCast(hv * 128) }, .int8, true);
            const xs2 = try allocGuardedTensor(&s_arena, &.{ @intCast(hv / 2), @intCast(sm) }, .float32, true);
            fillDeterministicBf16Scale(y.hostSlice(u16).?, @as(u64, sm) * 9001 + sp.rows_per_sg, 0.75);
            fillDeterministicBf16Scale(z3.hostSlice(u16).?, @as(u64, sm) * 9001 + 2, 1.0);
            fillDeterministicBf16Range(norm_w.hostSlice(u16).?, @as(u64, sm) * 9001 + 3, 0.5, 1.5);

            var v1 = try compileV1NormGateQuant(allocator, ctx, row, y, z3, norm_w, xq1.view, xs1.view);
            defer v1.deinit(allocator);
            const s_grid: [3]u32 = .{ (hv / 2) * 256, gdn.common.ceilDiv(sm, 8 * sp.rows_per_sg), 1 };
            const s_tg: [3]u32 = .{ 256, 1, 1 };
            const use_auto_rps = (sp.rows_per_sg == 1 and sm == 31) or (sp.rows_per_sg == 4 and sm == 64);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const ins = [_]qs.Tensor{ y, z3, norm_w };
            const outs = [_]qs.Tensor{ xq1.view, xs1.view };
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, s_grid, s_tg, null);
            const res = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .y = y,
                .z_buf = if (sm == 1 or sm == 31) z2 else z3,
                .norm_w = norm_w,
                .xq = xq2.view,
                .xs = xs2.view,
                .rows_per_sg = if (use_auto_rps) null else (if (sp.rows_per_sg == 4) .rps4 else .rps1),
            });
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            enc.end();
            _ = try cb.commitAndWait();
            const s_mis = (try assertGuardedEqualAndUntouched(xq1, xq2, .int8, "ngq.synth.xq")) +
                (try assertGuardedEqualAndUntouched(xs1, xs2, .float32, "ngq.synth.xs"));
            try std.testing.expectEqual(@as(usize, 0), s_mis);
        }
    }

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [GDN-ROW] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

// ============================================================================
// 4. tnx_gdn_wy_prep_prework_fused_v6 (L184, L344, L345)
// ============================================================================

fn compileV1WyPrep(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const sp = row.gdn_wy_prep orelse return error.MissingGdnSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ v1_mpp_header, sp.v1_defines });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "qkv", "conv_state", "conv_w", "a_in", "b_in", "A_log", "dt_bias", "q_scale", "k_scale" };
    const out_names = [_][]const u8{ "w", "u", "a", "g_cum", "q_out", "k_out", "conv_out" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = sp.v1_kernel_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_gdn_chunk_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "InT", .value = .{ .dtype = try parseDType(sp.in_t) } },
        .{ .name = "HK", .value = .{ .int = @intCast(sp.hk) } },
        .{ .name = "HV", .value = .{ .int = @intCast(sp.hv) } },
        .{ .name = "QKV_STRIDE", .value = .{ .int = @intCast(sp.qkv_stride) } },
        .{ .name = "QKV_OFF", .value = .{ .int = @intCast(sp.qkv_off) } },
        .{ .name = "A_STRIDE", .value = .{ .int = @intCast(sp.a_stride) } },
        .{ .name = "A_OFF", .value = .{ .int = @intCast(sp.a_off) } },
        .{ .name = "B_STRIDE", .value = .{ .int = @intCast(sp.b_stride) } },
        .{ .name = "B_OFF", .value = .{ .int = @intCast(sp.b_off) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(sp.eps_bits)) } },
        .{ .name = "QK_CHUNK", .value = .{ .int = @intCast(sp.qk_chunk) } },
        .{ .name = "HAS_CONV_INIT", .value = .{ .int = if (sp.has_conv_init) 1 else 0 } },
        .{ .name = "WY_STEP2_NAX", .value = .{ .int = @intCast(sp.wy_step2_nax) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
    errdefer gen.deinit(allocator);
    try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn timeWyPrepUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    v1_ins: []const qs.Tensor,
    v1_outs: []const qs.Tensor,
    v2_spec: gdn.wy_prep.WyPrepSpec,
    grid: [3]u32,
    tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, v2_spec);
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn verifyWyPrepRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    warn_rows: *usize,
) !void {
    const sp = row.gdn_wy_prep orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    const alog_dt = try parseDType(sp.a_log_t);
    const hk: usize = sp.hk;
    const hv: usize = sp.hv;
    const c_dim: usize = (2 * hk + hv) * 128;

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;

    for (row.shapes) |shape| {
        const s_len: usize = shape.n_dim;
        const nc: usize = shape.k_dim;
        const s_qk: usize = nc * 64;
        const per_out_bytes: usize =
            hv * s_qk * 128 * 2 * 2 + // w, u
            hv * s_qk * 64 * 2 + // a
            hv * s_qk * 4 + // g_cum
            s_qk * hk * 128 * 2 * 2 + // q_out, k_out
            3 * c_dim * 2; // conv_out
        const in_bytes: usize = s_len * sp.qkv_stride * 2 + s_len * sp.a_stride * 2 + c_dim * 4 * 2 + 3 * c_dim * 2;
        const needed: usize = in_bytes + 2 * per_out_bytes + 64 * 1024 * 1024;
        var arena = try ctx.createArena(needed);
        defer arena.deinit();

        const qkv = try arena.allocTensor(&.{ 1, @intCast(s_len), @intCast(sp.qkv_stride) }, .bfloat16);
        const conv_state_v1 = if (sp.has_conv_init)
            try arena.allocTensor(&.{ 1, 3, @intCast(c_dim) }, .bfloat16)
        else
            try arena.allocTensor(&.{1}, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(c_dim), 4 }, .bfloat16);
        const ab_buf = try arena.allocTensor(&.{ 1, @intCast(s_len), @intCast(sp.a_stride) }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(hv)}, alog_dt);
        const dt_bias = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
        const q_scale_1d = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale_1d = try arena.allocTensor(&.{1}, .bfloat16);
        const q_scale_0d = try scalarView(q_scale_1d);
        const k_scale_0d = try scalarView(k_scale_1d);

        const w1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, false);
        const uo1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, false);
        const a1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16, false);
        const gc1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32, false);
        const qo1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, false);
        const ko1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, false);
        const co1 = try allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);

        const w2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, true);
        const uo2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, true);
        const a2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16, true);
        const gc2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32, true);
        const qo2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, true);
        const ko2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, true);
        const co2 = try allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);

        const seed = @as(u64, row.record_line) * 4099 + s_len;
        fillDeterministicBf16Scale(qkv.hostSlice(u16).?, seed + 1, 0.35);
        fillDeterministicBf16Scale(conv_state_v1.hostSlice(u16).?, seed + 2, 0.35);
        fillDeterministicBf16Scale(conv_w.hostSlice(u16).?, seed + 3, 0.35);
        fillDeterministicBf16Scale(ab_buf.hostSlice(u16).?, seed + 4, 0.5);
        // Mix production decay regimes across heads in every launch:
        //   - even heads (hv % 2 == 0): A_log in [-1.5, -0.2], dt_bias in [-1.0, 0.5] -> g_cum > -75 (ok == true)
        //   - odd heads  (hv % 2 == 1): A_log in [2.0, 2.77],  dt_bias in [0.8, 1.5]  -> exp(A_log) in [7.4, 16],
        //     driving g_cum < -75 within a 64-token chunk so ALL !ok branches (hpp:482-483, 511, 522, 574, 590) execute!
        const dtb_s = dt_bias.hostSlice(u16).?;
        if (alog_dt == .float32) {
            const al_s = a_log.hostSlice(f32).?;
            for (0..hv) |h| {
                if ((h & 1) == 0) {
                    al_s[h] = -1.5 + 0.08 * @as(f32, @floatFromInt(h / 2));
                    dtb_s[h] = f32ToBf16Bits(-0.8 + 0.08 * @as(f32, @floatFromInt(h / 2)));
                } else {
                    al_s[h] = 2.0 + 0.05 * @as(f32, @floatFromInt(h / 2));
                    dtb_s[h] = f32ToBf16Bits(0.9 + 0.04 * @as(f32, @floatFromInt(h / 2)));
                }
            }
        } else {
            const al_s = a_log.hostSlice(u16).?;
            for (0..hv) |h| {
                if ((h & 1) == 0) {
                    al_s[h] = f32ToBf16Bits(-1.5 + 0.08 * @as(f32, @floatFromInt(h / 2)));
                    dtb_s[h] = f32ToBf16Bits(-0.8 + 0.08 * @as(f32, @floatFromInt(h / 2)));
                } else {
                    al_s[h] = f32ToBf16Bits(2.0 + 0.05 * @as(f32, @floatFromInt(h / 2)));
                    dtb_s[h] = f32ToBf16Bits(0.9 + 0.04 * @as(f32, @floatFromInt(h / 2)));
                }
            }
        }
        // Inject extreme a_in rows so BOTH softplus clamps (apd < -20.0f and apd > +20.0f) are live and observable:
        //   - row 0 (all heads): a_in = -30.0 -> g_cum[0] directly exposes the lower clamp (0.0 vs exp(-30))
        //   - row 1 (odd heads): a_in = +100.0 -> without the upper clamp, fast::exp(+101) overflows to +inf
        const ab_s = ab_buf.hostSlice(u16).?;
        if (s_len >= 4) {
            for (0..hv) |h| {
                ab_s[0 * sp.a_stride + sp.a_off + h] = f32ToBf16Bits(-30.0);
                if ((h & 1) == 1) {
                    ab_s[1 * sp.a_stride + sp.a_off + h] = f32ToBf16Bits(100.0);
                }
            }
        }
        q_scale_1d.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_scale_1d.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);

        const v1_ins = [_]qs.Tensor{ qkv, conv_state_v1, conv_w, ab_buf, ab_buf, a_log, dt_bias, q_scale_0d, k_scale_0d };
        const v1_outs = [_]qs.Tensor{ w1.view, uo1.view, a1.view, gc1.view, qo1.view, ko1.view, co1.view };
        const v2_spec: gdn.wy_prep.WyPrepSpec = .{
            .qkv = qkv,
            .conv_state = if (sp.has_conv_init) conv_state_v1 else null,
            .conv_w = conv_w,
            .a_in = ab_buf,
            .b_in = ab_buf,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale_1d,
            .k_scale = k_scale_1d,
            .w = w2.view,
            .u = uo2.view,
            .a = a2.view,
            .g_cum = gc2.view,
            .q_out = qo2.view,
            .k_out = ko2.view,
            .conv_out = co2.view,
        };

        var v1 = try compileV1WyPrep(allocator, ctx, row, &v1_ins, &v1_outs);
        defer v1.deinit(allocator);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, shape.grid, shape.tg, null);
            const res = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, v2_spec);
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, res.grid);
            try std.testing.expectEqual(shape.tg, res.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const mis = (try assertGuardedEqualAndUntouched(w1, w2, .bfloat16, "wy_prep.w")) +
            (try assertGuardedEqualAndUntouched(uo1, uo2, .bfloat16, "wy_prep.u")) +
            (try assertGuardedEqualAndUntouched(a1, a2, .bfloat16, "wy_prep.a")) +
            (try assertGuardedEqualAndUntouched(gc1, gc2, .float32, "wy_prep.g_cum")) +
            (try assertGuardedEqualAndUntouched(qo1, qo2, .bfloat16, "wy_prep.q_out")) +
            (try assertGuardedEqualAndUntouched(ko1, ko2, .bfloat16, "wy_prep.k_out")) +
            (try assertGuardedEqualAndUntouched(co1, co2, .bfloat16, "wy_prep.conv_out"));
        try std.testing.expectEqual(@as(usize, 0), mis);

        // Fail-closed proof that BOTH ok == true (min_g > -75) and !ok (min_g < -75) decay branches executed!
        {
            const gc_out = gc2.view.hostSlice(f32).?;
            var saw_ok_head = false;
            var saw_not_ok_head = false;
            for (0..hv) |h| {
                var min_g: f32 = 0.0;
                const base = (h * nc + 0) * 64;
                for (0..64) |t| min_g = @min(min_g, gc_out[base + t]);
                if (min_g < -75.0) saw_not_ok_head = true else saw_ok_head = true;
            }
            try std.testing.expect(saw_ok_head);
            try std.testing.expect(saw_not_ok_head);
        }

        if (!mut_done and s_len <= 1280) {
            mut_done = true;
            // Real compiled GPU v2 kernel mutant targeting the !ok branch specifically:
            // drop `smem.wy.meta[0].beta_s[row] *` on the !ok branch (hpp:574/590) and assert w/u diverge!
            const mut_fn = if (alog_dt != .float32)
                fusion_gen.gdn_wy_prep_v6_bf16_metal_fn
            else if (!sp.has_conv_init)
                fusion_gen.gdn_wy_prep_v6_f32_alog_metal_fn
            else
                fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_fn;
            const mut_msl = if (alog_dt != .float32)
                fusion_gen.gdn_wy_prep_v6_bf16_metal_msl
            else if (!sp.has_conv_init)
                fusion_gen.gdn_wy_prep_v6_f32_alog_metal_msl
            else
                fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_msl;
            const mut_mm = if (alog_dt != .float32)
                fusion_gen.gdn_wy_prep_v6_bf16_metal_math_mode
            else if (!sp.has_conv_init)
                fusion_gen.gdn_wy_prep_v6_f32_alog_metal_math_mode
            else
                fusion_gen.gdn_wy_prep_v6_f32_alog_init_metal_math_mode;
            const ctrl_pso = try ctx.pipelines.getOrCompile(ctx.dev, mut_msl, mut_fn, mut_mm);
            const mut_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                mut_fn,
                mut_msl,
                mut_mm,
                "smem.wy.meta[0].beta_s[row] * metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])",
                "metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])",
            );
            const m_facts: qs.op_contract.Facts(gdn.wy_prep.WyPrepArg) = .init(.{
                .qkv = v2_spec.qkv.facts(),
                .conv_state = if (v2_spec.conv_state) |cs| cs.facts() else null,
                .conv_w = v2_spec.conv_w.facts(),
                .a_in = v2_spec.a_in.facts(),
                .b_in = v2_spec.b_in.facts(),
                .a_log = v2_spec.a_log.facts(),
                .dt_bias = v2_spec.dt_bias.facts(),
                .q_scale = v2_spec.q_scale.facts(),
                .k_scale = v2_spec.k_scale.facts(),
                .w = v2_spec.w.facts(),
                .u = v2_spec.u.facts(),
                .a = v2_spec.a.facts(),
                .g_cum = v2_spec.g_cum.facts(),
                .q_out = v2_spec.q_out.facts(),
                .k_out = v2_spec.k_out.facts(),
                .conv_out = v2_spec.conv_out.facts(),
            });
            const m_v = try qs.op_contract.validate(&gdn.wy_prep.WY_PREP_CONTRACT, .metal, &m_facts, {});
            const m_p: gdn.graphs.WyPrepParams = .{ .seq_len = m_v.dims.seq_len };
            // Run positive control (idx 0: unmutated PSO -> 0 mismatches) then mutant (idx 1: !ok-only kills).
            for ([_]qs.Pipeline{ ctrl_pso, mut_pso }, 0..) |run_pso, pass_idx| {
                @memset(w2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
                @memset(uo2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                try enc_m.bindPipeline(m_v.ticket(), run_pso);
                if (sp.has_conv_init) {
                    const m_root = gdn.graphs.graph_gdn_wy_prep_v6_f32_alog_init.single;
                    try enc_m.setTensorReadOnly(v2_spec.qkv, comptime gdn.common.bufSlot(m_root, "qkv"));
                    try enc_m.setTensorReadOnly(v2_spec.conv_state.?, comptime gdn.common.bufSlot(m_root, "conv_state"));
                    try enc_m.setTensorReadOnly(v2_spec.conv_w, comptime gdn.common.bufSlot(m_root, "conv_w"));
                    try enc_m.setTensorReadOnly(v2_spec.a_in, comptime gdn.common.bufSlot(m_root, "a_in"));
                    try enc_m.setTensorReadOnly(v2_spec.b_in, comptime gdn.common.bufSlot(m_root, "b_in"));
                    try enc_m.setTensorReadOnly(v2_spec.a_log, comptime gdn.common.bufSlot(m_root, "a_log"));
                    try enc_m.setTensorReadOnly(v2_spec.dt_bias, comptime gdn.common.bufSlot(m_root, "dt_bias"));
                    try enc_m.setTensorReadOnly(v2_spec.q_scale, comptime gdn.common.bufSlot(m_root, "q_scale"));
                    try enc_m.setTensorReadOnly(v2_spec.k_scale, comptime gdn.common.bufSlot(m_root, "k_scale"));
                    try enc_m.setTensor(v2_spec.w, comptime gdn.common.bufSlot(m_root, "w"));
                    try enc_m.setTensor(v2_spec.u, comptime gdn.common.bufSlot(m_root, "u"));
                    try enc_m.setTensor(v2_spec.a, comptime gdn.common.bufSlot(m_root, "a"));
                    try enc_m.setTensor(v2_spec.g_cum, comptime gdn.common.bufSlot(m_root, "g_cum"));
                    try enc_m.setTensor(v2_spec.q_out, comptime gdn.common.bufSlot(m_root, "q_out"));
                    try enc_m.setTensor(v2_spec.k_out, comptime gdn.common.bufSlot(m_root, "k_out"));
                    try enc_m.setTensor(v2_spec.conv_out, comptime gdn.common.bufSlot(m_root, "conv_out"));
                    try enc_m.setValue(gdn.graphs.WyPrepParams, &m_p, comptime gdn.common.paramsSlot(m_root));
                } else {
                    const m_root = gdn.graphs.graph_gdn_wy_prep_v6_bf16.single;
                    try enc_m.setTensorReadOnly(v2_spec.qkv, comptime gdn.common.bufSlot(m_root, "qkv"));
                    try enc_m.setTensorReadOnly(v2_spec.conv_w, comptime gdn.common.bufSlot(m_root, "conv_w"));
                    try enc_m.setTensorReadOnly(v2_spec.a_in, comptime gdn.common.bufSlot(m_root, "a_in"));
                    try enc_m.setTensorReadOnly(v2_spec.b_in, comptime gdn.common.bufSlot(m_root, "b_in"));
                    try enc_m.setTensorReadOnly(v2_spec.a_log, comptime gdn.common.bufSlot(m_root, "a_log"));
                    try enc_m.setTensorReadOnly(v2_spec.dt_bias, comptime gdn.common.bufSlot(m_root, "dt_bias"));
                    try enc_m.setTensorReadOnly(v2_spec.q_scale, comptime gdn.common.bufSlot(m_root, "q_scale"));
                    try enc_m.setTensorReadOnly(v2_spec.k_scale, comptime gdn.common.bufSlot(m_root, "k_scale"));
                    try enc_m.setTensor(v2_spec.w, comptime gdn.common.bufSlot(m_root, "w"));
                    try enc_m.setTensor(v2_spec.u, comptime gdn.common.bufSlot(m_root, "u"));
                    try enc_m.setTensor(v2_spec.a, comptime gdn.common.bufSlot(m_root, "a"));
                    try enc_m.setTensor(v2_spec.g_cum, comptime gdn.common.bufSlot(m_root, "g_cum"));
                    try enc_m.setTensor(v2_spec.q_out, comptime gdn.common.bufSlot(m_root, "q_out"));
                    try enc_m.setTensor(v2_spec.k_out, comptime gdn.common.bufSlot(m_root, "k_out"));
                    try enc_m.setTensor(v2_spec.conv_out, comptime gdn.common.bufSlot(m_root, "conv_out"));
                    try enc_m.setValue(gdn.graphs.WyPrepParams, &m_p, comptime gdn.common.paramsSlot(m_root));
                }
                try enc_m.launchThreadgroups(m_v.ticket(), .{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, shape.tg);
                enc_m.end();
                _ = try cb_m.commitAndWait();
                if (pass_idx == 0) {
                    const ctrl_mis = (try assertGuardedEqualAndUntouched(w1, w2, .bfloat16, "wy_prep.control.w")) +
                        (try assertGuardedEqualAndUntouched(uo1, uo2, .bfloat16, "wy_prep.control.u"));
                    try std.testing.expectEqual(@as(usize, 0), ctrl_mis);
                } else {
                    const mut_kills = (try countNonSentinelMutantKills(w1, w2, .bfloat16)) +
                        (try countNonSentinelMutantKills(uo1, uo2, .bfloat16));
                    try std.testing.expect(mut_kills > 0);
                    // Prove mutant is strictly !ok-specific: even (ok == true) heads must still match v1 bit-for-bit!
                    const w1_s = w1.view.hostSlice(u16).?;
                    const w2_s = w2.view.hostSlice(u16).?;
                    const u1_s = uo1.view.hostSlice(u16).?;
                    const u2_s = uo2.view.hostSlice(u16).?;
                    const head_elems: usize = nc * 64 * 128;
                    var odd_kills: usize = 0;
                    for (0..hv) |h| {
                        const off = h * head_elems;
                        for (0..head_elems) |k| {
                            if ((h & 1) == 0) {
                                try std.testing.expectEqual(w1_s[off + k], w2_s[off + k]);
                                try std.testing.expectEqual(u1_s[off + k], u2_s[off + k]);
                            } else {
                                if ((w1_s[off + k] != w2_s[off + k] and w2_s[off + k] != SENTINEL_BF16_V2) or
                                    (u1_s[off + k] != u2_s[off + k] and u2_s[off + k] != SENTINEL_BF16_V2))
                                {
                                    odd_kills += 1;
                                }
                            }
                        }
                    }
                    try std.testing.expect(odd_kills > 0);
                }
            }
        }

        if (run_timing) {
            for (0..ABBA_WARMUP) |_| {
                _ = try timeWyPrepUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                _ = try timeWyPrepUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    s_v1[si] = try timeWyPrepUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v2[si] = try timeWyPrepUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v2[si + 1] = try timeWyPrepUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v1[si + 1] = try timeWyPrepUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    si += 2;
                }
            }
            const v1_us = medianUs(&s_v1);
            const v2_us = medianUs(&s_v2);
            const w: f64 = @floatFromInt(shape.count);
            row_w_v1 += v1_us * w;
            row_w_v2 += v2_us * w;
            row_w_sum += w;
            std.debug.print(
                "  [GDN-ABBA] L{d:<4} {s:<38} S={d:<5} nc={d:<3} cnt={d:<4} v1={d:>9.2}us v2={d:>9.2}us ratio={d:.3}x mis=0\n",
                .{ row.record_line, v2_id, s_len, nc, shape.count, v1_us, v2_us, v1_us / v2_us },
            );
        } else {
            std.debug.print(
                "  [GDN-0ULP] L{d:<4} {s:<38} S={d:<5} nc={d:<3} cnt={d:<4} 7-outs guard=OK mismatches=0 PASS\n",
                .{ row.record_line, v2_id, s_len, nc, shape.count },
            );
        }
    }
    try std.testing.expect(mut_done);

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [GDN-ROW] L{d} wy_prep ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

// ============================================================================
// 5. tnx_gdn_wy_state_out_fused_v6_dv8_smem (L185, L744..L747)
// ============================================================================

fn compileV1WyStateOut(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const sp = row.gdn_wy_state_out orelse return error.MissingGdnSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ v1_mpp_header, sp.v1_defines });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "q", "k", "w", "u", "a", "g_cum", "state_in", "s_out_p" };
    const out_names = [_][]const u8{ "y", "state_out" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_gdn_chunk_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "StT", .value = .{ .dtype = try parseDType(sp.st_t) } },
        .{ .name = "OutT", .value = .{ .dtype = try parseDType(sp.out_t) } },
        .{ .name = "HK", .value = .{ .int = @intCast(sp.hk) } },
        .{ .name = "HV", .value = .{ .int = @intCast(sp.hv) } },
        .{ .name = "DV_SPLIT", .value = .{ .int = @intCast(sp.dv_split) } },
        .{ .name = "SERIAL_NSG", .value = .{ .int = @intCast(sp.serial_nsg) } },
        .{ .name = "SEG_G", .value = .{ .int = @intCast(sp.seg_g) } },
        .{ .name = "S_OUT_T", .value = .{ .int = if (sp.s_out_t) 1 else 0 } },
        .{ .name = "QK_CHUNK", .value = .{ .int = @intCast(sp.qk_chunk) } },
        .{ .name = "HAS_SSM_INIT", .value = .{ .int = if (sp.has_ssm_init) 1 else 0 } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
    errdefer gen.deinit(allocator);
    try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn timeWyStateOutUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    v1_ins: []const qs.Tensor,
    v1_outs: []const qs.Tensor,
    v2_spec: gdn.wy_state_out.WyStateOutSpec,
    grid: [3]u32,
    tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc, v2_spec);
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn verifyWyStateOutRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    warn_rows: *usize,
) !void {
    const sp = row.gdn_wy_state_out orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    const st_dt = try parseDType(sp.st_t);
    const hk: usize = sp.hk;
    const hv: usize = sp.hv;

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;

    for (row.shapes) |shape| {
        const s_out: usize = shape.n_dim;
        const nc: usize = shape.k_dim;
        const s_qk: usize = nc * 64;
        const st_b: usize = if (st_dt == .float32) 4 else 2;
        const needed: usize =
            s_qk * hk * 128 * 2 * 2 + // q, k
            hv * s_qk * 128 * 2 * 2 + // w, u
            hv * s_qk * 64 * 2 + // a
            hv * s_qk * 4 + // g_cum
            hv * 128 * 128 * st_b * 3 + // state_in + 2x state_out
            s_out * hv * 128 * 2 * 2 + // 2x y
            64 * 1024 * 1024;
        var arena = try ctx.createArena(needed);
        defer arena.deinit();

        const q = try arena.allocTensor(&.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16);
        const w = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16);
        const u = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16);
        const a = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16);
        const g_cum = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32);
        const state_in_v1 = if (sp.has_ssm_init)
            try arena.allocTensor(&.{ 1, @intCast(hv), 128, 128 }, st_dt)
        else
            try arena.allocTensor(&.{1}, st_dt);
        const s_out_1d = try arena.allocTensor(&.{1}, .int32);
        s_out_1d.hostSlice(i32).?[0] = @intCast(s_out);
        const s_out_0d = try scalarView(s_out_1d);

        const y1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(s_out), @intCast(hv), 128 }, .bfloat16, false);
        const st1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, st_dt, false);
        const y2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(s_out), @intCast(hv), 128 }, .bfloat16, true);
        const st2 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, st_dt, true);

        const seed = @as(u64, row.record_line) * 5003 + nc;
        fillDeterministicBf16Scale(q.hostSlice(u16).?, seed + 1, 0.2);
        fillDeterministicBf16Scale(k.hostSlice(u16).?, seed + 2, 0.2);
        fillDeterministicBf16Scale(w.hostSlice(u16).?, seed + 3, 0.2);
        fillDeterministicBf16Scale(u.hostSlice(u16).?, seed + 4, 0.2);
        fillDeterministicBf16Scale(a.hostSlice(u16).?, seed + 5, 0.2);
        const gc_s = g_cum.hostSlice(f32).?;
        for (0..hv) |h| {
            for (0..nc) |ci| {
                const base = (h * nc + ci) * 64;
                var acc: f32 = 0.0;
                for (0..64) |t| {
                    acc -= 0.012 + 0.001 * @as(f32, @floatFromInt((h + ci + t) % 5));
                    gc_s[base + t] = acc;
                }
            }
        }
        if (st_dt == .float32) {
            fillDeterministicF32Range(state_in_v1.hostSlice(f32).?, seed + 6, -0.2, 0.2);
        } else {
            fillDeterministicBf16Scale(state_in_v1.hostSlice(u16).?, seed + 6, 0.2);
        }

        const v1_ins = [_]qs.Tensor{ q, k, w, u, a, g_cum, state_in_v1, s_out_0d };
        const v1_outs = [_]qs.Tensor{ y1.view, st1.view };
        const v2_spec: gdn.wy_state_out.WyStateOutSpec = .{
            .q = q,
            .k = k,
            .w = w,
            .u = u,
            .a = a,
            .g_cum = g_cum,
            .state_in = if (sp.has_ssm_init) state_in_v1 else null,
            .y = y2.view,
            .state_out = st2.view,
        };

        var v1 = try compileV1WyStateOut(allocator, ctx, row, &v1_ins, &v1_outs);
        defer v1.deinit(allocator);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, shape.grid, shape.tg, null);
            const res = try gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc, v2_spec);
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, res.grid);
            try std.testing.expectEqual(shape.tg, res.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const mis = (try assertGuardedEqualAndUntouched(y1, y2, .bfloat16, "wy_state_out.y")) +
            (try assertGuardedEqualAndUntouched(st1, st2, st_dt, "wy_state_out.state_out"));
        try std.testing.expectEqual(@as(usize, 0), mis);

        if (!mut_done and nc <= 20) {
            mut_done = true;
            // Real compiled GPU v2 kernel mutant: perturb d_y store by +1.0f and assert 0-ULP compare kills it.
            const mut_fn = if (st_dt != .float32)
                fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_fn
            else if (!sp.s_out_t and !sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_fn
            else if (!sp.s_out_t and sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_fn
            else if (!sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_fn
            else
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_fn;
            const mut_msl = if (st_dt != .float32)
                fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_msl
            else if (!sp.s_out_t and !sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_msl
            else if (!sp.s_out_t and sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_msl
            else if (!sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_msl
            else
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_msl;
            const mut_mm = if (st_dt != .float32)
                fusion_gen.gdn_wy_state_out_v6_dv8_bf16_tail_metal_math_mode
            else if (!sp.s_out_t and !sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_metal_math_mode
            else if (!sp.s_out_t and sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_aligned_init_metal_math_mode
            else if (!sp.has_ssm_init)
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_metal_math_mode
            else
                fusion_gen.gdn_wy_state_out_v6_dv8_f32_tail_init_metal_math_mode;
            const ctrl_pso = try ctx.pipelines.getOrCompile(ctx.dev, mut_msl, mut_fn, mut_mm);
            const mut_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                mut_fn,
                mut_msl,
                mut_mm,
                "d_y[i] = bfloat(c_av_ref[i]);",
                "d_y[i] = bfloat(c_av_ref[i] + 1.0f);",
            );
            const m_facts: qs.op_contract.Facts(gdn.wy_state_out.WyStateOutArg) = .init(.{
                .q = v2_spec.q.facts(),
                .k = v2_spec.k.facts(),
                .w = v2_spec.w.facts(),
                .u = v2_spec.u.facts(),
                .a = v2_spec.a.facts(),
                .g_cum = v2_spec.g_cum.facts(),
                .state_in = if (v2_spec.state_in) |si| si.facts() else null,
                .y = v2_spec.y.facts(),
                .state_out = v2_spec.state_out.facts(),
            });
            const m_v = try qs.op_contract.validate(&gdn.wy_state_out.WY_STATE_OUT_CONTRACT, .metal, &m_facts, {});
            const m_p: gdn.graphs.WyStateOutParams = .{ .n_chunks = m_v.dims.n_chunks, .seq_len = m_v.dims.seq_len };
            // Positive control (idx 0: unmutated PSO -> 0 mismatches) then mutant (idx 1: y kills > 0, state_out == v1).
            for ([_]qs.Pipeline{ ctrl_pso, mut_pso }, 0..) |run_pso, pass_idx| {
                @memset(y2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
                if (st_dt == .float32) {
                    @memset(st2.raw.hostSlice(u32).?, SENTINEL_F32_V2);
                } else {
                    @memset(st2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
                }
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                try enc_m.bindPipeline(m_v.ticket(), run_pso);
                if (sp.has_ssm_init) {
                    const m_root = gdn.graphs.graph_gdn_wy_state_out_v6_dv8_f32_tail_init.single;
                    try enc_m.setTensorReadOnly(v2_spec.q, comptime gdn.common.bufSlot(m_root, "q"));
                    try enc_m.setTensorReadOnly(v2_spec.k, comptime gdn.common.bufSlot(m_root, "k"));
                    try enc_m.setTensorReadOnly(v2_spec.w, comptime gdn.common.bufSlot(m_root, "w"));
                    try enc_m.setTensorReadOnly(v2_spec.u, comptime gdn.common.bufSlot(m_root, "u"));
                    try enc_m.setTensorReadOnly(v2_spec.a, comptime gdn.common.bufSlot(m_root, "a"));
                    try enc_m.setTensorReadOnly(v2_spec.g_cum, comptime gdn.common.bufSlot(m_root, "g_cum"));
                    try enc_m.setTensorReadOnly(v2_spec.state_in.?, comptime gdn.common.bufSlot(m_root, "state_in"));
                    try enc_m.setTensor(v2_spec.y, comptime gdn.common.bufSlot(m_root, "y"));
                    try enc_m.setTensor(v2_spec.state_out, comptime gdn.common.bufSlot(m_root, "state_out"));
                    try enc_m.setValue(gdn.graphs.WyStateOutParams, &m_p, comptime gdn.common.paramsSlot(m_root));
                } else {
                    const m_root = gdn.graphs.graph_gdn_wy_state_out_v6_dv8_bf16_tail.single;
                    try enc_m.setTensorReadOnly(v2_spec.q, comptime gdn.common.bufSlot(m_root, "q"));
                    try enc_m.setTensorReadOnly(v2_spec.k, comptime gdn.common.bufSlot(m_root, "k"));
                    try enc_m.setTensorReadOnly(v2_spec.w, comptime gdn.common.bufSlot(m_root, "w"));
                    try enc_m.setTensorReadOnly(v2_spec.u, comptime gdn.common.bufSlot(m_root, "u"));
                    try enc_m.setTensorReadOnly(v2_spec.a, comptime gdn.common.bufSlot(m_root, "a"));
                    try enc_m.setTensorReadOnly(v2_spec.g_cum, comptime gdn.common.bufSlot(m_root, "g_cum"));
                    try enc_m.setTensor(v2_spec.y, comptime gdn.common.bufSlot(m_root, "y"));
                    try enc_m.setTensor(v2_spec.state_out, comptime gdn.common.bufSlot(m_root, "state_out"));
                    try enc_m.setValue(gdn.graphs.WyStateOutParams, &m_p, comptime gdn.common.paramsSlot(m_root));
                }
                try enc_m.launchThreadgroups(m_v.ticket(), .{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, shape.tg);
                enc_m.end();
                _ = try cb_m.commitAndWait();
                if (pass_idx == 0) {
                    const ctrl_mis = (try assertGuardedEqualAndUntouched(y1, y2, .bfloat16, "wy_state_out.control.y")) +
                        (try assertGuardedEqualAndUntouched(st1, st2, st_dt, "wy_state_out.control.state_out"));
                    try std.testing.expectEqual(@as(usize, 0), ctrl_mis);
                } else {
                    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(st1, st2, st_dt, "wy_state_out.mutant.state_out"));
                    const mut_kills = try countNonSentinelMutantKills(y1, y2, .bfloat16);
                    try std.testing.expect(mut_kills > 0);
                }
            }
        }

        if (run_timing) {
            for (0..ABBA_WARMUP) |_| {
                _ = try timeWyStateOutUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                _ = try timeWyStateOutUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    s_v1[si] = try timeWyStateOutUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v2[si] = try timeWyStateOutUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v2[si + 1] = try timeWyStateOutUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v1[si + 1] = try timeWyStateOutUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    si += 2;
                }
            }
            const v1_us = medianUs(&s_v1);
            const v2_us = medianUs(&s_v2);
            const wt: f64 = @floatFromInt(shape.count);
            row_w_v1 += v1_us * wt;
            row_w_v2 += v2_us * wt;
            row_w_sum += wt;
            std.debug.print(
                "  [GDN-ABBA] L{d:<4} {s:<38} S={d:<5} nc={d:<3} cnt={d:<4} v1={d:>9.2}us v2={d:>9.2}us ratio={d:.3}x mis=0\n",
                .{ row.record_line, v2_id, s_out, nc, shape.count, v1_us, v2_us, v1_us / v2_us },
            );
        } else {
            std.debug.print(
                "  [GDN-0ULP] L{d:<4} {s:<38} S={d:<5} nc={d:<3} cnt={d:<4} 2-outs guard=OK mismatches=0 PASS\n",
                .{ row.record_line, v2_id, s_out, nc, shape.count },
            );
        }
    }
    try std.testing.expect(mut_done);

    // Synthetic multi-chunk (nc=20, S=1279) test for f32_tail_init so u_pref reload +
    // end-of-chunk barrier + state_in init + tail S_out all exercise together against v1.
    if (st_dt == .float32 and sp.s_out_t and sp.has_ssm_init) {
        const s_out: usize = 1279;
        const nc: usize = 20;
        const s_qk: usize = nc * 64;
        var s_arena = try ctx.createArena(128 * 1024 * 1024);
        defer s_arena.deinit();
        const q = try s_arena.allocTensor(&.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16);
        const k = try s_arena.allocTensor(&.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16);
        const w = try s_arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16);
        const u = try s_arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16);
        const a = try s_arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16);
        const g_cum = try s_arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32);
        const state_in = try s_arena.allocTensor(&.{ 1, @intCast(hv), 128, 128 }, .float32);
        const s_out_1d = try s_arena.allocTensor(&.{1}, .int32);
        s_out_1d.hostSlice(i32).?[0] = @intCast(s_out);
        const s_out_0d = try scalarView(s_out_1d);
        const y1 = try allocGuardedTensor(&s_arena, &.{ 1, @intCast(s_out), @intCast(hv), 128 }, .bfloat16, false);
        const st1 = try allocGuardedTensor(&s_arena, &.{ 1, @intCast(hv), 128, 128 }, .float32, false);
        const y2 = try allocGuardedTensor(&s_arena, &.{ 1, @intCast(s_out), @intCast(hv), 128 }, .bfloat16, true);
        const st2 = try allocGuardedTensor(&s_arena, &.{ 1, @intCast(hv), 128, 128 }, .float32, true);
        fillDeterministicBf16Scale(q.hostSlice(u16).?, 8001, 0.2);
        fillDeterministicBf16Scale(k.hostSlice(u16).?, 8002, 0.2);
        fillDeterministicBf16Scale(w.hostSlice(u16).?, 8003, 0.2);
        fillDeterministicBf16Scale(u.hostSlice(u16).?, 8004, 0.2);
        fillDeterministicBf16Scale(a.hostSlice(u16).?, 8005, 0.2);
        fillDeterministicF32Range(g_cum.hostSlice(f32).?, 8006, -1.5, -0.01);
        fillDeterministicF32Range(state_in.hostSlice(f32).?, 8007, -0.2, 0.2);
        const v1_ins = [_]qs.Tensor{ q, k, w, u, a, g_cum, state_in, s_out_0d };
        const v1_outs = [_]qs.Tensor{ y1.view, st1.view };
        var v1 = try compileV1WyStateOut(allocator, ctx, row, &v1_ins, &v1_outs);
        defer v1.deinit(allocator);
        const s_grid = row.shapes[0].grid;
        const s_tg = row.shapes[0].tg;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, s_grid, s_tg, null);
        _ = try gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q,
            .k = k,
            .w = w,
            .u = u,
            .a = a,
            .g_cum = g_cum,
            .state_in = state_in,
            .y = y2.view,
            .state_out = st2.view,
        });
        enc.end();
        _ = try cb.commitAndWait();
        const s_mis = (try assertGuardedEqualAndUntouched(y1, y2, .bfloat16, "wy_state_out.synth_init.y")) +
            (try assertGuardedEqualAndUntouched(st1, st2, .float32, "wy_state_out.synth_init.state_out"));
        try std.testing.expectEqual(@as(usize, 0), s_mis);
    }

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [GDN-ROW] L{d} wy_state_out ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

// ============================================================================
// 6. All 4 BF16 `wy_state_out` variants + `wy_prep_v6_bf16_init` (0-ULP vs v1)
// ============================================================================

fn compileV1WyStateOutDirect(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    st_dt: qs.DType,
    s_out_t: bool,
    has_ssm_init: bool,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n",
        .{v1_mpp_header},
    );
    defer allocator.free(hdr);
    const in_names = [_][]const u8{ "q", "k", "w", "u", "a", "g_cum", "state_in", "s_out_p" };
    const out_names = [_][]const u8{ "y", "state_out" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = "tnx_gdn_wy_state_out_fused_v6_dv8_smem",
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_gdn_chunk_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = try harness.servedMathModeForBaseName("tnx_gdn_wy_state_out_fused_v6_dv8_smem"),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "StT", .value = .{ .dtype = st_dt } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HK", .value = .{ .int = gdn.graphs.SUPPORTED_HK } },
        .{ .name = "HV", .value = .{ .int = gdn.graphs.SUPPORTED_HV } },
        .{ .name = "DV_SPLIT", .value = .{ .int = gdn.graphs.SUPPORTED_DV_SPLIT } },
        .{ .name = "SERIAL_NSG", .value = .{ .int = gdn.graphs.SUPPORTED_SERIAL_NSG } },
        .{ .name = "SEG_G", .value = .{ .int = gdn.graphs.SUPPORTED_SEG_G } },
        .{ .name = "S_OUT_T", .value = .{ .int = if (s_out_t) 1 else 0 } },
        .{ .name = "QK_CHUNK", .value = .{ .int = 0 } },
        .{ .name = "HAS_SSM_INIT", .value = .{ .int = if (has_ssm_init) 1 else 0 } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn verifyAllBf16WyStateOutAndPrepInit(allocator: std.mem.Allocator, ctx: *qs.Context) !void {
    const hk: usize = gdn.graphs.SUPPORTED_HK;
    const hv: usize = gdn.graphs.SUPPORTED_HV;
    const c_dim: usize = gdn.graphs.SUPPORTED_CONV_DIM;

    const Case = struct {
        seq_len: usize,
        has_init: bool,
        want_graph: []const u8,
    };
    const cases = [_]Case{
        .{ .seq_len = gdn.wy_state_out.MIN_SEQ_LEN, .has_init = false, .want_graph = "gdn_wy_state_out_v6_dv8_bf16_aligned" },
        .{ .seq_len = 128, .has_init = false, .want_graph = "gdn_wy_state_out_v6_dv8_bf16_aligned" },
        .{ .seq_len = 128, .has_init = true, .want_graph = "gdn_wy_state_out_v6_dv8_bf16_aligned_init" },
        .{ .seq_len = 127, .has_init = false, .want_graph = "gdn_wy_state_out_v6_dv8_bf16_tail" },
        .{ .seq_len = 127, .has_init = true, .want_graph = "gdn_wy_state_out_v6_dv8_bf16_tail_init" },
    };
    const grid_th: [3]u32 = .{ gdn.graphs.SUPPORTED_HV * gdn.graphs.SUPPORTED_DV_SPLIT * gdn.wy_state_out.TG_THREADS, 1, 1 };
    const tg_th: [3]u32 = .{ gdn.wy_state_out.TG_THREADS, 1, 1 };

    for (cases, 0..) |cs, ci| {
        const nc: usize = (cs.seq_len + 63) / 64;
        const s_qk: usize = nc * 64;
        const s_out_t: bool = (cs.seq_len % 64) != 0;
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const q = try arena.allocTensor(&.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16);
        const w = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16);
        const u = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16);
        const a = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16);
        const g_cum = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32);
        const state_in_v1 = if (cs.has_init)
            try arena.allocTensor(&.{ 1, @intCast(hv), 128, 128 }, .bfloat16)
        else
            try arena.allocTensor(&.{1}, .bfloat16);
        const s_out_1d = try arena.allocTensor(&.{1}, .int32);
        s_out_1d.hostSlice(i32).?[0] = @intCast(cs.seq_len);
        const s_out_0d = try scalarView(s_out_1d);

        const y1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(cs.seq_len), @intCast(hv), 128 }, .bfloat16, false);
        const st1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, .bfloat16, false);
        const y2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(cs.seq_len), @intCast(hv), 128 }, .bfloat16, true);
        const st2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, .bfloat16, true);

        const seed: u64 = 9100 + ci * 97;
        fillDeterministicBf16Scale(q.hostSlice(u16).?, seed + 1, 0.2);
        fillDeterministicBf16Scale(k.hostSlice(u16).?, seed + 2, 0.2);
        fillDeterministicBf16Scale(w.hostSlice(u16).?, seed + 3, 0.2);
        fillDeterministicBf16Scale(u.hostSlice(u16).?, seed + 4, 0.2);
        fillDeterministicBf16Scale(a.hostSlice(u16).?, seed + 5, 0.2);
        fillDeterministicF32Range(g_cum.hostSlice(f32).?, seed + 6, -1.2, -0.02);
        fillDeterministicBf16Scale(state_in_v1.hostSlice(u16).?, seed + 7, 0.2);

        const v1_ins = [_]qs.Tensor{ q, k, w, u, a, g_cum, state_in_v1, s_out_0d };
        const v1_outs = [_]qs.Tensor{ y1.view, st1.view };
        var v1 = try compileV1WyStateOutDirect(allocator, ctx, .bfloat16, s_out_t, cs.has_init, &v1_ins, &v1_outs);
        defer v1.deinit(allocator);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_th, tg_th, null);
        const res = try gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q,
            .k = k,
            .w = w,
            .u = u,
            .a = a,
            .g_cum = g_cum,
            .state_in = if (cs.has_init) state_in_v1 else null,
            .y = y2.view,
            .state_out = st2.view,
        });
        try std.testing.expectEqualStrings(cs.want_graph, res.graph_name);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "wy_state_out_bf16.y", .v1 = y1, .v2 = y2 },
            .{ .name = "wy_state_out_bf16.state_out", .v1 = st1, .v2 = st2 },
        };
        try harness.verifyAllOutputsExact(&outs, cs.want_graph);
        std.debug.print("  [GDN-BF16-WY-SO] {s:<42} S={d:<4} init={} guard=OK mis=0 PASS\n", .{ cs.want_graph, cs.seq_len, cs.has_init });
    }

    // Also verify `gdn_wy_prep_v6_bf16_init` (ALog=bf16, has_conv_init=true) 0-ULP vs verbatim v1.
    {
        const seq_len: usize = 127;
        const nc: usize = 2;
        const s_qk: usize = nc * 64;
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const qkv = try arena.allocTensor(&.{ 1, @intCast(seq_len), gdn.graphs.SUPPORTED_QKV_STRIDE }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(c_dim) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(c_dim), 4 }, .bfloat16);
        const ab = try arena.allocTensor(&.{ 1, @intCast(seq_len), gdn.graphs.SUPPORTED_AB_STRIDE }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
        const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
        q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
        k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(128.0));
        fillDeterministicBf16Scale(qkv.hostSlice(u16).?, 9301, 0.4);
        fillDeterministicBf16Scale(conv_st.hostSlice(u16).?, 9302, 0.4);
        fillDeterministicBf16Scale(conv_w.hostSlice(u16).?, 9303, 0.3);
        fillDeterministicBf16Scale(ab.hostSlice(u16).?, 9304, 0.5);
        fillDeterministicBf16Range(a_log.hostSlice(u16).?, 9305, -2.5, -0.1);
        fillDeterministicBf16Range(dt_bias.hostSlice(u16).?, 9306, -1.0, 1.0);

        const w1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, false);
        const u_out1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, false);
        const a1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16, false);
        const gc1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32, false);
        const qo1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, false);
        const ko1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, false);
        const co1 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);

        const w2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, true);
        const u_out2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 128 }, .bfloat16, true);
        const a2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64, 64 }, .bfloat16, true);
        const gc2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(nc), 64 }, .float32, true);
        const qo2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, true);
        const ko2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(s_qk), @intCast(hk), 128 }, .bfloat16, true);
        const co2 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);

        const hdr = try std.fmt.allocPrint(
            allocator,
            "{s}\n#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n",
            .{v1_mpp_header},
        );
        defer allocator.free(hdr);
        const in_names = [_][]const u8{ "qkv", "conv_state", "conv_w", "a_in", "b_in", "A_log", "dt_bias", "q_scale", "k_scale" };
        const out_names = [_][]const u8{ "w", "u", "a", "g_cum", "q_out", "k_out", "conv_out" };
        const v1_ins = [_]qs.Tensor{ qkv, conv_st, conv_w, ab, ab, a_log, dt_bias, try scalarView(q_sc), try scalarView(k_sc) };
        const v1_outs = [_]qs.Tensor{ w1.view, u_out1.view, a1.view, gc1.view, qo1.view, ko1.view, co1.view };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "InT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HK", .value = .{ .int = gdn.graphs.SUPPORTED_HK } },
            .{ .name = "HV", .value = .{ .int = gdn.graphs.SUPPORTED_HV } },
            .{ .name = "QKV_STRIDE", .value = .{ .int = gdn.graphs.SUPPORTED_QKV_STRIDE } },
            .{ .name = "QKV_OFF", .value = .{ .int = gdn.graphs.SUPPORTED_QKV_OFF } },
            .{ .name = "A_STRIDE", .value = .{ .int = gdn.graphs.SUPPORTED_AB_STRIDE } },
            .{ .name = "A_OFF", .value = .{ .int = gdn.graphs.SUPPORTED_A_OFF } },
            .{ .name = "B_STRIDE", .value = .{ .int = gdn.graphs.SUPPORTED_AB_STRIDE } },
            .{ .name = "B_OFF", .value = .{ .int = gdn.graphs.SUPPORTED_B_OFF } },
            .{ .name = "EPS_BITS", .value = .{ .int = gdn.graphs.SUPPORTED_EPS_BITS } },
            .{ .name = "QK_CHUNK", .value = .{ .int = 0 } },
            .{ .name = "HAS_CONV_INIT", .value = .{ .int = 1 } },
            .{ .name = "WY_STEP2_NAX", .value = .{ .int = 0 } },
        };
        const wp_mm = try harness.servedMathModeForKernelName("tnx_gdn_wy_prep_prework_fused_v6");
        var gen = try qs.custom_kernel.generateSource(allocator, .{
            .name = "tnx_gdn_wy_prep_prework_fused_v6",
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_gdn_chunk_src,
            .header = hdr,
            .atomic_outputs = false,
            .math_mode = wp_mm,
        }, &v1_ins, &v1_outs, &targs);
        defer gen.deinit(allocator);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = gen.fn_name_z,
            .msl_source = gen.source,
            .math_mode = wp_mm,
        });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, pso, gen.shape_infos, &v1_ins, &v1_outs, .{ gdn.graphs.SUPPORTED_HK * 256, @intCast(nc), 1 }, .{ 256, 1, 1 }, null);
        const res = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .conv_state = conv_st,
            .conv_w = conv_w,
            .a_in = ab,
            .b_in = ab,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .w = w2.view,
            .u = u_out2.view,
            .a = a2.view,
            .g_cum = gc2.view,
            .q_out = qo2.view,
            .k_out = ko2.view,
            .conv_out = co2.view,
        });
        try std.testing.expectEqualStrings("gdn_wy_prep_v6_bf16_init", res.graph_name);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "wy_prep_bf16_init.w", .v1 = w1, .v2 = w2 },
            .{ .name = "wy_prep_bf16_init.u", .v1 = u_out1, .v2 = u_out2 },
            .{ .name = "wy_prep_bf16_init.a", .v1 = a1, .v2 = a2 },
            .{ .name = "wy_prep_bf16_init.g_cum", .v1 = gc1, .v2 = gc2 },
            .{ .name = "wy_prep_bf16_init.q_out", .v1 = qo1, .v2 = qo2 },
            .{ .name = "wy_prep_bf16_init.k_out", .v1 = ko1, .v2 = ko2 },
            .{ .name = "wy_prep_bf16_init.conv_out", .v1 = co1, .v2 = co2 },
        };
        try harness.verifyAllOutputsExact(&outs, "gdn_wy_prep_v6_bf16_init");
        std.debug.print("  [GDN-BF16-WY-PREP] gdn_wy_prep_v6_bf16_init S={d} guard=OK mis=0 PASS\n", .{seq_len});
    }
}

// ============================================================================
// 7. `#13` Decode GDN Norm-Gate-Rot (`GdnNormGateRotCore`, EPI_MODE == 1)
// ============================================================================

fn compileV1NormGateRot(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const hdr = try std.fmt.allocPrint(allocator, "{s}#define EPI_MODE 1\n", .{v1_sign_lut.SIGN_LUT_HEADER});
    defer allocator.free(hdr);
    const in_names = [_][]const u8{ "y", "z_buf", "norm_w" };
    const out_names = [_][]const u8{"x_rot"};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "YT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ZT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HV", .value = .{ .int = @intCast(hv) } },
        .{ .name = "Z_OFF", .value = .{ .int = @intCast(z_off) } },
        .{ .name = "Z_STRIDE", .value = .{ .int = @intCast(z_stride) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(eps_bits) } },
    };
    // Unmapped non-served variant: read served sibling's TSV math_mode (never v2's mode).
    const ngr_mm = try harness.servedMathModeForBaseName("tnx_gdn_norm_gate_quant_prefill");
    var gen = try qs.custom_kernel.generateSource(allocator, .{
        .name = "tnx_gdn_norm_gate_rot",
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_epilogue_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = ngr_mm,
    }, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = ngr_mm,
    });
    return .{ .gen = gen, .pso = pso };
}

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

const NgrMutantCtx = struct {
    y: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    x_rot: qs.Tensor,
    hv: u32,
    m_rows: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn dispatchNgrMutant(ctx: *qs.Context, pso: qs.Pipeline, u: NgrMutantCtx) !void {
    const facts: qs.op_contract.Facts(gdn.norm_gate_rot.NormGateRotArg) = .init(.{
        .y = u.y.facts(),
        .z_buf = u.z_buf.facts(),
        .norm_w = u.norm_w.facts(),
        .x_rot = u.x_rot.facts(),
    });
    const v = try qs.op_contract.validate(&gdn.norm_gate_rot.NORM_GATE_ROT_CONTRACT, .metal, &facts, .{
        .z_off = u.z_off,
        .eps = @bitCast(u.eps_bits),
    });
    const root = gdn.graphs.graph_gdn_norm_gate_rot_bf16.single;
    const p: gdn.graphs.NormGateRotParams = .{
        .hv = u.hv,
        .z_off = u.z_off,
        .z_stride = u.z_stride,
        .eps_bits = u.eps_bits,
    };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.y, comptime gdn.common.bufSlot(root, "y"));
    try enc.setTensorReadOnly(u.z_buf, comptime gdn.common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(u.norm_w, comptime gdn.common.bufSlot(root, "norm_w"));
    try enc.setTensor(u.x_rot, comptime gdn.common.bufSlot(root, "x_rot"));
    try enc.setValue(gdn.graphs.NormGateRotParams, &p, comptime gdn.common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ u.hv / 2, u.m_rows, 1 }, .{ gdn.norm_gate_rot.TG_THREADS, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

fn timeNormGateRotUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    v1_ins: []const qs.Tensor,
    v1_outs: []const qs.Tensor,
    v2_spec: gdn.norm_gate_rot.NormGateRotSpec,
    grid_th: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, v2_spec);
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, grid_th, .{ 32, 1, 1 }, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn verifyNormGateRot(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    comptime run_timing: bool,
    speed_gate: *harness.SpeedGateTracker,
) !void {
    const Case = struct { m: u32, z_lay: gdn.norm_gate_rot.ZLayout, rank4_y: bool };
    const cases = [_]Case{
        .{ .m = gdn.norm_gate_rot.MIN_M, .z_lay = gdn.norm_gate_rot.SERVED_Z_LAYOUTS[0], .rank4_y = false },
        .{ .m = 4, .z_lay = gdn.norm_gate_rot.SERVED_Z_LAYOUTS[0], .rank4_y = false },
        .{ .m = 8, .z_lay = gdn.norm_gate_rot.SERVED_Z_LAYOUTS[0], .rank4_y = false },
        .{ .m = gdn.norm_gate_rot.MAX_M, .z_lay = gdn.norm_gate_rot.SERVED_Z_LAYOUTS[0], .rank4_y = false },
        .{ .m = gdn.norm_gate_rot.MAX_M, .z_lay = gdn.norm_gate_rot.SERVED_Z_LAYOUTS[1], .rank4_y = true },
    };
    const eps_f32: f32 = @bitCast(gdn.graphs.SUPPORTED_EPS_BITS);

    for (cases, 0..) |cs, ci| {
        const m: usize = cs.m;
        const hv: usize = gdn.norm_gate_rot.SUPPORTED_HV;
        const row_dim: usize = gdn.norm_gate_rot.SUPPORTED_ROW_DIM;
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const y_raw = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), 128 }, .bfloat16);
        var y_v1 = try qs.Tensor.initContiguous(y_raw.mtlBuf(), y_raw.byteOffset(), y_raw.hostPtr(), &.{ 1, @intCast(m), @intCast(hv), 128 }, .bfloat16);
        y_v1.owner = y_raw.owner;
        const y_v2 = if (cs.rank4_y) y_v1 else y_raw;
        const z_buf = try arena.allocTensor(&.{ @intCast(m), @intCast(cs.z_lay.z_stride) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const x1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(row_dim) }, .bfloat16, false);
        const x2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(row_dim) }, .bfloat16, true);

        const seed: u64 = 9500 + ci * 131;
        fillDeterministicBf16Scale(y_raw.hostSlice(u16).?, seed + 1, 1.5);
        fillDeterministicBf16Scale(z_buf.hostSlice(u16).?, seed + 2, 2.0);
        fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, seed + 3, 1.2);

        const v1_ins = [_]qs.Tensor{ y_v1, z_buf, norm_w };
        const v1_outs = [_]qs.Tensor{x1.view};
        var v1 = try compileV1NormGateRot(allocator, ctx, gdn.norm_gate_rot.SUPPORTED_HV, cs.z_lay.z_off, cs.z_lay.z_stride, gdn.graphs.SUPPORTED_EPS_BITS, &v1_ins, &v1_outs);
        defer v1.deinit(allocator);
        const grid_th: [3]u32 = .{ (gdn.norm_gate_rot.SUPPORTED_HV / 2) * 32, cs.m, 1 };
        const v2_spec: gdn.norm_gate_rot.NormGateRotSpec = .{
            .y_in = y_v2,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .x_rot_out = x2.view,
            .z_off = cs.z_lay.z_off,
            .eps = eps_f32,
        };

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid_th, .{ 32, 1, 1 }, null);
            const res = try gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, v2_spec);
            try std.testing.expectEqualStrings("gdn_norm_gate_rot_bf16", res.graph_name);
            try std.testing.expectEqual([3]u32{ gdn.norm_gate_rot.SUPPORTED_HV / 2, cs.m, 1 }, res.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const outs = [_]harness.OutputPair{.{ .name = "norm_gate_rot.x_rot", .v1 = x1, .v2 = x2 }};
        try harness.verifyAllOutputsExact(&outs, "gdn_norm_gate_rot_bf16");

        // Independent CPU f64 oracle + GPU mutant + timing on the representative M=4 HV=32 standalone shape.
        if (ci == 1) {
            const y_s = y_raw.hostSlice(u16).?;
            const z_s = z_buf.hostSlice(u16).?;
            const nw_s = norm_w.hostSlice(u16).?;
            const got_s = x2.view.hostSlice(u16).?;
            var max_rel: f64 = 0.0;
            for (0..m) |mi| {
                for (0..(hv / 2)) |blk_i| {
                    var vec256: [256]f64 = undefined;
                    for (0..2) |half| {
                        const h = blk_i * 2 + half;
                        var sum_sq: f64 = 0.0;
                        for (0..128) |d| {
                            const yv: f64 = @floatCast(bf16BitsToF32(y_s[(mi * hv + h) * 128 + d]));
                            sum_sq += yv * yv;
                        }
                        const inv_rms = 1.0 / @sqrt(sum_sq / 128.0 + @as(f64, eps_f32));
                        for (0..128) |d| {
                            const yv: f64 = @floatCast(bf16BitsToF32(y_s[(mi * hv + h) * 128 + d]));
                            const nwv: f64 = @floatCast(bf16BitsToF32(nw_s[d]));
                            const zv: f64 = @floatCast(bf16BitsToF32(z_s[mi * cs.z_lay.z_stride + cs.z_lay.z_off + h * 128 + d]));
                            const g_sig = 1.0 / (1.0 + @exp(-zv));
                            const k_idx: u64 = @intCast(blk_i * 256 + half * 128 + d);
                            const sgn: f64 = if (v1_sign_lut.splitmixSignBit(k_idx) == 0) 1.0 else -1.0;
                            vec256[half * 128 + d] = (yv * inv_rms * nwv * g_sig) * sgn;
                        }
                    }
                    fwht256F64(&vec256);
                    for (0..256) |kk| {
                        const want = vec256[kk];
                        const got: f64 = @floatCast(bf16BitsToF32(got_s[mi * row_dim + blk_i * 256 + kk]));
                        const err = @abs(got - want);
                        const bound = 4.0 * bf16Ulp(@max(@abs(want), @abs(got))) + 0.03;
                        if (err > bound) return error.OracleBoundExceeded;
                        max_rel = @max(max_rel, err / bound);
                    }
                }
            }
            const mut_cases = [_]harness.MutantExpectation{
                .{
                    .patch = .{
                        .name = "ngr_flip_sigmoid_sign",
                        .site_class = .sign_or_scale,
                        .needle = "const float g = 1.0f / (1.0f + metal::exp(-float(zv)));",
                        .replacement = "const float g = 1.0f / (1.0f + metal::exp(float(zv)));",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    .min_total_kills = 1,
                },
            };
            try harness.runGpuMutantSuite(
                NgrMutantCtx,
                allocator,
                ctx,
                "gdn_norm_gate_rot_bf16",
                fusion_gen.gdn_norm_gate_rot_bf16_metal_fn,
                fusion_gen.gdn_norm_gate_rot_bf16_metal_msl,
                fusion_gen.gdn_norm_gate_rot_bf16_metal_math_mode,
                &outs,
                &mut_cases,
                .{
                    .y = y_v2,
                    .z_buf = z_buf,
                    .norm_w = norm_w,
                    .x_rot = x2.view,
                    .hv = gdn.norm_gate_rot.SUPPORTED_HV,
                    .m_rows = cs.m,
                    .z_off = cs.z_lay.z_off,
                    .z_stride = cs.z_lay.z_stride,
                    .eps_bits = gdn.graphs.SUPPORTED_EPS_BITS,
                },
                dispatchNgrMutant,
            );
            std.debug.print("  [GDN-NGR-ORACLE+MUT] M={d} HV={d} f64_max_rel={d:.3} gpu_mutant=KILLED PASS\n", .{ cs.m, gdn.norm_gate_rot.SUPPORTED_HV, max_rel });

            if (run_timing) {
                var warm_us: f64 = 0.0;
                while (warm_us < 60_000.0) {
                    warm_us += try timeNormGateRotUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, grid_th);
                    warm_us += try timeNormGateRotUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, grid_th);
                }
                var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                var si: usize = 0;
                for (0..ABBA_ROUNDS) |_| {
                    for (0..ABBA_ITERS_PER_ROUND) |_| {
                        s_v1[si] = try timeNormGateRotUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, grid_th);
                        s_v2[si] = try timeNormGateRotUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, grid_th);
                        s_v2[si + 1] = try timeNormGateRotUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, grid_th);
                        s_v1[si + 1] = try timeNormGateRotUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, grid_th);
                        si += 2;
                    }
                }
                _ = speed_gate.recordRow(0, "tnx_gdn_norm_gate_rot", "gdn_norm_gate_rot_bf16", medianUs(&s_v1), medianUs(&s_v2), 1.0);
            }
        }
        std.debug.print("  [GDN-NGR-0ULP] M={d:<4} HV={d:<2} z_off={d:<4} z_str={d:<5} guard=OK mis=0 PASS\n", .{ cs.m, gdn.norm_gate_rot.SUPPORTED_HV, cs.z_lay.z_off, cs.z_lay.z_stride });
    }
}

// ============================================================================
// 8. `#12` Single-Dispatch Linear GDN Decode (`GdnDecode1DispCore`, L93 TL=1 & L203 TL=8)
// ============================================================================

fn compileV1Decode1Disp(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    st_dt: qs.DType,
    tl: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    expected_pipeline: ?[]const u8,
) !V1Compiled {
    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 1\n",
        .{v1_sign_lut.SIGN_LUT_HEADER},
    );
    defer allocator.free(hdr);
    const in_names = [_][]const u8{
        "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w",
    };
    const out_names = [_][]const u8{ "x_rot", "conv_out", "state_out" };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "StT", .value = .{ .dtype = st_dt } },
        .{ .name = "GT", .value = .{ .dtype = .float32 } },
        .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HK", .value = .{ .int = gdn.graphs.SUPPORTED_HK } },
        .{ .name = "HV", .value = .{ .int = gdn.graphs.SUPPORTED_HV } },
        .{ .name = "DK", .value = .{ .int = gdn.graphs.SUPPORTED_DK } },
        .{ .name = "DV", .value = .{ .int = gdn.graphs.SUPPORTED_DV } },
        .{ .name = "C", .value = .{ .int = gdn.graphs.SUPPORTED_CONV_DIM } },
        .{ .name = "TL", .value = .{ .int = @intCast(tl) } },
        .{ .name = "QS", .value = .{ .int = @intCast(qs_stride) } },
        .{ .name = "LINEAR", .value = .{ .int = 1 } },
        .{ .name = "Z_OFF", .value = .{ .int = @intCast(z_off) } },
        .{ .name = "Z_STRIDE", .value = .{ .int = @intCast(z_stride) } },
        .{ .name = "EPS_BITS", .value = .{ .int = @intCast(eps_bits) } },
        .{ .name = "ABS", .value = .{ .int = @intCast(ab_stride) } },
        .{ .name = "AOFF", .value = .{ .int = @intCast(a_off) } },
        .{ .name = "BOFF", .value = .{ .int = @intCast(b_off) } },
    };
    const d1d_mm = try harness.servedMathModeForKernelName("tnx_gdn_decode_1disp_strided");
    var gen = try qs.custom_kernel.generateSource(allocator, .{
        .name = "tnx_gdn_decode_1disp_strided",
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_epilogue_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = d1d_mm,
    }, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    if (expected_pipeline) |pipe| {
        try assertPipelineMatches(pipe, gen.fn_name_z);
    }
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = d1d_mm,
    });
    return .{ .gen = gen, .pso = pso };
}

const Decode1DispMutantCtx = struct {
    spec: gdn.decode_1disp.Decode1DispSpec,
};

fn dispatchDecode1DispMutant(ctx: *qs.Context, pso: qs.Pipeline, u: Decode1DispMutantCtx) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try gdn.encodeDecode1DispStridedWithPso(&enc, pso, u.spec);
    enc.end();
    _ = try cb.commitAndWait();
}

fn timeDecode1DispUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    v1_ins: []const qs.Tensor,
    v1_outs: []const qs.Tensor,
    v2_spec: gdn.decode_1disp.Decode1DispSpec,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, v2_spec);
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, .{ 32, 512, 1 }, .{ 32, 32, 1 }, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn verifyDecode1DispCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    st_dt: qs.DType,
    alog_dt: qs.DType,
    tl: u32,
    qs_stride: u32,
    ab_stride: u32,
    a_off: u32,
    b_off: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    expected_pipeline: ?[]const u8,
    want_graph: []const u8,
    run_oracle_and_mutant: bool,
    comptime run_timing: bool,
    row_line: u32,
    row_weight: f64,
    speed_gate: *harness.SpeedGateTracker,
) !void {
    const hk: usize = gdn.graphs.SUPPORTED_HK;
    const hv: usize = gdn.graphs.SUPPORTED_HV;
    const c_dim: usize = gdn.graphs.SUPPORTED_CONV_DIM;
    const tl_u: usize = tl;
    const eps_f32: f32 = @bitCast(eps_bits);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkv = try arena.allocTensor(&.{ 1, @intCast(tl_u), @intCast(qs_stride) }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ 1, @intCast(tl_u), @intCast(ab_stride) }, .bfloat16);
    const b_in = if (a_off == b_off) try arena.allocTensor(&.{ 1, @intCast(tl_u), @intCast(ab_stride) }, .bfloat16) else a_in;
    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(c_dim) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(hv), 128, 128 }, st_dt);
    const conv_w = try arena.allocTensor(&.{ @intCast(c_dim), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(hv)}, alog_dt);
    const dt_bias = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const parents = try arena.allocTensor(&.{1}, .int32);
    parents.hostSlice(i32).?[0] = 0;
    const z_buf = if (z_stride == qs_stride and z_off == gdn.graphs.SUPPORTED_Z_OFF) qkv else try arena.allocTensor(&.{ 1, @intCast(tl_u), @intCast(z_stride) }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);

    const xr1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(tl_u), @intCast(hv * 128) }, .bfloat16, false);
    const co1 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);
    const so1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, st_dt, false);

    const xr2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(tl_u), @intCast(hv * 128) }, .bfloat16, true);
    const co2 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);
    const so2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, st_dt, true);

    const seed: u64 = 9800 + tl_u * 61 + qs_stride;
    fillDeterministicBf16Scale(qkv.hostSlice(u16).?, seed + 1, 0.35);
    fillDeterministicBf16Scale(a_in.hostSlice(u16).?, seed + 2, 0.8);
    if (a_off == b_off) fillDeterministicBf16Scale(b_in.hostSlice(u16).?, seed + 3, 0.8);
    fillDeterministicBf16Scale(conv_st.hostSlice(u16).?, seed + 4, 0.35);
    if (st_dt == .float32) {
        fillDeterministicF32Range(state_in.hostSlice(f32).?, seed + 5, -0.25, 0.25);
    } else {
        fillDeterministicBf16Scale(state_in.hostSlice(u16).?, seed + 5, 0.25);
    }
    fillDeterministicBf16Scale(conv_w.hostSlice(u16).?, seed + 6, 0.3);
    if (alog_dt == .float32) {
        fillDeterministicF32Range(a_log.hostSlice(f32).?, seed + 7, -2.5, -0.2);
    } else {
        fillDeterministicBf16Range(a_log.hostSlice(u16).?, seed + 7, -2.5, -0.2);
    }
    fillDeterministicBf16Range(dt_bias.hostSlice(u16).?, seed + 8, -1.0, 1.0);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(128.0));
    if (z_stride != qs_stride or z_off != gdn.graphs.SUPPORTED_Z_OFF) {
        fillDeterministicBf16Scale(z_buf.hostSlice(u16).?, seed + 9, 1.5);
    }
    fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, seed + 10, 1.0);

    const v1_ins = [_]qs.Tensor{ qkv, a_in, b_in, conv_st, state_in, conv_w, a_log, dt_bias, try scalarView(q_sc), try scalarView(k_sc), parents, z_buf, norm_w };
    const v1_outs = [_]qs.Tensor{ xr1.view, co1.view, so1.view };
    const v2_spec: gdn.decode_1disp.Decode1DispSpec = .{
        .qkv = qkv,
        .a_in = a_in,
        .b_in = b_in,
        .conv_state = conv_st,
        .state_in = state_in,
        .conv_w = conv_w,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_sc,
        .k_scale = k_sc,
        .z_buf = z_buf,
        .norm_w = norm_w,
        .x_rot = xr2.view,
        .conv_out = co2.view,
        .state_out = so2.view,
        .a_off = a_off,
        .b_off = b_off,
        .z_off = z_off,
        .eps = eps_f32,
    };

    var v1 = try compileV1Decode1Disp(allocator, ctx, st_dt, tl, qs_stride, ab_stride, a_off, b_off, z_off, z_stride, eps_bits, &v1_ins, &v1_outs, expected_pipeline);
    defer v1.deinit(allocator);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 32, 512, 1 }, .{ 32, 32, 1 }, null);
        const res = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, v2_spec);
        try std.testing.expectEqualStrings(want_graph, res.graph_name);
        try std.testing.expectEqual([3]u32{ 1, 16, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 32, 1 }, res.tg);
        try std.testing.expectEqual(try gdn.decode_1disp.smemBytesForTl(tl), res.metrics.static_tg_memory_bytes);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const outs = [_]harness.OutputPair{
        .{ .name = "decode_1disp.x_rot", .v1 = xr1, .v2 = xr2 },
        .{ .name = "decode_1disp.conv_out", .v1 = co1, .v2 = co2 },
        .{ .name = "decode_1disp.state_out", .v1 = so1, .v2 = so2 },
    };
    try harness.verifyAllOutputsExact(&outs, want_graph);

    if (run_oracle_and_mutant) {
        // Independent CPU f64 oracle checking conv_out (exact), state_out, and x_rot for head pair 0 (h=0,1).
        const qkv_s = qkv.hostSlice(u16).?;
        const cs_s = conv_st.hostSlice(u16).?;
        const cw_s = conv_w.hostSlice(u16).?;
        const co_got = co2.view.hostSlice(u16).?;
        for (0..3) |r| {
            const sr = r + tl_u;
            for (0..c_dim) |ch| {
                const want_bits = if (sr < 3) cs_s[sr * c_dim + ch] else qkv_s[(sr - 3) * qs_stride + ch];
                try std.testing.expectEqual(want_bits, co_got[r * c_dim + ch]);
            }
        }
        const a_s = a_in.hostSlice(u16).?;
        const b_s = b_in.hostSlice(u16).?;
        const dtb_s = dt_bias.hostSlice(u16).?;
        const al_s = a_log.hostSlice(u16).?;
        const z_s = z_buf.hostSlice(u16).?;
        const nw_s = norm_w.hostSlice(u16).?;
        const st_in_s = state_in.hostSlice(u16).?;
        const st_got_s = so2.view.hostSlice(u16).?;
        const xr_got_s = xr2.view.hostSlice(u16).?;
        const qs_f: f64 = @floatCast(bf16BitsToF32(q_sc.hostSlice(u16).?[0]));
        const ks_f: f64 = @floatCast(bf16BitsToF32(k_sc.hostSlice(u16).?[0]));

        const st_f64 = try allocator.alloc(f64, 2 * 128 * 128);
        defer allocator.free(st_f64);
        for (0..2 * 128 * 128) |idx| st_f64[idx] = @floatCast(bf16BitsToF32(st_in_s[idx]));

        for (0..tl_u) |t| {
            var q_vec: [128]f64 = undefined;
            var k_vec: [128]f64 = undefined;
            var v_vec: [256]f64 = undefined;
            for ([_]struct { cb: usize, len: usize, dst: []f64, norm_scale: ?f64 }{
                .{ .cb = 0, .len = 128, .dst = &q_vec, .norm_scale = qs_f },
                .{ .cb = hk * 128, .len = 128, .dst = &k_vec, .norm_scale = ks_f },
                .{ .cb = 2 * hk * 128, .len = 128, .dst = v_vec[0..128], .norm_scale = null },
                .{ .cb = 2 * hk * 128 + 128, .len = 128, .dst = v_vec[128..256], .norm_scale = null },
            }) |seg| {
                var sumsq: f64 = 0.0;
                for (0..seg.len) |d| {
                    const ch = seg.cb + d;
                    var acc: f64 = 0.0;
                    for (0..4) |tap| {
                        const w_row = t + tap;
                        const xv: f64 = @floatCast(bf16BitsToF32(if (w_row < 3) cs_s[w_row * c_dim + ch] else qkv_s[(w_row - 3) * qs_stride + ch]));
                        const wv: f64 = @floatCast(bf16BitsToF32(cw_s[ch * 4 + tap]));
                        acc += xv * wv;
                    }
                    const act = acc / (1.0 + @exp(-acc));
                    seg.dst[d] = act;
                    sumsq += act * act;
                }
                if (seg.norm_scale) |sc| {
                    const inv = 1.0 / @sqrt(sumsq / 128.0 + 1e-6);
                    for (seg.dst) |*elem| elem.* = elem.* * inv * sc;
                }
            }
            var y_pair: [256]f64 = undefined;
            for (0..2) |h| {
                const av: f64 = @floatCast(bf16BitsToF32(a_s[t * ab_stride + a_off + h]));
                const bv: f64 = @floatCast(bf16BitsToF32(b_s[t * ab_stride + b_off + h]));
                const ea = @exp(@as(f64, @floatCast(bf16BitsToF32(al_s[h]))));
                const beta = 1.0 / (1.0 + @exp(-bv));
                const apd = av + @as(f64, @floatCast(bf16BitsToF32(dtb_s[h])));
                const sp = if (apd > 20.0) apd else std.math.log1p(@exp(apd));
                const g = @exp(-(ea * sp));
                for (0..128) |dv| {
                    var kv_mem: f64 = 0.0;
                    const row_off = (h * 128 + dv) * 128;
                    for (0..128) |dk| {
                        st_f64[row_off + dk] *= g;
                        kv_mem += st_f64[row_off + dk] * k_vec[dk];
                    }
                    const delta = (v_vec[h * 128 + dv] - kv_mem) * beta;
                    var out: f64 = 0.0;
                    for (0..128) |dk| {
                        st_f64[row_off + dk] += k_vec[dk] * delta;
                        out += st_f64[row_off + dk] * q_vec[dk];
                    }
                    y_pair[h * 128 + dv] = out;
                }
            }
            var rot_vec: [256]f64 = undefined;
            for (0..2) |h| {
                var ssq: f64 = 0.0;
                for (0..128) |d| ssq += y_pair[h * 128 + d] * y_pair[h * 128 + d];
                const inv_rms = 1.0 / @sqrt(ssq / 128.0 + @as(f64, eps_f32));
                for (0..128) |d| {
                    const nwv: f64 = @floatCast(bf16BitsToF32(nw_s[d]));
                    const zv: f64 = @floatCast(bf16BitsToF32(z_s[t * z_stride + z_off + h * 128 + d]));
                    const g_sig = 1.0 / (1.0 + @exp(-zv));
                    const sgn: f64 = if (v1_sign_lut.splitmixSignBit(@intCast(h * 128 + d)) == 0) 1.0 else -1.0;
                    rot_vec[h * 128 + d] = y_pair[h * 128 + d] * inv_rms * nwv * g_sig * sgn;
                }
            }
            fwht256F64(&rot_vec);
            for (0..256) |kk| {
                const want = rot_vec[kk];
                const got: f64 = @floatCast(bf16BitsToF32(xr_got_s[t * hv * 128 + kk]));
                const bound = 8.0 * bf16Ulp(@max(@abs(want), @abs(got))) + 0.08;
                if (@abs(got - want) > bound) return error.OracleBoundExceeded;
            }
        }
        for (0..2 * 128 * 128) |idx| {
            const want = st_f64[idx];
            const got: f64 = @floatCast(bf16BitsToF32(st_got_s[idx]));
            const bound = 8.0 * bf16Ulp(@max(@abs(want), @abs(got))) + 0.05;
            if (@abs(got - want) > bound) return error.OracleBoundExceeded;
        }

        // Core-math GPU mutant via shared harness (kills x_rot AND state_out, leaves conv_out untouched).
        const mut_cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "d1d_perturb_delta_beta",
                    .site_class = .sign_or_scale,
                    .needle = "const float delta = (vt_r - kv_mem) * beta;",
                    .replacement = "const float delta = (vt_r - kv_mem) * (beta + 0.5f);",
                },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 1 },
                    .{ .output_idx = 2, .min_kills = 1 },
                },
                .min_total_kills = 2,
                .unchanged_outputs = &.{1},
            },
        };
        const bundle = try gdn.decode_1disp.bundleForTl(tl);
        try harness.runGpuMutantSuite(
            Decode1DispMutantCtx,
            allocator,
            ctx,
            want_graph,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &outs,
            &mut_cases,
            .{ .spec = v2_spec },
            dispatchDecode1DispMutant,
        );
        std.debug.print("  [GDN-1DISP-ORACLE+MUT] {s} T={d} f64_oracle=OK gpu_mutant=KILLED PASS\n", .{ want_graph, tl });
    }

    if (run_timing and row_line > 0) {
        var warm_us: f64 = 0.0;
        while (warm_us < 60_000.0) {
            warm_us += try timeDecode1DispUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec);
            warm_us += try timeDecode1DispUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec);
        }
        var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
        var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
        var si: usize = 0;
        for (0..ABBA_ROUNDS) |_| {
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                s_v1[si] = try timeDecode1DispUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec);
                s_v2[si] = try timeDecode1DispUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec);
                s_v2[si + 1] = try timeDecode1DispUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec);
                s_v1[si + 1] = try timeDecode1DispUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec);
                si += 2;
            }
        }
        _ = speed_gate.recordRow(row_line, "tnx_gdn_decode_1disp_strided", want_graph, medianUs(&s_v1), medianUs(&s_v2), row_weight);
    } else {
        std.debug.print("  [GDN-1DISP-0ULP] {s:<38} T={d:<2} QS={d:<5} ZOFF={d:<4} guard=OK mis=0 PASS\n", .{ want_graph, tl, qs_stride, z_off });
    }
}

/// Focused `decode_1disp_strided` (`L93` TL=1, `L203` TL=8) parity + f64 oracles + 2 GPU mutants + optional A/B/B/A.
pub fn runDecode1DispOnlyVerification(comptime run_timing: bool, external_speed_gate: ?*harness.SpeedGateTracker) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var local_gate: harness.SpeedGateTracker = .{};
    const gate = external_speed_gate orelse &local_gate;
    var rows_checked: usize = 0;
    for (table.ROWS) |row| {
        if (row.family != .gdn_decode_1disp_strided) continue;
        const sp = row.gdn_decode_1disp_strided orelse return error.MissingGdnSpec;
        const v2_id = row.v2_graph orelse return error.MissingV2Graph;
        const wt: f64 = @floatFromInt(row.p01_cnt + row.short_cnt);
        try verifyDecode1DispCase(
            allocator,
            &ctx,
            try parseDType(sp.st_t),
            .bfloat16,
            sp.tl,
            sp.qs_stride,
            sp.ab_stride,
            sp.a_off,
            sp.b_off,
            sp.z_off,
            sp.z_stride,
            sp.eps_bits,
            row.pipeline,
            v2_id,
            true,
            run_timing,
            row.record_line,
            wt,
            gate,
        );
        rows_checked += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), rows_checked);

    // Non-joined layout edge cases (standalone qkv + joined ab + standalone z) for BOTH served TL values.
    const qs_standalone = gdn.decode_1disp.SERVED_QS_STRIDES[0];
    const ab_joined = gdn.decode_1disp.SERVED_AB_LAYOUTS[1];
    const z_standalone = gdn.decode_1disp.SERVED_Z_LAYOUTS[0];
    inline for (gdn.decode_1disp.SERVED_TLS) |tl| {
        const gname = if (tl == 1) "gdn_decode_1disp_strided_tl1_bf16" else "gdn_decode_1disp_strided_tl8_bf16";
        try verifyDecode1DispCase(
            allocator,
            &ctx,
            .bfloat16,
            .bfloat16,
            tl,
            qs_standalone,
            ab_joined.ab_stride,
            ab_joined.a_off,
            ab_joined.b_off,
            z_standalone.z_off,
            z_standalone.z_stride,
            gdn.graphs.SUPPORTED_EPS_BITS,
            null,
            gname,
            false,
            false,
            0,
            0.0,
            gate,
        );
    }

    if (run_timing and external_speed_gate == null) {
        try local_gate.finish(2, "GDN-DECODE-1DISP");
    }

    // Signed-zero edge case: all-zero conv taps & state with negative conv weights.
    // v1 accumulates `acc = 0.0f; acc += tap * w` -> +0.0 (0x0000); bare `acc = tap * w`
    // would produce -0.0 (0x8000). Assert exact v1 == v2 bit parity on all 3 outputs.
    try verifyDecode1DispZeroTapNegWeightEdge(allocator, &ctx);
}

fn verifyDecode1DispZeroTapNegWeightEdge(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
) !void {
    const hv: usize = gdn.graphs.SUPPORTED_HV;
    const c_dim: usize = gdn.graphs.SUPPORTED_CONV_DIM;
    const tl: u32 = 1;
    const qs_stride: u32 = gdn.decode_1disp.SERVED_QS_STRIDES[1]; // 12288 joined
    const ab_stride: u32 = gdn.decode_1disp.SERVED_AB_LAYOUTS[1].ab_stride;
    const a_off: u32 = gdn.decode_1disp.SERVED_AB_LAYOUTS[1].a_off;
    const b_off: u32 = gdn.decode_1disp.SERVED_AB_LAYOUTS[1].b_off;
    const z_off: u32 = gdn.decode_1disp.SERVED_Z_LAYOUTS[1].z_off;
    const z_stride: u32 = gdn.decode_1disp.SERVED_Z_LAYOUTS[1].z_stride;
    const eps_bits: u32 = gdn.graphs.SUPPORTED_EPS_BITS;
    const eps_f32: f32 = @bitCast(eps_bits);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkv = try arena.allocTensor(&.{ 1, 1, @intCast(qs_stride) }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ 1, 1, @intCast(ab_stride) }, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(c_dim) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(hv), 128, 128 }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(c_dim), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(hv)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const parents = try arena.allocTensor(&.{1}, .int32);
    parents.hostSlice(i32).?[0] = 0;
    const norm_w = try arena.allocTensor(&.{128}, .bfloat16);

    const xr1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv * 128) }, .bfloat16, false);
    const co1 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);
    const so1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, .bfloat16, false);
    const xr2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv * 128) }, .bfloat16, true);
    const co2 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);
    const so2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(hv), 128, 128 }, .bfloat16, true);

    @memset(qkv.hostSlice(u16).?, 0x0000); // +0.0 taps
    @memset(conv_st.hostSlice(u16).?, 0x0000); // +0.0 history taps
    @memset(state_in.hostSlice(u16).?, 0x0000); // +0.0 recurrent state
    @memset(conv_w.hostSlice(u16).?, f32ToBf16Bits(-0.25)); // all negative conv weights
    fillDeterministicBf16Scale(a_in.hostSlice(u16).?, 7701, 0.8);
    fillDeterministicBf16Range(a_log.hostSlice(u16).?, 7702, -2.5, -0.2);
    fillDeterministicBf16Range(dt_bias.hostSlice(u16).?, 7703, -1.0, 1.0);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(128.0));
    fillDeterministicBf16Scale(norm_w.hostSlice(u16).?, 7704, 1.0);

    const v1_ins = [_]qs.Tensor{ qkv, a_in, a_in, conv_st, state_in, conv_w, a_log, dt_bias, try scalarView(q_sc), try scalarView(k_sc), parents, qkv, norm_w };
    const v1_outs = [_]qs.Tensor{ xr1.view, co1.view, so1.view };
    var v1 = try compileV1Decode1Disp(allocator, ctx, .bfloat16, tl, qs_stride, ab_stride, a_off, b_off, z_off, z_stride, eps_bits, &v1_ins, &v1_outs, null);
    defer v1.deinit(allocator);

    const v2_spec: gdn.decode_1disp.Decode1DispSpec = .{
        .qkv = qkv,
        .a_in = a_in,
        .b_in = a_in,
        .conv_state = conv_st,
        .state_in = state_in,
        .conv_w = conv_w,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_sc,
        .k_scale = k_sc,
        .z_buf = qkv,
        .norm_w = norm_w,
        .x_rot = xr2.view,
        .conv_out = co2.view,
        .state_out = so2.view,
        .a_off = a_off,
        .b_off = b_off,
        .z_off = z_off,
        .eps = eps_f32,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, .{ 32, 512, 1 }, .{ 32, 32, 1 }, null);
        _ = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, v2_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const outs = [_]harness.OutputPair{
        .{ .name = "x_rot", .v1 = xr1, .v2 = xr2 },
        .{ .name = "conv_out", .v1 = co1, .v2 = co2 },
        .{ .name = "state_out", .v1 = so1, .v2 = so2 },
    };
    try harness.verifyAllOutputsExact(&outs, "gdn_decode_1disp_zero_tap_neg_weight");
    std.debug.print("  [GDN-1DISP-SIGNED-ZERO] TL=1 zero taps + negative conv_w (v1==v2 0-ULP incl. +0.0 sign bit) PASS\n", .{});
}

pub fn runGdnPerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const mode_label: []const u8 = if (run_timing) "0-ULP + Paired A/B/B/A" else "0-ULP Parity + Oracle + Mutants Only";
    std.debug.print("\n=== TurboNAX GDN Served-Dispatch + BF16 State + #12/#13 Verification ({s}) ===\n", .{mode_label});

    var gdn_rows_checked: usize = 0;
    var failed_rows: usize = 0;
    var warn_rows: usize = 0;
    var tot_w_v1: f64 = 0.0;
    var tot_w_v2: f64 = 0.0;
    var tot_w_sum: f64 = 0.0;
    var new_speed_gate: harness.SpeedGateTracker = .{};
    for (table.ROWS) |row| {
        if (row.v2_graph == null) continue;
        switch (row.family) {
            .gdn_decode_replay => {
                try verifyDecodeReplayRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows, &tot_w_v1, &tot_w_v2, &tot_w_sum);
                gdn_rows_checked += 1;
            },
            .gdn_decode_1disp_strided => {
                const sp = row.gdn_decode_1disp_strided orelse return error.MissingGdnSpec;
                const v2_id = row.v2_graph orelse return error.MissingV2Graph;
                const wt: f64 = @floatFromInt(row.p01_cnt + row.short_cnt);
                try verifyDecode1DispCase(
                    allocator,
                    &ctx,
                    try parseDType(sp.st_t),
                    .bfloat16,
                    sp.tl,
                    sp.qs_stride,
                    sp.ab_stride,
                    sp.a_off,
                    sp.b_off,
                    sp.z_off,
                    sp.z_stride,
                    sp.eps_bits,
                    row.pipeline,
                    v2_id,
                    true,
                    run_timing,
                    row.record_line,
                    wt,
                    &new_speed_gate,
                );
                gdn_rows_checked += 1;
            },
            .gdn_rot_and_ab => {
                try verifyRotAndAbRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows);
                gdn_rows_checked += 1;
            },
            .gdn_norm_gate_quant => {
                try verifyNormGateQuantRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows);
                gdn_rows_checked += 1;
            },
            .gdn_wy_prep_v6 => {
                try verifyWyPrepRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows);
                gdn_rows_checked += 1;
            },
            .gdn_wy_state_out_v6_dv8 => {
                try verifyWyStateOutRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows);
                gdn_rows_checked += 1;
            },
            else => {},
        }
    }
    // Non-joined layout edge cases for `#12` decode_1disp reading directly from single-owner SERVED_* tables.
    const qs_standalone = gdn.decode_1disp.SERVED_QS_STRIDES[0];
    const ab_joined = gdn.decode_1disp.SERVED_AB_LAYOUTS[1];
    const z_standalone = gdn.decode_1disp.SERVED_Z_LAYOUTS[0];
    inline for (gdn.decode_1disp.SERVED_TLS) |tl| {
        const gname = if (tl == 1) "gdn_decode_1disp_strided_tl1_bf16" else "gdn_decode_1disp_strided_tl8_bf16";
        try verifyDecode1DispCase(allocator, &ctx, .bfloat16, .bfloat16, tl, qs_standalone, ab_joined.ab_stride, ab_joined.a_off, ab_joined.b_off, z_standalone.z_off, z_standalone.z_stride, gdn.graphs.SUPPORTED_EPS_BITS, null, gname, false, false, 0, 0.0, &new_speed_gate);
    }

    // All 4 BF16 `wy_state_out` variants + `wy_prep_v6_bf16_init`.
    try verifyAllBf16WyStateOutAndPrepInit(allocator, &ctx);

    // `#13` Decode GDN Norm-Gate-Rot (`gdn_norm_gate_rot_bf16`).
    try verifyNormGateRot(allocator, &ctx, run_timing, &new_speed_gate);

    // Signed-zero edge case: all-zero conv taps & state with negative conv weights.
    try verifyDecode1DispZeroTapNegWeightEdge(allocator, &ctx);

    if (run_timing) {
        try new_speed_gate.finish(3, "GDN-#12-#13");
    }
    try std.testing.expectEqual(@as(usize, 14), gdn_rows_checked);
    try std.testing.expectEqual(@as(usize, 0), failed_rows);
    std.debug.print("[GDN-GATE-SUMMARY] gdn_rows_verified={d}/14 failed_rows={d} warn_rows_under_098={d} PASS\n", .{ gdn_rows_checked, failed_rows, warn_rows });
}
