// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate for `turbonax_gdn` (PR #6).
//!
//! Covers all 12 recorded served Qwen4 GDN pipeline rows across the 5 target kernels directly
//! from `tests/generated_served_dispatch_table.zig`:
//!   1. `msv_gdn_decode_replay`                  (L16,  1 row, 6 recorded T widths)
//!   2. `tnx_gdn_rot_and_ab`                     (L91,  1 row, M in {1, 8})
//!   3. `tnx_gdn_norm_gate_quant_prefill`        (L179 RPS=4, L183 RPS=1; 2 rows)
//!   4. `tnx_gdn_wy_prep_prework_fused_v6`       (L184, L344, L345; 3 rows)
//!   5. `tnx_gdn_wy_state_out_fused_v6_dv8_smem` (L185, L744..L747; 5 rows)
//!
//! For every v1-in-tree kernel (`rot_and_ab`, `norm_gate_quant`, `wy_prep_v6`, `wy_state_out_v6_dv8`):
//!   - Compiles verbatim v1 via `qs.custom_kernel.generateSource` over `src/qwen4/{epilogue,gdn_chunk}.metal`
//!     + `v1_defines` + `SIGN_LUT_HEADER`/`src/mpp.metal`, asserting `gen.fn_name_z == row.pipeline`
//!     (or exact 255-byte prefix match for the 255-char truncated `wy_prep_v6` names).
//!   - Runs v1 and v2 into distinct-sentinel guarded outputs (`0x5A5A` vs `0xA5A5` for bf16,
//!     `0x5A` vs `0xA5` for i8, `0x5A5A5A5A` vs `0xA5A5A5A5` for f32), asserts 0-ULP bit-exact
//!     equality across ALL output tensors and untouched guard tails.
//!   - Runs independent `f64` oracles (`decode_replay`, `rot_and_ab`, `norm_gate_quant`) and real
//!     GPU-path mutants across all 5 kernels.
//!   - When `run_timing == true`, runs paired interleaved `A/B/B/A` (42 timed calls/arm) and
//!     reports per-shape and count-weighted per-row ratios.

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const table = @import("generated_served_dispatch_table.zig");
const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_gdn_chunk_src = @embedFile("v1_gdn_chunk_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");
const v1_decode_k1r_src = @embedFile("v1_decode_k1r_metal");
const v1_sign_lut = @import("v1_sign_lut");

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

pub fn runGdnHostContractTests() !void {
    var gdn_rows: usize = 0;
    var covered_gdn_rows: usize = 0;

    for (table.ROWS) |row| {
        const is_gdn = switch (row.family) {
            .gdn_decode_replay,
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
                    const v = try qs.op_contract.validate(&gdn.norm_gate_quant.NORM_GATE_QUANT_CONTRACT, .metal, &facts, {});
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
    try std.testing.expectEqual(@as(usize, 12), gdn_rows);
    try std.testing.expectEqual(@as(usize, 12), covered_gdn_rows);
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
) !V1Compiled {
    const sp = row.gdn_decode_replay orelse return error.MissingGdnSpec;
    const in_names = [_][]const u8{ "state_in", "pk", "pv", "pg", "path", "n_path", "conv_in", "conv_rows" };
    const out_names = [_][]const u8{ "state_out", "conv_out" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_decode_k1r_src,
        .header = "",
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
    try assertPipelineMatches(row.pipeline, gen.fn_name_z);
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

fn verifyDecodeReplayRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    tot_w_v1: *f64,
    tot_w_v2: *f64,
    tot_w_sum: *f64,
) !void {
    const sp = row.gdn_decode_replay orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    const hk: usize = sp.hk;
    const hv: usize = sp.hv;
    const dk: usize = sp.dk;
    const dv: usize = sp.dv;
    const c_dim: usize = sp.conv_c;
    const has_v1_k1r = v1_decode_k1r_src.len > 0;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;
    for (row.shapes) |shape| {
        const t_nodes: usize = shape.n_dim;
        try arena.reset();

        const state_in = try arena.allocTensor(&.{ 1, @intCast(hv), @intCast(dv), @intCast(dk) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ @intCast(t_nodes), @intCast(hk), @intCast(dk) }, .float32);
        const pv = try arena.allocTensor(&.{ @intCast(t_nodes), @intCast(hv), @intCast(dv) }, .float32);
        const pg = try arena.allocTensor(&.{ @intCast(t_nodes), @intCast(hv), 2 }, .float32);
        const path_cap: usize = @min(t_nodes, 6);
        const path = try arena.allocTensor(&.{@intCast(path_cap)}, .int32);
        const n_path = try arena.allocTensor(&.{1}, .int32);
        const conv_in = try arena.allocTensor(&.{ 1, @intCast(t_nodes + 3), @intCast(c_dim) }, .bfloat16);
        const conv_rows = try arena.allocTensor(&.{3}, .int32);

        const state_out_v1 = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(dv), @intCast(dk) }, .bfloat16, false);
        const conv_out_v1 = try allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, false);
        const state_out = try allocGuardedTensor(&arena, &.{ 1, @intCast(hv), @intCast(dv), @intCast(dk) }, .bfloat16, true);
        const conv_out = try allocGuardedTensor(&arena, &.{ 1, 3, @intCast(c_dim) }, .bfloat16, true);

        const seed = @as(u64, row.record_line) * 1009 + t_nodes * 17;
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

        const n_steps: usize = @min(path_cap, 4);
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

        var v1_opt: ?V1Compiled = if (has_v1_k1r)
            try compileV1DecodeReplay(allocator, ctx, row, &v1_ins, &v1_outs)
        else
            null;
        defer if (v1_opt) |*v1c| v1c.deinit(allocator);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            if (v1_opt) |*v1c| {
                try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1c.pso, v1c.gen.shape_infos, &v1_ins, &v1_outs, shape.grid, shape.tg, null);
            }
            const res = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc, v2_spec);
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            try std.testing.expectEqual([3]u32{ 1, 32, 32 }, res.grid);
            try std.testing.expectEqual([3]u32{ 32, 4, 1 }, res.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        if (v1_opt != null) {
            const mis = (try assertGuardedEqualAndUntouched(state_out_v1, state_out, .bfloat16, "decode_replay.state_out")) +
                (try assertGuardedEqualAndUntouched(conv_out_v1, conv_out, .bfloat16, "decode_replay.conv_out"));
            try std.testing.expectEqual(@as(usize, 0), mis);
        }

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

        // Independent pure-Zig f64 interval oracle on state_out (all HV*DV*DK elements):
        // tracks exact [lo, hi] interval across the `n_steps` bf16-rounded recurrence steps so a
        // 1-f32-ULP midpoint flip at step s propagates strictly without guessed slack, while still
        // catching any wrong index, missing step, or wrong math.
        const si_s = state_in.hostSlice(u16).?;
        const so_s = state_out.view.hostSlice(u16).?;
        const pk_s = pk.hostSlice(f32).?;
        const pv_s = pv.hostSlice(f32).?;
        const grp = hv / hk;
        const f32_u: f64 = std.math.ldexp(@as(f64, 1.0), -24);
        var worst_err: f64 = 0.0;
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
                        const s_lo = @min(a, b) - 2.0 * f32_u * @max(@abs(a), @abs(b));
                        const s_hi = @max(a, b) + 2.0 * f32_u * @max(@abs(a), @abs(b));
                        st_lo[k] = s_lo;
                        st_hi[k] = s_hi;
                        const p0 = s_lo * kk;
                        const p1 = s_hi * kk;
                        kv_lo += @min(p0, p1);
                        kv_hi += @max(p0, p1);
                        kv_abs += @max(@abs(p0), @abs(p1));
                    }
                    const kv_eps = 136.0 * f32_u * kv_abs;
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
                            "  [REPLAY-ORACLE FAIL] T={d} h={d} dv={d} k={d} got={d:.6} outside [{d:.6}, {d:.6}]\n",
                            .{ t_nodes, h, d_v, k, got, st_lo[k], st_hi[k] },
                        );
                        return error.OracleBoundExceeded;
                    }
                }
            }
        }
        for (state_out.raw.hostSlice(u16).?[state_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);

        if (!mut_done) {
            mut_done = true;
            // Real GPU mutant: set n_path = 0 and verify state_out diverges from replayed output.
            const ref_copy = try std.testing.allocator.dupe(u16, so_s);
            defer std.testing.allocator.free(ref_copy);
            n_path.hostSlice(i32).?[0] = 0;
            @memset(state_out.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc_m, .{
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
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var diffs: usize = 0;
            for (ref_copy, state_out.view.hostSlice(u16).?) |a, b| {
                if (a != b) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
            n_path.hostSlice(i32).?[0] = @intCast(n_steps);
        }

        if (run_timing and v1_opt != null) {
            const v1c = &v1_opt.?;
            for (0..ABBA_WARMUP) |_| {
                _ = try timeDecodeReplayUs(ctx, false, v1c, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                _ = try timeDecodeReplayUs(ctx, true, v1c, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    s_v1[si] = try timeDecodeReplayUs(ctx, false, v1c, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v2[si] = try timeDecodeReplayUs(ctx, true, v1c, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v2[si + 1] = try timeDecodeReplayUs(ctx, true, v1c, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
                    s_v1[si + 1] = try timeDecodeReplayUs(ctx, false, v1c, &v1_ins, &v1_outs, v2_spec, shape.grid, shape.tg);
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
                "  [GDN-ABBA] L{d:<4} {s:<38} T={d:<5} cnt={d:<5} v1={d:>7.2}us v2={d:>7.2}us ratio={d:.3}x mis=0\n",
                .{ row.record_line, row.base_name, t_nodes, shape.count, v1_us, v2_us, v1_us / v2_us },
            );
        } else {
            std.debug.print(
                "  [{s}] L{d:<4} {s:<38} T={d:<3} cnt={d:<6} conv=exact worst_st_err={e:.2} guard=OK mutant=killed PASS\n",
                .{ if (has_v1_k1r) "GDN-0ULP" else "GDN-ORACLE", row.record_line, row.base_name, t_nodes, shape.count, worst_err },
            );
        }
    }

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        tot_w_v1.* += row_w_v1;
        tot_w_v2.* += row_w_v2;
        tot_w_sum.* += row_w_sum;
        if (ratio < 0.98) failed_rows.* += 1;
        std.debug.print(
            "  [GDN-ROW] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else "FAIL(<0.98x)" },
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

fn verifyRotAndAbRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
) !void {
    const sp = row.gdn_rot_and_ab orelse return error.MissingGdnSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(32 * 1024 * 1024);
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

        if (!mut_done) {
            mut_done = true;
            // Independent f64 oracle check on a_out & b_out for this shape + GPU mutant zeroing w_ab.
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
                    const bound = 0.5 * @max(bf16Ulp(acc), bf16Ulp(got)) + 2060.0 * std.math.ldexp(@as(f64, 1.0), -24) * abs_acc;
                    try std.testing.expect(@abs(got - acc) <= bound);
                }
            }

            // Real GPU mutant: zero w_ab -> a_out must diverge.
            @memset(w_ab.hostSlice(u16).?, 0);
            @memset(a2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            _ = try gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &enc_m, .{
                .x = x,
                .w_ab = w_ab,
                .x_rot = xr2.view,
                .a_out = a2.view,
                .b_out = b2.view,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var diffs: usize = 0;
            for (a1.view.hostSlice(u16).?, a2.view.hostSlice(u16).?) |va, vb| {
                if (va != vb) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
            fillDeterministicBf16Scale(w_ab.hostSlice(u16).?, @as(u64, row.record_line) * 2027 + m_rows, 0.25);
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

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        const min_ratio: f64 = if (row.p01_cnt + row.short_cnt >= 10) 0.98 else 0.95;
        if (ratio < min_ratio) failed_rows.* += 1;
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
            try std.testing.expect(@abs(got_sv - want_sv) <= 1e-3 * want_sv + 1e-6);

            // Real GPU mutant: zero norm_w -> xq must diverge.
            @memset(norm_w.hostSlice(u16).?, 0);
            @memset(xq2.raw.hostSlice(i8).?, SENTINEL_I8_V2);
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            _ = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc_m, .{
                .y = y,
                .z_buf = z_buf,
                .norm_w = norm_w,
                .xq = xq2.view,
                .xs = xs2.view,
                .rows_per_sg = if (sp.rows_per_sg == 4) .rps4 else .rps1,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var diffs: usize = 0;
            for (xq1.view.hostSlice(i8).?, xq2.view.hostSlice(i8).?) |va, vb| {
                if (va != vb) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
            fillDeterministicBf16Range(norm_w.hostSlice(u16).?, seed + 3, 0.5, 1.5);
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

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        const min_ratio: f64 = if (row.p01_cnt + row.short_cnt >= 10) 0.98 else 0.95;
        if (ratio < min_ratio) failed_rows.* += 1;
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
        if (alog_dt == .float32) {
            fillDeterministicF32Range(a_log.hostSlice(f32).?, seed + 5, -1.5, -0.2);
        } else {
            fillDeterministicBf16Range(a_log.hostSlice(u16).?, seed + 5, -1.5, -0.2);
        }
        fillDeterministicBf16Range(dt_bias.hostSlice(u16).?, seed + 6, -1.0, 0.5);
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

        if (!mut_done and s_len <= 1280) {
            mut_done = true;
            // Real GPU mutant: zero conv_w -> q_out must diverge.
            @memset(conv_w.hostSlice(u16).?, 0);
            @memset(qo2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            _ = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc_m, v2_spec);
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var diffs: usize = 0;
            for (qo1.view.hostSlice(u16).?, qo2.view.hostSlice(u16).?) |va, vb| {
                if (va != vb) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
            fillDeterministicBf16Scale(conv_w.hostSlice(u16).?, seed + 3, 0.35);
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

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        const min_ratio: f64 = if (row.p01_cnt + row.short_cnt >= 10) 0.98 else 0.95;
        if (ratio < min_ratio) failed_rows.* += 1;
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
            // Real GPU mutant: zero `u` -> y must diverge.
            @memset(u.hostSlice(u16).?, 0);
            @memset(y2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            _ = try gdn.encodeWyStateOutV6Dv8(ctx.dev, &ctx.pipelines, &enc_m, v2_spec);
            enc_m.end();
            _ = try cb_m.commitAndWait();
            var diffs: usize = 0;
            for (y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?) |va, vb| {
                if (va != vb) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
            fillDeterministicBf16Scale(u.hostSlice(u16).?, seed + 4, 0.2);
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

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        const min_ratio: f64 = if (row.p01_cnt + row.short_cnt >= 10) 0.98 else 0.95;
        if (ratio < min_ratio) failed_rows.* += 1;
        std.debug.print(
            "  [GDN-ROW] L{d} wy_state_out ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

pub fn runGdnPerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const mode_label: []const u8 = if (run_timing) "0-ULP + Paired A/B/B/A" else "0-ULP Parity + Oracle + Mutants Only";
    std.debug.print("\n=== TurboNAX PR #6 GDN Served-Dispatch Verification ({s}) ===\n", .{mode_label});

    var gdn_rows_checked: usize = 0;
    var failed_rows: usize = 0;
    var tot_w_v1: f64 = 0.0;
    var tot_w_v2: f64 = 0.0;
    var tot_w_sum: f64 = 0.0;
    for (table.ROWS) |row| {
        if (row.v2_graph == null) continue;
        switch (row.family) {
            .gdn_decode_replay => {
                try verifyDecodeReplayRow(allocator, &ctx, row, run_timing, &failed_rows, &tot_w_v1, &tot_w_v2, &tot_w_sum);
                gdn_rows_checked += 1;
            },
            .gdn_rot_and_ab => {
                try verifyRotAndAbRow(allocator, &ctx, row, run_timing, &failed_rows);
                gdn_rows_checked += 1;
            },
            .gdn_norm_gate_quant => {
                try verifyNormGateQuantRow(allocator, &ctx, row, run_timing, &failed_rows);
                gdn_rows_checked += 1;
            },
            .gdn_wy_prep_v6 => {
                try verifyWyPrepRow(allocator, &ctx, row, run_timing, &failed_rows);
                gdn_rows_checked += 1;
            },
            .gdn_wy_state_out_v6_dv8 => {
                try verifyWyStateOutRow(allocator, &ctx, row, run_timing, &failed_rows);
                gdn_rows_checked += 1;
            },
            else => {},
        }
    }
    try std.testing.expectEqual(@as(usize, 12), gdn_rows_checked);
    try std.testing.expectEqual(@as(usize, 0), failed_rows);
    std.debug.print("[GDN-GATE-SUMMARY] gdn_rows_verified={d}/12 failed_rows={d} PASS\n", .{ gdn_rows_checked, failed_rows });
}
