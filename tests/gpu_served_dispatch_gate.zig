// SPDX-License-Identifier: Apache-2.0
//! Single-Owner Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate (PR 1).
//!
//! Reads ONLY `tests/generated_served_dispatch_table.zig` (generated directly from
//! `tests/data/qwen4-served-dispatches.tsv`). Zero hand-kept lists, zero hand-written v1
//! Metal wrappers.
//!
//! For every covered row (`row.v2_graph != null`):
//!   1. Compiles the v1 arm via Quicksilver's ACTUAL `qs.custom_kernel.generateSource` over
//!      verbatim `src/w8a8/hint8_gemv.metal` + `row.gemv.?.v1_defines` with the row's recorded
//!      template args (`BM`, `B_BLK`, `XT`, `TY`) and recorded `row.math_mode`, and asserts
//!      `gen.fn_name_z == row.pipeline`.
//!   2. Dispatches v2 and asserts `res.graph_name == row.v2_graph.?`, `res.grid == v1_grid`,
//!      `res.tg == v1_tg`.
//!   3. Allocates `+ GUARD_ELEMS` sentinel tail elements after `M * N` on both `y_v1` and `y_v2`,
//!      pre-fills with distinct sentinels (`0x5A5A` vs `0xA5A5`), asserts 0 mismatches over
//!      `0 .. M * N - 1`, and asserts EVERY guard element is untouched after launch.
//!   4. Runs an `f64` oracle check on `BM in {1, 2, 3, 4}`, `N = 37`, `K in {256, 512}` against
//!      BOTH v1 and v2 with a derived per-element IEEE-754 bound (`0.5 * bf16_ulp(want) +
//!      (256 + nb + 4) * f32_u * abs_dot`) and proves a dropped-block mutant fails that bound.
//!   5. Times every recorded shape using paired interleaved `A/B/B/A` (42 timed calls/arm),
//!      gating `>= 0.95x` per row and reporting the count-weighted total next to it.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const nax_int8 = @import("turbonax_nax_int8");
const qsa = @import("turbonax_qsa");
const qsa_gate = @import("qsa_served_gate.zig");
const gdn_gate = @import("gpu_gdn_gate.zig");
const router_sort_gate = @import("gpu_router_sort_gate.zig");
const prefill_rs_gate = @import("gpu_prefill_router_sort_gate.zig");
const hc_gate = @import("gpu_hc_gate.zig");
const dense_int8_gate = @import("gpu_dense_int8_gate.zig");
const det5_gate = @import("gpu_moe_det5_finalize_gate.zig");
const coop_b256_gate = @import("gpu_moe_coop_b256_gate.zig");
const hint4l_dec_gate = @import("gpu_hint4l_moe_decode_gate.zig");
const pr13_attn_ple_gate = @import("gpu_pr13_attn_ple_gate.zig");
const harness = @import("gpu_gate_harness.zig");
const table = @import("generated_served_dispatch_table.zig");
const v1_hint8_gemv_src = @embedFile("v1_hint8_gemv_metal");
const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_sign_lut = @import("v1_sign_lut");

const SENTINEL_V1: u16 = 0x5A5A;
const SENTINEL_V2: u16 = 0xA5A5;
const SENTINEL_U32_V1: u32 = 0x5A5A5A5A;
const SENTINEL_U32_V2: u32 = 0xA5A5A5A5;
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

/// Exact bfloat16 ULP at `x`: `max(2^-133, 2^(floor(log2(|x|)) - 7))`.
fn bf16Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_subnormal = std.math.ldexp(@as(f64, 1.0), -133);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_subnormal;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return @max(min_subnormal, std.math.ldexp(@as(f64, 1.0), exp - 7));
}

/// Derived per-element error bound for BF16 output of block-scaled f32 dot product over `k_dim`:
///   - `0.5 * max(bf16Ulp(want), bf16Ulp(got))`: round-to-nearest-even error of the final f32 -> bf16 cast
///     (using the larger ULP across any power-of-two boundary)
///   - `(256 + nb + 4) * 2^-24 * abs_dot`: Higham f32 accumulation + block-scale multiply bound
/// Zero guessed constants; grows strictly with `max(|want|, |got|)` and `abs_dot`.
fn derivedElementBound(want: f64, got: f64, abs_dot: f64, nb: u32) f64 {
    const f32_u: f64 = std.math.ldexp(@as(f64, 1.0), -24);
    const acc_err: f64 = (@as(f64, @floatFromInt(256 + nb + 4))) * f32_u * abs_dot;
    return 0.5 * @max(bf16Ulp(want), bf16Ulp(got)) + acc_err;
}

const OracleStats = struct {
    worst_ratio: f64,
    worst_idx: usize,
    worst_err: f64,
    worst_bound: f64,
};

fn verifyOracleOutput(
    out_bits: []const u16,
    ref_out: []const f64,
    abs_dot_out: []const f64,
    nb: u32,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    log_failure: bool,
) !OracleStats {
    var stats: OracleStats = .{
        .worst_ratio = 0.0,
        .worst_idx = 0,
        .worst_err = 0.0,
        .worst_bound = 0.0,
    };
    for (0..out_bits.len) |idx| {
        const want = ref_out[idx];
        const got: f64 = @floatCast(bf16BitsToF32(out_bits[idx]));
        const err = @abs(got - want);
        const bound = derivedElementBound(want, got, abs_dot_out[idx], nb);
        if (err > bound) {
            if (log_failure) {
                std.debug.print(
                    "[PR1-F64-ORACLE FAIL] BM={d} N={d} K={d} idx={d} f64={d:.6} got={d:.6} err={e:.3} bound={e:.3}\n",
                    .{ m_dim, n_dim, k_dim, idx, want, got, err, bound },
                );
            }
            return error.OracleBoundExceeded;
        }
        const r = if (bound > 0.0) err / bound else 0.0;
        if (r >= stats.worst_ratio) {
            stats.worst_ratio = r;
            stats.worst_idx = idx;
            stats.worst_err = err;
            stats.worst_bound = bound;
        }
    }
    return stats;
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

fn fillDeterministicBf16(dst: []u16, seed: u64) void {
    var st = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const val: f32 = (u / 32768.0) - 1.0;
        elem.* = f32ToBf16Bits(val * 0.75);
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

fn fillDeterministicScales(dst: []f32, seed: u64) void {
    var st = seed +% 0x94D049BB133111EB;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = 0.002 + (u / 65535.0) * 0.018;
    }
}

fn fillDeterministicInvPair(dst: []u32, m_tokens: u32, topk: u32, seed: u64) void {
    const total: usize = @as(usize, m_tokens) * @as(usize, topk);
    for (0..total) |i| dst[i] = @intCast(i);
    // Deterministic Fisher-Yates permutation so inv_pair exercises non-contiguous gathers.
    var st = seed +% 0xD1B54A32D192ED03;
    var i: usize = total;
    while (i > 1) {
        i -= 1;
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const j: usize = @intCast((st *% 0x2545F4914F6CDD1D) % (i + 1));
        const tmp = dst[i];
        dst[i] = dst[j];
        dst[j] = tmp;
    }
}

fn compileVerbatimV1SumTopkViaCustomKernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    y_pairs: qs.Tensor,
    inv_pair: ?qs.Tensor,
    shared: qs.Tensor,
    gate: qs.Tensor,
    dep: ?qs.Tensor,
    out_v1: qs.Tensor,
) !V1CompiledRow {
    const st = row.sum_topk orelse return error.MissingSumTopkSpec;
    const in_dt = try parseDType(st.in_t);
    const sh_dt = try parseDType(st.sh_t);
    const gt_dt = try parseDType(st.gt_t);
    const out_dt = try parseDType(st.out_t);

    const in_names_contig = [_][]const u8{ "Y_PAIRS", "SHARED", "GATE" };
    const in_names_inv = [_][]const u8{ "Y_PAIRS", "INV_PAIR", "SHARED", "GATE" };
    const in_names_inv_dep = [_][]const u8{ "Y_PAIRS", "INV_PAIR", "SHARED", "GATE", "DEP" };
    const out_names = [_][]const u8{"OUT"};

    const in_names: []const []const u8 = if (!st.use_inv_pair)
        &in_names_contig
    else if (st.has_dep)
        &in_names_inv_dep
    else
        &in_names_inv;

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = in_names,
        .output_names = &out_names,
        .source = v1_hint8_moe_fused_src,
        .header = st.v1_defines,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = out_dt } },
        .{ .name = "IN_T", .value = .{ .dtype = in_dt } },
        .{ .name = "SH_T", .value = .{ .dtype = sh_dt } },
        .{ .name = "GT_T", .value = .{ .dtype = gt_dt } },
        .{ .name = "K_OUT", .value = .{ .int = @intCast(st.k_out) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(st.topk) } },
    };
    var in_buf: [5]qs.Tensor = undefined;
    const inputs: []const qs.Tensor = if (!st.use_inv_pair) blk: {
        in_buf[0] = y_pairs;
        in_buf[1] = shared;
        in_buf[2] = gate;
        break :blk in_buf[0..3];
    } else if (st.has_dep) blk: {
        in_buf[0] = y_pairs;
        in_buf[1] = inv_pair.?;
        in_buf[2] = shared;
        in_buf[3] = gate;
        in_buf[4] = dep.?;
        break :blk in_buf[0..5];
    } else blk: {
        in_buf[0] = y_pairs;
        in_buf[1] = inv_pair.?;
        in_buf[2] = shared;
        in_buf[3] = gate;
        break :blk in_buf[0..4];
    };
    const outputs = [_]qs.Tensor{out_v1};

    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, &outputs, &targs);
    errdefer gen.deinit(allocator);

    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn runOneSumTopkTimedUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1CompiledRow,
    use_inv: bool,
    y_pairs: qs.Tensor,
    inv_pair: ?qs.Tensor,
    shared: qs.Tensor,
    gate: qs.Tensor,
    dep: ?qs.Tensor,
    out_buf: qs.Tensor,
    v1_grid_threads: [3]u32,
    v1_tg_threads: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        if (use_inv) {
            _ = try nax_int8.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc, .{
                .y_pairs = y_pairs,
                .inv_pair = inv_pair.?,
                .shared = shared,
                .gate = gate,
                .out = out_buf,
            });
        } else {
            _ = try nax_int8.encodeSumTopkShared(ctx.dev, &ctx.pipelines, &enc, .{
                .y_pairs = y_pairs,
                .shared = shared,
                .gate = gate,
                .out = out_buf,
            });
        }
    } else {
        var in_buf: [5]qs.Tensor = undefined;
        const inputs: []const qs.Tensor = if (!use_inv) blk: {
            in_buf[0] = y_pairs;
            in_buf[1] = shared;
            in_buf[2] = gate;
            break :blk in_buf[0..3];
        } else if (dep != null) blk: {
            in_buf[0] = y_pairs;
            in_buf[1] = inv_pair.?;
            in_buf[2] = shared;
            in_buf[3] = gate;
            in_buf[4] = dep.?;
            break :blk in_buf[0..5];
        } else blk: {
            in_buf[0] = y_pairs;
            in_buf[1] = inv_pair.?;
            in_buf[2] = shared;
            in_buf[3] = gate;
            break :blk in_buf[0..4];
        };
        const outputs = [_]qs.Tensor{out_buf};
        try qs.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            v1.pso,
            v1.gen.shape_infos,
            inputs,
            &outputs,
            v1_grid_threads,
            v1_tg_threads,
            null,
        );
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

const V1CompiledRow = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1CompiledRow, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

/// Compiles v1 through Quicksilver's ACTUAL `qs.custom_kernel.generateSource` over verbatim
/// `src/w8a8/hint8_gemv.metal` + `row.gemv.?.v1_defines` with the row's recorded templates and
/// math mode, and asserts `gen.fn_name_z == row.pipeline`.
fn compileVerbatimV1ViaCustomKernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_v1: qs.Tensor,
) !V1CompiledRow {
    const g = row.gemv orelse return error.MissingGemvSpec;
    const xt_dt = try parseDType(g.xt);
    const ty_dt = try parseDType(g.ty);

    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ g.v1_defines, v1_hint8_gemv_src });
    defer allocator.free(src_full);

    const in_names = [_][]const u8{ "x_rot", "wq", "ws" };
    const out_names = [_][]const u8{"y"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = "",
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "BM", .value = .{ .int = @intCast(g.bm) } },
        .{ .name = "B_BLK", .value = .{ .int = @intCast(g.b_blk) } },
        .{ .name = "XT", .value = .{ .dtype = xt_dt } },
        .{ .name = "TY", .value = .{ .dtype = ty_dt } },
    };
    const inputs = [_]qs.Tensor{ x_rot, wq, ws };
    const outputs = [_]qs.Tensor{y_v1};

    var gen = try qs.custom_kernel.generateSource(allocator, desc, &inputs, &outputs, &targs);
    errdefer gen.deinit(allocator);

    // Tying invariant: generated Metal kernel function name MUST match the recorded pipeline name!
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

/// Compiles verbatim v1 `hint8_moe_swiglu_rot` / `hint8_moe_swiglu_rot_dep` through
/// `qs.custom_kernel.generateSource` over `src/w8a8/hint8_moe_fused.metal` +
/// `row.swiglu_rot.?.v1_defines ++ SIGN_LUT_HEADER`, asserting `gen.fn_name_z == row.pipeline`.
fn compileVerbatimV1SwigluRotViaCustomKernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    y1: qs.Tensor,
    dep_opt: ?qs.Tensor,
    act_rot: qs.Tensor,
) !V1CompiledRow {
    const sr = row.swiglu_rot orelse return error.MissingSwigluRotSpec;
    const in_dt = try parseDType(sr.in_t);
    const ot_dt = try parseDType(sr.ot);

    const hdr_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ sr.v1_defines, v1_sign_lut.SIGN_LUT_HEADER });
    defer allocator.free(hdr_full);

    const in_names_1 = [_][]const u8{"Y1"};
    const in_names_2 = [_][]const u8{ "Y1", "DEP" };
    const out_names = [_][]const u8{"ACT_ROT"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (sr.has_dep) &in_names_2 else &in_names_1,
        .output_names = &out_names,
        .source = v1_hint8_moe_fused_src,
        .header = hdr_full,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "IN_T", .value = .{ .dtype = in_dt } },
        .{ .name = "OT", .value = .{ .dtype = ot_dt } },
        .{ .name = "INTER", .value = .{ .int = @intCast(sr.inter) } },
    };
    var inputs_buf: [2]qs.Tensor = undefined;
    const inputs: []const qs.Tensor = if (sr.has_dep) blk: {
        inputs_buf = .{ y1, dep_opt orelse return error.MissingDepTensor };
        break :blk inputs_buf[0..2];
    } else blk: {
        inputs_buf[0] = y1;
        break :blk inputs_buf[0..1];
    };
    const outputs = [_]qs.Tensor{act_rot};

    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, &outputs, &targs);
    errdefer gen.deinit(allocator);

    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn runOneTimedSwigluRotUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1CompiledRow,
    y1: qs.Tensor,
    dep_opt: ?qs.Tensor,
    act_rot: qs.Tensor,
    v1_grid_threads: [3]u32,
    v1_tg_threads: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{
            .y1 = y1,
            .act_rot = act_rot,
        });
    } else {
        var inputs_buf: [2]qs.Tensor = undefined;
        const inputs: []const qs.Tensor = if (dep_opt) |d| blk: {
            inputs_buf = .{ y1, d };
            break :blk inputs_buf[0..2];
        } else blk: {
            inputs_buf[0] = y1;
            break :blk inputs_buf[0..1];
        };
        const outputs = [_]qs.Tensor{act_rot};
        try qs.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            v1.pso,
            v1.gen.shape_infos,
            inputs,
            &outputs,
            v1_grid_threads,
            v1_tg_threads,
            null,
        );
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn allocGuardedBf16Output(
    arena: *qs.Arena,
    m_i: i32,
    n_i: i32,
    sentinel: u16,
) !struct { view: qs.Tensor, raw: qs.Tensor } {
    const out_elems: usize = @as(usize, @intCast(m_i)) * @as(usize, @intCast(n_i));
    const total_elems: i32 = @intCast(out_elems + GUARD_ELEMS);
    const raw = try arena.allocTensor(&.{total_elems}, .bfloat16);
    @memset(raw.hostSlice(u16).?, sentinel);
    var view = try qs.Tensor.initContiguous(
        raw.mtlBuf(),
        raw.byteOffset(),
        raw.hostPtr(),
        &.{ m_i, n_i },
        .bfloat16,
    );
    view.owner = raw.owner;
    return .{ .view = view, .raw = raw };
}

fn assertGuardUntouched(raw: qs.Tensor, out_elems: usize, sentinel: u16) !void {
    const slice = raw.hostSlice(u16).?;
    try std.testing.expectEqual(out_elems + GUARD_ELEMS, slice.len);
    for (slice[out_elems..], 0..) |v, gi| {
        if (v != sentinel) {
            std.debug.print(
                "GUARD OVERWRITE at guard_idx={d} (elem={d}): got=0x{x:0>4} want=0x{x:0>4}\n",
                .{ gi, out_elems + gi, v, sentinel },
            );
            return error.GuardRegionCorrupted;
        }
    }
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

fn runOneTimedUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1CompiledRow,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_buf: qs.Tensor,
    v1_grid_threads: [3]u32,
    v1_tg_threads: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_rot,
            .w_q = wq,
            .w_s = ws,
            .y_out = y_buf,
        });
    } else {
        const inputs = [_]qs.Tensor{ x_rot, wq, ws };
        const outputs = [_]qs.Tensor{y_buf};
        try qs.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            v1.pso,
            v1.gen.shape_infos,
            &inputs,
            &outputs,
            v1_grid_threads,
            v1_tg_threads,
            null,
        );
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn allocGuardedU32Output(
    arena: *qs.Arena,
    len_i: i32,
    sentinel: u32,
) !struct { view: qs.Tensor, raw: qs.Tensor } {
    const out_elems: usize = @intCast(len_i);
    const total_elems: i32 = @intCast(out_elems + GUARD_ELEMS);
    const raw = try arena.allocTensor(&.{total_elems}, .uint32);
    @memset(raw.hostSlice(u32).?, sentinel);
    var view = try qs.Tensor.initContiguous(
        raw.mtlBuf(),
        raw.byteOffset(),
        raw.hostPtr(),
        &.{len_i},
        .uint32,
    );
    view.owner = raw.owner;
    return .{ .view = view, .raw = raw };
}

fn assertGuardU32Untouched(raw: qs.Tensor, out_elems: usize, sentinel: u32) !void {
    const slice = raw.hostSlice(u32).?;
    try std.testing.expectEqual(out_elems + GUARD_ELEMS, slice.len);
    for (slice[out_elems..], 0..) |v, gi| {
        if (v != sentinel) {
            std.debug.print(
                "U32 GUARD OVERWRITE at guard_idx={d} (elem={d}): got=0x{x:0>8} want=0x{x:0>8}\n",
                .{ gi, out_elems + gi, v, sentinel },
            );
            return error.GuardRegionCorrupted;
        }
    }
}

/// Deterministic Zipf-like skewed expert indices in `[0, e_cnt)` that create deliberate
/// count ties and hot experts to exercise bitonic descending sort + ascending tie-breaks.
fn fillDeterministicRouteInds(dst: []u32, e_cnt: u32, seed: u64) void {
    var st = seed +% 0xD1B54A32D192ED03;
    for (dst, 0..) |*elem, i| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        if ((i & 1) == 0) {
            elem.* = @intCast((r % 12) * 17 % e_cnt);
        } else {
            elem.* = @intCast(r % e_cnt);
        }
    }
}

fn splitmixSignF64(k_idx: u64) f64 {
    var z: u64 = k_idx +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

fn compileVerbatimV1GroupSmallMViaCustomKernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    inds: qs.Tensor,
    active_exp: qs.Tensor,
    exp_off: qs.Tensor,
    num_active: qs.Tensor,
    sorted_pair: qs.Tensor,
) !V1CompiledRow {
    const gs = row.group_small_m orelse return error.MissingGroupSmallMSpec;
    const in_names = [_][]const u8{"INDS"};
    const out_names = [_][]const u8{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hint8_moe_fused_src,
        .header = gs.v1_defines,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(gs.e_cnt) } },
    };
    const inputs = [_]qs.Tensor{inds};
    const outputs = [_]qs.Tensor{ active_exp, exp_off, num_active, sorted_pair };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, &inputs, &outputs, &targs);
    errdefer gen.deinit(allocator);
    if (inds.shape[0] > 1) {
        try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    }
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileVerbatimV1RotRouterGateViaCustomKernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    x_in: qs.Tensor,
    w_r: qs.Tensor,
    w_sg: qs.Tensor,
    x_rot: qs.Tensor,
    r_logits: qs.Tensor,
    sg_logit: qs.Tensor,
) !V1CompiledRow {
    const rr = row.rot_router_gate orelse return error.MissingRotRouterGateSpec;
    const xt_dt = try parseDType(rr.xt);
    const hdr_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ rr.v1_defines, v1_sign_lut.SIGN_LUT_HEADER });
    defer allocator.free(hdr_full);
    const in_names = [_][]const u8{ "X", "W_R", "W_SG" };
    const out_names = [_][]const u8{ "X_ROT", "R_LOGITS", "SG_LOGIT" };
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hint8_moe_fused_src,
        .header = hdr_full,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(rr.k_dim) } },
        .{ .name = "E", .value = .{ .int = @intCast(rr.e_cnt) } },
        .{ .name = "XT", .value = .{ .dtype = xt_dt } },
    };
    const inputs = [_]qs.Tensor{ x_in, w_r, w_sg };
    const outputs = [_]qs.Tensor{ x_rot, r_logits, sg_logit };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, &inputs, &outputs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn runOneGroupSmallMTimedUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1CompiledRow,
    inds: qs.Tensor,
    active_exp: qs.Tensor,
    exp_off: qs.Tensor,
    num_active: qs.Tensor,
    sorted_pair: qs.Tensor,
    v1_grid_threads: [3]u32,
    v1_tg_threads: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
            .inds = inds,
            .active_exp = active_exp,
            .exp_off = exp_off,
            .num_active = num_active,
            .sorted_pair = sorted_pair,
        });
    } else {
        const inputs = [_]qs.Tensor{inds};
        const outputs = [_]qs.Tensor{ active_exp, exp_off, num_active, sorted_pair };
        try qs.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            v1.pso,
            v1.gen.shape_infos,
            &inputs,
            &outputs,
            v1_grid_threads,
            v1_tg_threads,
            null,
        );
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn runOneRotRouterGateTimedUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1CompiledRow,
    x_in: qs.Tensor,
    w_r: qs.Tensor,
    w_sg: qs.Tensor,
    x_rot: qs.Tensor,
    r_logits: qs.Tensor,
    sg_logit: qs.Tensor,
    v1_grid_threads: [3]u32,
    v1_tg_threads: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeMoeRotRouterGate(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .w_r = w_r,
            .w_sg = w_sg,
            .x_rot = x_rot,
            .r_logits = r_logits,
            .sg_logit = sg_logit,
        });
    } else {
        const inputs = [_]qs.Tensor{ x_in, w_r, w_sg };
        const outputs = [_]qs.Tensor{ x_rot, r_logits, sg_logit };
        try qs.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            v1.pso,
            v1.gen.shape_infos,
            &inputs,
            &outputs,
            v1_grid_threads,
            v1_tg_threads,
            null,
        );
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

test "host: generated served-dispatch table invariants and coverage accounting" {
    // Every v2_graph mapped in the TSV-generated table must match turbonax_fusion_generated's
    // emitted math_mode (single source of truth: tests/data/qwen4-served-dispatches.tsv).
    var mapped_mm_checked: usize = 0;
    for (table.ROWS) |row| {
        const gid = row.v2_graph orelse continue;
        const got = fusion_gen.mathModeForGraph(gid) orelse return error.MissingGeneratedGraphMathMode;
        try std.testing.expectEqual(toQsMathMode(row.math_mode), got);
        mapped_mm_checked += 1;
    }
    try std.testing.expect(mapped_mm_checked >= 140);

    var total_rows: usize = 0;
    var covered_rows: usize = 0;
    var gemv_rows: usize = 0;
    var covered_gemv_rows: usize = 0;
    var swrot_rows: usize = 0;
    var covered_swrot_rows: usize = 0;
    var sum_topk_rows: usize = 0;
    var covered_sum_topk_rows: usize = 0;
    var group_sm_rows: usize = 0;
    var covered_group_sm_rows: usize = 0;
    var rot_rg_rows: usize = 0;
    var covered_rot_rg_rows: usize = 0;
    var qsa_rows: usize = 0;
    var covered_qsa_rows: usize = 0;

    for (table.ROWS) |row| {
        total_rows += 1;
        try std.testing.expectEqual(@as(u32, 0), row.shape_count_remainder);
        if (row.v2_graph != null) covered_rows += 1;
        if (row.family == .hint8_gemv) {
            gemv_rows += 1;
            const g = row.gemv orelse return error.MissingGemvSpec;
            try std.testing.expectEqualStrings("src/w8a8/hint8_gemv.metal", g.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expect(row.shapes.len > 0);
            for (row.shapes) |sh| {
                try std.testing.expect(sh.n_dim > 0 and sh.k_dim > 0);
            }
            if (std.mem.startsWith(u8, row.base_name, "tnx_hint8_gemv_blk_nsg")) {
                try std.testing.expect(std.mem.indexOf(u8, g.v1_defines, "GEMV_SMEM_X") == null);
                try std.testing.expectEqual(@as(u32, 0), g.gemv_smem_x);
            }
            if (row.v2_graph != null) {
                covered_gemv_rows += 1;
                try std.testing.expect(g.bm >= 1 and g.bm <= table.MAX_COMPILED_BM);
                try std.testing.expectEqualStrings("bfloat16", g.xt);
                try std.testing.expect(std.mem.eql(u8, g.ty, "bfloat16") or std.mem.eql(u8, g.ty, "float32"));
            }
        } else if (row.family == .moe_swiglu_rot) {
            swrot_rows += 1;
            const sr = row.swiglu_rot orelse return error.MissingSwigluRotSpec;
            try std.testing.expectEqualStrings("src/w8a8/hint8_moe_fused.metal", sr.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expect(row.shapes.len > 0);
            if (row.v2_graph != null) {
                covered_swrot_rows += 1;
                try std.testing.expectEqual(table.SUPPORTED_INTER, sr.inter);
                try std.testing.expectEqualStrings("bfloat16", sr.in_t);
                try std.testing.expectEqualStrings("bfloat16", sr.ot);
            }
        } else if (row.family == .moe_sum_topk_shared) {
            sum_topk_rows += 1;
            const st = row.sum_topk orelse return error.MissingSumTopkSpec;
            try std.testing.expectEqualStrings("src/w8a8/hint8_moe_fused.metal", st.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expect(row.shapes.len > 0);
            if (row.v2_graph != null) {
                covered_sum_topk_rows += 1;
                try std.testing.expectEqual(table.SUPPORTED_K_OUT, st.k_out);
                try std.testing.expectEqual(@as(u32, 8), st.topk);
            }
        } else if (row.family == .moe_group_small_m_desc) {
            group_sm_rows += 1;
            const gs = row.group_small_m orelse return error.MissingGroupSmallMSpec;
            try std.testing.expectEqualStrings("src/w8a8/hint8_moe_fused.metal", gs.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expect(row.shapes.len > 0);
            if (row.v2_graph != null) {
                covered_group_sm_rows += 1;
                try std.testing.expectEqual(table.SUPPORTED_EXPERTS, gs.e_cnt);
                try std.testing.expect(gs.sort_desc);
            }
        } else if (row.family == .moe_rot_router_gate) {
            rot_rg_rows += 1;
            const rr = row.rot_router_gate orelse return error.MissingRotRouterGateSpec;
            try std.testing.expectEqualStrings("src/w8a8/hint8_moe_fused.metal", rr.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expect(row.shapes.len > 0);
            if (row.v2_graph != null) {
                covered_rot_rg_rows += 1;
                try std.testing.expectEqual(table.SUPPORTED_K_OUT, rr.k_dim);
                try std.testing.expectEqual(table.SUPPORTED_EXPERTS, rr.e_cnt);
                try std.testing.expectEqualStrings("bfloat16", rr.xt);
            }
        } else if (qsa_gate.isQsaFamily(row.family)) {
            qsa_rows += 1;
            const qs_spec = row.qsa orelse return error.MissingQsaSpec;
            try std.testing.expectEqualStrings("src/attention/qsa.metal", qs_spec.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            try std.testing.expect(row.shapes.len > 0);
            if (row.v2_graph != null) covered_qsa_rows += 1;
        }
    }

    // Single-owner constant agreement between generated table and Zig contracts.
    try std.testing.expectEqual(table.MAX_COMPILED_BM, nax_int8.graphs.MAX_COMPILED_BM);
    try std.testing.expectEqual(table.SUPPORTED_INTER, nax_int8.swiglu_rot.SUPPORTED_INTER);
    try std.testing.expectEqual(table.SUPPORTED_K_OUT, nax_int8.sum_topk_shared.SUPPORTED_K_OUT);
    try std.testing.expectEqual(table.SUPPORTED_EXPERTS, nax_int8.moe_route_gate.MAX_EXPERTS);
    try std.testing.expectEqual(table.ROUTE_SMALL_M_MAX_PAIRS, nax_int8.moe_route_gate.MAX_SMALL_M_PAIRS);
    try std.testing.expectEqual(table.ROUTE_HYBRID_MAX_PAIRS, nax_int8.moe_route_gate.MAX_HYBRID_PAIRS);
    try std.testing.expectEqual(table.ROUTE_HYBRID_T_HOT, nax_int8.moe_route_gate.HYBRID_T_HOT);
    try std.testing.expectEqual(table.SUPPORTED_TOPK, nax_int8.moe_route_gate.SUPPORTED_TOPK);
    try std.testing.expectEqual(table.ROUTER_MAX_M, nax_int8.moe_route_gate.ROUTER_MAX_M);
    try std.testing.expectEqual(table.QSA_IDX_HEADS, qsa.graphs.IDX_HEADS);
    try std.testing.expectEqual(table.QSA_IDX_DIM, qsa.graphs.IDX_DIM);
    try std.testing.expectEqual(table.QSA_HEAD_DIM, qsa.graphs.HEAD_DIM);
    try std.testing.expectEqual(table.QSA_GQA_SERVED, qsa.graphs.GQA_SERVED);
    try std.testing.expectEqual(table.QSA_RATIO_SERVED, qsa.graphs.RATIO_SERVED);
    try std.testing.expectEqual(table.QSA_DECODE_CH, qsa.graphs.DECODE_CH);
    try std.testing.expectEqual(table.QSA_DECODE_NS_64, qsa.graphs.DECODE_NS_64);
    try std.testing.expectEqual(table.QSA_DECODE_NS_65, qsa.graphs.DECODE_NS_65);
    try std.testing.expectEqual(table.QSA_PREFILL_TOPK_CAP, qsa.graphs.PREFILL_TOPK_CAP);
    try std.testing.expectEqual(table.QSA_PREFILL_CAP_R, qsa.graphs.PREFILL_CAP_R);

    // Assert exact recorded row count as a literal once AND equal to generated header constant.
    try std.testing.expectEqual(@as(usize, 791), total_rows);
    try std.testing.expectEqual(table.RECORDED_ROW_COUNT, total_rows);
    try std.testing.expectEqual(@as(usize, 25), gemv_rows);
    try std.testing.expectEqual(@as(usize, 25), covered_gemv_rows);
    try std.testing.expectEqual(@as(usize, 2), swrot_rows);
    try std.testing.expectEqual(@as(usize, 2), covered_swrot_rows);
    try std.testing.expectEqual(@as(usize, 4), sum_topk_rows);
    try std.testing.expectEqual(@as(usize, 4), covered_sum_topk_rows);
    try std.testing.expectEqual(@as(usize, 1), group_sm_rows);
    try std.testing.expectEqual(@as(usize, 1), covered_group_sm_rows);
    try std.testing.expectEqual(@as(usize, 1), rot_rg_rows);
    try std.testing.expectEqual(@as(usize, 1), covered_rot_rg_rows);
    try std.testing.expectEqual(@as(usize, 15), qsa_rows);
    try std.testing.expectEqual(@as(usize, 15), covered_qsa_rows);
    try gdn_gate.runGdnHostContractTests();
    try router_sort_gate.runRouterSortHostContractTests();
    try prefill_rs_gate.runPrefillRouterSortHostContractTests();
    try hc_gate.runHcHostContractTests();
    try dense_int8_gate.runDenseInt8HostContractTests();
    try det5_gate.runMoeDet5FinalizeHostContractTests();
    try coop_b256_gate.runCoopB256HostContractTests();
    try hint4l_dec_gate.runHint4lDecodeHostContractTests();
    try std.testing.expectEqual(
        covered_rows,
        covered_gemv_rows + covered_swrot_rows + covered_sum_topk_rows + covered_group_sm_rows + covered_rot_rg_rows + covered_qsa_rows + 14 + 3 + 29 + 12 + 17 + 8 + 3 + 4 + 6 + 3 + 5,
    );
}

test "host: GROUP_SMALL_M_CONTRACT and ROT_ROUTER_GATE_CONTRACT accept every covered row and refuse out-of-range shapes" {
    const dispatch = nax_int8.dispatch;
    const rg = nax_int8.moe_route_gate;
    var covered_shapes: usize = 0;
    var refused_shapes: usize = 0;

    for (table.ROWS) |row| {
        if (row.family == .moe_group_small_m_desc) {
            const gs = row.group_small_m orelse return error.MissingGroupSmallMSpec;
            for (row.shapes) |sh| {
                const pairs = sh.n_dim;
                const max_u = @min(gs.e_cnt, pairs);
                const facts: qs.op_contract.Facts(rg.GroupSmallMArg) = .init(.{
                    .inds = dispatch.makeFakeFacts(&.{pairs}, .uint32, 1),
                    .active_exp = dispatch.makeFakeFacts(&.{max_u}, .uint32, 2),
                    .exp_off = dispatch.makeFakeFacts(&.{max_u + 1}, .uint32, 3),
                    .num_active = dispatch.makeFakeFacts(&.{1}, .uint32, 4),
                    .sorted_pair = dispatch.makeFakeFacts(&.{pairs}, .uint32, 5),
                });
                const v = try qs.op_contract.validate(&rg.GROUP_SMALL_M_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(pairs, v.dims.total_pairs);
                covered_shapes += 1;

                // Negative: exceed ROUTE_SMALL_M_MAX_PAIRS
                const over = table.ROUTE_SMALL_M_MAX_PAIRS + 1;
                const f_over: qs.op_contract.Facts(rg.GroupSmallMArg) = .init(.{
                    .inds = dispatch.makeFakeFacts(&.{over}, .uint32, 1),
                    .active_exp = dispatch.makeFakeFacts(&.{table.SUPPORTED_EXPERTS}, .uint32, 2),
                    .exp_off = dispatch.makeFakeFacts(&.{table.SUPPORTED_EXPERTS + 1}, .uint32, 3),
                    .num_active = dispatch.makeFakeFacts(&.{1}, .uint32, 4),
                    .sorted_pair = dispatch.makeFakeFacts(&.{over}, .uint32, 5),
                });
                try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&rg.GROUP_SMALL_M_CONTRACT, .metal, &f_over, {}));
                refused_shapes += 1;
            }
        } else if (row.family == .moe_rot_router_gate) {
            const rr = row.rot_router_gate orelse return error.MissingRotRouterGateSpec;
            const xt_dt = try parseDType(rr.xt);
            for (row.shapes) |sh| {
                const m = sh.n_dim;
                const facts: qs.op_contract.Facts(rg.RotRouterGateArg) = .init(.{
                    .x_in = dispatch.makeFakeFacts(&.{ m, rr.k_dim }, xt_dt, 1),
                    .w_r = dispatch.makeFakeFacts(&.{ rr.k_dim, rr.e_cnt }, .bfloat16, 2),
                    .w_sg = dispatch.makeFakeFacts(&.{ rr.k_dim, 1 }, .bfloat16, 3),
                    .x_rot = dispatch.makeFakeFacts(&.{ m, rr.k_dim }, xt_dt, 4),
                    .r_logits = dispatch.makeFakeFacts(&.{ m, rr.e_cnt }, .bfloat16, 5),
                    .sg_logit = dispatch.makeFakeFacts(&.{ m, 1 }, .bfloat16, 6),
                });
                const v = try qs.op_contract.validate(&rg.ROT_ROUTER_GATE_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(m, v.dims.m_rows);
                covered_shapes += 1;

                // Negative: exceed ROUTER_MAX_M
                const bad_m = table.ROUTER_MAX_M + 1;
                const f_over: qs.op_contract.Facts(rg.RotRouterGateArg) = .init(.{
                    .x_in = dispatch.makeFakeFacts(&.{ bad_m, rr.k_dim }, xt_dt, 1),
                    .w_r = dispatch.makeFakeFacts(&.{ rr.k_dim, rr.e_cnt }, .bfloat16, 2),
                    .w_sg = dispatch.makeFakeFacts(&.{ rr.k_dim, 1 }, .bfloat16, 3),
                    .x_rot = dispatch.makeFakeFacts(&.{ bad_m, rr.k_dim }, xt_dt, 4),
                    .r_logits = dispatch.makeFakeFacts(&.{ bad_m, rr.e_cnt }, .bfloat16, 5),
                    .sg_logit = dispatch.makeFakeFacts(&.{ bad_m, 1 }, .bfloat16, 6),
                });
                try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&rg.ROT_ROUTER_GATE_CONTRACT, .metal, &f_over, {}));
                refused_shapes += 1;
            }
        }
    }
    try std.testing.expect(covered_shapes > 0);
    try std.testing.expect(refused_shapes > 0);
}

test "host: SUM_TOPK_CONTRACT accepts every covered moe_sum_topk_shared row and refuses uncovered widths/dtypes" {
    const dispatch = nax_int8.dispatch;
    const sum_topk = nax_int8.sum_topk_shared;
    var covered_shapes: usize = 0;
    var refused_shapes: usize = 0;

    for (table.ROWS) |row| {
        if (row.family != .moe_sum_topk_shared) continue;
        const st = row.sum_topk orelse return error.MissingSumTopkSpec;
        const in_dt = try parseDType(st.in_t);
        const sh_dt = try parseDType(st.sh_t);
        const gt_dt = try parseDType(st.gt_t);
        const out_dt = try parseDType(st.out_t);
        for (row.shapes) |sh| {
            const m = sh.n_dim;
            const k_out = sh.k_dim;
            const pairs = m * st.topk;
            if (st.use_inv_pair) {
                const facts: qs.op_contract.Facts(sum_topk.SumTopkInvArg) = .init(.{
                    .y_pairs = dispatch.makeFakeFacts(&.{ pairs, k_out }, in_dt, 1),
                    .inv_pair = dispatch.makeFakeFacts(&.{pairs}, .uint32, 2),
                    .shared = dispatch.makeFakeFacts(&.{ m, k_out }, sh_dt, 3),
                    .gate = dispatch.makeFakeFacts(&.{m}, gt_dt, 4),
                    .out = dispatch.makeFakeFacts(&.{ m, k_out }, out_dt, 5),
                });
                if (row.v2_graph != null) {
                    const v = try qs.op_contract.validate(&sum_topk.SUM_TOPK_INV_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(m, v.dims.m_tokens);
                    try std.testing.expectEqual(k_out, v.dims.k_out);
                    covered_shapes += 1;
                } else {
                    try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&sum_topk.SUM_TOPK_INV_CONTRACT, .metal, &facts, {}));
                    refused_shapes += 1;
                }
            } else {
                const facts: qs.op_contract.Facts(sum_topk.SumTopkArg) = .init(.{
                    .y_pairs = dispatch.makeFakeFacts(&.{ pairs, k_out }, in_dt, 1),
                    .shared = dispatch.makeFakeFacts(&.{ m, k_out }, sh_dt, 2),
                    .gate = dispatch.makeFakeFacts(&.{m}, gt_dt, 3),
                    .out = dispatch.makeFakeFacts(&.{ m, k_out }, out_dt, 4),
                });
                if (row.v2_graph != null) {
                    const v = try qs.op_contract.validate(&sum_topk.SUM_TOPK_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(m, v.dims.m_tokens);
                    try std.testing.expectEqual(k_out, v.dims.k_out);
                    covered_shapes += 1;
                } else {
                    try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&sum_topk.SUM_TOPK_CONTRACT, .metal, &facts, {}));
                    refused_shapes += 1;
                }
            }
            // Negative check on every recorded shape: refuse any non-SUPPORTED_K_OUT width.
            const bad_k: usize = table.SUPPORTED_K_OUT + 8;
            const f_bad: qs.op_contract.Facts(sum_topk.SumTopkArg) = .init(.{
                .y_pairs = dispatch.makeFakeFacts(&.{ pairs, bad_k }, in_dt, 1),
                .shared = dispatch.makeFakeFacts(&.{ m, bad_k }, sh_dt, 2),
                .gate = dispatch.makeFakeFacts(&.{m}, gt_dt, 3),
                .out = dispatch.makeFakeFacts(&.{ m, bad_k }, out_dt, 4),
            });
            try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&sum_topk.SUM_TOPK_CONTRACT, .metal, &f_bad, {}));
            refused_shapes += 1;
        }
    }
    try std.testing.expect(covered_shapes > 0);
    try std.testing.expect(refused_shapes > 0);
}

test "host: GEMV_CONTRACT and SWIGLU_ROT_CONTRACT accept every covered row and refuse every uncovered row in table.ROWS" {
    const dispatch = nax_int8.dispatch;
    const swrot = nax_int8.swiglu_rot;
    var covered_shapes: usize = 0;
    var refused_shapes: usize = 0;

    for (table.ROWS) |row| {
        if (row.family == .hint8_gemv) {
            const g = row.gemv orelse return error.MissingGemvSpec;
            const xt_dt = try parseDType(g.xt);
            const ty_dt = try parseDType(g.ty);

            for (row.shapes) |sh| {
                const nb: usize = @intCast(sh.k_dim / g.b_blk);
                const facts: qs.op_contract.Facts(dispatch.GemvArg) = .init(.{
                    .x_in = dispatch.makeFakeFacts(&.{ g.bm, sh.k_dim }, xt_dt, 1),
                    .w_q = dispatch.makeFakeFacts(&.{ sh.n_dim, sh.k_dim }, .int8, 2),
                    .w_s = dispatch.makeFakeFacts(&.{ nb, sh.n_dim }, .float32, 3),
                    .y_out = dispatch.makeFakeFacts(&.{ g.bm, sh.n_dim }, ty_dt, 4),
                });
                if (row.v2_graph != null) {
                    const v = try qs.op_contract.validate(&dispatch.GEMV_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(g.bm, v.dims.m);
                    try std.testing.expectEqual(sh.n_dim, v.dims.n);
                    try std.testing.expectEqual(sh.k_dim, v.dims.k);
                    covered_shapes += 1;
                } else {
                    try std.testing.expectError(
                        error.InvalidShape,
                        qs.op_contract.validate(&dispatch.GEMV_CONTRACT, .metal, &facts, {}),
                    );
                    refused_shapes += 1;
                }
            }
        } else if (row.family == .moe_swiglu_rot) {
            const sr = row.swiglu_rot orelse return error.MissingSwigluRotSpec;
            const in_dt = try parseDType(sr.in_t);
            const ot_dt = try parseDType(sr.ot);
            for (row.shapes) |sh| {
                const facts: qs.op_contract.Facts(swrot.SwigluRotArg) = .init(.{
                    .y1 = dispatch.makeFakeFacts(&.{ sh.n_dim, sh.k_dim * 2 }, in_dt, 1),
                    .act_rot = dispatch.makeFakeFacts(&.{ sh.n_dim, sh.k_dim }, ot_dt, 2),
                });
                const v = try qs.op_contract.validate(&swrot.SWIGLU_ROT_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(sh.n_dim, v.dims.m_rows);
                try std.testing.expectEqual(sh.k_dim, v.dims.inter);
                covered_shapes += 1;
            }
        }
    }

    try std.testing.expect(covered_shapes > 0);
    // All 25 served hint8_gemv rows (including all 13 N=248320 LM-head rows) are now covered.
    try std.testing.expectEqual(@as(usize, 0), refused_shapes);
}

fn findCoveredRowForBm(bm: u32) !table.DispatchRow {
    for (table.ROWS) |row| {
        if (row.family == .hint8_gemv and row.v2_graph != null) {
            if (row.gemv.?.bm == bm) return row;
        }
    }
    return error.MissingCoveredRow;
}

fn runPerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const mode_label: []const u8 = if (run_timing) "0-ULP + Count-Weighted A/B/B/A" else "0-ULP Parity Only";
    std.debug.print("\n=== TurboNAX PR 1 Served-Dispatch Per-Row Verification ({s}; qs.custom_kernel.generateSource over verbatim src/w8a8/hint8_gemv.metal) ===\n", .{mode_label});
    if (run_timing) {
        std.debug.print(
            "{s:<6} | {s:<26} | {s:<3} | {s:<6} | {s:<5} | {s:>8} | {s:>8} | {s:>8} | {s:>6} | {s:>4}\n",
            .{ "line", "v1_base", "BM", "N", "K", "count", "v1 (us)", "v2 (us)", "v1/v2", "mis" },
        );
        std.debug.print("------------------------------------------------------------------------------------------------------------\n", .{});
    }

    var total_rows: usize = 0;
    var covered_rows: usize = 0;
    var gemv_rows: usize = 0;
    var covered_gemv_rows: usize = 0;
    var sum_topk_rows: usize = 0;
    var covered_sum_topk_rows: usize = 0;
    var overall_weighted_v1: f64 = 0.0;
    var overall_weighted_v2: f64 = 0.0;
    var overall_weight_sum: f64 = 0.0;
    var failed_rows: usize = 0;

    for (table.ROWS) |row| {
        total_rows += 1;
        if (row.family == .hint8_gemv) gemv_rows += 1;
        if (row.family == .moe_sum_topk_shared) sum_topk_rows += 1;
        const v2_id = row.v2_graph orelse continue;
        covered_rows += 1;
        if (row.family == .hint8_gemv) covered_gemv_rows += 1;
        if (row.family == .moe_sum_topk_shared) covered_sum_topk_rows += 1;
        switch (row.family) {
            // Families handled inline by this PR1 + QSA gate:
            .hint8_gemv,
            .moe_swiglu_rot,
            .moe_sum_topk_shared,
            .moe_group_small_m_desc,
            .moe_rot_router_gate,
            .qsa_prep_idx_q,
            .qsa_kvstats_part,
            .qsa_kvstats_merge,
            .qsa_kvprep_256,
            .qsa_score_i8,
            .qsa_select_packed,
            .qsa_prefill_nax_i8_paired,
            .qsa_decode_parts,
            .qsa_decode_merge,
            => {},
            // Families verified by their own dedicated GPU gates:
            .gdn_decode_replay,
            .gdn_decode_1disp_strided,
            .gdn_rot_and_ab,
            .gdn_norm_gate_quant,
            .gdn_wy_prep_v6,
            .gdn_wy_state_out_v6_dv8,
            .hc_l1_fast,
            .hc_l2_u2v,
            .hc_prefill_down,
            .hc_silu_quant_rf_part,
            .hc_up_mix_prefill_from_h,
            .dense_i8_fold,
            .dense_i8_narrow,
            .quant_rot,
            .moe_coop_b256,
            .moe_router_softmax,
            .moe_group_small_m_hybrid,
            .moe_prefill_router_i8,
            .moe_route_b256,
            .moe_route_par,
            .moe_det5_build_table,
            .moe_det_i32_fin_det5,
            .hint4l_moe_decode,
            .qsa_qk_norm_rope_256,
            .ple_layer2,
            .builtin,
            .other,
            => continue,
        }

        var row_weighted_v1: f64 = 0.0;
        var row_weighted_v2: f64 = 0.0;
        var row_weight_sum: f64 = 0.0;

        if (qsa_gate.isQsaFamily(row.family)) {
            const qres = try qsa_gate.runQsaRow(allocator, &ctx, &arena, row, v2_id, run_timing);
            if (run_timing) {
                overall_weighted_v1 += qres.weighted_v1;
                overall_weighted_v2 += qres.weighted_v2;
                overall_weight_sum += qres.weight_sum;
                if (qres.failed) failed_rows += 1;
            }
            continue;
        }

        if (row.family == .moe_group_small_m_desc) {
            const gs = row.group_small_m orelse return error.MissingGroupSmallMSpec;
            for (row.shapes) |shape| {
                const total_pairs = shape.n_dim;
                const e_cnt = shape.k_dim;
                const max_u = @min(e_cnt, total_pairs);
                const shape_weight: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const inds = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
                fillDeterministicRouteInds(inds.hostSlice(u32).?, e_cnt, @as(u64, row.record_line) * 1009 + total_pairs);

                const ae1 = try allocGuardedU32Output(&arena, @intCast(max_u), SENTINEL_U32_V1);
                const eo1 = try allocGuardedU32Output(&arena, @intCast(max_u + 1), SENTINEL_U32_V1);
                const na1 = try allocGuardedU32Output(&arena, 1, SENTINEL_U32_V1);
                const sp1 = try allocGuardedU32Output(&arena, @intCast(total_pairs), SENTINEL_U32_V1);

                const ae2 = try allocGuardedU32Output(&arena, @intCast(max_u), SENTINEL_U32_V2);
                const eo2 = try allocGuardedU32Output(&arena, @intCast(max_u + 1), SENTINEL_U32_V2);
                const na2 = try allocGuardedU32Output(&arena, 1, SENTINEL_U32_V2);
                const sp2 = try allocGuardedU32Output(&arena, @intCast(total_pairs), SENTINEL_U32_V2);

                var v1 = try compileVerbatimV1GroupSmallMViaCustomKernel(allocator, &ctx, row, inds, ae1.view, eo1.view, na1.view, sp1.view);
                defer v1.deinit(allocator);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    const inputs = [_]qs.Tensor{inds};
                    const outputs = [_]qs.Tensor{ ae1.view, eo1.view, na1.view, sp1.view };
                    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &inputs, &outputs, shape.grid, shape.tg, null);
                    const res = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
                        .inds = inds,
                        .active_exp = ae2.view,
                        .exp_off = eo2.view,
                        .num_active = na2.view,
                        .sorted_pair = sp2.view,
                    });
                    try std.testing.expectEqualStrings(v2_id, res.graph_name);
                    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, res.grid);
                    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, res.tg);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // 0-ULP bit-exact check across valid outputs + guard tails.
                const na_v1 = na1.view.hostSlice(u32).?[0];
                const na_v2 = na2.view.hostSlice(u32).?[0];
                try std.testing.expectEqual(na_v1, na_v2);
                try std.testing.expect(na_v2 > 0 and na_v2 <= max_u);
                try std.testing.expectEqualSlices(u32, ae1.view.hostSlice(u32).?[0..na_v2], ae2.view.hostSlice(u32).?[0..na_v2]);
                try std.testing.expectEqualSlices(u32, eo1.view.hostSlice(u32).?[0 .. na_v2 + 1], eo2.view.hostSlice(u32).?[0 .. na_v2 + 1]);
                try std.testing.expectEqualSlices(u32, sp1.view.hostSlice(u32).?, sp2.view.hostSlice(u32).?);
                try assertGuardU32Untouched(ae1.raw, max_u, SENTINEL_U32_V1);
                try assertGuardU32Untouched(eo1.raw, max_u + 1, SENTINEL_U32_V1);
                try assertGuardU32Untouched(na1.raw, 1, SENTINEL_U32_V1);
                try assertGuardU32Untouched(sp1.raw, total_pairs, SENTINEL_U32_V1);
                try assertGuardU32Untouched(ae2.raw, max_u, SENTINEL_U32_V2);
                try assertGuardU32Untouched(eo2.raw, max_u + 1, SENTINEL_U32_V2);
                try assertGuardU32Untouched(na2.raw, 1, SENTINEL_U32_V2);
                try assertGuardU32Untouched(sp2.raw, total_pairs, SENTINEL_U32_V2);

                // Exact CPU integer oracle (histogram -> sort desc count / asc id -> prefix -> asc pairs).
                var counts: [table.SUPPORTED_EXPERTS]u32 = @splat(0);
                const inds_s = inds.hostSlice(u32).?;
                for (inds_s) |ex| counts[ex] += 1;
                const Pair = struct { cnt: u32, ex: u32 };
                var items: [table.SUPPORTED_EXPERTS]Pair = undefined;
                for (0..table.SUPPORTED_EXPERTS) |e| items[e] = .{ .cnt = counts[e], .ex = @intCast(e) };
                std.mem.sort(Pair, &items, {}, struct {
                    fn less(_: void, a: Pair, b: Pair) bool {
                        return if (a.cnt != b.cnt) a.cnt > b.cnt else a.ex < b.ex;
                    }
                }.less);
                var ref_na: u32 = 0;
                var ref_off: u32 = 0;
                const ae2_s = ae2.view.hostSlice(u32).?;
                const eo2_s = eo2.view.hostSlice(u32).?;
                const sp2_s = sp2.view.hostSlice(u32).?;
                for (items) |it| {
                    if (it.cnt == 0) break;
                    try std.testing.expectEqual(it.ex, ae2_s[ref_na]);
                    try std.testing.expectEqual(ref_off, eo2_s[ref_na]);
                    var wp = ref_off;
                    for (inds_s, 0..) |ex, pi| {
                        if (ex == it.ex) {
                            try std.testing.expectEqual(@as(u32, @intCast(pi)), sp2_s[wp]);
                            wp += 1;
                        }
                    }
                    ref_off = wp;
                    ref_na += 1;
                }
                try std.testing.expectEqual(ref_na, na_v2);
                try std.testing.expectEqual(total_pairs, eo2_s[ref_na]);

                // Input-sensitivity check: perturb inds[0] -> must change sorted_pair or active_exp.
                const orig0 = inds_s[0];
                inds_s[0] = (orig0 + 1) % gs.e_cnt;
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .inds = inds,
                    .active_exp = ae2.view,
                    .exp_off = eo2.view,
                    .num_active = na2.view,
                    .sorted_pair = sp2.view,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try std.testing.expect(!std.mem.eql(u32, sp1.view.hostSlice(u32).?, sp2.view.hostSlice(u32).?) or !std.mem.eql(u32, ae1.view.hostSlice(u32).?[0..na_v1], ae2.view.hostSlice(u32).?[0..na_v1]));
                inds_s[0] = orig0;

                if (run_timing) {
                    for (0..ABBA_WARMUP) |_| {
                        _ = try runOneGroupSmallMTimedUs(&ctx, false, &v1, inds, ae1.view, eo1.view, na1.view, sp1.view, shape.grid, shape.tg);
                        _ = try runOneGroupSmallMTimedUs(&ctx, true, &v1, inds, ae2.view, eo2.view, na2.view, sp2.view, shape.grid, shape.tg);
                    }
                    var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var si: usize = 0;
                    for (0..ABBA_ROUNDS) |_| {
                        for (0..ABBA_ITERS_PER_ROUND) |_| {
                            s_v1[si] = try runOneGroupSmallMTimedUs(&ctx, false, &v1, inds, ae1.view, eo1.view, na1.view, sp1.view, shape.grid, shape.tg);
                            s_v2[si] = try runOneGroupSmallMTimedUs(&ctx, true, &v1, inds, ae2.view, eo2.view, na2.view, sp2.view, shape.grid, shape.tg);
                            s_v2[si + 1] = try runOneGroupSmallMTimedUs(&ctx, true, &v1, inds, ae2.view, eo2.view, na2.view, sp2.view, shape.grid, shape.tg);
                            s_v1[si + 1] = try runOneGroupSmallMTimedUs(&ctx, false, &v1, inds, ae1.view, eo1.view, na1.view, sp1.view, shape.grid, shape.tg);
                            si += 2;
                        }
                    }
                    const v1_us = medianUs(&s_v1);
                    const v2_us = medianUs(&s_v2);
                    row_weighted_v1 += v1_us * shape_weight;
                    row_weighted_v2 += v2_us * shape_weight;
                    row_weight_sum += shape_weight;
                    std.debug.print(
                        "L{d:<5} | {s:<26} | {d:<3} | {d:<6} | {d:<5} | {d:>8.0} | {d:>8.2} | {d:>8.2} | {d:>5.2}x |    0\n",
                        .{ row.record_line, row.base_name, total_pairs, e_cnt, max_u, shape_weight, v1_us, v2_us, v1_us / v2_us },
                    );
                } else {
                    std.debug.print(
                        "  [0-ULP] L{d:<4} {s:<28} pairs={d:<4} E={d} active={d:<3} cnt={d:<6} oracle=OK guard=OK mismatches=0 PASS\n",
                        .{ row.record_line, row.base_name, total_pairs, e_cnt, na_v2, shape.count },
                    );
                }
            }

            // Synthetic contract-boundary 0-ULP + CPU-oracle verification across full
            // `GROUP_SMALL_M_CONTRACT` domain (`1..1024`, `max_u = min(E, pairs)`, multi-pass
            // `pairs > 256`, and v1's out-of-range `inds[p] >= E` drop path). Excluded from
            // recorded row-weighted timing.
            const synth_cases = [_]struct { pairs: u32, with_oob: bool }{
                .{ .pairs = 1, .with_oob = false },
                .{ .pairs = 255, .with_oob = false },
                .{ .pairs = 256, .with_oob = false },
                .{ .pairs = 257, .with_oob = false },
                .{ .pairs = nax_int8.graphs.ROUTE_SMALL_M_MAX_PAIRS, .with_oob = false },
                .{ .pairs = 300, .with_oob = true },
            };
            for (synth_cases) |sc| {
                const total_pairs = sc.pairs;
                const e_cnt = gs.e_cnt;
                const max_u = @min(e_cnt, total_pairs);
                try arena.reset();
                const inds = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
                const inds_s = inds.hostSlice(u32).?;
                fillDeterministicRouteInds(inds_s, e_cnt, @as(u64, row.record_line) * 7919 + total_pairs + @intFromBool(sc.with_oob));
                if (sc.with_oob) {
                    // Inject out-of-range expert IDs (>= E) across multiple loop passes.
                    inds_s[0] = e_cnt;
                    inds_s[7] = e_cnt + 1;
                    inds_s[255] = e_cnt + 17;
                    inds_s[256] = 0xFFFF_FFFF;
                    inds_s[299] = e_cnt;
                }

                const ae1 = try allocGuardedU32Output(&arena, @intCast(max_u), SENTINEL_U32_V1);
                const eo1 = try allocGuardedU32Output(&arena, @intCast(max_u + 1), SENTINEL_U32_V1);
                const na1 = try allocGuardedU32Output(&arena, 1, SENTINEL_U32_V1);
                const sp1 = try allocGuardedU32Output(&arena, @intCast(total_pairs), SENTINEL_U32_V1);

                const ae2 = try allocGuardedU32Output(&arena, @intCast(max_u), SENTINEL_U32_V2);
                const eo2 = try allocGuardedU32Output(&arena, @intCast(max_u + 1), SENTINEL_U32_V2);
                const na2 = try allocGuardedU32Output(&arena, 1, SENTINEL_U32_V2);
                const sp2 = try allocGuardedU32Output(&arena, @intCast(total_pairs), SENTINEL_U32_V2);

                var v1 = try compileVerbatimV1GroupSmallMViaCustomKernel(allocator, &ctx, row, inds, ae1.view, eo1.view, na1.view, sp1.view);
                defer v1.deinit(allocator);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    const inputs = [_]qs.Tensor{inds};
                    const outputs = [_]qs.Tensor{ ae1.view, eo1.view, na1.view, sp1.view };
                    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &inputs, &outputs, .{ 256, 1, 1 }, .{ 256, 1, 1 }, null);
                    const res = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
                        .inds = inds,
                        .active_exp = ae2.view,
                        .exp_off = eo2.view,
                        .num_active = na2.view,
                        .sorted_pair = sp2.view,
                    });
                    try std.testing.expectEqualStrings(v2_id, res.graph_name);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const na_v1 = na1.view.hostSlice(u32).?[0];
                const na_v2 = na2.view.hostSlice(u32).?[0];
                try std.testing.expectEqual(na_v1, na_v2);
                try std.testing.expect(na_v2 <= max_u);
                const valid_pairs_v1 = eo1.view.hostSlice(u32).?[na_v1];
                const valid_pairs_v2 = eo2.view.hostSlice(u32).?[na_v2];
                try std.testing.expectEqual(valid_pairs_v1, valid_pairs_v2);
                try std.testing.expectEqualSlices(u32, ae1.view.hostSlice(u32).?[0..na_v2], ae2.view.hostSlice(u32).?[0..na_v2]);
                try std.testing.expectEqualSlices(u32, eo1.view.hostSlice(u32).?[0 .. na_v2 + 1], eo2.view.hostSlice(u32).?[0 .. na_v2 + 1]);
                try std.testing.expectEqualSlices(u32, sp1.view.hostSlice(u32).?[0..valid_pairs_v2], sp2.view.hostSlice(u32).?[0..valid_pairs_v2]);
                try assertGuardU32Untouched(ae1.raw, max_u, SENTINEL_U32_V1);
                try assertGuardU32Untouched(eo1.raw, max_u + 1, SENTINEL_U32_V1);
                try assertGuardU32Untouched(na1.raw, 1, SENTINEL_U32_V1);
                try assertGuardU32Untouched(sp1.raw, total_pairs, SENTINEL_U32_V1);
                try assertGuardU32Untouched(ae2.raw, max_u, SENTINEL_U32_V2);
                try assertGuardU32Untouched(eo2.raw, max_u + 1, SENTINEL_U32_V2);
                try assertGuardU32Untouched(na2.raw, 1, SENTINEL_U32_V2);
                try assertGuardU32Untouched(sp2.raw, total_pairs, SENTINEL_U32_V2);

                var counts: [table.SUPPORTED_EXPERTS]u32 = @splat(0);
                var ref_valid_pairs: u32 = 0;
                for (inds_s) |ex| {
                    if (ex < e_cnt) {
                        counts[ex] += 1;
                        ref_valid_pairs += 1;
                    }
                }
                const Pair = struct { cnt: u32, ex: u32 };
                var items: [table.SUPPORTED_EXPERTS]Pair = undefined;
                for (0..table.SUPPORTED_EXPERTS) |e| items[e] = .{ .cnt = counts[e], .ex = @intCast(e) };
                std.mem.sort(Pair, &items, {}, struct {
                    fn less(_: void, a: Pair, b: Pair) bool {
                        return if (a.cnt != b.cnt) a.cnt > b.cnt else a.ex < b.ex;
                    }
                }.less);
                var ref_na: u32 = 0;
                var ref_off: u32 = 0;
                const ae2_s = ae2.view.hostSlice(u32).?;
                const eo2_s = eo2.view.hostSlice(u32).?;
                const sp2_s = sp2.view.hostSlice(u32).?;
                for (items) |it| {
                    if (it.cnt == 0) break;
                    try std.testing.expectEqual(it.ex, ae2_s[ref_na]);
                    try std.testing.expectEqual(ref_off, eo2_s[ref_na]);
                    var wp = ref_off;
                    for (inds_s, 0..) |ex, pi| {
                        if (ex == it.ex) {
                            try std.testing.expectEqual(@as(u32, @intCast(pi)), sp2_s[wp]);
                            wp += 1;
                        }
                    }
                    ref_off = wp;
                    ref_na += 1;
                }
                try std.testing.expectEqual(ref_na, na_v2);
                try std.testing.expectEqual(ref_valid_pairs, valid_pairs_v2);
                if (!run_timing) {
                    std.debug.print(
                        "  [0-ULP-SYNTH] L{d:<4} {s:<28} pairs={d:<4} oob={d} valid={d:<4} active={d:<3} oracle=OK guard=OK PASS\n",
                        .{ row.record_line, row.base_name, total_pairs, @intFromBool(sc.with_oob), valid_pairs_v2, na_v2 },
                    );
                }
            }

            if (run_timing) {
                const rv1 = row_weighted_v1 / row_weight_sum;
                const rv2 = row_weighted_v2 / row_weight_sum;
                const rratio = rv1 / rv2;
                overall_weighted_v1 += row_weighted_v1;
                overall_weighted_v2 += row_weighted_v2;
                overall_weight_sum += row_weight_sum;
                if (rratio < 0.95) failed_rows += 1;
                std.debug.print(
                    "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
                    .{ row.record_line, row.base_name, v2_id, row_weight_sum, rv1, rv2, rratio, if (rratio >= 0.95) "PASS" else "FAIL (<0.95x)" },
                );
            }
            continue;
        }

        if (row.family == .moe_rot_router_gate) {
            const rr = row.rot_router_gate orelse return error.MissingRotRouterGateSpec;
            for (row.shapes) |shape| {
                const m_rows = shape.n_dim;
                const k_dim = shape.k_dim;
                const e_cnt = rr.e_cnt;
                const shape_weight: f64 = @floatFromInt(shape.count);
                try arena.reset();

                const x_in = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
                const w_r = try arena.allocTensor(&.{ @intCast(k_dim), @intCast(e_cnt) }, .bfloat16);
                const w_sg = try arena.allocTensor(&.{ @intCast(k_dim), 1 }, .bfloat16);
                fillDeterministicBf16(x_in.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + m_rows);
                fillDeterministicBf16(w_r.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + m_rows * 3);
                fillDeterministicBf16(w_sg.hostSlice(u16).?, @as(u64, row.record_line) * 4099 + m_rows * 7);

                const xr1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(k_dim), SENTINEL_V1);
                const rl1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(e_cnt), SENTINEL_V1);
                const sg1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), 1, SENTINEL_V1);

                const xr2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(k_dim), SENTINEL_V2);
                const rl2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(e_cnt), SENTINEL_V2);
                const sg2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), 1, SENTINEL_V2);

                var v1 = try compileVerbatimV1RotRouterGateViaCustomKernel(allocator, &ctx, row, x_in, w_r, w_sg, xr1.view, rl1.view, sg1.view);
                defer v1.deinit(allocator);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    const inputs = [_]qs.Tensor{ x_in, w_r, w_sg };
                    const outputs = [_]qs.Tensor{ xr1.view, rl1.view, sg1.view };
                    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &inputs, &outputs, shape.grid, shape.tg, null);
                    const res = try nax_int8.encodeMoeRotRouterGate(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = x_in,
                        .w_r = w_r,
                        .w_sg = w_sg,
                        .x_rot = xr2.view,
                        .r_logits = rl2.view,
                        .sg_logit = sg2.view,
                    });
                    try std.testing.expectEqualStrings(v2_id, res.graph_name);
                    try std.testing.expectEqual([3]u32{ 1 + e_cnt / 8, m_rows, 1 }, res.grid);
                    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, res.tg);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // Exact 0-ULP bit-for-bit parity across all 3 outputs + guard tails.
                try std.testing.expectEqualSlices(u16, xr1.view.hostSlice(u16).?, xr2.view.hostSlice(u16).?);
                try std.testing.expectEqualSlices(u16, rl1.view.hostSlice(u16).?, rl2.view.hostSlice(u16).?);
                try std.testing.expectEqualSlices(u16, sg1.view.hostSlice(u16).?, sg2.view.hostSlice(u16).?);
                try assertGuardUntouched(xr1.raw, m_rows * k_dim, SENTINEL_V1);
                try assertGuardUntouched(rl1.raw, m_rows * e_cnt, SENTINEL_V1);
                try assertGuardUntouched(sg1.raw, m_rows, SENTINEL_V1);
                try assertGuardUntouched(xr2.raw, m_rows * k_dim, SENTINEL_V2);
                try assertGuardUntouched(rl2.raw, m_rows * e_cnt, SENTINEL_V2);
                try assertGuardUntouched(sg2.raw, m_rows, SENTINEL_V2);

                // Independent f64 oracle for X_ROT (SplitMix64 + FWHT256 / 16), R_LOGITS, and SG_LOGIT.
                const x_s = x_in.hostSlice(u16).?;
                const wr_s = w_r.hostSlice(u16).?;
                const wsg_s = w_sg.hostSlice(u16).?;
                const xr_s = xr2.view.hostSlice(u16).?;
                const rl_s = rl2.view.hostSlice(u16).?;
                const sg_s = sg2.view.hostSlice(u16).?;
                const f32_u: f64 = std.math.ldexp(@as(f64, 1.0), -24);
                for (0..m_rows) |mi| {
                    var sg_want: f64 = 0.0;
                    var sg_abs: f64 = 0.0;
                    for (0..k_dim) |k| {
                        const xv: f64 = @floatCast(bf16BitsToF32(x_s[mi * k_dim + k]));
                        const wv: f64 = @floatCast(bf16BitsToF32(wsg_s[k]));
                        sg_want += xv * wv;
                        sg_abs += @abs(xv * wv);
                    }
                    const sg_got: f64 = @floatCast(bf16BitsToF32(sg_s[mi]));
                    try std.testing.expect(@abs(sg_got - sg_want) <= 0.5 * @max(bf16Ulp(sg_want), bf16Ulp(sg_got)) + @as(f64, @floatFromInt(k_dim + 16)) * f32_u * @max(sg_abs, 1.0));

                    for (0..e_cnt) |e| {
                        var rw: f64 = 0.0;
                        var ra: f64 = 0.0;
                        for (0..k_dim) |k| {
                            const xv: f64 = @floatCast(bf16BitsToF32(x_s[mi * k_dim + k]));
                            const wv: f64 = @floatCast(bf16BitsToF32(wr_s[k * e_cnt + e]));
                            rw += xv * wv;
                            ra += @abs(xv * wv);
                        }
                        const rg: f64 = @floatCast(bf16BitsToF32(rl_s[mi * e_cnt + e]));
                        try std.testing.expect(@abs(rg - rw) <= 0.5 * @max(bf16Ulp(rw), bf16Ulp(rg)) + @as(f64, @floatFromInt(k_dim + 16)) * f32_u * @max(ra, 1.0));
                    }

                    var blk: usize = 0;
                    while (blk < k_dim) : (blk += 256) {
                        var v: [256]f64 = undefined;
                        var vabs: f64 = 0.0;
                        for (0..256) |i| {
                            const xv: f64 = @floatCast(bf16BitsToF32(x_s[mi * k_dim + blk + i]));
                            v[i] = xv * splitmixSignF64(@intCast(blk + i));
                            vabs += @abs(xv);
                        }
                        var step: usize = 1;
                        while (step < 256) : (step <<= 1) {
                            var i: usize = 0;
                            while (i < 256) : (i += step * 2) {
                                for (0..step) |j| {
                                    const a = v[i + j];
                                    const b = v[i + j + step];
                                    v[i + j] = a + b;
                                    v[i + j + step] = a - b;
                                }
                            }
                        }
                        for (0..256) |i| {
                            const want = v[i] / 16.0;
                            const got: f64 = @floatCast(bf16BitsToF32(xr_s[mi * k_dim + blk + i]));
                            try std.testing.expect(@abs(got - want) <= 0.5 * @max(bf16Ulp(want), bf16Ulp(got)) + 32.0 * f32_u * @max(vabs / 16.0, 1.0));
                        }
                    }
                }

                // Input-sensitivity check: zero W_SG -> sg_logit must diverge from clean output.
                @memset(w_sg.hostSlice(u16).?, 0);
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                _ = try nax_int8.encodeMoeRotRouterGate(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .x_in = x_in,
                    .w_r = w_r,
                    .w_sg = w_sg,
                    .x_rot = xr2.view,
                    .r_logits = rl2.view,
                    .sg_logit = sg2.view,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try std.testing.expect(!std.mem.eql(u16, sg1.view.hostSlice(u16).?, sg2.view.hostSlice(u16).?));
                fillDeterministicBf16(w_sg.hostSlice(u16).?, @as(u64, row.record_line) * 4099 + m_rows * 7);

                if (run_timing) {
                    for (0..ABBA_WARMUP) |_| {
                        _ = try runOneRotRouterGateTimedUs(&ctx, false, &v1, x_in, w_r, w_sg, xr1.view, rl1.view, sg1.view, shape.grid, shape.tg);
                        _ = try runOneRotRouterGateTimedUs(&ctx, true, &v1, x_in, w_r, w_sg, xr2.view, rl2.view, sg2.view, shape.grid, shape.tg);
                    }
                    var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var si: usize = 0;
                    for (0..ABBA_ROUNDS) |_| {
                        for (0..ABBA_ITERS_PER_ROUND) |_| {
                            s_v1[si] = try runOneRotRouterGateTimedUs(&ctx, false, &v1, x_in, w_r, w_sg, xr1.view, rl1.view, sg1.view, shape.grid, shape.tg);
                            s_v2[si] = try runOneRotRouterGateTimedUs(&ctx, true, &v1, x_in, w_r, w_sg, xr2.view, rl2.view, sg2.view, shape.grid, shape.tg);
                            s_v2[si + 1] = try runOneRotRouterGateTimedUs(&ctx, true, &v1, x_in, w_r, w_sg, xr2.view, rl2.view, sg2.view, shape.grid, shape.tg);
                            s_v1[si + 1] = try runOneRotRouterGateTimedUs(&ctx, false, &v1, x_in, w_r, w_sg, xr1.view, rl1.view, sg1.view, shape.grid, shape.tg);
                            si += 2;
                        }
                    }
                    const v1_us = medianUs(&s_v1);
                    const v2_us = medianUs(&s_v2);
                    row_weighted_v1 += v1_us * shape_weight;
                    row_weighted_v2 += v2_us * shape_weight;
                    row_weight_sum += shape_weight;
                    std.debug.print(
                        "L{d:<5} | {s:<26} | {d:<3} | {d:<6} | {d:<5} | {d:>8.0} | {d:>8.2} | {d:>8.2} | {d:>5.2}x |    0\n",
                        .{ row.record_line, row.base_name, m_rows, e_cnt, k_dim, shape_weight, v1_us, v2_us, v1_us / v2_us },
                    );
                } else {
                    std.debug.print(
                        "  [0-ULP] L{d:<4} {s:<28} M={d} K={d} E={d} cnt={d:<6} f64_oracle=OK guard=OK mismatches=0 PASS\n",
                        .{ row.record_line, row.base_name, m_rows, k_dim, e_cnt, shape.count },
                    );
                }
            }

            // Synthetic contract-boundary check at `M = ROUTER_MAX_M` (16) against verbatim v1.
            {
                const m_rows: u32 = nax_int8.graphs.ROUTER_MAX_M;
                const k_dim: u32 = rr.k_dim;
                const e_cnt: u32 = rr.e_cnt;
                try arena.reset();
                const x_in = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
                const w_r = try arena.allocTensor(&.{ @intCast(k_dim), @intCast(e_cnt) }, .bfloat16);
                const w_sg = try arena.allocTensor(&.{ @intCast(k_dim), 1 }, .bfloat16);
                fillDeterministicBf16(x_in.hostSlice(u16).?, 99001);
                fillDeterministicBf16(w_r.hostSlice(u16).?, 99002);
                fillDeterministicBf16(w_sg.hostSlice(u16).?, 99003);

                const xr1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(k_dim), SENTINEL_V1);
                const rl1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(e_cnt), SENTINEL_V1);
                const sg1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), 1, SENTINEL_V1);

                const xr2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(k_dim), SENTINEL_V2);
                const rl2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(e_cnt), SENTINEL_V2);
                const sg2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), 1, SENTINEL_V2);

                var v1 = try compileVerbatimV1RotRouterGateViaCustomKernel(allocator, &ctx, row, x_in, w_r, w_sg, xr1.view, rl1.view, sg1.view);
                defer v1.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const inputs = [_]qs.Tensor{ x_in, w_r, w_sg };
                const outputs = [_]qs.Tensor{ xr1.view, rl1.view, sg1.view };
                try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &inputs, &outputs, .{ (1 + e_cnt / 8) * 256, m_rows, 1 }, .{ 256, 1, 1 }, null);
                _ = try nax_int8.encodeMoeRotRouterGate(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_in,
                    .w_r = w_r,
                    .w_sg = w_sg,
                    .x_rot = xr2.view,
                    .r_logits = rl2.view,
                    .sg_logit = sg2.view,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqualSlices(u16, xr1.view.hostSlice(u16).?, xr2.view.hostSlice(u16).?);
                try std.testing.expectEqualSlices(u16, rl1.view.hostSlice(u16).?, rl2.view.hostSlice(u16).?);
                try std.testing.expectEqualSlices(u16, sg1.view.hostSlice(u16).?, sg2.view.hostSlice(u16).?);
                try assertGuardUntouched(xr1.raw, m_rows * k_dim, SENTINEL_V1);
                try assertGuardUntouched(rl1.raw, m_rows * e_cnt, SENTINEL_V1);
                try assertGuardUntouched(sg1.raw, m_rows, SENTINEL_V1);
                try assertGuardUntouched(xr2.raw, m_rows * k_dim, SENTINEL_V2);
                try assertGuardUntouched(rl2.raw, m_rows * e_cnt, SENTINEL_V2);
                try assertGuardUntouched(sg2.raw, m_rows, SENTINEL_V2);
                if (!run_timing) {
                    std.debug.print("  [0-ULP-SYNTH] L{d:<4} {s:<28} M={d} K={d} E={d} guard=OK mismatches=0 PASS\n", .{ row.record_line, row.base_name, m_rows, k_dim, e_cnt });
                }
            }

            if (run_timing) {
                const rv1 = row_weighted_v1 / row_weight_sum;
                const rv2 = row_weighted_v2 / row_weight_sum;
                const rratio = rv1 / rv2;
                overall_weighted_v1 += row_weighted_v1;
                overall_weighted_v2 += row_weighted_v2;
                overall_weight_sum += row_weight_sum;
                if (rratio < 0.95) failed_rows += 1;
                std.debug.print(
                    "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
                    .{ row.record_line, row.base_name, v2_id, row_weight_sum, rv1, rv2, rratio, if (rratio >= 0.95) "PASS" else "FAIL (<0.95x)" },
                );
            }
            continue;
        }

        if (row.family == .moe_swiglu_rot) {
            const sr = row.swiglu_rot orelse return error.MissingSwigluRotSpec;
            for (row.shapes) |shape| {
                const m_rows = shape.n_dim;
                const inter = shape.k_dim;
                const v2_expected_grid: [3]u32 = .{ inter / 256, m_rows, 1 };
                const v2_expected_tg: [3]u32 = .{ 32, 1, 1 };
                try std.testing.expectEqual(shape.tg[0], v2_expected_tg[0]);

                const shape_weight: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const m_i: i32 = @intCast(m_rows);
                const inter_i: i32 = @intCast(inter);

                const y1 = try arena.allocTensor(&.{ m_i, inter_i * 2 }, .bfloat16);
                const dep_opt: ?qs.Tensor = if (sr.has_dep) blk: {
                    const d = try arena.allocTensor(&.{1}, .uint32);
                    d.hostSlice(u32).?[0] = 0;
                    break :blk d;
                } else null;
                const out1 = try allocGuardedBf16Output(&arena, m_i, inter_i, SENTINEL_V1);
                const out2 = try allocGuardedBf16Output(&arena, m_i, inter_i, SENTINEL_V2);

                fillDeterministicBf16(y1.hostSlice(u16).?, @as(u64, row.record_line) * 3001 + m_rows * 17 + inter);

                var v1 = try compileVerbatimV1SwigluRotViaCustomKernel(allocator, &ctx, row, y1, dep_opt, out1.view);
                defer v1.deinit(allocator);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    var in_buf: [2]qs.Tensor = undefined;
                    const inputs: []const qs.Tensor = if (dep_opt) |d| blk: {
                        in_buf = .{ y1, d };
                        break :blk in_buf[0..2];
                    } else blk: {
                        in_buf[0] = y1;
                        break :blk in_buf[0..1];
                    };
                    const outputs = [_]qs.Tensor{out1.view};
                    try qs.custom_kernel.dispatchPsoRw(
                        ctx.dev,
                        &ctx.pipelines,
                        &enc,
                        v1.pso,
                        v1.gen.shape_infos,
                        inputs,
                        &outputs,
                        shape.grid,
                        shape.tg,
                        null,
                    );
                    const res = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{
                        .y1 = y1,
                        .act_rot = out2.view,
                    });
                    try std.testing.expectEqualStrings(v2_id, res.graph_name);
                    try std.testing.expectEqual(v2_expected_grid, res.grid);
                    try std.testing.expectEqual(v2_expected_tg, res.tg);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const out_elems = @as(usize, m_rows) * @as(usize, inter);
                const out_v1 = out1.view.hostSlice(u16).?;
                const out_v2 = out2.view.hostSlice(u16).?;
                var mismatches: usize = 0;
                for (out_v1, out_v2) |a, b| {
                    if (a != b) mismatches += 1;
                }
                try std.testing.expectEqual(@as(usize, 0), mismatches);
                try assertGuardUntouched(out1.raw, out_elems, SENTINEL_V1);
                try assertGuardUntouched(out2.raw, out_elems, SENTINEL_V2);

                if (run_timing) {
                    for (0..ABBA_WARMUP) |_| {
                        _ = try runOneTimedSwigluRotUs(&ctx, false, &v1, y1, dep_opt, out1.view, shape.grid, shape.tg);
                        _ = try runOneTimedSwigluRotUs(&ctx, true, &v1, y1, dep_opt, out2.view, shape.grid, shape.tg);
                    }
                    var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var si: usize = 0;
                    for (0..ABBA_ROUNDS) |_| {
                        for (0..ABBA_ITERS_PER_ROUND) |_| {
                            s_v1[si] = try runOneTimedSwigluRotUs(&ctx, false, &v1, y1, dep_opt, out1.view, shape.grid, shape.tg);
                            s_v2[si] = try runOneTimedSwigluRotUs(&ctx, true, &v1, y1, dep_opt, out2.view, shape.grid, shape.tg);
                            s_v2[si + 1] = try runOneTimedSwigluRotUs(&ctx, true, &v1, y1, dep_opt, out2.view, shape.grid, shape.tg);
                            s_v1[si + 1] = try runOneTimedSwigluRotUs(&ctx, false, &v1, y1, dep_opt, out1.view, shape.grid, shape.tg);
                            si += 2;
                        }
                    }

                    const v1_us: f64 = medianUs(&s_v1);
                    const v2_us: f64 = medianUs(&s_v2);
                    const ratio: f64 = v1_us / v2_us;

                    row_weighted_v1 += v1_us * shape_weight;
                    row_weighted_v2 += v2_us * shape_weight;
                    row_weight_sum += shape_weight;

                    std.debug.print(
                        "L{d:<5} | {s:<26} | {d:<3} | {d:<6} | {d:<5} | {d:>8.0} | {d:>8.2} | {d:>8.2} | {d:>5.2}x | {d:>4}\n",
                        .{ row.record_line, row.base_name, 0, m_rows, inter, shape_weight, v1_us, v2_us, ratio, mismatches },
                    );
                } else {
                    std.debug.print(
                        "  [0-ULP] L{d:<4} {s:<26} M={d:<3} INTER={d:<5} cnt={d:<6} elems={d:<6} guard=OK mismatches=0 PASS\n",
                        .{ row.record_line, row.base_name, m_rows, inter, shape.count, out_v1.len },
                    );
                }
            }

            if (run_timing) {
                const row_v1_avg = row_weighted_v1 / row_weight_sum;
                const row_v2_avg = row_weighted_v2 / row_weight_sum;
                const row_ratio = row_v1_avg / row_v2_avg;
                overall_weighted_v1 += row_weighted_v1;
                overall_weighted_v2 += row_weighted_v2;
                overall_weight_sum += row_weight_sum;

                const row_ok = (row_ratio >= 0.95);
                if (!row_ok) failed_rows += 1;
                std.debug.print(
                    "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
                    .{ row.record_line, row.base_name, v2_id, row_weight_sum, row_v1_avg, row_v2_avg, row_ratio, if (row_ok) "PASS" else "FAIL (<0.95x)" },
                );
            }
            continue;
        }

        if (row.family == .moe_sum_topk_shared) {
            const st = row.sum_topk orelse return error.MissingSumTopkSpec;
            for (row.shapes) |shape| {
                const m_tokens = shape.n_dim;
                const k_out = shape.k_dim;
                const pairs = m_tokens * st.topk;
                const shape_weight: f64 = @floatFromInt(shape.count);
                const v2_expected_grid: [3]u32 = .{ (k_out / 8 + 255) / 256, m_tokens, 1 };
                const v2_expected_tg: [3]u32 = .{ 32, 8, 1 };

                try arena.reset();
                const y_pairs = try arena.allocTensor(&.{ @intCast(pairs), @intCast(k_out) }, .bfloat16);
                const inv_pair: ?qs.Tensor = if (st.use_inv_pair)
                    try arena.allocTensor(&.{@intCast(pairs)}, .uint32)
                else
                    null;
                const shared = try arena.allocTensor(&.{ @intCast(m_tokens), @intCast(k_out) }, .bfloat16);
                const gate = try arena.allocTensor(&.{@intCast(m_tokens)}, .bfloat16);
                const dep: ?qs.Tensor = if (st.has_dep)
                    try arena.allocTensor(&.{1}, .uint32)
                else
                    null;
                const o1 = try allocGuardedBf16Output(&arena, @intCast(m_tokens), @intCast(k_out), SENTINEL_V1);
                const o2 = try allocGuardedBf16Output(&arena, @intCast(m_tokens), @intCast(k_out), SENTINEL_V2);

                fillDeterministicBf16(y_pairs.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + m_tokens + k_out);
                fillDeterministicBf16(shared.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + m_tokens * 3 + k_out);
                fillDeterministicBf16(gate.hostSlice(u16).?, @as(u64, row.record_line) * 4099 + m_tokens * 7);
                if (inv_pair) |ip| fillDeterministicInvPair(ip.hostSlice(u32).?, m_tokens, st.topk, @as(u64, row.record_line) * 8191 + m_tokens);
                if (dep) |d| d.hostSlice(u32).?[0] = 1;

                var v1 = try compileVerbatimV1SumTopkViaCustomKernel(allocator, &ctx, row, y_pairs, inv_pair, shared, gate, dep, o1.view);
                defer v1.deinit(allocator);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    var in_buf: [5]qs.Tensor = undefined;
                    const inputs: []const qs.Tensor = if (!st.use_inv_pair) blk: {
                        in_buf[0] = y_pairs;
                        in_buf[1] = shared;
                        in_buf[2] = gate;
                        break :blk in_buf[0..3];
                    } else if (st.has_dep) blk: {
                        in_buf[0] = y_pairs;
                        in_buf[1] = inv_pair.?;
                        in_buf[2] = shared;
                        in_buf[3] = gate;
                        in_buf[4] = dep.?;
                        break :blk in_buf[0..5];
                    } else blk: {
                        in_buf[0] = y_pairs;
                        in_buf[1] = inv_pair.?;
                        in_buf[2] = shared;
                        in_buf[3] = gate;
                        break :blk in_buf[0..4];
                    };
                    const outputs = [_]qs.Tensor{o1.view};
                    try qs.custom_kernel.dispatchPsoRw(
                        ctx.dev,
                        &ctx.pipelines,
                        &enc,
                        v1.pso,
                        v1.gen.shape_infos,
                        inputs,
                        &outputs,
                        shape.grid,
                        shape.tg,
                        null,
                    );
                    const res = if (st.use_inv_pair)
                        try nax_int8.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc, .{
                            .y_pairs = y_pairs,
                            .inv_pair = inv_pair.?,
                            .shared = shared,
                            .gate = gate,
                            .out = o2.view,
                        })
                    else
                        try nax_int8.encodeSumTopkShared(ctx.dev, &ctx.pipelines, &enc, .{
                            .y_pairs = y_pairs,
                            .shared = shared,
                            .gate = gate,
                            .out = o2.view,
                        });
                    try std.testing.expectEqualStrings(v2_id, res.graph_name);
                    try std.testing.expectEqual(v2_expected_grid, res.grid);
                    try std.testing.expectEqual(v2_expected_tg, res.tg);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const out_elems = @as(usize, m_tokens) * @as(usize, k_out);
                const out_v1 = o1.view.hostSlice(u16).?;
                const out_v2 = o2.view.hostSlice(u16).?;
                var mismatches: usize = 0;
                for (out_v1, out_v2) |a, b| {
                    if (a != b) mismatches += 1;
                }
                try std.testing.expectEqual(@as(usize, 0), mismatches);
                try assertGuardUntouched(o1.raw, out_elems, SENTINEL_V1);
                try assertGuardUntouched(o2.raw, out_elems, SENTINEL_V2);

                // Independent f64 oracle + GPU zeroed-shared mutant check on small shapes.
                if (m_tokens <= 32) {
                    const yp_s = y_pairs.hostSlice(u16).?;
                    const sh_s = shared.hostSlice(u16).?;
                    const gt_s = gate.hostSlice(u16).?;
                    const ip_s = if (inv_pair) |ip| ip.hostSlice(u32).? else null;
                    for (0..m_tokens) |tok| {
                        const gv: f64 = @floatCast(bf16BitsToF32(gt_s[tok]));
                        const sg: f64 = 1.0 / (1.0 + @exp(-gv));
                        for (0..k_out) |col| {
                            var acc: f64 = 0.0;
                            var abs_acc: f64 = 0.0;
                            for (0..st.topk) |k| {
                                const r_idx: usize = if (ip_s) |ips| ips[tok * st.topk + k] else (tok * st.topk + k);
                                const yv: f64 = @floatCast(bf16BitsToF32(yp_s[r_idx * k_out + col]));
                                acc += yv;
                                abs_acc += @abs(yv);
                            }
                            const shv: f64 = @floatCast(bf16BitsToF32(sh_s[tok * k_out + col]));
                            const want = acc + shv * sg;
                            abs_acc += @abs(shv * sg);
                            const got: f64 = @floatCast(bf16BitsToF32(out_v2[tok * k_out + col]));
                            const f32_u: f64 = std.math.ldexp(@as(f64, 1.0), -24);
                            const bound = 0.5 * @max(bf16Ulp(want), bf16Ulp(got)) + 16.0 * f32_u * @max(abs_acc, 1.0);
                            try std.testing.expect(@abs(got - want) <= bound);
                        }
                    }
                    // GPU mutant: zero `shared` buffer and re-run v2; must diverge from clean output.
                    @memset(shared.hostSlice(u16).?, 0);
                    @memset(o2.raw.hostSlice(u16).?, SENTINEL_V2);
                    var cb_m = try ctx.beginCommandBuffer(false);
                    var enc_m = try cb_m.beginCompute();
                    if (st.use_inv_pair) {
                        _ = try nax_int8.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc_m, .{
                            .y_pairs = y_pairs,
                            .inv_pair = inv_pair.?,
                            .shared = shared,
                            .gate = gate,
                            .out = o2.view,
                        });
                    } else {
                        _ = try nax_int8.encodeSumTopkShared(ctx.dev, &ctx.pipelines, &enc_m, .{
                            .y_pairs = y_pairs,
                            .shared = shared,
                            .gate = gate,
                            .out = o2.view,
                        });
                    }
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                    var mut_diffs: usize = 0;
                    for (out_v1, o2.view.hostSlice(u16).?) |a, b| {
                        if (a != b) mut_diffs += 1;
                    }
                    try std.testing.expect(mut_diffs > 0);
                    // Restore shared for timing.
                    fillDeterministicBf16(shared.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + m_tokens * 3 + k_out);
                }

                if (run_timing) {
                    for (0..ABBA_WARMUP) |_| {
                        _ = try runOneSumTopkTimedUs(&ctx, false, &v1, st.use_inv_pair, y_pairs, inv_pair, shared, gate, dep, o1.view, shape.grid, shape.tg);
                        _ = try runOneSumTopkTimedUs(&ctx, true, &v1, st.use_inv_pair, y_pairs, inv_pair, shared, gate, dep, o2.view, shape.grid, shape.tg);
                    }
                    var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var si: usize = 0;
                    for (0..ABBA_ROUNDS) |_| {
                        for (0..ABBA_ITERS_PER_ROUND) |_| {
                            s_v1[si] = try runOneSumTopkTimedUs(&ctx, false, &v1, st.use_inv_pair, y_pairs, inv_pair, shared, gate, dep, o1.view, shape.grid, shape.tg);
                            s_v2[si] = try runOneSumTopkTimedUs(&ctx, true, &v1, st.use_inv_pair, y_pairs, inv_pair, shared, gate, dep, o2.view, shape.grid, shape.tg);
                            s_v2[si + 1] = try runOneSumTopkTimedUs(&ctx, true, &v1, st.use_inv_pair, y_pairs, inv_pair, shared, gate, dep, o2.view, shape.grid, shape.tg);
                            s_v1[si + 1] = try runOneSumTopkTimedUs(&ctx, false, &v1, st.use_inv_pair, y_pairs, inv_pair, shared, gate, dep, o1.view, shape.grid, shape.tg);
                            si += 2;
                        }
                    }
                    const v1_us = medianUs(&s_v1);
                    const v2_us = medianUs(&s_v2);
                    const ratio = v1_us / v2_us;
                    row_weighted_v1 += v1_us * shape_weight;
                    row_weighted_v2 += v2_us * shape_weight;
                    row_weight_sum += shape_weight;
                    std.debug.print(
                        "L{d:<5} | {s:<26} | {d:<3} | {d:<6} | {d:<5} | {d:>8.0} | {d:>8.2} | {d:>8.2} | {d:>5.2}x | {d:>4}\n",
                        .{ row.record_line, row.base_name, m_tokens, k_out, st.topk, shape_weight, v1_us, v2_us, ratio, mismatches },
                    );
                } else {
                    std.debug.print(
                        "  [0-ULP] L{d:<4} {s:<38} M={d:<4} K_OUT={d:<5} cnt={d:<6} elems={d:<7} guard=OK mismatches=0 PASS\n",
                        .{ row.record_line, row.base_name, m_tokens, k_out, shape.count, out_v1.len },
                    );
                }
            }

            if (run_timing) {
                const row_v1_avg = row_weighted_v1 / row_weight_sum;
                const row_v2_avg = row_weighted_v2 / row_weight_sum;
                const row_ratio = row_v1_avg / row_v2_avg;
                overall_weighted_v1 += row_weighted_v1;
                overall_weighted_v2 += row_weighted_v2;
                overall_weight_sum += row_weight_sum;
                const row_ok = (row_ratio >= 0.95);
                if (!row_ok) failed_rows += 1;
                std.debug.print(
                    "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
                    .{ row.record_line, row.base_name, v2_id, row_weight_sum, row_v1_avg, row_v2_avg, row_ratio, if (row_ok) "PASS" else "FAIL (<0.95x)" },
                );
            }
            continue;
        }

        const g = row.gemv orelse return error.MissingGemvSpec;

        for (row.shapes) |shape| {
            const n_dim = shape.n_dim;
            const k_dim = shape.k_dim;
            const tgs_x = shape.grid[0] / shape.tg[0];
            const v2_expected_grid: [3]u32 = .{ tgs_x, shape.grid[1], shape.grid[2] };
            const v2_expected_tg: [3]u32 = .{ 32, g.gemv_nsg, 1 };
            try std.testing.expectEqual(shape.tg[0], v2_expected_tg[0] * v2_expected_tg[1] * v2_expected_tg[2]);

            const shape_weight: f64 = @floatFromInt(shape.count);

            try arena.reset();
            const m_dim = g.bm;
            const nb = k_dim / g.b_blk;

            const m_i: i32 = @intCast(m_dim);
            const n_i: i32 = @intCast(n_dim);
            const k_i: i32 = @intCast(k_dim);
            const nb_i: i32 = @intCast(nb);

            const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
            const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
            const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
            const ty_dt = try parseDType(g.ty);
            const out_elems = @as(usize, m_dim) * @as(usize, n_dim);
            const y1_raw = try arena.allocTensor(&.{@intCast(out_elems + GUARD_ELEMS)}, ty_dt);
            const y2_raw = try arena.allocTensor(&.{@intCast(out_elems + GUARD_ELEMS)}, ty_dt);
            if (ty_dt == .bfloat16) {
                @memset(y1_raw.hostSlice(u16).?, SENTINEL_V1);
                @memset(y2_raw.hostSlice(u16).?, SENTINEL_V2);
            } else {
                @memset(y1_raw.hostSlice(u32).?, SENTINEL_U32_V1);
                @memset(y2_raw.hostSlice(u32).?, SENTINEL_U32_V2);
            }
            var y1_view = try qs.Tensor.initContiguous(y1_raw.mtlBuf(), y1_raw.byteOffset(), y1_raw.hostPtr(), &.{ m_i, n_i }, ty_dt);
            y1_view.owner = y1_raw.owner;
            var y2_view = try qs.Tensor.initContiguous(y2_raw.mtlBuf(), y2_raw.byteOffset(), y2_raw.hostPtr(), &.{ m_i, n_i }, ty_dt);
            y2_view.owner = y2_raw.owner;

            fillDeterministicBf16(x_rot.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + n_dim + k_dim);
            fillDeterministicI8(wq.hostSlice(i8).?, @as(u64, row.record_line) * 2017 + n_dim * 3 + k_dim);
            fillDeterministicScales(ws.hostSlice(f32).?, @as(u64, row.record_line) * 4099 + n_dim + k_dim * 5);

            var v1 = try compileVerbatimV1ViaCustomKernel(allocator, &ctx, row, x_rot, wq, ws, y1_view);
            defer v1.deinit(allocator);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const inputs = [_]qs.Tensor{ x_rot, wq, ws };
                const outputs = [_]qs.Tensor{y1_view};
                try qs.custom_kernel.dispatchPsoRw(
                    ctx.dev,
                    &ctx.pipelines,
                    &enc,
                    v1.pso,
                    v1.gen.shape_infos,
                    &inputs,
                    &outputs,
                    shape.grid,
                    shape.tg,
                    null,
                );
                const res = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_rot,
                    .w_q = wq,
                    .w_s = ws,
                    .y_out = y2_view,
                });
                // Assert dispatched v2 graph name and geometry match the table!
                try std.testing.expectEqualStrings(v2_id, res.graph_name);
                try std.testing.expectEqual(v2_expected_grid, res.grid);
                try std.testing.expectEqual(v2_expected_tg, res.tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            // Exact 0-ULP bit-for-bit verification + guard tail checks.
            var mismatches: usize = 0;
            if (ty_dt == .bfloat16) {
                for (y1_view.hostSlice(u16).?, y2_view.hostSlice(u16).?) |a, b| {
                    if (a != b) mismatches += 1;
                }
                try assertGuardUntouched(y1_raw, out_elems, SENTINEL_V1);
                try assertGuardUntouched(y2_raw, out_elems, SENTINEL_V2);
            } else {
                for (y1_view.hostSlice(u32).?, y2_view.hostSlice(u32).?) |a, b| {
                    if (a != b) mismatches += 1;
                }
                try assertGuardU32Untouched(y1_raw, out_elems, SENTINEL_U32_V1);
                try assertGuardU32Untouched(y2_raw, out_elems, SENTINEL_U32_V2);
            }
            try std.testing.expectEqual(@as(usize, 0), mismatches);

            if (run_timing) {
                for (0..ABBA_WARMUP) |_| {
                    _ = try runOneTimedUs(&ctx, false, &v1, x_rot, wq, ws, y1_view, shape.grid, shape.tg);
                    _ = try runOneTimedUs(&ctx, true, &v1, x_rot, wq, ws, y2_view, shape.grid, shape.tg);
                }
                var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                var si: usize = 0;
                for (0..ABBA_ROUNDS) |_| {
                    for (0..ABBA_ITERS_PER_ROUND) |_| {
                        s_v1[si] = try runOneTimedUs(&ctx, false, &v1, x_rot, wq, ws, y1_view, shape.grid, shape.tg);
                        s_v2[si] = try runOneTimedUs(&ctx, true, &v1, x_rot, wq, ws, y2_view, shape.grid, shape.tg);
                        s_v2[si + 1] = try runOneTimedUs(&ctx, true, &v1, x_rot, wq, ws, y2_view, shape.grid, shape.tg);
                        s_v1[si + 1] = try runOneTimedUs(&ctx, false, &v1, x_rot, wq, ws, y1_view, shape.grid, shape.tg);
                        si += 2;
                    }
                }

                const v1_us: f64 = medianUs(&s_v1);
                const v2_us: f64 = medianUs(&s_v2);
                const ratio: f64 = v1_us / v2_us;

                row_weighted_v1 += v1_us * shape_weight;
                row_weighted_v2 += v2_us * shape_weight;
                row_weight_sum += shape_weight;

                std.debug.print(
                    "L{d:<5} | {s:<26} | {d:<3} | {d:<6} | {d:<5} | {d:>8.0} | {d:>8.2} | {d:>8.2} | {d:>5.2}x | {d:>4}\n",
                    .{ row.record_line, row.base_name, m_dim, n_dim, k_dim, shape_weight, v1_us, v2_us, ratio, mismatches },
                );
            } else {
                std.debug.print(
                    "  [0-ULP] L{d:<4} {s:<26} BM={d} N={d:<6} K={d:<5} cnt={d:<6} elems={d:<6} guard=OK mismatches=0 PASS\n",
                    .{ row.record_line, row.base_name, m_dim, n_dim, k_dim, shape.count, out_elems },
                );
            }
        }

        if (row.shape_count_remainder > 0) {
            std.debug.print(
                "  [ROW-REMAINDER] L{d} {s}: unaccounted_calls={d} (total={d})\n",
                .{ row.record_line, row.base_name, row.shape_count_remainder, row.p01_cnt + row.short_cnt },
            );
        }

        if (run_timing) {
            const row_v1_avg = row_weighted_v1 / row_weight_sum;
            const row_v2_avg = row_weighted_v2 / row_weight_sum;
            const row_ratio = row_v1_avg / row_v2_avg;
            overall_weighted_v1 += row_weighted_v1;
            overall_weighted_v2 += row_weighted_v2;
            overall_weight_sum += row_weight_sum;

            const row_ok = (row_ratio >= 0.95);
            if (!row_ok) failed_rows += 1;
            std.debug.print(
                "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
                .{ row.record_line, row.base_name, v2_id, row_weight_sum, row_v1_avg, row_v2_avg, row_ratio, if (row_ok) "PASS" else "FAIL (<0.95x)" },
            );
        }
    }

    if (run_timing) {
        const tot_v1 = overall_weighted_v1 / overall_weight_sum;
        const tot_v2 = overall_weighted_v2 / overall_weight_sum;
        const tot_ratio = tot_v1 / tot_v2;
        std.debug.print(
            "\n[PR1-WEIGHTED-TOTAL] covered_calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | failed_rows={d}\n",
            .{ overall_weight_sum, tot_v1, tot_v2, tot_ratio, failed_rows },
        );
        try std.testing.expectEqual(@as(usize, 0), failed_rows);
        try std.testing.expect(tot_ratio >= 0.95);
    }

    // f64 oracle parity for all 12 compiled BM in {1..12} at odd tail N=37 and K in {256, 512}:
    // runs BOTH v1 and v2, verifies v1 == v2 bit-for-bit, verifies every element against the
    // IEEE-754 derived bound (bf16 half-ULP + f32 K-accumulation bound), and proves that a
    // GPU-path dropped-block mutant is killed by that same derived bound.
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }) |m_dim| {
        const row = try findCoveredRowForBm(m_dim);
        const g = row.gemv.?;
        for ([_]u32{ 256, 512 }) |k_dim| {
            try arena.reset();
            const n_dim: u32 = 37;
            const nb: u32 = k_dim / 256;

            const m_i: i32 = @intCast(m_dim);
            const n_i: i32 = @intCast(n_dim);
            const k_i: i32 = @intCast(k_dim);
            const nb_i: i32 = @intCast(nb);

            const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
            const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
            const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
            const y1 = try allocGuardedBf16Output(&arena, m_i, n_i, SENTINEL_V1);
            const y2 = try allocGuardedBf16Output(&arena, m_i, n_i, SENTINEL_V2);

            fillDeterministicBf16(x_rot.hostSlice(u16).?, 9001 + m_dim + k_dim);
            fillDeterministicI8(wq.hostSlice(i8).?, 9101 + m_dim + k_dim);
            fillDeterministicScales(ws.hostSlice(f32).?, 9201 + m_dim + k_dim);

            var v1 = try compileVerbatimV1ViaCustomKernel(allocator, &ctx, row, x_rot, wq, ws, y1.view);
            defer v1.deinit(allocator);

            const tgs_x: u32 = (n_dim + g.bn - 1) / g.bn;
            const tg_x: u32 = g.gemv_nsg * 32;
            const grid_th: [3]u32 = .{ tgs_x * tg_x, 1, 1 };
            const tg_th: [3]u32 = .{ tg_x, 1, 1 };

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const inputs = [_]qs.Tensor{ x_rot, wq, ws };
                const outputs = [_]qs.Tensor{y1.view};
                try qs.custom_kernel.dispatchPsoRw(
                    ctx.dev,
                    &ctx.pipelines,
                    &enc,
                    v1.pso,
                    v1.gen.shape_infos,
                    &inputs,
                    &outputs,
                    grid_th,
                    tg_th,
                    null,
                );
                const res = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_rot,
                    .w_q = wq,
                    .w_s = ws,
                    .y_out = y2.view,
                });
                try std.testing.expectEqualStrings(row.v2_graph.?, res.graph_name);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const out_elems = @as(usize, m_dim) * @as(usize, n_dim);
            const v1_bits = y1.view.hostSlice(u16).?;
            const v2_bits = y2.view.hostSlice(u16).?;
            for (v1_bits, v2_bits) |b1, b2| try std.testing.expectEqual(b1, b2);
            try assertGuardUntouched(y1.raw, out_elems, SENTINEL_V1);
            try assertGuardUntouched(y2.raw, out_elems, SENTINEL_V2);

            const x_f64 = try allocator.alloc(f64, m_dim * k_dim);
            defer allocator.free(x_f64);
            for (x_rot.hostSlice(u16).?, x_f64) |b, *d| d.* = @floatCast(bf16BitsToF32(b));

            const ws_f64 = try allocator.alloc(f64, nb * n_dim);
            defer allocator.free(ws_f64);
            for (ws.hostSlice(f32).?, ws_f64) |s, *d| d.* = @floatCast(s);

            const ref_out = try allocator.alloc(f64, out_elems);
            defer allocator.free(ref_out);
            const abs_dot_out = try allocator.alloc(f64, out_elems);
            defer allocator.free(abs_dot_out);

            const wq_s = wq.hostSlice(i8).?;
            for (0..m_dim) |mi| {
                for (0..n_dim) |ni| {
                    var acc: f64 = 0.0;
                    var abs_acc: f64 = 0.0;
                    for (0..nb) |bi| {
                        var bsum: f64 = 0.0;
                        var babs: f64 = 0.0;
                        const k_base = bi * 256;
                        for (0..256) |kk| {
                            const xv = x_f64[mi * k_dim + k_base + kk];
                            const wv: f64 = @floatFromInt(wq_s[ni * k_dim + k_base + kk]);
                            bsum += xv * wv;
                            babs += @abs(xv * wv);
                        }
                        const s = ws_f64[bi * n_dim + ni];
                        acc += bsum * s;
                        abs_acc += babs * @abs(s);
                    }
                    const idx = mi * n_dim + ni;
                    ref_out[idx] = acc;
                    abs_dot_out[idx] = abs_acc;
                }
            }

            const stats = try verifyOracleOutput(v2_bits, ref_out, abs_dot_out, nb, m_dim, n_dim, k_dim, true);
            const w_v1: f64 = @floatCast(bf16BitsToF32(v1_bits[stats.worst_idx]));
            const w_v2: f64 = @floatCast(bf16BitsToF32(v2_bits[stats.worst_idx]));

            // Real GPU-path dropped-block mutant (for nb >= 2): zero block-0 scales on the GPU
            // input buffer `ws`, re-dispatch v2 on GPU, and assert `verifyOracleOutput` rejects it.
            var gpu_mutant_killed = false;
            if (nb >= 2) {
                @memset(ws.hostSlice(f32).?[0..n_dim], 0.0);
                @memset(y2.raw.hostSlice(u16).?, SENTINEL_V2);
                var cb_mut = try ctx.beginCommandBuffer(false);
                var enc_mut = try cb_mut.beginCompute();
                _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc_mut, .{
                    .x_in = x_rot,
                    .w_q = wq,
                    .w_s = ws,
                    .y_out = y2.view,
                });
                enc_mut.end();
                _ = try cb_mut.commitAndWait();
                try assertGuardUntouched(y2.raw, out_elems, SENTINEL_V2);
                try std.testing.expectError(
                    error.OracleBoundExceeded,
                    verifyOracleOutput(y2.view.hostSlice(u16).?, ref_out, abs_dot_out, nb, m_dim, n_dim, k_dim, false),
                );
                gpu_mutant_killed = true;
            }
            std.debug.print(
                "[PR1-F64-ORACLE] BM={d} N={d} K={d} v1==v2 worst(idx={d} f64={d:.4} v1={d:.4} v2={d:.4} err={e:.3} <= bound={e:.3} [{d:.1}%]) gpu_drop_blk_killed={s} PASS\n",
                .{ m_dim, n_dim, k_dim, stats.worst_idx, ref_out[stats.worst_idx], w_v1, w_v2, stats.worst_err, stats.worst_bound, stats.worst_ratio * 100.0, if (gpu_mutant_killed) "yes" else "n/a" },
            );
        }
    }

    // Independent pure-Zig f64 oracle for `moe_swiglu_rot` (odd M=7, INTER=512):
    // computes exact f64 SwiGLU -> SplitMix64 sign -> 256-pt FWHT * (1/16), verifies BOTH v1 and v2
    // bit-exact + within derived IEEE-754 bound, and kills a real GPU zeroed-`up` mutant.
    {
        var sw_row_opt: ?table.DispatchRow = null;
        for (table.ROWS) |r| {
            if (r.family == .moe_swiglu_rot and r.v2_graph != null and !r.swiglu_rot.?.has_dep) {
                sw_row_opt = r;
                break;
            }
        }
        const sw_row = sw_row_opt orelse return error.MissingSwigluRotRow;
        const m_rows: u32 = 7;
        const inter: u32 = 512;
        try arena.reset();
        const y1 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(inter * 2) }, .bfloat16);
        const out1 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(inter), SENTINEL_V1);
        const out2 = try allocGuardedBf16Output(&arena, @intCast(m_rows), @intCast(inter), SENTINEL_V2);
        fillDeterministicBf16(y1.hostSlice(u16).?, 77701);

        var v1 = try compileVerbatimV1SwigluRotViaCustomKernel(allocator, &ctx, sw_row, y1, null, out1.view);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const ins = [_]qs.Tensor{y1};
            const outs = [_]qs.Tensor{out1.view};
            try qs.custom_kernel.dispatchPsoRw(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                v1.pso,
                v1.gen.shape_infos,
                &ins,
                &outs,
                .{ (inter / 256) * 32, m_rows, 1 },
                .{ 32, 1, 1 },
                null,
            );
            const res = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{
                .y1 = y1,
                .act_rot = out2.view,
            });
            try std.testing.expectEqualStrings(sw_row.v2_graph.?, res.graph_name);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const out_elems = @as(usize, m_rows) * @as(usize, inter);
        const v1_bits = out1.view.hostSlice(u16).?;
        const v2_bits = out2.view.hostSlice(u16).?;
        for (v1_bits, v2_bits) |b1, b2| try std.testing.expectEqual(b1, b2);
        try assertGuardUntouched(out1.raw, out_elems, SENTINEL_V1);
        try assertGuardUntouched(out2.raw, out_elems, SENTINEL_V2);

        const ref_out = try allocator.alloc(f64, out_elems);
        defer allocator.free(ref_out);
        const abs_dot_out = try allocator.alloc(f64, out_elems);
        defer allocator.free(abs_dot_out);
        const y1_bits = y1.hostSlice(u16).?;
        for (0..m_rows) |mi| {
            for (0..(inter / 256)) |blk_i| {
                var buf: [256]f64 = undefined;
                var blk_l1: f64 = 0.0;
                const k_base = blk_i * 256;
                for (0..256) |kk| {
                    const g_val: f64 = @floatCast(bf16BitsToF32(y1_bits[mi * (2 * inter) + k_base + kk]));
                    const u_val: f64 = @floatCast(bf16BitsToF32(y1_bits[mi * (2 * inter) + inter + k_base + kk]));
                    const sw: f64 = (g_val / (1.0 + @exp(-g_val))) * u_val;
                    const sgn: f64 = if (v1_sign_lut.splitmixSignBit(@intCast(k_base + kk)) == 0) 1.0 else -1.0;
                    buf[kk] = sw * sgn;
                    blk_l1 += @abs(sw);
                }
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
                for (0..256) |kk| {
                    const idx = mi * inter + k_base + kk;
                    ref_out[idx] = buf[kk] * 0.0625;
                    abs_dot_out[idx] = blk_l1 * 0.0625;
                }
            }
        }
        const stats = try verifyOracleOutput(v2_bits, ref_out, abs_dot_out, 1, m_rows, inter, inter, true);
        // Real GPU-path mutant: zero the `up` half of y1 on GPU, run v2, assert oracle rejects!
        for (0..m_rows) |mi| {
            @memset(y1.hostSlice(u16).?[mi * (2 * inter) + inter .. mi * (2 * inter) + 2 * inter], 0);
        }
        @memset(out2.raw.hostSlice(u16).?, SENTINEL_V2);
        {
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc_m, .{
                .y1 = y1,
                .act_rot = out2.view,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
        }
        try assertGuardUntouched(out2.raw, out_elems, SENTINEL_V2);
        try std.testing.expectError(
            error.OracleBoundExceeded,
            verifyOracleOutput(out2.view.hostSlice(u16).?, ref_out, abs_dot_out, 1, m_rows, inter, inter, false),
        );
        std.debug.print(
            "[SWIGLU-ROT-F64-ORACLE] M={d} INTER={d} v1==v2 worst(idx={d} f64={d:.4} err={e:.3} <= bound={e:.3} [{d:.1}%]) gpu_zero_up_killed=yes PASS\n",
            .{ m_rows, inter, stats.worst_idx, ref_out[stats.worst_idx], stats.worst_err, stats.worst_bound, stats.worst_ratio * 100.0 },
        );
    }

    // QSA synthetic boundary, #33 A2/A4/A5/A6/B1, f64 oracle, and BOTH latent qsa.qkh.hpp guard GPU tests.
    try qsa_gate.runQsaSyntheticAndOracleTests(allocator, &ctx, &arena);

    // Complete per-row coverage accounting directly from table.ROWS.
    std.debug.print(
        "\n[COVERAGE] total_recorded_rows={d} covered={d} uncovered={d} | hint8_gemv_rows={d} covered={d} | moe_sum_topk_shared_rows={d} covered={d}\n",
        .{ total_rows, covered_rows, total_rows - covered_rows, gemv_rows, covered_gemv_rows, sum_topk_rows, covered_sum_topk_rows },
    );
    std.debug.print("[UNCOVERED hint8_gemv rows ({d})]:\n", .{gemv_rows - covered_gemv_rows});
    for (table.ROWS) |row| {
        if (row.family == .hint8_gemv and row.v2_graph == null) {
            const g = row.gemv.?;
            std.debug.print(
                "  L{d:<3} p01={d:<5} sh={d:<4} {s:<26} BM={d:<2} TY={s:<8} rem={d} v2=none\n",
                .{ row.record_line, row.p01_cnt, row.short_cnt, row.base_name, g.bm, g.ty, row.shape_count_remainder },
            );
        }
    }
}

test "gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle" {
    try runPerRowVerification(false);
    try gdn_gate.runGdnPerRowVerification(false);
    try router_sort_gate.runRouterSortPerRowVerification(false);
    try prefill_rs_gate.runPrefillRouterSortPerRowVerification(false);
    try hc_gate.runHcPerRowVerification(false);
    try dense_int8_gate.runDenseInt8PerRowVerification(false);
    try det5_gate.runMoeDet5FinalizePerRowVerification(false);
    try coop_b256_gate.runCoopB256PerRowVerification(false);
    try hint4l_dec_gate.runHint4lDecodePerRowVerification(false);
}

test "gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A" {
    try runPerRowVerification(true);
    try gdn_gate.runGdnPerRowVerification(true);
    try router_sort_gate.runRouterSortPerRowVerification(true);
    try prefill_rs_gate.runPrefillRouterSortPerRowVerification(true);
    try hc_gate.runHcPerRowVerification(true);
    try dense_int8_gate.runDenseInt8PerRowVerification(true);
    try det5_gate.runMoeDet5FinalizePerRowVerification(true);
    try coop_b256_gate.runCoopB256PerRowVerification(true);
    try hint4l_dec_gate.runHint4lDecodePerRowVerification(true);
}

test "gpu-gdn-parity: served-dispatch GDN 14-row + BF16 state + #12/#13 bit-exact (distinct sentinels + guard) + f64 oracles + GPU mutants" {
    try gdn_gate.runGdnPerRowVerification(false);
}

test "gpu-gdn-abba: served-dispatch GDN 14-row + BF16 state + #12/#13 bit-exact + paired A/B/B/A" {
    try gdn_gate.runGdnPerRowVerification(true);
}

test "gpu-qsa-parity: served-dispatch QSA 15-row bit-exact (distinct sentinels + guard) + f64 oracles + 9 GPU mutants" {
    try qsa_gate.runQsaPerRowVerification(false);
}

test "gpu-qsa-abba: served-dispatch QSA 15-row bit-exact + count-weighted A/B/B/A + f64 oracles + 9 GPU mutants" {
    try qsa_gate.runQsaPerRowVerification(true);
}

test "gpu-router-sort-parity: served-dispatch PR7 decode router/sort 3-row bit-exact (distinct sentinels + guard) + oracles + GPU mutants" {
    try router_sort_gate.runRouterSortPerRowVerification(false);
}

test "gpu-router-sort-abba: served-dispatch PR7 decode router/sort 3-row bit-exact + paired A/B/B/A" {
    try router_sort_gate.runRouterSortPerRowVerification(true);
}

test "gpu-prefill-router-sort-parity: served-dispatch PR8 prefill router/sort 12-row bit-exact + CPU oracles + GPU mutants" {
    try prefill_rs_gate.runPrefillRouterSortPerRowVerification(false);
}

test "gpu-prefill-router-sort-abba: served-dispatch PR8 prefill router/sort 12-row bit-exact + paired A/B/B/A" {
    try prefill_rs_gate.runPrefillRouterSortPerRowVerification(true);
}

test "gpu-hc-parity: served-dispatch HC 29-row bit-exact (distinct sentinels + guard) + f64 oracles + 5 GPU mutants" {
    try hc_gate.runHcPerRowVerification(false);
}

test "gpu-hc-abba: served-dispatch HC 29-row bit-exact + paired A/B/B/A" {
    try hc_gate.runHcPerRowVerification(true);
}

test "gpu-dense-int8-parity: served-dispatch PR2 dense_int8 17-row bit-exact + edge + oracle + GPU mutants" {
    try dense_int8_gate.runDenseInt8PerRowVerification(false);
}

test "gpu-dense-int8-abba: served-dispatch PR2 dense_int8 17-row bit-exact + >=60ms warmup A/B/B/A" {
    try dense_int8_gate.runDenseInt8PerRowVerification(true);
}

test "gpu-moe-det5-parity: served-dispatch PR9 DET5 build_table & finalize 3-row bit-exact + oracles + GPU mutants" {
    try det5_gate.runMoeDet5FinalizePerRowVerification(false);
}

test "gpu-moe-det5-abba: served-dispatch PR9 DET5 build_table & finalize 3-row bit-exact + paired A/B/B/A" {
    try det5_gate.runMoeDet5FinalizePerRowVerification(true);
}

test "gpu-coop-b256-parity: served-dispatch PR10 Coop B256 Stage 1+2 4-row bit-exact + GPU mutants" {
    try coop_b256_gate.runCoopB256PerRowVerification(false);
}

test "gpu-coop-b256-abba: served-dispatch PR10 Coop B256 Stage 1+2 4-row bit-exact + paired A/B/B/A" {
    try coop_b256_gate.runCoopB256PerRowVerification(true);
}

test "gpu-hint4l-decode-parity: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + GPU mutants" {
    try hint4l_dec_gate.runHint4lDecodePerRowVerification(false);
}

test "gpu-hint4l-decode-abba: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + paired A/B/B/A" {
    try hint4l_dec_gate.runHint4lDecodePerRowVerification(true);
}

test "gpu-pr12-l35-d1d-parity: served-dispatch PR12 L35 (M=3 S1) + GDN decode_1disp (L93 TL=1, L203 TL=8) bit-exact + oracles + 3 GPU mutants" {
    try hint4l_dec_gate.runL35OnlyVerification(false, null);
    try gdn_gate.runDecode1DispOnlyVerification(false, null);
}

test "gpu-pr12-l35-d1d-abba: served-dispatch PR12 L35 (M=3 S1) + GDN decode_1disp (L93 TL=1, L203 TL=8) bit-exact + paired A/B/B/A" {
    var gate: harness.SpeedGateTracker = .{};
    try hint4l_dec_gate.runL35OnlyVerification(true, &gate);
    try gdn_gate.runDecode1DispOnlyVerification(true, &gate);
    try gate.finish(3, "PR12-L35-D1D");
}

test "gpu-pr13-attn-ple-parity: served-dispatch PR13 qk_norm_rope_256 (3 rows) + PLE Layer-2 (5 rows) bit-exact + f64 oracles + 4 GPU mutants" {
    try pr13_attn_ple_gate.runPr13AttnPleVerification(false);
}

test "gpu-pr13-attn-ple-abba: served-dispatch PR13 qk_norm_rope_256 (3 rows) + PLE Layer-2 (5 rows) bit-exact + paired A/B/B/A" {
    try pr13_attn_ple_gate.runPr13AttnPleVerification(true);
}
