// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP Parity, Determinism, Mutant Kill, and Standard Speed Gate
//! for Compact Active-Tile Affine Q4-G64 MoE Prefill (`turbonax_nax_bf16`):
//!   - `encodeMoePrefillRoutePack` (`hist -> scan_tiles -> scatter`, BM=128 for `M <= 1024`, verbatim main BM=64 above)
//!   - `encodeMoeCompactQ4G64GateUpSwiglu` (NAX `BM=128` for `M <= 1024`, verbatim main `BM=64` above; mapped `x`, fused `sigtab` SwiGLU)
//!   - `encodeMoeCompactQ4G64Down` (NAX `BM=128` for `M <= 1024`, verbatim main `BM=64` above; contiguous `act -> down_out`)
//!   - `encodeMoeGatherReduce` (deterministic BF16 `e = 0..topk-1` + optional `sigtab` shared-expert tail)
//!
//! Verifies:
//!   1. Route pack bit-exact vs CPU counting sort across `M in {1, 17, 64, 65, 256, 1024, 1025}`
//!      (`E in {16, 256}`, `topk=8`, uniform + skewed + empty experts + tail tiles) plus `M=18432, E=256` with sentinels.
//!   2. Single-expert unsplit NAX (`M_expert = 72 >= 65`): **0-ULP bit-identical** to Stock MLX
//!      verbatim `affine_qmm_t_nax` + `nax_bf16.sigtab_gates.encodeSwigluJoined`.
//!   3. Full multi-expert pipeline (`E=16, K=256, I=128, H=256, TOPK=8`) across `M in {1, 17, 64, 65, 130, 270, 1024, 1025}`
//!      (covering partial tiles, `row_map` gather, tail tiles, multi-tile experts, and both sides of the
//!      `1024/1025` BM=128/BM=64 border, plus canceling sums at `M=65` and `M=1025`):
//!        - `act` and `down_out` are **0-ULP bit-identical** (`expectEqualSlices`) to a per-expert
//!          GPU Stock `affine_qmm_t_nax` + `encodeSwigluJoined` reference (padded to `>= 65` rows),
//!        - `y_out` matches CPU exact BF16 gather-reduce **0-ULP bit-for-bit**,
//!        - 0-ULP determinism across 3 repeated runs,
//!        - sentinel-guarded output tails untouched.
//!   4. 7/7 GPU mutant kills: 3 input perturbations (`gu_s`, `dn_s`, `gate_logit`) PLUS 4 live
//!      truncating-BF16-store shader mutants (`gateup_swiglu_bm128` and `down_bm128` at `M=65`,
//!      and `gateup_swiglu` and `down` BM=64 at `M=1025`) that drift by at most 1 ULP
//!      (`max_ulp == 1`, passing `<= 1 ULP`) and are caught by 0-ULP `expectEqualSlices`.
//!   5. Standard per-row speed gate on Qwen4-35B-A3B-oQ4e dimensions
//!      (`E=256, K=2048, I=512, H=2048, TOPK=8`, `M in {64, 256, 512, 1024, 2048, 4096}`)
//!      via `harness.SpeedGate` (`microbench_core`; requires `-Dmicrobench=<dir>`), comparing the
//!      6-dispatch compact KGDAG pipeline against the 12-dispatch served `DET_I32=2` baseline,
//!      plus per-`M` differing element counts and max BF16 ULP difference. The two paths sum differently,
//!      so that comparison has a tolerance; `M = 64` is also checked 0-ULP against the reference of item 3.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const qs_ops = @import("quickgroup_ops_host");
const nax_bf16 = @import("turbonax_nax_bf16");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");

const mpf = nax_bf16.moe_prefill_dispatch;
const mpg = nax_bf16.moe_prefill_graphs;

const GUARD_ELEMS: usize = 256;
const SENTINEL_BF16: u16 = 0xA5A5;
const SENTINEL_U32: u32 = 0xDEADBEEF;

fn splitmix64Next(seed: u64, idx1: u64) u64 {
    var z: u64 = seed +% idx1 *% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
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

fn fillBf16BiasCenteredQ4(dst: []u16, scales: []const u16, seed: u64, jitter: f32) void {
    for (dst, scales, 0..) |*elem, s_u16, i| {
        const s_f32 = bf16BitsToF32(s_u16);
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const jit: f32 = ((u / 32768.0) - 1.0) * jitter;
        elem.* = f32ToBf16Bits(-7.5 * s_f32 + jit);
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        elem.* = @truncate(r);
    }
}

fn fillRoutes(dst: []u32, m: usize, topk: usize, e_cnt: usize, skewed: bool, seed: u64) void {
    for (0..m) |row| {
        for (0..topk) |k| {
            const idx = row * topk + k;
            const r = splitmix64Next(seed, @as(u64, @intCast(idx)) + 1);
            if (skewed and (r & 3) != 0) {
                // Concentrate 75% of assignments into 4 hot experts (forces multi-tile + empty experts).
                dst[idx] = @intCast((r >> 8) % @min(e_cnt, 4));
            } else {
                dst[idx] = @intCast((r >> 8) % e_cnt);
            }
        }
    }
}

fn viewSlice(t: qs.Tensor, shape: []const i32, dtype: qs.DType) qs.Tensor {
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

fn allocGuardedBf16(arena: *qs.Arena, shape: []const i32) !struct { view: qs.Tensor, backing: qs.Tensor, elems: usize } {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .bfloat16);
    @memset(backing.hostSlice(u16).?, SENTINEL_BF16);
    return .{ .view = viewSlice(backing, shape, .bfloat16), .backing = backing, .elems = n };
}

fn allocGuardedU32(arena: *qs.Arena, shape: []const i32) !struct { view: qs.Tensor, backing: qs.Tensor, elems: usize } {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .uint32);
    @memset(backing.hostSlice(u32).?, SENTINEL_U32);
    return .{ .view = viewSlice(backing, shape, .uint32), .backing = backing, .elems = n };
}

fn checkGuardBf16(backing: qs.Tensor, elems: usize) !void {
    const sl = backing.hostSlice(u16).?;
    for (sl[elems .. elems + GUARD_ELEMS]) |v| {
        try std.testing.expectEqual(SENTINEL_BF16, v);
    }
}

fn checkGuardU32(backing: qs.Tensor, elems: usize) !void {
    const sl = backing.hostSlice(u32).?;
    for (sl[elems .. elems + GUARD_ELEMS]) |v| {
        try std.testing.expectEqual(SENTINEL_U32, v);
    }
}

const CpuRouteRef = struct {
    tile_count: u32,
    tiles: [][4]u32,
    inv_order: []u32,
    row_map: []u32,
    expert_offsets: []u32,
    sorted_tokens: []u32,
    sorted_id_tokens: []u32,
    sorted_weights_f32: []f32,
    max_m_tiles_bm32: u32,

    fn deinit(self: *CpuRouteRef, allocator: std.mem.Allocator) void {
        allocator.free(self.tiles);
        allocator.free(self.inv_order);
        allocator.free(self.row_map);
        allocator.free(self.expert_offsets);
        allocator.free(self.sorted_tokens);
        allocator.free(self.sorted_id_tokens);
        allocator.free(self.sorted_weights_f32);
    }
};

fn buildCpuRouteRef(
    allocator: std.mem.Allocator,
    r_inds: []const u32,
    scores_bf16: ?[]const u16,
    e_cnt: usize,
    topk: usize,
    bm: u32,
) !CpuRouteRef {
    const ta = r_inds.len;
    const totals = try allocator.alloc(u32, e_cnt);
    defer allocator.free(totals);
    @memset(totals, 0);
    for (r_inds) |e| totals[e] += 1;

    const expert_offsets = try allocator.alloc(u32, e_cnt + 1);
    const cursor = try allocator.alloc(u32, e_cnt);
    defer allocator.free(cursor);

    var acc: u32 = 0;
    var total_tiles: u32 = 0;
    var max_cnt: u32 = 1;
    for (0..e_cnt) |e| {
        expert_offsets[e] = acc;
        cursor[e] = acc;
        acc += totals[e];
        total_tiles += (totals[e] + bm - 1) / bm;
        max_cnt = @max(max_cnt, totals[e]);
    }
    expert_offsets[e_cnt] = acc;

    const tiles = try allocator.alloc([4]u32, total_tiles);
    var ti: usize = 0;
    for (0..e_cnt) |e| {
        const cnt = totals[e];
        const nt = (cnt + bm - 1) / bm;
        for (0..nt) |t| {
            const off: u32 = @intCast(t * bm);
            const rem: u32 = cnt - off;
            const tr: u32 = @min(rem, bm);
            tiles[ti] = .{ expert_offsets[e] + off, @intCast(e), tr, 0 };
            ti += 1;
        }
    }

    const inv_order = try allocator.alloc(u32, ta);
    const row_map = try allocator.alloc(u32, ta);
    const sorted_tokens = try allocator.alloc(u32, ta);
    const sorted_id_tokens = try allocator.alloc(u32, ta);
    const sorted_weights_f32 = try allocator.alloc(f32, ta);
    for (r_inds, 0..) |e, i| {
        const pos = cursor[e];
        cursor[e] = pos + 1;
        inv_order[i] = pos;
        const tok: u32 = @intCast(i / topk);
        row_map[pos] = tok;
        sorted_tokens[pos] = tok;
        sorted_id_tokens[pos] = pos;
        sorted_weights_f32[pos] = if (scores_bf16) |sc| bf16BitsToF32(sc[i]) else 1.0;
    }

    return .{
        .tile_count = total_tiles,
        .tiles = tiles,
        .inv_order = inv_order,
        .row_map = row_map,
        .expert_offsets = expert_offsets,
        .sorted_tokens = sorted_tokens,
        .sorted_id_tokens = sorted_id_tokens,
        .sorted_weights_f32 = sorted_weights_f32,
        .max_m_tiles_bm32 = (max_cnt + 31) / 32,
    };
}

const StockQmmRef = struct {
    const FN_NAME: [:0]const u8 = "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2";
    const Arg = enum(u8) { w_q, w_s, w_b, x_in, y_out };
    const R = enum(u8) { metal };
    const D = struct { m: i32, n: i32, k: i32 };
    fn checkDims(facts: *const qs.op_contract.Facts(Arg), d: D) qs.op_contract.Error!qs.op_contract.Need(Arg, D) {
        _ = facts;
        const m64: u64 = @intCast(d.m);
        const n64: u64 = @intCast(d.n);
        const k64: u64 = @intCast(d.k);
        return .{
            .dims = d,
            .elems = .init(.{
                .w_q = n64 * (k64 / 8),
                .w_s = n64 * (k64 / 64),
                .w_b = n64 * (k64 / 64),
                .x_in = m64 * k64,
                .y_out = m64 * n64,
            }),
        };
    }
    const CONTRACT: qs.op_contract.OpContract(Arg, R, D, D) = .{
        .args = .init(.{
            .w_q = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            .w_s = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            .w_b = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            .x_in = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            .y_out = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        }),
        .kernels = .init(.{ .metal = &.{FN_NAME} }),
        .dims = checkDims,
    };
    fn encode(c: *qs.Context, e: *qs.Encoder, x_t: qs.Tensor, wq_t: qs.Tensor, ws_t: qs.Tensor, wb_t: qs.Tensor, y_t: qs.Tensor, m_i: i32, n_i: i32, k_i: i32) !void {
        const facts: qs.op_contract.Facts(Arg) = .init(.{
            .w_q = wq_t.facts(),
            .w_s = ws_t.facts(),
            .w_b = wb_t.facts(),
            .x_in = x_t.facts(),
            .y_out = y_t.facts(),
        });
        const v = try qs.op_contract.validate(&CONTRACT, .metal, &facts, .{ .m = m_i, .n = n_i, .k = k_i });
        const pso = try c.pipelines.getOrCompileBundle(c.dev, .{
            .fn_name_z = FN_NAME,
            .msl_source = catalog.metal_units.get(.kg_gather_quantized_qmm_nax).source,
            .math_mode = .mlx_safe,
        });
        try e.bindPipeline(v.ticket(), pso);
        try e.setTensorReadOnly(wq_t, 0);
        try e.setTensorReadOnly(ws_t, 1);
        try e.setTensorReadOnly(wb_t, 2);
        try e.setTensorReadOnly(x_t, 3);
        try e.setTensor(y_t, 4);
        try e.setValue(i32, &k_i, 5);
        try e.setValue(i32, &n_i, 6);
        try e.setValue(i32, &m_i, 7);
        const gx: u32 = @intCast(@divExact(n_i, 64));
        const gy: u32 = @intCast(@divTrunc(m_i + 63, 64));
        try e.launchThreadgroups(v.ticket(), .{ gx, gy, 1 }, .{ 32, 2, 2 });
    }
};

fn cpuGatherReduceExact(
    down_out: []const u16,
    inv_order: []const u32,
    scores: []const u16,
    shared_down: ?[]const u16,
    gate_logit: ?[]const u16,
    sigtab: ?[]const u16,
    m: usize,
    h_dim: usize,
    topk: usize,
    y_out: []u16,
) void {
    for (0..m) |row| {
        const g_val: f32 = if (gate_logit) |gl| bf16BitsToF32(sigtab.?[gl[row]]) else 0.0;
        for (0..h_dim) |col| {
            var acc: f32 = 0.0;
            for (0..topk) |e| {
                const at = row * topk + e;
                const sr: usize = inv_order[at];
                const d = bf16BitsToF32(down_out[sr * h_dim + col]);
                const sc = bf16BitsToF32(scores[at]);
                const prod = bf16Round(d * sc);
                acc = bf16Round(acc + prod);
            }
            if (shared_down) |sd| {
                const sh_term = bf16Round(g_val * bf16BitsToF32(sd[row * h_dim + col]));
                acc = bf16Round(acc + sh_term);
            }
            y_out[row * h_dim + col] = f32ToBf16Bits(acc);
        }
    }
}

const Q4Bank = struct { w: qs.Tensor, s: qs.Tensor, b: qs.Tensor };

/// Exact reference for `act` and `down_out`: runs each active expert alone through Stock MLX's
/// verbatim `affine_qmm_t_nax` and `encodeSwigluJoined`, its gathered rows padded to >= 65.
fn stockPerExpertRef(
    ctx: *qs.Context,
    sigtab: qs.Tensor,
    ref: *const CpuRouteRef,
    x_host: []const u16,
    gu: Q4Bank,
    dn: Q4Bank,
    k: usize,
    inter: usize,
    h: usize,
    act_out: []u16,
    dn_out: []u16,
) !void {
    const gu_w_host = gu.w.hostSlice(u32).?;
    const gu_s_host = gu.s.hostSlice(u16).?;
    const gu_b_host = gu.b.hostSlice(u16).?;
    const dn_w_host = dn.w.hostSlice(u32).?;
    const dn_s_host = dn.s.hostSlice(u16).?;
    const dn_b_host = dn.b.hostSlice(u16).?;

    const gu_wq_stride = (2 * inter) * (k / 8);
    const gu_ws_stride = (2 * inter) * (k / 64);
    const dn_wq_stride = h * (inter / 8);
    const dn_ws_stride = h * (inter / 64);

    for (0..ref.expert_offsets.len - 1) |e_idx| {
        const start: usize = ref.expert_offsets[e_idx];
        const end: usize = ref.expert_offsets[e_idx + 1];
        const cnt = end - start;
        if (cnt == 0) continue;
        const padded_m = @max(@as(usize, 65), cnt);

        const ex_need: usize = (padded_m * (k + 2 * inter + inter + h) * 2) +
            (gu_wq_stride + dn_wq_stride) * 4 + (gu_ws_stride + dn_ws_stride) * 4 + 4 * 1024 * 1024;
        var ref_arena = try ctx.createArena(@max(@as(usize, 16 * 1024 * 1024), ex_need));
        defer ref_arena.deinit();
        const ex_x = try ref_arena.allocTensor(&.{ @intCast(padded_m), @intCast(k) }, .bfloat16);
        const ex_gu_w = try ref_arena.allocTensor(&.{ @intCast(2 * inter), @intCast(k / 8) }, .uint32);
        const ex_gu_s = try ref_arena.allocTensor(&.{ @intCast(2 * inter), @intCast(k / 64) }, .bfloat16);
        const ex_gu_b = try ref_arena.allocTensor(&.{ @intCast(2 * inter), @intCast(k / 64) }, .bfloat16);
        const ex_dn_w = try ref_arena.allocTensor(&.{ @intCast(h), @intCast(inter / 8) }, .uint32);
        const ex_dn_s = try ref_arena.allocTensor(&.{ @intCast(h), @intCast(inter / 64) }, .bfloat16);
        const ex_dn_b = try ref_arena.allocTensor(&.{ @intCast(h), @intCast(inter / 64) }, .bfloat16);
        const ex_both = try ref_arena.allocTensor(&.{ @intCast(padded_m), @intCast(2 * inter) }, .bfloat16);
        const ex_act = try ref_arena.allocTensor(&.{ @intCast(padded_m), @intCast(inter) }, .bfloat16);
        const ex_dn = try ref_arena.allocTensor(&.{ @intCast(padded_m), @intCast(h) }, .bfloat16);

        const ex_x_sl = ex_x.hostSlice(u16).?;
        @memset(ex_x_sl, 0);
        for (0..cnt) |r| {
            const tok: usize = ref.row_map[start + r];
            @memcpy(ex_x_sl[r * k .. (r + 1) * k], x_host[tok * k .. (tok + 1) * k]);
        }
        @memcpy(ex_gu_w.hostSlice(u32).?, gu_w_host[e_idx * gu_wq_stride .. (e_idx + 1) * gu_wq_stride]);
        @memcpy(ex_gu_s.hostSlice(u16).?, gu_s_host[e_idx * gu_ws_stride .. (e_idx + 1) * gu_ws_stride]);
        @memcpy(ex_gu_b.hostSlice(u16).?, gu_b_host[e_idx * gu_ws_stride .. (e_idx + 1) * gu_ws_stride]);
        @memcpy(ex_dn_w.hostSlice(u32).?, dn_w_host[e_idx * dn_wq_stride .. (e_idx + 1) * dn_wq_stride]);
        @memcpy(ex_dn_s.hostSlice(u16).?, dn_s_host[e_idx * dn_ws_stride .. (e_idx + 1) * dn_ws_stride]);
        @memcpy(ex_dn_b.hostSlice(u16).?, dn_b_host[e_idx * dn_ws_stride .. (e_idx + 1) * dn_ws_stride]);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try StockQmmRef.encode(ctx, &enc, ex_x, ex_gu_w, ex_gu_s, ex_gu_b, ex_both, @intCast(padded_m), @intCast(2 * inter), @intCast(k));
        enc.memoryBarrierBuffers();
        _ = try nax_bf16.sigtab_gates.encodeSwigluJoined(ctx.dev, &ctx.pipelines, &enc, .{
            .both = ex_both,
            .sigtab = sigtab,
            .y_out = ex_act,
        });
        enc.memoryBarrierBuffers();
        try StockQmmRef.encode(ctx, &enc, ex_act, ex_dn_w, ex_dn_s, ex_dn_b, ex_dn, @intCast(padded_m), @intCast(h), @intCast(inter));
        enc.end();
        _ = try cb.commitAndWait();

        @memcpy(act_out[start * inter .. end * inter], ex_act.hostSlice(u16).?[0 .. cnt * inter]);
        @memcpy(dn_out[start * h .. end * h], ex_dn.hostSlice(u16).?[0 .. cnt * h]);
    }
}

fn runMoePrefillGate(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.UnsupportedOperation;

    var sigtab_arena = try ctx.createArena(1024 * 1024);
    defer sigtab_arena.deinit();
    const sigtab = try sigtab_arena.allocTensor(&.{mpg.SIGTAB_ELEMS}, .bfloat16);
    nax_bf16.sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..mpg.SIGTAB_ELEMS]);
    const sigtab_host = sigtab.hostSlice(u16).?;

    // ── 1. Route Pack bit-exact CPU oracle across shapes & distributions ────
    std.debug.print("\n[gpu-nax-bf16-moe-prefill] 1. Route pack bit-exact vs CPU oracle (BM=128 <= 1024, BM=64 > 1024, incl. M=18432)...\n", .{});
    const route_ms = [_]usize{ 1, 17, 64, 65, 256, 1024, 1025 };
    const route_es = [_]usize{ 16, 256 };
    for (route_es) |e_cnt| {
        for (route_ms) |m| {
            for ([_]bool{ false, true }) |skewed| {
                const topk: usize = 8;
                const ta = m * topk;
                const nb = (ta + 255) / 256;
                const max_tiles = mpf.maxActiveTilesBound(@intCast(ta), @intCast(e_cnt));
                const policy = mpf.selectCompactTilePolicy(@intCast(m));

                var arena = try ctx.createArena(16 * 1024 * 1024);
                defer arena.deinit();
                const r_inds = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
                const counts = try arena.allocTensor(&.{@intCast(nb * e_cnt)}, .uint32);
                const offsets = try arena.allocTensor(&.{@intCast(nb * e_cnt)}, .uint32);
                const g_tiles = try allocGuardedU32(&arena, &.{ @intCast(max_tiles), 4 });
                const g_tc = try allocGuardedU32(&arena, &.{1});
                const g_inv = try allocGuardedU32(&arena, &.{@intCast(ta)});
                const g_rmap = try allocGuardedU32(&arena, &.{@intCast(ta)});

                fillRoutes(r_inds.hostSlice(u32).?, m, topk, e_cnt, skewed, 0x7001 +% m * 31 +% e_cnt);
                var ref = try buildCpuRouteRef(allocator, r_inds.hostSlice(u32).?, null, e_cnt, topk, policy.bm);
                defer ref.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const plan = try mpf.encodeMoePrefillRoutePack(ctx.dev, &ctx.pipelines, &enc, .{
                    .r_inds = r_inds,
                    .counts = counts,
                    .offsets = offsets,
                    .tiles = g_tiles.view,
                    .tile_count = g_tc.view,
                    .inv_order = g_inv.view,
                    .row_map = g_rmap.view,
                    .num_experts = @intCast(e_cnt),
                    .topk = topk,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqual(@as(u32, @intCast(m)), plan.num_tokens);
                try std.testing.expectEqual(@as(u32, topk), plan.topk);
                try std.testing.expectEqual(@as(u32, @intCast(ta)), plan.total_assignments);
                try std.testing.expectEqual(@as(u32, @intCast(e_cnt)), plan.num_experts);
                try std.testing.expectEqual(max_tiles, plan.max_active_tiles);
                try checkGuardU32(g_tiles.backing, g_tiles.elems);
                try checkGuardU32(g_tc.backing, g_tc.elems);
                try checkGuardU32(g_inv.backing, g_inv.elems);
                try checkGuardU32(g_rmap.backing, g_rmap.elems);

                const got_tc = g_tc.backing.hostSlice(u32).?[0];
                try std.testing.expectEqual(ref.tile_count, got_tc);
                const got_tiles = g_tiles.backing.hostSlice(u32).?;
                for (0..ref.tile_count) |t| {
                    try std.testing.expectEqual(ref.tiles[t][0], got_tiles[t * 4 + 0]);
                    try std.testing.expectEqual(ref.tiles[t][1], got_tiles[t * 4 + 1]);
                    try std.testing.expectEqual(ref.tiles[t][2], got_tiles[t * 4 + 2]);
                    try std.testing.expectEqual(ref.tiles[t][3], got_tiles[t * 4 + 3]);
                }
                try std.testing.expectEqualSlices(u32, ref.inv_order, g_inv.backing.hostSlice(u32).?[0..ta]);
                try std.testing.expectEqualSlices(u32, ref.row_map, g_rmap.backing.hostSlice(u32).?[0..ta]);
            }
        }
    }
    // Guarded route-pack oracle at the largest served chunk (M=18432, E=256, TA=147456, BM=64 bound=2556).
    {
        const m_max: usize = 18432;
        const e_max: usize = 256;
        const topk: usize = 8;
        const ta = m_max * topk;
        const nb = (ta + 255) / 256;
        const max_tiles = mpf.maxActiveTilesBound(@intCast(ta), @intCast(e_max));
        try std.testing.expectEqual(@as(u32, 2556), max_tiles);

        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();
        const r_inds = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
        const counts = try arena.allocTensor(&.{@intCast(nb * e_max)}, .uint32);
        const offsets = try arena.allocTensor(&.{@intCast(nb * e_max)}, .uint32);
        const g_tiles = try allocGuardedU32(&arena, &.{ @intCast(max_tiles), 4 });
        const g_tc = try allocGuardedU32(&arena, &.{1});
        const g_inv = try allocGuardedU32(&arena, &.{@intCast(ta)});
        const g_rmap = try allocGuardedU32(&arena, &.{@intCast(ta)});

        fillRoutes(r_inds.hostSlice(u32).?, m_max, topk, e_max, true, 0x18432_7001);
        var ref = try buildCpuRouteRef(allocator, r_inds.hostSlice(u32).?, null, e_max, topk, mpf.selectCompactTilePolicy(@intCast(m_max)).bm);
        defer ref.deinit(allocator);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const plan = try mpf.encodeMoePrefillRoutePack(ctx.dev, &ctx.pipelines, &enc, .{
            .r_inds = r_inds,
            .counts = counts,
            .offsets = offsets,
            .tiles = g_tiles.view,
            .tile_count = g_tc.view,
            .inv_order = g_inv.view,
            .row_map = g_rmap.view,
            .num_experts = @intCast(e_max),
            .topk = topk,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(max_tiles, plan.max_active_tiles);
        try checkGuardU32(g_tiles.backing, g_tiles.elems);
        try checkGuardU32(g_tc.backing, g_tc.elems);
        try checkGuardU32(g_inv.backing, g_inv.elems);
        try checkGuardU32(g_rmap.backing, g_rmap.elems);

        const got_tc = g_tc.backing.hostSlice(u32).?[0];
        try std.testing.expectEqual(ref.tile_count, got_tc);
        const got_tiles = g_tiles.backing.hostSlice(u32).?;
        for (0..ref.tile_count) |t| {
            try std.testing.expectEqual(ref.tiles[t][0], got_tiles[t * 4 + 0]);
            try std.testing.expectEqual(ref.tiles[t][1], got_tiles[t * 4 + 1]);
            try std.testing.expectEqual(ref.tiles[t][2], got_tiles[t * 4 + 2]);
            try std.testing.expectEqual(ref.tiles[t][3], got_tiles[t * 4 + 3]);
        }
        try std.testing.expectEqualSlices(u32, ref.inv_order, g_inv.backing.hostSlice(u32).?[0..ta]);
        try std.testing.expectEqualSlices(u32, ref.row_map, g_rmap.backing.hostSlice(u32).?[0..ta]);
    }
    std.debug.print("  PASS: 29/29 route-pack cases bit-exact vs CPU counting sort (BM=128 <= 1024, BM=64 > 1024 incl. M=18432).\n", .{});

    // ── 2. Single-Expert Unsplit NAX 0-ULP Proof vs Stock `qmm_t_nax` ───────
    std.debug.print("[gpu-nax-bf16-moe-prefill] 2. Single-expert 0-ULP proof vs Stock qmm_t_nax (M=72)...\n", .{});
    {
        const M1: usize = 72; // >= 65 -> Stock affine_matmul uses unsplit NAX qmm_t_nax
        const K1: usize = 256;
        const I1: usize = 128;
        const H1: usize = 256;
        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M1, K1 }, .bfloat16);
        const gu_w = try arena.allocTensor(&.{ 1, 2 * I1, K1 / 8 }, .uint32);
        const gu_s = try arena.allocTensor(&.{ 1, 2 * I1, K1 / 64 }, .bfloat16);
        const gu_b = try arena.allocTensor(&.{ 1, 2 * I1, K1 / 64 }, .bfloat16);
        const dn_w = try arena.allocTensor(&.{ 1, H1, I1 / 8 }, .uint32);
        const dn_s = try arena.allocTensor(&.{ 1, H1, I1 / 64 }, .bfloat16);
        const dn_b = try arena.allocTensor(&.{ 1, H1, I1 / 64 }, .bfloat16);
        const r_inds = try arena.allocTensor(&.{M1}, .uint32);
        const counts = try arena.allocTensor(&.{1}, .uint32);
        const offsets = try arena.allocTensor(&.{1}, .uint32);
        const tiles = try arena.allocTensor(&.{ @intCast(mpf.maxActiveTilesBound(M1, 1)), 4 }, .uint32);
        const tc = try arena.allocTensor(&.{1}, .uint32);
        const inv = try arena.allocTensor(&.{M1}, .uint32);
        const rmap = try arena.allocTensor(&.{M1}, .uint32);
        const g_act = try allocGuardedBf16(&arena, &.{ M1, I1 });
        const g_dn = try allocGuardedBf16(&arena, &.{ M1, H1 });

        const ref_gu_both = try arena.allocTensor(&.{ M1, 2 * I1 }, .bfloat16);
        const ref_act = try arena.allocTensor(&.{ M1, I1 }, .bfloat16);
        const ref_dn = try arena.allocTensor(&.{ M1, H1 }, .bfloat16);

        fillBf16(x.hostSlice(u16).?, 0x8101, 1.0);
        fillU32(gu_w.hostSlice(u32).?, 0x8102);
        fillBf16(gu_s.hostSlice(u16).?, 0x8103, 0.02);
        fillBf16BiasCenteredQ4(gu_b.hostSlice(u16).?, gu_s.hostSlice(u16).?, 0x8104, 0.05);
        fillU32(dn_w.hostSlice(u32).?, 0x8105);
        fillBf16(dn_s.hostSlice(u16).?, 0x8106, 0.02);
        fillBf16BiasCenteredQ4(dn_b.hostSlice(u16).?, dn_s.hostSlice(u16).?, 0x8107, 0.05);
        @memset(r_inds.hostSlice(u32).?, 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // Candidate compact pipeline
        const plan1 = try mpf.encodeMoePrefillRoutePack(ctx.dev, &ctx.pipelines, &enc, .{
            .r_inds = r_inds,
            .counts = counts,
            .offsets = offsets,
            .tiles = tiles,
            .tile_count = tc,
            .inv_order = inv,
            .row_map = rmap,
            .num_experts = 1,
            .topk = 1,
        });
        enc.memoryBarrierBuffers();
        try mpf.encodeMoeCompactQ4G64GateUpSwiglu(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .w_q = gu_w,
            .w_s = gu_s,
            .w_b = gu_b,
            .tiles = tiles,
            .tile_count = tc,
            .row_map = rmap,
            .sigtab = sigtab,
            .act_out = g_act.view,
            .plan = plan1,
        });
        enc.memoryBarrierBuffers();
        try mpf.encodeMoeCompactQ4G64Down(ctx.dev, &ctx.pipelines, &enc, .{
            .act = g_act.view,
            .w_q = dn_w,
            .w_s = dn_s,
            .w_b = dn_b,
            .tiles = tiles,
            .tile_count = tc,
            .down_out = g_dn.view,
            .plan = plan1,
        });
        // Reference Stock MLX 0.33.0 qmm_t_nax + sigtab SwiGLU + Stock qmm_t_nax
        try StockQmmRef.encode(&ctx, &enc, x, viewSlice(gu_w, &.{ 2 * I1, K1 / 8 }, .uint32), viewSlice(gu_s, &.{ 2 * I1, K1 / 64 }, .bfloat16), viewSlice(gu_b, &.{ 2 * I1, K1 / 64 }, .bfloat16), ref_gu_both, M1, 2 * I1, K1);
        enc.memoryBarrierBuffers();
        _ = try nax_bf16.sigtab_gates.encodeSwigluJoined(ctx.dev, &ctx.pipelines, &enc, .{
            .both = ref_gu_both,
            .sigtab = sigtab,
            .y_out = ref_act,
        });
        enc.memoryBarrierBuffers();
        try StockQmmRef.encode(&ctx, &enc, ref_act, viewSlice(dn_w, &.{ H1, I1 / 8 }, .uint32), viewSlice(dn_s, &.{ H1, I1 / 64 }, .bfloat16), viewSlice(dn_b, &.{ H1, I1 / 64 }, .bfloat16), ref_dn, M1, H1, I1);
        enc.end();
        _ = try cb.commitAndWait();

        try checkGuardBf16(g_act.backing, g_act.elems);
        try checkGuardBf16(g_dn.backing, g_dn.elems);
        try std.testing.expectEqualSlices(u16, ref_act.hostSlice(u16).?[0 .. M1 * I1], g_act.backing.hostSlice(u16).?[0 .. M1 * I1]);
        try std.testing.expectEqualSlices(u16, ref_dn.hostSlice(u16).?[0 .. M1 * H1], g_dn.backing.hostSlice(u16).?[0 .. M1 * H1]);
        std.debug.print("  PASS: 0/9,216 act bits and 0/18,432 down bits differ vs Stock qmm_t_nax!\n", .{});
    }

    // ── 3. Multi-Expert End-to-End 0-ULP Parity + Determinism + 7/7 Mutant Kills ──
    std.debug.print("[gpu-nax-bf16-moe-prefill] 3. Multi-expert 0-ULP parity vs per-expert Stock qmm_t_nax, determinism, and 7/7 mutant kills...\n", .{});
    {
        const E2: usize = 16;
        const K2: usize = 256;
        const I2: usize = 128;
        const H2: usize = 256;
        const TOPK: usize = 8;
        const ms2 = [_]usize{ 1, 17, 64, 65, 130, 270, mpf.COMPACT_BM128_MAX_TOKENS, mpf.COMPACT_BM128_MAX_TOKENS + 1 };

        var w_arena = try ctx.createArena(64 * 1024 * 1024);
        defer w_arena.deinit();
        const gu_w = try w_arena.allocTensor(&.{ E2, 2 * I2, K2 / 8 }, .uint32);
        const gu_s = try w_arena.allocTensor(&.{ E2, 2 * I2, K2 / 64 }, .bfloat16);
        const gu_b = try w_arena.allocTensor(&.{ E2, 2 * I2, K2 / 64 }, .bfloat16);
        const dn_w = try w_arena.allocTensor(&.{ E2, H2, I2 / 8 }, .uint32);
        const dn_s = try w_arena.allocTensor(&.{ E2, H2, I2 / 64 }, .bfloat16);
        const dn_b = try w_arena.allocTensor(&.{ E2, H2, I2 / 64 }, .bfloat16);
        fillU32(gu_w.hostSlice(u32).?, 0x9101);
        fillBf16(gu_s.hostSlice(u16).?, 0x9102, 0.02);
        fillBf16BiasCenteredQ4(gu_b.hostSlice(u16).?, gu_s.hostSlice(u16).?, 0x9103, 0.04);
        fillU32(dn_w.hostSlice(u32).?, 0x9104);
        fillBf16(dn_s.hostSlice(u16).?, 0x9105, 0.02);
        fillBf16BiasCenteredQ4(dn_b.hostSlice(u16).?, dn_s.hostSlice(u16).?, 0x9106, 0.04);

        var total_act_checked: usize = 0;
        var total_dn_checked: usize = 0;

        for (ms2) |m| {
            const ta = m * TOPK;
            const nb = (ta + 255) / 256;
            const max_tiles = mpf.maxActiveTilesBound(@intCast(ta), E2);

            var arena = try ctx.createArena(64 * 1024 * 1024);
            defer arena.deinit();
            const x = try arena.allocTensor(&.{ @intCast(m), K2 }, .bfloat16);
            const r_inds = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
            const scores = try arena.allocTensor(&.{@intCast(ta)}, .bfloat16);
            const shared_down = try arena.allocTensor(&.{ @intCast(m), H2 }, .bfloat16);
            const gate_logit = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
            const counts = try arena.allocTensor(&.{@intCast(nb * E2)}, .uint32);
            const offsets = try arena.allocTensor(&.{@intCast(nb * E2)}, .uint32);
            const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
            const tc = try arena.allocTensor(&.{1}, .uint32);
            const inv = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
            const rmap = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
            const g_act = try allocGuardedBf16(&arena, &.{ @intCast(ta), I2 });
            const g_dn = try allocGuardedBf16(&arena, &.{ @intCast(ta), H2 });
            const g_y_plain = try allocGuardedBf16(&arena, &.{ @intCast(m), H2 });
            const g_y_shared = try allocGuardedBf16(&arena, &.{ @intCast(m), H2 });

            fillBf16(x.hostSlice(u16).?, 0x9201 +% m, 1.0);
            fillRoutes(r_inds.hostSlice(u32).?, m, TOPK, E2, true, 0x9202 +% m);
            fillBf16(scores.hostSlice(u16).?, 0x9203 +% m, 0.25);
            fillBf16(shared_down.hostSlice(u16).?, 0x9204 +% m, 0.8);
            fillBf16(gate_logit.hostSlice(u16).?, 0x9205 +% m, 1.5);

            var ref = try buildCpuRouteRef(allocator, r_inds.hostSlice(u32).?, scores.hostSlice(u16).?, E2, TOPK, mpf.selectCompactTilePolicy(@intCast(m)).bm);
            defer ref.deinit(allocator);

            const runPipeline = struct {
                fn go(
                    c: *qs.Context,
                    r_inds_t: qs.Tensor,
                    counts_t: qs.Tensor,
                    offsets_t: qs.Tensor,
                    tiles_t: qs.Tensor,
                    tc_t: qs.Tensor,
                    inv_t: qs.Tensor,
                    rmap_t: qs.Tensor,
                    x_t: qs.Tensor,
                    gu_w_t: qs.Tensor,
                    gu_s_t: qs.Tensor,
                    gu_b_t: qs.Tensor,
                    dn_w_t: qs.Tensor,
                    dn_s_t: qs.Tensor,
                    dn_b_t: qs.Tensor,
                    sig_t: qs.Tensor,
                    scores_t: qs.Tensor,
                    sh_t: qs.Tensor,
                    gl_t: qs.Tensor,
                    act_t: qs.Tensor,
                    dn_t: qs.Tensor,
                    y_plain_t: qs.Tensor,
                    y_shared_t: qs.Tensor,
                ) !mpf.MoePrefillRoutePlan {
                    var cb_p = try c.beginCommandBuffer(true);
                    var enc_p = try cb_p.beginCompute();
                    const plan_p = try mpf.encodeMoePrefillRoutePack(c.dev, &c.pipelines, &enc_p, .{
                        .r_inds = r_inds_t,
                        .counts = counts_t,
                        .offsets = offsets_t,
                        .tiles = tiles_t,
                        .tile_count = tc_t,
                        .inv_order = inv_t,
                        .row_map = rmap_t,
                        .num_experts = E2,
                        .topk = TOPK,
                    });
                    enc_p.memoryBarrierBuffers();
                    try mpf.encodeMoeCompactQ4G64GateUpSwiglu(c.dev, &c.pipelines, &enc_p, .{
                        .x = x_t,
                        .w_q = gu_w_t,
                        .w_s = gu_s_t,
                        .w_b = gu_b_t,
                        .tiles = tiles_t,
                        .tile_count = tc_t,
                        .row_map = rmap_t,
                        .sigtab = sig_t,
                        .act_out = act_t,
                        .plan = plan_p,
                    });
                    enc_p.memoryBarrierBuffers();
                    try mpf.encodeMoeCompactQ4G64Down(c.dev, &c.pipelines, &enc_p, .{
                        .act = act_t,
                        .w_q = dn_w_t,
                        .w_s = dn_s_t,
                        .w_b = dn_b_t,
                        .tiles = tiles_t,
                        .tile_count = tc_t,
                        .down_out = dn_t,
                        .plan = plan_p,
                    });
                    enc_p.memoryBarrierBuffers();
                    try mpf.encodeMoeGatherReduce(c.dev, &c.pipelines, &enc_p, .{
                        .down_out = dn_t,
                        .inv_order = inv_t,
                        .scores = scores_t,
                        .shared = null,
                        .y_out = y_plain_t,
                        .plan = plan_p,
                    });
                    try mpf.encodeMoeGatherReduce(c.dev, &c.pipelines, &enc_p, .{
                        .down_out = dn_t,
                        .inv_order = inv_t,
                        .scores = scores_t,
                        .shared = .{ .shared_down = sh_t, .gate_logit = gl_t, .sigtab = sig_t },
                        .y_out = y_shared_t,
                        .plan = plan_p,
                    });
                    enc_p.end();
                    _ = try cb_p.commitAndWait();
                    return plan_p;
                }
            }.go;

            const plan2 = try runPipeline(&ctx, r_inds, counts, offsets, tiles, tc, inv, rmap, x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, sigtab, scores, shared_down, gate_logit, g_act.view, g_dn.view, g_y_plain.view, g_y_shared.view);
            try checkGuardBf16(g_act.backing, g_act.elems);
            try checkGuardBf16(g_dn.backing, g_dn.elems);
            try checkGuardBf16(g_y_plain.backing, g_y_plain.elems);
            try checkGuardBf16(g_y_shared.backing, g_y_shared.elems);

            const gpu_ref_act = try allocator.alloc(u16, ta * I2);
            defer allocator.free(gpu_ref_act);
            const gpu_ref_dn = try allocator.alloc(u16, ta * H2);
            defer allocator.free(gpu_ref_dn);
            try stockPerExpertRef(&ctx, sigtab, &ref, x.hostSlice(u16).?, .{ .w = gu_w, .s = gu_s, .b = gu_b }, .{ .w = dn_w, .s = dn_s, .b = dn_b }, K2, I2, H2, gpu_ref_act, gpu_ref_dn);

            const got_act = g_act.backing.hostSlice(u16).?[0 .. ta * I2];
            const got_dn = g_dn.backing.hostSlice(u16).?[0 .. ta * H2];
            try std.testing.expectEqualSlices(u16, gpu_ref_act, got_act);
            try std.testing.expectEqualSlices(u16, gpu_ref_dn, got_dn);
            total_act_checked += ta * I2;
            total_dn_checked += ta * H2;

            const cpu_y_plain = try allocator.alloc(u16, m * H2);
            defer allocator.free(cpu_y_plain);
            const cpu_y_shared = try allocator.alloc(u16, m * H2);
            defer allocator.free(cpu_y_shared);
            cpuGatherReduceExact(got_dn, ref.inv_order, scores.hostSlice(u16).?, null, null, null, m, H2, TOPK, cpu_y_plain);
            cpuGatherReduceExact(got_dn, ref.inv_order, scores.hostSlice(u16).?, shared_down.hostSlice(u16).?, gate_logit.hostSlice(u16).?, sigtab_host, m, H2, TOPK, cpu_y_shared);
            try std.testing.expectEqualSlices(u16, cpu_y_plain, g_y_plain.backing.hostSlice(u16).?[0 .. m * H2]);
            try std.testing.expectEqualSlices(u16, cpu_y_shared, g_y_shared.backing.hostSlice(u16).?[0 .. m * H2]);

            // Determinism + 6/6 Mutant kills (3 input flips + 2 BM=128 live store mutants here, plus BM=64 mutant at M=1025)
            if (m == 65) {
                const snap_act = try allocator.dupe(u16, got_act);
                defer allocator.free(snap_act);
                const snap_dn = try allocator.dupe(u16, got_dn);
                defer allocator.free(snap_dn);
                const snap_shared = try allocator.dupe(u16, g_y_shared.backing.hostSlice(u16).?[0 .. m * H2]);
                defer allocator.free(snap_shared);
                for (0..2) |_| {
                    _ = try runPipeline(&ctx, r_inds, counts, offsets, tiles, tc, inv, rmap, x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, sigtab, scores, shared_down, gate_logit, g_act.view, g_dn.view, g_y_plain.view, g_y_shared.view);
                    try std.testing.expectEqualSlices(u16, snap_shared, g_y_shared.backing.hostSlice(u16).?[0 .. m * H2]);
                }

                // Mutant 1: perturb gu_s[0]
                const gu_s_sl = gu_s.hostSlice(u16).?;
                const orig_gu_s = gu_s_sl[0];
                gu_s_sl[0] = f32ToBf16Bits(bf16BitsToF32(orig_gu_s) + 0.5);
                _ = try runPipeline(&ctx, r_inds, counts, offsets, tiles, tc, inv, rmap, x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, sigtab, scores, shared_down, gate_logit, g_act.view, g_dn.view, g_y_plain.view, g_y_shared.view);
                gu_s_sl[0] = orig_gu_s;
                try std.testing.expect(!std.mem.eql(u16, snap_shared, g_y_shared.backing.hostSlice(u16).?[0 .. m * H2]));

                // Mutant 2: perturb dn_s[0]
                const dn_s_sl = dn_s.hostSlice(u16).?;
                const orig_dn_s = dn_s_sl[0];
                dn_s_sl[0] = f32ToBf16Bits(bf16BitsToF32(orig_dn_s) + 0.5);
                _ = try runPipeline(&ctx, r_inds, counts, offsets, tiles, tc, inv, rmap, x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, sigtab, scores, shared_down, gate_logit, g_act.view, g_dn.view, g_y_plain.view, g_y_shared.view);
                dn_s_sl[0] = orig_dn_s;
                try std.testing.expect(!std.mem.eql(u16, snap_shared, g_y_shared.backing.hostSlice(u16).?[0 .. m * H2]));

                // Mutant 3: perturb gate_logit[0]
                const gl_sl = gate_logit.hostSlice(u16).?;
                const orig_gl = gl_sl[0];
                gl_sl[0] = f32ToBf16Bits(bf16BitsToF32(orig_gl) + 4.0);
                _ = try runPipeline(&ctx, r_inds, counts, offsets, tiles, tc, inv, rmap, x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, sigtab, scores, shared_down, gate_logit, g_act.view, g_dn.view, g_y_plain.view, g_y_shared.view);
                gl_sl[0] = orig_gl;
                try std.testing.expect(!std.mem.eql(u16, snap_shared, g_y_shared.backing.hostSlice(u16).?[0 .. m * H2]));

                // Restore clean state before live shader mutants 4 & 5.
                _ = try runPipeline(&ctx, r_inds, counts, offsets, tiles, tc, inv, rmap, x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, sigtab, scores, shared_down, gate_logit, g_act.view, g_dn.view, g_y_plain.view, g_y_shared.view);

                // Mutant 4 (live shader): truncating BF16 `act` store in `compact_q4_g64_gateup_swiglu_bm128` —
                // max_ulp == 1 (would slip past `<= 1 ULP`), killed by exact 0-ULP `expectEqualSlices`!
                {
                    const orig_b = mpf.GATEUP_SWIGLU_BM128_BUNDLE;
                    const lanes = [_]struct { old: []const u8, new: []const u8 }{
                        .{ .old = "bfloat(a0 * bfloat(u4[0]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a0) * float(bfloat(u4[0]))) >> 16))" },
                        .{ .old = "bfloat(a1 * bfloat(u4[1]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a1) * float(bfloat(u4[1]))) >> 16))" },
                        .{ .old = "bfloat(a2 * bfloat(u4[2]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a2) * float(bfloat(u4[2]))) >> 16))" },
                        .{ .old = "bfloat(a3 * bfloat(u4[3]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a3) * float(bfloat(u4[3]))) >> 16))" },
                    };
                    var cur_msl = try allocator.dupe(u8, orig_b.msl_source.?);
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
                    try mpf.encodeMoeCompactQ4G64GateUpSwigluBundle(ctx.dev, &mut_cache, &enc_m, .{
                        .fn_name_z = orig_b.fn_name_z,
                        .msl_source = cur_msl,
                        .math_mode = orig_b.math_mode,
                    }, .{
                        .x = x,
                        .w_q = gu_w,
                        .w_s = gu_s,
                        .w_b = gu_b,
                        .tiles = tiles,
                        .tile_count = tc,
                        .row_map = rmap,
                        .sigtab = sigtab,
                        .act_out = g_act.view,
                        .plan = plan2,
                    });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                    var diffs: usize = 0;
                    var max_u: u32 = 0;
                    for (snap_act, g_act.backing.hostSlice(u16).?[0 .. ta * I2]) |a, b| {
                        if (a != b) {
                            diffs += 1;
                            max_u = @max(max_u, bf16UlpDiff(a, b));
                        }
                    }
                    std.debug.print("  Mutant 4 (truncating BF16 act store): act_diffs={d}/{d}, max_ulp={d}\n", .{ diffs, ta * I2, max_u });
                    try std.testing.expect(diffs > 0 and max_u == 1);
                }

                // Mutant 5 (live shader): truncating BF16 `down_out` store in `compact_q4_g64_down_bm128` —
                // max_ulp == 1 (would slip past `<= 1 ULP`), killed by exact 0-ULP `expectEqualSlices`!
                {
                    // Restore clean `g_act` so Mutant 5 isolates `compact_q4_g64_down_bm128` only.
                    @memcpy(g_act.backing.hostSlice(u16).?[0 .. ta * I2], snap_act);
                    const orig_b = mpf.DOWN_BM128_BUNDLE;
                    const lanes = [_]struct { old: []const u8, new: []const u8 }{
                        .{ .old = "bfloat(v0[0])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[0]) >> 16))" },
                        .{ .old = "bfloat(v0[1])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[1]) >> 16))" },
                        .{ .old = "bfloat(v0[2])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[2]) >> 16))" },
                        .{ .old = "bfloat(v0[3])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[3]) >> 16))" },
                        .{ .old = "bfloat(v1[0])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[0]) >> 16))" },
                        .{ .old = "bfloat(v1[1])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[1]) >> 16))" },
                        .{ .old = "bfloat(v1[2])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[2]) >> 16))" },
                        .{ .old = "bfloat(v1[3])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[3]) >> 16))" },
                    };
                    var cur_msl = try allocator.dupe(u8, orig_b.msl_source.?);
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
                    try mpf.encodeMoeCompactQ4G64DownBundle(ctx.dev, &mut_cache, &enc_m, .{
                        .fn_name_z = orig_b.fn_name_z,
                        .msl_source = cur_msl,
                        .math_mode = orig_b.math_mode,
                    }, .{
                        .act = g_act.view,
                        .w_q = dn_w,
                        .w_s = dn_s,
                        .w_b = dn_b,
                        .tiles = tiles,
                        .tile_count = tc,
                        .down_out = g_dn.view,
                        .plan = plan2,
                    });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                    var diffs: usize = 0;
                    var max_u: u32 = 0;
                    for (snap_dn, g_dn.backing.hostSlice(u16).?[0 .. ta * H2]) |a, b| {
                        if (a != b) {
                            diffs += 1;
                            max_u = @max(max_u, bf16UlpDiff(a, b));
                        }
                    }
                    std.debug.print("  Mutant 5 (truncating BF16 down BM=128 store): dn_diffs={d}/{d}, max_ulp={d}\n", .{ diffs, ta * H2, max_u });
                    try std.testing.expect(diffs > 0 and max_u == 1);
                }
            }
            if (m == mpf.COMPACT_BM128_MAX_TOKENS + 1) {
                const snap_act = try allocator.dupe(u16, got_act);
                defer allocator.free(snap_act);
                const snap_dn = try allocator.dupe(u16, got_dn);
                defer allocator.free(snap_dn);

                // Mutant 6 (live shader): truncating BF16 `act` store in `compact_q4_g64_gateup_swiglu` (BM=64)
                // on the > COMPACT_BM128_MAX_TOKENS side of the border.
                {
                    const orig_b = mpf.GATEUP_SWIGLU_BUNDLE;
                    const lanes = [_]struct { old: []const u8, new: []const u8 }{
                        .{ .old = "bfloat(a0 * bfloat(u4[0]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a0) * float(bfloat(u4[0]))) >> 16))" },
                        .{ .old = "bfloat(a1 * bfloat(u4[1]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a1) * float(bfloat(u4[1]))) >> 16))" },
                        .{ .old = "bfloat(a2 * bfloat(u4[2]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a2) * float(bfloat(u4[2]))) >> 16))" },
                        .{ .old = "bfloat(a3 * bfloat(u4[3]))", .new = "as_type<bfloat>(ushort(as_type<uint>(float(a3) * float(bfloat(u4[3]))) >> 16))" },
                    };
                    var cur_msl = try allocator.dupe(u8, orig_b.msl_source.?);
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
                    try mpf.encodeMoeCompactQ4G64GateUpSwigluBundle(ctx.dev, &mut_cache, &enc_m, .{
                        .fn_name_z = orig_b.fn_name_z,
                        .msl_source = cur_msl,
                        .math_mode = orig_b.math_mode,
                    }, .{
                        .x = x,
                        .w_q = gu_w,
                        .w_s = gu_s,
                        .w_b = gu_b,
                        .tiles = tiles,
                        .tile_count = tc,
                        .row_map = rmap,
                        .sigtab = sigtab,
                        .act_out = g_act.view,
                        .plan = plan2,
                    });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                    var diffs: usize = 0;
                    var max_u: u32 = 0;
                    for (snap_act, g_act.backing.hostSlice(u16).?[0 .. ta * I2]) |a, b| {
                        if (a != b) {
                            diffs += 1;
                            max_u = @max(max_u, bf16UlpDiff(a, b));
                        }
                    }
                    std.debug.print("  Mutant 6 (truncating BF16 gateup BM=64 store, M={d}): act_diffs={d}/{d}, max_ulp={d}\n", .{ m, diffs, ta * I2, max_u });
                    try std.testing.expect(diffs > 0 and max_u == 1);
                }

                // Mutant 7 (live shader): truncating BF16 `down_out` store in `compact_q4_g64_down` (BM=64)
                // on the > COMPACT_BM128_MAX_TOKENS side of the border.
                {
                    @memcpy(g_act.backing.hostSlice(u16).?[0 .. ta * I2], snap_act);
                    const orig_b = mpf.DOWN_BUNDLE;
                    const lanes = [_]struct { old: []const u8, new: []const u8 }{
                        .{ .old = "bfloat(v0[0])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[0]) >> 16))" },
                        .{ .old = "bfloat(v0[1])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[1]) >> 16))" },
                        .{ .old = "bfloat(v0[2])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[2]) >> 16))" },
                        .{ .old = "bfloat(v0[3])", .new = "as_type<bfloat>(ushort(as_type<uint>(v0[3]) >> 16))" },
                        .{ .old = "bfloat(v1[0])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[0]) >> 16))" },
                        .{ .old = "bfloat(v1[1])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[1]) >> 16))" },
                        .{ .old = "bfloat(v1[2])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[2]) >> 16))" },
                        .{ .old = "bfloat(v1[3])", .new = "as_type<bfloat>(ushort(as_type<uint>(v1[3]) >> 16))" },
                    };
                    var cur_msl = try allocator.dupe(u8, orig_b.msl_source.?);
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
                    try mpf.encodeMoeCompactQ4G64DownBundle(ctx.dev, &mut_cache, &enc_m, .{
                        .fn_name_z = orig_b.fn_name_z,
                        .msl_source = cur_msl,
                        .math_mode = orig_b.math_mode,
                    }, .{
                        .act = g_act.view,
                        .w_q = dn_w,
                        .w_s = dn_s,
                        .w_b = dn_b,
                        .tiles = tiles,
                        .tile_count = tc,
                        .down_out = g_dn.view,
                        .plan = plan2,
                    });
                    enc_m.end();
                    _ = try cb_m.commitAndWait();
                    var diffs: usize = 0;
                    var max_u: u32 = 0;
                    for (snap_dn, g_dn.backing.hostSlice(u16).?[0 .. ta * H2]) |a, b| {
                        if (a != b) {
                            diffs += 1;
                            max_u = @max(max_u, bf16UlpDiff(a, b));
                        }
                    }
                    std.debug.print("  Mutant 7 (truncating BF16 down BM=64 store, M={d}): dn_diffs={d}/{d}, max_ulp={d}\n", .{ m, diffs, ta * H2, max_u });
                    try std.testing.expect(diffs > 0 and max_u == 1);
                }
            }
        }

        // Canceling-sums 0-ULP check on BOTH BM=128 (M=65) and BM=64 (M=1025) so any wrong K-order shows.
        for ([_]usize{ 65, mpf.COMPACT_BM128_MAX_TOKENS + 1 }) |m_can| {
            const ta = m_can * TOPK;
            const nb = (ta + 255) / 256;
            const max_tiles = mpf.maxActiveTilesBound(@intCast(ta), E2);

            var arena = try ctx.createArena(64 * 1024 * 1024);
            defer arena.deinit();
            const x = try arena.allocTensor(&.{ @intCast(m_can), K2 }, .bfloat16);
            const r_inds = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
            const counts = try arena.allocTensor(&.{@intCast(nb * E2)}, .uint32);
            const offsets = try arena.allocTensor(&.{@intCast(nb * E2)}, .uint32);
            const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
            const tc = try arena.allocTensor(&.{1}, .uint32);
            const inv = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
            const rmap = try arena.allocTensor(&.{@intCast(ta)}, .uint32);
            const g_act = try allocGuardedBf16(&arena, &.{ @intCast(ta), I2 });
            const g_dn = try allocGuardedBf16(&arena, &.{ @intCast(ta), H2 });

            // Large opposing halves (+64 on k < K2/2, -64 on k >= K2/2) plus small residual so K-order matters.
            const x_sl = x.hostSlice(u16).?;
            for (0..m_can) |row| {
                for (0..K2) |col| {
                    const big: f32 = if (col < K2 / 2) 64.0 else -64.0;
                    const r = splitmix64Next(0xCA0CE1 +% m_can, @as(u64, @intCast(row * K2 + col)) + 1);
                    const eps: f32 = (@as(f32, @floatFromInt(r & 0xFF)) / 255.0 - 0.5) * 0.25;
                    x_sl[row * K2 + col] = f32ToBf16Bits(big + eps);
                }
            }
            fillRoutes(r_inds.hostSlice(u32).?, m_can, TOPK, E2, true, 0xCA0CE2 +% m_can);

            var ref = try buildCpuRouteRef(allocator, r_inds.hostSlice(u32).?, null, E2, TOPK, mpf.selectCompactTilePolicy(@intCast(m_can)).bm);
            defer ref.deinit(allocator);

            var cb_c = try ctx.beginCommandBuffer(true);
            var enc_c = try cb_c.beginCompute();
            const plan_c = try mpf.encodeMoePrefillRoutePack(ctx.dev, &ctx.pipelines, &enc_c, .{
                .r_inds = r_inds,
                .counts = counts,
                .offsets = offsets,
                .tiles = tiles,
                .tile_count = tc,
                .inv_order = inv,
                .row_map = rmap,
                .num_experts = E2,
                .topk = TOPK,
            });
            enc_c.memoryBarrierBuffers();
            try mpf.encodeMoeCompactQ4G64GateUpSwiglu(ctx.dev, &ctx.pipelines, &enc_c, .{
                .x = x,
                .w_q = gu_w,
                .w_s = gu_s,
                .w_b = gu_b,
                .tiles = tiles,
                .tile_count = tc,
                .row_map = rmap,
                .sigtab = sigtab,
                .act_out = g_act.view,
                .plan = plan_c,
            });
            enc_c.memoryBarrierBuffers();
            try mpf.encodeMoeCompactQ4G64Down(ctx.dev, &ctx.pipelines, &enc_c, .{
                .act = g_act.view,
                .w_q = dn_w,
                .w_s = dn_s,
                .w_b = dn_b,
                .tiles = tiles,
                .tile_count = tc,
                .down_out = g_dn.view,
                .plan = plan_c,
            });
            enc_c.end();
            _ = try cb_c.commitAndWait();

            const gpu_ref_act = try allocator.alloc(u16, ta * I2);
            defer allocator.free(gpu_ref_act);
            const gpu_ref_dn = try allocator.alloc(u16, ta * H2);
            defer allocator.free(gpu_ref_dn);
            try stockPerExpertRef(&ctx, sigtab, &ref, x_sl, .{ .w = gu_w, .s = gu_s, .b = gu_b }, .{ .w = dn_w, .s = dn_s, .b = dn_b }, K2, I2, H2, gpu_ref_act, gpu_ref_dn);
            try std.testing.expectEqualSlices(u16, gpu_ref_act, g_act.backing.hostSlice(u16).?[0 .. ta * I2]);
            try std.testing.expectEqualSlices(u16, gpu_ref_dn, g_dn.backing.hostSlice(u16).?[0 .. ta * H2]);
            try checkGuardBf16(g_act.backing, g_act.elems);
            try checkGuardBf16(g_dn.backing, g_dn.elems);
        }
        std.debug.print("  PASS: {d}/{d} multi-expert shapes + canceling sums (M=65, 1025) 0-ULP exact vs Stock qmm_t_nax (0/{d} act bits, 0/{d} down bits, 0-ULP gather-reduce), 3x determinism, 7/7 mutants killed.\n", .{ ms2.len, ms2.len, total_act_checked, total_dn_checked });
    }

    // ── 4. Paired A/B/B/A Hardware GPU Sweep on Qwen4-35B-A3B-oQ4e Geometry ──
    std.debug.print("[gpu-nax-bf16-moe-prefill] 4. Paired A/B/B/A sweep (E=256, K=2048, I=512, H=2048, TOPK=8):\n", .{});
    {
        const E_Q: usize = 256;
        const K_Q: usize = 2048;
        const I_Q: usize = 512;
        const H_Q: usize = 2048;
        const TOPK_Q: usize = 8;
        const MAX_M: usize = 4096;
        const MAX_TA: usize = MAX_M * TOPK_Q;
        const MAX_NB: usize = (MAX_TA + 255) / 256;
        const MAX_TILES: usize = mpf.maxActiveTilesBound(MAX_TA, E_Q);

        var arena = try ctx.createArena(1536 * 1024 * 1024);
        defer arena.deinit();

        const x_all = try arena.allocTensor(&.{ MAX_M, K_Q }, .bfloat16);
        const gu_w = try arena.allocTensor(&.{ E_Q, 2 * I_Q, K_Q / 8 }, .uint32);
        const gu_s = try arena.allocTensor(&.{ E_Q, 2 * I_Q, K_Q / 64 }, .bfloat16);
        const gu_b = try arena.allocTensor(&.{ E_Q, 2 * I_Q, K_Q / 64 }, .bfloat16);
        const dn_w = try arena.allocTensor(&.{ E_Q, H_Q, I_Q / 8 }, .uint32);
        const dn_s = try arena.allocTensor(&.{ E_Q, H_Q, I_Q / 64 }, .bfloat16);
        const dn_b = try arena.allocTensor(&.{ E_Q, H_Q, I_Q / 64 }, .bfloat16);
        const sh_down_all = try arena.allocTensor(&.{ MAX_M, H_Q }, .bfloat16);
        const gate_logit_all = try arena.allocTensor(&.{MAX_M}, .bfloat16);
        const r_inds_all = try arena.allocTensor(&.{MAX_TA}, .uint32);
        const scores_all = try arena.allocTensor(&.{MAX_TA}, .bfloat16);

        fillBf16(x_all.hostSlice(u16).?, 0xA001, 0.8);
        fillU32(gu_w.hostSlice(u32).?, 0xA002);
        fillBf16(gu_s.hostSlice(u16).?, 0xA003, 0.01);
        fillBf16BiasCenteredQ4(gu_b.hostSlice(u16).?, gu_s.hostSlice(u16).?, 0xA004, 0.02);
        fillU32(dn_w.hostSlice(u32).?, 0xA005);
        fillBf16(dn_s.hostSlice(u16).?, 0xA006, 0.01);
        fillBf16BiasCenteredQ4(dn_b.hostSlice(u16).?, dn_s.hostSlice(u16).?, 0xA007, 0.02);
        fillBf16(sh_down_all.hostSlice(u16).?, 0xA008, 0.6);
        fillBf16(gate_logit_all.hostSlice(u16).?, 0xA009, 1.2);
        fillBf16(scores_all.hostSlice(u16).?, 0xA00A, 0.2);

        // Candidate B scratch
        const b_counts = try arena.allocTensor(&.{MAX_NB * E_Q}, .uint32);
        const b_offsets = try arena.allocTensor(&.{MAX_NB * E_Q}, .uint32);
        const b_tiles = try arena.allocTensor(&.{ @intCast(MAX_TILES), 4 }, .uint32);
        const b_tc = try arena.allocTensor(&.{1}, .uint32);
        const b_inv = try arena.allocTensor(&.{MAX_TA}, .uint32);
        const b_rmap = try arena.allocTensor(&.{MAX_TA}, .uint32);
        const b_act = try arena.allocTensor(&.{ MAX_TA, I_Q }, .bfloat16);
        const b_dn = try arena.allocTensor(&.{ MAX_TA, H_Q }, .bfloat16);
        const b_y = try arena.allocTensor(&.{ MAX_M, H_Q }, .bfloat16);

        // Baseline A scratch (served qwen4 .q4_g64 prefill path)
        const a_offs = try arena.allocTensor(&.{E_Q + 1}, .uint32);
        const a_toks = try arena.allocTensor(&.{MAX_TA}, .uint32);
        const a_id_toks = try arena.allocTensor(&.{MAX_TA}, .uint32);
        const a_rws = try arena.allocTensor(&.{MAX_TA}, .float32);
        const a_y1 = try arena.allocTensor(&.{ MAX_TA, 2 * I_Q }, .bfloat16);
        const a_mid = try arena.allocTensor(&.{ MAX_TA, I_Q }, .bfloat16);
        const a_y2_acc = try arena.allocTensor(&.{ MAX_M, H_Q }, .int32);
        const a_y2_hi = try arena.allocTensor(&.{ MAX_M, H_Q }, .int32);
        const a_y2_ovf = try arena.allocTensor(&.{1}, .uint32);
        const a_y2_rovf = try arena.allocTensor(&.{(MAX_M + 31) / 32}, .uint32);
        const a_y2_bf16 = try arena.allocTensor(&.{ MAX_M, H_Q }, .bfloat16);
        const a_sg_sig = try arena.allocTensor(&.{MAX_M}, .bfloat16);
        const a_sh_gated = try arena.allocTensor(&.{ MAX_M, H_Q }, .bfloat16);
        const a_y = try arena.allocTensor(&.{ MAX_M, H_Q }, .bfloat16);

        const w1_a: nax_bf16.moe_dispatch.MoeWeightSpec = .{ .mlx_q4_g64 = .{
            .qweight = viewSlice(gu_w, &.{ E_Q * 2 * I_Q, K_Q / 8 }, .uint32),
            .scales = viewSlice(gu_s, &.{ E_Q * 2 * I_Q, K_Q / 64 }, .bfloat16),
            .biases = viewSlice(gu_b, &.{ E_Q * 2 * I_Q, K_Q / 64 }, .bfloat16),
        } };
        const w2_a: nax_bf16.moe_dispatch.MoeWeightSpec = .{ .mlx_q4_g64 = .{
            .qweight = viewSlice(dn_w, &.{ E_Q * H_Q, I_Q / 8 }, .uint32),
            .scales = viewSlice(dn_s, &.{ E_Q * H_Q, I_Q / 64 }, .bfloat16),
            .biases = viewSlice(dn_b, &.{ E_Q * H_Q, I_Q / 64 }, .bfloat16),
        } };

        if (run_timing) try harness.initSpeedGate();
        var speed_done = false;
        defer if (run_timing and !speed_done) harness.unwindSpeedGate();

        const sweep_ms = [_]usize{ 64, 256, 512, 1024, 2048, 4096 };
        var speed_gate: harness.SpeedGate = .{};
        for (sweep_ms) |m| {
            const mi: i32 = @intCast(m);
            const ta = m * TOPK_Q;
            const tai: i32 = @intCast(ta);
            const nb = (ta + 255) / 256;
            const max_tiles = mpf.maxActiveTilesBound(@intCast(ta), E_Q);

            fillRoutes(r_inds_all.hostSlice(u32).?[0..ta], m, TOPK_Q, E_Q, false, 0xB001 +% m);
            var ref = try buildCpuRouteRef(allocator, r_inds_all.hostSlice(u32).?[0..ta], scores_all.hostSlice(u16).?[0..ta], E_Q, TOPK_Q, mpf.selectCompactTilePolicy(@intCast(m)).bm);
            defer ref.deinit(allocator);

            @memcpy(a_offs.hostSlice(u32).?[0 .. E_Q + 1], ref.expert_offsets);
            @memcpy(a_toks.hostSlice(u32).?[0..ta], ref.sorted_tokens);
            @memcpy(a_id_toks.hostSlice(u32).?[0..ta], ref.sorted_id_tokens);
            @memcpy(a_rws.hostSlice(f32).?[0..ta], ref.sorted_weights_f32);

            const x_v = viewSlice(x_all, &.{ mi, K_Q }, .bfloat16);
            const sh_v = viewSlice(sh_down_all, &.{ mi, H_Q }, .bfloat16);
            const gl_v = viewSlice(gate_logit_all, &.{mi}, .bfloat16);
            const ri_v = viewSlice(r_inds_all, &.{tai}, .uint32);
            const sc_v = viewSlice(scores_all, &.{tai}, .bfloat16);

            const MoePairCtx = struct {
                ctx: *qs.Context,
                m_u: usize,
                ta_u: usize,
                nb_u: usize,
                max_mt: u32,
                mt_u: u32,
                xv: qs.Tensor,
                shv: qs.Tensor,
                glv: qs.Tensor,
                riv: qs.Tensor,
                scv: qs.Tensor,
                w1: nax_bf16.moe_dispatch.MoeWeightSpec,
                w2: nax_bf16.moe_dispatch.MoeWeightSpec,
                offs_t: qs.Tensor,
                toks_t: qs.Tensor,
                id_toks_t: qs.Tensor,
                rws_t: qs.Tensor,
                y1_t: qs.Tensor,
                mid_t: qs.Tensor,
                y2_acc_t: qs.Tensor,
                y2_hi_t: qs.Tensor,
                y2_ovf_t: qs.Tensor,
                y2_rovf_t: qs.Tensor,
                y2_bf_t: qs.Tensor,
                sg_sig_t: qs.Tensor,
                sh_gated_t: qs.Tensor,
                a_y_t: qs.Tensor,
                gu_w_t: qs.Tensor,
                gu_s_t: qs.Tensor,
                gu_b_t: qs.Tensor,
                dn_w_t: qs.Tensor,
                dn_s_t: qs.Tensor,
                dn_b_t: qs.Tensor,
                sig_t: qs.Tensor,
                cnt_t: qs.Tensor,
                off_t: qs.Tensor,
                tls_t: qs.Tensor,
                tc_t: qs.Tensor,
                inv_t: qs.Tensor,
                rmp_t: qs.Tensor,
                act_t: qs.Tensor,
                dn_t: qs.Tensor,
                b_y_t: qs.Tensor,

                fn encodeOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    const m_i: i32 = @intCast(self.m_u);
                    const ta_i: i32 = @intCast(self.ta_u);
                    const rw_words: i32 = @intCast((self.m_u + 31) / 32);
                    _ = try nax_bf16.moe_dispatch.encodeMoe(self.ctx.dev, &self.ctx.pipelines, enc, .{ .expert_offsets = self.offs_t, .token_indices = viewSlice(self.toks_t, &.{ta_i}, .uint32) }, self.xv, self.w1, .grouped_bf16, viewSlice(self.y1_t, &.{ ta_i, 2 * I_Q }, .bfloat16), self.max_mt);
                    enc.memoryBarrierBuffers();
                    _ = try nax_bf16.sigtab_gates.encodeSwigluJoined(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .both = viewSlice(self.y1_t, &.{ ta_i, 2 * I_Q }, .bfloat16),
                        .sigtab = self.sig_t,
                        .y_out = viewSlice(self.mid_t, &.{ ta_i, I_Q }, .bfloat16),
                    });
                    try qs_ops.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, viewSlice(self.y2_acc_t, &.{@intCast(self.m_u * H_Q)}, .uint32), 0);
                    try qs_ops.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, viewSlice(self.y2_hi_t, &.{@intCast(self.m_u * H_Q)}, .uint32), 0);
                    try qs_ops.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, self.y2_ovf_t, 0);
                    try qs_ops.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, viewSlice(self.y2_rovf_t, &.{rw_words}, .uint32), 0);
                    enc.memoryBarrierBuffers();
                    _ = try nax_bf16.moe_dispatch.encodeMoe(self.ctx.dev, &self.ctx.pipelines, enc, .{ .expert_offsets = self.offs_t, .token_indices = viewSlice(self.id_toks_t, &.{ta_i}, .uint32) }, viewSlice(self.mid_t, &.{ ta_i, I_Q }, .bfloat16), self.w2, .{ .det_i32_scatter = .{
                        .scatter_indices = viewSlice(self.toks_t, &.{ta_i}, .uint32),
                        .route_weights = viewSlice(self.rws_t, &.{ta_i}, .float32),
                        .y_hi = viewSlice(self.y2_hi_t, &.{ m_i, H_Q }, .int32),
                        .y_ovf = self.y2_ovf_t,
                        .y_row_ovf = viewSlice(self.y2_rovf_t, &.{rw_words}, .uint32),
                    } }, viewSlice(self.y2_acc_t, &.{ m_i, H_Q }, .int32), self.max_mt);
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.moe_det_i32.encodeDetI32FinalizePlain(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_acc = viewSlice(self.y2_acc_t, &.{ m_i, H_Q }, .int32),
                        .y_hi = viewSlice(self.y2_hi_t, &.{ m_i, H_Q }, .int32),
                        .y_ovf = self.y2_ovf_t,
                        .y_row_ovf = viewSlice(self.y2_rovf_t, &.{rw_words}, .uint32),
                        .y_out = viewSlice(self.y2_bf_t, &.{ m_i, H_Q }, .bfloat16),
                    });
                    try qs_ops.ops.sigmoid(self.ctx.dev, &self.ctx.pipelines, enc, self.glv, viewSlice(self.sg_sig_t, &.{m_i}, .bfloat16), .mlx);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.elemwiseBroadcast(self.ctx.dev, &self.ctx.pipelines, enc, self.shv, viewSlice(self.sg_sig_t, &.{ m_i, 1 }, .bfloat16), viewSlice(self.sh_gated_t, &.{ m_i, H_Q }, .bfloat16), .mul);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, enc, viewSlice(self.y2_bf_t, &.{ m_i, H_Q }, .bfloat16), viewSlice(self.sh_gated_t, &.{ m_i, H_Q }, .bfloat16), viewSlice(self.a_y_t, &.{ m_i, H_Q }, .bfloat16), .add);
                }

                fn encodeNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    const m_i: i32 = @intCast(self.m_u);
                    const ta_i: i32 = @intCast(self.ta_u);
                    const cnt_v = viewSlice(self.cnt_t, &.{@intCast(self.nb_u * E_Q)}, .uint32);
                    const off_v = viewSlice(self.off_t, &.{@intCast(self.nb_u * E_Q)}, .uint32);
                    const tls_v = viewSlice(self.tls_t, &.{ @intCast(self.mt_u), 4 }, .uint32);
                    const inv_v = viewSlice(self.inv_t, &.{ta_i}, .uint32);
                    const rmp_v = viewSlice(self.rmp_t, &.{ta_i}, .uint32);
                    const act_v = viewSlice(self.act_t, &.{ ta_i, I_Q }, .bfloat16);
                    const dn_v = viewSlice(self.dn_t, &.{ ta_i, H_Q }, .bfloat16);
                    const y_v = viewSlice(self.b_y_t, &.{ m_i, H_Q }, .bfloat16);

                    const plan_q = try mpf.encodeMoePrefillRoutePack(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .r_inds = self.riv,
                        .counts = cnt_v,
                        .offsets = off_v,
                        .tiles = tls_v,
                        .tile_count = self.tc_t,
                        .inv_order = inv_v,
                        .row_map = rmp_v,
                        .num_experts = E_Q,
                        .topk = TOPK_Q,
                    });
                    enc.memoryBarrierBuffers();
                    try mpf.encodeMoeCompactQ4G64GateUpSwiglu(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x = self.xv,
                        .w_q = self.gu_w_t,
                        .w_s = self.gu_s_t,
                        .w_b = self.gu_b_t,
                        .tiles = tls_v,
                        .tile_count = self.tc_t,
                        .row_map = rmp_v,
                        .sigtab = self.sig_t,
                        .act_out = act_v,
                        .plan = plan_q,
                    });
                    enc.memoryBarrierBuffers();
                    try mpf.encodeMoeCompactQ4G64Down(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .act = act_v,
                        .w_q = self.dn_w_t,
                        .w_s = self.dn_s_t,
                        .w_b = self.dn_b_t,
                        .tiles = tls_v,
                        .tile_count = self.tc_t,
                        .down_out = dn_v,
                        .plan = plan_q,
                    });
                    enc.memoryBarrierBuffers();
                    try mpf.encodeMoeGatherReduce(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .down_out = dn_v,
                        .inv_order = inv_v,
                        .scores = self.scv,
                        .shared = .{ .shared_down = self.shv, .gate_logit = self.glv, .sigtab = self.sig_t },
                        .y_out = y_v,
                        .plan = plan_q,
                    });
                }
            };
            const pctx: MoePairCtx = .{
                .ctx = &ctx,
                .m_u = m,
                .ta_u = ta,
                .nb_u = nb,
                .max_mt = ref.max_m_tiles_bm32,
                .mt_u = max_tiles,
                .xv = x_v,
                .shv = sh_v,
                .glv = gl_v,
                .riv = ri_v,
                .scv = sc_v,
                .w1 = w1_a,
                .w2 = w2_a,
                .offs_t = a_offs,
                .toks_t = a_toks,
                .id_toks_t = a_id_toks,
                .rws_t = a_rws,
                .y1_t = a_y1,
                .mid_t = a_mid,
                .y2_acc_t = a_y2_acc,
                .y2_hi_t = a_y2_hi,
                .y2_ovf_t = a_y2_ovf,
                .y2_rovf_t = a_y2_rovf,
                .y2_bf_t = a_y2_bf16,
                .sg_sig_t = a_sg_sig,
                .sh_gated_t = a_sh_gated,
                .a_y_t = a_y,
                .gu_w_t = gu_w,
                .gu_s_t = gu_s,
                .gu_b_t = gu_b,
                .dn_w_t = dn_w,
                .dn_s_t = dn_s,
                .dn_b_t = dn_b,
                .sig_t = sigtab,
                .cnt_t = b_counts,
                .off_t = b_offsets,
                .tls_t = b_tiles,
                .tc_t = b_tc,
                .inv_t = b_inv,
                .rmp_t = b_rmap,
                .act_t = b_act,
                .dn_t = b_dn,
                .b_y_t = b_y,
            };

            // Run both once untimed to check exact BF16 ULP & differing-element statistics between the
            // compact BF16 gather-reduce path and the served 12-dispatch DET_I32 path.
            {
                var cb_a = try ctx.beginCommandBuffer(false);
                var enc_a = try cb_a.beginCompute();
                try pctx.encodeOld(&enc_a);
                enc_a.end();
                _ = try cb_a.commitAndWait();

                var cb_b = try ctx.beginCommandBuffer(false);
                var enc_b = try cb_b.beginCompute();
                try pctx.encodeNew(&enc_b);
                enc_b.end();
                _ = try cb_b.commitAndWait();
            }

            // The A/B comparison below allows some ULP, so M=64 also gets the exact reference at the served geometry.
            if (m == 64) {
                const ref_act = try allocator.alloc(u16, ta * I_Q);
                defer allocator.free(ref_act);
                const ref_dn = try allocator.alloc(u16, ta * H_Q);
                defer allocator.free(ref_dn);
                const ref_y = try allocator.alloc(u16, m * H_Q);
                defer allocator.free(ref_y);
                try stockPerExpertRef(&ctx, sigtab, &ref, x_v.hostSlice(u16).?, .{ .w = gu_w, .s = gu_s, .b = gu_b }, .{ .w = dn_w, .s = dn_s, .b = dn_b }, K_Q, I_Q, H_Q, ref_act, ref_dn);
                try std.testing.expectEqualSlices(u16, ref_act, b_act.hostSlice(u16).?[0 .. ta * I_Q]);
                try std.testing.expectEqualSlices(u16, ref_dn, b_dn.hostSlice(u16).?[0 .. ta * H_Q]);
                cpuGatherReduceExact(ref_dn, ref.inv_order, sc_v.hostSlice(u16).?, sh_v.hostSlice(u16).?, gl_v.hostSlice(u16).?, sigtab_host, m, H_Q, TOPK_Q, ref_y);
                try std.testing.expectEqualSlices(u16, ref_y, b_y.hostSlice(u16).?[0 .. m * H_Q]);
                std.debug.print("  PASS: E=256 M=64 served geometry 0-ULP exact vs Stock qmm_t_nax (act, down, y)\n", .{});
            }

            const a_out_sl = a_y.hostSlice(u16).?[0 .. m * H_Q];
            const b_out_sl = b_y.hostSlice(u16).?[0 .. m * H_Q];
            var diff_elems: usize = 0;
            var gt1_ulp_elems: usize = 0;
            var max_ab_ulp: u32 = 0;
            var max_ab_ulp_ge01: u32 = 0;
            var max_ab_diff: f32 = 0.0;
            for (a_out_sl, b_out_sl) |av, bv| {
                const af = bf16BitsToF32(av);
                const bf = bf16BitsToF32(bv);
                const d = @abs(af - bf);
                if (d > max_ab_diff) max_ab_diff = d;
                if (av != bv) {
                    diff_elems += 1;
                    const u = bf16UlpDiff(av, bv);
                    if (u > 1) gt1_ulp_elems += 1;
                    max_ab_ulp = @max(max_ab_ulp, u);
                    if (@max(@abs(af), @abs(bf)) >= 0.1) {
                        max_ab_ulp_ge01 = @max(max_ab_ulp_ge01, u);
                    }
                }
            }
            const diff_pct: f64 = 100.0 * @as(f64, @floatFromInt(diff_elems)) / @as(f64, @floatFromInt(a_out_sl.len));
            const gt1_pct: f64 = 100.0 * @as(f64, @floatFromInt(gt1_ulp_elems)) / @as(f64, @floatFromInt(a_out_sl.len));
            std.debug.print(
                "  M={d:4} (tiles={d:3}/{d:3}): diffs={d}/{d} ({d:.2}%) gt1_ulp={d} ({d:.2}%) max_ulp_all={d} max_ulp(|x|>=0.1)={d} max|A-B|={d:.4}\n",
                .{ m, ref.tile_count, max_tiles, diff_elems, a_out_sl.len, diff_pct, gt1_ulp_elems, gt1_pct, max_ab_ulp, max_ab_ulp_ge01, max_ab_diff },
            );
            try std.testing.expect(max_ab_ulp_ge01 <= 4 and max_ab_diff <= 0.005 and diff_pct <= 30.0 and gt1_pct <= 10.0);

            if (run_timing) {
                var name_buf: [64]u8 = undefined;
                const row_name = std.fmt.bufPrint(&name_buf, "moe_compact_q4g64_m{d}", .{m}) catch "moe_compact_q4g64";
                _ = try harness.runStandardSpeedRow(allocator, &speed_gate, &ctx, row_name, &pctx, MoePairCtx.encodeOld, MoePairCtx.encodeNew, &.{}, .{});
            }
        }
        if (run_timing) {
            try speed_gate.finish(sweep_ms.len, "MOE-COMPACT-Q4G64-PREFILL");
            try harness.doneSpeedGate();
            speed_done = true;
        }
    }

    // ── 5. S2 & S3: Served Geometry (E=256, K=2048, I=512, H=2048) 0-ULP Stock Parity above Border ──
    if (!run_timing) {
        std.debug.print("[gpu-nax-bf16-moe-prefill] 5. Served geometry 0-ULP Stock parity above border (M=1025, 2048, 16384) + half-tile coverage...\n", .{});
        const E_Q: usize = 256;
        const K_Q: usize = 2048;
        const I_Q: usize = 512;
        const H_Q: usize = 2048;
        const TOPK_Q: usize = 8;

        var w_arena = try ctx.createArena(512 * 1024 * 1024);
        defer w_arena.deinit();
        const gu_w = try w_arena.allocTensor(&.{ E_Q, 2 * I_Q, K_Q / 8 }, .uint32);
        const gu_s = try w_arena.allocTensor(&.{ E_Q, 2 * I_Q, K_Q / 64 }, .bfloat16);
        const gu_b = try w_arena.allocTensor(&.{ E_Q, 2 * I_Q, K_Q / 64 }, .bfloat16);
        const dn_w = try w_arena.allocTensor(&.{ E_Q, H_Q, I_Q / 8 }, .uint32);
        const dn_s = try w_arena.allocTensor(&.{ E_Q, H_Q, I_Q / 64 }, .bfloat16);
        const dn_b = try w_arena.allocTensor(&.{ E_Q, H_Q, I_Q / 64 }, .bfloat16);

        fillU32(gu_w.hostSlice(u32).?, 0xB501);
        fillBf16(gu_s.hostSlice(u16).?, 0xB502, 0.015);
        fillBf16BiasCenteredQ4(gu_b.hostSlice(u16).?, gu_s.hostSlice(u16).?, 0xB503, 0.03);
        fillU32(dn_w.hostSlice(u32).?, 0xB504);
        fillBf16(dn_s.hostSlice(u16).?, 0xB505, 0.015);
        fillBf16BiasCenteredQ4(dn_b.hostSlice(u16).?, dn_s.hostSlice(u16).?, 0xB506, 0.03);

        for ([_]usize{ mpf.COMPACT_BM128_MAX_TOKENS + 1, 2048, 16384 }) |m| {
            const ta = m * TOPK_Q;
            const nb = (ta + 255) / 256;
            const max_tiles = mpf.maxActiveTilesBound(@intCast(ta), E_Q);
            const case_arena_bytes: usize = if (m >= 16384) 896 * 1024 * 1024 else 256 * 1024 * 1024;
            var ca = try ctx.createArena(case_arena_bytes);
            defer ca.deinit();

            const x = try ca.allocTensor(&.{ @intCast(m), K_Q }, .bfloat16);
            const r_inds = try ca.allocTensor(&.{@intCast(ta)}, .uint32);
            const counts = try ca.allocTensor(&.{@intCast(nb * E_Q)}, .uint32);
            const offsets = try ca.allocTensor(&.{@intCast(nb * E_Q)}, .uint32);
            const tiles = try ca.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
            const tc = try ca.allocTensor(&.{1}, .uint32);
            const inv = try ca.allocTensor(&.{@intCast(ta)}, .uint32);
            const rmap = try ca.allocTensor(&.{@intCast(ta)}, .uint32);
            const act = try ca.allocTensor(&.{ @intCast(ta), I_Q }, .bfloat16);
            const dn_out = try ca.allocTensor(&.{ @intCast(ta), H_Q }, .bfloat16);

            fillBf16(x.hostSlice(u16).?, 0xB600 +% m, 0.6);
            // Skewed routing: ~39% into 16 hot experts (~200 rows each at M=1025 -> full 128 + partial upper 65..127),
            // ~61% across all 256 experts (~19 rows each -> <= 64 empty upper half).
            const ri_sl = r_inds.hostSlice(u32).?;
            for (0..ta) |idx| {
                const r = splitmix64Next(0xB700 +% m, @as(u64, @intCast(idx)) + 1);
                ri_sl[idx] = if ((r & 0xFF) < 100) @intCast((r >> 8) % 16) else @intCast((r >> 8) % E_Q);
            }

            var ref = try buildCpuRouteRef(allocator, ri_sl, null, E_Q, TOPK_Q, mpf.selectCompactTilePolicy(@intCast(m)).bm);
            defer ref.deinit(allocator);

            var cb_s = try ctx.beginCommandBuffer(true);
            var enc_s = try cb_s.beginCompute();
            const plan_s = try mpf.encodeMoePrefillRoutePack(ctx.dev, &ctx.pipelines, &enc_s, .{
                .r_inds = r_inds,
                .counts = counts,
                .offsets = offsets,
                .tiles = tiles,
                .tile_count = tc,
                .inv_order = inv,
                .row_map = rmap,
                .num_experts = E_Q,
                .topk = TOPK_Q,
            });
            enc_s.memoryBarrierBuffers();
            try mpf.encodeMoeCompactQ4G64GateUpSwiglu(ctx.dev, &ctx.pipelines, &enc_s, .{
                .x = x,
                .w_q = gu_w,
                .w_s = gu_s,
                .w_b = gu_b,
                .tiles = tiles,
                .tile_count = tc,
                .row_map = rmap,
                .sigtab = sigtab,
                .act_out = act,
                .plan = plan_s,
            });
            enc_s.memoryBarrierBuffers();
            try mpf.encodeMoeCompactQ4G64Down(ctx.dev, &ctx.pipelines, &enc_s, .{
                .act = act,
                .w_q = dn_w,
                .w_s = dn_s,
                .w_b = dn_b,
                .tiles = tiles,
                .tile_count = tc,
                .down_out = dn_out,
                .plan = plan_s,
            });
            enc_s.end();
            _ = try cb_s.commitAndWait();

            // Assert partial + full BM=64 tile regimes at M=1025 (single BM=64 list above border).
            if (m == mpf.COMPACT_BM128_MAX_TOKENS + 1) {
                const n_tiles: usize = tc.hostSlice(u32).?[0];
                const t_sl = tiles.hostSlice(u32).?;
                var n_partial: usize = 0;
                var n_full64: usize = 0;
                var rows_sum: usize = 0;
                for (0..n_tiles) |ti| {
                    const tr = t_sl[ti * 4 + 2];
                    try std.testing.expect(tr >= 1 and tr <= 64);
                    rows_sum += tr;
                    if (tr < 64) {
                        n_partial += 1;
                    } else {
                        n_full64 += 1;
                    }
                }
                try std.testing.expectEqual(ta, rows_sum);
                std.debug.print("  M={d} BM=64 tile regimes: partial={d} full64={d} total={d} rows={d}\n", .{ m, n_partial, n_full64, n_tiles, rows_sum });
                try std.testing.expect(n_partial > 0 and n_full64 > 0);
            }

            const ref_act = try allocator.alloc(u16, ta * I_Q);
            defer allocator.free(ref_act);
            const ref_dn = try allocator.alloc(u16, ta * H_Q);
            defer allocator.free(ref_dn);
            try stockPerExpertRef(&ctx, sigtab, &ref, x.hostSlice(u16).?, .{ .w = gu_w, .s = gu_s, .b = gu_b }, .{ .w = dn_w, .s = dn_s, .b = dn_b }, K_Q, I_Q, H_Q, ref_act, ref_dn);
            try std.testing.expectEqualSlices(u16, ref_act, act.hostSlice(u16).?[0 .. ta * I_Q]);
            try std.testing.expectEqualSlices(u16, ref_dn, dn_out.hostSlice(u16).?[0 .. ta * H_Q]);
            std.debug.print("  PASS: E=256 M={d} served geometry 0-ULP exact vs Stock qmm_t_nax (0/{d} act bits, 0/{d} down bits)\n", .{ m, ta * I_Q, ta * H_Q });
        }
    }
}

test "gpu-nax-bf16-moe-prefill-parity: route pack, 0-ULP parity, determinism, and mutants" {
    try runMoePrefillGate(false);
}

test "gpu-nax-bf16-moe-prefill-speed: Qwen4 M-sweep standard speed gate" {
    try runMoePrefillGate(true);
}

test "host: StockQmmRef.CONTRACT authorizes stock NAX QMM kernel and enforces exact 2D facts" {
    const src = catalog.metal_units.get(.kg_gather_quantized_qmm_nax).source;
    try std.testing.expect(std.mem.indexOf(u8, src, "affine_qmm_t_nax") != null);
    var a: harness.HostArena = .{};
    const good: qs.op_contract.Facts(StockQmmRef.Arg) = .init(.{
        .w_q = a.allocFacts(&.{ 1024, 256 }, .uint32),
        .w_s = a.allocFacts(&.{ 1024, 32 }, .bfloat16),
        .w_b = a.allocFacts(&.{ 1024, 32 }, .bfloat16),
        .x_in = a.allocFacts(&.{ 64, 2048 }, .bfloat16),
        .y_out = a.allocFacts(&.{ 64, 1024 }, .bfloat16),
    });
    const v = try qs.op_contract.validate(&StockQmmRef.CONTRACT, .metal, &good, .{ .m = 64, .n = 1024, .k = 2048 });
    try qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId(StockQmmRef.FN_NAME));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId("wrong_stock_qmm_kernel")),
    );
    var bad_dt = good;
    bad_dt.set(.w_q, a.allocFacts(&.{ 1024, 256 }, .uint8));
    try std.testing.expectError(error.InvalidDType, qs.op_contract.validate(&StockQmmRef.CONTRACT, .metal, &bad_dt, .{ .m = 64, .n = 1024, .k = 2048 }));
}
