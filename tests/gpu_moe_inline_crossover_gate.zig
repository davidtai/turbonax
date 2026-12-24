// SPDX-License-Identifier: Apache-2.0
//! Inline 4-bit HINT4L-G16 Coop Stage-1 (`dual-wb`, 32 barriers, 30,976 B SMEM) & Stage-2 DET5 (`bm64`)
//! 0-ULP Parity, Live Contract Refusals, 3 Compiled Stage-1 GPU Mutants, and M5 Ultra Crossover Sweep.
//!
//! Measures Stage 1 (`s1_f1_dualwb` vs `v4_3+L157` and `qsrv+L157`) and Stage 2 (`s2_f1_bm64` vs
//! `v4_3+L213` and `qsrv+L213`) separately across `M in {3402, 4096, 4608, 5120, 5632, 6144, 7168, 7680, 8192}`
//! using captured 40-layer Qwen4 expert histograms (`QWEN4_ROUTING_FILE`) so `STAGE1_HINT4L_MAX_M` and
//! `STAGE2_HINT4L_MAX_M` are pinned strictly by measurement.
//!
//! Steps:
//!   - `zig build gpu-moe-inline-crossover-parity`: 0-ULP parity across boundaries + DET5 overflow + 3 S1 mutants (no timing).
//!   - `zig build gpu-moe-inline-crossover-gate`:   0-ULP pre-check + M5 Ultra paired A/B/B/A crossover sweep (3402..8192).

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");
const sign_lut = @import("sign_lut");

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_hint4l_lut_src = @embedFile("v1_hint4l_lut_metal");

const coop = nax_int8.moe_coop_b256;

const K_DIM: usize = coop.K_DIM; // 2048
const INTER_DIM: usize = coop.INTER_DIM; // 512
const S1_N: usize = 2 * INTER_DIM; // 1024
const TOPK: usize = coop.TOPK; // 8
const S1_KG: usize = coop.S1_KG; // 8
const S2_KG: usize = coop.S2_KG; // 2
const BM_TILE: u32 = coop.S1_BM; // 64
const S2_MAX_OVF: usize = coop.S2_MAX_OVF; // 262144
const E_SERVED: usize = 256;
const N_LAYERS_MODEL: f64 = 40.0;

const SERVED_UNPACK_W13_PIPELINE = "qs_ck_hint4l_moe_unpack_i8_v4_3_2048_16_262144_0_uint8_t_uint64_t_int8_t";
const SERVED_UNPACK_W2_PIPELINE = "qs_ck_hint4l_moe_unpack_i8_v4_3_512_16_524288_0_uint8_t_uint64_t_int8_t";

const QSRV_UNPACK_MSL: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\using namespace metal;
    \\constant int8_t QSRV_HINT4_LUT_G16[256] = {
    \\     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
    \\     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
    \\     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
    \\     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
    \\     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
    \\     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
    \\     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
    \\     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
    \\     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
    \\     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    \\    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
    \\     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    \\    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    \\    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    \\    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    \\    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
    \\};
    \\struct QsrvUnpackParams { uint total_rows; uint k_dim; };
    \\kernel void qs_fus__qwen4_hint4l_unpack_g16_u64(
    \\    const device uint2* w_pack [[buffer(0)]],
    \\    const device ulong* m_scales [[buffer(1)]],
    \\    device uint4* q_out [[buffer(2)]],
    \\    constant QsrvUnpackParams& p [[buffer(3)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint simd_lane [[thread_index_in_simdgroup]],
    \\    uint simd_id [[simdgroup_index_in_threadgroup]])
    \\{
    \\    const uint lane = simd_lane;
    \\    const uint tid = simd_id * 32u + lane;
    \\    const size_t total_chunks16 = size_t(p.total_rows) * (size_t(p.k_dim) >> 4);
    \\    threadgroup ushort lut_u16[4096] __attribute__((aligned(16)));
    \\    {
    \\        const uint lo_nib = tid & 0xFu;
    \\        const uint hi_nib = tid >> 4;
    \\#pragma clang loop unroll(full)
    \\        for (uint m = 0u; m < 16u; ++m) {
    \\            const uint base_m = m << 4;
    \\            const uchar v0 = uchar(QSRV_HINT4_LUT_G16[base_m | lo_nib]);
    \\            const uchar v1 = uchar(QSRV_HINT4_LUT_G16[base_m | hi_nib]);
    \\            lut_u16[(m << 8) | tid] = ushort(v0) | (ushort(v1) << 8);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    constexpr uint CHUNKS16_PER_THREAD = 32u;
    \\    const size_t base16 = size_t(tgid.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);
    \\    const size_t sg_base16 = base16 - size_t(lane);
    \\    const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;
    \\    if (fast_full) {
    \\        const ushort sg_half = ushort(lane >> 4);
    \\        const uint m_sh = (lane & 15u) << 2;
    \\        uint2 pw_cur = w_pack[base16];
    \\        const size_t m_word0 = sg_base16 >> 4;
    \\        uint2 mu_cur = (lane < 2u) ? as_type<uint2>(m_scales[m_word0 + lane]) : uint2(0u);
    \\#pragma clang loop unroll_count(4)
    \\        for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    \\            const size_t idx16 = base16 + size_t(u) * 256u;
    \\            uint2 pw_nxt = uint2(0u);
    \\            uint2 mu_nxt = uint2(0u);
    \\            if (u + 1u < CHUNKS16_PER_THREAD) {
    \\                const size_t nxt16 = idx16 + 256u;
    \\                pw_nxt = w_pack[nxt16];
    \\                const size_t m_word_nxt = (sg_base16 + size_t(u + 1u) * 256u) >> 4;
    \\                mu_nxt = (lane < 2u) ? as_type<uint2>(m_scales[m_word_nxt + lane]) : uint2(0u);
    \\            }
    \\            const uint2 mu_bcast = simd_shuffle(mu_cur, sg_half);
    \\            const ulong m64 = as_type<ulong>(mu_bcast);
    \\            const uint m4 = uint((m64 >> m_sh) & 0xFul);
    \\            const threadgroup ushort* t = lut_u16 + (m4 << 8);
    \\            const uint a_w = pw_cur.x;
    \\            const uint b_w = pw_cur.y;
    \\            const uint p0 = uint(t[a_w & 0xFFu]) | (uint(t[(a_w >> 8) & 0xFFu]) << 16);
    \\            const uint p1 = uint(t[(a_w >> 16) & 0xFFu]) | (uint(t[a_w >> 24]) << 16);
    \\            const uint p2 = uint(t[b_w & 0xFFu]) | (uint(t[(b_w >> 8) & 0xFFu]) << 16);
    \\            const uint p3 = uint(t[(b_w >> 16) & 0xFFu]) | (uint(t[b_w >> 24]) << 16);
    \\            q_out[idx16] = uint4(p0, p1, p2, p3);
    \\            pw_cur = pw_nxt;
    \\            mu_cur = mu_nxt;
    \\        }
    \\    } else {
    \\        for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    \\            const size_t idx16 = base16 + size_t(u) * 256u;
    \\            const bool valid = (idx16 < total_chunks16);
    \\            const uint2 pw = valid ? w_pack[idx16] : uint2(0u);
    \\            const ulong m64 = valid ? m_scales[idx16 >> 4] : 0ul;
    \\            const uint m4 = uint((m64 >> ((idx16 & 15u) << 2)) & 0xFul);
    \\            const threadgroup ushort* t = lut_u16 + (m4 << 8);
    \\            const uint a_w = pw.x;
    \\            const uint b_w = pw.y;
    \\            const uint p0 = uint(t[a_w & 0xFFu]) | (uint(t[(a_w >> 8) & 0xFFu]) << 16);
    \\            const uint p1 = uint(t[(a_w >> 16) & 0xFFu]) | (uint(t[a_w >> 24]) << 16);
    \\            const uint p2 = uint(t[b_w & 0xFFu]) | (uint(t[(b_w >> 8) & 0xFFu]) << 16);
    \\            const uint p3 = uint(t[(b_w >> 16) & 0xFFu]) | (uint(t[b_w >> 24]) << 16);
    \\            if (valid) q_out[idx16] = uint4(p0, p1, p2, p3);
    \\        }
    \\    }
    \\}
;

const QsrvUnpackParams = extern struct { total_rows: u32, k_dim: u32 };

const CompiledV1Unpack = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,
    grid_x: u32,

    fn deinit(self: *CompiledV1Unpack, alloc: std.mem.Allocator) void {
        self.gen.deinit(alloc);
    }

    fn encode(
        self: *const CompiledV1Unpack,
        ctx: *qs.Context,
        enc: *qs.Encoder,
        w_pack: qs.Tensor,
        ms: qs.Tensor,
        q_out: qs.Tensor,
    ) !void {
        const ins = [_]qs.Tensor{ w_pack, ms };
        const outs = [_]qs.Tensor{q_out};
        try qs.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            enc,
            self.pso,
            self.gen.shape_infos,
            &ins,
            &outs,
            .{ self.grid_x, 1, 1 },
            .{ 256, 1, 1 },
            null,
        );
    }
};

fn compileServedV1Unpack(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    math_mode: qs.MathMode,
    w_pack: qs.Tensor,
    ms: qs.Tensor,
    q_out: qs.Tensor,
    k_dim: u32,
    total_rows: u32,
) !CompiledV1Unpack {
    const hdr = try std.fmt.allocPrint(
        alloc,
        "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define UNPACK_V4 3\n#define WITH_DEP 0\n{s}\n{s}\n",
        .{ sign_lut.SIGN_LUT_HEADER, v1_hint4l_lut_src },
    );
    defer alloc.free(hdr);

    const in_names = [_][]const u8{ "W", "MS" };
    const out_names = [_][]const u8{"Q"};
    const ins = [_]qs.Tensor{ w_pack, ms };
    const outs = [_]qs.Tensor{q_out};
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "GROUP_SIZE", .value = .{ .int = 16 } },
        .{ .name = "TOTAL_ROWS", .value = .{ .int = @intCast(total_rows) } },
        .{ .name = "ROW_OFF", .value = .{ .int = 0 } },
    };

    var gen = try qs.custom_kernel.generateSource(
        alloc,
        .{
            .name = "hint4l_moe_unpack_i8_v4_3",
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_hint4l_moe_src,
            .header = hdr,
            .atomic_outputs = false,
        },
        &ins,
        &outs,
        &tmpls,
    );
    errdefer gen.deinit(alloc);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, math_mode);

    const total_chunks16: u64 = @as(u64, total_rows) * @as(u64, k_dim / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const num_tgs: u64 = (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg;
    const grid_x: u32 = @intCast(num_tgs * 256);
    return .{ .gen = gen, .pso = pso, .grid_x = grid_x };
}

fn encodeQsrvUnpack(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    w_pack: qs.Tensor,
    ms: qs.Tensor,
    q_out: qs.Tensor,
    total_rows: u32,
    k_dim: u32,
) !void {
    const p: QsrvUnpackParams = .{ .total_rows = total_rows, .k_dim = k_dim };
    const total_chunks16: u64 = @as(u64, total_rows) * @as(u64, k_dim / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const n_tg: u32 = @intCast((total_chunks16 + chunks_per_tg - 1) / chunks_per_tg);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(w_pack, 0);
    try enc.setTensorReadOnly(ms, 1);
    try enc.setTensor(q_out, 2);
    try enc.setValue(QsrvUnpackParams, &p, 3);
    try enc.dispatchThreadgroups(.{ n_tg, 1, 1 }, .{ 256, 1, 1 });
}

fn b256MaxTiles(total_pairs: usize, e_cnt: usize) usize {
    return (total_pairs + BM_TILE - 1) / BM_TILE + e_cnt;
}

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
    } else if (buf.sliceAs(u8, total_bytes)) |b| {
        @memset(b, 0);
    }
    return .{ .buf = buf, .gt = gt, .t = view };
}

fn fillRandomBytes(seed: u64, dst: []u8) void {
    var x = seed;
    for (dst) |*b| {
        x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
        b.* = @truncate(x);
    }
}

fn fillRandomF32(seed: u64, dst: []f32, base: f32, span: f32) void {
    var x = seed;
    for (dst) |*v| {
        x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
        const f: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0;
        v.* = base + f * span;
    }
}

const RouteDist = enum { edge_counts, qwen4_skewed };

fn fillRoutingPairs(total_pairs: usize, e_cnt: usize, dist: RouteDist, inds: []u32, scores: ?[]u16) void {
    var x: u64 = 0x7717_0001 ^ (@as(u64, total_pairs) << 8) ^ @intFromEnum(dist);
    switch (dist) {
        .edge_counts => {
            const fixed = [_]usize{ 0, 1, 31, 32, 33, 64, 65, 128 };
            var idx: usize = 0;
            for (fixed, 0..) |cnt, ei| {
                if (ei >= e_cnt) break;
                var k: usize = 0;
                while (k < cnt and idx < total_pairs) : (k += 1) {
                    inds[idx] = @intCast(ei);
                    idx += 1;
                }
            }
            const rem_start = @min(fixed.len, e_cnt);
            const rem_span = @max(@as(usize, 1), e_cnt - rem_start);
            while (idx < total_pairs) : (idx += 1) {
                x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
                inds[idx] = @intCast(rem_start + (@as(usize, @truncate(x)) % rem_span));
            }
        },
        .qwen4_skewed => {
            const hot16 = @min(@as(usize, 16), e_cnt);
            const warm32 = @min(@as(usize, 32), e_cnt -| hot16);
            const tail_start = hot16 + warm32;
            const tail_cnt = @max(@as(usize, 1), e_cnt - tail_start);
            for (0..total_pairs) |i| {
                x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
                const bucket = (x >> 48) % 100;
                if (bucket < 35 and hot16 > 0) {
                    inds[i] = @intCast((x >> 16) % hot16);
                } else if (bucket < 65 and warm32 > 0) {
                    inds[i] = @intCast(hot16 + ((x >> 16) % warm32));
                } else {
                    inds[i] = @intCast(tail_start + ((x >> 16) % tail_cnt));
                }
            }
        },
    }
    if (scores) |sc| {
        for (0..total_pairs) |i| {
            x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
            const f: f32 = 0.04 + (@as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0) * 0.22;
            sc[i] = harness.f32ToBf16Bits(f);
        }
    }
}

fn fillRoutingFromHistogram(counts: *const [E_SERVED]u32, total_pairs: usize, inds: []u32, scores: ?[]u16, seed: u64) !void {
    var sum: usize = 0;
    var p: usize = 0;
    for (0..E_SERVED) |e| {
        sum += counts[e];
        for (0..counts[e]) |_| {
            if (p >= total_pairs) return error.InvalidShape;
            inds[p] = @intCast(e);
            p += 1;
        }
    }
    if (sum != total_pairs or p != total_pairs) return error.InvalidShape;
    var x: u64 = seed;
    var i: usize = total_pairs;
    while (i > 1) {
        i -= 1;
        x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
        const j: usize = @as(usize, @truncate(x)) % (i + 1);
        std.mem.swap(u32, &inds[i], &inds[j]);
    }
    if (scores) |sc| {
        for (0..total_pairs) |k| {
            x = harness.splitmix64(x +% 0x9E3779B97F4A7C15);
            const f: f32 = 0.04 + (@as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0) * 0.22;
            sc[k] = harness.f32ToBf16Bits(f);
        }
    }
}

fn buildCoopTiles(
    alloc: std.mem.Allocator,
    inds: []const u32,
    e_cnt: usize,
    tiles_out: []u32,
    tcount_out: []u32,
    rmap_out: []u32,
    order_out: []u32,
) !u32 {
    const counts = try alloc.alloc(u32, e_cnt);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds) |e| counts[e] += 1;

    const offs = try alloc.alloc(u32, e_cnt + 1);
    defer alloc.free(offs);
    var acc: u32 = 0;
    for (0..e_cnt) |e| {
        offs[e] = acc;
        acc += counts[e];
    }
    offs[e_cnt] = acc;

    const cur = try alloc.alloc(u32, e_cnt);
    defer alloc.free(cur);
    @memcpy(cur, offs[0..e_cnt]);
    for (inds, 0..) |e, pair_idx| {
        const pos = cur[e];
        cur[e] = pos + 1;
        rmap_out[pos] = @intCast(pair_idx / TOPK);
        order_out[pos] = @intCast(pair_idx);
    }

    var tc: u32 = 0;
    for (0..e_cnt) |e| {
        const cnt = counts[e];
        if (cnt == 0) continue;
        var off: u32 = 0;
        while (off < cnt) : (off += BM_TILE) {
            const tr: u32 = @min(BM_TILE, cnt - off);
            tiles_out[@as(usize, tc) * 4 + 0] = offs[e] + off;
            tiles_out[@as(usize, tc) * 4 + 1] = @intCast(e);
            tiles_out[@as(usize, tc) * 4 + 2] = tr;
            tiles_out[@as(usize, tc) * 4 + 3] = 0;
            tc += 1;
        }
    }
    tcount_out[0] = tc;
    return tc;
}

const RoutingEntry = struct {
    layer: u32,
    m_rows: u32,
    counts: [E_SERVED]u32,
};

fn loadRoutingFile(alloc: std.mem.Allocator, path: []const u8) ![]RoutingEntry {
    const data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(data);

    var list: std.ArrayListUnmanaged(RoutingEntry) = .empty;
    errdefer list.deinit(alloc);

    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const l_tok = toks.next() orelse continue;
        const m_tok = toks.next() orelse continue;
        var entry: RoutingEntry = .{
            .layer = try std.fmt.parseInt(u32, l_tok, 10),
            .m_rows = try std.fmt.parseInt(u32, m_tok, 10),
            .counts = undefined,
        };
        var sum: usize = 0;
        var ok = true;
        for (0..E_SERVED) |e| {
            const ct = toks.next() orelse {
                ok = false;
                break;
            };
            const v = try std.fmt.parseInt(u32, ct, 10);
            entry.counts[e] = v;
            sum += v;
        }
        if (ok and sum == @as(usize, entry.m_rows) * TOPK) {
            try list.append(alloc, entry);
        }
    }
    return list.toOwnedSlice(alloc);
}

fn verifyDet5OverflowExact(
    alloc: std.mem.Allocator,
    label: []const u8,
    cnt_a: u32,
    idx_a: []const u32,
    val_a: []const i32,
    cnt_b: u32,
    idx_b: []const u32,
    val_b: []const i32,
) !void {
    if ((cnt_a & 0x80000000) != (cnt_b & 0x80000000)) {
        std.debug.print("FAIL [{s}] DET5 NaN flag mismatch: a=0x{x} b=0x{x}\n", .{ label, cnt_a, cnt_b });
        return error.TestExpectedEqual;
    }
    const na: usize = @min(@as(usize, cnt_a & 0x7FFFFFFF), S2_MAX_OVF);
    const nb: usize = @min(@as(usize, cnt_b & 0x7FFFFFFF), S2_MAX_OVF);
    if (na != nb) {
        std.debug.print("FAIL [{s}] DET5 overflow count mismatch: a={d} b={d}\n", .{ label, na, nb });
        return error.TestExpectedEqual;
    }
    var map_a = std.AutoHashMap(u32, i64).init(alloc);
    defer map_a.deinit();
    var map_b = std.AutoHashMap(u32, i64).init(alloc);
    defer map_b.deinit();
    for (0..na) |i| {
        const g = try map_a.getOrPutValue(idx_a[i], 0);
        g.value_ptr.* += val_a[i];
    }
    for (0..nb) |i| {
        const g = try map_b.getOrPutValue(idx_b[i], 0);
        g.value_ptr.* += val_b[i];
    }
    if (map_a.count() != map_b.count()) {
        std.debug.print("FAIL [{s}] DET5 overflow unique-idx count mismatch: a={d} b={d}\n", .{ label, map_a.count(), map_b.count() });
        return error.TestExpectedEqual;
    }
    var it = map_a.iterator();
    while (it.next()) |kv| {
        const vb = map_b.get(kv.key_ptr.*) orelse {
            std.debug.print("FAIL [{s}] DET5 overflow missing idx {d}\n", .{ label, kv.key_ptr.* });
            return error.TestExpectedEqual;
        };
        if (kv.value_ptr.* != vb) {
            std.debug.print("FAIL [{s}] DET5 overflow sum mismatch idx={d}: a={d} b={d}\n", .{ label, kv.key_ptr.*, kv.value_ptr.*, vb });
            return error.TestExpectedEqual;
        }
    }
}

fn verifyParityCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    w13_math: qs.MathMode,
    w2_math: qs.MathMode,
    m_rows: usize,
    e_cnt: usize,
    dist: RouteDist,
    scale_mul: f32,
) !void {
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, e_cnt);
    const run_s1 = (m_rows >= coop.STAGE1_HINT4L_DOMAIN.min_m and m_rows <= coop.STAGE1_HINT4L_DOMAIN.max_m);
    const run_s2 = (m_rows >= coop.STAGE2_HINT4L_BM64_DOMAIN.min_m and m_rows <= coop.STAGE2_HINT4L_BM64_DOMAIN.max_m);

    var inds = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer inds.deinit();
    var scores = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .bfloat16, false);
    defer scores.deinit();
    var tiles = try allocGuarded(ctx, &.{ @intCast(max_tiles), 4 }, .uint32, false);
    defer tiles.deinit();
    var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
    defer tcount.deinit();
    var rmap = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer rmap.deinit();
    var order = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer order.deinit();

    const seed_base: u64 = 0x52C0_0000 ^ (@as(u64, m_rows) << 12) ^ (@as(u64, e_cnt) << 4) ^ @intFromEnum(dist);
    fillRoutingPairs(total_pairs, e_cnt, dist, inds.slice(u32), scores.slice(u16));
    const tc = try buildCoopTiles(alloc, inds.slice(u32), e_cnt, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), order.slice(u32));

    if (run_s1) {
        var w13_pack = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, K_DIM / 2 }, .uint8, false);
        defer w13_pack.deinit();
        var ms13 = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, S1_KG }, .uint64, false);
        defer ms13.deinit();
        var ws13 = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, S1_KG }, .float32, false);
        defer ws13.deinit();
        var w13_i8 = try allocGuarded(ctx, &.{ @intCast(e_cnt), S1_N, K_DIM }, .int8, false);
        defer w13_i8.deinit();
        var xq = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int8, false);
        defer xq.deinit();
        var xs = try allocGuarded(ctx, &.{ S1_KG, @intCast(m_rows) }, .float32, false);
        defer xs.deinit();
        var out_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, false);
        defer out_v1.deinit();
        var out_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
        defer out_v2.deinit();

        fillRandomBytes(seed_base ^ 0x1111, w13_pack.slice(u8));
        fillRandomBytes(seed_base ^ 0x2222, std.mem.sliceAsBytes(ms13.slice(u64)));
        fillRandomF32(seed_base ^ 0x3333, ws13.slice(f32), 0.002, 0.006);
        fillRandomBytes(seed_base ^ 0x4444, std.mem.sliceAsBytes(xq.slice(i8)));
        fillRandomF32(seed_base ^ 0x5555, xs.slice(f32), 0.003, 0.005);

        var v1_unp_w13 = try compileServedV1Unpack(alloc, ctx, w13_math, w13_pack.t, ms13.t, w13_i8.t, @intCast(K_DIM), @intCast(e_cnt * S1_N));
        defer v1_unp_w13.deinit(alloc);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1_unp_w13.encode(ctx, &enc, w13_pack.t, ms13.t, w13_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu = w13_i8.t, .xs = xs.t, .ws_gu = ws13.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v1.t,
        });
        const res = try coop.encodeMoeCoopStage1Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu_pack = w13_pack.t, .ms_gu = ms13.t, .xs = xs.t, .ws_gu = ws13.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v2.t,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, nax_int8.graphs.COOP_S1_HINT4L_SMEM_BYTES), res.metrics.static_tg_memory_bytes);
        const outs = [_]harness.OutputPair{.{ .name = "act_sw", .v1 = out_v1.gt, .v2 = out_v2.gt }};
        try harness.verifyAllOutputsExact(&outs, "s1_dualwb_vs_v4_3");
        std.debug.print("[crossover-PARITY] S1 dualwb M={d} E={d} dist={s} tiles={d} max_tg={d} smem={d}B -> 0-ULP BIT-EXACT\n", .{
            m_rows, e_cnt, @tagName(dist), tc, res.metrics.max_total_threads_per_threadgroup, res.metrics.static_tg_memory_bytes,
        });
    }

    if (run_s2) {
        var w2_pack = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, INTER_DIM / 2 }, .uint8, false);
        defer w2_pack.deinit();
        var ms2 = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, S2_KG }, .uint64, false);
        defer ms2.deinit();
        var ws2 = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, S2_KG }, .float32, false);
        defer ws2.deinit();
        var w2_i8 = try allocGuarded(ctx, &.{ @intCast(e_cnt), K_DIM, INTER_DIM }, .int8, false);
        defer w2_i8.deinit();
        var act_q = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .int8, false);
        defer act_q.deinit();
        var act_s = try allocGuarded(ctx, &.{ S2_KG, @intCast(total_pairs) }, .float32, false);
        defer act_s.deinit();
        var y_v1 = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int32, false);
        defer y_v1.deinit();
        var y_v2 = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int32, true);
        defer y_v2.deinit();
        var ovf_idx_v1 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .uint32, false);
        defer ovf_idx_v1.deinit();
        var ovf_val_v1 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .int32, false);
        defer ovf_val_v1.deinit();
        var ovf_cnt_v1 = try allocGuarded(ctx, &.{1}, .uint32, false);
        defer ovf_cnt_v1.deinit();
        var ovf_idx_v2 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .uint32, true);
        defer ovf_idx_v2.deinit();
        var ovf_val_v2 = try allocGuarded(ctx, &.{S2_MAX_OVF}, .int32, true);
        defer ovf_val_v2.deinit();
        var ovf_cnt_v2 = try allocGuarded(ctx, &.{1}, .uint32, true);
        defer ovf_cnt_v2.deinit();

        fillRandomBytes(seed_base ^ 0x6666, w2_pack.slice(u8));
        fillRandomBytes(seed_base ^ 0x7777, std.mem.sliceAsBytes(ms2.slice(u64)));
        fillRandomF32(seed_base ^ 0x8888, ws2.slice(f32), 0.002 * scale_mul, 0.006 * scale_mul);
        fillRandomBytes(seed_base ^ 0x9999, std.mem.sliceAsBytes(act_q.slice(i8)));
        fillRandomF32(seed_base ^ 0xAAAA, act_s.slice(f32), 0.003 * scale_mul, 0.005 * scale_mul);
        @memset(y_v1.slice(i32), 0);
        @memset(y_v2.slice(i32), 0);
        @memset(ovf_idx_v1.slice(u32), 0);
        @memset(ovf_val_v1.slice(i32), 0);
        @memset(ovf_cnt_v1.slice(u32), 0);
        @memset(ovf_idx_v2.slice(u32), 0);
        @memset(ovf_val_v2.slice(i32), 0);
        @memset(ovf_cnt_v2.slice(u32), 0);

        var v1_unp_w2 = try compileServedV1Unpack(alloc, ctx, w2_math, w2_pack.t, ms2.t, w2_i8.t, @intCast(INTER_DIM), @intCast(e_cnt * K_DIM));
        defer v1_unp_w2.deinit(alloc);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try v1_unp_w2.encode(ctx, &enc, w2_pack.t, ms2.t, w2_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = act_q.t, .w_dn = w2_i8.t, .act_s = act_s.t, .ws_dn = ws2.t,
            .tiles = tiles.t, .tcount = tcount.t, .order = order.t, .scores = scores.t,
            .y = y_v1.t, .ovf_idx = ovf_idx_v1.t, .ovf_val = ovf_val_v1.t, .ovf_cnt = ovf_cnt_v1.t,
            .variant = .bm64,
        });
        const res = try coop.encodeMoeCoopStage2Det5Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
            .act_q = act_q.t, .w_dn_pack = w2_pack.t, .ms_dn = ms2.t, .act_s = act_s.t, .ws_dn = ws2.t,
            .tiles = tiles.t, .tcount = tcount.t, .order = order.t, .scores = scores.t,
            .y = y_v2.t, .ovf_idx = ovf_idx_v2.t, .ovf_val = ovf_val_v2.t, .ovf_cnt = ovf_cnt_v2.t,
            .variant = .bm64,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "y", .v1 = y_v1.gt, .v2 = y_v2.gt, .zero_init_prefix = true },
            .{ .name = "ovf_cnt", .v1 = ovf_cnt_v1.gt, .v2 = ovf_cnt_v2.gt, .zero_init_prefix = true },
        };
        try harness.verifyAllOutputsExact(&outs, "s2_bm64_vs_v4_3");
        const ovf_n = ovf_cnt_v2.slice(u32)[0];
        if (scale_mul > 1.0) try std.testing.expect(ovf_n > 0);
        try verifyDet5OverflowExact(alloc, "s2_bm64_ovf", ovf_cnt_v1.slice(u32)[0], ovf_idx_v1.slice(u32), ovf_val_v1.slice(i32), ovf_n, ovf_idx_v2.slice(u32), ovf_val_v2.slice(i32));
        std.debug.print("[crossover-PARITY] S2 bm64   M={d} E={d} dist={s} tiles={d} ovf={d} max_tg={d} smem={d}B -> 0-ULP BIT-EXACT\n", .{
            m_rows, e_cnt, @tagName(dist), tc, ovf_n, res.metrics.max_total_threads_per_threadgroup, res.metrics.static_tg_memory_bytes,
        });
    }
}

fn verifyLiveDomainBoundaries(ctx: *qs.Context) !void {
    const e_cnt: usize = 2;
    {
        const dom = coop.STAGE1_HINT4L_DOMAIN;
        for ([_]usize{ dom.min_m - 1, dom.max_m + 1 }) |bad_m| {
            const pairs = bad_m * TOPK;
            var xq = try allocGuarded(ctx, &.{ @intCast(bad_m), K_DIM }, .int8, false);
            defer xq.deinit();
            var wp = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM / 2 }, .uint8, false);
            defer wp.deinit();
            var ms = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .uint64, false);
            defer ms.deinit();
            var xs = try allocGuarded(ctx, &.{ S1_KG, @intCast(bad_m) }, .float32, false);
            defer xs.deinit();
            var ws = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .float32, false);
            defer ws.deinit();
            var tiles = try allocGuarded(ctx, &.{ 64, 4 }, .uint32, false);
            defer tiles.deinit();
            var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
            defer tcount.deinit();
            var rmap = try allocGuarded(ctx, &.{@intCast(pairs)}, .uint32, false);
            defer rmap.deinit();
            var act_sw = try allocGuarded(ctx, &.{ @intCast(pairs), INTER_DIM }, .bfloat16, true);
            defer act_sw.deinit();

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const res = coop.encodeMoeCoopStage1Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq.t, .w_gu_pack = wp.t, .ms_gu = ms.t, .xs = xs.t, .ws_gu = ws.t,
                .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = act_sw.t,
            });
            enc.end();
            try std.testing.expectError(error.InvalidShape, res);
        }
        std.debug.print("[crossover-PARITY] S1 live contract refuses M={d} and M={d} (domain {d}..{d}) PASS\n", .{
            dom.min_m - 1, dom.max_m + 1, dom.min_m, dom.max_m,
        });
    }
    {
        const dom = coop.STAGE2_HINT4L_BM64_DOMAIN;
        for ([_]usize{ dom.min_m - 1, dom.max_m + 1 }) |bad_m| {
            const pairs = bad_m * TOPK;
            var aq = try allocGuarded(ctx, &.{ @intCast(pairs), INTER_DIM }, .int8, false);
            defer aq.deinit();
            var wp = try allocGuarded(ctx, &.{ e_cnt, K_DIM, INTER_DIM / 2 }, .uint8, false);
            defer wp.deinit();
            var ms = try allocGuarded(ctx, &.{ e_cnt, K_DIM, S2_KG }, .uint64, false);
            defer ms.deinit();
            var as_t = try allocGuarded(ctx, &.{ S2_KG, @intCast(pairs) }, .float32, false);
            defer as_t.deinit();
            var ws = try allocGuarded(ctx, &.{ e_cnt, K_DIM, S2_KG }, .float32, false);
            defer ws.deinit();
            var tiles = try allocGuarded(ctx, &.{ 64, 4 }, .uint32, false);
            defer tiles.deinit();
            var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
            defer tcount.deinit();
            var order = try allocGuarded(ctx, &.{@intCast(pairs)}, .uint32, false);
            defer order.deinit();
            var scores = try allocGuarded(ctx, &.{@intCast(pairs)}, .bfloat16, false);
            defer scores.deinit();
            var y = try allocGuarded(ctx, &.{ @intCast(bad_m), K_DIM }, .int32, true);
            defer y.deinit();
            var ovf_idx = try allocGuarded(ctx, &.{S2_MAX_OVF}, .uint32, true);
            defer ovf_idx.deinit();
            var ovf_val = try allocGuarded(ctx, &.{S2_MAX_OVF}, .int32, true);
            defer ovf_val.deinit();
            var ovf_cnt = try allocGuarded(ctx, &.{1}, .uint32, true);
            defer ovf_cnt.deinit();

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const res = coop.encodeMoeCoopStage2Det5Hint4lB256(ctx.dev, &ctx.pipelines, &enc, .{
                .act_q = aq.t, .w_dn_pack = wp.t, .ms_dn = ms.t, .act_s = as_t.t, .ws_dn = ws.t,
                .tiles = tiles.t, .tcount = tcount.t, .order = order.t, .scores = scores.t,
                .y = y.t, .ovf_idx = ovf_idx.t, .ovf_val = ovf_val.t, .ovf_cnt = ovf_cnt.t,
                .variant = .bm64,
            });
            enc.end();
            try std.testing.expectError(error.InvalidShape, res);
        }
        std.debug.print("[crossover-PARITY] S2 live contract refuses M={d} and M={d} (domain {d}..{d}) PASS\n", .{
            dom.min_m - 1, dom.max_m + 1, dom.min_m, dom.max_m,
        });
    }
}

fn verifyStage1DualWbMutants(alloc: std.mem.Allocator, ctx: *qs.Context, w13_math: qs.MathMode) !void {
    const m_rows: usize = coop.STAGE1_HINT4L_DOMAIN.min_m;
    const e_cnt: usize = 16;
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, e_cnt);

    var xq = try allocGuarded(ctx, &.{ @intCast(m_rows), K_DIM }, .int8, false);
    defer xq.deinit();
    var w_pack = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM / 2 }, .uint8, false);
    defer w_pack.deinit();
    var ms = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .uint64, false);
    defer ms.deinit();
    var ws = try allocGuarded(ctx, &.{ e_cnt, S1_N, S1_KG }, .float32, false);
    defer ws.deinit();
    var w_i8 = try allocGuarded(ctx, &.{ e_cnt, S1_N, K_DIM }, .int8, false);
    defer w_i8.deinit();
    var xs = try allocGuarded(ctx, &.{ S1_KG, @intCast(m_rows) }, .float32, false);
    defer xs.deinit();
    var inds = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer inds.deinit();
    var tiles = try allocGuarded(ctx, &.{ @intCast(max_tiles), 4 }, .uint32, false);
    defer tiles.deinit();
    var tcount = try allocGuarded(ctx, &.{1}, .uint32, false);
    defer tcount.deinit();
    var rmap = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer rmap.deinit();
    var order = try allocGuarded(ctx, &.{@intCast(total_pairs)}, .uint32, false);
    defer order.deinit();
    var out_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, false);
    defer out_v1.deinit();
    var out_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), INTER_DIM }, .bfloat16, true);
    defer out_v2.deinit();

    var v1_unp = try compileServedV1Unpack(alloc, ctx, w13_math, w_pack.t, ms.t, w_i8.t, @intCast(K_DIM), @intCast(e_cnt * S1_N));
    defer v1_unp.deinit(alloc);

    fillRandomBytes(0xD101, std.mem.sliceAsBytes(xq.slice(i8)));
    fillRandomBytes(0xD102, w_pack.slice(u8));
    fillRandomBytes(0xD103, std.mem.sliceAsBytes(ms.slice(u64)));
    fillRandomF32(0xD104, ws.slice(f32), 0.002, 0.006);
    fillRandomF32(0xD105, xs.slice(f32), 0.003, 0.005);
    fillRoutingPairs(total_pairs, e_cnt, .edge_counts, inds.slice(u32), null);
    _ = try buildCoopTiles(alloc, inds.slice(u32), e_cnt, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), order.slice(u32));

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1_unp.encode(ctx, &enc, w_pack.t, ms.t, w_i8.t);
        enc.memoryBarrierBuffers();
        _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq.t, .w_gu = w_i8.t, .xs = xs.t, .ws_gu = ws.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v1.t,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const MutCtx = struct { spec: coop.CoopStage1Hint4lSpec };
    const dispatchFn = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) !void {
            var cb = try c.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, pso, u.spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.run;

    const outs = [_]harness.OutputPair{.{ .name = "act_sw", .v1 = out_v1.gt, .v2 = out_v2.gt }};
    const cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "stage1_dualwb_m4_mask_bug",
                .site_class = .quantization,
                .needle = "const uint m4_0 = uint((m64_0 >> sh) & 0xFul);",
                .replacement = "const uint m4_0 = uint((m64_0 >> sh) & 0x7ul);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
        .{
            .patch = .{
                .name = "stage1_dualwb_up_meta_bug",
                .site_class = .stride,
                .needle = "WeightHook::unpack_tile(b, wb_u, up_row0, up_row1, m64_u0, m64_u1, c_in_row, b_i, hk, K, BK);",
                .replacement = "WeightHook::unpack_tile(b, wb_u, up_row0, up_row1, m64_g0, m64_g1, c_in_row, b_i, hk, K, BK);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
        .{
            .patch = .{
                .name = "stage1_dualwb_nibble_shift_bug",
                .site_class = .indexing,
                .needle = "(uint(uchar(lut[(a >> 4) & 0xFu])) << 8) |",
                .replacement = "(uint(uchar(lut[(a >> 8) & 0xFu])) << 8) |",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
            .min_total_kills = 1000,
        },
    };
    try harness.runGpuMutantSuite(
        MutCtx,
        alloc,
        ctx,
        "Stage1Hint4lDualWbWeightHook",
        coop.COOP_STAGE1_HINT4L_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT4L_BUNDLE.msl_source.?,
        coop.COOP_STAGE1_HINT4L_BUNDLE.math_mode,
        &outs,
        &cases,
        .{ .spec = .{
            .xq = xq.t, .w_gu_pack = w_pack.t, .ms_gu = ms.t, .xs = xs.t, .ws_gu = ws.t,
            .tiles = tiles.t, .tcount = tcount.t, .rmap = rmap.t, .act_sw = out_v2.t,
        } },
        dispatchFn,
    );
    std.debug.print("[crossover-MUTANTS] 3/3 Stage-1 dual-wb GPU source mutants KILLED PASS\n", .{});
}

// ── M5 Ultra Crossover Sweep (Stage 1 & Stage 2 separately, 3402..8192) ─────

const CrossoverRow = struct {
    m_rows: usize,
    n_layers: usize,
    avg_tiles: f64,
    s1_in_domain: bool,
    s2_in_domain: bool,
    s1_v4_3_ms: f64,
    s1_qsrv_ms: f64,
    s1_inline_ms: f64,
    s2_v4_3_ms: f64,
    s2_qsrv_ms: f64,
    s2_inline_ms: f64,
};

fn runCrossoverForM(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    w13_math: qs.MathMode,
    w2_math: qs.MathMode,
    pso_qsrv_unpack: qs.Pipeline,
    m_rows: usize,
    captured: []const RoutingEntry,
) !CrossoverRow {
    const total_pairs = m_rows * TOPK;
    const max_tiles = b256MaxTiles(total_pairs, E_SERVED);

    var layer_indices: std.ArrayListUnmanaged(usize) = .empty;
    defer layer_indices.deinit(alloc);
    for (captured, 0..) |e, idx| {
        if (e.m_rows == m_rows) try layer_indices.append(alloc, idx);
    }
    const use_captured = layer_indices.items.len > 0;
    const n_layers: usize = if (use_captured) layer_indices.items.len else 1;

    const arena_bytes: usize =
        E_SERVED * S1_N * (K_DIM / 2) +
        E_SERVED * S1_N * S1_KG * 8 +
        E_SERVED * S1_N * S1_KG * 4 +
        E_SERVED * S1_N * K_DIM +
        E_SERVED * K_DIM * (INTER_DIM / 2) +
        E_SERVED * K_DIM * S2_KG * 8 +
        E_SERVED * K_DIM * S2_KG * 4 +
        E_SERVED * K_DIM * INTER_DIM +
        m_rows * K_DIM +
        S1_KG * m_rows * 4 +
        total_pairs * INTER_DIM +
        S2_KG * total_pairs * 4 +
        total_pairs * (4 * 3 + 2) +
        max_tiles * 16 +
        total_pairs * INTER_DIM * 2 * 2 +
        m_rows * K_DIM * 4 * 2 +
        S2_MAX_OVF * 8 +
        32 * 1024 * 1024;

    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const w13_pack = try arena.allocTensor(&.{ E_SERVED, S1_N, K_DIM / 2 }, .uint8);
    const ms13 = try arena.allocTensor(&.{ E_SERVED, S1_N, S1_KG }, .uint64);
    const ws13 = try arena.allocTensor(&.{ E_SERVED, S1_N, S1_KG }, .float32);
    const w13_i8 = try arena.allocTensor(&.{ E_SERVED, S1_N, K_DIM }, .int8);
    const w2_pack = try arena.allocTensor(&.{ E_SERVED, K_DIM, INTER_DIM / 2 }, .uint8);
    const ms2 = try arena.allocTensor(&.{ E_SERVED, K_DIM, S2_KG }, .uint64);
    const ws2 = try arena.allocTensor(&.{ E_SERVED, K_DIM, S2_KG }, .float32);
    const w2_i8 = try arena.allocTensor(&.{ E_SERVED, K_DIM, INTER_DIM }, .int8);

    const xq = try arena.allocTensor(&.{ @intCast(m_rows), K_DIM }, .int8);
    const xs = try arena.allocTensor(&.{ S1_KG, @intCast(m_rows) }, .float32);
    const act_q = try arena.allocTensor(&.{ @intCast(total_pairs), INTER_DIM }, .int8);
    const act_s = try arena.allocTensor(&.{ S2_KG, @intCast(total_pairs) }, .float32);
    const inds = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(total_pairs)}, .bfloat16);
    const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
    const tcount = try arena.allocTensor(&.{1}, .uint32);
    const rmap = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const order = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const act_sw_a = try arena.allocTensor(&.{ @intCast(total_pairs), INTER_DIM }, .bfloat16);
    const act_sw_b = try arena.allocTensor(&.{ @intCast(total_pairs), INTER_DIM }, .bfloat16);
    const y_a = try arena.allocTensor(&.{ @intCast(m_rows), K_DIM }, .int32);
    const y_b = try arena.allocTensor(&.{ @intCast(m_rows), K_DIM }, .int32);
    const ovf_idx = try arena.allocTensor(&.{S2_MAX_OVF}, .uint32);
    const ovf_val = try arena.allocTensor(&.{S2_MAX_OVF}, .int32);
    const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);

    fillRandomBytes(0x1111, w13_pack.hostSlice(u8).?);
    fillRandomBytes(0x2222, std.mem.sliceAsBytes(ms13.hostSlice(u64).?));
    fillRandomF32(0x3333, ws13.hostSlice(f32).?, 0.002, 0.006);
    fillRandomBytes(0x4444, w2_pack.hostSlice(u8).?);
    fillRandomBytes(0x5555, std.mem.sliceAsBytes(ms2.hostSlice(u64).?));
    fillRandomF32(0x6666, ws2.hostSlice(f32).?, 0.002, 0.006);
    fillRandomBytes(0x8888, std.mem.sliceAsBytes(xq.hostSlice(i8).?));
    fillRandomF32(0x9999, xs.hostSlice(f32).?, 0.003, 0.005);
    fillRandomBytes(0xaaaa, std.mem.sliceAsBytes(act_q.hostSlice(i8).?));
    fillRandomF32(0xbbbb, act_s.hostSlice(f32).?, 0.003, 0.005);

    var v1_unp_w13 = try compileServedV1Unpack(alloc, ctx, w13_math, w13_pack, ms13, w13_i8, @intCast(K_DIM), @intCast(E_SERVED * S1_N));
    defer v1_unp_w13.deinit(alloc);
    var v1_unp_w2 = try compileServedV1Unpack(alloc, ctx, w2_math, w2_pack, ms2, w2_i8, @intCast(INTER_DIM), @intCast(E_SERVED * K_DIM));
    defer v1_unp_w2.deinit(alloc);

    const pso_s1_i8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, coop.COOP_STAGE1_BUNDLE);
    const pso_s1_h4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, coop.COOP_STAGE1_HINT4L_BUNDLE);
    const pso_s2_i8 = try ctx.pipelines.getOrCompileBundle(ctx.dev, coop.COOP_STAGE2_BM64_BUNDLE);
    const pso_s2_h4 = try ctx.pipelines.getOrCompileBundle(ctx.dev, coop.COOP_STAGE2_HINT4L_BM64_BUNDLE);

    const loadLayer = struct {
        fn run(
            a: std.mem.Allocator,
            li: usize,
            use_cap: bool,
            l_idxs: []const usize,
            cap: []const RoutingEntry,
            m: usize,
            tp: usize,
            inds_sl: []u32,
            scores_sl: []u16,
            tiles_sl: []u32,
            tc_sl: []u32,
            rmap_sl: []u32,
            ord_sl: []u32,
        ) !u32 {
            if (use_cap) {
                const entry = cap[l_idxs[li]];
                try fillRoutingFromHistogram(&entry.counts, tp, inds_sl, scores_sl, 0xC001_0000 ^ (@as(u64, m) << 8) ^ entry.layer);
            } else {
                fillRoutingPairs(tp, E_SERVED, .qwen4_skewed, inds_sl, scores_sl);
            }
            return buildCoopTiles(a, inds_sl, E_SERVED, tiles_sl, tc_sl, rmap_sl, ord_sl);
        }
    }.run;

    // Load layer 0 & pre-verify 0-ULP parity on the exact benchmark tensors before timing
    // (or verify fail-closed refusal when M exceeds a stage's pinned domain).
    const s1_in_domain = (m_rows >= coop.STAGE1_HINT4L_DOMAIN.min_m and m_rows <= coop.STAGE1_HINT4L_DOMAIN.max_m);
    const s2_in_domain = (m_rows >= coop.STAGE2_HINT4L_BM64_DOMAIN.min_m and m_rows <= coop.STAGE2_HINT4L_BM64_DOMAIN.max_m);
    _ = try loadLayer(alloc, 0, use_captured, layer_indices.items, captured, m_rows, total_pairs, inds.hostSlice(u32).?, scores.hostSlice(u16).?, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap.hostSlice(u32).?, order.hostSlice(u32).?);
    @memset(y_a.hostSlice(i32).?, 0);
    @memset(y_b.hostSlice(i32).?, 0);
    @memset(ovf_cnt.hostSlice(u32).?, 0);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        if (s1_in_domain) try v1_unp_w13.encode(ctx, &enc, w13_pack, ms13, w13_i8);
        if (s2_in_domain) try v1_unp_w2.encode(ctx, &enc, w2_pack, ms2, w2_i8);
        enc.memoryBarrierBuffers();
        if (s1_in_domain) {
            _ = try coop.encodeMoeCoopStage1DirectB256WithPso(&enc, pso_s1_i8, .{
                .xq = xq, .w_gu = w13_i8, .xs = xs, .ws_gu = ws13,
                .tiles = tiles, .tcount = tcount, .rmap = rmap, .act_sw = act_sw_a,
            });
            _ = try coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, pso_s1_h4, .{
                .xq = xq, .w_gu_pack = w13_pack, .ms_gu = ms13, .xs = xs, .ws_gu = ws13,
                .tiles = tiles, .tcount = tcount, .rmap = rmap, .act_sw = act_sw_b,
            });
        } else {
            try std.testing.expectError(error.InvalidShape, coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, pso_s1_h4, .{
                .xq = xq, .w_gu_pack = w13_pack, .ms_gu = ms13, .xs = xs, .ws_gu = ws13,
                .tiles = tiles, .tcount = tcount, .rmap = rmap, .act_sw = act_sw_b,
            }));
        }
        if (s2_in_domain) {
            _ = try coop.encodeMoeCoopStage2Det5B256WithPso(&enc, pso_s2_i8, .{
                .act_q = act_q, .w_dn = w2_i8, .act_s = act_s, .ws_dn = ws2,
                .tiles = tiles, .tcount = tcount, .order = order, .scores = scores,
                .y = y_a, .ovf_idx = ovf_idx, .ovf_val = ovf_val, .ovf_cnt = ovf_cnt,
                .variant = .bm64,
            });
            _ = try coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(&enc, pso_s2_h4, .{
                .act_q = act_q, .w_dn_pack = w2_pack, .ms_dn = ms2, .act_s = act_s, .ws_dn = ws2,
                .tiles = tiles, .tcount = tcount, .order = order, .scores = scores,
                .y = y_b, .ovf_idx = ovf_idx, .ovf_val = ovf_val, .ovf_cnt = ovf_cnt,
                .variant = .bm64,
            });
        } else {
            try std.testing.expectError(error.InvalidShape, coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(&enc, pso_s2_h4, .{
                .act_q = act_q, .w_dn_pack = w2_pack, .ms_dn = ms2, .act_s = act_s, .ws_dn = ws2,
                .tiles = tiles, .tcount = tcount, .order = order, .scores = scores,
                .y = y_b, .ovf_idx = ovf_idx, .ovf_val = ovf_val, .ovf_cnt = ovf_cnt,
                .variant = .bm64,
            }));
        }
        enc.end();
        _ = try cb.commitAndWait();
        if (s1_in_domain) try std.testing.expectEqualSlices(u16, act_sw_a.hostSlice(u16).?, act_sw_b.hostSlice(u16).?);
        if (s2_in_domain) try std.testing.expectEqualSlices(i32, y_a.hostSlice(i32).?, y_b.hostSlice(i32).?);
    }

    const Arm = enum(usize) {
        s1_v4_3 = 0,
        s1_qsrv = 1,
        s1_inline = 2,
        s2_v4_3 = 3,
        s2_qsrv = 4,
        s2_inline = 5,
    };
    const N_ARMS = 6;

    const Runner = struct {
        ctx: *qs.Context,
        v1_unp_w13: *const CompiledV1Unpack,
        v1_unp_w2: *const CompiledV1Unpack,
        pso_qsrv: qs.Pipeline,
        pso_s1_i8: qs.Pipeline,
        pso_s1_h4: qs.Pipeline,
        pso_s2_i8: qs.Pipeline,
        pso_s2_h4: qs.Pipeline,
        w13_pack: qs.Tensor, ms13: qs.Tensor, ws13: qs.Tensor, w13_i8: qs.Tensor,
        w2_pack: qs.Tensor, ms2: qs.Tensor, ws2: qs.Tensor, w2_i8: qs.Tensor,
        xq: qs.Tensor, xs: qs.Tensor, act_q: qs.Tensor, act_s: qs.Tensor,
        tiles: qs.Tensor, tcount: qs.Tensor, rmap: qs.Tensor, order: qs.Tensor, scores: qs.Tensor,
        act_sw: qs.Tensor, y: qs.Tensor, ovf_idx: qs.Tensor, ovf_val: qs.Tensor, ovf_cnt: qs.Tensor,

        fn run(self: @This(), arm: Arm) !f64 {
            if (@intFromEnum(arm) >= 3) {
                @memset(self.y.hostSlice(i32).?, 0);
                @memset(self.ovf_cnt.hostSlice(u32).?, 0);
            }
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            switch (arm) {
                .s1_v4_3 => {
                    try self.v1_unp_w13.encode(self.ctx, &enc, self.w13_pack, self.ms13, self.w13_i8);
                    enc.memoryBarrierBuffers();
                    _ = try coop.encodeMoeCoopStage1DirectB256WithPso(&enc, self.pso_s1_i8, .{
                        .xq = self.xq, .w_gu = self.w13_i8, .xs = self.xs, .ws_gu = self.ws13,
                        .tiles = self.tiles, .tcount = self.tcount, .rmap = self.rmap, .act_sw = self.act_sw,
                    });
                },
                .s1_qsrv => {
                    try encodeQsrvUnpack(&enc, self.pso_qsrv, self.w13_pack, self.ms13, self.w13_i8, @intCast(E_SERVED * S1_N), @intCast(K_DIM));
                    enc.memoryBarrierBuffers();
                    _ = try coop.encodeMoeCoopStage1DirectB256WithPso(&enc, self.pso_s1_i8, .{
                        .xq = self.xq, .w_gu = self.w13_i8, .xs = self.xs, .ws_gu = self.ws13,
                        .tiles = self.tiles, .tcount = self.tcount, .rmap = self.rmap, .act_sw = self.act_sw,
                    });
                },
                .s1_inline => {
                    _ = try coop.encodeMoeCoopStage1Hint4lB256WithPso(&enc, self.pso_s1_h4, .{
                        .xq = self.xq, .w_gu_pack = self.w13_pack, .ms_gu = self.ms13, .xs = self.xs, .ws_gu = self.ws13,
                        .tiles = self.tiles, .tcount = self.tcount, .rmap = self.rmap, .act_sw = self.act_sw,
                    });
                },
                .s2_v4_3 => {
                    try self.v1_unp_w2.encode(self.ctx, &enc, self.w2_pack, self.ms2, self.w2_i8);
                    enc.memoryBarrierBuffers();
                    _ = try coop.encodeMoeCoopStage2Det5B256WithPso(&enc, self.pso_s2_i8, .{
                        .act_q = self.act_q, .w_dn = self.w2_i8, .act_s = self.act_s, .ws_dn = self.ws2,
                        .tiles = self.tiles, .tcount = self.tcount, .order = self.order, .scores = self.scores,
                        .y = self.y, .ovf_idx = self.ovf_idx, .ovf_val = self.ovf_val, .ovf_cnt = self.ovf_cnt,
                        .variant = .bm64,
                    });
                },
                .s2_qsrv => {
                    try encodeQsrvUnpack(&enc, self.pso_qsrv, self.w2_pack, self.ms2, self.w2_i8, @intCast(E_SERVED * K_DIM), @intCast(INTER_DIM));
                    enc.memoryBarrierBuffers();
                    _ = try coop.encodeMoeCoopStage2Det5B256WithPso(&enc, self.pso_s2_i8, .{
                        .act_q = self.act_q, .w_dn = self.w2_i8, .act_s = self.act_s, .ws_dn = self.ws2,
                        .tiles = self.tiles, .tcount = self.tcount, .order = self.order, .scores = self.scores,
                        .y = self.y, .ovf_idx = self.ovf_idx, .ovf_val = self.ovf_val, .ovf_cnt = self.ovf_cnt,
                        .variant = .bm64,
                    });
                },
                .s2_inline => {
                    _ = try coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(&enc, self.pso_s2_h4, .{
                        .act_q = self.act_q, .w_dn_pack = self.w2_pack, .ms_dn = self.ms2, .act_s = self.act_s, .ws_dn = self.ws2,
                        .tiles = self.tiles, .tcount = self.tcount, .order = self.order, .scores = self.scores,
                        .y = self.y, .ovf_idx = self.ovf_idx, .ovf_val = self.ovf_val, .ovf_cnt = self.ovf_cnt,
                        .variant = .bm64,
                    });
                },
            }
            enc.end();
            return (try cb.commitAndWait()).elapsedMs();
        }
    };

    const runner: Runner = .{
        .ctx = ctx, .v1_unp_w13 = &v1_unp_w13, .v1_unp_w2 = &v1_unp_w2, .pso_qsrv = pso_qsrv_unpack,
        .pso_s1_i8 = pso_s1_i8, .pso_s1_h4 = pso_s1_h4, .pso_s2_i8 = pso_s2_i8, .pso_s2_h4 = pso_s2_h4,
        .w13_pack = w13_pack, .ms13 = ms13, .ws13 = ws13, .w13_i8 = w13_i8,
        .w2_pack = w2_pack, .ms2 = ms2, .ws2 = ws2, .w2_i8 = w2_i8,
        .xq = xq, .xs = xs, .act_q = act_q, .act_s = act_s,
        .tiles = tiles, .tcount = tcount, .rmap = rmap, .order = order, .scores = scores,
        .act_sw = act_sw_a, .y = y_a, .ovf_idx = ovf_idx, .ovf_val = ovf_val, .ovf_cnt = ovf_cnt,
    };

    const armActive = [N_ARMS]bool{ s1_in_domain, s1_in_domain, s1_in_domain, s2_in_domain, s2_in_domain, s2_in_domain };

    // Warmup >= 60ms across active arms
    var warm_ms: f64 = 0.0;
    var wi: usize = 0;
    while (wi < 2 or warm_ms < 60.0) : (wi += 1) {
        inline for (0..N_ARMS) |a| {
            if (armActive[a]) warm_ms += try runner.run(@enumFromInt(a));
        }
        if (!s1_in_domain and !s2_in_domain) break;
    }

    const reps_per_layer: usize = if (use_captured) 1 else 6;
    var sum_ms: [N_ARMS]f64 = @splat(0.0);
    var tile_sum: f64 = 0.0;

    for (0..n_layers) |li| {
        const tc = try loadLayer(alloc, li, use_captured, layer_indices.items, captured, m_rows, total_pairs, inds.hostSlice(u32).?, scores.hostSlice(u16).?, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap.hostSlice(u32).?, order.hostSlice(u32).?);
        tile_sum += @floatFromInt(tc);

        // Paired symmetric forward + reverse pass across active arms (A/B/C/C/B/A)
        var layer_samples: [N_ARMS][12]f64 = undefined;
        for (0..reps_per_layer) |r| {
            inline for (0..N_ARMS) |a| {
                if (armActive[a]) layer_samples[a][r * 2 + 0] = try runner.run(@enumFromInt(a));
            }
            var rev: usize = N_ARMS;
            while (rev > 0) {
                rev -= 1;
                if (armActive[rev]) layer_samples[rev][r * 2 + 1] = try runner.run(@enumFromInt(rev));
            }
        }
        const n_s = reps_per_layer * 2;
        inline for (0..N_ARMS) |a| {
            if (armActive[a]) sum_ms[a] += harness.medianUs(layer_samples[a][0..n_s]);
        }
    }

    const inv_l = 1.0 / @as(f64, @floatFromInt(n_layers));
    return .{
        .m_rows = m_rows,
        .n_layers = n_layers,
        .avg_tiles = tile_sum * inv_l,
        .s1_in_domain = s1_in_domain,
        .s2_in_domain = s2_in_domain,
        .s1_v4_3_ms = sum_ms[0] * inv_l,
        .s1_qsrv_ms = sum_ms[1] * inv_l,
        .s1_inline_ms = sum_ms[2] * inv_l,
        .s2_v4_3_ms = sum_ms[3] * inv_l,
        .s2_qsrv_ms = sum_ms[4] * inv_l,
        .s2_inline_ms = sum_ms[5] * inv_l,
    };
}

test "gpu-moe-inline-crossover-parity: 0-ULP S1 (dual-wb) & S2 (bm64) parity + boundaries + 3 S1 mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    const w13_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W13_PIPELINE);
    const w2_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W2_PIPELINE);

    try verifyLiveDomainBoundaries(&ctx);

    const s1_max = coop.STAGE1_HINT4L_DOMAIN.max_m;
    const s2_max = coop.STAGE2_HINT4L_BM64_DOMAIN.max_m;
    const test_ms = [_]struct { m: usize, dist: RouteDist, scale: f32 }{
        .{ .m = 512, .dist = .edge_counts, .scale = 5.0 }, // exercises edge rows + DET5 overflow
        .{ .m = 3402, .dist = .qwen4_skewed, .scale = 1.0 },
        .{ .m = s1_max, .dist = .qwen4_skewed, .scale = 1.0 },
        .{ .m = s2_max, .dist = .qwen4_skewed, .scale = 1.0 },
    };
    for (test_ms, 0..) |tc, idx| {
        if (idx == 3 and s2_max == s1_max) continue;
        try verifyParityCase(alloc, &ctx, w13_math, w2_math, tc.m, E_SERVED, tc.dist, tc.scale);
    }

    try verifyStage1DualWbMutants(alloc, &ctx, w13_math);
}

test "gpu-moe-inline-crossover-gate: M5 Ultra crossover sweep for S1 (dual-wb) & S2 (bm64) across 3402..8192" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    const w13_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W13_PIPELINE);
    const w2_math = try harness.servedMathModeForPipeline(SERVED_UNPACK_W2_PIPELINE);
    const pso_qsrv = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_fus__qwen4_hint4l_unpack_g16_u64",
        .msl_source = QSRV_UNPACK_MSL,
        .math_mode = w13_math,
    });

    var captured: []RoutingEntry = &.{};
    defer if (captured.len > 0) alloc.free(captured);
    if (std.c.getenv("QWEN4_ROUTING_FILE")) |c_path| {
        const path = std.mem.span(c_path);
        captured = try loadRoutingFile(alloc, path);
        std.debug.print("[crossover-GATE] loaded {d} captured layer histograms from {s}\n", .{ captured.len, path });
    } else {
        std.debug.print("[crossover-GATE] QWEN4_ROUTING_FILE not set -> using synthetic qwen4_skewed\n", .{});
    }

    const sweep_ms = [_]usize{ 3402, 4096, 4608, 5120, 5632, 6144, 7168 };
    var rows: [sweep_ms.len]CrossoverRow = undefined;
    for (sweep_ms, 0..) |m, idx| {
        rows[idx] = try runCrossoverForM(alloc, &ctx, w13_math, w2_math, pso_qsrv, m, captured);
    }

    std.debug.print("\n=== [CROSSOVER-S1] Stage 1: unpack + L157 vs inline s1_f1_dualwb (ms/layer, 40L delta ms) ===\n", .{});
    var s1_max_win_v4_3: usize = 0;
    var s1_max_win_qsrv: usize = 0;
    for (rows) |r| {
        if (!r.s1_in_domain) {
            std.debug.print("[CROSSOVER-S1] M={d:4} REFUSED (above STAGE1_HINT4L_MAX_M={d})\n", .{ r.m_rows, coop.STAGE1_HINT4L_DOMAIN.max_m });
            continue;
        }
        const d_v4 = (r.s1_v4_3_ms - r.s1_inline_ms) * N_LAYERS_MODEL;
        const d_qs = (r.s1_qsrv_ms - r.s1_inline_ms) * N_LAYERS_MODEL;
        const sv: []const u8 = if (d_v4 >= 0.0) "+" else "";
        const sq: []const u8 = if (d_qs >= 0.0) "+" else "";
        if (r.s1_inline_ms <= r.s1_v4_3_ms) s1_max_win_v4_3 = r.m_rows;
        if (r.s1_inline_ms <= r.s1_qsrv_ms) s1_max_win_qsrv = r.m_rows;
        std.debug.print(
            "[CROSSOVER-S1] M={d:4} L={d:2} tiles={d:5.1} | v4_3+L157={d:.3}ms qsrv+L157={d:.3}ms | dualwb={d:.3}ms | vs_v4_3={d:.3}x ({s}{d:.2}ms/40L) | vs_qsrv={d:.3}x ({s}{d:.2}ms/40L)\n",
            .{ r.m_rows, r.n_layers, r.avg_tiles, r.s1_v4_3_ms, r.s1_qsrv_ms, r.s1_inline_ms, r.s1_v4_3_ms / r.s1_inline_ms, sv, d_v4, r.s1_qsrv_ms / r.s1_inline_ms, sq, d_qs },
        );
    }

    std.debug.print("\n=== [CROSSOVER-S2] Stage 2: unpack + L213 vs inline s2_f1_bm64 (ms/layer, 40L delta ms) ===\n", .{});
    var s2_max_win_v4_3: usize = 0;
    var s2_max_win_qsrv: usize = 0;
    for (rows) |r| {
        if (!r.s2_in_domain) {
            std.debug.print("[CROSSOVER-S2] M={d:4} REFUSED (above STAGE2_HINT4L_MAX_M={d})\n", .{ r.m_rows, coop.STAGE2_HINT4L_BM64_DOMAIN.max_m });
            continue;
        }
        const d_v4 = (r.s2_v4_3_ms - r.s2_inline_ms) * N_LAYERS_MODEL;
        const d_qs = (r.s2_qsrv_ms - r.s2_inline_ms) * N_LAYERS_MODEL;
        const sv: []const u8 = if (d_v4 >= 0.0) "+" else "";
        const sq: []const u8 = if (d_qs >= 0.0) "+" else "";
        if (r.s2_inline_ms <= r.s2_v4_3_ms) s2_max_win_v4_3 = r.m_rows;
        if (r.s2_inline_ms <= r.s2_qsrv_ms) s2_max_win_qsrv = r.m_rows;
        std.debug.print(
            "[CROSSOVER-S2] M={d:4} L={d:2} tiles={d:5.1} | v4_3+L213={d:.3}ms qsrv+L213={d:.3}ms | bm64  ={d:.3}ms | vs_v4_3={d:.3}x ({s}{d:.2}ms/40L) | vs_qsrv={d:.3}x ({s}{d:.2}ms/40L)\n",
            .{ r.m_rows, r.n_layers, r.avg_tiles, r.s2_v4_3_ms, r.s2_qsrv_ms, r.s2_inline_ms, r.s2_v4_3_ms / r.s2_inline_ms, sv, d_v4, r.s2_qsrv_ms / r.s2_inline_ms, sq, d_qs },
        );
    }

    std.debug.print(
        "\n[CROSSOVER-SUMMARY] S1_max_win: v4_3={d} qsrv={d} | S2_max_win: v4_3={d} qsrv={d}\n",
        .{ s1_max_win_v4_3, s1_max_win_qsrv, s2_max_win_v4_3, s2_max_win_qsrv },
    );
}
