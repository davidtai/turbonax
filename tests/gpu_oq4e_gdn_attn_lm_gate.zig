// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 0-ULP parity + negative contract + standard speed gate for the
//! oQ4e decode KGDAG kernels (`groups/nax_bf16`, `groups/gdn`, `groups/qsa`):
//!   - `RowExactAffineQmvCore` (Q8-G64 single & group4, Q6-G64 BF16 & F32-direct)
//!   - `GdnOq4eDecodeStepCore` (single-dispatch conv+L2+decay/beta+F32-state+norm-gate)
//!   - `AttnOq4ePrepQkCore` + `AttnOq4eDenseSdpa{Chains,Combine}Core` (Plan 1 & Plan 2)

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const nax_bf16 = @import("turbonax_nax_bf16");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const fx = @import("oq4e_gdn_attn_lm_fixture.zig");
const harness = @import("gpu_gate_harness.zig");

const rq = nax_bf16.row_exact_qmv;

fn nax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

const AffineTensors = struct {
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,

    fn asWeights(self: AffineTensors) rq.MatrixWeights {
        return .{ .w_q = self.w_q, .scales = self.scales, .biases = self.biases };
    }
};

fn allocAffine(arena: *qs.Arena, a: fx.Affine) !AffineTensors {
    const n: i32 = @intCast(a.n);
    const k: i32 = @intCast(a.k);
    const w = try arena.allocTensor(&.{ n, @divExact(k * @as(i32, @intCast(a.bits)), 32) }, .uint32);
    const s = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    const b = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    a.fill(w.hostSlice(u32).?, s.hostSlice(u16).?, b.hostSlice(u16).?);
    return .{ .w_q = w, .scales = s, .biases = b };
}

fn firstRows(t: qs.Tensor, count: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(count);
    return v;
}

fn checkDiff(label: []const u8, rows: usize, got: qs.Tensor, want: []const u16) usize {
    const n = fx.differing(got.hostSlice(u16).?[0..want.len], want);
    if (n > 0) {
        std.debug.print("[oq4e-gdn-attn-lm] FAIL {s} (M={d}): {d}/{d} bits differ from stock MLX 0.33.0\n", .{ label, rows, n, want.len });
    }
    return n;
}

const GDN_REF_FN_NAME: [:0]const u8 = "qs_ref__gdn_oq4e_f32_gate_step";
const GDN_MUT_FN_NAME: [:0]const u8 = "qs_mut__gdn_oq4e_fast_exp_gate";

const GDN_REF_MSL: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct GdnRefParams {
    \\    uint s_steps;
    \\    float q_scale;
    \\    float eps;
    \\};
    \\
    \\static inline float ref_log1p(float x) {
    \\    const float xp1 = 1.0f + x;
    \\    if (xp1 == numeric_limits<float>::max()) return numeric_limits<float>::max();
    \\    if (xp1 == 1.0f) return x;
    \\    return x * (log(xp1) / (xp1 - 1.0f));
    \\}
    \\
    \\static inline bfloat ref_sigmoid_bf16(bfloat x) {
    \\    const bfloat ax = bfloat(fabs(float(x)));
    \\    const bfloat ex = bfloat(precise::exp(float(ax)));
    \\    const bfloat den = bfloat(1.0f + float(ex));
    \\    const bfloat y = bfloat(1.0f / float(den));
    \\    return (float(x) < 0.0f) ? y : bfloat(1.0f - float(y));
    \\}
    \\
    \\static inline float ref_btree32(float v) {
    \\    v += simd_shuffle_xor(v, ushort(1));
    \\    v += simd_shuffle_xor(v, ushort(2));
    \\    v += simd_shuffle_xor(v, ushort(4));
    \\    v += simd_shuffle_xor(v, ushort(8));
    \\    v += simd_shuffle_xor(v, ushort(16));
    \\    return v;
    \\}
    \\
    \\kernel void qs_ref__gdn_oq4e_f32_gate_step(
    \\    const device bfloat* qkv        [[buffer(0)]],
    \\    const device bfloat* z_in       [[buffer(1)]],
    \\    const device bfloat* b_in       [[buffer(2)]],
    \\    const device bfloat* a_in       [[buffer(3)]],
    \\    const device bfloat* conv_state [[buffer(4)]],
    \\    const device bfloat* conv_w     [[buffer(5)]],
    \\    const device bfloat* a_log      [[buffer(6)]],
    \\    const device bfloat* dt_bias    [[buffer(7)]],
    \\    const device float*  state_in   [[buffer(8)]],
    \\    const device bfloat* norm_w     [[buffer(9)]],
    \\    device bfloat*       conv_out   [[buffer(10)]],
    \\    device float*        state_out  [[buffer(11)]],
    \\    device bfloat*       out        [[buffer(12)]],
    \\    constant GdnRefParams& p        [[buffer(13)]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 bid [[threadgroup_position_in_grid]]
    \\) {
    \\    constexpr uint HK = 16u, HV = 32u, DK = 128u, DV = 128u, C = 8192u;
    \\    const uint hv = bid.z;
    \\    const uint hk = hv / (HV / HK);
    \\    const uint s_steps = p.s_steps;
    \\    const bfloat q_scale = bfloat(p.q_scale);
    \\    const float eps = p.eps;
    \\
    \\    threadgroup bfloat tq[128], tk[128], tv[128], ty[128];
    \\
    \\    // Initialize state_out from state_in.
    \\    for (uint dv = 0u; dv < DV; ++dv) {
    \\        const size_t base = (size_t(hv) * DV + dv) * DK + lane * 4u;
    \\        for (uint j = 0u; j < 4u; ++j) state_out[base + j] = state_in[base + j];
    \\    }
    \\
    \\    for (uint t = 0u; t < s_steps; ++t) {
    \\        for (uint kind = 0u; kind < 3u; ++kind) {
    \\            const bool is_q = (kind == 0u);
    \\            const bool is_k = (kind == 1u);
    \\            const uint head = (is_q || is_k) ? hk : hv;
    \\            const uint cb = is_q ? (head * DK) : (is_k ? (HK * DK + head * DK) : (2u * HK * DK + head * DV));
    \\            const bool write_conv = (t == 0u) && (!(is_q || is_k) || ((hv % (HV / HK)) == 0u));
    \\            bfloat act[4];
    \\            bfloat l2acc = bfloat(0.0f);
    \\            for (uint j = 0u; j < 4u; ++j) {
    \\                const uint ch = cb + lane * 4u + j;
    \\                const bfloat cs0 = conv_state[ch];
    \\                const bfloat cs1 = conv_state[C + ch];
    \\                const bfloat cs2 = conv_state[2u * C + ch];
    \\                float acc = 0.0f;
    \\                for (uint tap = 0u; tap < 3u; ++tap) {
    \\                    const uint src = t + tap;
    \\                    const bfloat xv = (src < 3u) ? ((src == 0u) ? cs0 : ((src == 1u) ? cs1 : cs2)) : qkv[size_t(src - 3u) * C + ch];
    \\                    acc += float(xv) * float(conv_w[ch * 4u + tap]);
    \\                }
    \\                const bfloat xt = qkv[size_t(t) * C + ch];
    \\                acc += float(xt) * float(conv_w[ch * 4u + 3u]);
    \\                if (write_conv) {
    \\                    const uint s0 = s_steps, s1 = s_steps + 1u, s2 = s_steps + 2u;
    \\                    conv_out[ch] = (s0 < 3u) ? ((s0 == 1u) ? cs1 : cs2) : qkv[size_t(s0 - 3u) * C + ch];
    \\                    conv_out[C + ch] = (s1 < 3u) ? cs2 : qkv[size_t(s1 - 3u) * C + ch];
    \\                    conv_out[2u * C + ch] = qkv[size_t(s2 - 3u) * C + ch];
    \\                }
    \\                const bfloat conv = bfloat(acc);
    \\                act[j] = bfloat(float(conv) * float(ref_sigmoid_bf16(conv)));
    \\                const bfloat sqv = bfloat(float(act[j]) * float(act[j]));
    \\                l2acc = bfloat(float(l2acc) + float(sqv));
    \\            }
    \\            if (is_q || is_k) {
    \\                float tv_sum = float(l2acc);
    \\                tv_sum += simd_shuffle_xor(tv_sum, ushort(16));
    \\                tv_sum += simd_shuffle_xor(tv_sum, ushort(8));
    \\                tv_sum += simd_shuffle_xor(tv_sum, ushort(4));
    \\                tv_sum += simd_shuffle_xor(tv_sum, ushort(2));
    \\                tv_sum += simd_shuffle_xor(tv_sum, ushort(1));
    \\                const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(1e-6f)));
    \\                const bfloat inv = bfloat(precise::rsqrt(float(eps_l2)));
    \\                for (uint j = 0u; j < 4u; ++j) {
    \\                    const bfloat lv = bfloat(float(act[j]) * float(inv));
    \\                    if (is_q) tq[lane * 4u + j] = bfloat(float(lv) * float(q_scale));
    \\                    else tk[lane * 4u + j] = lv;
    \\                }
    \\            } else {
    \\                for (uint j = 0u; j < 4u; ++j) tv[lane * 4u + j] = act[j];
    \\            }
    \\        }
    \\        const float beta_t = float(ref_sigmoid_bf16(b_in[t * HV + hv]));
    \\        const float apd = float(a_in[t * HV + hv]) + float(dt_bias[hv]);
    \\        const float sp_v = ref_log1p(precise::exp(apd));
    \\        const float ea = precise::exp(float(a_log[hv]));
    \\        const float gt = precise::exp(-(ea * sp_v));
    \\
    \\        const float4 kv = float4(float(tk[lane * 4u + 0u]), float(tk[lane * 4u + 1u]), float(tk[lane * 4u + 2u]), float(tk[lane * 4u + 3u]));
    \\        const float4 qv = float4(float(tq[lane * 4u + 0u]), float(tq[lane * 4u + 1u]), float(tq[lane * 4u + 2u]), float(tq[lane * 4u + 3u]));
    \\        for (uint dv = 0u; dv < DV; ++dv) {
    \\            const size_t base = (size_t(hv) * DV + dv) * DK + lane * 4u;
    \\            float4 st = float4(state_out[base + 0u], state_out[base + 1u], state_out[base + 2u], state_out[base + 3u]);
    \\            float dacc = 0.0f;
    \\            st.x = st.x * gt; dacc += st.x * kv.x;
    \\            st.y = st.y * gt; dacc += st.y * kv.y;
    \\            st.z = st.z * gt; dacc += st.z * kv.z;
    \\            st.w = st.w * gt; dacc += st.w * kv.w;
    \\            const float kv_mem = ref_btree32(dacc);
    \\            const float delta = (float(tv[dv]) - kv_mem) * beta_t;
    \\            float oacc = 0.0f;
    \\            st.x = st.x + kv.x * delta; oacc += st.x * qv.x;
    \\            st.y = st.y + kv.y * delta; oacc += st.y * qv.y;
    \\            st.z = st.z + kv.z * delta; oacc += st.z * qv.z;
    \\            st.w = st.w + kv.w * delta; oacc += st.w * qv.w;
    \\            const float row_out = ref_btree32(oacc);
    \\            state_out[base + 0u] = st.x;
    \\            state_out[base + 1u] = st.y;
    \\            state_out[base + 2u] = st.z;
    \\            state_out[base + 3u] = st.w;
    \\            if (lane == 0u) ty[dv] = bfloat(row_out);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const size_t obase = (size_t(t) * HV + hv) * DV + lane * 4u;
    \\        float x0 = float(ty[lane * 4u + 0u]);
    \\        float x1 = float(ty[lane * 4u + 1u]);
    \\        float x2 = float(ty[lane * 4u + 2u]);
    \\        float x3 = float(ty[lane * 4u + 3u]);
    \\        float sumsq = 0.0f;
    \\        sumsq += x0 * x0; sumsq += x1 * x1; sumsq += x2 * x2; sumsq += x3 * x3;
    \\        sumsq = simd_sum(sumsq);
    \\        const float inv = precise::rsqrt(sumsq / float(DV) + eps);
    \\        const uint nw = lane * 4u;
    \\        {
    \\            const bfloat n0 = norm_w[nw + 0u] * bfloat(x0 * inv);
    \\            const float z0 = float(z_in[obase + 0u]);
    \\            const float s0 = 1.0f / (1.0f + precise::exp(fabs(z0)));
    \\            out[obase + 0u] = bfloat(float(n0) * ((z0 < 0.0f) ? s0 : (1.0f - s0)));
    \\        }
    \\        {
    \\            const bfloat n1 = norm_w[nw + 1u] * bfloat(x1 * inv);
    \\            const float z1 = float(z_in[obase + 1u]);
    \\            const float s1 = 1.0f / (1.0f + precise::exp(fabs(z1)));
    \\            out[obase + 1u] = bfloat(float(n1) * ((z1 < 0.0f) ? s1 : (1.0f - s1)));
    \\        }
    \\        {
    \\            const bfloat n2 = norm_w[nw + 2u] * bfloat(x2 * inv);
    \\            const float z2 = float(z_in[obase + 2u]);
    \\            const float s2 = 1.0f / (1.0f + precise::exp(fabs(z2)));
    \\            out[obase + 2u] = bfloat(float(n2) * ((z2 < 0.0f) ? s2 : (1.0f - s2)));
    \\        }
    \\        {
    \\            const bfloat n3 = norm_w[nw + 3u] * bfloat(x3 * inv);
    \\            const float z3 = float(z_in[obase + 3u]);
    \\            const float s3 = 1.0f / (1.0f + precise::exp(fabs(z3)));
    \\            out[obase + 3u] = bfloat(float(n3) * ((z3 < 0.0f) ? s3 : (1.0f - s3)));
    \\        }
    \\    }
    \\}
    \\
;

const GdnRefArg = enum { qkv, z_in, b_in, a_in, conv_state, conv_w, a_log, dt_bias, state_in, norm_w, conv_out, state_out, out };
fn gdnRefElems(_: *const qs.op_contract.Facts(GdnRefArg), s_steps: u32) qs.op_contract.Error!std.EnumArray(GdnRefArg, u64) {
    const v_dim: u64 = fx.GDN_HV * fx.GDN_DV;
    const cs: u64 = 3 * fx.GDN_C;
    const st: u64 = fx.GDN_HV * fx.GDN_DV * fx.GDN_DK;
    return .init(.{
        .qkv = @as(u64, s_steps) * fx.GDN_C,
        .z_in = @as(u64, s_steps) * v_dim,
        .b_in = @as(u64, s_steps) * fx.GDN_HV,
        .a_in = @as(u64, s_steps) * fx.GDN_HV,
        .conv_state = cs,
        .conv_w = fx.GDN_C * 4,
        .a_log = fx.GDN_HV,
        .dt_bias = fx.GDN_HV,
        .state_in = st,
        .norm_w = fx.GDN_DV,
        .conv_out = cs,
        .state_out = st,
        .out = @as(u64, s_steps) * v_dim,
    });
}

const GdnRefLaunch = harness.RefLauncher(GdnRefArg, u32, &.{ GDN_REF_FN_NAME, GDN_MUT_FN_NAME }, .init(.{
    .qkv = .{ .slot = 0, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .z_in = .{ .slot = 1, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .b_in = .{ .slot = 2, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .a_in = .{ .slot = 3, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .conv_state = .{ .slot = 4, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .conv_w = .{ .slot = 5, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .a_log = .{ .slot = 6, .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .dt_bias = .{ .slot = 7, .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .state_in = .{ .slot = 8, .ro = true, .rank = 3, .dtype = .float32, .metal_type = "float" },
    .norm_w = .{ .slot = 9, .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .conv_out = .{ .slot = 10, .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .state_out = .{ .slot = 11, .ro = false, .rank = 3, .dtype = .float32, .metal_type = "float" },
    .out = .{ .slot = 12, .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
}), gdnRefElems);

fn replaceAllAlloc(alloc: std.mem.Allocator, src: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const count = std.mem.count(u8, src, needle);
    if (count == 0) return error.MutantNeedleMissing;
    const out_len = src.len + count * replacement.len - count * needle.len;
    const out = try alloc.alloc(u8, out_len);
    _ = std.mem.replace(u8, src, needle, replacement, out);
    return out;
}

// Reference: exact F32 log1p(x) = x * (log(1 + x) / ((1 + x) - 1)).
fn msvLog1p(x: f32) f32 {
    const xp1: f32 = 1.0 + x;
    if (xp1 == std.math.floatMax(f32)) return std.math.floatMax(f32);
    if (xp1 == 1.0) return x;
    return x * (@log(xp1) / (xp1 - 1.0));
}

// Reference: mlx-serve@6cb55125 src/kernels/gdn/decode_k1.metal:61-63, gdn_prework.metal:66-69.
fn gdnSigmoidMlxBf16(x_bf16: u16) u16 {
    const xf = fx.toF32(x_bf16);
    const ax = qs.f32ToBf16(@abs(xf));
    const ex = qs.f32ToBf16(@exp(fx.toF32(ax)));
    const den = qs.f32ToBf16(1.0 + fx.toF32(ex));
    const y = qs.f32ToBf16(1.0 / fx.toF32(den));
    return if (xf < 0.0) y else qs.f32ToBf16(1.0 - fx.toF32(y));
}

// Reference: mlx-serve@6cb55125 src/sdk/blocks/gdn/decode.zig:29-31,
// src/kernels/gdn/decode_k1.metal:64-67, src/kernels/gdn/decode_k1s_head.metal:101-108,
// src/kernels/gdn/gdn_prework.metal:71-74, src/kernels/gdn/log1p.metal:1-6.
fn gdnGateF32LogDecay(a_bf16: u16, dt_bias_bf16: u16, a_log_f32: f32) f32 {
    const apd: f32 = fx.toF32(a_bf16) + fx.toF32(dt_bias_bf16);
    const sp_v: f32 = msvLog1p(@exp(apd));
    const ea: f32 = @exp(a_log_f32);
    return -(ea * sp_v);
}

fn bf16UlpDist(a: u16, b: u16) u32 {
    if (a == b) return 0;
    const sa = if ((a & 0x8000) != 0) @as(i32, 0x8000) - @as(i32, a) else @as(i32, a);
    const sb = if ((b & 0x8000) != 0) @as(i32, 0x8000) - @as(i32, b) else @as(i32, b);
    return @abs(sa - sb);
}

fn f32UlpDist(a: f32, b: f32) u32 {
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    if (ua == ub) return 0;
    const sa: i64 = if ((ua & 0x8000_0000) != 0) @as(i64, 0x8000_0000) - @as(i64, ua) else @as(i64, ua);
    const sb: i64 = if ((ub & 0x8000_0000) != 0) @as(i64, 0x8000_0000) - @as(i64, ub) else @as(i64, ub);
    return @intCast(@abs(sa - sb));
}

fn btreeSum32Cpu(vals: [32]f32) f32 {
    var a: [16]f32 = undefined;
    for (0..16) |i| a[i] = vals[2 * i] + vals[2 * i + 1];
    var b: [8]f32 = undefined;
    for (0..8) |i| b[i] = a[2 * i] + a[2 * i + 1];
    var c: [4]f32 = undefined;
    for (0..4) |i| c[i] = b[2 * i] + b[2 * i + 1];
    return (c[0] + c[1]) + (c[2] + c[3]);
}

/// Exact CPU reference for `GdnOq4eDecodeStepCore` using the `mlx-serve@6cb55125` F32 gate `g`
/// formula (`src/sdk/blocks/gdn/decode.zig:29-31`, `src/kernels/gdn/decode_k1.metal:64-67`,
/// `src/kernels/gdn/decode_k1s_head.metal:101-108`, `src/kernels/gdn/log1p.metal:1-6`).
fn cpuRefOq4eGdnDecodeStep(
    s_steps: usize,
    qkv: []const u16,
    z_in: []const u16,
    b_in: []const u16,
    a_in: []const u16,
    conv_state: []const u16,
    conv_w: []const u16,
    a_log: []const u16,
    dt_bias: []const u16,
    state_in: []const f32,
    norm_w: []const u16,
    eps: f32,
    state_out: []f32,
    gated_out: []u16,
) void {
    const HK: usize = fx.GDN_HK;
    const HV: usize = fx.GDN_HV;
    const DK: usize = fx.GDN_DK;
    const DV: usize = fx.GDN_DV;
    const C: usize = fx.GDN_C;
    const q_scale_bf = qs.f32ToBf16(@floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(DK)))));
    @memcpy(state_out[0 .. HV * DV * DK], state_in[0 .. HV * DV * DK]);

    for (0..HV) |hv| {
        const hk = hv / (HV / HK);
        const ea: f32 = @exp(fx.toF32(a_log[hv]));
        for (0..s_steps) |t| {
            var tq: [DK]u16 = undefined;
            var tk: [DK]u16 = undefined;
            var tv: [DV]u16 = undefined;

            // Stage 1: conv1d(k=4) + SiLU + L2 Q/K norm (matching 32-lane BF16 butterfly)
            inline for (.{ 0, 1, 2 }) |kind| {
                const head = if (kind < 2) hk else hv;
                const ch_base = if (kind == 0) head * DK else if (kind == 1) HK * DK + head * DK else 2 * HK * DK + head * DV;
                var acts: [128]u16 = undefined;
                var l2_lane: [32]f32 = undefined;
                for (0..32) |lane| {
                    var l2acc: u16 = qs.f32ToBf16(0.0);
                    for (0..4) |j| {
                        const ch = ch_base + lane * 4 + j;
                        var acc: f32 = 0.0;
                        for (0..3) |tap| {
                            const src = t + tap;
                            const xv: u16 = if (src < 3) conv_state[src * C + ch] else qkv[(src - 3) * C + ch];
                            acc = @mulAdd(f32, fx.toF32(xv), fx.toF32(conv_w[ch * 4 + tap]), acc);
                        }
                        const xt = qkv[t * C + ch];
                        acc = @mulAdd(f32, fx.toF32(xt), fx.toF32(conv_w[ch * 4 + 3]), acc);
                        const conv_bf = qs.f32ToBf16(acc);
                        const act_bf = qs.f32ToBf16(fx.toF32(conv_bf) * fx.toF32(gdnSigmoidMlxBf16(conv_bf)));
                        const sq_bf = qs.f32ToBf16(fx.toF32(act_bf) * fx.toF32(act_bf));
                        l2acc = qs.f32ToBf16(fx.toF32(l2acc) + fx.toF32(sq_bf));
                        acts[lane * 4 + j] = act_bf;
                    }
                    l2_lane[lane] = fx.toF32(l2acc);
                }
                if (kind < 2) {
                    var s = l2_lane;
                    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
                        var nxt: [32]f32 = undefined;
                        for (0..32) |l| nxt[l] = s[l] + s[l ^ off];
                        s = nxt;
                    }
                    const eps_l2 = qs.f32ToBf16(fx.toF32(qs.f32ToBf16(s[0])) + fx.toF32(qs.f32ToBf16(1e-6)));
                    const inv = qs.f32ToBf16(1.0 / @sqrt(fx.toF32(eps_l2)));
                    for (0..DK) |i| {
                        const lv = qs.f32ToBf16(fx.toF32(acts[i]) * fx.toF32(inv));
                        if (kind == 0) {
                            tq[i] = qs.f32ToBf16(fx.toF32(lv) * fx.toF32(q_scale_bf));
                        } else {
                            tk[i] = lv;
                        }
                    }
                } else {
                    for (0..DV) |i| tv[i] = acts[i];
                }
            }

            // Stage 2: mlx-serve@6cb55125 F32 gate g + BF16 sigmoid beta + F32 state recurrence
            const apd: f32 = fx.toF32(a_in[t * HV + hv]) + fx.toF32(dt_bias[hv]);
            const gt: f32 = @exp(-(ea * msvLog1p(@exp(apd))));
            const beta_t: f32 = fx.toF32(gdnSigmoidMlxBf16(b_in[t * HV + hv]));

            var ty: [DV]u16 = undefined;
            for (0..DV) |dv| {
                const row = state_out[(hv * DV + dv) * DK ..][0..DK];
                var d_lane: [32]f32 = undefined;
                for (0..32) |lane| {
                    var acc: f32 = 0.0;
                    for (0..4) |j| {
                        const idx = lane * 4 + j;
                        row[idx] = row[idx] * gt;
                        acc = @mulAdd(f32, row[idx], fx.toF32(tk[idx]), acc);
                    }
                    d_lane[lane] = acc;
                }
                const kv_mem = btreeSum32Cpu(d_lane);
                const delta = (fx.toF32(tv[dv]) - kv_mem) * beta_t;
                var u_lane: [32]f32 = undefined;
                for (0..32) |lane| {
                    var acc: f32 = 0.0;
                    for (0..4) |j| {
                        const idx = lane * 4 + j;
                        row[idx] = @mulAdd(f32, fx.toF32(tk[idx]), delta, row[idx]);
                        acc = @mulAdd(f32, row[idx], fx.toF32(tq[idx]), acc);
                    }
                    u_lane[lane] = acc;
                }
                ty[dv] = qs.f32ToBf16(btreeSum32Cpu(u_lane));
            }

            // Stage 3: per-head RMSNorm(128) * norm_w * FP32 sigmoid(z) -> BF16 gated output
            var sq_lane: [32]f32 = undefined;
            for (0..32) |lane| {
                var acc: f32 = 0.0;
                for (0..4) |j| {
                    const xv = fx.toF32(ty[lane * 4 + j]);
                    acc = @mulAdd(f32, xv, xv, acc);
                }
                sq_lane[lane] = acc;
            }
            const sumsq = btreeSum32Cpu(sq_lane);
            const inv = 1.0 / @sqrt(sumsq / @as(f32, @floatFromInt(DV)) + eps);
            const out_base = (t * HV + hv) * DV;
            for (0..DV) |dv| {
                const nw = fx.toF32(norm_w[dv]);
                const n_bf = qs.f32ToBf16(nw * fx.toF32(qs.f32ToBf16(fx.toF32(ty[dv]) * inv)));
                const zv = fx.toF32(z_in[out_base + dv]);
                const sv = 1.0 / (1.0 + @exp(@abs(zv)));
                const sig_z = if (zv < 0.0) sv else (1.0 - sv);
                gated_out[out_base + dv] = qs.f32ToBf16(fx.toF32(n_bf) * sig_z);
            }
        }
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: fixture checksums match generator inputs" {
    const alloc = std.testing.allocator;
    const Sum = struct {
        fn of(comptime T: type, values: []const T) u64 {
            var s: u64 = 0;
            for (values, 1..) |v, i| s +%= @as(u64, v) *% i;
            return s;
        }
        fn ofF32(values: []const f32) u64 {
            const u = std.mem.sliceAsBytes(values);
            const u32s: []const u32 = @ptrCast(@alignCast(u));
            return of(u32, u32s);
        }
        fn weights(a: fx.Affine) !u64 {
            const w = try alloc.alloc(u32, a.words());
            defer alloc.free(w);
            const s = try alloc.alloc(u16, a.groups());
            defer alloc.free(s);
            const b = try alloc.alloc(u16, a.groups());
            defer alloc.free(b);
            a.fill(w, s, b);
            return of(u32, w) +% of(u16, s) +% of(u16, b);
        }
    };

    // GDN inputs checksum
    {
        var got: u64 = 0;
        for ([_]fx.Affine{ fx.gdn.in_qkv, fx.gdn.in_z, fx.gdn.in_b, fx.gdn.in_a, fx.gdn.out_proj }) |a| got +%= try Sum.weights(a);
        const cw = try alloc.alloc(u16, fx.GDN_C * 4);
        defer alloc.free(cw);
        fx.gdn.convW(cw[0 .. fx.GDN_C * 4]);
        got +%= Sum.of(u16, cw);
        var al: [fx.GDN_HV]u16 = undefined;
        fx.gdn.aLog(&al);
        got +%= Sum.of(u16, &al);
        var dt: [fx.GDN_HV]u16 = undefined;
        fx.gdn.dtBias(&dt);
        got +%= Sum.of(u16, &dt);
        var nw: [fx.GDN_DV]u16 = undefined;
        fx.gdn.normW(&nw);
        got +%= Sum.of(u16, &nw);
        const cs0 = try alloc.alloc(u16, 3 * fx.GDN_C);
        defer alloc.free(cs0);
        fx.gdn.convState0(cs0[0 .. 3 * fx.GDN_C]);
        got +%= Sum.of(u16, cs0);
        const st0 = try alloc.alloc(f32, fx.GDN_HV * fx.GDN_DV * fx.GDN_DK);
        defer alloc.free(st0);
        fx.gdn.state0(st0[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
        got +%= Sum.ofF32(st0);
        const x = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(x);
        fx.gdn.input(x[0 .. fx.ROWS * fx.H]);
        got +%= Sum.of(u16, x);
        try std.testing.expectEqual(fx.gdn.inputs_sum, got);
    }

    // Attention inputs checksum
    {
        var got: u64 = 0;
        for ([_]fx.Affine{ fx.attn.q_proj, fx.attn.k_proj, fx.attn.v_proj, fx.attn.idx_qk, fx.attn.o_proj }) |a| got +%= try Sum.weights(a);
        var qd: [fx.ATTN_HD]u16 = undefined;
        var kd: [fx.ATTN_HD]u16 = undefined;
        fx.attn.qNormDelta(&qd);
        fx.attn.kNormDelta(&kd);
        got +%= Sum.of(u16, &qd) +% Sum.of(u16, &kd);
        const x = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(x);
        fx.attn.input(x[0 .. fx.ROWS * fx.H]);
        got +%= Sum.of(u16, x);
        const pk = try alloc.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
        defer alloc.free(pk);
        fx.attn.pastK(pk[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
        got +%= Sum.of(u16, pk);
        const pv = try alloc.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
        defer alloc.free(pv);
        fx.attn.pastV(pv[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
        got +%= Sum.of(u16, pv);
        try std.testing.expectEqual(fx.attn.inputs_sum, got);
    }

    // LM head inputs checksum
    {
        var got: u64 = try Sum.weights(fx.lm_head.proj);
        const x = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(x);
        fx.lm_head.input(x[0 .. fx.ROWS * fx.H]);
        got +%= Sum.of(u16, x);
        try std.testing.expectEqual(fx.lm_head.inputs_sum, got);
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: GDN recurrent block 0-ULP vs stock MLX 0.33.0 (1..16 rows)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const w_qkv = try allocAffine(&arena, fx.gdn.in_qkv);
    const w_z = try allocAffine(&arena, fx.gdn.in_z);
    const w_b = try allocAffine(&arena, fx.gdn.in_b);
    const w_a = try allocAffine(&arena, fx.gdn.in_a);
    const w_out = try allocAffine(&arena, fx.gdn.out_proj);

    const conv_w = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
    fx.gdn.convW(conv_w.hostSlice(u16).?[0 .. fx.GDN_C * 4]);
    const a_log = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    fx.gdn.aLog(a_log.hostSlice(u16).?[0..fx.GDN_HV]);
    const dt_bias = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    fx.gdn.dtBias(dt_bias.hostSlice(u16).?[0..fx.GDN_HV]);
    const norm_w = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
    fx.gdn.normW(norm_w.hostSlice(u16).?[0..fx.GDN_DV]);

    const x_all = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.gdn.input(x_all.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);

    const conv_state_init = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    fx.gdn.convState0(conv_state_init.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    const state_init = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    fx.gdn.state0(state_init.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);

    const conv_in = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_out = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_out_oop = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const y_qkv = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_C }, .bfloat16);
    const y_z = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const y_a = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const y_gated = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const y_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);

    // Red-first check: existing multi-row affine_matmul at M=8 produces non-1-row bits vs stock.
    {
        const y_old = try arena.allocTensor(&.{ 8, fx.GDN_C }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(
            &ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .bits = 8, .group_size = 64 },
            firstRows(x_all, 8),
            w_qkv.w_q,
            w_qkv.scales,
            w_qkv.biases,
            y_old,
            null,
        );
        enc.end();
        _ = try cb.commitAndWait();
        const old_diff = fx.differing(y_old.hostSlice(u16).?, fx.gdn.qkv[0 .. 8 * fx.GDN_C]);
        try std.testing.expect(old_diff > 0);
    }

    // Sequential M=1 GPU ground truth (with mlx-serve@6cb55125 F32 gate g) for 0-ULP cross-M
    // invariance across M = 1..16.
    const seq_gated = try std.testing.allocator.alloc(u16, fx.ROWS * fx.GDN_HV * fx.GDN_DV);
    defer std.testing.allocator.free(seq_gated);
    const seq_out = try std.testing.allocator.alloc(u16, fx.ROWS * fx.H);
    defer std.testing.allocator.free(seq_out);
    var seq_state_shas: [fx.ROW_COUNTS.len][32]u8 = undefined;
    {
        @memcpy(conv_in.hostSlice(u16).?, conv_state_init.hostSlice(u16).?);
        @memcpy(state_io.hostSlice(f32).?, state_init.hostSlice(f32).?);
        const x_one = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);
        const qkv_one = try arena.allocTensor(&.{ 1, fx.GDN_C }, .bfloat16);
        const z_one = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
        const b_one = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
        const a_one = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
        const g_one = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
        const o_one = try arena.allocTensor(&.{ 1, fx.H }, .bfloat16);

        for (0..fx.ROWS) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * fx.H ..][0..fx.H]);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_one,
                .m0 = w_qkv.asWeights(),
                .m1 = w_z.asWeights(),
                .m2 = w_b.asWeights(),
                .m3 = w_a.asWeights(),
                .y0 = qkv_one,
                .y1 = z_one,
                .y2 = b_one,
                .y3 = a_one,
            });
            enc.memoryBarrierBuffers();
            _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkv_one,
                .z_in = z_one,
                .b_in = b_one,
                .a_in = a_one,
                .conv_state = conv_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .state_in = state_io,
                .norm_w = norm_w,
                .conv_out = conv_out,
                .state_out = state_io,
                .out = g_one,
                .eps = fx.EPS,
            });
            enc.memoryBarrierBuffers();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = g_one,
                .w_q = w_out.w_q,
                .scales = w_out.scales,
                .biases = w_out.biases,
                .y_out = o_one,
            });
            enc.end();
            _ = try cb.commitAndWait();
            @memcpy(conv_in.hostSlice(u16).?, conv_out.hostSlice(u16).?);
            @memcpy(seq_gated[r * fx.GDN_HV * fx.GDN_DV ..][0 .. fx.GDN_HV * fx.GDN_DV], g_one.hostSlice(u16).?);
            @memcpy(seq_out[r * fx.H ..][0..fx.H], o_one.hostSlice(u16).?);
            for (fx.ROW_COUNTS, 0..) |mc, si| {
                if (r + 1 == mc) {
                    seq_state_shas[si] = fx.sha256Bytes(std.mem.sliceAsBytes(state_io.hostSlice(f32).?));
                }
            }
        }
    }

    const cpu_state_ref = try std.testing.allocator.alloc(f32, fx.GDN_HV * fx.GDN_DV * fx.GDN_DK);
    defer std.testing.allocator.free(cpu_state_ref);
    const cpu_gated_ref = try std.testing.allocator.alloc(u16, fx.ROWS * fx.GDN_HV * fx.GDN_DV);
    defer std.testing.allocator.free(cpu_gated_ref);
    const ref_conv_out = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const ref_state_out = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const ref_gated = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const s1_bundle = gdn.oq4e_decode_step.allServedBundles()[0];
    const ref_pso = try harness.compileRuntimeMsl(
        &ctx,
        GDN_REF_MSL,
        GDN_REF_FN_NAME,
        s1_bundle.math_mode,
    );
    var gdn_m1_tg: [3]u32 = .{ 32, 16, 1 };

    var total_wrong: usize = 0;
    for (fx.ROW_COUNTS, 0..) |m, step_idx| {
        var inplace_state_sha: [32]u8 = undefined;
        // Test disjoint conv_out (required race-free) with BOTH in-place state_out == state_in
        // and out-of-place state_out != state_in.
        for ([_]bool{ true, false }) |state_inplace| {
            @memcpy(conv_in.hostSlice(u16).?, conv_state_init.hostSlice(u16).?);
            @memset(conv_out.hostSlice(u16).?, 0);
            @memcpy(state_io.hostSlice(f32).?, state_init.hostSlice(f32).?);
            if (!state_inplace) @memset(state_out_oop.hostSlice(f32).?, 0);
            const st_dst = if (state_inplace) state_io else state_out_oop;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_all, m),
                .m0 = w_qkv.asWeights(),
                .m1 = w_z.asWeights(),
                .m2 = w_b.asWeights(),
                .m3 = w_a.asWeights(),
                .y0 = firstRows(y_qkv, m),
                .y1 = firstRows(y_z, m),
                .y2 = firstRows(y_b, m),
                .y3 = firstRows(y_a, m),
            });
            enc.memoryBarrierBuffers();
            const gdn_step_res = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = firstRows(y_qkv, m),
                .z_in = firstRows(y_z, m),
                .b_in = firstRows(y_b, m),
                .a_in = firstRows(y_a, m),
                .conv_state = conv_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .state_in = state_io,
                .norm_w = norm_w,
                .conv_out = conv_out,
                .state_out = st_dst,
                .out = firstRows(y_gated, m),
                .eps = fx.EPS,
            });
            if (m == 1) {
                gdn_m1_tg = gdn_step_res.tg;
                try std.testing.expectEqual([3]u32{ 1, 1, fx.GDN_HV }, gdn_step_res.grid);
                try std.testing.expectEqual([3]u32{ 32, 32, 1 }, gdn_step_res.tg);
                try std.testing.expect(gdn_step_res.metrics.max_total_threads_per_threadgroup >= 1024);
            } else {
                try std.testing.expectEqual([3]u32{ 1, 1, fx.GDN_HV }, gdn_step_res.grid);
                try std.testing.expectEqual([3]u32{ 32, 16, 1 }, gdn_step_res.tg);
                try std.testing.expect(gdn_step_res.metrics.max_total_threads_per_threadgroup >= 512);
            }
            enc.memoryBarrierBuffers();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(y_gated, m),
                .w_q = w_out.w_q,
                .scales = w_out.scales,
                .biases = w_out.biases,
                .y_out = firstRows(y_out, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            // Projections & conv_out still match Stock MLX 0.33.0 at exact 0-ULP.
            total_wrong += checkDiff("gdn.qkv", m, firstRows(y_qkv, m), fx.gdn.qkv[0 .. m * fx.GDN_C]);
            total_wrong += checkDiff("gdn.z", m, firstRows(y_z, m), fx.gdn.z[0 .. m * fx.GDN_HV * fx.GDN_DV]);
            total_wrong += checkDiff("gdn.b", m, firstRows(y_b, m), fx.gdn.b[0 .. m * fx.GDN_HV]);
            total_wrong += checkDiff("gdn.a", m, firstRows(y_a, m), fx.gdn.a[0 .. m * fx.GDN_HV]);
            const got_conv_sha = fx.sha256Bytes(std.mem.sliceAsBytes(conv_out.hostSlice(u16).?));
            try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(step_idx), &got_conv_sha);

            // Multi-row M=1..16 matches sequential M=1 GPU execution at exact 0-ULP.
            total_wrong += checkDiff("gdn.gated_vs_seq_m1", m, firstRows(y_gated, m), seq_gated[0 .. m * fx.GDN_HV * fx.GDN_DV]);
            total_wrong += checkDiff("gdn.output_vs_seq_m1", m, firstRows(y_out, m), seq_out[0 .. m * fx.H]);
            const got_state_sha = fx.sha256Bytes(std.mem.sliceAsBytes(st_dst.hostSlice(f32).?));
            try std.testing.expectEqualSlices(u8, &seq_state_shas[step_idx], &got_state_sha);
            if (state_inplace) {
                inplace_state_sha = got_state_sha;
            } else {
                try std.testing.expectEqualSlices(u8, &inplace_state_sha, &got_state_sha);
            }

            // RED vs legacy BF16-softplus fixture state SHA-256: proves mlx-serve F32 gate g is active!
            try std.testing.expect(!std.mem.eql(u8, fx.gdn.stateSha256(step_idx), &got_state_sha));

            // Compare at 0 differing bits against independent GPU Metal F32-gate reference shader,
            // plus verify bounded distance against CPU reference.
            if (state_inplace) {
                @memset(ref_conv_out.hostSlice(u16).?, 0);
                @memset(ref_state_out.hostSlice(f32).?, 0);
                @memset(ref_gated.hostSlice(u16).?, 0);
                const ref_tensors: GdnRefLaunch.Tensors = .init(.{
                    .qkv = firstRows(y_qkv, m),
                    .z_in = firstRows(y_z, m),
                    .b_in = firstRows(y_b, m),
                    .a_in = firstRows(y_a, m),
                    .conv_state = conv_state_init,
                    .conv_w = conv_w,
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .state_in = state_init,
                    .norm_w = norm_w,
                    .conv_out = ref_conv_out,
                    .state_out = ref_state_out,
                    .out = firstRows(ref_gated, m),
                });
                const ref_ticket = try GdnRefLaunch.ticketForTensors(ref_tensors, @intCast(m));
                const ref_params: gdn.oq4e_decode_step.Oq4eDecodeStepParams = .{
                    .s_steps = @intCast(m),
                    .q_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(fx.GDN_DK)))),
                    .eps = fx.EPS,
                };
                {
                    var cb_ref = try ctx.beginCommandBuffer(true);
                    var enc_ref = try cb_ref.beginCompute();
                    try enc_ref.bindPipeline(ref_ticket, ref_pso);
                    try GdnRefLaunch.bindTensors(&enc_ref, ref_tensors);
                    try enc_ref.setValue(gdn.oq4e_decode_step.Oq4eDecodeStepParams, &ref_params, 13);
                    try enc_ref.launchThreadgroups(ref_ticket, .{ 1, 1, fx.GDN_HV }, .{ 32, 1, 1 });
                    enc_ref.end();
                    _ = try cb_ref.commitAndWait();
                }

                // Exact 0 differing bits vs independent GPU F32-gate reference shader on state_out, gated, conv_out!
                const ref_st_sha = fx.sha256Bytes(std.mem.sliceAsBytes(ref_state_out.hostSlice(f32).?));
                const ref_g_sha = fx.sha256Bytes(std.mem.sliceAsBytes(ref_gated.hostSlice(u16).?[0 .. m * fx.GDN_HV * fx.GDN_DV]));
                const got_g_sha = fx.sha256Bytes(std.mem.sliceAsBytes(y_gated.hostSlice(u16).?[0 .. m * fx.GDN_HV * fx.GDN_DV]));
                const ref_c_sha = fx.sha256Bytes(std.mem.sliceAsBytes(ref_conv_out.hostSlice(u16).?));
                var st_hex: [64]u8 = undefined;
                var g_hex: [64]u8 = undefined;
                _ = std.fmt.bufPrint(&st_hex, "{x}", .{ref_st_sha}) catch unreachable;
                _ = std.fmt.bufPrint(&g_hex, "{x}", .{ref_g_sha}) catch unreachable;
                std.debug.print("[oq4e-gdn-f32-ref-anchor] M={d}: state_sha={s} gated_sha={s}\n", .{ m, st_hex, g_hex });
                try std.testing.expectEqualSlices(u8, &ref_st_sha, &got_state_sha);
                try std.testing.expectEqualSlices(u8, &ref_g_sha, &got_g_sha);
                try std.testing.expectEqualSlices(u8, &ref_c_sha, &got_conv_sha);

                cpuRefOq4eGdnDecodeStep(
                    m,
                    y_qkv.hostSlice(u16).?[0 .. m * fx.GDN_C],
                    y_z.hostSlice(u16).?[0 .. m * fx.GDN_HV * fx.GDN_DV],
                    y_b.hostSlice(u16).?[0 .. m * fx.GDN_HV],
                    y_a.hostSlice(u16).?[0 .. m * fx.GDN_HV],
                    conv_state_init.hostSlice(u16).?,
                    conv_w.hostSlice(u16).?,
                    a_log.hostSlice(u16).?,
                    dt_bias.hostSlice(u16).?,
                    state_init.hostSlice(f32).?,
                    norm_w.hostSlice(u16).?,
                    fx.EPS,
                    cpu_state_ref,
                    cpu_gated_ref[0 .. m * fx.GDN_HV * fx.GDN_DV],
                );
                var max_st_err: f32 = 0.0;
                var max_st_ulp: u32 = 0;
                const got_st = st_dst.hostSlice(f32).?;
                for (got_st, cpu_state_ref) |g, w| {
                    const err = @abs(g - w);
                    if (err > max_st_err) max_st_err = err;
                    const u = f32UlpDist(g, w);
                    if (u > max_st_ulp) max_st_ulp = u;
                }
                var max_g_ulp: u32 = 0;
                var max_g_abs_err: f32 = 0.0;
                var g_diffs: usize = 0;
                const got_g = y_gated.hostSlice(u16).?[0 .. m * fx.GDN_HV * fx.GDN_DV];
                for (got_g, cpu_gated_ref[0 .. m * fx.GDN_HV * fx.GDN_DV]) |g, w| {
                    const ge = @abs(fx.toF32(g) - fx.toF32(w));
                    if (ge > max_g_abs_err) max_g_abs_err = ge;
                    if (g != w) {
                        g_diffs += 1;
                        const u = bf16UlpDist(g, w);
                        if (u > max_g_ulp) max_g_ulp = u;
                    }
                }
                std.debug.print(
                    "[oq4e-gdn-f32-gate] M={d}: gpu_ref=0-bit-exact; cpu state max_abs_err={e:.3} max_f32_ulp={d}; gated diffs={d} max_abs_err={e:.3} max_bf16_ulp={d}\n",
                    .{ m, max_st_err, max_st_ulp, g_diffs, max_g_abs_err, max_g_ulp },
                );
                // 0-bit-exact against independent GPU ref was already asserted above; the host
                // Zig CPU oracle uses ARM64 libm (`@exp`/`@log`/`1/@sqrt`) vs Metal `precise::`
                // (<= 1-2 F32 ULPs per transcendental), which can move near-zero BF16 outputs by
                // <= 1e-5 abs (<= 2 BF16 ULPs when |val| ~ 1e-5).
                try std.testing.expect(max_st_err <= 1e-5);
                try std.testing.expect(max_g_abs_err <= 1e-4);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_wrong);

    // GPU mutant check: perturbing 1 state element must break both `state_out` SHA-256 and `gated`.
    {
        @memcpy(conv_in.hostSlice(u16).?, conv_state_init.hostSlice(u16).?);
        @memset(conv_out.hostSlice(u16).?, 0);
        @memcpy(state_io.hostSlice(f32).?, state_init.hostSlice(f32).?);
        state_io.hostSlice(f32).?[0] += 0.25;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = firstRows(y_qkv, 1),
            .z_in = firstRows(y_z, 1),
            .b_in = firstRows(y_b, 1),
            .a_in = firstRows(y_a, 1),
            .conv_state = conv_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .state_in = state_io,
            .norm_w = norm_w,
            .conv_out = conv_out,
            .state_out = state_out_oop,
            .out = firstRows(y_gated, 1),
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();
        const mut_state_sha = fx.sha256Bytes(std.mem.sliceAsBytes(state_out_oop.hostSlice(f32).?));
        try std.testing.expect(!std.mem.eql(u8, &seq_state_shas[0], &mut_state_sha));
        try std.testing.expect(fx.differing(y_gated.hostSlice(u16).?[0 .. fx.GDN_HV * fx.GDN_DV], seq_gated[0 .. fx.GDN_HV * fx.GDN_DV]) > 0);
    }

    // GPU shader mutant kill: mutating `metal::precise::exp` -> `metal::fast::exp` in
    // `GdnOq4eDecodeStepCore`'s F32 gate MUST fail the 0-bit state_out SHA-256 anchor.
    {
        const alloc = std.testing.allocator;
        const m1 = try replaceAllAlloc(alloc, s1_bundle.msl_source.?, s1_bundle.fn_name_z, GDN_MUT_FN_NAME);
        defer alloc.free(m1);
        const m2 = try replaceAllAlloc(alloc, m1, "const float e = metal::precise::exp(apd);", "const float e = metal::fast::exp(apd);");
        defer alloc.free(m2);
        const m3 = try replaceAllAlloc(alloc, m2, "metal::precise::exp(float(a_log[hv]))", "metal::fast::exp(float(a_log[hv]))");
        defer alloc.free(m3);
        const mut_msl = try replaceAllAlloc(alloc, m3, "metal::precise::exp(-(ea * sp_v))", "metal::fast::exp(-(ea * sp_v))");
        defer alloc.free(mut_msl);

        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();
        const mut_pso = try harness.compileRuntimeMslWithCache(
            ctx.dev,
            &mut_cache,
            mut_msl,
            GDN_MUT_FN_NAME,
            s1_bundle.math_mode,
            &.none,
        );

        @memset(conv_out.hostSlice(u16).?, 0);
        @memset(state_out_oop.hostSlice(f32).?, 0);
        @memset(y_gated.hostSlice(u16).?, 0);
        const mut_tensors: GdnRefLaunch.Tensors = .init(.{
            .qkv = firstRows(y_qkv, 1),
            .z_in = firstRows(y_z, 1),
            .b_in = firstRows(y_b, 1),
            .a_in = firstRows(y_a, 1),
            .conv_state = conv_state_init,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .state_in = state_init,
            .norm_w = norm_w,
            .conv_out = conv_out,
            .state_out = state_out_oop,
            .out = firstRows(y_gated, 1),
        });
        const mut_ticket = try GdnRefLaunch.ticketForTensors(mut_tensors, 1);
        const mut_params: gdn.oq4e_decode_step.Oq4eDecodeStepParams = .{
            .s_steps = 1,
            .q_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(fx.GDN_DK)))),
            .eps = fx.EPS,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(mut_ticket, mut_pso);
        try GdnRefLaunch.bindTensors(&enc, mut_tensors);
        try enc.setValue(gdn.oq4e_decode_step.Oq4eDecodeStepParams, &mut_params, 13);
        try enc.launchThreadgroups(mut_ticket, .{ 1, 1, fx.GDN_HV }, gdn_m1_tg);
        enc.end();
        _ = try cb.commitAndWait();

        const fast_exp_sha = fx.sha256Bytes(std.mem.sliceAsBytes(state_out_oop.hostSlice(f32).?));
        std.debug.print("[oq4e-gdn-mutant-kill] precise::exp -> fast::exp gate mutant KILLED (sha differs={})\n", .{!std.mem.eql(u8, &seq_state_shas[0], &fast_exp_sha)});
        try std.testing.expect(!std.mem.eql(u8, &seq_state_shas[0], &fast_exp_sha));
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: WY-Prep opt-in gate_f32 matches mlx-serve F32 gate and decode step" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Test both `no_init` and `init` with F32 `a_log` at S=64 (1 chunk) and S=128 (2 chunks).
    for ([_]i32{ 64, 128 }) |s_len| {
        const nc: i32 = @divExact(s_len, 64);
        for ([_]bool{ false, true }) |has_init| {
            try arena.reset();
            const qkv = try arena.allocTensor(&.{ 1, s_len, 12288 }, .bfloat16);
            const conv_state = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
            const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
            const ab_in = try arena.allocTensor(&.{ 1, s_len, 64 }, .bfloat16);
            const a_log_f32 = try arena.allocTensor(&.{32}, .float32);
            const a_log_bf16 = try arena.allocTensor(&.{32}, .bfloat16);
            const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
            const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
            const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
            const w_out = try arena.allocTensor(&.{ 1, 32, nc, 64, 128 }, .bfloat16);
            const u_out = try arena.allocTensor(&.{ 1, 32, nc, 64, 128 }, .bfloat16);
            const a_out = try arena.allocTensor(&.{ 1, 32, nc, 64, 64 }, .bfloat16);
            const g_cum_f32 = try arena.allocTensor(&.{ 1, 32, nc, 64 }, .float32);
            const g_cum_old = try arena.allocTensor(&.{ 1, 32, nc, 64 }, .float32);
            const q_out = try arena.allocTensor(&.{ 1, s_len, 16, 128 }, .bfloat16);
            const k_out = try arena.allocTensor(&.{ 1, s_len, 16, 128 }, .bfloat16);
            const conv_out = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);

            const seed: u64 = 0x51A0_0000 +% @as(u64, @intCast(s_len)) * 10 +% @intFromBool(has_init);
            harness.fillDeterministicBf16(qkv.hostSlice(u16).?, seed +% 1, 0.25);
            harness.fillDeterministicBf16(conv_state.hostSlice(u16).?, seed +% 2, 0.25);
            harness.fillDeterministicBf16(conv_w.hostSlice(u16).?, seed +% 3, 0.25);
            harness.fillDeterministicBf16(ab_in.hostSlice(u16).?, seed +% 4, 1.5);
            for (0..32) |h| {
                const v = qs.f32ToBf16(-1.5 + 0.04 * @as(f32, @floatFromInt(h)));
                a_log_bf16.hostSlice(u16).?[h] = v;
                a_log_f32.hostSlice(f32).?[h] = fx.toF32(v);
            }
            harness.fillDeterministicBf16(dt_bias.hostSlice(u16).?, seed +% 5, 1.25);
            q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
            k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

            // Run opt-in `gate_f32 = true` and default `gate_f32 = false`.
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, .{
                    .qkv = qkv,
                    .conv_state = if (has_init) conv_state else null,
                    .conv_w = conv_w,
                    .a_in = ab_in,
                    .b_in = ab_in,
                    .a_log = a_log_f32,
                    .dt_bias = dt_bias,
                    .q_scale = q_scale,
                    .k_scale = k_scale,
                    .w = w_out,
                    .u = u_out,
                    .a = a_out,
                    .g_cum = g_cum_f32,
                    .q_out = q_out,
                    .k_out = k_out,
                    .conv_out = conv_out,
                    .gate_f32 = true,
                });
                enc.memoryBarrierBuffers();
                _ = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc, .{
                    .qkv = qkv,
                    .conv_state = if (has_init) conv_state else null,
                    .conv_w = conv_w,
                    .a_in = ab_in,
                    .b_in = ab_in,
                    .a_log = a_log_f32,
                    .dt_bias = dt_bias,
                    .q_scale = q_scale,
                    .k_scale = k_scale,
                    .w = w_out,
                    .u = u_out,
                    .a = a_out,
                    .g_cum = g_cum_old,
                    .q_out = q_out,
                    .k_out = k_out,
                    .conv_out = conv_out,
                    .gate_f32 = false,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // 1. Verify `g_cum` matches F32 gate prefix sum (both per-token delta and 64-row scan).
            const got_gc = g_cum_f32.hostSlice(f32).?;
            const old_gc = g_cum_old.hostSlice(f32).?;
            const ab_s = ab_in.hostSlice(u16).?;
            const dt_s = dt_bias.hostSlice(u16).?;
            const al_s = a_log_f32.hostSlice(f32).?;
            var max_err: f32 = 0.0;
            var max_step_err: f32 = 0.0;
            var max_old_diff: f32 = 0.0;
            for (0..32) |hv| {
                for (0..@intCast(nc)) |ci| {
                    var acc: f64 = 0.0;
                    var prev_got: f32 = 0.0;
                    for (0..64) |lr| {
                        const row = ci * 64 + lr;
                        const a_bf = ab_s[row * 64 + hv];
                        const lg = gdnGateF32LogDecay(a_bf, dt_s[hv], al_s[hv]);
                        acc += @as(f64, lg);
                        const idx = (hv * @as(usize, @intCast(nc)) + ci) * 64 + lr;
                        const got_v = got_gc[idx];
                        const step_err = @abs((got_v - prev_got) - lg);
                        if (step_err > max_step_err) max_step_err = step_err;
                        prev_got = got_v;
                        const err = @abs(got_v - @as(f32, @floatCast(acc)));
                        if (err > max_err) max_err = err;
                        const od = @abs(got_v - old_gc[idx]);
                        if (od > max_old_diff) max_old_diff = od;
                    }
                }
            }
            std.debug.print(
                "[oq4e-wy-prep-gate-f32] S={d} init={}: g_cum max_abs_err={e:.3} max_step_err={e:.3} vs_default_max_diff={e:.3}\n",
                .{ s_len, has_init, max_err, max_step_err, max_old_diff },
            );
            // Tree-scan (`simd_prefix_inclusive_sum`) over 64 negative log-decays (|g_cum| ~ 60,
            // 1 F32 ULP = 3.815e-6) stays within <= 1e-5 (<= 2 ULPs) and <= 1e-5 per-step diff,
            // vs >2.7e-2 for the legacy BF16-rounded gate.
            try std.testing.expect(max_err <= 1e-5);
            try std.testing.expect(max_step_err <= 1e-5);
            // RED vs default HINT8/HINT4L BF16-rounded gate path:
            try std.testing.expect(max_old_diff > 1e-4);

            // 2. Cross-check `exp(g_cum[t] - g_cum[t-1])` against `GdnOq4eDecodeStepCore`'s
            //    per-step decay `g[t]` on the exact same `a_in`, `dt_bias`, `a_log` inputs
            //    (with `qkv = 0, conv_state = 0`, `state_out = state_in * prod_{t=0..15} g[t]`).
            if (s_len == 64 and !has_init) {
                const dec_s: i32 = 16;
                const d_qkv = try arena.allocTensor(&.{ dec_s, 8192 }, .bfloat16);
                const d_z = try arena.allocTensor(&.{ dec_s, 4096 }, .bfloat16);
                const d_b = try arena.allocTensor(&.{ dec_s, 32 }, .bfloat16);
                const d_a = try arena.allocTensor(&.{ dec_s, 32 }, .bfloat16);
                const d_cs = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
                const d_co = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
                const d_st_in = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
                const d_st_out = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
                const d_nw = try arena.allocTensor(&.{128}, .bfloat16);
                const d_out = try arena.allocTensor(&.{ dec_s, 4096 }, .bfloat16);

                @memset(d_qkv.hostSlice(u16).?, 0);
                @memset(d_z.hostSlice(u16).?, 0);
                @memset(d_cs.hostSlice(u16).?, 0);
                @memset(d_nw.hostSlice(u16).?, qs.f32ToBf16(1.0));
                for (0..@intCast(dec_s)) |t| {
                    for (0..32) |hv| {
                        d_a.hostSlice(u16).?[t * 32 + hv] = ab_s[t * 64 + hv];
                        d_b.hostSlice(u16).?[t * 32 + hv] = ab_s[t * 64 + 32 + hv];
                    }
                }
                for (d_st_in.hostSlice(f32).?) |*slot| slot.* = 1.0;

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
                    .qkv = d_qkv,
                    .z_in = d_z,
                    .b_in = d_b,
                    .a_in = d_a,
                    .conv_state = d_cs,
                    .conv_w = conv_w,
                    .a_log = a_log_bf16,
                    .dt_bias = dt_bias,
                    .state_in = d_st_in,
                    .norm_w = d_nw,
                    .conv_out = d_co,
                    .state_out = d_st_out,
                    .out = d_out,
                    .eps = fx.EPS,
                });
                enc.end();
                _ = try cb.commitAndWait();

                var max_decay_diff: f32 = 0.0;
                for (0..32) |hv| {
                    // `exp(g_cum[15]) == prod_{t=0..15} exp(g_cum[t] - g_cum[t-1])`
                    const wy_prod = @exp(got_gc[hv * 64 + 15]);
                    const dec_prod = d_st_out.hostSlice(f32).?[hv * 128 * 128];
                    const d = @abs(wy_prod - dec_prod);
                    if (d > max_decay_diff) max_decay_diff = d;
                }
                std.debug.print("[oq4e-wy-vs-decode-decay] max_abs_diff={e:.3}\n", .{max_decay_diff});
                try std.testing.expect(max_decay_diff <= 1e-5);
            }
        }
    }

    // 3. Overflow-safety regression test (`apd = 100.0 > ~88.72`, where `exp(apd)` overflows to `+Inf`):
    //    both `GdnOq4eDecodeStepCore` (`M = 1` and `M = 4`) and `GdnWyPrepV6Core` (`gate_f32 = true`)
    //    MUST stay finite (0 NaNs, 0 Infs) with `g = -(exp(a_log) * 100.0)` and `decay == 0.0` at `a_log = 0.0`.
    {
        try arena.reset();
        const s_len: i32 = 64;
        const qkv = try arena.allocTensor(&.{ 1, s_len, 12288 }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const ab_in = try arena.allocTensor(&.{ 1, s_len, 64 }, .bfloat16);
        const a_log_f32 = try arena.allocTensor(&.{32}, .float32);
        const a_log_bf16 = try arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const w_out = try arena.allocTensor(&.{ 1, 32, 1, 64, 128 }, .bfloat16);
        const u_out = try arena.allocTensor(&.{ 1, 32, 1, 64, 128 }, .bfloat16);
        const a_out = try arena.allocTensor(&.{ 1, 32, 1, 64, 64 }, .bfloat16);
        const g_cum_f32 = try arena.allocTensor(&.{ 1, 32, 1, 64 }, .float32);
        const q_out = try arena.allocTensor(&.{ 1, s_len, 16, 128 }, .bfloat16);
        const k_out = try arena.allocTensor(&.{ 1, s_len, 16, 128 }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);

        harness.fillDeterministicBf16(qkv.hostSlice(u16).?, 0xA9D1_0001, 0.25);
        harness.fillDeterministicBf16(conv_w.hostSlice(u16).?, 0xA9D1_0002, 0.25);
        // Set a = 60.0, dt_bias = 40.0 -> apd = 100.0 (> 88.72, exp(100.0) == +Inf).
        // Even heads use a_log = 0.0 (g = -100.0, decay = 0.0); odd heads use a_log = -2.0.
        for (0..@intCast(s_len)) |row| {
            for (0..32) |hv| {
                ab_in.hostSlice(u16).?[row * 64 + hv] = qs.f32ToBf16(60.0);
                ab_in.hostSlice(u16).?[row * 64 + 32 + hv] = qs.f32ToBf16(0.5);
            }
        }
        for (0..32) |hv| {
            const al_v: f32 = if ((hv & 1) == 0) 0.0 else -2.0;
            a_log_bf16.hostSlice(u16).?[hv] = qs.f32ToBf16(al_v);
            a_log_f32.hostSlice(f32).?[hv] = al_v;
            dt_bias.hostSlice(u16).?[hv] = qs.f32ToBf16(40.0);
        }
        q_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / 128.0);
        k_scale.hostSlice(u16).?[0] = qs.f32ToBf16(1.0 / @sqrt(128.0));

        var cb_wy = try ctx.beginCommandBuffer(true);
        var enc_wy = try cb_wy.beginCompute();
        _ = try gdn.encodeWyPrepV6(ctx.dev, &ctx.pipelines, &enc_wy, .{
            .qkv = qkv,
            .conv_state = null,
            .conv_w = conv_w,
            .a_in = ab_in,
            .b_in = ab_in,
            .a_log = a_log_f32,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .w = w_out,
            .u = u_out,
            .a = a_out,
            .g_cum = g_cum_f32,
            .q_out = q_out,
            .k_out = k_out,
            .conv_out = conv_out,
            .gate_f32 = true,
        });
        enc_wy.end();
        _ = try cb_wy.commitAndWait();

        const gc = g_cum_f32.hostSlice(f32).?;
        for (0..32) |hv| {
            const want_step: f32 = -(@exp(a_log_f32.hostSlice(f32).?[hv]) * 100.0);
            for (0..64) |lr| {
                const v = gc[hv * 64 + lr];
                try std.testing.expect(std.math.isFinite(v));
                try std.testing.expect(v < 0.0);
                const want_cum: f32 = want_step * @as(f32, @floatFromInt(lr + 1));
                try std.testing.expect(@abs(v - want_cum) <= 1e-2);
            }
        }

        // Now verify `GdnOq4eDecodeStepCore` at BOTH `M = 1` (32-SG) and `M = 4` (16-SG) with `apd = 100.0`:
        for ([_]usize{ 1, 4 }) |m_ov| {
            const mi: i32 = @intCast(m_ov);
            const d_qkv = try arena.allocTensor(&.{ mi, 8192 }, .bfloat16);
            const d_z = try arena.allocTensor(&.{ mi, 4096 }, .bfloat16);
            const d_b = try arena.allocTensor(&.{ mi, 32 }, .bfloat16);
            const d_a = try arena.allocTensor(&.{ mi, 32 }, .bfloat16);
            const d_cs = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
            const d_co = try arena.allocTensor(&.{ 3, 8192 }, .bfloat16);
            const d_st_in = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
            const d_st_out = try arena.allocTensor(&.{ 32, 128, 128 }, .float32);
            const d_nw = try arena.allocTensor(&.{128}, .bfloat16);
            const d_out = try arena.allocTensor(&.{ mi, 4096 }, .bfloat16);

            // Case A: qkv = 0, conv_state = 0 -> pure decay check (`a_log = 0.0` gives exact `decay == 0.0`, `state_out == 0.0`).
            @memset(d_qkv.hostSlice(u16).?, 0);
            @memset(d_z.hostSlice(u16).?, qs.f32ToBf16(1.0));
            @memset(d_cs.hostSlice(u16).?, 0);
            @memset(d_nw.hostSlice(u16).?, qs.f32ToBf16(1.0));
            for (0..m_ov) |t| {
                for (0..32) |hv| {
                    d_a.hostSlice(u16).?[t * 32 + hv] = qs.f32ToBf16(60.0);
                    d_b.hostSlice(u16).?[t * 32 + hv] = qs.f32ToBf16(0.5);
                }
            }
            for (d_st_in.hostSlice(f32).?) |*slot| slot.* = 1.5;

            var cb_d0 = try ctx.beginCommandBuffer(true);
            var enc_d0 = try cb_d0.beginCompute();
            _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc_d0, .{
                .qkv = d_qkv,
                .z_in = d_z,
                .b_in = d_b,
                .a_in = d_a,
                .conv_state = d_cs,
                .conv_w = conv_w,
                .a_log = a_log_bf16,
                .dt_bias = dt_bias,
                .state_in = d_st_in,
                .norm_w = d_nw,
                .conv_out = d_co,
                .state_out = d_st_out,
                .out = d_out,
                .eps = fx.EPS,
            });
            enc_d0.end();
            _ = try cb_d0.commitAndWait();

            for (0..32) |hv| {
                const st_h = d_st_out.hostSlice(f32).?[hv * 128 * 128 ..][0 .. 128 * 128];
                for (st_h) |v| {
                    try std.testing.expect(std.math.isFinite(v));
                    if ((hv & 1) == 0) try std.testing.expectEqual(@as(f32, 0.0), v);
                }
            }
            for (d_out.hostSlice(u16).?) |u| try std.testing.expect(std.math.isFinite(fx.toF32(u)));

            // Case B: non-zero qkv/conv_state + apd = 100.0 -> full recurrence stays finite (0 NaNs/Infs).
            harness.fillDeterministicBf16(d_qkv.hostSlice(u16).?, 0xA9D2_0000 +% m_ov, 0.25);
            harness.fillDeterministicBf16(d_cs.hostSlice(u16).?, 0xA9D3_0000 +% m_ov, 0.25);
            var cb_d1 = try ctx.beginCommandBuffer(true);
            var enc_d1 = try cb_d1.beginCompute();
            _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc_d1, .{
                .qkv = d_qkv,
                .z_in = d_z,
                .b_in = d_b,
                .a_in = d_a,
                .conv_state = d_cs,
                .conv_w = conv_w,
                .a_log = a_log_bf16,
                .dt_bias = dt_bias,
                .state_in = d_st_in,
                .norm_w = d_nw,
                .conv_out = d_co,
                .state_out = d_st_out,
                .out = d_out,
                .eps = fx.EPS,
            });
            enc_d1.end();
            _ = try cb_d1.commitAndWait();

            for (d_st_out.hostSlice(f32).?) |v| try std.testing.expect(std.math.isFinite(v));
            for (d_out.hostSlice(u16).?) |u| try std.testing.expect(std.math.isFinite(fx.toF32(u)));
        }
        std.debug.print("[oq4e-gdn-apd100-overflow] PASS: WY-Prep(gate_f32=true) + DecodeStep(M=1,M=4) apd=100.0 finite & decay==0.0 at a_log=0\n", .{});
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: full attention dense block 0-ULP vs stock MLX 0.33.0 (Plan 1 & Plan 2, 1..16 rows)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(160 * 1024 * 1024);
    defer arena.deinit();

    const w_q = try allocAffine(&arena, fx.attn.q_proj);
    const w_k = try allocAffine(&arena, fx.attn.k_proj);
    const w_v = try allocAffine(&arena, fx.attn.v_proj);
    const w_i = try allocAffine(&arena, fx.attn.idx_qk);
    const w_o = try allocAffine(&arena, fx.attn.o_proj);

    const q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.qScaleF32(q_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    const k_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.kScaleF32(k_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    fx.attn.invFreq(inv_freq.hostSlice(f32).?[0 .. fx.ATTN_ROT / 2]);

    const x_all = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.attn.input(x_all.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);

    const past_k_src = try std.testing.allocator.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
    defer std.testing.allocator.free(past_k_src);
    fx.attn.pastK(past_k_src[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
    const past_v_src = try std.testing.allocator.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
    defer std.testing.allocator.free(past_v_src);
    fx.attn.pastV(past_v_src[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);

    const kv_max_seq: usize = fx.ATTN_PAST_P2 + fx.ROWS;
    const kv_k_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);
    const kv_v_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);

    const y_q = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const y_k = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const y_v = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const y_i = try arena.allocTensor(&.{ fx.ROWS, (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const sdpa_out = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const br_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);

    const sc_maxs = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_sums = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_p1_outs = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * fx.ATTN_HD * 32}, .float32);
    const sc_p2_parts = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS * fx.ATTN_HD}, .bfloat16);

    const sdpa_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, fx.ATTN_HD)));
    var total_wrong: usize = 0;

    // Red-first check: rounding (1 + q_norm_delta) to BF16 fails stock parity!
    {
        const bad_q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
        var qd: [fx.ATTN_HD]u16 = undefined;
        fx.attn.qNormDelta(&qd);
        for (qd, 0..) |v, i| {
            const sum_bf16 = qs.f32ToBf16(1.0 + fx.toF32(v));
            bad_q_scale.hostSlice(f32).?[i] = fx.toF32(sum_bf16);
        }
        const q_rot1 = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 1, fx.ATTN_HD }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, 1),
            .m0 = w_q.asWeights(),
            .m1 = w_k.asWeights(),
            .m2 = w_v.asWeights(),
            .m3 = w_i.asWeights(),
            .y0 = firstRows(y_q, 1),
            .y1 = firstRows(y_k, 1),
            .y2 = firstRows(y_v, 1),
            .y3 = firstRows(y_i, 1),
        });
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = firstRows(y_q, 1),
            .k_proj = firstRows(y_k, 1),
            .v_proj = firstRows(y_v, 1),
            .q_scale = bad_q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = q_rot1,
            .kv_k_cache = kv_k_cache,
            .kv_v_cache = kv_v_cache,
            .gate_sig = firstRows(gate_sig, 1),
            .kv_pos = fx.ATTN_PAST_P1,
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();
        var bad_diffs: usize = 0;
        const got_q1 = q_rot1.hostSlice(u16).?;
        for (0..fx.ATTN_HQ) |h| {
            const want_off = (h * fx.ROWS + 0) * fx.ATTN_HD;
            bad_diffs += fx.differing(got_q1[h * fx.ATTN_HD ..][0..fx.ATTN_HD], fx.attn.plan1.queries[want_off..][0..fx.ATTN_HD]);
        }
        try std.testing.expect(bad_diffs > 0);
    }

    const plans = [_]struct {
        past: usize,
        ref_rows: usize,
        ms: []const usize,
        queries: []const u16,
        keys: []const u16,
        gated: []const u16,
        output: []const u16,
        sdpa_label: []const u8,
        out_label: []const u8,
    }{
        .{ .past = fx.ATTN_PAST_SHORT, .ref_rows = fx.ROWS, .ms = &fx.ROW_COUNTS, .queries = fx.attn.short_p1.queries, .keys = fx.attn.short_p1.keys, .gated = fx.attn.short_p1.gated, .output = fx.attn.short_p1.output, .sdpa_label = "short_p1.sdpa_out", .out_label = "short_p1.br_out" },
        .{ .past = fx.ATTN_PAST_P1, .ref_rows = fx.ROWS, .ms = &fx.ROW_COUNTS, .queries = fx.attn.plan1.queries, .keys = fx.attn.plan1.keys, .gated = fx.attn.plan1.gated, .output = fx.attn.plan1.output, .sdpa_label = "plan1.sdpa_out", .out_label = "plan1.br_out" },
        .{ .past = fx.ATTN_PAST_STRADDLE, .ref_rows = fx.ATTN_STRADDLE_ROWS, .ms = &.{fx.ATTN_STRADDLE_ROWS}, .queries = fx.attn.straddle.queries, .keys = fx.attn.straddle.keys, .gated = fx.attn.straddle.gated, .output = fx.attn.straddle.output, .sdpa_label = "straddle.sdpa_out", .out_label = "straddle.br_out" },
        .{ .past = fx.ATTN_PAST_P2, .ref_rows = fx.ROWS, .ms = &fx.ROW_COUNTS, .queries = fx.attn.plan2.queries, .keys = fx.attn.plan2.keys, .gated = fx.attn.plan2.gated, .output = fx.attn.plan2.output, .sdpa_label = "plan2.sdpa_out", .out_label = "plan2.br_out" },
    };

    for (plans) |pl| {
        for (pl.ms) |m| {
            // Reset past KV cache
            const kk = kv_k_cache.hostSlice(u16).?;
            const vv = kv_v_cache.hostSlice(u16).?;
            for (0..fx.ATTN_HKV) |kvh| {
                const src_off = kvh * fx.ATTN_PAST_P2 * fx.ATTN_HD;
                const dst_off = kvh * kv_max_seq * fx.ATTN_HD;
                @memcpy(kk[dst_off..][0 .. pl.past * fx.ATTN_HD], past_k_src[src_off..][0 .. pl.past * fx.ATTN_HD]);
                @memcpy(vv[dst_off..][0 .. pl.past * fx.ATTN_HD], past_v_src[src_off..][0 .. pl.past * fx.ATTN_HD]);
            }

            const q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, @intCast(m), fx.ATTN_HD }, .bfloat16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_all, m),
                .m0 = w_q.asWeights(),
                .m1 = w_k.asWeights(),
                .m2 = w_v.asWeights(),
                .m3 = w_i.asWeights(),
                .y0 = firstRows(y_q, m),
                .y1 = firstRows(y_k, m),
                .y2 = firstRows(y_v, m),
                .y3 = firstRows(y_i, m),
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = firstRows(y_q, m),
                .k_proj = firstRows(y_k, m),
                .v_proj = firstRows(y_v, m),
                .q_scale = q_scale,
                .k_scale = k_scale,
                .inv_freq = inv_freq,
                .queries = q_rot,
                .kv_k_cache = kv_k_cache,
                .kv_v_cache = kv_v_cache,
                .gate_sig = firstRows(gate_sig, m),
                .kv_pos = @intCast(pl.past),
                .eps = fx.EPS,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_rot,
                .kv_k_cache = kv_k_cache,
                .kv_v_cache = kv_v_cache,
                .gate_in = firstRows(gate_sig, m),
                .out = firstRows(sdpa_out, m),
                .n_keys = @intCast(pl.past + m),
                .scale = sdpa_scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{
                    .maxs = sc_maxs,
                    .sums = sc_sums,
                    .p1_outs = sc_p1_outs,
                    .p2_partials = sc_p2_parts,
                },
            });
            enc.memoryBarrierBuffers();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(sdpa_out, m),
                .w_q = w_o.w_q,
                .scales = w_o.scales,
                .biases = w_o.biases,
                .y_out = firstRows(br_out, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("attn.q_out", m, firstRows(y_q, m), fx.attn.q_out[0 .. m * fx.ATTN_HQ * 2 * fx.ATTN_HD]);
            total_wrong += checkDiff("attn.k_out", m, firstRows(y_k, m), fx.attn.k_out[0 .. m * fx.ATTN_HKV * fx.ATTN_HD]);
            total_wrong += checkDiff("attn.v_out", m, firstRows(y_v, m), fx.attn.v_out[0 .. m * fx.ATTN_HKV * fx.ATTN_HD]);
            total_wrong += checkDiff("attn.idx_out", m, firstRows(y_i, m), fx.attn.idx_out[0 .. m * (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD]);
            total_wrong += checkDiff("attn.gate_sig", m, firstRows(gate_sig, m), fx.attn.gate_sig[0 .. m * fx.ATTN_HQ * fx.ATTN_HD]);

            // Check queries [1, HQ, m, D] and appended keys in kv_k_cache
            const got_q = q_rot.hostSlice(u16).?;
            for (0..fx.ATTN_HQ) |h| {
                for (0..m) |r| {
                    const got_off = (h * m + r) * fx.ATTN_HD;
                    const want_off = (h * pl.ref_rows + r) * fx.ATTN_HD;
                    total_wrong += fx.differing(got_q[got_off..][0..fx.ATTN_HD], pl.queries[want_off..][0..fx.ATTN_HD]);
                }
            }
            for (0..fx.ATTN_HKV) |kvh| {
                for (0..m) |r| {
                    const got_off = (kvh * kv_max_seq + pl.past + r) * fx.ATTN_HD;
                    const want_off = (kvh * pl.ref_rows + r) * fx.ATTN_HD;
                    total_wrong += fx.differing(kk[got_off..][0..fx.ATTN_HD], pl.keys[want_off..][0..fx.ATTN_HD]);
                }
            }

            total_wrong += checkDiff(pl.sdpa_label, m, firstRows(sdpa_out, m), pl.gated[0 .. m * fx.ATTN_HQ * fx.ATTN_HD]);
            total_wrong += checkDiff(pl.out_label, m, firstRows(br_out, m), pl.output[0 .. m * fx.H]);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

const PrepMutantRun = struct {
    fn dispatch(ctx: *qs.Context, pso: qs.Pipeline, spec: qsa.Oq4ePrepQkSpec) anyerror!void {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa.oq4e_attn_decode.encodeOq4ePrepQkPipeline(&enc, spec, pso);
        enc.end();
        _ = try cb.commitAndWait();
    }
};

/// Copies the first `m` rows of each head from a stock reference `[heads, ref_rows, D]` to rows `at..` of `[heads, dst_rows, D]`.
fn placeHeadRows(dst: []u16, dst_rows: usize, at: usize, src: []const u16, ref_rows: usize, heads: usize, m: usize) void {
    for (0..heads) |h| {
        @memcpy(dst[(h * dst_rows + at) * fx.ATTN_HD ..][0 .. m * fx.ATTN_HD], src[h * ref_rows * fx.ATTN_HD ..][0 .. m * fx.ATTN_HD]);
    }
}

/// The same for values, whose reference is `[rows, heads, D]`.
fn placeValueRows(dst: []u16, dst_rows: usize, at: usize, m: usize) void {
    for (0..fx.ATTN_HKV) |h| for (0..m) |r| {
        @memcpy(dst[(h * dst_rows + at + r) * fx.ATTN_HD ..][0..fx.ATTN_HD], fx.attn.v_out[(r * fx.ATTN_HKV + h) * fx.ATTN_HD ..][0..fx.ATTN_HD]);
    };
}

test "gpu-oq4e-gdn-attn-lm-parity: prep QK rotates for kv_pos and writes the cache at kv_write_pos" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const cache_rows = 24;
    const cache_elems = fx.ATTN_HKV * cache_rows * fx.ATTN_HD;
    const cache_shape = [_]i32{ 1, fx.ATTN_HKV, cache_rows, fx.ATTN_HD };
    const unwritten: u16 = 0x7FA5; // a NaN that no reference holds

    const q_proj = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    @memcpy(q_proj.hostSlice(u16).?[0..fx.attn.q_out.len], fx.attn.q_out[0..]);
    const k_proj = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    @memcpy(k_proj.hostSlice(u16).?[0..fx.attn.k_out.len], fx.attn.k_out[0..]);
    const v_proj = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    @memcpy(v_proj.hostSlice(u16).?[0..fx.attn.v_out.len], fx.attn.v_out[0..]);
    const q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.qScaleF32(q_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    const k_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.kScaleF32(k_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    fx.attn.invFreq(inv_freq.hostSlice(f32).?[0 .. fx.ATTN_ROT / 2]);

    const kv_k = try arena.allocTensor(&cache_shape, .bfloat16);
    const kv_v = try arena.allocTensor(&cache_shape, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const want = try allocator.alloc(u16, cache_elems);
    defer allocator.free(want);

    const cases = [_]struct { rope: u32, write: u32, queries: []const u16, keys: []const u16 }{
        // An MTP head on the dense cache: it rotates for one position more than it writes to.
        .{ .rope = fx.ATTN_PAST_SHORT, .write = fx.ATTN_PAST_SHORT - 1, .queries = fx.attn.short_p1.queries, .keys = fx.attn.short_p1.keys },
        // Its draft cache: the row is the draft's index, and the rotation is past the end of the cache.
        .{ .rope = fx.ATTN_PAST_P1, .write = 0, .queries = fx.attn.plan1.queries, .keys = fx.attn.plan1.keys },
        .{ .rope = fx.ATTN_PAST_P1, .write = cache_rows - fx.ROWS, .queries = fx.attn.plan1.queries, .keys = fx.attn.plan1.keys },
    };
    var wrong: usize = 0;
    for (cases) |c| for (fx.ROW_COUNTS) |m| {
        const queries = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, @intCast(m), fx.ATTN_HD }, .bfloat16);
        for ([_]qs.Tensor{ queries, kv_k, kv_v, gate_sig }) |t| @memset(t.hostSlice(u16).?, unwritten);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = firstRows(q_proj, m),
            .k_proj = firstRows(k_proj, m),
            .v_proj = firstRows(v_proj, m),
            .q_scale = q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = queries,
            .kv_k_cache = kv_k,
            .kv_v_cache = kv_v,
            .gate_sig = firstRows(gate_sig, m),
            .kv_pos = c.rope,
            .kv_write_pos = c.write,
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const want_q = try allocator.alloc(u16, fx.ATTN_HQ * m * fx.ATTN_HD);
        defer allocator.free(want_q);
        placeHeadRows(want_q, m, 0, c.queries, fx.ROWS, fx.ATTN_HQ, m);
        wrong += checkDiff("prep.queries", m, queries, want_q);
        wrong += checkDiff("prep.gate_sig", m, gate_sig, fx.attn.gate_sig[0 .. m * fx.ATTN_HQ * fx.ATTN_HD]);
        // The whole cache: the written rows, and every other cell as it was.
        @memset(want, unwritten);
        placeHeadRows(want, cache_rows, c.write, c.keys, fx.ROWS, fx.ATTN_HKV, m);
        wrong += checkDiff("prep.kv_k_cache", m, kv_k, want);
        @memset(want, unwritten);
        placeValueRows(want, cache_rows, c.write, m);
        wrong += checkDiff("prep.kv_v_cache", m, kv_v, want);
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);

    // Each use of a position, with the other one put in its place.
    const m = 4;
    const c = cases[0];
    const q_shape = [_]i32{ 1, fx.ATTN_HQ, m, fx.ATTN_HD };
    const v1_q = try harness.allocGuardedTensor(&arena, &q_shape, .bfloat16, false);
    const v2_q = try harness.allocGuardedTensor(&arena, &q_shape, .bfloat16, true);
    const v1_k = try harness.allocGuardedTensor(&arena, &cache_shape, .bfloat16, false);
    const v2_k = try harness.allocGuardedTensor(&arena, &cache_shape, .bfloat16, true);
    const v1_v = try harness.allocGuardedTensor(&arena, &cache_shape, .bfloat16, false);
    const v2_v = try harness.allocGuardedTensor(&arena, &cache_shape, .bfloat16, true);
    placeHeadRows(v1_q.view.hostSlice(u16).?, m, 0, c.queries, fx.ROWS, fx.ATTN_HQ, m);
    placeHeadRows(v1_k.view.hostSlice(u16).?, cache_rows, c.write, c.keys, fx.ROWS, fx.ATTN_HKV, m);
    placeValueRows(v1_v.view.hostSlice(u16).?, cache_rows, c.write, m);
    const written = try allocator.alloc(bool, cache_elems);
    defer allocator.free(written);
    for (written, 0..) |*w, i| {
        const row = (i / fx.ATTN_HD) % cache_rows;
        w.* = row >= c.write and row < c.write + m;
    }

    const bundle = qsa.oq4e_attn_decode.allServedBundles()[0];
    try harness.runGpuMutantSuite(
        qsa.Oq4ePrepQkSpec,
        allocator,
        &ctx,
        "AttnOq4ePrepQkCore",
        bundle.fn_name_z,
        bundle.msl_source.?,
        bundle.math_mode,
        &.{
            .{ .name = "prep.queries", .v1 = v1_q, .v2 = v2_q },
            .{ .name = "prep.kv_k_cache", .v1 = v1_k, .v2 = v2_k, .written_mask = written },
            .{ .name = "prep.kv_v_cache", .v1 = v1_v, .v2 = v2_v, .written_mask = written },
        },
        &.{
            .{ .patch = .{
                .name = "prep_rotates_for_write_pos",
                .site_class = .rounding,
                .needle = "const float pos = float(kv_pos + t);",
                .replacement = "const float pos = float(kv_write_pos + t);",
            }, .killed_outputs = &.{ .{ .output_idx = 0 }, .{ .output_idx = 1 } }, .unchanged_outputs = &.{2} },
            .{ .patch = .{
                .name = "prep_writes_keys_at_kv_pos",
                .site_class = .indexing,
                .needle = "size_t(kv_max_seq) + size_t(kv_write_pos + t)) * size_t(kD));",
                .replacement = "size_t(kv_max_seq) + size_t(kv_pos + t)) * size_t(kD));",
            }, .killed_outputs = &.{.{ .output_idx = 1 }}, .unchanged_outputs = &.{ 0, 2 } },
            .{ .patch = .{
                .name = "prep_writes_values_at_kv_pos",
                .site_class = .stride,
                .needle = "size_t(kv_max_seq) + size_t(kv_write_pos + t)) * size_t(kD) + lid",
                .replacement = "size_t(kv_max_seq) + size_t(kv_pos + t)) * size_t(kD) + lid",
            }, .killed_outputs = &.{.{ .output_idx = 2 }}, .unchanged_outputs = &.{ 0, 1 } },
        },
        .{
            .q_proj = firstRows(q_proj, m),
            .k_proj = firstRows(k_proj, m),
            .v_proj = firstRows(v_proj, m),
            .q_scale = q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = v2_q.view,
            .kv_k_cache = v2_k.view,
            .kv_v_cache = v2_v.view,
            .gate_sig = firstRows(gate_sig, m),
            .kv_pos = c.rope,
            .kv_write_pos = c.write,
            .eps = fx.EPS,
        },
        PrepMutantRun.dispatch,
    );

    // Refused: a write past the cache, also when the sum would wrap, and a rotation position that leaves i32.
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const refused = [_]struct { rope: u32, write: ?u32 }{
        .{ .rope = 0, .write = cache_rows - m + 1 },
        .{ .rope = 0, .write = std.math.maxInt(u32) },
        .{ .rope = cache_rows, .write = null },
        .{ .rope = std.math.maxInt(i32) - m + 1, .write = 0 },
    };
    for (refused) |r| {
        try std.testing.expectError(error.InvalidShape, qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = firstRows(q_proj, m),
            .k_proj = firstRows(k_proj, m),
            .v_proj = firstRows(v_proj, m),
            .q_scale = q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = v2_q.view,
            .kv_k_cache = v2_k.view,
            .kv_v_cache = v2_v.view,
            .gate_sig = firstRows(gate_sig, m),
            .kv_pos = r.rope,
            .kv_write_pos = r.write,
            .eps = fx.EPS,
        }));
    }
    enc.end();
    _ = try cb.commitAndWait();
}

test "gpu-oq4e-gdn-attn-lm-parity: LM head Q6-G64 0-ULP vs stock MLX 0.33.0 (BF16 & direct F32, 1..16 rows)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const w_lm = try allocAffine(&arena, fx.lm_head.proj);
    const x_all = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.lm_head.input(x_all.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const y_bf16 = try arena.allocTensor(&.{ fx.ROWS, fx.LM_VOCAB }, .bfloat16);
    const y_f32 = try arena.allocTensor(&.{ fx.ROWS, fx.LM_VOCAB }, .float32);

    var total_wrong: usize = 0;
    for (fx.ROW_COUNTS) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w_lm.w_q,
            .scales = w_lm.scales,
            .biases = w_lm.biases,
            .y_out = firstRows(y_bf16, m),
        });
        _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w_lm.w_q,
            .scales = w_lm.scales,
            .biases = w_lm.biases,
            .y_out = firstRows(y_f32, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const want = fx.lm_head.logits[0 .. m * fx.LM_VOCAB];
        total_wrong += checkDiff("lm_head.bf16", m, firstRows(y_bf16, m), want);
        // Direct F32 store must be bit-identical to widening BF16->F32
        const f32s = y_f32.hostSlice(f32).?[0 .. m * fx.LM_VOCAB];
        for (f32s, want) |got_f, want_bf16| {
            const want_bits: u32 = @as(u32, want_bf16) << 16;
            const got_bits: u32 = @bitCast(got_f);
            if (got_bits != want_bits) total_wrong += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

fn tailSplitMix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillExactDyadicX(dst: []u16, seed: u64) void {
    var st = seed;
    for (dst) |*v| {
        const idx: i32 = @as(i32, @intCast(tailSplitMix64(&st) % 9)) - 4; // [-4..4] exact integer
        v.* = qs.f32ToBf16(@floatFromInt(idx));
    }
}

fn fillExactDyadicAffine(arena: *qs.Arena, comptime bits: u32, n: usize, k: usize, seed: u64) !AffineTensors {
    const w_cols: usize = (k * bits) / 32;
    const g_cols: usize = k / 64;
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(w_cols) }, .uint32);
    const s = try arena.allocTensor(&.{ @intCast(n), @intCast(g_cols) }, .bfloat16);
    const b = try arena.allocTensor(&.{ @intCast(n), @intCast(g_cols) }, .bfloat16);
    var st = seed;
    for (w.hostSlice(u32).?) |*v| v.* = @truncate(tailSplitMix64(&st));
    const scale_lut = [_]f32{ 0.0625, 0.125, 0.25, 0.5 };
    const bias_lut = [_]f32{ -1.0, -0.5, -0.25, 0.0, 0.25, 0.5 };
    for (s.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(scale_lut[tailSplitMix64(&st) % scale_lut.len]);
    for (b.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(bias_lut[tailSplitMix64(&st) % bias_lut.len]);
    return .{ .w_q = w, .scales = s, .biases = b };
}

fn cpuRefAffineQmv(
    comptime bits: u32,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: []const u16,
    w_u32: []const u32,
    scales_bf16: []const u16,
    biases_bf16: []const u16,
    out_bf16: []u16,
) void {
    const w_row_bytes: usize = (k * bits) / 8;
    const g_cols: usize = k / 64;
    const w_bytes = std.mem.sliceAsBytes(w_u32);
    for (0..m) |r| {
        for (0..n) |c| {
            var acc: f32 = 0.0;
            const row_w = w_bytes[c * w_row_bytes ..][0..w_row_bytes];
            for (0..g_cols) |g| {
                const sv = fx.toF32(scales_bf16[c * g_cols + g]);
                const bv = fx.toF32(biases_bf16[c * g_cols + g]);
                var gdot: f32 = 0.0;
                var gsum: f32 = 0.0;
                for (0..64) |gi| {
                    const ki = g * 64 + gi;
                    const xv = fx.toF32(x_bf16[r * k + ki]);
                    const q_val: u32 = if (bits == 8)
                        row_w[ki]
                    else blk: {
                        const bit_off = ki * 6;
                        const bo = bit_off >> 3;
                        const sh: u4 = @intCast(bit_off & 7);
                        const lo_byte: u16 = row_w[bo];
                        const hi_byte: u16 = if (bo + 1 < w_row_bytes) row_w[bo + 1] else 0;
                        const word: u16 = lo_byte | (hi_byte << 8);
                        break :blk (word >> sh) & 0x3f;
                    };
                    gdot += xv * @as(f32, @floatFromInt(q_val));
                    gsum += xv;
                }
                acc += sv * gdot + gsum * bv;
            }
            out_bf16[r * n + c] = qs.f32ToBf16(acc);
        }
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: RowExact scalar-tail (n_out % RPS != 0) 0-ULP vs exact CPU & stock MLX M=1" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const K: usize = 512;
    const MAX_M: usize = 6; // rows 0..m-1 active; rows m..MAX_M-1 canary sentinel
    const MS = [_]usize{ 1, 2, 3, 4, 5 };
    const CANARY_U16: u16 = 0xDEAD;
    const CANARY_F32_BITS: u32 = 0xDEAD0000;
    const CANARY_F32: f32 = @bitCast(CANARY_F32_BITS);

    const x_exact = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    fillExactDyadicX(x_exact.hostSlice(u16).?, 0xC001);

    const x_rand = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    {
        var st: u64 = 0xC002;
        for (x_rand.hostSlice(u16).?) |*v| {
            const signed_v: i32 = @as(i32, @intCast(tailSplitMix64(&st) % 4096)) - 2048;
            v.* = qs.f32ToBf16(@as(f32, @floatFromInt(signed_v)) * 0x1p-10);
        }
    }
    const x_one = try arena.allocTensor(&.{ 1, K }, .bfloat16);

    var total_wrong: usize = 0;

    // 1. Single Q8-G64 (`RPS=1` at M=1, `RPS=2` at M=2..5): odd `n_out in {5, 13}` hits `store_row_tail`.
    for ([_]usize{ 5, 13 }) |n_out| {
        const w_ex = try fillExactDyadicAffine(&arena, 8, n_out, K, 0xD100 + n_out);
        const a_rnd: fx.Affine = .{ .seed = 0xE100 + n_out, .bits = 8, .group = 64, .unit = 0x1p-10, .n = n_out, .k = K };
        const w_rnd = try allocAffine(&arena, a_rnd);

        const cpu_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(cpu_ref);
        cpuRefAffineQmv(8, MAX_M, n_out, K, x_exact.hostSlice(u16).?, w_ex.w_q.hostSlice(u32).?, w_ex.scales.hostSlice(u16).?, w_ex.biases.hostSlice(u16).?, cpu_ref);

        const stock_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(stock_ref);
        const y_one = try arena.allocTensor(&.{ 1, @intCast(n_out) }, .bfloat16);
        for (0..MAX_M) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_rand.hostSlice(u16).?[r * K ..][0..K]);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, x_one, w_rnd.w_q, w_rnd.scales, w_rnd.biases, y_one, null);
            enc.end();
            _ = try cb.commitAndWait();
            @memcpy(stock_ref[r * n_out ..][0..n_out], y_one.hostSlice(u16).?);
        }

        const y_ex = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        const y_rnd = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        for (MS) |m| {
            @memset(y_ex.hostSlice(u16).?, CANARY_U16);
            @memset(y_rnd.hostSlice(u16).?, CANARY_U16);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .w_q = w_ex.w_q,
                .scales = w_ex.scales,
                .biases = w_ex.biases,
                .y_out = firstRows(y_ex, m),
            });
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .w_q = w_rnd.w_q,
                .scales = w_rnd.scales,
                .biases = w_rnd.biases,
                .y_out = firstRows(y_rnd, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("tail.q8_single.cpu_exact", m, firstRows(y_ex, m), cpu_ref[0 .. m * n_out]);
            total_wrong += checkDiff("tail.q8_single.stock_m1", m, firstRows(y_rnd, m), stock_ref[0 .. m * n_out]);
            for (y_ex.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            for (y_rnd.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
        }
    }

    // 2. Single Q6-G64 (`RPS=4` across M=1..5, both BF16 & direct F32): `n_out in {5, 6, 7, 15}` hits every `store_row_tail` branch.
    //    `affine_matmul` retired Q6-G64 unaligned `qmv_fast[1]` (served Q6-G64 `lm_head` has N=248320 % 64 == 0),
    //    so compute the stock M=1 reference on an 8-aligned padded weight matrix (`n_pad`) and slice rows `0..n_out-1`.
    for ([_]usize{ 5, 6, 7, 15 }) |n_out| {
        const n_pad: usize = (n_out + 7) & ~@as(usize, 7);
        const w_ex = try fillExactDyadicAffine(&arena, 6, n_out, K, 0xD200 + n_out);
        const a_rnd: fx.Affine = .{ .seed = 0xE200 + n_out, .bits = 6, .group = 64, .unit = 0x1p-10, .n = n_pad, .k = K };
        const w_rnd_pad = try allocAffine(&arena, a_rnd);
        const w_rnd: AffineTensors = .{
            .w_q = firstRows(w_rnd_pad.w_q, n_out),
            .scales = firstRows(w_rnd_pad.scales, n_out),
            .biases = firstRows(w_rnd_pad.biases, n_out),
        };

        try std.testing.expectError(
            error.UnsupportedFormat,
            nax_bf16.affine_matmul.planAffineMatmul(
                nax_bf16.affine_matmul.DeviceProfile.fromDevice(&ctx.dev),
                .{ .bits = 6, .group_size = 64 },
                1,
                @intCast(n_out),
                K,
                0,
                0,
            ),
        );

        const cpu_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(cpu_ref);
        cpuRefAffineQmv(6, MAX_M, n_out, K, x_exact.hostSlice(u16).?, w_ex.w_q.hostSlice(u32).?, w_ex.scales.hostSlice(u16).?, w_ex.biases.hostSlice(u16).?, cpu_ref);

        const stock_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(stock_ref);
        const y_one = try arena.allocTensor(&.{ 1, @intCast(n_pad) }, .bfloat16);
        for (0..MAX_M) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_rand.hostSlice(u16).?[r * K ..][0..K]);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 6, .group_size = 64 }, x_one, w_rnd_pad.w_q, w_rnd_pad.scales, w_rnd_pad.biases, y_one, null);
            enc.end();
            _ = try cb.commitAndWait();
            @memcpy(stock_ref[r * n_out ..][0..n_out], y_one.hostSlice(u16).?[0..n_out]);
        }

        const y_ex_bf16 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        const y_ex_f32 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .float32);
        const y_rnd_bf16 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        const y_rnd_f32 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .float32);
        for (MS) |m| {
            @memset(y_ex_bf16.hostSlice(u16).?, CANARY_U16);
            @memset(y_ex_f32.hostSlice(f32).?, CANARY_F32);
            @memset(y_rnd_bf16.hostSlice(u16).?, CANARY_U16);
            @memset(y_rnd_f32.hostSlice(f32).?, CANARY_F32);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .w_q = w_ex.w_q,
                .scales = w_ex.scales,
                .biases = w_ex.biases,
                .y_out = firstRows(y_ex_bf16, m),
            });
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .w_q = w_ex.w_q,
                .scales = w_ex.scales,
                .biases = w_ex.biases,
                .y_out = firstRows(y_ex_f32, m),
            });
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .w_q = w_rnd.w_q,
                .scales = w_rnd.scales,
                .biases = w_rnd.biases,
                .y_out = firstRows(y_rnd_bf16, m),
            });
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .w_q = w_rnd.w_q,
                .scales = w_rnd.scales,
                .biases = w_rnd.biases,
                .y_out = firstRows(y_rnd_f32, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("tail.q6_single.bf16.cpu_exact", m, firstRows(y_ex_bf16, m), cpu_ref[0 .. m * n_out]);
            total_wrong += checkDiff("tail.q6_single.bf16.stock_m1", m, firstRows(y_rnd_bf16, m), stock_ref[0 .. m * n_out]);
            for (y_ex_f32.hostSlice(f32).?[0 .. m * n_out], cpu_ref[0 .. m * n_out]) |got_f, want_bf16| {
                if (@as(u32, @bitCast(got_f)) != (@as(u32, want_bf16) << 16)) total_wrong += 1;
            }
            for (y_rnd_f32.hostSlice(f32).?[0 .. m * n_out], stock_ref[0 .. m * n_out]) |got_f, want_bf16| {
                if (@as(u32, @bitCast(got_f)) != (@as(u32, want_bf16) << 16)) total_wrong += 1;
            }
            for (y_ex_bf16.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            for (y_rnd_bf16.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            for (y_ex_f32.hostSlice(f32).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_F32_BITS, @as(u32, @bitCast(c)));
            for (y_rnd_f32.hostSlice(f32).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_F32_BITS, @as(u32, @bitCast(c)));
        }
    }

    // 3. Group4 Q8-G64 (`r1_rps2` RPS=2 at M=1; `r2_rps4`/`r4_rps4` RPS=4 at M=2..5):
    //    `n = (5, 6, 7, 15)` mixes rem 1/2/3 mod 4 + odd/even + multi-tile in one launch.
    {
        const G4_NS = [_]usize{ 5, 6, 7, 15 };
        var w_ex: [4]AffineTensors = undefined;
        var w_rnd: [4]AffineTensors = undefined;
        var y_ex: [4]qs.Tensor = undefined;
        var y_rnd: [4]qs.Tensor = undefined;
        var cpu_refs: [4][]u16 = undefined;
        var stock_refs: [4][]u16 = undefined;
        for (G4_NS, 0..) |n_out, idx| {
            w_ex[idx] = try fillExactDyadicAffine(&arena, 8, n_out, K, 0xD300 + idx * 17 + n_out);
            const a_rnd: fx.Affine = .{ .seed = 0xE300 + idx * 17 + n_out, .bits = 8, .group = 64, .unit = 0x1p-10, .n = n_out, .k = K };
            w_rnd[idx] = try allocAffine(&arena, a_rnd);
            y_ex[idx] = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
            y_rnd[idx] = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
            cpu_refs[idx] = try std.testing.allocator.alloc(u16, MAX_M * n_out);
            stock_refs[idx] = try std.testing.allocator.alloc(u16, MAX_M * n_out);
            cpuRefAffineQmv(8, MAX_M, n_out, K, x_exact.hostSlice(u16).?, w_ex[idx].w_q.hostSlice(u32).?, w_ex[idx].scales.hostSlice(u16).?, w_ex[idx].biases.hostSlice(u16).?, cpu_refs[idx]);

            const y_one = try arena.allocTensor(&.{ 1, @intCast(n_out) }, .bfloat16);
            for (0..MAX_M) |r| {
                @memcpy(x_one.hostSlice(u16).?, x_rand.hostSlice(u16).?[r * K ..][0..K]);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, x_one, w_rnd[idx].w_q, w_rnd[idx].scales, w_rnd[idx].biases, y_one, null);
                enc.end();
                _ = try cb.commitAndWait();
                @memcpy(stock_refs[idx][r * n_out ..][0..n_out], y_one.hostSlice(u16).?);
            }
        }
        defer for (0..4) |idx| {
            std.testing.allocator.free(cpu_refs[idx]);
            std.testing.allocator.free(stock_refs[idx]);
        };

        for (MS) |m| {
            for (0..4) |idx| {
                @memset(y_ex[idx].hostSlice(u16).?, CANARY_U16);
                @memset(y_rnd[idx].hostSlice(u16).?, CANARY_U16);
            }
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .m0 = w_ex[0].asWeights(),
                .m1 = w_ex[1].asWeights(),
                .m2 = w_ex[2].asWeights(),
                .m3 = w_ex[3].asWeights(),
                .y0 = firstRows(y_ex[0], m),
                .y1 = firstRows(y_ex[1], m),
                .y2 = firstRows(y_ex[2], m),
                .y3 = firstRows(y_ex[3], m),
            });
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .m0 = w_rnd[0].asWeights(),
                .m1 = w_rnd[1].asWeights(),
                .m2 = w_rnd[2].asWeights(),
                .m3 = w_rnd[3].asWeights(),
                .y0 = firstRows(y_rnd[0], m),
                .y1 = firstRows(y_rnd[1], m),
                .y2 = firstRows(y_rnd[2], m),
                .y3 = firstRows(y_rnd[3], m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            for (G4_NS, 0..) |n_out, idx| {
                total_wrong += checkDiff("tail.group4.cpu_exact", m, firstRows(y_ex[idx], m), cpu_refs[idx][0 .. m * n_out]);
                total_wrong += checkDiff("tail.group4.stock_m1", m, firstRows(y_rnd[idx], m), stock_refs[idx][0 .. m * n_out]);
                for (y_ex[idx].hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
                for (y_rnd[idx].hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

test "gpu-oq4e-gdn-attn-lm-parity: negative OpContract guards fail closed" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    // Boundary checks on dense SDPA plan selection (incl. 1024 straddle & >= 16384 refusal).
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .plan1), qsa.selectDenseSdpaUnifiedPlan(1, 1023, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .split_p1_p2), qsa.selectDenseSdpaUnifiedPlan(1020, 1025, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .plan2), qsa.selectDenseSdpaUnifiedPlan(1024, 16383, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, null), qsa.selectDenseSdpaUnifiedPlan(16380, 16385, .bf16));

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const x_bad_m = try arena.allocTensor(&.{ 17, 256 }, .bfloat16);
    const x_bad_k = try arena.allocTensor(&.{ 1, 192 }, .bfloat16);
    const x_ok = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ 64, 64 }, .uint32);
    const w_q6 = try arena.allocTensor(&.{ 64, 48 }, .uint32);
    const s = try arena.allocTensor(&.{ 64, 4 }, .bfloat16);
    const b = try arena.allocTensor(&.{ 64, 4 }, .bfloat16);
    const y_bad = try arena.allocTensor(&.{ 17, 64 }, .bfloat16);
    const y_ok = try arena.allocTensor(&.{ 1, 64 }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // 1. encodeQ8G64: M=17, K not multiple of 256, and unaligned byte_offset
    try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_m,
        .w_q = w_q,
        .scales = s,
        .biases = b,
        .y_out = y_bad,
    }));
    try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_k,
        .w_q = w_q,
        .scales = s,
        .biases = b,
        .y_out = y_ok,
    }));
    {
        const x_unaligned = try x_ok.advanceBytes(8);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_unaligned,
            .w_q = w_q,
            .scales = s,
            .biases = b,
            .y_out = y_ok,
        }));
        const w_unaligned = try w_q.advanceBytes(4);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w_unaligned,
            .scales = s,
            .biases = b,
            .y_out = y_ok,
        }));
        const y_unaligned = try y_ok.advanceBytes(4);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w_q,
            .scales = s,
            .biases = b,
            .y_out = y_unaligned,
        }));
    }

    // 2. encodeGroup4Q8G64: M=17, mismatched K, and unaligned byte_offset
    const mw: rq.MatrixWeights = .{ .w_q = w_q, .scales = s, .biases = b };
    try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_m,
        .m0 = mw,
        .m1 = mw,
        .m2 = mw,
        .m3 = mw,
        .y0 = y_bad,
        .y1 = y_bad,
        .y2 = y_bad,
        .y3 = y_bad,
    }));
    try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_k,
        .m0 = mw,
        .m1 = mw,
        .m2 = mw,
        .m3 = mw,
        .y0 = y_ok,
        .y1 = y_ok,
        .y2 = y_ok,
        .y3 = y_ok,
    }));
    {
        const w_unaligned = try w_q.advanceBytes(4);
        const mw_bad: rq.MatrixWeights = .{ .w_q = w_unaligned, .scales = s, .biases = b };
        try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .m0 = mw,
            .m1 = mw,
            .m2 = mw_bad,
            .m3 = mw,
            .y0 = y_ok,
            .y1 = y_ok,
            .y2 = y_ok,
            .y3 = y_ok,
        }));
        const y_unaligned = try y_ok.advanceBytes(4);
        try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .m0 = mw,
            .m1 = mw,
            .m2 = mw,
            .m3 = mw,
            .y0 = y_ok,
            .y1 = y_ok,
            .y2 = y_ok,
            .y3 = y_unaligned,
        }));
    }

    // 3. encodeQ6G64: M=17, wrong w_q cols (Q8 w_q passed to Q6), and unaligned byte_offset
    try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_m,
        .w_q = w_q6,
        .scales = s,
        .biases = b,
        .y_out = y_bad,
    }));
    try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_ok,
        .w_q = w_q,
        .scales = s,
        .biases = b,
        .y_out = y_ok,
    }));
    {
        const w6_unaligned = try w_q6.advanceBytes(1);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w6_unaligned,
            .scales = s,
            .biases = b,
            .y_out = y_ok,
        }));
        const y_f32_unaligned = try (try arena.allocTensor(&.{ 1, 64 }, .float32)).advanceBytes(8);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w_q6,
            .scales = s,
            .biases = b,
            .y_out = y_f32_unaligned,
        }));
    }

    // 4. encodeOq4eDecodeStep: conv_out == conv_state aliasing MUST be refused (cross-TG race!),
    //    plus wrong state dtype (.bfloat16)
    const g_qkv = try arena.allocTensor(&.{ 1, fx.GDN_C }, .bfloat16);
    const g_z = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const g_b = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
    const g_a = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
    const g_cs = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const g_co = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const g_cw = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
    const g_al = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    const g_dt = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    const g_st = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const g_st_bf16 = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .bfloat16);
    const g_nw = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
    const g_out = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = g_qkv,
        .z_in = g_z,
        .b_in = g_b,
        .a_in = g_a,
        .conv_state = g_cs,
        .conv_w = g_cw,
        .a_log = g_al,
        .dt_bias = g_dt,
        .state_in = g_st,
        .norm_w = g_nw,
        .conv_out = g_cs,
        .state_out = g_st,
        .out = g_out,
    }));
    try std.testing.expectError(error.InvalidDType, gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = g_qkv,
        .z_in = g_z,
        .b_in = g_b,
        .a_in = g_a,
        .conv_state = g_cs,
        .conv_w = g_cw,
        .a_log = g_al,
        .dt_bias = g_dt,
        .state_in = g_st_bf16,
        .norm_w = g_nw,
        .conv_out = g_co,
        .state_out = g_st,
        .out = g_out,
    }));
    {
        const g_st_pad = try arena.allocTensor(&.{ fx.GDN_HV * fx.GDN_DV * fx.GDN_DK + 4 }, .float32);
        const adv = try g_st_pad.advanceBytes(4);
        var g_st_unaligned = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
        g_st_unaligned.owner = g_st_pad.owner;
        try std.testing.expectError(error.InvalidShape, gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = g_qkv,
            .z_in = g_z,
            .b_in = g_b,
            .a_in = g_a,
            .conv_state = g_cs,
            .conv_w = g_cw,
            .a_log = g_al,
            .dt_bias = g_dt,
            .state_in = g_st_unaligned,
            .norm_w = g_nw,
            .conv_out = g_co,
            .state_out = g_st,
            .out = g_out,
        }));
        try std.testing.expectError(error.InvalidShape, gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = g_qkv,
            .z_in = g_z,
            .b_in = g_b,
            .a_in = g_a,
            .conv_state = g_cs,
            .conv_w = g_cw,
            .a_log = g_al,
            .dt_bias = g_dt,
            .state_in = g_st,
            .norm_w = g_nw,
            .conv_out = g_co,
            .state_out = g_st_unaligned,
            .out = g_out,
        }));
    }

    // 4b. encodeRowExactBf16Gemv: M=17, K not multiple of 128, and wrong dtype (.float32)
    {
        const rb_w = try arena.allocTensor(&.{ 256, 256 }, .bfloat16);
        const rb_y_bad = try arena.allocTensor(&.{ 17, 256 }, .bfloat16);
        const rb_y_ok = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const rb_y_f32 = try arena.allocTensor(&.{ 1, 256 }, .float32);
        try std.testing.expectError(error.InvalidShape, nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_bad_m,
            .w_nk = rb_w,
            .y_out = rb_y_bad,
        }));
        try std.testing.expectError(error.InvalidShape, nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_bad_k,
            .w_nk = rb_w,
            .y_out = rb_y_ok,
        }));
        try std.testing.expectError(error.InvalidDType, nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_nk = rb_w,
            .y_out = rb_y_f32,
        }));
    }

    // 5. encodeOq4ePrepQk: kv_pos + rows > kv_max_seq and wrong q_scale dtype (.bfloat16)
    const p_qp = try arena.allocTensor(&.{ 2, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const p_kp = try arena.allocTensor(&.{ 2, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const p_vp = try arena.allocTensor(&.{ 2, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const p_sc_f32 = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const p_sc_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const p_inv = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    const p_q = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 2, fx.ATTN_HD }, .bfloat16);
    const p_kvk = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 8, fx.ATTN_HD }, .bfloat16);
    const p_kvv = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 8, fx.ATTN_HD }, .bfloat16);
    const p_gs = try arena.allocTensor(&.{ 2, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const p_out = try arena.allocTensor(&.{ 2, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = p_qp,
        .k_proj = p_kp,
        .v_proj = p_vp,
        .q_scale = p_sc_f32,
        .k_scale = p_sc_f32,
        .inv_freq = p_inv,
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_sig = p_gs,
        .kv_pos = 7,
    }));
    try std.testing.expectError(error.InvalidDType, qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = p_qp,
        .k_proj = p_kp,
        .v_proj = p_vp,
        .q_scale = p_sc_bf16,
        .k_scale = p_sc_f32,
        .inv_freq = p_inv,
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_sig = p_gs,
        .kv_pos = 0,
    }));

    // 6. encodeDenseSdpaUnified: n_keys < rows (InvalidShape), n_keys >= 16384 (InvalidShape/UnsupportedPlan),
    //    and unaligned p1_outs (not 16B) / p2_partials (not 4B) / gate_sig (not 8B) / out (not 8B) -> InvalidShape.
    const p_maxs = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128}, .float32);
    const p_sums = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128}, .float32);
    const p_p1 = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 32 * fx.ATTN_HD + 4}, .float32);
    const p_p2 = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128 * fx.ATTN_HD + 4}, .bfloat16);
    const p_kvk2 = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 1025, fx.ATTN_HD }, .bfloat16);
    const p_kvv2 = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 1025, fx.ATTN_HD }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 1,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 16384,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    var p_p1_unaligned = try qs.Tensor.initContiguous(
        p_p1.mtlBuf(),
        p_p1.byteOffset() + 4,
        null,
        &.{2 * fx.ATTN_HQ * 32 * fx.ATTN_HD},
        .float32,
    );
    p_p1_unaligned.owner = p_p1.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 8,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1_unaligned, .p2_partials = p_p2 },
    }));
    var p_p2_unaligned = try qs.Tensor.initContiguous(
        p_p2.mtlBuf(),
        p_p2.byteOffset() + 2,
        null,
        &.{2 * fx.ATTN_HQ * 128 * fx.ATTN_HD},
        .bfloat16,
    );
    p_p2_unaligned.owner = p_p2.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk2,
        .kv_v_cache = p_kvv2,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 1025,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2_unaligned },
    }));
    var p_gs_unaligned = try qs.Tensor.initContiguous(
        p_gs.mtlBuf(),
        p_gs.byteOffset() + 2,
        null,
        &.{ 2, fx.ATTN_HQ * fx.ATTN_HD },
        .bfloat16,
    );
    p_gs_unaligned.owner = p_gs.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs_unaligned,
        .out = p_out,
        .n_keys = 8,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    var p_out_unaligned = try qs.Tensor.initContiguous(
        p_out.mtlBuf(),
        p_out.byteOffset() + 2,
        null,
        &.{ 2, fx.ATTN_HQ * fx.ATTN_HD },
        .bfloat16,
    );
    p_out_unaligned.owner = p_out.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out_unaligned,
        .n_keys = 8,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));

    enc.end();
    cb.release();
}

test "gpu-oq4e-gdn-attn-lm-parity: dense SDPA D=256 4-split combine boundary & grid geometry (Plan 1 & Plan 2)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const HQ: usize = fx.ATTN_HQ;
    const KH: usize = fx.ATTN_HKV;
    const D: usize = fx.ATTN_HD;
    const MAX_M: usize = 4;
    const KV_MAX: usize = 1152;
    const scale: f32 = 0.0625; // 1 / sqrt(256)

    const kv_k = try arena.allocTensor(&.{ 1, KH, KV_MAX, D }, .bfloat16);
    const kv_v = try arena.allocTensor(&.{ 1, KH, KV_MAX, D }, .bfloat16);
    const gate_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const out_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const sc_maxs = try arena.allocTensor(&.{MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_sums = try arena.allocTensor(&.{MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_p1 = try arena.allocTensor(&.{MAX_M * HQ * D * 32}, .float32);
    const sc_p2 = try arena.allocTensor(&.{MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS * D}, .bfloat16);

    // Populate unique non-zero per-(row, head, d) gate values across all 4 D=256 slices.
    const gs = gate_all.hostSlice(u16).?;
    for (0..MAX_M) |r| {
        for (0..HQ) |h| {
            for (0..D) |d| {
                const sign: f32 = if (((r + h + d) & 1) == 0) 1.0 else -1.0;
                const mag: f32 = 0.25 + @as(f32, @floatFromInt((d * 7 + h * 13 + r * 31) % 192)) / 256.0;
                gs[(r * HQ + h) * D + d] = qs.f32ToBf16(sign * mag);
            }
        }
    }

    // Populate unique non-zero per-(kv, t, d) V values so every D index and every chain/block
    // has a distinct signature across all 4 D-slice boundaries (63/64, 127/128, 191/192, 255).
    const vv = kv_v.hostSlice(u16).?;
    for (0..KH) |kvh| {
        for (0..KV_MAX) |t| {
            for (0..D) |d| {
                const sign: f32 = if (((kvh + t + d) & 1) == 0) 1.0 else -1.0;
                const mag: f32 = 0.5 + @as(f32, @floatFromInt((d * 11 + t * 5 + kvh * 29) % 224)) / 128.0;
                vv[(kvh * KV_MAX + t) * D + d] = qs.f32ToBf16(sign * mag);
            }
        }
    }

    // Test both M=1 and M=4 across Plan 1 edges (1, 31, 32, 33, 1023) and Plan 2 edges (1024, 1025, 1152),
    // targeting impulse keys across distinct chains (0, 31) and partitions (0, 31, 64, 127).
    const Case = struct { m: usize, n_keys: u32, k_stars: [4]usize };
    const cases = [_]Case{
        .{ .m = 1, .n_keys = 1, .k_stars = .{ 0, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 31, .k_stars = .{ 30, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 32, .k_stars = .{ 31, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 33, .k_stars = .{ 32, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1023, .k_stars = .{ 1022, 0, 0, 0 } },
        .{ .m = 4, .n_keys = 68, .k_stars = .{ 0, 31, 32, 67 } },
        .{ .m = 1, .n_keys = 1024, .k_stars = .{ 0, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1024, .k_stars = .{ 1023, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1025, .k_stars = .{ 1024, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1152, .k_stars = .{ 1151, 0, 0, 0 } },
        .{ .m = 4, .n_keys = 1152, .k_stars = .{ 0, 31, 64, 1151 } },
    };

    const bf_pos4 = qs.f32ToBf16(4.0);
    const bf_neg4 = qs.f32ToBf16(-4.0);

    for (cases) |cs| {
        const q_t = try arena.allocTensor(&.{ 1, HQ, @intCast(cs.m), D }, .bfloat16);
        const qs_buf = q_t.hostSlice(u16).?;
        @memset(qs_buf, 0);
        const kk = kv_k.hostSlice(u16).?;
        @memset(kk, 0);

        // Assign each row r a disjoint 64-dim orthogonal subspace so score(k_star) = +64
        // and score(other) = -64 -> exp(-128) == 0.0f in FP32 -> exact impulse on k_star[r].
        for (0..cs.m) |r| {
            const d_lo = r * 64;
            for (0..HQ) |h| {
                const q_row = qs_buf[(h * cs.m + r) * D ..][0..D];
                @memset(q_row[d_lo .. d_lo + 64], bf_pos4);
            }
            for (0..KH) |kvh| {
                for (0..cs.n_keys) |t| {
                    const val: u16 = if (t == cs.k_stars[r]) bf_pos4 else bf_neg4;
                    const k_row = kk[(kvh * KV_MAX + t) * D ..][0..D];
                    @memset(k_row[d_lo .. d_lo + 64], val);
                }
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_t,
            .kv_k_cache = kv_k,
            .kv_v_cache = kv_v,
            .gate_in = firstRows(gate_all, cs.m),
            .out = firstRows(out_all, cs.m),
            .n_keys = cs.n_keys,
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1, .p2_partials = sc_p2 },
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Assert 4-way D=256 split launch geometry (64 TGs at M=1, 64*M TGs at M>1, TG=256).
        try std.testing.expectEqual([3]u32{ @intCast(HQ), 4, @intCast(cs.m) }, res.grid);
        try std.testing.expectEqual([3]u32{ 256, 1, 1 }, res.tg);
        try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 256);

        const got = out_all.hostSlice(u16).?;
        for (0..cs.m) |r| {
            const ks = cs.k_stars[r];
            for (0..HQ) |h| {
                const kvh = h / qsa.oq4e_attn_decode.GQA;
                for (0..D) |d| {
                    const v_bf = vv[(kvh * KV_MAX + ks) * D + d];
                    const g_bf = gs[(r * HQ + h) * D + d];
                    const want = qs.f32ToBf16(fx.toF32(v_bf) * fx.toF32(g_bf));
                    const actual = got[(r * HQ + h) * D + d];
                    try std.testing.expectEqual(want, actual);
                }
            }
        }
    }

    // Mutant check across every D-slice boundary (63/64, 127/128, 191/192, 255) on Plan 2 (n_keys=1024):
    // flipping 1 LSB in V[0, 0, d_b] must alter ONLY the corresponding output elements at d == d_b.
    {
        const q_t = try arena.allocTensor(&.{ 1, HQ, 1, D }, .bfloat16);
        const qs_buf = q_t.hostSlice(u16).?;
        @memset(qs_buf, 0);
        const kk = kv_k.hostSlice(u16).?;
        @memset(kk, 0);
        for (0..HQ) |h| @memset(qs_buf[h * D ..][0..64], bf_pos4);
        for (0..KH) |kvh| {
            for (0..1024) |t| {
                @memset(kk[(kvh * KV_MAX + t) * D ..][0..64], if (t == 0) bf_pos4 else bf_neg4);
            }
        }
        const boundary_ds = [_]usize{ 0, 63, 64, 127, 128, 191, 192, 255 };
        for (boundary_ds) |db| {
            const orig_v = vv[db];
            vv[db] = orig_v ^ 2;
            defer vv[db] = orig_v;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_t,
                .kv_k_cache = kv_k,
                .kv_v_cache = kv_v,
                .gate_in = firstRows(gate_all, 1),
                .out = firstRows(out_all, 1),
                .n_keys = 1024,
                .scale = scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1, .p2_partials = sc_p2 },
            });
            enc.end();
            _ = try cb.commitAndWait();

            // Head 0 (kv=0) at d == db MUST differ from unmutated expectation.
            const unmut_want = qs.f32ToBf16(fx.toF32(orig_v) * fx.toF32(gs[db]));
            const mut_want = qs.f32ToBf16(fx.toF32(orig_v ^ 2) * fx.toF32(gs[db]));
            try std.testing.expect(unmut_want != mut_want);
            try std.testing.expectEqual(mut_want, out_all.hostSlice(u16).?[db]);
        }
    }
}

fn viewBhsdFromMhd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var v = t;
    v.ndim = 4;
    v.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    v.strides = .{ @as(i64, m) * @as(i64, h) * @as(i64, d), @as(i64, d), @as(i64, h) * @as(i64, d), 1, 0, 0, 0, 0 };
    return v;
}

fn viewMhdFromBhsd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var v = t;
    v.ndim = 3;
    v.shape = .{ m, h, d, 0, 0, 0, 0, 0 };
    v.strides = .{ @as(i64, d), @as(i64, m) * @as(i64, d), 1, 0, 0, 0, 0, 0 };
    return v;
}

fn viewAs(t: qs.Tensor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, dtype);
    v.owner = t.owner;
    return v;
}

fn sliceKvActive(kv: qs.Tensor, total_kv: i32) qs.Tensor {
    var v = kv;
    v.shape[2] = total_kv;
    return v;
}

test "gpu-oq4e-gdn-attn-lm-gate: standard micro-speed gate across 1..16 rows" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    // Allocate real Qwen4-35B-A3B-oQ4e full shapes (including 248320x2048 Q6-G64 LM head)
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const w_qkv = try allocAffine(&arena, fx.gdn.in_qkv);
    const w_z = try allocAffine(&arena, fx.gdn.in_z);
    const w_b = try allocAffine(&arena, fx.gdn.in_b);
    const w_a = try allocAffine(&arena, fx.gdn.in_a);
    const w_gdn_out = try allocAffine(&arena, fx.gdn.out_proj);

    const w_aq = try allocAffine(&arena, fx.attn.q_proj);
    const w_ak = try allocAffine(&arena, fx.attn.k_proj);
    const w_av = try allocAffine(&arena, fx.attn.v_proj);
    const w_ai = try allocAffine(&arena, fx.attn.idx_qk);
    const w_ao = try allocAffine(&arena, fx.attn.o_proj);

    const lm_real: fx.Affine = .{ .seed = 400, .bits = 6, .group = 64, .unit = 0x1p-10, .n = 248320, .k = fx.H };
    const w_lm = try allocAffine(&arena, lm_real);

    const x_h = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const x_4k = try arena.allocTensor(&.{ fx.ROWS, 4096 }, .bfloat16);
    const y_qkv = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_C }, .bfloat16);
    const y_z = try arena.allocTensor(&.{ fx.ROWS, 4096 }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ fx.ROWS, 32 }, .bfloat16);
    const y_a = try arena.allocTensor(&.{ fx.ROWS, 32 }, .bfloat16);
    const y_h = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const y_lm_bf16 = try arena.allocTensor(&.{ fx.ROWS, 248320 }, .bfloat16);
    const y_lm_f32 = try arena.allocTensor(&.{ fx.ROWS, 248320 }, .float32);

    // Full-Attention old vs new buffers
    const q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const k_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const q_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const k_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
    nax_bf16.sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..65536]);
    const kv_max_seq: usize = 2048;
    const kv_k_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);
    const kv_v_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);
    const a_q_full = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const a_q_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const a_q_gate = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const a_q_norm = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const a_k_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const a_k_norm = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16);
    const a_v_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const a_idx = try arena.allocTensor(&.{ fx.ROWS, (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const sdpa_out = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const a_mhd = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const sc_maxs = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 }, .float32);
    const sc_sums = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 }, .float32);
    const sc_p1_outs = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * fx.ATTN_HD * 32 }, .float32);
    const sc_p2_parts = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 * fx.ATTN_HD }, .bfloat16);
    const sdpa_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, fx.ATTN_HD)));

    var gate: harness.SpeedGate = .{};
    const ms = [_]usize{ 1, 2, 3, 4, 8, 16 };
    for (ms) |m| {
        const mi: i32 = @intCast(m);
        const m_u32: u32 = @intCast(m);
        var lbuf: [64]u8 = undefined;

        // 1. GDN in-proj: 4x affine_matmul vs 1x encodeGroup4Q8G64
        {
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                x_h: qs.Tensor,
                w_qkv: AffineTensors,
                w_z: AffineTensors,
                w_b: AffineTensors,
                w_a: AffineTensors,
                y_qkv: qs.Tensor,
                y_z: qs.Tensor,
                y_b: qs.Tensor,
                y_a: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_qkv.w_q, self.w_qkv.scales, self.w_qkv.biases, firstRows(self.y_qkv, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_z.w_q, self.w_z.scales, self.w_z.biases, firstRows(self.y_z, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_b.w_q, self.w_b.scales, self.w_b.biases, firstRows(self.y_b, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_a.w_q, self.w_a.scales, self.w_a.biases, firstRows(self.y_a, self.m), null);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeGroup4Q8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_h, self.m),
                        .m0 = self.w_qkv.asWeights(),
                        .m1 = self.w_z.asWeights(),
                        .m2 = self.w_b.asWeights(),
                        .m3 = self.w_a.asWeights(),
                        .y0 = firstRows(self.y_qkv, self.m),
                        .y1 = firstRows(self.y_z, self.m),
                        .y2 = firstRows(self.y_b, self.m),
                        .y3 = firstRows(self.y_a, self.m),
                    });
                }
            };
            const c: C = .{ .ctx = &ctx, .m = m, .x_h = x_h, .w_qkv = w_qkv, .w_z = w_z, .w_b = w_b, .w_a = w_a, .y_qkv = y_qkv, .y_z = y_z, .y_b = y_b, .y_a = y_a };
            const lbl = std.fmt.bufPrint(&lbuf, "gdn_in4_M{d}", .{m}) catch "gdn_in4";
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }

        // 2. GDN/Attn out_proj [2048, 4096]: affine_matmul vs encodeQ8G64
        {
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                x_4k: qs.Tensor,
                w_out: AffineTensors,
                y_h: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_4k, self.m), self.w_out.w_q, self.w_out.scales, self.w_out.biases, firstRows(self.y_h, self.m), null);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeQ8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_4k, self.m),
                        .w_q = self.w_out.w_q,
                        .scales = self.w_out.scales,
                        .biases = self.w_out.biases,
                        .y_out = firstRows(self.y_h, self.m),
                    });
                }
            };
            const c: C = .{ .ctx = &ctx, .m = m, .x_4k = x_4k, .w_out = w_gdn_out, .y_h = y_h };
            const lbl = std.fmt.bufPrint(&lbuf, "out_proj_M{d}", .{m}) catch "out_proj";
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }

        // 3. Full-Attention FULL 15-dispatch old chain vs 5-dispatch new chain (Plan 1 past=65 & Plan 2 past=1040)
        const q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, mi, fx.ATTN_HD }, .bfloat16);
        const k_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, mi, fx.ATTN_HD }, .bfloat16);
        const a_sdpa_bhsd = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, mi, fx.ATTN_HD }, .bfloat16);
        inline for (.{ .{ fx.ATTN_PAST_P1, "attn_p1" }, .{ fx.ATTN_PAST_P2, "attn_p2" } }) |cfg_p| {
            const past_u32: u32 = @intCast(cfg_p[0]);
            const total_kv_i: i32 = @intCast(past_u32 + m_u32);
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                mi: i32,
                m_u32: u32,
                past_u32: u32,
                total_kv_i: i32,
                sdpa_scale: f32,
                x_h: qs.Tensor,
                w_aq: AffineTensors,
                w_ak: AffineTensors,
                w_av: AffineTensors,
                w_ai: AffineTensors,
                w_ao: AffineTensors,
                a_q_full: qs.Tensor,
                a_q_raw: qs.Tensor,
                a_q_gate: qs.Tensor,
                a_q_norm: qs.Tensor,
                a_k_raw: qs.Tensor,
                a_k_norm: qs.Tensor,
                a_v_raw: qs.Tensor,
                a_idx: qs.Tensor,
                q_norm_bf16: qs.Tensor,
                k_norm_bf16: qs.Tensor,
                q_rot: qs.Tensor,
                k_rot: qs.Tensor,
                kv_k_cache: qs.Tensor,
                kv_v_cache: qs.Tensor,
                a_sdpa_bhsd: qs.Tensor,
                a_mhd: qs.Tensor,
                sigtab: qs.Tensor,
                sdpa_out: qs.Tensor,
                y_h: qs.Tensor,
                q_scale: qs.Tensor,
                k_scale: qs.Tensor,
                inv_freq: qs.Tensor,
                gate_sig: qs.Tensor,
                sc_maxs: qs.Tensor,
                sc_sums: qs.Tensor,
                sc_p1_outs: qs.Tensor,
                sc_p2_parts: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_aq.w_q, self.w_aq.scales, self.w_aq.biases, firstRows(self.a_q_full, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_ak.w_q, self.w_ak.scales, self.w_ak.biases, firstRows(self.a_k_raw, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_av.w_q, self.w_av.scales, self.w_av.biases, firstRows(self.a_v_raw, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_ai.w_q, self.w_ai.scales, self.w_ai.biases, firstRows(self.a_idx, self.m), null);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, firstRows(self.a_q_full, self.m), firstRows(self.a_q_raw, self.m), self.m_u32 * fx.ATTN_HQ, 2, 0, 1, fx.ATTN_HD);
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, firstRows(self.a_q_full, self.m), firstRows(self.a_q_gate, self.m), self.m_u32 * fx.ATTN_HQ, 2, 1, 1, fx.ATTN_HD);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, try viewAs(self.a_q_raw, &.{ self.mi * fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16), self.q_norm_bf16, try viewAs(self.a_q_norm, &.{ self.mi * fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16), fx.EPS, .fast_lossless);
                    try qs_ops.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, try viewAs(self.a_k_raw, &.{ self.mi * fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), self.k_norm_bf16, try viewAs(self.a_k_norm, &.{ self.mi * fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), fx.EPS, .fast_lossless);
                    enc.memoryBarrierBuffers();
                    const q_bhsd = viewBhsdFromMhd(firstRows(self.a_q_norm, self.m), self.mi, fx.ATTN_HQ, fx.ATTN_HD);
                    const k_bhsd = viewBhsdFromMhd(firstRows(self.a_k_norm, self.m), self.mi, fx.ATTN_HKV, fx.ATTN_HD);
                    const v_bhsd = viewBhsdFromMhd(try viewAs(self.a_v_raw, &.{ self.mi, fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), self.mi, fx.ATTN_HKV, fx.ATTN_HD);
                    try qs_ops.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, q_bhsd, self.q_rot, fx.ATTN_ROT, false, fx.ROPE_THETA, 1.0, @intCast(self.past_u32), .mlx);
                    try qs_ops.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, k_bhsd, self.k_rot, fx.ATTN_ROT, false, fx.ROPE_THETA, 1.0, @intCast(self.past_u32), .mlx);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.k_rot, v_bhsd, self.kv_k_cache, self.kv_v_cache, self.past_u32);
                    enc.memoryBarrierBuffers();
                    const kv_k_act = sliceKvActive(self.kv_k_cache, self.total_kv_i);
                    const kv_v_act = sliceKvActive(self.kv_v_cache, self.total_kv_i);
                    if (self.m_u32 >= 9) {
                        try qs_ops.mlx_sdpa_stock.dispatchFull(self.ctx.dev, &self.ctx.pipelines, enc, self.q_rot, kv_k_act, kv_v_act, null, .{ 0, 0, 0 }, null, self.a_sdpa_bhsd, self.sdpa_scale, true, -1, true, 64, 32, 4, 2, .mlx_abi);
                    } else {
                        try qs_ops.ops.sdpa(self.ctx.dev, &self.ctx.pipelines, enc, self.q_rot, kv_k_act, kv_v_act, self.a_sdpa_bhsd, self.sdpa_scale, true, self.past_u32, .mlx);
                    }
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, viewMhdFromBhsd(self.a_sdpa_bhsd, self.mi, fx.ATTN_HQ, fx.ATTN_HD), firstRows(self.a_mhd, self.m));
                    enc.memoryBarrierBuffers();
                    _ = try nax_bf16.sigtab_gates.encodeSigmoidGateMul(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x = try viewAs(self.a_mhd, &.{ self.mi, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16),
                        .gate = try viewAs(self.a_q_gate, &.{ self.mi, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16),
                        .sigtab = self.sigtab,
                        .y_out = firstRows(self.sdpa_out, self.m),
                        .group_size = 1,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.sdpa_out, self.m), self.w_ao.w_q, self.w_ao.scales, self.w_ao.biases, firstRows(self.y_h, self.m), null);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeGroup4Q8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_h, self.m),
                        .m0 = self.w_aq.asWeights(),
                        .m1 = self.w_ak.asWeights(),
                        .m2 = self.w_av.asWeights(),
                        .m3 = self.w_ai.asWeights(),
                        .y0 = firstRows(self.a_q_full, self.m),
                        .y1 = firstRows(self.a_k_raw, self.m),
                        .y2 = firstRows(self.a_v_raw, self.m),
                        .y3 = firstRows(self.a_idx, self.m),
                    });
                    enc.memoryBarrierBuffers();
                    _ = try qsa.encodeOq4ePrepQk(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .q_proj = firstRows(self.a_q_full, self.m),
                        .k_proj = firstRows(self.a_k_raw, self.m),
                        .v_proj = firstRows(self.a_v_raw, self.m),
                        .q_scale = self.q_scale,
                        .k_scale = self.k_scale,
                        .inv_freq = self.inv_freq,
                        .queries = self.q_rot,
                        .kv_k_cache = self.kv_k_cache,
                        .kv_v_cache = self.kv_v_cache,
                        .gate_sig = firstRows(self.gate_sig, self.m),
                        .kv_pos = self.past_u32,
                        .eps = fx.EPS,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try qsa.encodeDenseSdpaUnified(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .queries = self.q_rot,
                        .kv_k_cache = self.kv_k_cache,
                        .kv_v_cache = self.kv_v_cache,
                        .gate_in = firstRows(self.gate_sig, self.m),
                        .out = firstRows(self.sdpa_out, self.m),
                        .n_keys = self.past_u32 + self.m_u32,
                        .scale = self.sdpa_scale,
                        .epilogue = .bf16,
                        .gate_mode = .pre_sigmoid_bf16,
                        .scratch = .{ .maxs = self.sc_maxs, .sums = self.sc_sums, .p1_outs = self.sc_p1_outs, .p2_partials = self.sc_p2_parts },
                    });
                    enc.memoryBarrierBuffers();
                    _ = try rq.encodeQ8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.sdpa_out, self.m),
                        .w_q = self.w_ao.w_q,
                        .scales = self.w_ao.scales,
                        .biases = self.w_ao.biases,
                        .y_out = firstRows(self.y_h, self.m),
                    });
                }
            };
            const c: C = .{
                .ctx = &ctx, .m = m, .mi = mi, .m_u32 = m_u32, .past_u32 = past_u32, .total_kv_i = total_kv_i, .sdpa_scale = sdpa_scale,
                .x_h = x_h, .w_aq = w_aq, .w_ak = w_ak, .w_av = w_av, .w_ai = w_ai, .w_ao = w_ao,
                .a_q_full = a_q_full, .a_q_raw = a_q_raw, .a_q_gate = a_q_gate, .a_q_norm = a_q_norm,
                .a_k_raw = a_k_raw, .a_k_norm = a_k_norm, .a_v_raw = a_v_raw, .a_idx = a_idx,
                .q_norm_bf16 = q_norm_bf16, .k_norm_bf16 = k_norm_bf16,
                .q_rot = q_rot, .k_rot = k_rot, .kv_k_cache = kv_k_cache, .kv_v_cache = kv_v_cache,
                .a_sdpa_bhsd = a_sdpa_bhsd, .a_mhd = a_mhd, .sigtab = sigtab, .sdpa_out = sdpa_out, .y_h = y_h,
                .q_scale = q_scale, .k_scale = k_scale, .inv_freq = inv_freq, .gate_sig = gate_sig,
                .sc_maxs = sc_maxs, .sc_sums = sc_sums, .sc_p1_outs = sc_p1_outs, .sc_p2_parts = sc_p2_parts,
            };
            const lbl = std.fmt.bufPrint(&lbuf, "{s}_M{d}", .{ cfg_p[1], m }) catch cfg_p[1];
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }

        // 4. LM head Q6-G64 [248320, 2048]: affine_matmul + cast vs encodeQ6G64(f32)
        {
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                x_h: qs.Tensor,
                w_lm: AffineTensors,
                y_lm_bf16: qs.Tensor,
                y_lm_f32: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 6, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_lm.w_q, self.w_lm.scales, self.w_lm.biases, firstRows(self.y_lm_bf16, self.m), null);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.cast(self.ctx.dev, &self.ctx.pipelines, enc, firstRows(self.y_lm_bf16, self.m), firstRows(self.y_lm_f32, self.m));
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeQ6G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_h, self.m),
                        .w_q = self.w_lm.w_q,
                        .scales = self.w_lm.scales,
                        .biases = self.w_lm.biases,
                        .y_out = firstRows(self.y_lm_f32, self.m),
                    });
                }
            };
            const c: C = .{ .ctx = &ctx, .m = m, .x_h = x_h, .w_lm = w_lm, .y_lm_bf16 = y_lm_bf16, .y_lm_f32 = y_lm_f32 };
            const lbl = std.fmt.bufPrint(&lbuf, "lm_head_q6_M{d}", .{m}) catch "lm_head_q6";
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }
    }

    try gate.finish(ms.len * 5, "oq4e_gdn_attn_lm");
    try harness.doneSpeedGate();
    speed_done = true;
}
