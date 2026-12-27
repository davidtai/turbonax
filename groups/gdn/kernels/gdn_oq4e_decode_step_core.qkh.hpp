// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Single-Dispatch oQ4e GDN Decode/Verify Step Core
// (`GdnOq4eDecodeStepCore`) and hooks.
//
// Fuses the full between-projections GDN step for `1 <= S <= 16` sequential tokens in one launch
// (reached 30x on EVERY oQ4e plain decode `M=1` and MTP verify `M=2..16` step across all 30 GDN
// layers of Qwen4-35B-A3B-oQ4e, streaming 120 MiB/tok of F32 recurrent state):
//   1. 4-tap depthwise conv1d + SiLU + L2 Q/K normalization (exact BF16 butterfly + dk^-0.5)
//   2. Decay `g` (exact overflow-safe F32 gate: `exp(-(exp(a_log) * softplus_f32_exact(a + dt_bias)))`)
//      and `beta` (exact BF16 sigmoid)
//   3. F32 state recurrence:
//        - `kMaxS == 1` (`M = 1` decode only): 32-lane coalesced `float4` state loads/stores
//          (`SIMDGPS = 32`, `TG = (32, 32, 1)`, `NT = 1024`, 4 `dv` rows/SG, 4 cache lines/row,
//          exact 5-level `btree_sum32`, 0-ULP identical to 16-SG packed-btree).
//        - `kMaxS > 1` (`M = 2..16` verify): verbatim 16-SG packed-btree F32 state recurrence
//          (`SIMDGPS = 16`, `TG = (32, 16, 1)`, `NT = 512`, `lanes_per_row = 4`, 8 x `float4`
//          SSA state registers; 0-byte AIR change vs baseline).
//   4. Per-head RMSNorm(128) * norm_w * FP32 sigmoid(z) -> BF16 gated output
//
// Zero C arrays / zero LLVM AIR stack allocas. `state_out == state_in` is in-place safe
// (each TG owns its disjoint `hv` slice); `conv_out` MUST be disjoint from `conv_state`
// because paired TGs `2*hk` and `2*hk+1` both read the same `hk` conv-state channels
// (enforced fail-closed by `oq4e_decode_step.zig` OpContract).
//
// Grid: `(1, 1, HV)` = `(1, 1, 32)`,
// Threadgroup: `(32, 32, 1)` (`NT = 1024`) for `kMaxS == 1`, `(32, 16, 1)` (`NT = 512`) for `kMaxS > 1`.

#ifndef QS_GDN_OQ4E_DECODE_STEP_CORE_QKH_HPP
#define QS_GDN_OQ4E_DECODE_STEP_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif
#include "gdn/gdn_f32_gate.qkh.hpp"

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HK == 16 && TNX_GDN_HV == 32 && TNX_GDN_DK == 128 && TNX_GDN_DV == 128,
              "GdnOq4eDecodeStepCore requires HK=16, HV=32, DK=128, DV=128");
static_assert(TNX_GDN_CONV_DIM == 8192, "GdnOq4eDecodeStepCore requires CONV_DIM=8192");

namespace qs_hooks {

template <int kMaxSVal>
struct GdnOq4eStepLoader {
    static_assert(kMaxSVal == 1 || kMaxSVal == 4 || kMaxSVal == 16, "kMaxSVal must be 1, 4, or 16");
    QS_STATIC_CONSTEXPR int kMaxS = kMaxSVal;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[ctx.col_idx]);
    }
};

struct GdnOq4eStepS1Loader {
    typedef GdnOq4eStepLoader<1> Impl;
    QS_STATIC_CONSTEXPR int kMaxS = 1;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnOq4eStepS4Loader {
    typedef GdnOq4eStepLoader<4> Impl;
    QS_STATIC_CONSTEXPR int kMaxS = 4;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnOq4eStepS16Loader {
    typedef GdnOq4eStepLoader<16> Impl;
    QS_STATIC_CONSTEXPR int kMaxS = 16;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnOq4eStepF32StateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnOq4eDecodeStepCore {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE float l2_row_sum_bf16(bfloat partial) {
        float tv = float(partial);
        tv += metal::simd_shuffle_xor(tv, ushort(16));
        tv += metal::simd_shuffle_xor(tv, ushort(8));
        tv += metal::simd_shuffle_xor(tv, ushort(4));
        tv += metal::simd_shuffle_xor(tv, ushort(2));
        tv += metal::simd_shuffle_xor(tv, ushort(1));
        return tv;
    }

    static QS_DEVICE QS_FORCEINLINE float btree_sum32(float v) {
        // Exact 5-level binary tree across 32 lanes: ((c0+c1)+(c2+c3))+((c4+c5)+(c6+c7)) + ...
        // Mathematically 0-ULP identical to the 4-lane packed-btree ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))
        // followed by xor(1) + xor(2).
        v += metal::simd_shuffle_xor(v, ushort(1));
        v += metal::simd_shuffle_xor(v, ushort(2));
        v += metal::simd_shuffle_xor(v, ushort(4));
        v += metal::simd_shuffle_xor(v, ushort(8));
        v += metal::simd_shuffle_xor(v, ushort(16));
        return v;
    }

    static QS_DEVICE QS_FORCEINLINE float4 load_f4_vec(const device float* p) {
        return *reinterpret_cast<const device float4*>(p);
    }

    static QS_DEVICE QS_FORCEINLINE void store_f4_vec(device float* p, float4 v) {
        *reinterpret_cast<device float4*>(p) = v;
    }

    static QS_DEVICE QS_FORCEINLINE float decay_dot4_vec(thread float4& st, float gt, float4 kv) {
        float acc = 0.0f;
        st.x = st.x * gt; acc += st.x * kv.x;
        st.y = st.y * gt; acc += st.y * kv.y;
        st.z = st.z * gt; acc += st.z * kv.z;
        st.w = st.w * gt; acc += st.w * kv.w;
        return acc;
    }

    static QS_DEVICE QS_FORCEINLINE float update_dot4_vec(
        thread float4& st,
        float delta,
        float4 kv,
        float4 qv
    ) {
        float acc = 0.0f;
        st.x = st.x + kv.x * delta; acc += st.x * qv.x;
        st.y = st.y + kv.y * delta; acc += st.y * qv.y;
        st.z = st.z + kv.z * delta; acc += st.z * qv.z;
        st.w = st.w + kv.w * delta; acc += st.w * qv.w;
        return acc;
    }

    static QS_DEVICE QS_FORCEINLINE void step_row_s1(
        thread float4& st,
        float gt,
        float beta_t,
        float v_val,
        float4 kv,
        float4 qv,
        uint lane,
        threadgroup bfloat* ty_dst
    ) {
        const float kv_mem = btree_sum32(decay_dot4_vec(st, gt, kv));
        const float delta = (v_val - kv_mem) * beta_t;
        const float row_out = btree_sum32(update_dot4_vec(st, delta, kv, qv));
        if (lane == 0u) {
            *ty_dst = bfloat(row_out);
        }
    }

    static QS_DEVICE QS_FORCEINLINE bfloat conv_silu_ch_s1(
        uint ch,
        bool write_conv,
        const device bfloat* conv_state,
        const device bfloat* conv_w,
        const device bfloat* qkv,
        device bfloat* conv_out,
        thread bfloat& l2acc
    ) {
        constexpr uint C = uint(TNX_GDN_CONV_DIM);
        const bfloat cs0 = conv_state[ch];
        const bfloat cs1 = conv_state[C + ch];
        const bfloat cs2 = conv_state[2u * C + ch];
        float acc = 0.0f;
        acc += float(cs0) * float(conv_w[ch * 4u + 0u]);
        acc += float(cs1) * float(conv_w[ch * 4u + 1u]);
        acc += float(cs2) * float(conv_w[ch * 4u + 2u]);
        const bfloat xt = qkv[ch];
        acc += float(xt) * float(conv_w[ch * 4u + 3u]);
        if (write_conv) {
            // `conv_out` is strictly disjoint from `conv_state` & `qkv` (enforced by OpContract).
            conv_out[ch] = cs1;
            conv_out[C + ch] = cs2;
            conv_out[2u * C + ch] = xt;
        }
        const bfloat conv = bfloat(acc);
        const bfloat act = bfloat(float(conv) * float(::qs_gdn_f32_gate::Helpers::sigmoid_exact_bf16(conv)));
        const bfloat sqv = bfloat(float(act) * float(act));
        l2acc = bfloat(float(l2acc) + float(sqv));
        return act;
    }

    static QS_DEVICE QS_FORCEINLINE float4 load_f4(const device float* p) {
        return float4(p[0], p[1], p[2], p[3]);
    }

    static QS_DEVICE QS_FORCEINLINE void store_f4(device float* p, float4 v) {
        p[0] = v.x;
        p[1] = v.y;
        p[2] = v.z;
        p[3] = v.w;
    }

    static QS_DEVICE QS_FORCEINLINE float decay_dot4(thread float4& st, float gt, const threadgroup bfloat* kp) {
        float acc = 0.0f;
        st.x = st.x * gt; acc += st.x * float(kp[0]);
        st.y = st.y * gt; acc += st.y * float(kp[1]);
        st.z = st.z * gt; acc += st.z * float(kp[2]);
        st.w = st.w * gt; acc += st.w * float(kp[3]);
        return acc;
    }

    static QS_DEVICE QS_FORCEINLINE float update_dot4(
        thread float4& st,
        float delta,
        const threadgroup bfloat* kp,
        const threadgroup bfloat* qp
    ) {
        float acc = 0.0f;
        st.x = st.x + float(kp[0]) * delta; acc += st.x * float(qp[0]);
        st.y = st.y + float(kp[1]) * delta; acc += st.y * float(qp[1]);
        st.z = st.z + float(kp[2]) * delta; acc += st.z * float(qp[2]);
        st.w = st.w + float(kp[3]) * delta; acc += st.w * float(qp[3]);
        return acc;
    }

    template <int kMaxS>
    static QS_DEVICE QS_FORCEINLINE bfloat conv_silu_ch(
        uint ch,
        uint t,
        uint s_steps,
        bool write_conv,
        const device bfloat* conv_state,
        const device bfloat* conv_w,
        const device bfloat* qkv,
        thread bfloat& ncs0,
        thread bfloat& ncs1,
        thread bfloat& ncs2,
        thread bfloat& l2acc
    ) {
        constexpr uint C = uint(TNX_GDN_CONV_DIM);
        const bfloat cs0 = conv_state[ch];
        const bfloat cs1 = conv_state[C + ch];
        const bfloat cs2 = conv_state[2u * C + ch];
        float acc = 0.0f;
        if constexpr (kMaxS == 1) {
            acc += float(cs0) * float(conv_w[ch * 4u + 0u]);
            acc += float(cs1) * float(conv_w[ch * 4u + 1u]);
            acc += float(cs2) * float(conv_w[ch * 4u + 2u]);
            const bfloat xt = qkv[ch];
            acc += float(xt) * float(conv_w[ch * 4u + 3u]);
            if (write_conv) {
                ncs0 = cs1;
                ncs1 = cs2;
                ncs2 = xt;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint tap = 0u; tap < 3u; ++tap) {
                const uint src = t + tap;
                const bfloat xv = (src < 3u)
                    ? ((src == 0u) ? cs0 : ((src == 1u) ? cs1 : cs2))
                    : qkv[size_t(src - 3u) * C + ch];
                acc += float(xv) * float(conv_w[ch * 4u + tap]);
            }
            const bfloat xt = qkv[size_t(t) * C + ch];
            acc += float(xt) * float(conv_w[ch * 4u + 3u]);
            if (write_conv) {
                const uint s0 = s_steps;
                const uint s1 = s_steps + 1u;
                const uint s2 = s_steps + 2u;
                ncs0 = (s0 < 3u) ? ((s0 == 1u) ? cs1 : cs2) : qkv[size_t(s0 - 3u) * C + ch];
                ncs1 = (s1 < 3u) ? cs2 : qkv[size_t(s1 - 3u) * C + ch];
                ncs2 = qkv[size_t(s2 - 3u) * C + ch];
            }
        }
        const bfloat conv = bfloat(acc);
        const bfloat act = bfloat(float(conv) * float(::qs_gdn_f32_gate::Helpers::sigmoid_exact_bf16(conv)));
        const bfloat sqv = bfloat(float(act) * float(act));
        l2acc = bfloat(float(l2acc) + float(sqv));
        return act;
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr int kMaxS = Binding::in_t::kMaxS;
        constexpr uint HK = uint(TNX_GDN_HK);
        constexpr uint HV = uint(TNX_GDN_HV);
        constexpr uint DK = uint(TNX_GDN_DK);
        constexpr uint DV = uint(TNX_GDN_DV);
        constexpr uint C = uint(TNX_GDN_CONV_DIM);
        constexpr uint SIMDGPS = DV / 8u; // 16

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint hv = QS_BLOCK_IDX_Z();
        const uint hk = hv / (HV / HK);
        const uint s_steps = (kMaxS == 1) ? 1u : p.qs__op_s_steps;

        threadgroup bfloat* tq = reinterpret_cast<threadgroup bfloat*>(qs_smem);
        threadgroup bfloat* tk = tq + size_t(kMaxS) * DK;
        threadgroup bfloat* tv = tk + size_t(kMaxS) * DK;
        threadgroup bfloat* ty = tv + size_t(kMaxS) * DV;
        threadgroup float* tg_g = reinterpret_cast<threadgroup float*>(ty + size_t(kMaxS) * DV);
        threadgroup bfloat* tg_beta = reinterpret_cast<threadgroup bfloat*>(tg_g + size_t(kMaxS));

        const device bfloat* qkv = reinterpret_cast<const device bfloat*>(b.qs__op_qkv);
        const device bfloat* z_in = reinterpret_cast<const device bfloat*>(b.qs__op_z_in);
        const device bfloat* b_in = reinterpret_cast<const device bfloat*>(b.qs__op_b_in);
        const device bfloat* a_in = reinterpret_cast<const device bfloat*>(b.qs__op_a_in);
        const device bfloat* conv_state = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state);
        const device bfloat* conv_w = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        const device bfloat* a_log = reinterpret_cast<const device bfloat*>(b.qs__op_a_log);
        const device bfloat* dt_bias = reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias);
        const device float* state_in = reinterpret_cast<const device float*>(b.qs__op_state_in);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);

        device bfloat* conv_out = reinterpret_cast<device bfloat*>(b.qs__op_conv_out);
        device float* state_out = reinterpret_cast<device float*>(b.qs__op_state_out);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);

        const bfloat q_scale = bfloat(p.qs__op_q_scale);
        const float eps = p.qs__op_eps;

        if constexpr (kMaxS == 1) {
            // M = 1 decode path ONLY: 32-SG (NT = 1024, TG = (32, 32, 1)) coalesced 128-bit
            // `float4` state loads/stores (4 cache lines/row at 100% utilization vs 32 before).
            // Kept strictly off `kMaxS > 1` (M = 2..16) where 16-SG wins on register reuse.
            constexpr uint SIMDGPS_S1 = DV / 4u; // 32 SGs -> NT = 1024, 4 dv rows/SG, 32 lanes/row
            const uint dv0 = sg * 4u;
            const size_t state_base = (size_t(hv) * size_t(DV) + size_t(dv0)) * size_t(DK) + size_t(lane * 4u);
            const device float* sp = state_in + state_base;
            float4 st0 = load_f4_vec(sp + 0u * DK);
            float4 st1 = load_f4_vec(sp + 1u * DK);
            float4 st2 = load_f4_vec(sp + 2u * DK);
            float4 st3 = load_f4_vec(sp + 3u * DK);

            // Stage 1: conv1d(k=4) + SiLU + L2 Q/K norm + decay/beta -> threadgroup memory.
            if (sg < 3u) {
                const bool is_q = (sg == 0u);
                const bool is_k = (sg == 1u);
                const uint head = (is_q || is_k) ? hk : hv;
                const uint channel_base = is_q ? (head * DK)
                    : (is_k ? (HK * DK + head * DK) : (2u * HK * DK + head * DV));
                const bool write_conv = !(is_q || is_k) || ((hv % (HV / HK)) == 0u);
                const uint ch0 = channel_base + lane * 4u;

                bfloat l2acc = bfloat(0.0f);
                const bfloat a0 = conv_silu_ch_s1(ch0 + 0u, write_conv, conv_state, conv_w, qkv, conv_out, l2acc);
                const bfloat a1 = conv_silu_ch_s1(ch0 + 1u, write_conv, conv_state, conv_w, qkv, conv_out, l2acc);
                const bfloat a2 = conv_silu_ch_s1(ch0 + 2u, write_conv, conv_state, conv_w, qkv, conv_out, l2acc);
                const bfloat a3 = conv_silu_ch_s1(ch0 + 3u, write_conv, conv_state, conv_w, qkv, conv_out, l2acc);

                if (is_q || is_k) {
                    const float tv_sum = l2_row_sum_bf16(l2acc);
                    const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(1e-6f)));
                    const bfloat inv = bfloat(metal::precise::rsqrt(float(eps_l2)));
                    const bfloat l0 = bfloat(float(a0) * float(inv));
                    const bfloat l1 = bfloat(float(a1) * float(inv));
                    const bfloat l2 = bfloat(float(a2) * float(inv));
                    const bfloat l3 = bfloat(float(a3) * float(inv));
                    const uint dst = lane * 4u;
                    if (is_q) {
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(tq + dst) = metal::vec<bfloat, 4>(
                            bfloat(float(l0) * float(q_scale)),
                            bfloat(float(l1) * float(q_scale)),
                            bfloat(float(l2) * float(q_scale)),
                            bfloat(float(l3) * float(q_scale)));
                    } else {
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(tk + dst) =
                            metal::vec<bfloat, 4>(l0, l1, l2, l3);
                    }
                } else {
                    const uint dst = lane * 4u;
                    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(tv + dst) =
                        metal::vec<bfloat, 4>(a0, a1, a2, a3);
                }
            }

            if (sg == (SIMDGPS_S1 - 1u) && lane == 0u) {
                const bfloat bv = b_in[hv];
                tg_beta[0] = ::qs_gdn_f32_gate::Helpers::sigmoid_exact_bf16(bv);

                // Exact overflow-safe F32 gate g = exp(-(exp(a_log) * softplus_f32_exact(a + dt_bias))).
                const float apd = float(a_in[hv]) + float(dt_bias[hv]);
                const float sp_v = ::qs_gdn_f32_gate::Helpers::softplus_f32_exact(apd);
                const float ea = metal::precise::exp(float(a_log[hv]));
                tg_g[0] = metal::precise::exp(-(ea * sp_v));
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Stage 2: 32-lane coalesced F32 state recurrence with exact 5-level `btree_sum32`.
            device float* so = state_out + state_base;
            const float gt = tg_g[0];
            const float beta_t = float(tg_beta[0]);
            const metal::vec<bfloat, 4> kb = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(tk + lane * 4u);
            const metal::vec<bfloat, 4> qb = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(tq + lane * 4u);
            const float4 kv = float4(float(kb[0]), float(kb[1]), float(kb[2]), float(kb[3]));
            const float4 qv = float4(float(qb[0]), float(qb[1]), float(qb[2]), float(qb[3]));
            const metal::vec<bfloat, 4> vb = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(tv + dv0);

            step_row_s1(st0, gt, beta_t, float(vb[0]), kv, qv, lane, ty + dv0 + 0u);
            store_f4_vec(so + 0u * DK, st0);
            step_row_s1(st1, gt, beta_t, float(vb[1]), kv, qv, lane, ty + dv0 + 1u);
            store_f4_vec(so + 1u * DK, st1);
            step_row_s1(st2, gt, beta_t, float(vb[2]), kv, qv, lane, ty + dv0 + 2u);
            store_f4_vec(so + 2u * DK, st2);
            step_row_s1(st3, gt, beta_t, float(vb[3]), kv, qv, lane, ty + dv0 + 3u);
            store_f4_vec(so + 3u * DK, st3);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Stage 3: per-head RMSNorm(128) * norm_w * FP32 sigmoid(z) -> BF16 gated output.
            if (sg == 0u) {
                const size_t base = size_t(hv) * DV + lane * 4u;
                const metal::vec<bfloat, 4> xv = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(ty + lane * 4u);
                const float x0 = float(xv[0]);
                const float x1 = float(xv[1]);
                const float x2 = float(xv[2]);
                const float x3 = float(xv[3]);
                float sumsq = 0.0f;
                sumsq += x0 * x0;
                sumsq += x1 * x1;
                sumsq += x2 * x2;
                sumsq += x3 * x3;
                sumsq = metal::simd_sum(sumsq);
                const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
                const uint nw_off = lane * 4u;

                {
                    const bfloat n0 = norm_w[nw_off + 0u] * bfloat(x0 * inv);
                    const float z0 = float(z_in[base + 0u]);
                    const float s0 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z0)));
                    out[base + 0u] = bfloat(float(n0) * ((z0 < 0.0f) ? s0 : (1.0f - s0)));
                }
                {
                    const bfloat n1 = norm_w[nw_off + 1u] * bfloat(x1 * inv);
                    const float z1 = float(z_in[base + 1u]);
                    const float s1 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z1)));
                    out[base + 1u] = bfloat(float(n1) * ((z1 < 0.0f) ? s1 : (1.0f - s1)));
                }
                {
                    const bfloat n2 = norm_w[nw_off + 2u] * bfloat(x2 * inv);
                    const float z2 = float(z_in[base + 2u]);
                    const float s2 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z2)));
                    out[base + 2u] = bfloat(float(n2) * ((z2 < 0.0f) ? s2 : (1.0f - s2)));
                }
                {
                    const bfloat n3 = norm_w[nw_off + 3u] * bfloat(x3 * inv);
                    const float z3 = float(z_in[base + 3u]);
                    const float s3 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z3)));
                    out[base + 3u] = bfloat(float(n3) * ((z3 < 0.0f) ? s3 : (1.0f - s3)));
                }
            }
            return;
        }

        constexpr int lanes_per_row = 4;
        constexpr int rows_per_sg = 8;
        constexpr int values_per_lane = 32;
        const int lane_in_row = int(lane) & (lanes_per_row - 1);
        const int dv_idx = int(sg) * rows_per_sg + int(lane) / lanes_per_row;
        const size_t state_off = (size_t(hv) * size_t(DV) + size_t(dv_idx)) * size_t(DK) +
            size_t(lane_in_row * values_per_lane);

        const device float* sp = state_in + state_off;
        float4 st0 = load_f4(sp + 0);
        float4 st1 = load_f4(sp + 4);
        float4 st2 = load_f4(sp + 8);
        float4 st3 = load_f4(sp + 12);
        float4 st4 = load_f4(sp + 16);
        float4 st5 = load_f4(sp + 20);
        float4 st6 = load_f4(sp + 24);
        float4 st7 = load_f4(sp + 28);

        bfloat ncs0_0 = bfloat(0.0f), ncs0_1 = bfloat(0.0f), ncs0_2 = bfloat(0.0f), ncs0_3 = bfloat(0.0f);
        bfloat ncs1_0 = bfloat(0.0f), ncs1_1 = bfloat(0.0f), ncs1_2 = bfloat(0.0f), ncs1_3 = bfloat(0.0f);
        bfloat ncs2_0 = bfloat(0.0f), ncs2_1 = bfloat(0.0f), ncs2_2 = bfloat(0.0f), ncs2_3 = bfloat(0.0f);
        uint write_ch_base = 0u;
        bool do_write_conv = false;

        // Stage 1: conv1d(k=4) + SiLU + L2 Q/K norm + decay/beta -> threadgroup memory.
        for (uint task = sg; task < 3u * s_steps; task += SIMDGPS) {
            const uint t = (kMaxS == 1) ? 0u : (task / 3u);
            const uint kind = (kMaxS == 1) ? task : (task - t * 3u);
            const bool is_q = (kind == 0u);
            const bool is_k = (kind == 1u);
            const uint head = (is_q || is_k) ? hk : hv;
            const uint channel_base = is_q ? (head * DK)
                : (is_k ? (HK * DK + head * DK) : (2u * HK * DK + head * DV));
            const bool write_conv = (t == 0u) && (!(is_q || is_k) || ((hv % (HV / HK)) == 0u));
            const uint ch0 = channel_base + lane * 4u;
            if (write_conv) {
                write_ch_base = ch0;
                do_write_conv = true;
            }

            bfloat l2acc = bfloat(0.0f);
            const bfloat a0 = conv_silu_ch<kMaxS>(ch0 + 0u, t, s_steps, write_conv, conv_state, conv_w, qkv, ncs0_0, ncs1_0, ncs2_0, l2acc);
            const bfloat a1 = conv_silu_ch<kMaxS>(ch0 + 1u, t, s_steps, write_conv, conv_state, conv_w, qkv, ncs0_1, ncs1_1, ncs2_1, l2acc);
            const bfloat a2 = conv_silu_ch<kMaxS>(ch0 + 2u, t, s_steps, write_conv, conv_state, conv_w, qkv, ncs0_2, ncs1_2, ncs2_2, l2acc);
            const bfloat a3 = conv_silu_ch<kMaxS>(ch0 + 3u, t, s_steps, write_conv, conv_state, conv_w, qkv, ncs0_3, ncs1_3, ncs2_3, l2acc);

            if (is_q || is_k) {
                const float tv_sum = l2_row_sum_bf16(l2acc);
                const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(1e-6f)));
                const bfloat inv = bfloat(metal::precise::rsqrt(float(eps_l2)));
                const bfloat l0 = bfloat(float(a0) * float(inv));
                const bfloat l1 = bfloat(float(a1) * float(inv));
                const bfloat l2 = bfloat(float(a2) * float(inv));
                const bfloat l3 = bfloat(float(a3) * float(inv));
                const uint dst = t * DK + lane * 4u;
                if (is_q) {
                    tq[dst + 0u] = bfloat(float(l0) * float(q_scale));
                    tq[dst + 1u] = bfloat(float(l1) * float(q_scale));
                    tq[dst + 2u] = bfloat(float(l2) * float(q_scale));
                    tq[dst + 3u] = bfloat(float(l3) * float(q_scale));
                } else {
                    tk[dst + 0u] = l0;
                    tk[dst + 1u] = l1;
                    tk[dst + 2u] = l2;
                    tk[dst + 3u] = l3;
                }
            } else {
                const uint dst = t * DV + lane * 4u;
                tv[dst + 0u] = a0;
                tv[dst + 1u] = a1;
                tv[dst + 2u] = a2;
                tv[dst + 3u] = a3;
            }
        }

        if (sg == (SIMDGPS - 1u) && lane < s_steps) {
            const uint t = lane;
            const bfloat bv = b_in[t * HV + hv];
            tg_beta[t] = ::qs_gdn_f32_gate::Helpers::sigmoid_exact_bf16(bv);

            // Exact overflow-safe F32 gate g = exp(-(exp(a_log) * softplus_f32_exact(a + dt_bias))).
            const float apd = float(a_in[t * HV + hv]) + float(dt_bias[hv]);
            const float sp_v = ::qs_gdn_f32_gate::Helpers::softplus_f32_exact(apd);
            const float ea = metal::precise::exp(float(a_log[hv]));
            tg_g[t] = metal::precise::exp(-(ea * sp_v));
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (do_write_conv) {
            conv_out[write_ch_base + 0u] = ncs0_0;
            conv_out[write_ch_base + 1u] = ncs0_1;
            conv_out[write_ch_base + 2u] = ncs0_2;
            conv_out[write_ch_base + 3u] = ncs0_3;
            conv_out[C + write_ch_base + 0u] = ncs1_0;
            conv_out[C + write_ch_base + 1u] = ncs1_1;
            conv_out[C + write_ch_base + 2u] = ncs1_2;
            conv_out[C + write_ch_base + 3u] = ncs1_3;
            conv_out[2u * C + write_ch_base + 0u] = ncs2_0;
            conv_out[2u * C + write_ch_base + 1u] = ncs2_1;
            conv_out[2u * C + write_ch_base + 2u] = ncs2_2;
            conv_out[2u * C + write_ch_base + 3u] = ncs2_3;
        }

        // Stage 2: packed-btree F32 state recurrence for t = 0..s_steps-1.
        for (uint t = 0u; t < s_steps; ++t) {
            const float gt = tg_g[t];
            const threadgroup bfloat* q_ = tq + t * DK + uint(lane_in_row * values_per_lane);
            const threadgroup bfloat* k_ = tk + t * DK + uint(lane_in_row * values_per_lane);

            const float p0 = decay_dot4(st0, gt, k_ + 0);
            const float p1 = decay_dot4(st1, gt, k_ + 4);
            const float p2 = decay_dot4(st2, gt, k_ + 8);
            const float p3 = decay_dot4(st3, gt, k_ + 12);
            const float p4 = decay_dot4(st4, gt, k_ + 16);
            const float p5 = decay_dot4(st5, gt, k_ + 20);
            const float p6 = decay_dot4(st6, gt, k_ + 24);
            const float p7 = decay_dot4(st7, gt, k_ + 28);
            float kv_mem = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
            kv_mem += metal::simd_shuffle_xor(kv_mem, ushort(1));
            kv_mem += metal::simd_shuffle_xor(kv_mem, ushort(2));

            const float delta = (float(tv[t * DV + uint(dv_idx)]) - kv_mem) * float(tg_beta[t]);

            const float o0 = update_dot4(st0, delta, k_ + 0, q_ + 0);
            const float o1 = update_dot4(st1, delta, k_ + 4, q_ + 4);
            const float o2 = update_dot4(st2, delta, k_ + 8, q_ + 8);
            const float o3 = update_dot4(st3, delta, k_ + 12, q_ + 12);
            const float o4 = update_dot4(st4, delta, k_ + 16, q_ + 16);
            const float o5 = update_dot4(st5, delta, k_ + 20, q_ + 20);
            const float o6 = update_dot4(st6, delta, k_ + 24, q_ + 24);
            const float o7 = update_dot4(st7, delta, k_ + 28, q_ + 28);
            float row_out = ((o0 + o1) + (o2 + o3)) + ((o4 + o5) + (o6 + o7));
            row_out += metal::simd_shuffle_xor(row_out, ushort(1));
            row_out += metal::simd_shuffle_xor(row_out, ushort(2));
            if (lane_in_row == 0) {
                ty[t * DV + uint(dv_idx)] = bfloat(row_out);
            }
        }

        device float* so = state_out + state_off;
        store_f4(so + 0, st0);
        store_f4(so + 4, st1);
        store_f4(so + 8, st2);
        store_f4(so + 12, st3);
        store_f4(so + 16, st4);
        store_f4(so + 20, st5);
        store_f4(so + 24, st6);
        store_f4(so + 28, st7);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Stage 3: per-head RMSNorm(128) * norm_w * FP32 sigmoid(z) -> BF16 gated output.
        if (sg < s_steps) {
            const uint t = (kMaxS == 1) ? 0u : sg;
            const size_t base = (size_t(t) * HV + hv) * DV + lane * 4u;
            const uint ty_base = t * DV + lane * 4u;
            const float x0 = float(ty[ty_base + 0u]);
            const float x1 = float(ty[ty_base + 1u]);
            const float x2 = float(ty[ty_base + 2u]);
            const float x3 = float(ty[ty_base + 3u]);
            float sumsq = 0.0f;
            sumsq += x0 * x0;
            sumsq += x1 * x1;
            sumsq += x2 * x2;
            sumsq += x3 * x3;
            sumsq = metal::simd_sum(sumsq);
            const float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
            const uint nw_off = lane * 4u;

            {
                const bfloat n0 = norm_w[nw_off + 0u] * bfloat(x0 * inv);
                const float z0 = float(z_in[base + 0u]);
                const float s0 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z0)));
                out[base + 0u] = bfloat(float(n0) * ((z0 < 0.0f) ? s0 : (1.0f - s0)));
            }
            {
                const bfloat n1 = norm_w[nw_off + 1u] * bfloat(x1 * inv);
                const float z1 = float(z_in[base + 1u]);
                const float s1 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z1)));
                out[base + 1u] = bfloat(float(n1) * ((z1 < 0.0f) ? s1 : (1.0f - s1)));
            }
            {
                const bfloat n2 = norm_w[nw_off + 2u] * bfloat(x2 * inv);
                const float z2 = float(z_in[base + 2u]);
                const float s2 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z2)));
                out[base + 2u] = bfloat(float(n2) * ((z2 < 0.0f) ? s2 : (1.0f - s2)));
            }
            {
                const bfloat n3 = norm_w[nw_off + 3u] * bfloat(x3 * inv);
                const float z3 = float(z_in[base + 3u]);
                const float s3 = 1.0f / (1.0f + metal::precise::exp(metal::fabs(z3)));
                out[base + 3u] = bfloat(float(n3) * ((z3 < 0.0f) ? s3 : (1.0f - s3)));
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_OQ4E_DECODE_STEP_CORE_QKH_HPP
