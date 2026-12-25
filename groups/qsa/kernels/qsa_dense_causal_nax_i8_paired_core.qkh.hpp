// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Paired 2-Query Dense Causal NAX INT8 QK + INT8 PV SDPA Prefill
// (`QsaDenseCausalNaxI8PairedCore`, `L760`).
//
// Exact 0-ULP port of `src/attention/qsa.metal` (`QSA_KERNEL == 27`, `K27_MODE == 0`, `XCHG_I16 == 0`,
// `tnx_qsa_dense_causal_nax_i8_paired`, `T=bfloat16, GQA=8, D=256`):
//   - 2 simdgroups (`dh = 0..1`, each owning `DH_DIM_P = 128` of `D = 256`), `4,352 B` SMEM (`<= 8 KiB`)
//   - Mirrored causal-balanced TG scheduling (`tq = (tq_raw & 1) ? (n_tq - 1 - (tq_raw >> 1)) : (tq_raw >> 1)`)
//   - Hoisted Q (`qa_ct0..3`), register-direct `kb_ct`/`vb_ct`, double-buffered scaled `half4` exchange
//   - `16x32x32` NAX INT8 QK + `16x32x32` NAX INT8 PV via `mpp::tensor_ops::matmul2d` (`execution_simdgroup`)
//   - Zero sparse block/merge/gather indirection, flat `[1, hkv, kL, 256]` KV layout.
//
// Grid: `(ceil(qL / 2), hkv, 1)` threadgroups, TG: `(64, 1, 1)`, `.mlx_safe`.
// Zero stack allocas (`float4` SSA accumulator tiles).

#ifndef QS_QSA_DENSE_CAUSAL_NAX_I8_PAIRED_CORE_QKH_HPP
#define QS_QSA_DENSE_CAUSAL_NAX_I8_PAIRED_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_GQA_SERVED
#error "TNX_QSA_GQA_SERVED must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaDenseCausalNaxI8PairedCore requires HEAD_DIM == 256");
static_assert(TNX_QSA_GQA_SERVED == 8, "QsaDenseCausalNaxI8PairedCore requires GQA == 8");

namespace qs_qsa_k27_detail {

struct QsaK27Smem {
    union {
        qs_u16 xchg_h[2][2][32 * 16]; // 4,096 B
        qs_i8 q_stage[2 * 512];       // 1,024 B
    };
    float ks_t[2][32];                //   256 B
};
static_assert(sizeof(QsaK27Smem) == 4352u, "QsaK27Smem size mismatch");

} // namespace qs_qsa_k27_detail

namespace qs_hooks {

struct QsaDenseCausalNaxI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kGqa = TNX_QSA_GQA_SERVED;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_q_u4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device uint4*>(reinterpret_cast<const device int8_t*>(b.qs__op_q_q) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_q_scale(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_q_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* k_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_k_q) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ks_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_k_s) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* v_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_v_q) + off;
    }
#endif
};

struct QsaDenseCausalVmScaleBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 r = qs_f32_to_bf16(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = r;
        return r;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* vm_base(
        QS_CONST_REF(Bindings) b, int kvh, int dh, size_t vm_s1, size_t vm_s2
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_vm) +
            (size_t)kvh * vm_s1 + (size_t)(dh * 128) * vm_s2;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_out4(
        QS_CONST_REF(Bindings) b, long off, metal::vec<bfloat, 4> val
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_out) + off) = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaDenseCausalNaxI8PairedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (qs_u32)sizeof(::qs_qsa_k27_detail::QsaK27Smem);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr int D = 256;
        constexpr int DH_DIM_P = 128;
        constexpr int K_SUB = 32;
        constexpr int N_CH = DH_DIM_P / K_SUB; // 4
        constexpr int PV_K = 32;
        constexpr int PV_N = 32;
        constexpr float LOG127 = 6.98868468677f;
        constexpr float XCHG_SCALE = 1.0f / 64.0f;
        constexpr float XCHG_INV = 64.0f;

        const int qL = int(p.qs__op_q_len);
        const int n_tq = (qL + 1) >> 1;
        const int tq_raw = int(QS_BLOCK_IDX_X());
        if (tq_raw >= n_tq) return;
        const int tq = (tq_raw & 1) ? (n_tq - 1 - (tq_raw >> 1)) : (tq_raw >> 1);
        const int kvh = int(QS_BLOCK_IDX_Y());
        const ushort dh = ushort(QS_HW_WARP_ID());
        const ushort lane = ushort(QS_HW_LANE_ID());
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);

        const int offset = p.qs__op_offset;
        const int kL = int(p.qs__op_k_len);
        const float scale2 = p.qs__op_scale * 1.44269504088896340736f;

        const int t0 = 2 * tq;
        const bool has1 = (t0 + 1) < qL;
        const int t1 = has1 ? (t0 + 1) : t0;

        const int p0 = offset + t0;
        const int p1 = offset + t1;
        const int tok_end0 = metal::max(0, metal::min(p0 + 1, kL));
        const int tok_end1 = has1 ? metal::max(0, metal::min(p1 + 1, kL)) : tok_end0;

        const int h0 = kvh * 8 + int(fm);
        const float qs0_sc = LoaderT::load_q_scale(b, (size_t)h0 * (size_t)qL + (size_t)t0) * scale2;
        const float qs1_sc = has1 ? (LoaderT::load_q_scale(b, (size_t)h0 * (size_t)qL + (size_t)t1) * scale2) : 0.0f;

        threadgroup ::qs_qsa_k27_detail::QsaK27Smem& sm =
            *reinterpret_cast<threadgroup ::qs_qsa_k27_detail::QsaK27Smem*>(smem_raw);
        threadgroup half (*xchg_h)[2][32 * 16] =
            reinterpret_cast<threadgroup half (*)[2][32 * 16]>(sm.xchg_h);

        float4 of0 = float4(0.0f), of1 = float4(0.0f), of2 = float4(0.0f), of3 = float4(0.0f);
        float4 of4 = float4(0.0f), of5 = float4(0.0f), of6 = float4(0.0f), of7 = float4(0.0f);
        float4 of8 = float4(0.0f), of9 = float4(0.0f), of10 = float4(0.0f), of11 = float4(0.0f);
        float4 of12 = float4(0.0f), of13 = float4(0.0f), of14 = float4(0.0f), of15 = float4(0.0f);
        float max_s0 = -FLT_MAX;
        float max_s1 = -FLT_MAX;
        float sum_s0 = 0.0f;
        float sum_s1 = 0.0f;

        constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
        mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
        metal::tensor<threadgroup int8_t, metal::extents<int, K_SUB, 16>, metal::tensor_inline> Qt(
            reinterpret_cast<threadgroup int8_t*>(sm.q_stage) + int(dh) * 512,
            metal::extents<int, K_SUB, 16>(),
            metal::array<int, 2>({1, K_SUB}));
        auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
        auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto qa_ct2 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto qa_ct3 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
            16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
        auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        {
            const int qr = int(lane >> 1);
            const int chunk = int(lane & 1u) * 16;
            const int hq_r = kvh * 8 + (qr & 7);
            const int q_tok = (qr < 8) ? t0 : t1;
            #pragma clang loop unroll(full)
            for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
                uint4 qv = uint4(0u);
                if (qr < 8 || has1) {
                    const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul +
                        (size_t)(int(dh) * DH_DIM_P + ch_q * K_SUB + chunk);
                    qv = LoaderT::load_q_u4(b, qoff);
                }
                *reinterpret_cast<threadgroup uint4*>(sm.q_stage + int(dh) * 512 + qr * K_SUB + chunk) = qv;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (ch_q == 0) qa_ct0.load(q_sl);
                else if (ch_q == 1) qa_ct1.load(q_sl);
                else if (ch_q == 2) qa_ct2.load(q_sl);
                else qa_ct3.load(q_sl);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(int(dh) * DH_DIM_P);
        const device int8_t* kq_base = LoaderT::k_ptr(b, kq_head_base + (size_t)fn);
        const device int8_t* vq_base = LoaderT::v_ptr(b, kq_head_base + (size_t)fn);
        const device float* ks_base = LoaderT::ks_ptr(b, (size_t)kvh * (size_t)kL);

        const int nsteps = (tok_end1 + 31) >> 5;
        const int n_full = tok_end0 >> 5;

        auto run_step = [&](int step, bool is_tail) __attribute__((always_inline)) {
            const int cur_sb = step & 1;
            const int k_start = step << 5;
            const uint krow0 = uint(is_tail ? metal::min(k_start + 0 + int(fm), kL - 1) : (k_start + 0 + int(fm)));
            const uint krow1 = uint(is_tail ? metal::min(k_start + 8 + int(fm), kL - 1) : (k_start + 8 + int(fm)));
            const uint krow2 = uint(is_tail ? metal::min(k_start + 16 + int(fm), kL - 1) : (k_start + 16 + int(fm)));
            const uint krow3 = uint(is_tail ? metal::min(k_start + 24 + int(fm), kL - 1) : (k_start + 24 + int(fm)));
            const uint4 krow = uint4(krow0, krow1, krow2, krow3);

            float fac0 = 1.0f, fac1 = 1.0f;
            float bs0 = 0.0f, bs1 = 0.0f;

            {
                auto s_ct = qk_op.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(qa_ct0)>,
                    metal::remove_addrspace_t<decltype(kb_ct)>,
                    int32_t>();
                #pragma clang loop unroll(full)
                for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
                    #pragma clang loop unroll(full)
                    for (short r = 0; r < 4; ++r) {
                        const device int8_t* kp = kq_base + (size_t)krow[r] * 256ul + (size_t)(ch_k * K_SUB);
                        #pragma clang loop unroll(full)
                        for (short ch_d = 0; ch_d < 2; ++ch_d) {
                            const char4 v4 = *reinterpret_cast<const device char4*>(kp + ch_d * 16);
                            kb_ct[ch_d * 16 + r * 4 + 0] = v4[0];
                            kb_ct[ch_d * 16 + r * 4 + 1] = v4[1];
                            kb_ct[ch_d * 16 + r * 4 + 2] = v4[2];
                            kb_ct[ch_d * 16 + r * 4 + 3] = v4[3];
                        }
                    }
                    if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
                    else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
                    else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
                    else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
                }

                threadgroup half* mine = xchg_h[cur_sb][dh] + int(lane) * 16;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 16; i += 4) {
                    *reinterpret_cast<threadgroup half4*>(mine + i) =
                        half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
                }
                if (dh == 0u) {
                    const int kp = k_start + int(lane);
                    sm.ks_t[cur_sb][lane] = (!is_tail || kp < kL) ? ks_base[kp] : 0.0f;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                const threadgroup half* sg0_h = xchg_h[cur_sb][0] + int(lane) * 16;
                const threadgroup half* sg1_h = xchg_h[cur_sb][1] + int(lane) * 16;

                float4 sc0_f0, sc1_f0, sc0_f1, sc1_f1;
                int nv0_f0, nv1_f0, nv0_f1, nv1_f1;
                {
                    const int cb0 = k_start + int(fn);
                    nv0_f0 = is_tail ? metal::clamp(tok_end0 - cb0, 0, 4) : 4;
                    nv1_f0 = is_tail ? (has1 ? metal::clamp(tok_end1 - cb0, 0, 4) : 0) : (has1 ? 4 : 0);
                    const float4 kv = *reinterpret_cast<const threadgroup float4*>(sm.ks_t[cur_sb] + int(fn));
                    const float4 s0 = (float4(*reinterpret_cast<const threadgroup half4*>(sg0_h + 0)) +
                        float4(*reinterpret_cast<const threadgroup half4*>(sg1_h + 0))) * XCHG_INV;
                    const float4 s1 = (float4(*reinterpret_cast<const threadgroup half4*>(sg0_h + 4)) +
                        float4(*reinterpret_cast<const threadgroup half4*>(sg1_h + 4))) * XCHG_INV;
                    const float4 sc0b = qs0_sc * kv;
                    const float4 sc1b = qs1_sc * kv;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        sc0_f0[j] = (j < nv0_f0) ? (s0[j] * sc0b[j]) : -INFINITY;
                        sc1_f0[j] = (j < nv1_f0) ? (s1[j] * sc1b[j]) : -INFINITY;
                    }
                }
                {
                    const int cb1 = k_start + 16 + int(fn);
                    nv0_f1 = is_tail ? metal::clamp(tok_end0 - cb1, 0, 4) : 4;
                    nv1_f1 = is_tail ? (has1 ? metal::clamp(tok_end1 - cb1, 0, 4) : 0) : (has1 ? 4 : 0);
                    const float4 kv = *reinterpret_cast<const threadgroup float4*>(sm.ks_t[cur_sb] + 16 + int(fn));
                    const float4 s0 = (float4(*reinterpret_cast<const threadgroup half4*>(sg0_h + 8)) +
                        float4(*reinterpret_cast<const threadgroup half4*>(sg1_h + 8))) * XCHG_INV;
                    const float4 s1 = (float4(*reinterpret_cast<const threadgroup half4*>(sg0_h + 12)) +
                        float4(*reinterpret_cast<const threadgroup half4*>(sg1_h + 12))) * XCHG_INV;
                    const float4 sc0b = qs0_sc * kv;
                    const float4 sc1b = qs1_sc * kv;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        sc0_f1[j] = (j < nv0_f1) ? (s0[j] * sc0b[j]) : -INFINITY;
                        sc1_f1[j] = (j < nv1_f1) ? (s1[j] * sc1b[j]) : -INFINITY;
                    }
                }

                // Query 0 softmax + int8 P quant
                {
                    float mb = metal::max(
                        metal::max(metal::max(sc0_f0[0], sc0_f0[1]), metal::max(sc0_f0[2], sc0_f0[3])),
                        metal::max(metal::max(sc0_f1[0], sc0_f1[1]), metal::max(sc0_f1[2], sc0_f1[3])));
                    mb = metal::max(mb, metal::simd_shuffle_xor(mb, ushort(1)));
                    mb = metal::max(mb, metal::simd_shuffle_xor(mb, ushort(8)));
                    const bool mb_ok = (mb > -1e30f);
                    const float mn = metal::max(max_s0, mb);
                    fac0 = (max_s0 == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : metal::fast::exp2(max_s0 - mn);
                    bs0 = (!mb_ok || mn == -FLT_MAX) ? 0.0f : metal::fast::exp2(mb - mn);
                    const float off = mb_ok ? (LOG127 - mb) : -100.0f;
                    const float4 f0 = mb_ok ? float4(
                        (0 < nv0_f0) ? metal::fast::exp2(sc0_f0[0] + off) : 0.0f,
                        (1 < nv0_f0) ? metal::fast::exp2(sc0_f0[1] + off) : 0.0f,
                        (2 < nv0_f0) ? metal::fast::exp2(sc0_f0[2] + off) : 0.0f,
                        (3 < nv0_f0) ? metal::fast::exp2(sc0_f0[3] + off) : 0.0f) : float4(0.0f);
                    const float4 f1 = mb_ok ? float4(
                        (0 < nv0_f1) ? metal::fast::exp2(sc0_f1[0] + off) : 0.0f,
                        (1 < nv0_f1) ? metal::fast::exp2(sc0_f1[1] + off) : 0.0f,
                        (2 < nv0_f1) ? metal::fast::exp2(sc0_f1[2] + off) : 0.0f,
                        (3 < nv0_f1) ? metal::fast::exp2(sc0_f1[3] + off) : 0.0f) : float4(0.0f);
                    const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
                    const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        pa_ct[0 + j] = int8_t(iq0[j]);
                        pa_ct[8 + j] = int8_t(iq1[j]);
                    }
                    const int4 r4 = iq0 + iq1;
                    int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
                    rs_i += metal::simd_shuffle_xor(rs_i, ushort(1));
                    rs_i += metal::simd_shuffle_xor(rs_i, ushort(8));
                    max_s0 = mn;
                    sum_s0 = metal::fma(sum_s0, fac0, float(rs_i) * bs0);
                }
                // Query 1 softmax + int8 P quant
                {
                    float mb = metal::max(
                        metal::max(metal::max(sc1_f0[0], sc1_f0[1]), metal::max(sc1_f0[2], sc1_f0[3])),
                        metal::max(metal::max(sc1_f1[0], sc1_f1[1]), metal::max(sc1_f1[2], sc1_f1[3])));
                    mb = metal::max(mb, metal::simd_shuffle_xor(mb, ushort(1)));
                    mb = metal::max(mb, metal::simd_shuffle_xor(mb, ushort(8)));
                    const bool mb_ok = (mb > -1e30f);
                    const float mn = metal::max(max_s1, mb);
                    fac1 = (max_s1 == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : metal::fast::exp2(max_s1 - mn);
                    bs1 = (!mb_ok || mn == -FLT_MAX) ? 0.0f : metal::fast::exp2(mb - mn);
                    const float off = mb_ok ? (LOG127 - mb) : -100.0f;
                    const float4 f0 = mb_ok ? float4(
                        (0 < nv1_f0) ? metal::fast::exp2(sc1_f0[0] + off) : 0.0f,
                        (1 < nv1_f0) ? metal::fast::exp2(sc1_f0[1] + off) : 0.0f,
                        (2 < nv1_f0) ? metal::fast::exp2(sc1_f0[2] + off) : 0.0f,
                        (3 < nv1_f0) ? metal::fast::exp2(sc1_f0[3] + off) : 0.0f) : float4(0.0f);
                    const float4 f1 = mb_ok ? float4(
                        (0 < nv1_f1) ? metal::fast::exp2(sc1_f1[0] + off) : 0.0f,
                        (1 < nv1_f1) ? metal::fast::exp2(sc1_f1[1] + off) : 0.0f,
                        (2 < nv1_f1) ? metal::fast::exp2(sc1_f1[2] + off) : 0.0f,
                        (3 < nv1_f1) ? metal::fast::exp2(sc1_f1[3] + off) : 0.0f) : float4(0.0f);
                    const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
                    const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        pa_ct[4 + j] = int8_t(iq0[j]);
                        pa_ct[12 + j] = int8_t(iq1[j]);
                    }
                    const int4 r4 = iq0 + iq1;
                    int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
                    rs_i += metal::simd_shuffle_xor(rs_i, ushort(1));
                    rs_i += metal::simd_shuffle_xor(rs_i, ushort(8));
                    max_s1 = mn;
                    sum_s1 = metal::fma(sum_s1, fac1, float(rs_i) * bs1);
                }
            }

            {
                auto o_ct = pv_op.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(pa_ct)>,
                    metal::remove_addrspace_t<decltype(vb_ct)>,
                    int32_t>();
                #define QSA_K27_PV_CH(ch_v_, a_, b_, c_, d_)                                               \
                    do {                                                                                   \
                        _Pragma("clang loop unroll(full)")                                                 \
                        for (short r = 0; r < 4; ++r) {                                                    \
                            const device int8_t* vp = vq_base + (size_t)krow[r] * 256ul + (size_t)((ch_v_) * 32); \
                            const int r_base = (r >> 1) * 16 + (r & 1) * 4;                                \
                            const char4 v4_0 = *reinterpret_cast<const device char4*>(vp);                 \
                            vb_ct[r_base + 0] = v4_0[0]; vb_ct[r_base + 1] = v4_0[1];                      \
                            vb_ct[r_base + 2] = v4_0[2]; vb_ct[r_base + 3] = v4_0[3];                      \
                            const char4 v4_1 = *reinterpret_cast<const device char4*>(vp + 16);            \
                            vb_ct[r_base + 8] = v4_1[0]; vb_ct[r_base + 9] = v4_1[1];                      \
                            vb_ct[r_base + 10] = v4_1[2]; vb_ct[r_base + 11] = v4_1[3];                    \
                        }                                                                                  \
                        pv_op.run(pa_ct, vb_ct, o_ct);                                                     \
                        (a_) = metal::fma((a_), float4(fac0), float4(o_ct[0], o_ct[1], o_ct[2], o_ct[3]) * bs0); \
                        (b_) = metal::fma((b_), float4(fac1), float4(o_ct[4], o_ct[5], o_ct[6], o_ct[7]) * bs1); \
                        (c_) = metal::fma((c_), float4(fac0), float4(o_ct[8], o_ct[9], o_ct[10], o_ct[11]) * bs0); \
                        (d_) = metal::fma((d_), float4(fac1), float4(o_ct[12], o_ct[13], o_ct[14], o_ct[15]) * bs1); \
                    } while (0)
                QSA_K27_PV_CH(0, of0, of1, of2, of3);
                QSA_K27_PV_CH(1, of4, of5, of6, of7);
                QSA_K27_PV_CH(2, of8, of9, of10, of11);
                QSA_K27_PV_CH(3, of12, of13, of14, of15);
                #undef QSA_K27_PV_CH
            }
        };

        for (int step = 0; step < n_full; ++step) {
            run_step(step, false);
        }
        for (int step = n_full; step < nsteps; ++step) {
            run_step(step, true);
        }

        const size_t vm_s1 = (size_t)p.qs__op_vm_s1;
        const size_t vm_s2 = (size_t)p.qs__op_vm_s2;
        const device float* vm_ptr = StoreT::vm_base(b, kvh, int(dh), vm_s1, vm_s2);
        #define QSA_K27_STORE_CH(ch_, ov_val_, o_base_, rr_)                                       \
            do {                                                                                   \
                const int col_ = (ch_) * 16 + int(fn);                                             \
                const float4 ov_ = (ov_val_);                                                      \
                const metal::vec<bfloat, 4> w_out_ = metal::vec<bfloat, 4>(                        \
                    bfloat(ov_.x * (metal::max(vm_ptr[(size_t)(col_ + 0) * vm_s2], 1e-20f) * (rr_))), \
                    bfloat(ov_.y * (metal::max(vm_ptr[(size_t)(col_ + 1) * vm_s2], 1e-20f) * (rr_))), \
                    bfloat(ov_.z * (metal::max(vm_ptr[(size_t)(col_ + 2) * vm_s2], 1e-20f) * (rr_))), \
                    bfloat(ov_.w * (metal::max(vm_ptr[(size_t)(col_ + 3) * vm_s2], 1e-20f) * (rr_)))); \
                StoreT::store_out4(b, (o_base_) + (long)col_, w_out_);                             \
            } while (0)
        {
            const float rr = (sum_s0 > 0.0f) ? (1.0f / (127.0f * sum_s0)) : 0.0f;
            const long o_base = ((long)h0 * (long)qL + (long)t0) * D + (long)(int(dh) * DH_DIM_P);
            QSA_K27_STORE_CH(0, of0, o_base, rr);
            QSA_K27_STORE_CH(1, of2, o_base, rr);
            QSA_K27_STORE_CH(2, of4, o_base, rr);
            QSA_K27_STORE_CH(3, of6, o_base, rr);
            QSA_K27_STORE_CH(4, of8, o_base, rr);
            QSA_K27_STORE_CH(5, of10, o_base, rr);
            QSA_K27_STORE_CH(6, of12, o_base, rr);
            QSA_K27_STORE_CH(7, of14, o_base, rr);
        }
        if (has1) {
            const float rr = (sum_s1 > 0.0f) ? (1.0f / (127.0f * sum_s1)) : 0.0f;
            const long o_base = ((long)h0 * (long)qL + (long)t1) * D + (long)(int(dh) * DH_DIM_P);
            QSA_K27_STORE_CH(0, of1, o_base, rr);
            QSA_K27_STORE_CH(1, of3, o_base, rr);
            QSA_K27_STORE_CH(2, of5, o_base, rr);
            QSA_K27_STORE_CH(3, of7, o_base, rr);
            QSA_K27_STORE_CH(4, of9, o_base, rr);
            QSA_K27_STORE_CH(5, of11, o_base, rr);
            QSA_K27_STORE_CH(6, of13, o_base, rr);
            QSA_K27_STORE_CH(7, of15, o_base, rr);
        }
        #undef QSA_K27_STORE_CH
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_DENSE_CAUSAL_NAX_I8_PAIRED_CORE_QKH_HPP
