// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Prefill Mega-Down Core (`HcPrefillDownCore`) and hooks.
//
// Fused prefill Hyper-Connection Launch 1 (`HC_MODE == 15`, `MEGA_FAST=1`, `MEGA_1PASS=1`,
// `SPLIT_K_PART=1`, `SPLIT_K=4`, `S_PER_SK=1`, `PART_F16=1`, `MEGA_SWZ_SK=1`, `BM=32`, `NSG=8`,
// `MT_DOWN=1`, `HC=4`, `HIDDEN=2048`, `EPS_BITS=897988541`):
//   - Optional deferred `hcWrite` (`h_next = bf16(fma(prev_out, prev_inj, h_in))`)
//   - 1-pass scale-factored RMSNorm + `norm_w` + SplitMix64 + H=256 FWHT + INT8-B256F quant into SMEM
//   - Apple10 Metal 4.0 NAX `matmul2d(32, 256, 256)` against `down_q [256, 8192]` -> F32 acc * `inv_rms`
//   - Cooperative-tensor store to `down_part [4, M, 256]` f16 + `inv_rms [M, 4]` f32
//     + optional `inj_part [4, M, 4]` f32 (scaled by `inv_rms`).
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/hc.metal` (`HC_MODE == 15`,
// `tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_inj_f16` L133 and
// `tnx_hc15_norm_down_silu_quant_rf_prefill_split_inj_f16` L298; plus `no_inj` variant).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcPrefillDownLoader<WithWrite, WithInj>`)
//   - `Binding::store_t` (`HcPrefillDownStore<WithWrite, WithInj>`)
//
// Grid: `(ceilDiv(M, 32) * 4, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// Requires `qs_kernel.h`, `mpp.metal`, and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_HC_PREFILL_DOWN_CORE_QKH_HPP
#define QS_HC_PREFILL_DOWN_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN) || !defined(TNX_HC_EPS_BITS)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN,EPS_BITS} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4 && TNX_HC_HIDDEN == 2048 && TNX_HC_N_DOWN == 256, "HcPrefillDownCore serves HC=4, HIDDEN=2048, N_DOWN=256");

#include "hc/hc_fwht256.qkh.hpp"

namespace qs_hooks {

template <bool WithWrite, bool WithInj>
struct HcPrefillDownLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* downQPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_down_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadDownS4(QS_CONST_REF(Bindings) b, int g_cur, uint tid) {
        const device float* down_s = reinterpret_cast<const device float*>(b.qs__op_down_s);
        return *reinterpret_cast<const device float4*>(down_s + size_t(g_cur) * size_t(TNX_HC_N_DOWN) + size_t(tid) * 4u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadNormW(
        QS_CONST_REF(Bindings) b,
        size_t nw_off,
        size_t k_local,
        thread float4& nw0,
        thread float4& nw1
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const uint4 nwu = *reinterpret_cast<const device uint4*>(norm_w + nw_off + k_local);
        nw0 = float4(as_type<metal::vec<bfloat, 4>>(nwu.xy));
        nw1 = float4(as_type<metal::vec<bfloat, 4>>(nwu.zw));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadInjW(
        QS_CONST_REF(Bindings) b,
        size_t nw_off,
        size_t k_local,
        thread metal::vec<bfloat, 4>& iwa0,
        thread metal::vec<bfloat, 4>& iwa1,
        thread metal::vec<bfloat, 4>& iwa2,
        thread metal::vec<bfloat, 4>& iwa3,
        thread metal::vec<bfloat, 4>& iwb0,
        thread metal::vec<bfloat, 4>& iwb1,
        thread metal::vec<bfloat, 4>& iwb2,
        thread metal::vec<bfloat, 4>& iwb3
    ) {
        if constexpr (WithInj) {
            const device bfloat* inj_w = reinterpret_cast<const device bfloat*>(b.qs__op_inj_w);
            const device uint4* iw_ptr = reinterpret_cast<const device uint4*>(inj_w + (nw_off + k_local) * 4u);
            const uint4 iw00 = iw_ptr[0];
            const uint4 iw01 = iw_ptr[1];
            const uint4 iw10 = iw_ptr[2];
            const uint4 iw11 = iw_ptr[3];
            iwa0 = as_type<metal::vec<bfloat, 4>>(iw00.xy);
            iwa1 = as_type<metal::vec<bfloat, 4>>(iw00.zw);
            iwa2 = as_type<metal::vec<bfloat, 4>>(iw01.xy);
            iwa3 = as_type<metal::vec<bfloat, 4>>(iw01.zw);
            iwb0 = as_type<metal::vec<bfloat, 4>>(iw10.xy);
            iwb1 = as_type<metal::vec<bfloat, 4>>(iw10.zw);
            iwb2 = as_type<metal::vec<bfloat, 4>>(iw11.xy);
            iwb3 = as_type<metal::vec<bfloat, 4>>(iw11.zw);
        } else {
            iwa0 = metal::vec<bfloat, 4>(bfloat(0.0f)); iwa1 = iwa0; iwa2 = iwa0; iwa3 = iwa0;
            iwb0 = iwa0; iwb1 = iwa0; iwb2 = iwa0; iwb3 = iwa0;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPrevInj(QS_CONST_REF(Bindings) b, int m_idx, int s_idx) {
        if constexpr (WithWrite) {
            const device bfloat* prev_inj = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            return float(prev_inj[size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(s_idx)]);
        } else {
            return 0.0f;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadH1Pass(
        QS_CONST_REF(Bindings) b,
        int m_idx,
        size_t stream_off,
        size_t k_local,
        float pinj,
        thread float4& f0_out,
        thread float4& f1_out,
        thread uint4& hnext_u4_out
    ) {
        const device bfloat* h_in = reinterpret_cast<const device bfloat*>(b.qs__op_h_in);
        const uint4 hu = *reinterpret_cast<const device uint4*>(h_in + stream_off + k_local);
        if constexpr (WithWrite) {
            const device bfloat* prev_out = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out);
            const uint4 pu = *reinterpret_cast<const device uint4*>(prev_out + size_t(m_idx) * size_t(TNX_HC_HIDDEN) + k_local);
            const float4 p0 = float4(as_type<metal::vec<bfloat, 4>>(pu.xy));
            const float4 p1 = float4(as_type<metal::vec<bfloat, 4>>(pu.zw));
            const float4 h0 = float4(as_type<metal::vec<bfloat, 4>>(hu.xy));
            const float4 h1 = float4(as_type<metal::vec<bfloat, 4>>(hu.zw));
            const metal::vec<bfloat, 4> w0 = metal::vec<bfloat, 4>(metal::fma(p0, float4(pinj), h0));
            const metal::vec<bfloat, 4> w1 = metal::vec<bfloat, 4>(metal::fma(p1, float4(pinj), h1));
            hnext_u4_out = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
            f0_out = float4(w0);
            f1_out = float4(w1);
        } else {
            hnext_u4_out = hu;
            f0_out = float4(as_type<metal::vec<bfloat, 4>>(hu.xy));
            f1_out = float4(as_type<metal::vec<bfloat, 4>>(hu.zw));
        }
    }
#endif
};

template <bool WithWrite, bool WithInj>
struct HcPrefillDownStore {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_inv_rms[(size_t)ctx.row_idx * (size_t)TNX_HC_COUNT + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeHNext(
        QS_CONST_REF(Bindings) b,
        size_t stream_off,
        size_t k_local,
        uint4 hnext_u4
    ) {
        if constexpr (WithWrite) {
            device bfloat* h_next = reinterpret_cast<device bfloat*>(b.qs__op_h_next);
            *reinterpret_cast<device uint4*>(h_next + stream_off + k_local) = hnext_u4;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInvRms(
        QS_CONST_REF(Bindings) b,
        int m_idx,
        int s_idx,
        float ir
    ) {
        device float* inv_rms = reinterpret_cast<device float*>(b.qs__op_inv_rms);
        inv_rms[size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(s_idx)] = ir;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInjPart(
        QS_CONST_REF(Bindings) b,
        int sk_idx,
        int m_tot,
        int m_idx,
        int o,
        float val
    ) {
        if constexpr (WithInj) {
            device float* inj_part = reinterpret_cast<device float*>(b.qs__op_inj_part);
            inj_part[(size_t(sk_idx) * size_t(m_tot) + size_t(m_idx)) * size_t(TNX_HC_COUNT) + size_t(o)] = val;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device half* downPartPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device half*>(b.qs__op_down_part);
    }
#endif
};

struct HcPrefillDownNoWriteWithInjLoader { typedef HcPrefillDownLoader<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcPrefillDownWriteWithInjLoader   { typedef HcPrefillDownLoader<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcPrefillDownNoWriteNoInjLoader   { typedef HcPrefillDownLoader<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcPrefillDownNoWriteWithInjStore  { typedef HcPrefillDownStore<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcPrefillDownWriteWithInjStore    { typedef HcPrefillDownStore<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcPrefillDownNoWriteNoInjStore    { typedef HcPrefillDownStore<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc15_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc15_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without modifying src/;
// Metal 4.0 AIR lint rejects unintended outlines when mpp.metal's non-always_inline wrapper outlines).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_hc15_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}
#endif

struct HcPrefillDownCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // XQ_BYTES (32 * 272 = 8704) + (XS_FLOATS 32 + WS_FLOATS 256 + IR_FLOATS 32) * 4 (1280) = 9984 B
        return 9984u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float absmax_step(float t, float x) {
        return metal::max(t, metal::abs(x));
    }

    static QS_DEVICE QS_FORCEINLINE char quant_i8(float x, float inv) {
        return char(metal::clamp(metal::rint(x * inv), -127.0f, 127.0f));
    }

    static QS_DEVICE QS_FORCEINLINE int min_i32(int a, int b) {
        return metal::min(a, b);
    }

    static QS_DEVICE QS_FORCEINLINE float floor_scale(float a, float floor_s) {
        return metal::max(a, floor_s);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_legacy_write(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tg_x_in = QS_BLOCK_IDX_X();
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc15_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(Loader::kWithWrite == Store::kWithWrite, "HcPrefillDownCore loader/store kWithWrite mismatch");
        static_assert(Loader::kWithInj == Store::kWithInj, "HcPrefillDownCore loader/store kWithInj mismatch");

        constexpr int HC = TNX_HC_COUNT;         // 4
        constexpr int HIDDEN = TNX_HC_HIDDEN;    // 2048
        constexpr int K = HC * HIDDEN;           // 8192
        constexpr int BM = 32;
        constexpr int BN = TNX_HC_N_DOWN;        // 256
        constexpr int FB = 256;
        constexpr int NSG = 8;
        constexpr int NT = 32 * NSG;             // 256
        constexpr int SPLIT_K = 4;
        static_assert(HC == SPLIT_K, "HcPrefillDownCore assumes S_PER_SK == 1 (HC == SPLIT_K)");
        constexpr int NB_STREAM = HIDDEN / FB;   // 8
        constexpr int ROWS_SG = BM / NSG;        // 4
        constexpr int CAP = (BM * BN) / NT;      // 32
        constexpr int XQ_STRIDE = FB + 16;       // 272
        constexpr int XQ_BYTES = BM * XQ_STRIDE; // 8704
        static_assert(XQ_BYTES + (BM + BN + BM) * 4 == 9984, "HcPrefillDownCore smem_bytes must match exact layout sum");
        constexpr float FLOOR_S = 1e-20f;
        constexpr float INV_127 = 1.0f / 127.0f;

        const int M = int(params.qs__op_m_rows);
        const int tg_x = int(tg_x_in);
        const int sk_idx = tg_x % SPLIT_K;
        const int m0 = (tg_x / SPLIT_K) * BM;
        if (m0 >= M) return;
        const int m_live = min_i32(BM, M - m0);
        const int s_idx = sk_idx; // S_PER_SK == 1

        const uint tid = sgid * 32u + lane;
        const float eps = as_type<float>(uint(TNX_HC_EPS_BITS));
        const float inv_hidden = 1.0f / float(HIDDEN);
        const int sg_row0 = int(sgid) * ROWS_SG;
        const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);

        threadgroup int8_t* xq_t = reinterpret_cast<threadgroup int8_t*>(smem_raw);
        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem_raw + XQ_BYTES);
        threadgroup float* ws_t = xs_t + BM;
        threadgroup float* ir_t = ws_t + BN;

        using a_tensor = tensor<threadgroup int8_t, extents<int, FB, BM>, tensor_inline>;
        using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        w_tensor tW(
            const_cast<device int8_t*>(Loader::downQPtr(b)),
            dextents<int32_t, 2>(K, BN),
            array<int32_t, 2>({1, K}));

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        auto b0 = tW.template slice<FB, BN>(0, 0);
        auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), int32_t>();

        bool hover = false;
        const ulong hm = qs_hc15_held_mask<CAP>(cT, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        float acc[CAP];
        #pragma clang loop unroll(full)
        for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = 0.0f;

        // Keep exact v1/3106a52 body for L133 (`hc_prefill_write_down_split_inj_f16`),
        // where scalarizing regressed M=17,724 on M5 Ultra (tracked in davidtai/turbonax#187).
        float ssq[ROWS_SG];
        float pinj[ROWS_SG];
        float inj_s[ROWS_SG][HC];
        #pragma clang loop unroll(full)
        for (int r = 0; r < ROWS_SG; ++r) {
            ssq[r] = 0.0f;
            pinj[r] = 0.0f;
            if (sg_row0 + r < m_live) pinj[r] = Loader::loadPrevInj(b, m0 + sg_row0 + r, s_idx);
            #pragma clang loop unroll(full)
            for (int o = 0; o < HC; ++o) inj_s[r][o] = 0.0f;
        }

        for (int blk = 0; blk < NB_STREAM; ++blk) {
            const int g = s_idx * NB_STREAM + blk;
            if (blk > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const size_t k_local = size_t(blk) * 256u + size_t(lane) * 8u;
            float4 nw0, nw1;
            Loader::loadNormW(b, nw_off, k_local, nw0, nw1);
            const uint smask = tnx_sign_mask8(nw_off + k_local);

            metal::vec<bfloat, 4> iwa0, iwa1, iwa2, iwa3, iwb0, iwb1, iwb2, iwb3;
            Loader::loadInjW(b, nw_off, k_local, iwa0, iwa1, iwa2, iwa3, iwb0, iwb1, iwb2, iwb3);

            if (tid < 64u) {
                *reinterpret_cast<threadgroup float4*>(ws_t + tid * 4u) = Loader::loadDownS4(b, g, tid);
            }

            const float4 iwa[4] = { float4(iwa0), float4(iwa1), float4(iwa2), float4(iwa3) };
            const float4 iwb[4] = { float4(iwb0), float4(iwb1), float4(iwb2), float4(iwb3) };
            #pragma clang loop unroll(full)
            for (int r = 0; r < ROWS_SG; ++r) {
                const int row = sg_row0 + r;
                if (row < m_live) {
                    const int m_idx = m0 + row;
                    const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
                    float4 f0_w, f1_w;
                    uint4 hnext_u4;
                    Loader::loadH1Pass(b, m_idx, stream_off, k_local, pinj[r], f0_w, f1_w, hnext_u4);
                    Store::storeHNext(b, stream_off, k_local, hnext_u4);
                    ssq[r] += metal::dot(f0_w, f0_w) + metal::dot(f1_w, f1_w);
                    const float4 v0_n = f0_w * nw0;
                    const float4 v1_n = f1_w * nw1;
                    float rot_v[8];
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) {
                        rot_v[i] = (((smask >> uint(i)) & 1u) != 0u) ? -v0_n[i] : v0_n[i];
                        rot_v[4 + i] = (((smask >> uint(4 + i)) & 1u) != 0u) ? -v1_n[i] : v1_n[i];
                    }
                    if constexpr (Loader::kWithInj) {
                        float4 ia = float4(inj_s[r][0], inj_s[r][1], inj_s[r][2], inj_s[r][3]);
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 4; ++i) {
                            ia = metal::fma(float4(v0_n[i]), iwa[i], ia);
                            ia = metal::fma(float4(v1_n[i]), iwb[i], ia);
                        }
                        inj_s[r][0] = ia[0];
                        inj_s[r][1] = ia[1];
                        inj_s[r][2] = ia[2];
                        inj_s[r][3] = ia[3];
                    }
                    qs_hooks::tnx_hc_fwht256_scaled(rot_v, lane);
                    float t = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) t = absmax_step(t, rot_v[i]);
                    const float a = metal::simd_max(t);
                    const float sv = floor_scale(a * INV_127, FLOOR_S);
                    const float inv = metal::fast::divide(1.0f, sv);
                    char4 q0, q1;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) {
                        q0[i] = quant_i8(rot_v[i], inv);
                        q1[i] = quant_i8(rot_v[4 + i], inv);
                    }
                    *reinterpret_cast<threadgroup uint2*>(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =
                        uint2(as_type<uint>(q0), as_type<uint>(q1));
                    if (lane == 0u) xs_t[row] = sv;
                } else {
                    *reinterpret_cast<threadgroup uint2*>(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =
                        uint2(0u, 0u);
                    if (lane == 0u) xs_t[row] = 1.0f;
                }
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            a_tensor sA(xq_t, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
            auto sW = tW.template slice<FB, BN>(g * FB, 0);
            op_m.run(sA, sW, cT);

            if (all_held) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                    acc[i_] = metal::fma(float(cT[i_]), xs_t[r_c] * ws_t[n_c], acc[i_]);
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                    acc[i_] = metal::fma(float(cT[i_]), xs_t[r_c] * ws_t[n_c], acc[i_]);
                }
            }
        }

        float ir_reg[ROWS_SG];
        #pragma clang loop unroll(full)
        for (int r = 0; r < ROWS_SG; ++r) {
            const int row = sg_row0 + r;
            if (row < m_live) {
                const float total_sq = metal::simd_sum(ssq[r]);
                const float ir = metal::rsqrt(total_sq * inv_hidden + eps);
                ir_reg[r] = ir;
                if (lane == 0u) {
                    Store::storeInvRms(b, m0 + row, s_idx, ir);
                    ir_t[row] = ir;
                }
            } else {
                ir_reg[r] = 0.0f;
                if (lane == 0u && row < BM) ir_t[row] = 0.0f;
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (all_held) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                (void)n_c;
                acc[i_] *= ir_t[r_c];
            }
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                (void)n_c;
                acc[i_] *= ir_t[r_c];
            }
        }

        if constexpr (Loader::kWithInj) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < ROWS_SG; ++r) {
                const int row = sg_row0 + r;
                if (row < m_live) {
                    #pragma clang loop unroll(full)
                    for (int o = 0; o < HC; ++o) {
                        const float ss = metal::simd_sum(inj_s[r][o]) * ir_reg[r];
                        if (lane == 0u) Store::storeInjPart(b, sk_idx, M, m0 + row, o, ss);
                    }
                }
            }
        }

        if (hover) {
            #pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
        }

        device half* down_part = Store::downPartPtr(b);
        auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), half>();
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP; ++i_) dT[i_] = half(acc[i_]);
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, i_) dT[i_] = half(acc[i_]);
        }
        if (m_live == BM) {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(
                down_part + (size_t(sk_idx) * size_t(M) + size_t(m0)) * 256u,
                dextents<int32_t, 2>(256, BM),
                array<int32_t, 2>({1, 256}));
            dT.store(tC);
        } else {
            if (all_held) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                    if (r_c < m_live) {
                        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = half(acc[i_]);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                    if (r_c < m_live) {
                        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = half(acc[i_]);
                    }
                }
            }
        }
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kWithWrite) {
            run_legacy_write<Binding>(b, params, smem_raw, qs_tgid3, qs_lane, qs_sgi);
            return;
        }
        const qs_u32 tg_x_in = QS_BLOCK_IDX_X();
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        using namespace mpp::tensor_ops;
        typedef typename qs_hc15_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(Loader::kWithWrite == Store::kWithWrite, "HcPrefillDownCore loader/store kWithWrite mismatch");
        static_assert(Loader::kWithInj == Store::kWithInj, "HcPrefillDownCore loader/store kWithInj mismatch");

        constexpr int HC = TNX_HC_COUNT;         // 4
        constexpr int HIDDEN = TNX_HC_HIDDEN;    // 2048
        constexpr int K = HC * HIDDEN;           // 8192
        constexpr int BM = 32;
        constexpr int BN = TNX_HC_N_DOWN;        // 256
        constexpr int FB = 256;
        constexpr int NSG = 8;
        constexpr int NT = 32 * NSG;             // 256
        constexpr int SPLIT_K = 4;
        static_assert(HC == SPLIT_K, "HcPrefillDownCore assumes S_PER_SK == 1 (HC == SPLIT_K)");
        constexpr int NB_STREAM = HIDDEN / FB;   // 8
        constexpr int ROWS_SG = BM / NSG;        // 4
        constexpr int CAP = (BM * BN) / NT;      // 32
        constexpr int XQ_STRIDE = FB + 16;       // 272
        constexpr int XQ_BYTES = BM * XQ_STRIDE; // 8704
        static_assert(XQ_BYTES + (BM + BN + BM) * 4 == 9984, "HcPrefillDownCore smem_bytes must match exact layout sum");
        constexpr float FLOOR_S = 1e-20f;
        constexpr float INV_127 = 1.0f / 127.0f;

        const int M = int(params.qs__op_m_rows);
        static_assert(SPLIT_K == 4, "HcPrefillDownCore shift decomposition requires SPLIT_K == 4");
        const int sk_idx = int(tg_x_in & 3u);
        const int m0 = int(tg_x_in >> 2u) * BM;
        if (m0 >= M) return;
        const int m_live = min_i32(BM, M - m0);
        const int s_idx = sk_idx; // S_PER_SK == 1

        const uint tid = sgid * 32u + lane;
        const float eps = as_type<float>(uint(TNX_HC_EPS_BITS));
        const float inv_hidden = 1.0f / float(HIDDEN);
        const int sg_row0 = int(sgid) * ROWS_SG;
        const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);

        threadgroup int8_t* xq_t = reinterpret_cast<threadgroup int8_t*>(smem_raw);
        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem_raw + XQ_BYTES);
        threadgroup float* ws_t = xs_t + BM;
        threadgroup float* ir_t = ws_t + BN;

        using a_tensor = tensor<threadgroup int8_t, extents<int, FB, BM>, tensor_inline>;
        using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        w_tensor tW(
            const_cast<device int8_t*>(Loader::downQPtr(b)),
            dextents<int32_t, 2>(K, BN),
            array<int32_t, 2>({1, K}));

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        auto b0 = tW.template slice<FB, BN>(0, 0);
        auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), int32_t>();

        bool hover = false;
        const ulong hm = qs_hc15_held_mask<CAP>(cT, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        float acc[CAP];
        #pragma clang loop unroll(full)
        for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = 0.0f;

        // Per-row state of this simdgroup's ROWS_SG == 4 rows, kept in named SSA registers.
        static_assert(ROWS_SG == 4, "HcPrefillDownCore scalarized row state requires ROWS_SG == 4");
        float ssq0 = 0.0f, ssq1 = 0.0f, ssq2 = 0.0f, ssq3 = 0.0f;
        float pinj0 = 0.0f, pinj1 = 0.0f, pinj2 = 0.0f, pinj3 = 0.0f;
        float4 inj_s0 = float4(0.0f);
        float4 inj_s1 = float4(0.0f);
        float4 inj_s2 = float4(0.0f);
        float4 inj_s3 = float4(0.0f);

        for (int blk = 0; blk < NB_STREAM; ++blk) {
            const int g = s_idx * NB_STREAM + blk;
            if (blk > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const size_t k_local = size_t(blk) * 256u + size_t(lane) * 8u;
            float4 nw0, nw1;
            Loader::loadNormW(b, nw_off, k_local, nw0, nw1);
            const uint smask = tnx_sign_mask8(nw_off + k_local);

            metal::vec<bfloat, 4> iwa0, iwa1, iwa2, iwa3, iwb0, iwb1, iwb2, iwb3;
            Loader::loadInjW(b, nw_off, k_local, iwa0, iwa1, iwa2, iwa3, iwb0, iwb1, iwb2, iwb3);

            if (tid < 64u) {
                *reinterpret_cast<threadgroup float4*>(ws_t + tid * 4u) = Loader::loadDownS4(b, g, tid);
            }

            const float4 iwa_f0 = float4(iwa0);
            const float4 iwa_f1 = float4(iwa1);
            const float4 iwa_f2 = float4(iwa2);
            const float4 iwa_f3 = float4(iwa3);
            const float4 iwb_f0 = float4(iwb0);
            const float4 iwb_f1 = float4(iwb1);
            const float4 iwb_f2 = float4(iwb2);
            const float4 iwb_f3 = float4(iwb3);
            #define TNX_HC15_ROW(r_, ssq_r_, pinj_r_, inj_r_)                                       \
              do {                                                                                  \
                const int row_ = sg_row0 + (r_);                                                    \
                if (row_ < m_live) {                                                                \
                    const int m_idx_ = m0 + row_;                                                   \
                    const size_t stream_off_ = (size_t(m_idx_) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN); \
                    float4 f0_w_, f1_w_;                                                            \
                    uint4 hnext_u4_;                                                                \
                    Loader::loadH1Pass(b, m_idx_, stream_off_, k_local, (pinj_r_), f0_w_, f1_w_, hnext_u4_); \
                    Store::storeHNext(b, stream_off_, k_local, hnext_u4_);                          \
                    (ssq_r_) += metal::dot(f0_w_, f0_w_) + metal::dot(f1_w_, f1_w_);                \
                    const float4 v0_n_ = f0_w_ * nw0;                                               \
                    const float4 v1_n_ = f1_w_ * nw1;                                               \
                    float rv0_ = ((smask & 1u) != 0u) ? -v0_n_[0] : v0_n_[0];                       \
                    float rv1_ = (((smask >> 1u) & 1u) != 0u) ? -v0_n_[1] : v0_n_[1];               \
                    float rv2_ = (((smask >> 2u) & 1u) != 0u) ? -v0_n_[2] : v0_n_[2];               \
                    float rv3_ = (((smask >> 3u) & 1u) != 0u) ? -v0_n_[3] : v0_n_[3];               \
                    float rv4_ = (((smask >> 4u) & 1u) != 0u) ? -v1_n_[0] : v1_n_[0];               \
                    float rv5_ = (((smask >> 5u) & 1u) != 0u) ? -v1_n_[1] : v1_n_[1];               \
                    float rv6_ = (((smask >> 6u) & 1u) != 0u) ? -v1_n_[2] : v1_n_[2];               \
                    float rv7_ = (((smask >> 7u) & 1u) != 0u) ? -v1_n_[3] : v1_n_[3];               \
                    if constexpr (Loader::kWithInj) {                                               \
                        float4 ia_ = (inj_r_);                                                      \
                        ia_ = metal::fma(float4(v0_n_[0]), iwa_f0, ia_);                            \
                        ia_ = metal::fma(float4(v1_n_[0]), iwb_f0, ia_);                            \
                        ia_ = metal::fma(float4(v0_n_[1]), iwa_f1, ia_);                            \
                        ia_ = metal::fma(float4(v1_n_[1]), iwb_f1, ia_);                            \
                        ia_ = metal::fma(float4(v0_n_[2]), iwa_f2, ia_);                            \
                        ia_ = metal::fma(float4(v1_n_[2]), iwb_f2, ia_);                            \
                        ia_ = metal::fma(float4(v0_n_[3]), iwa_f3, ia_);                            \
                        ia_ = metal::fma(float4(v1_n_[3]), iwb_f3, ia_);                            \
                        (inj_r_) = ia_;                                                             \
                    }                                                                               \
                    qs_hooks::tnx_hc_fwht256_scaled(rv0_, rv1_, rv2_, rv3_, rv4_, rv5_, rv6_, rv7_, lane); \
                    float t_ = 0.0f;                                                                \
                    t_ = absmax_step(t_, rv0_);                                                     \
                    t_ = absmax_step(t_, rv1_);                                                     \
                    t_ = absmax_step(t_, rv2_);                                                     \
                    t_ = absmax_step(t_, rv3_);                                                     \
                    t_ = absmax_step(t_, rv4_);                                                     \
                    t_ = absmax_step(t_, rv5_);                                                     \
                    t_ = absmax_step(t_, rv6_);                                                     \
                    t_ = absmax_step(t_, rv7_);                                                     \
                    const float a_ = metal::simd_max(t_);                                           \
                    const float sv_ = floor_scale(a_ * INV_127, FLOOR_S);                           \
                    const float inv_ = metal::fast::divide(1.0f, sv_);                              \
                    const char4 q0_ = char4(                                                        \
                        quant_i8(rv0_, inv_), quant_i8(rv1_, inv_),                                 \
                        quant_i8(rv2_, inv_), quant_i8(rv3_, inv_));                                \
                    const char4 q1_ = char4(                                                        \
                        quant_i8(rv4_, inv_), quant_i8(rv5_, inv_),                                 \
                        quant_i8(rv6_, inv_), quant_i8(rv7_, inv_));                                \
                    *reinterpret_cast<threadgroup uint2*>(xq_t + uint(row_) * uint(XQ_STRIDE) + lane * 8u) = \
                        uint2(as_type<uint>(q0_), as_type<uint>(q1_));                              \
                    if (lane == 0u) xs_t[row_] = sv_;                                               \
                } else {                                                                            \
                    *reinterpret_cast<threadgroup uint2*>(xq_t + uint(row_) * uint(XQ_STRIDE) + lane * 8u) = \
                        uint2(0u, 0u);                                                              \
                    if (lane == 0u) xs_t[row_] = 1.0f;                                              \
                }                                                                                   \
              } while (0)
            TNX_HC15_ROW(0, ssq0, pinj0, inj_s0);
            TNX_HC15_ROW(1, ssq1, pinj1, inj_s1);
            TNX_HC15_ROW(2, ssq2, pinj2, inj_s2);
            TNX_HC15_ROW(3, ssq3, pinj3, inj_s3);
            #undef TNX_HC15_ROW

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            a_tensor sA(xq_t, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
            auto sW = tW.template slice<FB, BN>(g * FB, 0);
            op_m.run(sA, sW, cT);

            if (all_held) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                    acc[i_] = metal::fma(float(cT[i_]), xs_t[r_c] * ws_t[n_c], acc[i_]);
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                    acc[i_] = metal::fma(float(cT[i_]), xs_t[r_c] * ws_t[n_c], acc[i_]);
                }
            }
        }

        // Compute inv_rms once per row, store inv_rms + ir_t, and scale acc & inj_part by inv_rms.
        float ir0 = 0.0f, ir1 = 0.0f, ir2 = 0.0f, ir3 = 0.0f;
        #define TNX_HC15_INV_RMS(r_, ssq_r_, ir_r_)                                                 \
          do {                                                                                      \
            const int row_ = sg_row0 + (r_);                                                        \
            if (row_ < m_live) {                                                                    \
                const float total_sq_ = metal::simd_sum(ssq_r_);                                    \
                const float ir_ = metal::rsqrt(total_sq_ * inv_hidden + eps);                       \
                (ir_r_) = ir_;                                                                      \
                if (lane == 0u) {                                                                   \
                    Store::storeInvRms(b, m0 + row_, s_idx, ir_);                                   \
                    ir_t[row_] = ir_;                                                               \
                }                                                                                   \
            } else {                                                                                \
                (ir_r_) = 0.0f;                                                                     \
                if (lane == 0u && row_ < BM) ir_t[row_] = 0.0f;                                     \
            }                                                                                       \
          } while (0)
        TNX_HC15_INV_RMS(0, ssq0, ir0);
        TNX_HC15_INV_RMS(1, ssq1, ir1);
        TNX_HC15_INV_RMS(2, ssq2, ir2);
        TNX_HC15_INV_RMS(3, ssq3, ir3);
        #undef TNX_HC15_INV_RMS

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (all_held) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                (void)n_c;
                acc[i_] *= ir_t[r_c];
            }
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                (void)n_c;
                acc[i_] *= ir_t[r_c];
            }
        }

        if constexpr (Loader::kWithInj) {
            #define TNX_HC15_STORE_INJ(r_, inj_r_, ir_r_)                                           \
              do {                                                                                  \
                const int row_ = sg_row0 + (r_);                                                    \
                if (row_ < m_live) {                                                                \
                    const float ss0_ = metal::simd_sum((inj_r_)[0]) * (ir_r_);                      \
                    const float ss1_ = metal::simd_sum((inj_r_)[1]) * (ir_r_);                      \
                    const float ss2_ = metal::simd_sum((inj_r_)[2]) * (ir_r_);                      \
                    const float ss3_ = metal::simd_sum((inj_r_)[3]) * (ir_r_);                      \
                    if (lane == 0u) {                                                               \
                        Store::storeInjPart(b, sk_idx, M, m0 + row_, 0, ss0_);                      \
                        Store::storeInjPart(b, sk_idx, M, m0 + row_, 1, ss1_);                      \
                        Store::storeInjPart(b, sk_idx, M, m0 + row_, 2, ss2_);                      \
                        Store::storeInjPart(b, sk_idx, M, m0 + row_, 3, ss3_);                      \
                    }                                                                               \
                }                                                                                   \
              } while (0)
            TNX_HC15_STORE_INJ(0, inj_s0, ir0);
            TNX_HC15_STORE_INJ(1, inj_s1, ir1);
            TNX_HC15_STORE_INJ(2, inj_s2, ir2);
            TNX_HC15_STORE_INJ(3, inj_s3, ir3);
            #undef TNX_HC15_STORE_INJ
        }

        if (hover) {
            #pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
        }

        device half* down_part = Store::downPartPtr(b);
        auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), half>();
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP; ++i_) dT[i_] = half(acc[i_]);
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, i_) dT[i_] = half(acc[i_]);
        }
        if (m_live == BM) {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(
                down_part + (size_t(sk_idx) * size_t(M) + size_t(m0)) * 256u,
                dextents<int32_t, 2>(256, BM),
                array<int32_t, 2>({1, 256}));
            dT.store(tC);
        } else {
            if (all_held) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                    if (r_c < m_live) {
                        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = half(acc[i_]);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                    if (r_c < m_live) {
                        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = half(acc[i_]);
                    }
                }
            }
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_PREFILL_DOWN_CORE_QKH_HPP
