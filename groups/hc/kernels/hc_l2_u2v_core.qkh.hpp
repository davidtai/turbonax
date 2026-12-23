// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Decode L2 U2v Core (`HcL2U2vCore`) and hooks.
//
// Fused decode/small-batch Hyper-Connection Launch 2 (`HC_MODE == 17`, `HC_SUM_PARTIALS == 1`,
// `U2V_MODE == 3`, `UP_JHS == 1`, `NSG == 8`, `HC == 4`, `HIDDEN == 2048`):
//   - Pre-issues all 4 contiguous `uint4` weight loads (`up_q` in JHS `[HIDDEN, HC, 256]` layout)
//     + `up_s [HIDDEN, HC]` + `n4 [M, HC, HIDDEN]` BEFORE computing `act_tg`.
//   - Reduces `down_part [M, n_parts, 256]` f32 -> rounds to `bfloat` -> F32 SiLU (`fast::exp`)
//     -> SplitMix64 sign -> H=256 FWHT -> `act_tg [BM, 256]` bf16.
//   - Optional `inj_part [M, HC, inj_dim2]` f32 -> `inj [1, M, HC, 1]` bf16 (`2 / (1 + fast::exp(-bf16(tot)))`).
//   - 4-lane-per-output vectorized dot product (zero TG reduction; `simd_shuffle_xor ^1, ^2`)
//     -> F32 `sigmoid(a * up_sc) * n4` -> 4-stream `simd_shuffle_xor ^4, ^8` sum -> `mixed [1, M, HIDDEN]` bf16.
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/hc.metal` (`HC_MODE == 17`,
// `tnx_hc_silu_rot_up_mix2_u2v[_inj]`, `BM in 1..8`, `WITH_INJ in {0, 1}`): covers all 16
// recorded served rows (L15, L22, L32, L48, L57, L67, L69, L77, L138, L152, L186, L211, L212,
// L232, L233, L244; 46,775 calls).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcL2U2vLoader<Bm, WithInj>`): pre-loads `up_q`/`up_s`/`n4`, sums `down_part`, reads `inj_part`
//   - `Binding::store_t` (`HcL2U2vStore<Bm, WithInj>`): writes `mixed` and optional `inj`
//
// Grid: `(HIDDEN / (NSG * 2), M / BM, 1) = (128, M / BM, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_HC_L2_U2V_CORE_QKH_HPP
#define QS_HC_L2_U2V_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN)
#error "TNX_HC_{COUNT,HIDDEN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4 && TNX_HC_HIDDEN == 2048, "HcL2U2vCore serves HC == 4, HIDDEN == 2048");

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE void tnx_hc_l2_fwht256(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    uint lane
) {
    { float p = v0, q = v1; v0 = p + q; v1 = p - q; }
    { float p = v2, q = v3; v2 = p + q; v3 = p - q; }
    { float p = v4, q = v5; v4 = p + q; v5 = p - q; }
    { float p = v6, q = v7; v6 = p + q; v7 = p - q; }
    { float p = v0, q = v2; v0 = p + q; v2 = p - q; }
    { float p = v1, q = v3; v1 = p + q; v3 = p - q; }
    { float p = v4, q = v6; v4 = p + q; v6 = p - q; }
    { float p = v5, q = v7; v5 = p + q; v7 = p - q; }
    { float p = v0, q = v4; v0 = p + q; v4 = p - q; }
    { float p = v1, q = v5; v1 = p + q; v5 = p - q; }
    { float p = v2, q = v6; v2 = p + q; v6 = p - q; }
    { float p = v3, q = v7; v3 = p + q; v7 = p - q; }
    #define TNX_HC_L2_XOR(lb_)                                                          \
      do {                                                                              \
        const bool neg_ = ((lane & uint(lb_)) != 0u);                                   \
        const float o0_ = metal::simd_shuffle_xor(v0, ushort(lb_)); v0 = neg_ ? (o0_ - v0) : (v0 + o0_); \
        const float o1_ = metal::simd_shuffle_xor(v1, ushort(lb_)); v1 = neg_ ? (o1_ - v1) : (v1 + o1_); \
        const float o2_ = metal::simd_shuffle_xor(v2, ushort(lb_)); v2 = neg_ ? (o2_ - v2) : (v2 + o2_); \
        const float o3_ = metal::simd_shuffle_xor(v3, ushort(lb_)); v3 = neg_ ? (o3_ - v3) : (v3 + o3_); \
        const float o4_ = metal::simd_shuffle_xor(v4, ushort(lb_)); v4 = neg_ ? (o4_ - v4) : (v4 + o4_); \
        const float o5_ = metal::simd_shuffle_xor(v5, ushort(lb_)); v5 = neg_ ? (o5_ - v5) : (v5 + o5_); \
        const float o6_ = metal::simd_shuffle_xor(v6, ushort(lb_)); v6 = neg_ ? (o6_ - v6) : (v6 + o6_); \
        const float o7_ = metal::simd_shuffle_xor(v7, ushort(lb_)); v7 = neg_ ? (o7_ - v7) : (v7 + o7_); \
      } while (0)
    TNX_HC_L2_XOR(1);
    TNX_HC_L2_XOR(2);
    TNX_HC_L2_XOR(4);
    TNX_HC_L2_XOR(8);
    TNX_HC_L2_XOR(16);
    #undef TNX_HC_L2_XOR
    const float inv_s256 = as_type<float>(0x3D800000u);
    v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
    v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;
}
#endif

template <int Bm, bool WithInj>
struct HcL2U2vLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_down_part[(size_t)ctx.row_idx * 256u + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadUpWeights(
        QS_CONST_REF(Bindings) b,
        size_t wrow,
        uint part,
        thread uint4& wv0,
        thread uint4& wv1,
        thread uint4& wv2,
        thread uint4& wv3,
        thread float& up_sc
    ) {
        const device int8_t* up_q = reinterpret_cast<const device int8_t*>(b.qs__op_up_q);
        const device float* up_s = reinterpret_cast<const device float*>(b.qs__op_up_s);
        const device uint4* wq4 = reinterpret_cast<const device uint4*>(up_q + wrow * 256u) + part * 4u;
        wv0 = wq4[0];
        wv1 = wq4[1];
        wv2 = wq4[2];
        wv3 = wq4[3];
        up_sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadN4Elem(
        QS_CONST_REF(Bindings) b,
        int m_row,
        uint h,
        uint j,
        uint part
    ) {
        if (part != 0u) return 0.0f;
        const device bfloat* n4 = reinterpret_cast<const device bfloat*>(b.qs__op_n4);
        return float(n4[(size_t(m_row) * 4u + size_t(h)) * size_t(TNX_HC_HIDDEN) + size_t(j)]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void sumDownPartRow(
        QS_CONST_REF(Bindings) b,
        int m_row,
        int n_parts,
        uint lane,
        thread float4& dp0,
        thread float4& dp1
    ) {
        const device float* down_part = reinterpret_cast<const device float*>(b.qs__op_down_part);
        dp0 = float4(0.0f);
        dp1 = float4(0.0f);
        for (int s_i = 0; s_i < n_parts; ++s_i) {
            const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
            dp0 += *reinterpret_cast<const device float4*>(down_part + dp_off);
            dp1 += *reinterpret_cast<const device float4*>(down_part + dp_off + 4u);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadInjPartElem(
        QS_CONST_REF(Bindings) b,
        size_t idx
    ) {
        if constexpr (WithInj) {
            const device float* inj_part = reinterpret_cast<const device float*>(b.qs__op_inj_part);
            return inj_part[idx];
        } else {
            return 0.0f;
        }
    }
#endif
};

template <int Bm, bool WithInj>
struct HcL2U2vStore {
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_mixed[(size_t)ctx.row_idx * size_t(TNX_HC_HIDDEN) + (size_t)ctx.col_idx] = qs_f32_to_bf16(v);
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeMixed(
        QS_CONST_REF(Bindings) b,
        int m_row,
        uint j,
        bfloat val
    ) {
        device bfloat* mixed = reinterpret_cast<device bfloat*>(b.qs__op_mixed);
        mixed[size_t(m_row) * size_t(TNX_HC_HIDDEN) + size_t(j)] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(
        QS_CONST_REF(Bindings) b,
        int m_row,
        int o,
        bfloat val
    ) {
        if constexpr (WithInj) {
            device bfloat* inj = reinterpret_cast<device bfloat*>(b.qs__op_inj);
            inj[size_t(m_row) * 4u + size_t(o)] = val;
        }
    }
#endif
};

#define QS_DEFINE_HC_L2_U2V_HOOKS(BM_) \
    struct HcL2U2vBm##BM_##NoInjLoader   { typedef HcL2U2vLoader<BM_, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } }; \
    struct HcL2U2vBm##BM_##WithInjLoader { typedef HcL2U2vLoader<BM_, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } }; \
    struct HcL2U2vBm##BM_##NoInjStore    { typedef HcL2U2vStore<BM_,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } }; \
    struct HcL2U2vBm##BM_##WithInjStore  { typedef HcL2U2vStore<BM_,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

QS_DEFINE_HC_L2_U2V_HOOKS(1)
QS_DEFINE_HC_L2_U2V_HOOKS(2)
QS_DEFINE_HC_L2_U2V_HOOKS(3)
QS_DEFINE_HC_L2_U2V_HOOKS(4)
QS_DEFINE_HC_L2_U2V_HOOKS(5)
QS_DEFINE_HC_L2_U2V_HOOKS(6)
QS_DEFINE_HC_L2_U2V_HOOKS(7)
QS_DEFINE_HC_L2_U2V_HOOKS(8)
#undef QS_DEFINE_HC_L2_U2V_HOOKS

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_l2_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_l2_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcL2U2vCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_u32(Binding::in_t::Impl::kBm) * 256u * 2u; // act_tg[BM * 256] bf16
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tg_x = QS_BLOCK_IDX_X();
        const qs_u32 tg_y = QS_BLOCK_IDX_Y();
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_l2_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int BM = Loader::kBm;
        constexpr int NSG = 8;
        constexpr int HC = TNX_HC_COUNT; // 4

        const int m_base = int(tg_y) * BM;
        const uint part = lane & 3u;
        const uint h = (lane >> 2) & 3u;
        const uint cl = lane >> 4;
        const uint j = tg_x * uint(NSG * 2) + sgid * 2u + cl;
        const size_t wrow = size_t(j) * 4u + size_t(h);

        threadgroup bfloat* act_tg = reinterpret_cast<threadgroup bfloat*>(smem_raw);

        // Pre-issue all 4 contiguous uint4 weight loads + up_s + n4 BEFORE act_tg computation.
        uint4 wv0, wv1, wv2, wv3;
        float up_sc;
        Loader::loadUpWeights(b, wrow, part, wv0, wv1, wv2, wv3, up_sc);

        // Pre-issue xnv[0..BM-1] before act_tg+barrier ONLY for BM<=4 (keeps live regs below AGX
        // occupancy cliff); for BM=5..8 load n4 on demand in the store epilogue after wv0..wv3 die.
        constexpr bool PRELOAD_XNV = (BM <= 4);
        float xnv0 = 0.0f, xnv1 = 0.0f, xnv2 = 0.0f, xnv3 = 0.0f;
        if constexpr (PRELOAD_XNV) {
            if constexpr (BM > 0) xnv0 = Loader::loadN4Elem(b, m_base + 0, h, j, part);
            if constexpr (BM > 1) xnv1 = Loader::loadN4Elem(b, m_base + 1, h, j, part);
            if constexpr (BM > 2) xnv2 = Loader::loadN4Elem(b, m_base + 2, h, j, part);
            if constexpr (BM > 3) xnv3 = Loader::loadN4Elem(b, m_base + 3, h, j, part);
        }

        // Reduce down_part -> bfloat -> F32 SiLU(fast::exp) -> SplitMix64 -> FWHT256 -> act_tg
        const int n_parts = int(params.qs__op_n_parts);
        for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
            const int m_row = m_base + m_i;
            float4 dp0, dp1;
            Loader::sumDownPartRow(b, m_row, n_parts, lane, dp0, dp1);
            const metal::vec<bfloat, 4> d0_v = metal::vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
            const metal::vec<bfloat, 4> d1_v = metal::vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
            const uint smask = tnx_sign_mask8(size_t(lane) * 8u);

            const float a0 = float(d0_v[0]), a1 = float(d0_v[1]), a2 = float(d0_v[2]), a3 = float(d0_v[3]);
            const float a4 = float(d1_v[0]), a5 = float(d1_v[1]), a6 = float(d1_v[2]), a7 = float(d1_v[3]);
            const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
            const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
            const float sw2 = a2 / (1.0f + metal::fast::exp(-a2));
            const float sw3 = a3 / (1.0f + metal::fast::exp(-a3));
            const float sw4 = a4 / (1.0f + metal::fast::exp(-a4));
            const float sw5 = a5 / (1.0f + metal::fast::exp(-a5));
            const float sw6 = a6 / (1.0f + metal::fast::exp(-a6));
            const float sw7 = a7 / (1.0f + metal::fast::exp(-a7));

            float v0 = ((smask & 1u) != 0u) ? -sw0 : sw0;
            float v1 = (((smask >> 1u) & 1u) != 0u) ? -sw1 : sw1;
            float v2 = (((smask >> 2u) & 1u) != 0u) ? -sw2 : sw2;
            float v3 = (((smask >> 3u) & 1u) != 0u) ? -sw3 : sw3;
            float v4 = (((smask >> 4u) & 1u) != 0u) ? -sw4 : sw4;
            float v5 = (((smask >> 5u) & 1u) != 0u) ? -sw5 : sw5;
            float v6 = (((smask >> 6u) & 1u) != 0u) ? -sw6 : sw6;
            float v7 = (((smask >> 7u) & 1u) != 0u) ? -sw7 : sw7;

            qs_hooks::tnx_hc_l2_fwht256(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            const metal::vec<bfloat, 4> ab0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
            const metal::vec<bfloat, 4> ab1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
            *reinterpret_cast<threadgroup uint4*>(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) =
                uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
        }

        if constexpr (Loader::kWithInj) {
            if (tg_x == 0u) {
                const int inj_dim2 = int(params.qs__op_inj_dim2);
                if (inj_dim2 == HC * 8) {
                    for (int idx = int(sgid); idx < BM * HC; idx += NSG) {
                        const int m_row = m_base + idx / HC;
                        const int o = idx % HC;
                        float p = 0.0f;
                        for (uint k = lane; k < uint(HC * 8); k += 32u) {
                            p += Loader::loadInjPartElem(b, (size_t(m_row) * size_t(HC) + size_t(o)) * size_t(HC * 8) + size_t(k));
                        }
                        const float tot = metal::simd_sum(p);
                        if (lane == 0u) {
                            const float raw_bf = float(bfloat(tot));
                            Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));
                        }
                    }
                } else {
                    const uint tid_inj = sgid * 32u + lane;
                    if (tid_inj < uint(BM * HC)) {
                        const int m_i = int(tid_inj) / HC;
                        const int o = int(tid_inj) % HC;
                        const int m_row = m_base + m_i;
                        float tot = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int s_idx = 0; s_idx < HC; ++s_idx) {
                            tot += Loader::loadInjPartElem(b, (size_t(m_row) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o));
                        }
                        const float raw_bf = float(bfloat(tot));
                        Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));
                    }
                }
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        #define TNX_HC_L2_DOT_ROW(r_, acc_r_)                                                           \
          if constexpr (BM > (r_)) {                                                                    \
            const threadgroup uint4* ap4_ = reinterpret_cast<const threadgroup uint4*>(act_tg + size_t(r_) * 256u + k0_); \
            const uint4 av0_ = ap4_[0];                                                                 \
            const uint4 av1_ = ap4_[1];                                                                 \
            (acc_r_) += metal::dot(w0_, float4(as_type<metal::vec<bfloat, 4>>(av0_.xy))) +              \
                        metal::dot(w1_, float4(as_type<metal::vec<bfloat, 4>>(av0_.zw))) +              \
                        metal::dot(w2_, float4(as_type<metal::vec<bfloat, 4>>(av1_.xy))) +              \
                        metal::dot(w3_, float4(as_type<metal::vec<bfloat, 4>>(av1_.zw)));               \
          }
        #define TNX_HC_L2_DOT(i_, wv_)                                                                  \
          do {                                                                                          \
            const uint k0_ = part * 64u + uint(i_) * 16u;                                               \
            const char4 c0_ = as_type<char4>((wv_).x);                                                  \
            const char4 c1_ = as_type<char4>((wv_).y);                                                  \
            const char4 c2_ = as_type<char4>((wv_).z);                                                  \
            const char4 c3_ = as_type<char4>((wv_).w);                                                  \
            const float4 w0_ = float4(float(c0_.x), float(c0_.y), float(c0_.z), float(c0_.w));          \
            const float4 w1_ = float4(float(c1_.x), float(c1_.y), float(c1_.z), float(c1_.w));          \
            const float4 w2_ = float4(float(c2_.x), float(c2_.y), float(c2_.z), float(c2_.w));          \
            const float4 w3_ = float4(float(c3_.x), float(c3_.y), float(c3_.z), float(c3_.w));          \
            TNX_HC_L2_DOT_ROW(0, acc0)                                                                  \
            TNX_HC_L2_DOT_ROW(1, acc1)                                                                  \
            TNX_HC_L2_DOT_ROW(2, acc2)                                                                  \
            TNX_HC_L2_DOT_ROW(3, acc3)                                                                  \
            TNX_HC_L2_DOT_ROW(4, acc4)                                                                  \
            TNX_HC_L2_DOT_ROW(5, acc5)                                                                  \
            TNX_HC_L2_DOT_ROW(6, acc6)                                                                  \
            TNX_HC_L2_DOT_ROW(7, acc7)                                                                  \
          } while (0)
        TNX_HC_L2_DOT(0, wv0);
        TNX_HC_L2_DOT(1, wv1);
        TNX_HC_L2_DOT(2, wv2);
        TNX_HC_L2_DOT(3, wv3);
        #undef TNX_HC_L2_DOT
        #undef TNX_HC_L2_DOT_ROW

        #define TNX_HC_L2_STORE_ROW(r_, acc_r_, xnv_r_)                                                 \
          if constexpr (BM > (r_)) {                                                                    \
            float a_ = (acc_r_);                                                                        \
            a_ += metal::simd_shuffle_xor(a_, ushort(1));                                               \
            a_ += metal::simd_shuffle_xor(a_, ushort(2));                                               \
            float mv_ = 0.0f;                                                                           \
            if (part == 0u) {                                                                           \
                const float sig_ = 1.0f / (1.0f + metal::fast::exp(-(a_ * up_sc)));                     \
                const float xv_ = PRELOAD_XNV ? (xnv_r_) : Loader::loadN4Elem(b, m_base + (r_), h, j, 0u); \
                mv_ = sig_ * xv_;                                                                       \
            }                                                                                           \
            mv_ += metal::simd_shuffle_xor(mv_, ushort(4));                                             \
            mv_ += metal::simd_shuffle_xor(mv_, ushort(8));                                             \
            if ((lane & 15u) == 0u) {                                                                   \
                Store::storeMixed(b, m_base + (r_), j, bfloat(mv_ * 0.25f));                            \
            }                                                                                           \
          }
        TNX_HC_L2_STORE_ROW(0, acc0, xnv0)
        TNX_HC_L2_STORE_ROW(1, acc1, xnv1)
        TNX_HC_L2_STORE_ROW(2, acc2, xnv2)
        TNX_HC_L2_STORE_ROW(3, acc3, xnv3)
        TNX_HC_L2_STORE_ROW(4, acc4, 0.0f)
        TNX_HC_L2_STORE_ROW(5, acc5, 0.0f)
        TNX_HC_L2_STORE_ROW(6, acc6, 0.0f)
        TNX_HC_L2_STORE_ROW(7, acc7, 0.0f)
        #undef TNX_HC_L2_STORE_ROW
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_L2_U2V_CORE_QKH_HPP
