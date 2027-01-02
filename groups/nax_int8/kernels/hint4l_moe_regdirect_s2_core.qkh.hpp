// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4.0 Zero-SMEM Register-Direct HINT4L-G16 MoE Stage-2 Sorted Core
// (`Hint4lMoeRegdirectS2Core`, `L278`).
//
// Keeps the untouched v1 kernel body from `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 37`,
// `hint4l_moe_regdirect_s2_sorted`, `K_IN=512, N_OUT=2048, TILE_BM_T=32, BN_SG_T=16, W_PREF_T=0,
// NSG_T=4, GRID_SWAP_T=1, BUCKET_MODE_T=0, T=bfloat16`) so its LLVM AIR and M5 Ultra speed match
// v1 by construction. Completing the zero-alloca KGDAG refactor is tracked in #189.
//
// Grid: `(max_tiles, N_OUT / 64, 1)` threadgroups (`GRID_SWAP_T=1`), Threadgroup: `(128, 1, 1)` (4 SGs/TG).
// 3 verbatim-v1 `[8 x float]` stack allocas (`acc[8]`, `acc0[8]`, `acc1[8]`), `.mlx_safe`.

#ifndef QS_HINT4L_MOE_REGDIRECT_S2_CORE_QKH_HPP
#define QS_HINT4L_MOE_REGDIRECT_S2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

#include "nax_int8/hint4l_lut_g16.qkh.hpp"
#include "nax_int8/hint4l_lut_g16_pair.qkh.hpp"
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"
#include "nax_int8/hint4v2_lut_s16d16.qkh.hpp"

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen"
#endif
#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen"
#endif

namespace qs_hooks {

struct Hint4lMoeRegdirectS2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsHint4v2 = false;
    QS_STATIC_CONSTEXPR qs_u32 kPlaneBits = 0u;
    typedef HintV2RegdirPlane<5u> Plane;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint WmWord;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device WmWord* w_dn_m_ptr(QS_CONST_REF(Bindings) b, size_t u32_off) {
        return reinterpret_cast<const device uint*>(b.qs__op_w_dn_m) + u32_off;
    }

    static QS_DEVICE QS_FORCEINLINE void decode_row_pair(
        WmWord m32, int s, uint lh, thread uint& b_lo, thread uint& b_hi
    ) {
        const uint mb = (m32 >> (8u * uint(s))) & 0xFFu;
        b_lo = ::qs_hooks::tnx_hint4l_g16_decode4_pair((mb & 0xFu) << 8, lh);
        b_hi = ::qs_hooks::tnx_hint4l_g16_decode4_pair((mb & 0xF0u) << 4, lh >> 16);
    }
#endif
};

/// HINT4v2 (16s x 16d, `hint4v2-g16-m8`) decoder slot for `Hint4lMoeRegdirectS2Core`.
struct Hint4v2S16D16MoeRegdirectS2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsHint4v2 = true;
    QS_STATIC_CONSTEXPR qs_u32 kPlaneBits = 0u;
    typedef HintV2RegdirPlane<5u> Plane;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint2 WmWord;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device WmWord* w_dn_m_ptr(QS_CONST_REF(Bindings) b, size_t u2_off) {
        return reinterpret_cast<const device uint2*>(b.qs__op_w_dn_m) + u2_off;
    }

    static QS_DEVICE QS_FORCEINLINE void decode_row_pair(
        WmWord m, int s, uint lh, thread uint& b_lo, thread uint& b_hi
    ) {
        const uint mw = (s < 2) ? m.x : m.y;
        const uint mb = (mw >> (16u * uint(s & 1))) & 0xFFFFu;
        b_lo = ::qs_hooks::tnx_hint4v2_s16d16_decode4((mb & 0xFFu) << 4u, lh);
        b_hi = ::qs_hooks::tnx_hint4v2_s16d16_decode4((mb >> 8u) << 4u, lh >> 16u);
    }
#endif
};

/// Width-parameterized `b256-plane` decoder slots (`Bits` in `{2, 3, 5, 6}`) for `Hint4lMoeRegdirectS2Core`.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define TNX_HINTV2_REGDIR_S2_METAL_METHODS                                                                  \
    typedef uint WmWord;                                                                                    \
    template <typename Bindings>                                                                            \
    static QS_DEVICE QS_FORCEINLINE const device uchar* w_dn_q_bytes_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device uchar*>(b.qs__op_w_dn_q) + o;                                  \
    }                                                                                                       \
    template <typename Bindings>                                                                            \
    static QS_DEVICE QS_FORCEINLINE const device uchar* w_dn_m_bytes_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device uchar*>(b.qs__op_w_dn_m) + o;                                  \
    }                                                                                                       \
    template <typename Bindings>                                                                            \
    static QS_DEVICE QS_FORCEINLINE const device WmWord* w_dn_m_ptr(QS_CONST_REF(Bindings) b, size_t o) {   \
        return reinterpret_cast<const device WmWord*>(b.qs__op_w_dn_m) + o;                                 \
    }                                                                                                       \
    static QS_DEVICE QS_FORCEINLINE void decode_row_pair(                                                   \
        WmWord /*m*/, int /*s*/, uint /*lh*/, thread uint& b_lo, thread uint& b_hi                          \
    ) {                                                                                                     \
        b_lo = 0u;                                                                                          \
        b_hi = 0u;                                                                                          \
    }
#else
#define TNX_HINTV2_REGDIR_S2_METAL_METHODS
#endif

#define TNX_DEF_HINTV2_REGDIR_S2_LOADER(NAME, BITS)                                                   \
struct NAME {                                                                                         \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                                                 \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                                                \
    QS_STATIC_CONSTEXPR bool kIsHint4v2 = false;                                                      \
    QS_STATIC_CONSTEXPR qs_u32 kPlaneBits = BITS;                                                     \
    typedef HintV2RegdirPlane<BITS> Plane;                                                            \
    template <typename CtxT>                                                                          \
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {                             \
        return ctx.qs__op_act_q[(size_t)ctx.col_idx];                                                 \
    }                                                                                                 \
    TNX_HINTV2_REGDIR_S2_METAL_METHODS                                                                \
};

TNX_DEF_HINTV2_REGDIR_S2_LOADER(Hint5v2S16D16MoeRegdirectS2Loader, 5u)
TNX_DEF_HINTV2_REGDIR_S2_LOADER(Hint6v2S16D16MoeRegdirectS2Loader, 6u)
TNX_DEF_HINTV2_REGDIR_S2_LOADER(Hint3v2S16D16MoeRegdirectS2Loader, 3u)
TNX_DEF_HINTV2_REGDIR_S2_LOADER(Hint2v2G8M5MoeRegdirectS2Loader, 2u)
#undef TNX_DEF_HINTV2_REGDIR_S2_LOADER
#undef TNX_HINTV2_REGDIR_S2_METAL_METHODS

struct Hint4lMoeRegdirectS2Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y2_sorted[(size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Verbatim v1 `src/hint4l/moe.metal` register-direct macros for `HINT4_MOE_MODE == 37` (tracked in #189).
#define TNX_L278_REGDIR_TRANSPOSE4(PW_, B3_, B0_, OUT_U4_)                                        \
  do {                                                                                            \
    const uint ex_lo_ = simd_shuffle_xor((B3_) ? (PW_).x : (PW_).y, ushort(8));                   \
    const uint ex_hi_ = simd_shuffle_xor((B3_) ? (PW_).z : (PW_).w, ushort(8));                   \
    const uint p01_lo_ = (B3_) ? ex_lo_ : (PW_).x;                                                \
    const uint p01_hi_ = (B3_) ? ex_hi_ : (PW_).z;                                                \
    const uint p23_lo_ = (B3_) ? (PW_).y : ex_lo_;                                                \
    const uint p23_hi_ = (B3_) ? (PW_).w : ex_hi_;                                                \
    const uint own01_ = (B0_) ? ((p01_lo_ >> 16) | (p01_hi_ & 0xFFFF0000u))                       \
                              : ((p01_lo_ & 0xFFFFu) | (p01_hi_ << 16));                          \
    const uint snd01_ = (B0_) ? ((p01_lo_ & 0xFFFFu) | (p01_hi_ << 16))                           \
                              : ((p01_lo_ >> 16) | (p01_hi_ & 0xFFFF0000u));                      \
    const uint rcv01_ = simd_shuffle_xor(snd01_, ushort(1));                                      \
    const uint own23_ = (B0_) ? ((p23_lo_ >> 16) | (p23_hi_ & 0xFFFF0000u))                       \
                              : ((p23_lo_ & 0xFFFFu) | (p23_hi_ << 16));                          \
    const uint snd23_ = (B0_) ? ((p23_lo_ & 0xFFFFu) | (p23_hi_ << 16))                           \
                              : ((p23_lo_ >> 16) | (p23_hi_ & 0xFFFF0000u));                      \
    const uint rcv23_ = simd_shuffle_xor(snd23_, ushort(1));                                      \
    (OUT_U4_) = uint4((B0_) ? rcv01_ : own01_, (B0_) ? own01_ : rcv01_,                           \
                      (B0_) ? rcv23_ : own23_, (B0_) ? own23_ : rcv23_);                          \
  } while (0)

#define TNX_L278_REGDIR_STORE4(CT_, OFF_, U32_)                                                   \
  do {                                                                                            \
    const char4 c4_ = as_type<char4>(U32_);                                                       \
    (CT_)[(OFF_) + 0] = c4_[0];                                                                   \
    (CT_)[(OFF_) + 1] = c4_[1];                                                                   \
    (CT_)[(OFF_) + 2] = c4_[2];                                                                   \
    (CT_)[(OFF_) + 3] = c4_[3];                                                                   \
  } while (0)

#define TNX_L278_REGDIR_DECODE_ROW_U32_S(LOADER_, BT_, R_, HI_OFF_, M_, S_, LH_)                  \
  do {                                                                                            \
    if constexpr (!LOADER_::kIsHint4v2) {                                                         \
      const uint mb_ = ((M_) >> (8u * uint(S_))) & 0xFFu;                                         \
      const uint m4_lo_ = (mb_ & 0xFu) << 8;                                                      \
      const uint m4_hi_ = (mb_ & 0xF0u) << 4;                                                     \
      const uint lh_ = (LH_);                                                                     \
      const uint b_lo_ = ::qs_hooks::tnx_hint4l_g16_decode4_pair(m4_lo_, lh_);                    \
      const uint b_hi_ = ::qs_hooks::tnx_hint4l_g16_decode4_pair(m4_hi_, lh_ >> 16);              \
      TNX_L278_REGDIR_STORE4(BT_, 0 + (R_) * 4, b_lo_);                                           \
      TNX_L278_REGDIR_STORE4(BT_, (HI_OFF_) + (R_) * 4, b_hi_);                                   \
    } else {                                                                                      \
      uint b_lo_, b_hi_;                                                                          \
      LOADER_::decode_row_pair((M_), (S_), (LH_), b_lo_, b_hi_);                                  \
      TNX_L278_REGDIR_STORE4(BT_, 0 + (R_) * 4, b_lo_);                                           \
      TNX_L278_REGDIR_STORE4(BT_, (HI_OFF_) + (R_) * 4, b_hi_);                                   \
    }                                                                                             \
  } while (0)
#endif

namespace qs_cores {

struct Hint4lMoeRegdirectS2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        using T = bfloat;
        typedef typename Binding::in_t LoaderT;
        typedef typename LoaderT::WmWord WmWord;

        constexpr int K_IN = TNX_SUPPORTED_INTER;  // 512
        constexpr int N_OUT = TNX_SUPPORTED_K_OUT; // 2048
        constexpr int TILE_BM_T = 32;
        constexpr int BN_SG_T = 16;
        constexpr int W_PREF_T = 0;
        constexpr int NSG_T = 4;
        constexpr int GRID_SWAP_T = 1;
        constexpr int BUCKET_MODE_T = 0;
        constexpr int BN_TG = NSG_T * BN_SG_T;
        constexpr int KG = K_IN / 256;
        constexpr size_t ROW_U4_STRIDE = size_t(K_IN / 32);
        constexpr size_t ROW_WM_U32_STRIDE = size_t(KG) * 2u;

        const device int8_t* ACT_Q = reinterpret_cast<const device int8_t*>(b.qs__op_act_q);
        const device uint8_t* W_DN_Q = reinterpret_cast<const device uint8_t*>(b.qs__op_w_dn_q);
        const device float* ACT_S = reinterpret_cast<const device float*>(b.qs__op_act_s);
        const device float* WS_DN = reinterpret_cast<const device float*>(b.qs__op_ws_dn);
        const device uint32_t* TILES = reinterpret_cast<const device uint32_t*>(b.qs__op_tiles);
        const device uint32_t* TILE_META = reinterpret_cast<const device uint32_t*>(b.qs__op_tile_meta);
        const device uint32_t* SORTED_PAIR = reinterpret_cast<const device uint32_t*>(b.qs__op_sorted_pair);
        const device bfloat* SCORES = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        device T* y2_out = reinterpret_cast<device T*>(b.qs__op_y2_sorted);

        const uint3 threadgroup_position_in_grid = qs_tgid3;
        const uint simdgroup_index_in_threadgroup = qs_sgi;
        const uint thread_index_in_simdgroup = qs_lane;

        // ── Verbatim v1 `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 37`, `BN_SG_T == 16`) body ──
        const uint sgid = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_blk = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
        const uint tile_idx = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
        const uint tile_off = (BUCKET_MODE_T == 2) ? TILE_META[2] : 0u;
        const uint tile_cnt = (BUCKET_MODE_T == 1) ? TILE_META[2] : ((BUCKET_MODE_T == 2) ? TILE_META[3] : TILE_META[1]);
        if (n_blk >= uint(N_OUT / BN_TG) || tile_idx >= tile_cnt) return;

        const size_t t_off = size_t(tile_off + tile_idx) * 4u;
        const uint ex = TILES[t_off + 0u];
        const uint p0 = TILES[t_off + 1u];
        const int cnt = int(TILES[t_off + 2u]);
        if (cnt <= 0) return;

        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const uint fn_idx = ((lane >> 2) & 2u) | (lane & 1u);
        const short fn = short(fn_idx * 4u);
        const bool b3 = ((lane >> 3) & 1u) != 0u;
        const bool b0 = (lane & 1u) != 0u;

        const int n_sg = int(n_blk) * BN_TG + int(sgid) * BN_SG_T;
        const size_t as_stride = size_t(int(p.qs__op_as_stride));
        const size_t ex_row_base = size_t(ex) * size_t(N_OUT);

        const size_t w_row0 = ex_row_base + size_t(n_sg + int(fm));
        constexpr bool kRegAcc = LoaderT::kIsHint4v2 || (LoaderT::kPlaneBits != 0u);
        const device uint4* w_u4_0 = nullptr;
        const device WmWord* wm_ptr = nullptr;
        const device uchar* w_q_row0 = nullptr;
        const device uchar* w_q_row1 = nullptr;
        const device uchar* w_m_row0 = nullptr;
        const device uchar* w_m_row1 = nullptr;
        if constexpr (LoaderT::kPlaneBits != 0u) {
            typedef typename LoaderT::Plane PlaneT;
            w_q_row0 = LoaderT::w_dn_q_bytes_ptr(b, w_row0 * size_t(KG) * size_t(PlaneT::kBlockBytes));
            w_q_row1 = w_q_row0 + 8ul * size_t(KG) * size_t(PlaneT::kBlockBytes);
            w_m_row0 = LoaderT::w_dn_m_bytes_ptr(b, w_row0 * size_t(KG) * size_t(PlaneT::kMsBlockBytes));
            w_m_row1 = w_m_row0 + 8ul * size_t(KG) * size_t(PlaneT::kMsBlockBytes);
        } else {
            w_u4_0 = (const device uint4*)(W_DN_Q + w_row0 * size_t(K_IN / 2)) + size_t(fn_idx);
            wm_ptr = LoaderT::w_dn_m_ptr(b, w_row0 * ROW_WM_U32_STRIDE);
        }
        (void)w_u4_0; (void)wm_ptr; (void)w_q_row0; (void)w_q_row1; (void)w_m_row0; (void)w_m_row1; (void)W_DN_Q;
        const size_t ws0_base = (ex_row_base + size_t(n_sg + int(fn))) * size_t(KG);

        constexpr auto desc_m = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_m, execution_simdgroup> op_m;
        matmul2d<desc_a, execution_simdgroup> op_a;
        auto ct_a = op_m.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto bT = op_m.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        if (TILE_BM_T == 16 || cnt <= 16) {
          auto cT = op_m.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(ct_a)>,
              metal::remove_addrspace_t<decltype(bT)>,
              int32_t>();

          const uint row0 = p0 + uint(metal::min(int(fm), cnt - 1));
          const uint row1 = p0 + uint(metal::min(int(fm) + 8, cnt - 1));
          const device int8_t* xa_base = ACT_Q + size_t(row0) * size_t(K_IN) + size_t(fn);
          const device int8_t* xb_base = ACT_Q + size_t(row1) * size_t(K_IN) + size_t(fn);

          float acc[8];
          float4 acc_lo = float4(0.0f);
          float4 acc_hi = float4(0.0f);
          (void)acc; (void)acc_lo; (void)acc_hi;
          uint a_lo0 = *(const device uint*)(xa_base);
          uint a_lo1 = *(const device uint*)(xb_base);
          uint a_hi0 = *(const device uint*)(xa_base + 16);
          uint a_hi1 = *(const device uint*)(xb_base + 16);

          WmWord m0 = WmWord(0u), m1 = WmWord(0u);
          uint4 pw0 = uint4(0u), pw1 = uint4(0u);
          if constexpr (W_PREF_T != 0) {
            m0 = wm_ptr[0];
            m1 = wm_ptr[8u * ROW_WM_U32_STRIDE];
            pw0 = w_u4_0[0];
            pw1 = w_u4_0[8u * ROW_U4_STRIDE];
          }

          for (int g = 0; g < KG; ++g) {
            if constexpr (LoaderT::kPlaneBits != 0u) {
              typedef typename LoaderT::Plane PlaneT;
              const typename PlaneT::MsBlock m0_g = PlaneT::load_ms_block(w_m_row0, g);
              const typename PlaneT::MsBlock m1_g = PlaneT::load_ms_block(w_m_row1, g);
              const device uchar* blk0 = w_q_row0 + size_t(g) * size_t(PlaneT::kBlockBytes);
              const device uchar* blk1 = w_q_row1 + size_t(g) * size_t(PlaneT::kBlockBytes);
              #pragma clang loop unroll(full)
              for (int h = 0; h < 2; ++h) {
                uint4 lo0, lo1;
                if constexpr (PlaneT::kUsesLoTranspose4) {
                  lo0 = ::qs_hooks::tnx_hint4l_regdir_transpose4(PlaneT::load_lo_u4(blk0, h, fn_idx), b3, b0);
                  lo1 = ::qs_hooks::tnx_hint4l_regdir_transpose4(PlaneT::load_lo_u4(blk1, h, fn_idx), b3, b0);
                } else {
                  lo0 = PlaneT::load_lo_half(blk0, h, b3, b0);
                  lo1 = PlaneT::load_lo_half(blk1, h, b3, b0);
                }
                const uint4 hi0 = PlaneT::load_hi_half(blk0, h, b3, b0);
                const uint4 hi1 = PlaneT::load_hi_half(blk1, h, b3, b0);

                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                  const int sl = g * 8 + h * 4 + s;
                  const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

                  TNX_L278_REGDIR_STORE4(ct_a, 0,  a_lo0);
                  TNX_L278_REGDIR_STORE4(ct_a, 4,  a_lo1);
                  TNX_L278_REGDIR_STORE4(ct_a, 8,  a_hi0);
                  TNX_L278_REGDIR_STORE4(ct_a, 12, a_hi1);

                  uint b0_lo, b0_hi, b1_lo, b1_hi;
                  PlaneT::decode_slice(lo0[s], hi0[s], PlaneT::sel_pair(m0_g, h, s, b3), fn, b0_lo, b0_hi);
                  PlaneT::decode_slice(lo1[s], hi1[s], PlaneT::sel_pair(m1_g, h, s, b3), fn, b1_lo, b1_hi);
                  TNX_L278_REGDIR_STORE4(bT, 0,  b0_lo);
                  TNX_L278_REGDIR_STORE4(bT, 8,  b0_hi);
                  TNX_L278_REGDIR_STORE4(bT, 4,  b1_lo);
                  TNX_L278_REGDIR_STORE4(bT, 12, b1_hi);

                  uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                  if (has_nxt) {
                    const int kn = (sl + 1) * 32;
                    n_lo0 = *(const device uint*)(xa_base + kn);
                    n_lo1 = *(const device uint*)(xb_base + kn);
                    n_hi0 = *(const device uint*)(xa_base + kn + 16);
                    n_hi1 = *(const device uint*)(xb_base + kn + 16);
                  }

                  if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
                  else                  op_a.run(ct_a, bT, cT);

                  if (has_nxt) {
                    a_lo0 = n_lo0;
                    a_lo1 = n_lo1;
                    a_hi0 = n_hi0;
                    a_hi1 = n_hi1;
                  }
                }
              }
            } else {
            uint4 m0_g = uint4(0u), m1_g = uint4(0u);
            if constexpr (W_PREF_T == 0 && LoaderT::kIsHint4v2) {
              m0_g = *reinterpret_cast<const device uint4*>(wm_ptr + size_t(g * 2));
              m1_g = *reinterpret_cast<const device uint4*>(wm_ptr + 8u * ROW_WM_U32_STRIDE + size_t(g * 2));
            }
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {
              const int gh = g * 2 + h;
              if constexpr (W_PREF_T == 0) {
                if constexpr (LoaderT::kIsHint4v2) {
                  m0 = (h == 0) ? m0_g.xy : m0_g.zw;
                  m1 = (h == 0) ? m1_g.xy : m1_g.zw;
                } else {
                  const size_t wm_gh = size_t(gh);
                  m0 = wm_ptr[wm_gh];
                  m1 = wm_ptr[8u * ROW_WM_U32_STRIDE + wm_gh];
                }
                const size_t kh_u4 = size_t(gh) * 4u;
                pw0 = w_u4_0[kh_u4];
                pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_u4];
              }

              uint4 ws0, ws1;
              TNX_L278_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
              TNX_L278_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

              WmWord m0_nxt = WmWord(0u), m1_nxt = WmWord(0u);
              if constexpr (W_PREF_T != 0) {
                if (gh + 1 < KG * 2) {
                  const size_t wm_nxt = size_t(gh + 1);
                  const size_t kh_nxt = size_t(gh + 1) * 4u;
                  m0_nxt = wm_ptr[wm_nxt];
                  m1_nxt = wm_ptr[8u * ROW_WM_U32_STRIDE + wm_nxt];
                  pw0 = w_u4_0[kh_nxt];
                  pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_nxt];
                }
              }

              #pragma clang loop unroll(full)
              for (int s = 0; s < 4; ++s) {
                const int sl = g * 8 + h * 4 + s;
                const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

                TNX_L278_REGDIR_STORE4(ct_a, 0,  a_lo0);
                TNX_L278_REGDIR_STORE4(ct_a, 4,  a_lo1);
                TNX_L278_REGDIR_STORE4(ct_a, 8,  a_hi0);
                TNX_L278_REGDIR_STORE4(ct_a, 12, a_hi1);

                TNX_L278_REGDIR_DECODE_ROW_U32_S(LoaderT, bT, 0, 8, m0, s, ws0[s]);
                TNX_L278_REGDIR_DECODE_ROW_U32_S(LoaderT, bT, 1, 8, m1, s, ws1[s]);

                uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                if (has_nxt) {
                  const int kn = (sl + 1) * 32;
                  n_lo0 = *(const device uint*)(xa_base + kn);
                  n_lo1 = *(const device uint*)(xb_base + kn);
                  n_hi0 = *(const device uint*)(xa_base + kn + 16);
                  n_hi1 = *(const device uint*)(xb_base + kn + 16);
                }

                if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
                else                  op_a.run(ct_a, bT, cT);

                if (has_nxt) {
                  a_lo0 = n_lo0;
                  a_lo1 = n_lo1;
                  a_hi0 = n_hi0;
                  a_hi1 = n_hi1;
                }
              }

              if constexpr (W_PREF_T != 0) {
                m0 = m0_nxt;
                m1 = m1_nxt;
              }
            }
            }

            const float as0 = ACT_S[size_t(g) * as_stride + size_t(row0)];
            const float as1 = ACT_S[size_t(g) * as_stride + size_t(row1)];
            if (g == 0) {
              #pragma clang loop unroll(full)
              for (short c = 0; c < 4; ++c) {
                const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
                if constexpr (kRegAcc) {
                  acc_lo[c] = float(cT[0 + c]) * (as0 * w0);
                  acc_hi[c] = float(cT[4 + c]) * (as1 * w0);
                } else {
                  acc[0 + c] = float(cT[0 + c]) * (as0 * w0);
                  acc[4 + c] = float(cT[4 + c]) * (as1 * w0);
                }
              }
            } else {
              #pragma clang loop unroll(full)
              for (short c = 0; c < 4; ++c) {
                const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
                if constexpr (kRegAcc) {
                  acc_lo[c] = metal::fma(float(cT[0 + c]), as0 * w0, acc_lo[c]);
                  acc_hi[c] = metal::fma(float(cT[4 + c]), as1 * w0, acc_hi[c]);
                } else {
                  acc[0 + c] = metal::fma(float(cT[0 + c]), as0 * w0, acc[0 + c]);
                  acc[4 + c] = metal::fma(float(cT[4 + c]), as1 * w0, acc[4 + c]);
                }
              }
            }
          }

          if (int(fm) < cnt) {
            const float sc0 = float(SCORES[SORTED_PAIR[row0]]);
            device T* y0 = y2_out + size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn));
            if constexpr (kRegAcc) {
              *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
                  T(acc_lo[0] * sc0), T(acc_lo[1] * sc0), T(acc_lo[2] * sc0), T(acc_lo[3] * sc0));
            } else {
              *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
                  T(acc[0] * sc0), T(acc[1] * sc0), T(acc[2] * sc0), T(acc[3] * sc0));
            }
          }
          if (int(fm) + 8 < cnt) {
            const float sc1 = float(SCORES[SORTED_PAIR[row1]]);
            device T* y1 = y2_out + size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn));
            if constexpr (kRegAcc) {
              *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
                  T(acc_hi[0] * sc1), T(acc_hi[1] * sc1), T(acc_hi[2] * sc1), T(acc_hi[3] * sc1));
            } else {
              *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
                  T(acc[4] * sc1), T(acc[5] * sc1), T(acc[6] * sc1), T(acc[7] * sc1));
            }
          }
        } else if constexpr (TILE_BM_T == 32) {
          auto cT0 = op_m.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(ct_a)>,
              metal::remove_addrspace_t<decltype(bT)>,
              int32_t>();
          auto cT1 = op_m.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(ct_a)>,
              metal::remove_addrspace_t<decltype(bT)>,
              int32_t>();

          const uint row0 = p0 + uint(fm);
          const uint row1 = p0 + uint(fm) + 8u;
          const uint row2 = p0 + uint(metal::min(16 + int(fm), cnt - 1));
          const uint row3 = p0 + uint(metal::min(24 + int(fm), cnt - 1));

          float acc0[8];
          float acc1[8];
          float4 acc0_lo = float4(0.0f), acc0_hi = float4(0.0f);
          float4 acc1_lo = float4(0.0f), acc1_hi = float4(0.0f);
          (void)acc0; (void)acc1; (void)acc0_lo; (void)acc0_hi; (void)acc1_lo; (void)acc1_hi;
          const device int8_t* x0_0 = ACT_Q + size_t(row0) * size_t(K_IN) + size_t(fn);
          const device int8_t* x1_0 = ACT_Q + size_t(row1) * size_t(K_IN) + size_t(fn);
          const device int8_t* x2_0 = nullptr;
          const device int8_t* x3_0 = nullptr;
          if constexpr (kRegAcc) {
            x2_0 = ACT_Q + size_t(row2) * size_t(K_IN) + size_t(fn);
            x3_0 = ACT_Q + size_t(row3) * size_t(K_IN) + size_t(fn);
          }
          uint a_lo0 = *(const device uint*)(x0_0);
          uint a_lo1 = *(const device uint*)(x1_0);
          uint a_hi0 = *(const device uint*)(x0_0 + 16);
          uint a_hi1 = *(const device uint*)(x1_0 + 16);

          WmWord m0 = WmWord(0u), m1 = WmWord(0u);
          uint4 pw0 = uint4(0u), pw1 = uint4(0u);
          if constexpr (W_PREF_T != 0) {
            m0 = wm_ptr[0];
            m1 = wm_ptr[8u * ROW_WM_U32_STRIDE];
            pw0 = w_u4_0[0];
            pw1 = w_u4_0[8u * ROW_U4_STRIDE];
          }

          for (int g = 0; g < KG; ++g) {
            if constexpr (LoaderT::kPlaneBits != 0u) {
              typedef typename LoaderT::Plane PlaneT;
              const typename PlaneT::MsBlock m0_g = PlaneT::load_ms_block(w_m_row0, g);
              const typename PlaneT::MsBlock m1_g = PlaneT::load_ms_block(w_m_row1, g);
              const device uchar* blk0 = w_q_row0 + size_t(g) * size_t(PlaneT::kBlockBytes);
              const device uchar* blk1 = w_q_row1 + size_t(g) * size_t(PlaneT::kBlockBytes);
              #pragma clang loop unroll(full)
              for (int h = 0; h < 2; ++h) {
                uint4 lo0, lo1;
                if constexpr (PlaneT::kUsesLoTranspose4) {
                  lo0 = ::qs_hooks::tnx_hint4l_regdir_transpose4(PlaneT::load_lo_u4(blk0, h, fn_idx), b3, b0);
                  lo1 = ::qs_hooks::tnx_hint4l_regdir_transpose4(PlaneT::load_lo_u4(blk1, h, fn_idx), b3, b0);
                } else {
                  lo0 = PlaneT::load_lo_half(blk0, h, b3, b0);
                  lo1 = PlaneT::load_lo_half(blk1, h, b3, b0);
                }
                const uint4 hi0 = PlaneT::load_hi_half(blk0, h, b3, b0);
                const uint4 hi1 = PlaneT::load_hi_half(blk1, h, b3, b0);

                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                  const int sl = g * 8 + h * 4 + s;
                  const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
                  const int k_off = sl * 32;

                  TNX_L278_REGDIR_STORE4(ct_a, 0,  a_lo0);
                  TNX_L278_REGDIR_STORE4(ct_a, 4,  a_lo1);
                  TNX_L278_REGDIR_STORE4(ct_a, 8,  a_hi0);
                  TNX_L278_REGDIR_STORE4(ct_a, 12, a_hi1);

                  uint b0_lo, b0_hi, b1_lo, b1_hi;
                  PlaneT::decode_slice(lo0[s], hi0[s], PlaneT::sel_pair(m0_g, h, s, b3), fn, b0_lo, b0_hi);
                  PlaneT::decode_slice(lo1[s], hi1[s], PlaneT::sel_pair(m1_g, h, s, b3), fn, b1_lo, b1_hi);
                  TNX_L278_REGDIR_STORE4(bT, 0,  b0_lo);
                  TNX_L278_REGDIR_STORE4(bT, 8,  b0_hi);
                  TNX_L278_REGDIR_STORE4(bT, 4,  b1_lo);
                  TNX_L278_REGDIR_STORE4(bT, 12, b1_hi);

                  const device int8_t* x2p = x2_0 + k_off;
                  const device int8_t* x3p = x3_0 + k_off;
                  const uint b_lo0 = *(const device uint*)(x2p);
                  const uint b_lo1 = *(const device uint*)(x3p);
                  const uint b_hi0 = *(const device uint*)(x2p + 16);
                  const uint b_hi1 = *(const device uint*)(x3p + 16);

                  if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
                  else                  op_a.run(ct_a, bT, cT0);

                  TNX_L278_REGDIR_STORE4(ct_a, 0,  b_lo0);
                  TNX_L278_REGDIR_STORE4(ct_a, 4,  b_lo1);
                  TNX_L278_REGDIR_STORE4(ct_a, 8,  b_hi0);
                  TNX_L278_REGDIR_STORE4(ct_a, 12, b_hi1);

                  uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                  if (has_nxt) {
                    const int kn_off = (sl + 1) * 32;
                    const device int8_t* x0p = x0_0 + kn_off;
                    const device int8_t* x1p = x1_0 + kn_off;
                    n_lo0 = *(const device uint*)(x0p);
                    n_lo1 = *(const device uint*)(x1p);
                    n_hi0 = *(const device uint*)(x0p + 16);
                    n_hi1 = *(const device uint*)(x1p + 16);
                  }

                  if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
                  else                  op_a.run(ct_a, bT, cT1);

                  a_lo0 = n_lo0;
                  a_lo1 = n_lo1;
                  a_hi0 = n_hi0;
                  a_hi1 = n_hi1;
                }
              }
            } else {
            uint4 m0_g = uint4(0u), m1_g = uint4(0u);
            if constexpr (W_PREF_T == 0 && LoaderT::kIsHint4v2) {
              m0_g = *reinterpret_cast<const device uint4*>(wm_ptr + size_t(g * 2));
              m1_g = *reinterpret_cast<const device uint4*>(wm_ptr + 8u * ROW_WM_U32_STRIDE + size_t(g * 2));
            }
            #pragma clang loop unroll(full)
            for (int h = 0; h < 2; ++h) {
              const int gh = g * 2 + h;
              if constexpr (W_PREF_T == 0) {
                if constexpr (LoaderT::kIsHint4v2) {
                  m0 = (h == 0) ? m0_g.xy : m0_g.zw;
                  m1 = (h == 0) ? m1_g.xy : m1_g.zw;
                } else {
                  const size_t wm_gh = size_t(gh);
                  m0 = wm_ptr[wm_gh];
                  m1 = wm_ptr[8u * ROW_WM_U32_STRIDE + wm_gh];
                }
                const size_t kh_u4 = size_t(gh) * 4u;
                pw0 = w_u4_0[kh_u4];
                pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_u4];
              }

              uint4 ws0, ws1;
              TNX_L278_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
              TNX_L278_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

              WmWord m0_nxt = WmWord(0u), m1_nxt = WmWord(0u);
              if constexpr (W_PREF_T != 0) {
                if (gh + 1 < KG * 2) {
                  const size_t wm_nxt = size_t(gh + 1);
                  const size_t kh_nxt = size_t(gh + 1) * 4u;
                  m0_nxt = wm_ptr[wm_nxt];
                  m1_nxt = wm_ptr[8u * ROW_WM_U32_STRIDE + wm_nxt];
                  pw0 = w_u4_0[kh_nxt];
                  pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_nxt];
                }
              }

              #pragma clang loop unroll(full)
              for (int s = 0; s < 4; ++s) {
                const int sl = g * 8 + h * 4 + s;
                const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
                const size_t k_fn = size_t(sl) * 32u + size_t(fn);

                TNX_L278_REGDIR_STORE4(ct_a, 0,  a_lo0);
                TNX_L278_REGDIR_STORE4(ct_a, 4,  a_lo1);
                TNX_L278_REGDIR_STORE4(ct_a, 8,  a_hi0);
                TNX_L278_REGDIR_STORE4(ct_a, 12, a_hi1);

                TNX_L278_REGDIR_DECODE_ROW_U32_S(LoaderT, bT, 0, 8, m0, s, ws0[s]);
                TNX_L278_REGDIR_DECODE_ROW_U32_S(LoaderT, bT, 1, 8, m1, s, ws1[s]);

                const device int8_t* x2p;
                const device int8_t* x3p;
                if constexpr (LoaderT::kIsHint4v2) {
                  const int k_off = sl * 32;
                  x2p = x2_0 + k_off;
                  x3p = x3_0 + k_off;
                } else {
                  x2p = ACT_Q + size_t(row2) * size_t(K_IN) + k_fn;
                  x3p = ACT_Q + size_t(row3) * size_t(K_IN) + k_fn;
                }
                const uint b_lo0 = *(const device uint*)(x2p);
                const uint b_lo1 = *(const device uint*)(x3p);
                const uint b_hi0 = *(const device uint*)(x2p + 16);
                const uint b_hi1 = *(const device uint*)(x3p + 16);

                if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
                else                  op_a.run(ct_a, bT, cT0);

                TNX_L278_REGDIR_STORE4(ct_a, 0,  b_lo0);
                TNX_L278_REGDIR_STORE4(ct_a, 4,  b_lo1);
                TNX_L278_REGDIR_STORE4(ct_a, 8,  b_hi0);
                TNX_L278_REGDIR_STORE4(ct_a, 12, b_hi1);

                uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                if (has_nxt) {
                  const device int8_t* x0p;
                  const device int8_t* x1p;
                  if constexpr (LoaderT::kIsHint4v2) {
                    const int kn_off = (sl + 1) * 32;
                    x0p = x0_0 + kn_off;
                    x1p = x1_0 + kn_off;
                  } else {
                    const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
                    x0p = ACT_Q + size_t(row0) * size_t(K_IN) + kn_fn;
                    x1p = ACT_Q + size_t(row1) * size_t(K_IN) + kn_fn;
                  }
                  n_lo0 = *(const device uint*)(x0p);
                  n_lo1 = *(const device uint*)(x1p);
                  n_hi0 = *(const device uint*)(x0p + 16);
                  n_hi1 = *(const device uint*)(x1p + 16);
                }

                if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
                else                  op_a.run(ct_a, bT, cT1);

                a_lo0 = n_lo0;
                a_lo1 = n_lo1;
                a_hi0 = n_hi0;
                a_hi1 = n_hi1;
              }

              if constexpr (W_PREF_T != 0) {
                m0 = m0_nxt;
                m1 = m1_nxt;
              }
            }
            }

            const size_t as_g_off = size_t(g) * as_stride;
            const float as0 = ACT_S[as_g_off + size_t(row0)];
            const float as1 = ACT_S[as_g_off + size_t(row1)];
            const float as2 = ACT_S[as_g_off + size_t(row2)];
            const float as3 = ACT_S[as_g_off + size_t(row3)];
            if (g == 0) {
              #pragma clang loop unroll(full)
              for (short c = 0; c < 4; ++c) {
                const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
                if constexpr (kRegAcc) {
                  acc0_lo[c] = float(cT0[0 + c]) * (as0 * w0);
                  acc0_hi[c] = float(cT0[4 + c]) * (as1 * w0);
                  acc1_lo[c] = float(cT1[0 + c]) * (as2 * w0);
                  acc1_hi[c] = float(cT1[4 + c]) * (as3 * w0);
                } else {
                  acc0[0 + c] = float(cT0[0 + c]) * (as0 * w0);
                  acc0[4 + c] = float(cT0[4 + c]) * (as1 * w0);
                  acc1[0 + c] = float(cT1[0 + c]) * (as2 * w0);
                  acc1[4 + c] = float(cT1[4 + c]) * (as3 * w0);
                }
              }
            } else {
              #pragma clang loop unroll(full)
              for (short c = 0; c < 4; ++c) {
                const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
                if constexpr (kRegAcc) {
                  acc0_lo[c] = metal::fma(float(cT0[0 + c]), as0 * w0, acc0_lo[c]);
                  acc0_hi[c] = metal::fma(float(cT0[4 + c]), as1 * w0, acc0_hi[c]);
                  acc1_lo[c] = metal::fma(float(cT1[0 + c]), as2 * w0, acc1_lo[c]);
                  acc1_hi[c] = metal::fma(float(cT1[4 + c]), as3 * w0, acc1_hi[c]);
                } else {
                  acc0[0 + c] = metal::fma(float(cT0[0 + c]), as0 * w0, acc0[0 + c]);
                  acc0[4 + c] = metal::fma(float(cT0[4 + c]), as1 * w0, acc0[4 + c]);
                  acc1[0 + c] = metal::fma(float(cT1[0 + c]), as2 * w0, acc1[0 + c]);
                  acc1[4 + c] = metal::fma(float(cT1[4 + c]), as3 * w0, acc1[4 + c]);
                }
              }
            }
          }

          {
            const float sc0 = float(SCORES[SORTED_PAIR[row0]]);
            device T* y0 = y2_out + size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn));
            if constexpr (kRegAcc) {
              *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
                  T(acc0_lo[0] * sc0), T(acc0_lo[1] * sc0), T(acc0_lo[2] * sc0), T(acc0_lo[3] * sc0));
            } else {
              *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
                  T(acc0[0] * sc0), T(acc0[1] * sc0), T(acc0[2] * sc0), T(acc0[3] * sc0));
            }
          }
          {
            const float sc1 = float(SCORES[SORTED_PAIR[row1]]);
            device T* y1 = y2_out + size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn));
            if constexpr (kRegAcc) {
              *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
                  T(acc0_hi[0] * sc1), T(acc0_hi[1] * sc1), T(acc0_hi[2] * sc1), T(acc0_hi[3] * sc1));
            } else {
              *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
                  T(acc0[4] * sc1), T(acc0[5] * sc1), T(acc0[6] * sc1), T(acc0[7] * sc1));
            }
          }
          if (16 + int(fm) < cnt) {
            const uint r2 = p0 + 16u + uint(fm);
            const float sc2 = float(SCORES[SORTED_PAIR[r2]]);
            device T* y2 = y2_out + size_t(r2) * size_t(N_OUT) + size_t(n_sg + int(fn));
            if constexpr (kRegAcc) {
              *(device metal::vec<T, 4>*)(y2) = metal::vec<T, 4>(
                  T(acc1_lo[0] * sc2), T(acc1_lo[1] * sc2), T(acc1_lo[2] * sc2), T(acc1_lo[3] * sc2));
            } else {
              *(device metal::vec<T, 4>*)(y2) = metal::vec<T, 4>(
                  T(acc1[0] * sc2), T(acc1[1] * sc2), T(acc1[2] * sc2), T(acc1[3] * sc2));
            }
          }
          if (24 + int(fm) < cnt) {
            const uint r3 = p0 + 24u + uint(fm);
            const float sc3 = float(SCORES[SORTED_PAIR[r3]]);
            device T* y3 = y2_out + size_t(r3) * size_t(N_OUT) + size_t(n_sg + int(fn));
            if constexpr (kRegAcc) {
              *(device metal::vec<T, 4>*)(y3) = metal::vec<T, 4>(
                  T(acc1_hi[0] * sc3), T(acc1_hi[1] * sc3), T(acc1_hi[2] * sc3), T(acc1_hi[3] * sc3));
            } else {
              *(device metal::vec<T, 4>*)(y3) = metal::vec<T, 4>(
                  T(acc1[4] * sc3), T(acc1[5] * sc3), T(acc1[6] * sc3), T(acc1[7] * sc3));
            }
          }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#undef TNX_L278_REGDIR_TRANSPOSE4
#undef TNX_L278_REGDIR_STORE4
#undef TNX_L278_REGDIR_DECODE_ROW_U32_S
#endif

#endif // QS_HINT4L_MOE_REGDIRECT_S2_CORE_QKH_HPP
