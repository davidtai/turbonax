// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Zero-SMEM Register-Direct HINT4L-G16 MoE Stage-1 SwiGLU Core
// (`Hint4lMoeRegdirectS1Core`, `L277`).
//
// Exact 0-ULP port of `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 36`, `hint4l_moe_regdirect_s1_swiglu`,
// `K=2048, INTER=512, TILE_BM_T=32, BN_SG_T=16, W_PREF_T=0, NSG_T=4, GRID_SWAP_T=1, BUCKET_MODE_T=0`):
//   - Zero SMEM, zero barriers, zero atomics -> peak simdgroup occupancy.
//   - `16x16x32` register-direct `bT` INT8 NAX MMA (`8` Gate + `8` Up cols/SG, `INTER_TG = 32`).
//   - Dynamic `cnt <= 16` fast path + `17..32` dual-M-step 2x weight reuse path.
//   - Reuses `tnx_hint4l_g16_decode4` & `tnx_hint4l_regdir_transpose4` from `hint4l_lut_g16.qkh.hpp`.
//
// Grid: `(max_tiles, INTER / 32, 1)` threadgroups (`GRID_SWAP_T=1`), Threadgroup: `(128, 1, 1)` (4 SGs/TG).
// Zero stack allocas, `.mlx_safe`.

#ifndef QS_HINT4L_MOE_REGDIRECT_S1_CORE_QKH_HPP
#define QS_HINT4L_MOE_REGDIRECT_S1_CORE_QKH_HPP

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

struct Hint4lMoeRegdirectS1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsHint4v2 = false;
    QS_STATIC_CONSTEXPR qs_u32 kPlaneBits = 0u;
    typedef HintV2RegdirPlane<5u> Plane;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_xq[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint WmWord;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_tile_cnt(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_tile_meta)[1];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_tile(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_rmap(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint*>(b.qs__op_rmap)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_xq) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint4* w_q_u4_ptr(QS_CONST_REF(Bindings) b, size_t byte_off) {
        return reinterpret_cast<const device uint4*>(reinterpret_cast<const device uchar*>(b.qs__op_w_q) + byte_off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* w_m_u32_ptr(QS_CONST_REF(Bindings) b, size_t u32_off) {
        return reinterpret_cast<const device uint*>(b.qs__op_w_m) + u32_off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device WmWord* w_m_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return w_m_u32_ptr(b, off);
    }

    static QS_DEVICE QS_FORCEINLINE void decode_row_pair(
        WmWord m32, int s, uint lh, thread uint& b_lo, thread uint& b_hi
    ) {
        const uint mb = (m32 >> (8u * uint(s))) & 0xFFu;
        b_lo = ::qs_hooks::tnx_hint4l_g16_decode4_pair((mb & 0xFu) << 8, lh);
        b_hi = ::qs_hooks::tnx_hint4l_g16_decode4_pair((mb & 0xF0u) << 4, lh >> 16);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_xs)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_ws)[idx];
    }
#endif
};

/// HINT4v2 (16s x 16d, `hint4v2-g16-m8`) decoder slot for `Hint4lMoeRegdirectS1Core`.
/// Reuses the exact `[E, 2*INTER, K/2]` nibble layout and `tnx_hint4l_regdir_transpose4`,
/// reading 8-bit selectors (`[E, 2*INTER, K/16]` u8 = `uint2` per 128-weight half-group)
/// and decoding via `Hint4v2S16D16Params::decode_sd` + packed 2-nibble half-bits formula
/// (0-ULP bit-exact to `HalfBitsDecode::unpack_chunk16_scale_shift_i8`).
struct Hint4v2S16D16MoeRegdirectS1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsHint4v2 = true;
    QS_STATIC_CONSTEXPR qs_u32 kPlaneBits = 0u;
    typedef HintV2RegdirPlane<5u> Plane;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_xq[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint2 WmWord;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_tile_cnt(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_tile_meta)[1];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_tile(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_rmap(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint*>(b.qs__op_rmap)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_xq) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint4* w_q_u4_ptr(QS_CONST_REF(Bindings) b, size_t byte_off) {
        return reinterpret_cast<const device uint4*>(reinterpret_cast<const device uchar*>(b.qs__op_w_q) + byte_off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device WmWord* w_m_ptr(QS_CONST_REF(Bindings) b, size_t u2_off) {
        return reinterpret_cast<const device uint2*>(b.qs__op_w_m) + u2_off;
    }

    static QS_DEVICE QS_FORCEINLINE void decode_row_pair(
        WmWord m, int s, uint lh, thread uint& b_lo, thread uint& b_hi
    ) {
        const uint mw = (s < 2) ? m.x : m.y;
        const uint mb = (mw >> (16u * uint(s & 1))) & 0xFFFFu;
        b_lo = ::qs_hooks::tnx_hint4v2_s16d16_decode4((mb & 0xFFu) << 4u, lh);
        b_hi = ::qs_hooks::tnx_hint4v2_s16d16_decode4((mb >> 8u) << 4u, lh >> 16u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_xs)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_ws)[idx];
    }
#endif
};

/// Width-parameterized `b256-plane` decoder slots (`Bits` in `{2, 3, 5, 6}`) for `Hint4lMoeRegdirectS1Core`.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define TNX_HINTV2_REGDIR_S1_METAL_METHODS                                                            \
    typedef uint WmWord;                                                                              \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE uint load_tile_cnt(QS_CONST_REF(Bindings) b) {                    \
        return reinterpret_cast<const device uint*>(b.qs__op_tile_meta)[1];                           \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE uint4 load_tile(QS_CONST_REF(Bindings) b, uint idx) {             \
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[idx];                            \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE uint load_rmap(QS_CONST_REF(Bindings) b, uint idx) {              \
        return reinterpret_cast<const device uint*>(b.qs__op_rmap)[idx];                              \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device int8_t*>(b.qs__op_xq) + o;                               \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE const device uchar* w_q_bytes_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device uchar*>(b.qs__op_w_q) + o;                               \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE const device uchar* w_m_bytes_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device uchar*>(b.qs__op_w_m) + o;                               \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE const device uint4* w_q_u4_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device uint4*>(reinterpret_cast<const device uchar*>(b.qs__op_w_q) + o); \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE const device WmWord* w_m_ptr(QS_CONST_REF(Bindings) b, size_t o) { \
        return reinterpret_cast<const device WmWord*>(b.qs__op_w_m) + o;                              \
    }                                                                                                 \
    static QS_DEVICE QS_FORCEINLINE void decode_row_pair(                                             \
        WmWord /*m*/, int /*s*/, uint /*lh*/, thread uint& b_lo, thread uint& b_hi                    \
    ) {                                                                                               \
        b_lo = 0u;                                                                                    \
        b_hi = 0u;                                                                                    \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE float load_xs(QS_CONST_REF(Bindings) b, size_t idx) {             \
        return reinterpret_cast<const device float*>(b.qs__op_xs)[idx];                               \
    }                                                                                                 \
    template <typename Bindings>                                                                      \
    static QS_DEVICE QS_FORCEINLINE float load_ws(QS_CONST_REF(Bindings) b, size_t idx) {             \
        return reinterpret_cast<const device float*>(b.qs__op_ws)[idx];                               \
    }
#else
#define TNX_HINTV2_REGDIR_S1_METAL_METHODS
#endif

#define TNX_DEF_HINTV2_REGDIR_S1_LOADER(NAME, BITS)                                                   \
struct NAME {                                                                                         \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                                                 \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                                                \
    QS_STATIC_CONSTEXPR bool kIsHint4v2 = false;                                                      \
    QS_STATIC_CONSTEXPR qs_u32 kPlaneBits = BITS;                                                     \
    typedef HintV2RegdirPlane<BITS> Plane;                                                            \
    template <typename CtxT>                                                                          \
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {                             \
        return ctx.qs__op_xq[(size_t)ctx.col_idx];                                                    \
    }                                                                                                 \
    TNX_HINTV2_REGDIR_S1_METAL_METHODS                                                                \
};

TNX_DEF_HINTV2_REGDIR_S1_LOADER(Hint5v2S16D16MoeRegdirectS1Loader, 5u)
TNX_DEF_HINTV2_REGDIR_S1_LOADER(Hint6v2S16D16MoeRegdirectS1Loader, 6u)
TNX_DEF_HINTV2_REGDIR_S1_LOADER(Hint3v2S16D16MoeRegdirectS1Loader, 3u)
TNX_DEF_HINTV2_REGDIR_S1_LOADER(Hint2v2G8M5MoeRegdirectS1Loader, 2u)
#undef TNX_DEF_HINTV2_REGDIR_S1_LOADER
#undef TNX_HINTV2_REGDIR_S1_METAL_METHODS

struct Hint4lMoeRegdirectS1Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_sw[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_bf16x4(
        QS_CONST_REF(Bindings) b, size_t off, metal::vec<bfloat, 4> v
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_act_sw) + off) = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeRegdirectS1Core {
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
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;
        typedef typename LoaderT::WmWord WmWord;

        constexpr int K = TNX_SUPPORTED_K_OUT;     // 2048
        constexpr int INTER = TNX_SUPPORTED_INTER; // 512
        constexpr int BN_SG = 16;
        constexpr int GATE_SG = BN_SG / 2;         // 8
        constexpr int NSG = 4;
        constexpr int INTER_TG = NSG * GATE_SG;    // 32
        constexpr int KG = K / 256;                // 8
        constexpr size_t ROW_U4_STRIDE = size_t(K / 32);
        constexpr size_t ROW_WM_U32_STRIDE = size_t(KG) * 2ul;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tile_idx = QS_BLOCK_IDX_X(); // GRID_SWAP_T = 1
        const uint n_blk = QS_BLOCK_IDX_Y();
        const uint tile_cnt = LoaderT::load_tile_cnt(b);
        if (n_blk >= uint(INTER / INTER_TG) || tile_idx >= tile_cnt) return;

        const uint4 td = LoaderT::load_tile(b, tile_idx);
        const uint ex = td.x;
        const uint p0 = td.y;
        const int cnt = int(td.z);
        if (cnt <= 0) return;

        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const uint fn_idx = ((lane >> 2) & 2u) | (lane & 1u);
        const short fn = short(fn_idx * 4u);
        const bool b3 = ((lane >> 3) & 1u) != 0u;
        const bool b0 = (lane & 1u) != 0u;

        const int n_g = int(n_blk) * INTER_TG + int(sgid) * GATE_SG;
        const size_t xs_rows = size_t(p.qs__op_xs_rows);
        const size_t ex_row_base = size_t(ex) * size_t(2 * INTER);
        const size_t w_row0 = ex_row_base + size_t(n_g + int(fm));
        const device uint4* w_u4_g0 = nullptr;
        const device WmWord* wm_ptr = nullptr;
        const device uchar* w_q_row0 = nullptr;
        const device uchar* w_q_row1 = nullptr;
        const device uchar* w_m_row0 = nullptr;
        const device uchar* w_m_row1 = nullptr;
        if constexpr (LoaderT::kPlaneBits != 0u) {
            typedef typename LoaderT::Plane PlaneT;
            w_q_row0 = LoaderT::w_q_bytes_ptr(b, w_row0 * size_t(KG) * size_t(PlaneT::kBlockBytes));
            w_q_row1 = w_q_row0 + size_t(INTER) * size_t(KG) * size_t(PlaneT::kBlockBytes);
            w_m_row0 = LoaderT::w_m_bytes_ptr(b, w_row0 * size_t(KG) * size_t(PlaneT::kMsBlockBytes));
            w_m_row1 = w_m_row0 + size_t(INTER) * size_t(KG) * size_t(PlaneT::kMsBlockBytes);
        } else {
            w_u4_g0 = LoaderT::w_q_u4_ptr(b, w_row0 * size_t(K / 2)) + size_t(fn_idx);
            wm_ptr = LoaderT::w_m_ptr(b, w_row0 * ROW_WM_U32_STRIDE);
        }
        (void)w_u4_g0; (void)wm_ptr; (void)w_q_row0; (void)w_q_row1; (void)w_m_row0; (void)w_m_row1;

        constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(
            16, BN_SG, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = mpp::tensor_ops::matmul2d_descriptor(
            16, BN_SG, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op_m;
        mpp::tensor_ops::matmul2d<desc_a, metal::execution_simdgroup> op_a;
        auto ct_a = op_m.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto bT = op_m.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        const size_t ws_lane_base = (ex_row_base + size_t(b3 ? (INTER + n_g + int(fn) - 8) : (n_g + int(fn)))) * size_t(KG);
        const int out_col = n_g + int(fn & 7);
        const int r_lo = int(fm) + (b3 ? 8 : 0);

        auto store4 = [](thread auto& ct, int off, uint u32) __attribute__((always_inline)) {
            const char4 c4 = as_type<char4>(u32);
            ct[off + 0] = c4[0];
            ct[off + 1] = c4[1];
            ct[off + 2] = c4[2];
            ct[off + 3] = c4[3];
        };
        auto decode_row = [&](int r, WmWord m_word, int s, uint lh) __attribute__((always_inline)) {
            uint b_lo, b_hi;
            LoaderT::decode_row_pair(m_word, s, lh, b_lo, b_hi);
            store4(bT, r * 4, b_lo);
            store4(bT, 8 + r * 4, b_hi);
        };
        (void)decode_row;

        if (cnt <= 16) {
            auto cT = op_m.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(bT)>,
                int32_t>();
            const uint tok0 = LoaderT::load_rmap(b, p0 + uint(metal::min(int(fm), cnt - 1)));
            const uint tok1 = LoaderT::load_rmap(b, p0 + uint(metal::min(int(fm) + 8, cnt - 1)));
            const device int8_t* xa_base = LoaderT::xq_ptr(b, size_t(tok0) * size_t(K) + size_t(fn));
            const device int8_t* xb_base = LoaderT::xq_ptr(b, size_t(tok1) * size_t(K) + size_t(fn));

            float4 acc_lo = float4(0.0f);
            float4 acc_hi = float4(0.0f);
            uint a_lo0 = *reinterpret_cast<const device uint*>(xa_base);
            uint a_lo1 = *reinterpret_cast<const device uint*>(xb_base);
            uint a_hi0 = *reinterpret_cast<const device uint*>(xa_base + 16);
            uint a_hi1 = *reinterpret_cast<const device uint*>(xb_base + 16);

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

                            store4(ct_a, 0, a_lo0);
                            store4(ct_a, 4, a_lo1);
                            store4(ct_a, 8, a_hi0);
                            store4(ct_a, 12, a_hi1);
                            uint b0_lo, b0_hi, b1_lo, b1_hi;
                            PlaneT::decode_slice(lo0[s], hi0[s], PlaneT::sel_pair(m0_g, h, s, b3), fn, b0_lo, b0_hi);
                            PlaneT::decode_slice(lo1[s], hi1[s], PlaneT::sel_pair(m1_g, h, s, b3), fn, b1_lo, b1_hi);
                            store4(bT, 0, b0_lo);
                            store4(bT, 8, b0_hi);
                            store4(bT, 4, b1_lo);
                            store4(bT, 12, b1_hi);

                            uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                            if (has_nxt) {
                                const int kn = (sl + 1) * 32;
                                n_lo0 = *reinterpret_cast<const device uint*>(xa_base + kn);
                                n_lo1 = *reinterpret_cast<const device uint*>(xb_base + kn);
                                n_hi0 = *reinterpret_cast<const device uint*>(xa_base + kn + 16);
                                n_hi1 = *reinterpret_cast<const device uint*>(xb_base + kn + 16);
                            }
                            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
                            else op_a.run(ct_a, bT, cT);
                            if (has_nxt) {
                                a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                            }
                        }
                    }
                } else {
                uint4 m0_g = uint4(0u), m1_g = uint4(0u);
                if constexpr (LoaderT::kIsHint4v2) {
                    m0_g = *reinterpret_cast<const device uint4*>(wm_ptr + size_t(g * 2));
                    m1_g = *reinterpret_cast<const device uint4*>(wm_ptr + size_t(INTER) * ROW_WM_U32_STRIDE + size_t(g * 2));
                }
                #pragma clang loop unroll(full)
                for (int h = 0; h < 2; ++h) {
                    const int gh = g * 2 + h;
                    WmWord m0, m1;
                    if constexpr (LoaderT::kIsHint4v2) {
                        m0 = (h == 0) ? m0_g.xy : m0_g.zw;
                        m1 = (h == 0) ? m1_g.xy : m1_g.zw;
                    } else {
                        m0 = wm_ptr[size_t(gh)];
                        m1 = wm_ptr[size_t(INTER) * ROW_WM_U32_STRIDE + size_t(gh)];
                    }
                    const size_t kh_u4 = size_t(gh) * 4ul;
                    const uint4 pw0 = w_u4_g0[kh_u4];
                    const uint4 pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
                    const uint4 ws0 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw0, b3, b0);
                    const uint4 ws1 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw1, b3, b0);

                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) {
                        const int sl = g * 8 + h * 4 + s;
                        const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

                        store4(ct_a, 0, a_lo0);
                        store4(ct_a, 4, a_lo1);
                        store4(ct_a, 8, a_hi0);
                        store4(ct_a, 12, a_hi1);
                        decode_row(0, m0, s, ws0[s]);
                        decode_row(1, m1, s, ws1[s]);

                        uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                        if (has_nxt) {
                            const int kn = (sl + 1) * 32;
                            n_lo0 = *reinterpret_cast<const device uint*>(xa_base + kn);
                            n_lo1 = *reinterpret_cast<const device uint*>(xb_base + kn);
                            n_hi0 = *reinterpret_cast<const device uint*>(xa_base + kn + 16);
                            n_hi1 = *reinterpret_cast<const device uint*>(xb_base + kn + 16);
                        }
                        if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
                        else op_a.run(ct_a, bT, cT);
                        if (has_nxt) {
                            a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                        }
                    }
                }
                }
                const float xs0 = LoaderT::load_xs(b, size_t(g) * xs_rows + size_t(tok0));
                const float xs1 = LoaderT::load_xs(b, size_t(g) * xs_rows + size_t(tok1));
                if (g == 0) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        const float wv = LoaderT::load_ws(b, ws_lane_base + size_t(c) * size_t(KG) + size_t(g));
                        acc_lo[c] = float(cT[0 + c]) * (xs0 * wv);
                        acc_hi[c] = float(cT[4 + c]) * (xs1 * wv);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        const float wv = LoaderT::load_ws(b, ws_lane_base + size_t(c) * size_t(KG) + size_t(g));
                        acc_lo[c] = metal::fma(float(cT[0 + c]), xs0 * wv, acc_lo[c]);
                        acc_hi[c] = metal::fma(float(cT[4 + c]), xs1 * wv, acc_hi[c]);
                    }
                }
            }
            metal::vec<bfloat, 4> sw;
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                const float partner = metal::simd_shuffle_xor(b3 ? acc_lo[c] : acc_hi[c], ushort(8));
                const float gv = b3 ? partner : acc_lo[c];
                const float uv = b3 ? acc_hi[c] : partner;
                sw[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
            }
            if (r_lo < cnt) {
                StoreT::store_bf16x4(b, size_t(p0 + uint(r_lo)) * size_t(INTER) + size_t(out_col), sw);
            }
        } else {
            auto cT0 = op_m.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(bT)>,
                int32_t>();
            auto cT1 = op_m.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(bT)>,
                int32_t>();
            const uint tok0 = LoaderT::load_rmap(b, p0 + uint(fm));
            const uint tok1 = LoaderT::load_rmap(b, p0 + uint(fm) + 8u);
            const uint tok2 = LoaderT::load_rmap(b, p0 + uint(metal::min(16 + int(fm), cnt - 1)));
            const uint tok3 = LoaderT::load_rmap(b, p0 + uint(metal::min(24 + int(fm), cnt - 1)));

            float4 acc0_lo = float4(0.0f), acc0_hi = float4(0.0f);
            float4 acc1_lo = float4(0.0f), acc1_hi = float4(0.0f);
            const device int8_t* x0_0 = LoaderT::xq_ptr(b, size_t(tok0) * size_t(K) + size_t(fn));
            const device int8_t* x1_0 = LoaderT::xq_ptr(b, size_t(tok1) * size_t(K) + size_t(fn));
            const device int8_t* x2_0 = LoaderT::xq_ptr(b, size_t(tok2) * size_t(K) + size_t(fn));
            const device int8_t* x3_0 = LoaderT::xq_ptr(b, size_t(tok3) * size_t(K) + size_t(fn));
            uint a_lo0 = *reinterpret_cast<const device uint*>(x0_0);
            uint a_lo1 = *reinterpret_cast<const device uint*>(x1_0);
            uint a_hi0 = *reinterpret_cast<const device uint*>(x0_0 + 16);
            uint a_hi1 = *reinterpret_cast<const device uint*>(x1_0 + 16);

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

                            store4(ct_a, 0, a_lo0);
                            store4(ct_a, 4, a_lo1);
                            store4(ct_a, 8, a_hi0);
                            store4(ct_a, 12, a_hi1);
                            uint b0_lo, b0_hi, b1_lo, b1_hi;
                            PlaneT::decode_slice(lo0[s], hi0[s], PlaneT::sel_pair(m0_g, h, s, b3), fn, b0_lo, b0_hi);
                            PlaneT::decode_slice(lo1[s], hi1[s], PlaneT::sel_pair(m1_g, h, s, b3), fn, b1_lo, b1_hi);
                            store4(bT, 0, b0_lo);
                            store4(bT, 8, b0_hi);
                            store4(bT, 4, b1_lo);
                            store4(bT, 12, b1_hi);

                            const device int8_t* x2p = x2_0 + k_off;
                            const device int8_t* x3p = x3_0 + k_off;
                            const uint b_lo0 = *reinterpret_cast<const device uint*>(x2p);
                            const uint b_lo1 = *reinterpret_cast<const device uint*>(x3p);
                            const uint b_hi0 = *reinterpret_cast<const device uint*>(x2p + 16);
                            const uint b_hi1 = *reinterpret_cast<const device uint*>(x3p + 16);

                            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
                            else op_a.run(ct_a, bT, cT0);

                            store4(ct_a, 0, b_lo0);
                            store4(ct_a, 4, b_lo1);
                            store4(ct_a, 8, b_hi0);
                            store4(ct_a, 12, b_hi1);

                            uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                            if (has_nxt) {
                                const int kn_off = (sl + 1) * 32;
                                const device int8_t* x0p = x0_0 + kn_off;
                                const device int8_t* x1p = x1_0 + kn_off;
                                n_lo0 = *reinterpret_cast<const device uint*>(x0p);
                                n_lo1 = *reinterpret_cast<const device uint*>(x1p);
                                n_hi0 = *reinterpret_cast<const device uint*>(x0p + 16);
                                n_hi1 = *reinterpret_cast<const device uint*>(x1p + 16);
                            }

                            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
                            else op_a.run(ct_a, bT, cT1);

                            a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                        }
                    }
                } else {
                uint4 m0_g = uint4(0u), m1_g = uint4(0u);
                if constexpr (LoaderT::kIsHint4v2) {
                    m0_g = *reinterpret_cast<const device uint4*>(wm_ptr + size_t(g * 2));
                    m1_g = *reinterpret_cast<const device uint4*>(wm_ptr + size_t(INTER) * ROW_WM_U32_STRIDE + size_t(g * 2));
                }
                #pragma clang loop unroll(full)
                for (int h = 0; h < 2; ++h) {
                    const int gh = g * 2 + h;
                    WmWord m0, m1;
                    if constexpr (LoaderT::kIsHint4v2) {
                        m0 = (h == 0) ? m0_g.xy : m0_g.zw;
                        m1 = (h == 0) ? m1_g.xy : m1_g.zw;
                    } else {
                        m0 = wm_ptr[size_t(gh)];
                        m1 = wm_ptr[size_t(INTER) * ROW_WM_U32_STRIDE + size_t(gh)];
                    }
                    const size_t kh_u4 = size_t(gh) * 4ul;
                    const uint4 pw0 = w_u4_g0[kh_u4];
                    const uint4 pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
                    const uint4 ws0 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw0, b3, b0);
                    const uint4 ws1 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw1, b3, b0);

                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) {
                        const int sl = g * 8 + h * 4 + s;
                        const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
                        const int k_off = sl * 32;

                        store4(ct_a, 0, a_lo0);
                        store4(ct_a, 4, a_lo1);
                        store4(ct_a, 8, a_hi0);
                        store4(ct_a, 12, a_hi1);
                        decode_row(0, m0, s, ws0[s]);
                        decode_row(1, m1, s, ws1[s]);

                        const device int8_t* x2p = x2_0 + k_off;
                        const device int8_t* x3p = x3_0 + k_off;
                        const uint b_lo0 = *reinterpret_cast<const device uint*>(x2p);
                        const uint b_lo1 = *reinterpret_cast<const device uint*>(x3p);
                        const uint b_hi0 = *reinterpret_cast<const device uint*>(x2p + 16);
                        const uint b_hi1 = *reinterpret_cast<const device uint*>(x3p + 16);

                        if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
                        else op_a.run(ct_a, bT, cT0);

                        store4(ct_a, 0, b_lo0);
                        store4(ct_a, 4, b_lo1);
                        store4(ct_a, 8, b_hi0);
                        store4(ct_a, 12, b_hi1);

                        uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                        if (has_nxt) {
                            const int kn_off = (sl + 1) * 32;
                            const device int8_t* x0p = x0_0 + kn_off;
                            const device int8_t* x1p = x1_0 + kn_off;
                            n_lo0 = *reinterpret_cast<const device uint*>(x0p);
                            n_lo1 = *reinterpret_cast<const device uint*>(x1p);
                            n_hi0 = *reinterpret_cast<const device uint*>(x0p + 16);
                            n_hi1 = *reinterpret_cast<const device uint*>(x1p + 16);
                        }

                        if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
                        else op_a.run(ct_a, bT, cT1);

                        a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                    }
                }
                }
                const size_t xs_g_off = size_t(g) * xs_rows;
                const float xs0 = LoaderT::load_xs(b, xs_g_off + size_t(tok0));
                const float xs1 = LoaderT::load_xs(b, xs_g_off + size_t(tok1));
                const float xs2 = LoaderT::load_xs(b, xs_g_off + size_t(tok2));
                const float xs3 = LoaderT::load_xs(b, xs_g_off + size_t(tok3));
                if (g == 0) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        const float wv = LoaderT::load_ws(b, ws_lane_base + size_t(c) * size_t(KG) + size_t(g));
                        acc0_lo[c] = float(cT0[0 + c]) * (xs0 * wv);
                        acc0_hi[c] = float(cT0[4 + c]) * (xs1 * wv);
                        acc1_lo[c] = float(cT1[0 + c]) * (xs2 * wv);
                        acc1_hi[c] = float(cT1[4 + c]) * (xs3 * wv);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        const float wv = LoaderT::load_ws(b, ws_lane_base + size_t(c) * size_t(KG) + size_t(g));
                        acc0_lo[c] = metal::fma(float(cT0[0 + c]), xs0 * wv, acc0_lo[c]);
                        acc0_hi[c] = metal::fma(float(cT0[4 + c]), xs1 * wv, acc0_hi[c]);
                        acc1_lo[c] = metal::fma(float(cT1[0 + c]), xs2 * wv, acc1_lo[c]);
                        acc1_hi[c] = metal::fma(float(cT1[4 + c]), xs3 * wv, acc1_hi[c]);
                    }
                }
            }
            {
                metal::vec<bfloat, 4> sw0;
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    const float partner = metal::simd_shuffle_xor(b3 ? acc0_lo[c] : acc0_hi[c], ushort(8));
                    const float gv = b3 ? partner : acc0_lo[c];
                    const float uv = b3 ? acc0_hi[c] : partner;
                    sw0[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
                }
                StoreT::store_bf16x4(b, size_t(p0 + uint(r_lo)) * size_t(INTER) + size_t(out_col), sw0);
            }
            {
                metal::vec<bfloat, 4> sw1;
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    const float partner = metal::simd_shuffle_xor(b3 ? acc1_lo[c] : acc1_hi[c], ushort(8));
                    const float gv = b3 ? partner : acc1_lo[c];
                    const float uv = b3 ? acc1_hi[c] : partner;
                    sw1[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
                }
                if (16 + r_lo < cnt) {
                    StoreT::store_bf16x4(b, size_t(p0 + 16u + uint(r_lo)) * size_t(INTER) + size_t(out_col), sw1);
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

#endif // QS_HINT4L_MOE_REGDIRECT_S1_CORE_QKH_HPP
