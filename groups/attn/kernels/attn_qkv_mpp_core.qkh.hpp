// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX Packed-KV MPP Attention KGDAG core (`DK=256`, `PAGE=32`, `TG=256`).
// Ported from `src/attention/qkv_mpp.metal` (after Inco Splash Apache-2.0 and mlx-serve MIT, see NOTICE):
//   - Affine 4-bit or 8-bit quantized KV cache (`BITS in {4, 8}`, `GS in {32, 64, 128, 256}`),
//     `MPAD in {8, 16, 24, 32, 40, 48, 56}` padded query rows, `TQ in 1..8` end-aligned causal mask,
//     `T in {bfloat, half}` query/tile dtype.
//   - Hoists `q0` once into register cooperative_tensor `qT` before the page loop (zero mixed
//     device/threadgroup `matmul2d` operands, bit-identical to v1 `msv_qkv_mpp` and faster on M5).
//   - Static threadgroup SRAM layout (exact match to v1 `qkv_mpp.metal`, <= 31,392 B at MPAD=56):
//       tile[32*256] (16,384 B) + scores[M*32] + probs[M*32] + rmax[M] + rsum[M] + pscale[M].
// Assembled after `qs_kernel.h` and `attn_tiles.qkh.hpp` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_QKV_MPP_CORE_QKH_HPP
#define TNX_ATTN_QKV_MPP_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant int tnx_fc_qkv_gs  [[function_constant(0)]];
constant int tnx_fc_qkv_gqa [[function_constant(1)]];
constant int tnx_fc_qkv_tq  [[function_constant(2)]];
#endif

namespace qs_hooks {

template <int BITS_VAL, int MPAD_VAL, bool IS_F16>
struct AttnQkvMppLoaderBase {
    QS_STATIC_CONSTEXPR int kDK = 256;
    QS_STATIC_CONSTEXPR int kN = 32;
    QS_STATIC_CONSTEXPR int kBITS = BITS_VAL;
    QS_STATIC_CONSTEXPR int kMPAD = MPAD_VAL;
    QS_STATIC_CONSTEXPR bool kIsF16 = IS_F16;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using ElemT = metal::conditional_t<IS_F16, half, bfloat>;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ElemT* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device ElemT*>(b.qs__op_q);
    }

    template <int GS_VAL>
    static QS_DEVICE QS_FORCEINLINE void dequant_page_gs(
        const device uint* pq,
        const device ElemT* psc,
        const device ElemT* pbi,
        threadgroup ElemT* tile,
        uint tid,
        uint hkv,
        int tok0,
        int tk,
        int64_t q_sh,
        int64_t q_ss,
        int64_t s_sh,
        int64_t s_ss
    ) {
        constexpr int VPW = 32 / kBITS;
        constexpr int NG = kDK / GS_VAL;
        constexpr uint mask_bits = (1u << kBITS) - 1u;
        if (tid < uint(kN * NG)) {
            const int n = int(tid) / NG;
            const int g = int(tid) % NG;
            const int64_t r = int64_t(metal::min(tok0 + n, tk - 1));
            const float sj = float(psc[int64_t(hkv) * s_sh + r * s_ss + g]);
            const float bj = float(pbi[int64_t(hkv) * s_sh + r * s_ss + g]);
            const int64_t wb = int64_t(hkv) * q_sh + r * q_ss + (g * GS_VAL) / VPW;
            for (int wi = 0; wi < GS_VAL / VPW; ++wi) {
                const uint w = pq[wb + wi];
                for (int u = 0; u < VPW; ++u) {
                    tile[n * kDK + g * GS_VAL + wi * VPW + u] =
                        ElemT(float((w >> (u * kBITS)) & mask_bits) * sj + bj);
                }
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dequant_k_page(
        QS_CONST_REF(Bindings) b,
        threadgroup ElemT* tile,
        uint tid,
        uint hkv,
        int tok0,
        int tk,
        int gs,
        int64_t q_sh,
        int64_t q_ss,
        int64_t s_sh,
        int64_t s_ss
    ) {
        const device uint* pq = reinterpret_cast<const device uint*>(b.qs__op_kq);
        const device ElemT* psc = reinterpret_cast<const device ElemT*>(b.qs__op_ksc);
        const device ElemT* pbi = reinterpret_cast<const device ElemT*>(b.qs__op_kbi);
        if (gs == 32) {
            dequant_page_gs<32>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        } else if (gs == 64) {
            dequant_page_gs<64>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        } else if (gs == 128) {
            dequant_page_gs<128>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        } else {
            dequant_page_gs<256>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dequant_v_page(
        QS_CONST_REF(Bindings) b,
        threadgroup ElemT* tile,
        uint tid,
        uint hkv,
        int tok0,
        int tk,
        int gs,
        int64_t q_sh,
        int64_t q_ss,
        int64_t s_sh,
        int64_t s_ss
    ) {
        const device uint* pq = reinterpret_cast<const device uint*>(b.qs__op_vq);
        const device ElemT* psc = reinterpret_cast<const device ElemT*>(b.qs__op_vsc);
        const device ElemT* pbi = reinterpret_cast<const device ElemT*>(b.qs__op_vbi);
        if (gs == 32) {
            dequant_page_gs<32>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        } else if (gs == 64) {
            dequant_page_gs<64>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        } else if (gs == 128) {
            dequant_page_gs<128>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        } else {
            dequant_page_gs<256>(pq, psc, pbi, tile, tid, hkv, tok0, tk, q_sh, q_ss, s_sh, s_ss);
        }
    }
#endif
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define TNX_QKV_MPP_METAL_METHODS(BV, MV, F16V) \
    using ElemT = typename AttnQkvMppLoaderBase<(BV), (MV), (F16V)>::ElemT; \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* q_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnQkvMppLoaderBase<(BV), (MV), (F16V)>::q_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void dequant_k_page( \
        QS_CONST_REF(Bindings) b, threadgroup ElemT* tile, uint tid, uint hkv, int tok0, int tk, int gs, \
        int64_t q_sh, int64_t q_ss, int64_t s_sh, int64_t s_ss) { \
        AttnQkvMppLoaderBase<(BV), (MV), (F16V)>::dequant_k_page(b, tile, tid, hkv, tok0, tk, gs, q_sh, q_ss, s_sh, s_ss); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void dequant_v_page( \
        QS_CONST_REF(Bindings) b, threadgroup ElemT* tile, uint tid, uint hkv, int tok0, int tk, int gs, \
        int64_t q_sh, int64_t q_ss, int64_t s_sh, int64_t s_ss) { \
        AttnQkvMppLoaderBase<(BV), (MV), (F16V)>::dequant_v_page(b, tile, tid, hkv, tok0, tk, gs, q_sh, q_ss, s_sh, s_ss); \
    }
#else
#define TNX_QKV_MPP_METAL_METHODS(BV, MV, F16V)
#endif

#define TNX_DEFINE_QKV_MPP_BF16_LOADER(NAME, BV, MV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kDK = 256; \
    QS_STATIC_CONSTEXPR int kN = 32; \
    QS_STATIC_CONSTEXPR int kBITS = (BV); \
    QS_STATIC_CONSTEXPR int kMPAD = (MV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) { \
        (void)x; \
        return ctx.qs__op_q[(size_t)ctx.col_idx]; \
    } \
    TNX_QKV_MPP_METAL_METHODS(BV, MV, false) \
};

#define TNX_DEFINE_QKV_MPP_F16_LOADER(NAME, BV, MV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kDK = 256; \
    QS_STATIC_CONSTEXPR int kN = 32; \
    QS_STATIC_CONSTEXPR int kBITS = (BV); \
    QS_STATIC_CONSTEXPR int kMPAD = (MV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 x, QS_CONST_REF(CtxT) ctx) { \
        (void)x; \
        return ctx.qs__op_q[(size_t)ctx.col_idx]; \
    } \
    TNX_QKV_MPP_METAL_METHODS(BV, MV, true) \
};

TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M8Bf16Loader, 4, 8)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M16Bf16Loader, 4, 16)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M24Bf16Loader, 4, 24)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M32Bf16Loader, 4, 32)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M40Bf16Loader, 4, 40)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M48Bf16Loader, 4, 48)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB4M56Bf16Loader, 4, 56)

TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M8Bf16Loader, 8, 8)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M16Bf16Loader, 8, 16)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M24Bf16Loader, 8, 24)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M32Bf16Loader, 8, 32)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M40Bf16Loader, 8, 40)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M48Bf16Loader, 8, 48)
TNX_DEFINE_QKV_MPP_BF16_LOADER(AttnQkvMppB8M56Bf16Loader, 8, 56)

TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M8F16Loader, 4, 8)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M16F16Loader, 4, 16)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M24F16Loader, 4, 24)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M32F16Loader, 4, 32)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M40F16Loader, 4, 40)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M48F16Loader, 4, 48)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB4M56F16Loader, 4, 56)

TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M8F16Loader, 8, 8)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M16F16Loader, 8, 16)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M24F16Loader, 8, 24)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M32F16Loader, 8, 32)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M40F16Loader, 8, 40)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M48F16Loader, 8, 48)
TNX_DEFINE_QKV_MPP_F16_LOADER(AttnQkvMppB8M56F16Loader, 8, 56)

#undef TNX_DEFINE_QKV_MPP_BF16_LOADER
#undef TNX_DEFINE_QKV_MPP_F16_LOADER
#undef TNX_QKV_MPP_METAL_METHODS

struct AttnQkvMppPartialStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* m_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_m_out);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* l_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_l_out);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* o_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_o_out);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Packed-KV MPP Attention core (`DK=256`, `N=32`, `TG=256`, `execution_simdgroups<8>`).
/// `Binding::in_t` = `QsChain<AttnNaxTilePrologue | AttnNaxTileF16Prologue, Loader, QsIdentityEpilogue>`.
/// Grid: `(1, h_kv, nsplit)`, TG: `(256, 1, 1)`.
struct AttnQkvMppCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::prologue_t TileOps;
        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::store_t Store;
        typedef typename Loader::ElemT ElemT;

        constexpr int D = Loader::kDK;
        constexpr int N = Loader::kN;
        constexpr int M = Loader::kMPAD;

        const uint tid = qs_tflat;
        const uint hkv = qs_tgid3.y;
        const uint split = qs_tgid3.z;
        const uint nsplit = p.qs__op_nsplit;
        const int Tk = p.qs__op_tk;
        const int gqa_val = is_function_constant_defined(tnx_fc_qkv_gqa) ? tnx_fc_qkv_gqa : p.qs__op_gqa;
        const int tq = is_function_constant_defined(tnx_fc_qkv_tq) ? tnx_fc_qkv_tq : p.qs__op_tq;
        const int gs = is_function_constant_defined(tnx_fc_qkv_gs) ? tnx_fc_qkv_gs : p.qs__op_gs;
        const int mr = gqa_val * tq;
        const float scale = p.qs__op_scale;

        const int pages = (Tk + N - 1) / N;
        const int per = (pages + int(nsplit) - 1) / int(nsplit);
        const int pb = int(split) * per;
        const int pe = min(pages, pb + per);

        const int64_t kq_sh = TileOps::unpack_i64(p.qs__op_kq_sh_lo, p.qs__op_kq_sh_hi);
        const int64_t kq_ss = TileOps::unpack_i64(p.qs__op_kq_ss_lo, p.qs__op_kq_ss_hi);
        const int64_t ks_sh = TileOps::unpack_i64(p.qs__op_ks_sh_lo, p.qs__op_ks_sh_hi);
        const int64_t ks_ss = TileOps::unpack_i64(p.qs__op_ks_ss_lo, p.qs__op_ks_ss_hi);
        const int64_t vq_sh = TileOps::unpack_i64(p.qs__op_vq_sh_lo, p.qs__op_vq_sh_hi);
        const int64_t vq_ss = TileOps::unpack_i64(p.qs__op_vq_ss_lo, p.qs__op_vq_ss_hi);
        const int64_t vs_sh = TileOps::unpack_i64(p.qs__op_vs_sh_lo, p.qs__op_vs_sh_hi);
        const int64_t vs_ss = TileOps::unpack_i64(p.qs__op_vs_ss_lo, p.qs__op_vs_ss_hi);

        // Static threadgroup SRAM layout (16-byte aligned offsets, <= 31,392 B at M=56):
        //   tile[N * D]     : 16,384 B (N=32, D=256, 2 B)
        //   scores[M * N]   : M * 128 B
        //   probs[M * N]    : M * 128 B
        //   rmax[M]         : M * 4 B
        //   rsum[M]         : M * 4 B
        //   pscale[M]       : M * 4 B
        constexpr size_t kTileBytes = size_t(N * D) * sizeof(ElemT);
        constexpr size_t kMatBytes = size_t(M * N) * sizeof(float);
        constexpr size_t kVecBytes = size_t(M) * sizeof(float);
        threadgroup ElemT* tile = reinterpret_cast<threadgroup ElemT*>(smem_raw);
        threadgroup float* scores = reinterpret_cast<threadgroup float*>(smem_raw + kTileBytes);
        threadgroup float* probs = reinterpret_cast<threadgroup float*>(smem_raw + kTileBytes + kMatBytes);
        threadgroup float* rmax = reinterpret_cast<threadgroup float*>(smem_raw + kTileBytes + 2ul * kMatBytes);
        threadgroup float* rsum = reinterpret_cast<threadgroup float*>(smem_raw + kTileBytes + 2ul * kMatBytes + kVecBytes);
        threadgroup float* pscale = reinterpret_cast<threadgroup float*>(smem_raw + kTileBytes + 2ul * kMatBytes + 2ul * kVecBytes);

        if (tid < uint(M)) {
            rmax[tid] = -INFINITY;
            rsum[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<qk_desc, execution_simdgroups<8>> qk;
        matmul2d<pv_desc, execution_simdgroups<8>> pv;

        auto qt = tensor(const_cast<device ElemT*>(Loader::q_ptr(b)) + int64_t(hkv) * M * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
        auto tt = tensor(tile, dextents<int, 2>{D, N}, array<int, 2>{1, D});
        auto st = tensor(scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
        auto pt = tensor(probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});
        auto q0 = qt.template slice<D, M>(0, 0);
        auto t0 = tt.template slice<D, N>(0, 0);
        auto p0 = pt.template slice<N, M>(0, 0);
        auto s0 = st.template slice<N, M>(0, 0);

        // Hoist destination cooperative_tensors outside the page loop (MPP execution_simdgroups<8>).
        auto page_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(t0), float>();
        auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(t0), float>();
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (running.is_valid_element(i)) running[i] = 0.0f;
        }

        for (int page = pb; page < pe; ++page) {
            const int tok0 = page * N;
            Loader::dequant_k_page(b, tile, tid, hkv, tok0, Tk, gs, kq_sh, kq_ss, ks_sh, ks_ss);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            qk.run(q0, t0, page_scores);
            page_scores.store(s0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < uint(M)) {
                const int m = int(tid);
                const int lim = (m < mr) ? (Tk - tq + 1 + (m % tq)) : Tk;
                float lmax = -INFINITY;
                for (int n = 0; n < N; ++n) {
                    if (tok0 + n < lim) lmax = max(lmax, scores[m * N + n] * scale);
                }
                const float prev = rmax[m];
                const float next = max(prev, lmax);
                float lsum = 0.0f;
                for (int n = 0; n < N; ++n) {
                    const float pr = (tok0 + n < lim) ? metal::exp(scores[m * N + n] * scale - next) : 0.0f;
                    probs[m * N + n] = pr;
                    lsum += pr;
                }
                const float sc = (next == -INFINITY || next == prev) ? 1.0f : metal::exp(prev - next);
                pscale[m] = sc;
                rsum[m] = rsum[m] * sc + lsum;
                rmax[m] = next;
            }

            Loader::dequant_v_page(b, tile, tid, hkv, tok0, Tk, gs, vq_sh, vq_ss, vs_sh, vs_ss);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i)) continue;
                const auto c = running.get_multidimensional_index(i);
                running[i] *= pscale[c[1]];
            }
            pv.run(p0, t0, running);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int64_t slot = int64_t(hkv) * int64_t(nsplit) + int64_t(split);
        auto target = tensor(Store::o_out_ptr(b) + slot * M * D, dextents<int, 2>{D, M}, array<int, 2>{1, D});
        running.store(target.template slice<D, M>(0, 0));
        if (tid < uint(M)) {
            Store::m_out_ptr(b)[slot * M + int64_t(tid)] = max(rmax[tid], -1e30f);
            Store::l_out_ptr(b)[slot * M + int64_t(tid)] = rsum[tid];
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TNX_ATTN_QKV_MPP_CORE_QKH_HPP
