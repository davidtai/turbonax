// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2025-2026 Apple Inc.
// From MLX mlx/backend/metal/kernels/steel/gemm/nax.h and
// mlx/backend/metal/kernels/fp_quantized_nax.h (MIT License, see LICENSE-MIT and NOTICE),
// adapted into shared KGDAG Metal 4.0 NAX primitives for `groups/gemm_gather/`.
//
// Zero-alloca design: every tile-fragment loop is unrolled at C++ template level so
// `GemmGatherNaxTile<T, R, C>::data[]` is indexed strictly by compile-time constants and
// promoted to pure SSA registers by LLVM SROA before AGX backend codegen.

#ifndef QS_GEMM_GATHER_NAX_COMMON_QKH_HPP
#define QS_GEMM_GATHER_NAX_COMMON_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

// ── Shared FP4 / FP8 Scale Decoders (bit-exact match with MLX fp4_e2m1 / fp8_e4m3 / fp8_e8m0) ──

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant constexpr float k_gemm_gather_e2m1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

struct GemmGatherFp4 {
    static QS_DEVICE QS_FORCEINLINE float e4m3_to_float(uint b) {
        const uint s = (b & 0x80u) << 24;
        const uint e = (b >> 3) & 0xfu;
        const uint m = b & 0x7u;
        if (e == 15u && m == 7u) return as_type<float>(s | 0x7fc00000u);
        if (e == 0u) {
            if (m == 0u) return as_type<float>(s);
            const int lz = 2 - int(31u - metal::clz(m));
            const uint ne = uint(121 - 3 - lz);
            const uint nm = (m << uint(lz + 1)) & 0x7u;
            return as_type<float>(s | (ne << 23) | (nm << 20));
        }
        return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
    }

    static QS_DEVICE QS_FORCEINLINE float e8m0_to_float(uint b) {
        if (b == 0xffu) return as_type<float>(0x7fc00000u);
        if (b == 0u) return as_type<float>(0x00400000u);
        return as_type<float>(b << 23);
    }

    template <int GS>
    static QS_DEVICE QS_FORCEINLINE float scale_of(uint b) {
        if constexpr (GS == 16) return e4m3_to_float(b);
        return e8m0_to_float(b);
    }

    static QS_DEVICE QS_FORCEINLINE float e2m1_value(uint c) {
        return k_gemm_gather_e2m1[c & 15u];
    }
};

// ── Shared MLX Steel NAX 16x32x16 Fragment & Tile Primitives (zero-alloca template unroll) ──

struct GemmGatherBaseNaxFrag {
    static constant constexpr const short kFragRows = 16;
    static constant constexpr const short kFragCols = 16;
    static constant constexpr const short kElemsPerFrag = 8;

    static QS_DEVICE QS_FORCEINLINE short2 get_coord() {
        const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
        const short qid = short(lane >> 2);
        return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
    }

    template <typename CType, typename AType, typename BType, bool ta = false, bool tb = false>
    static QS_DEVICE QS_FORCEINLINE void mma(
        thread metal::vec<CType, 8>& Cn0,
        thread metal::vec<CType, 8>& Cn1,
        const thread metal::vec<AType, 8>& A,
        metal::bool_constant<ta>,
        const thread metal::vec<BType, 8>& Bn0,
        const thread metal::vec<BType, 8>& Bn1,
        metal::bool_constant<tb>
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, ta, tb, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto a = op.template get_left_input_cooperative_tensor<AType, BType, CType>();
        auto b = op.template get_right_input_cooperative_tensor<AType, BType, CType>();
        auto c = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,
            metal::remove_addrspace_t<decltype(b)>,
            CType
        >();
        a[0] = A[0]; a[1] = A[1]; a[2] = A[2]; a[3] = A[3];
        a[4] = A[4]; a[5] = A[5]; a[6] = A[6]; a[7] = A[7];
        b[0] = Bn0[0]; b[1] = Bn0[1]; b[2] = Bn0[2]; b[3] = Bn0[3];
        b[4] = Bn0[4]; b[5] = Bn0[5]; b[6] = Bn0[6]; b[7] = Bn0[7];
        b[8] = Bn1[0]; b[9] = Bn1[1]; b[10] = Bn1[2]; b[11] = Bn1[3];
        b[12] = Bn1[4]; b[13] = Bn1[5]; b[14] = Bn1[6]; b[15] = Bn1[7];
        c[0] = Cn0[0]; c[1] = Cn0[1]; c[2] = Cn0[2]; c[3] = Cn0[3];
        c[4] = Cn0[4]; c[5] = Cn0[5]; c[6] = Cn0[6]; c[7] = Cn0[7];
        c[8] = Cn1[0]; c[9] = Cn1[1]; c[10] = Cn1[2]; c[11] = Cn1[3];
        c[12] = Cn1[4]; c[13] = Cn1[5]; c[14] = Cn1[6]; c[15] = Cn1[7];
        op.run(a, b, c);
        Cn0[0] = c[0]; Cn0[1] = c[1]; Cn0[2] = c[2]; Cn0[3] = c[3];
        Cn0[4] = c[4]; Cn0[5] = c[5]; Cn0[6] = c[6]; Cn0[7] = c[7];
        Cn1[0] = c[8]; Cn1[1] = c[9]; Cn1[2] = c[10]; Cn1[3] = c[11];
        Cn1[4] = c[12]; Cn1[5] = c[13]; Cn1[6] = c[14]; Cn1[7] = c[15];
    }

    template <typename T, typename U, int LD, int STRIDE>
    static QS_DEVICE QS_FORCEINLINE void load_tgp_frag(
        thread metal::vec<T, 8>& dst,
        const threadgroup U* p,
        short2 xy
    ) {
        const threadgroup U* r0 = p + int(xy.y) * LD + int(xy.x) * STRIDE;
        const threadgroup U* r1 = p + int(xy.y + 8) * LD + int(xy.x) * STRIDE;
        dst[0] = static_cast<T>(r0[0 * STRIDE]);
        dst[1] = static_cast<T>(r0[1 * STRIDE]);
        dst[2] = static_cast<T>(r0[2 * STRIDE]);
        dst[3] = static_cast<T>(r0[3 * STRIDE]);
        dst[4] = static_cast<T>(r1[0 * STRIDE]);
        dst[5] = static_cast<T>(r1[1 * STRIDE]);
        dst[6] = static_cast<T>(r1[2 * STRIDE]);
        dst[7] = static_cast<T>(r1[3 * STRIDE]);
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void load_dev_frag(
        thread metal::vec<T, 8>& dst,
        const device U* p,
        int ld,
        short2 xy
    ) {
        const device U* r0 = p + size_t(xy.y) * size_t(ld) + size_t(xy.x);
        const device U* r1 = p + size_t(xy.y + 8) * size_t(ld) + size_t(xy.x);
        dst[0] = static_cast<T>(r0[0]);
        dst[1] = static_cast<T>(r0[1]);
        dst[2] = static_cast<T>(r0[2]);
        dst[3] = static_cast<T>(r0[3]);
        dst[4] = static_cast<T>(r1[0]);
        dst[5] = static_cast<T>(r1[1]);
        dst[6] = static_cast<T>(r1[2]);
        dst[7] = static_cast<T>(r1[3]);
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void load_dev_safe_frag(
        thread metal::vec<T, 8>& dst,
        const device U* p,
        int ld,
        short2 xy,
        short2 lim
    ) {
        const int r0 = int(xy.y);
        const int r1 = int(xy.y) + 8;
        const int c0 = int(xy.x);
        dst[0] = (r0 < int(lim.y) && c0 + 0 < int(lim.x)) ? static_cast<T>(p[size_t(r0) * size_t(ld) + size_t(c0 + 0)]) : T(0);
        dst[1] = (r0 < int(lim.y) && c0 + 1 < int(lim.x)) ? static_cast<T>(p[size_t(r0) * size_t(ld) + size_t(c0 + 1)]) : T(0);
        dst[2] = (r0 < int(lim.y) && c0 + 2 < int(lim.x)) ? static_cast<T>(p[size_t(r0) * size_t(ld) + size_t(c0 + 2)]) : T(0);
        dst[3] = (r0 < int(lim.y) && c0 + 3 < int(lim.x)) ? static_cast<T>(p[size_t(r0) * size_t(ld) + size_t(c0 + 3)]) : T(0);
        dst[4] = (r1 < int(lim.y) && c0 + 0 < int(lim.x)) ? static_cast<T>(p[size_t(r1) * size_t(ld) + size_t(c0 + 0)]) : T(0);
        dst[5] = (r1 < int(lim.y) && c0 + 1 < int(lim.x)) ? static_cast<T>(p[size_t(r1) * size_t(ld) + size_t(c0 + 1)]) : T(0);
        dst[6] = (r1 < int(lim.y) && c0 + 2 < int(lim.x)) ? static_cast<T>(p[size_t(r1) * size_t(ld) + size_t(c0 + 2)]) : T(0);
        dst[7] = (r1 < int(lim.y) && c0 + 3 < int(lim.x)) ? static_cast<T>(p[size_t(r1) * size_t(ld) + size_t(c0 + 3)]) : T(0);
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void store_dev_frag(
        const thread metal::vec<T, 8>& src,
        device U* p,
        int ld,
        short2 xy
    ) {
        device U* r0 = p + size_t(xy.y) * size_t(ld) + size_t(xy.x);
        device U* r1 = p + size_t(xy.y + 8) * size_t(ld) + size_t(xy.x);
        r0[0] = static_cast<U>(src[0]);
        r0[1] = static_cast<U>(src[1]);
        r0[2] = static_cast<U>(src[2]);
        r0[3] = static_cast<U>(src[3]);
        r1[0] = static_cast<U>(src[4]);
        r1[1] = static_cast<U>(src[5]);
        r1[2] = static_cast<U>(src[6]);
        r1[3] = static_cast<U>(src[7]);
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void store_dev_safe_frag(
        const thread metal::vec<T, 8>& src,
        device U* p,
        int ld,
        short2 xy,
        short2 lim
    ) {
        const int r0 = int(xy.y);
        const int r1 = int(xy.y) + 8;
        const int c0 = int(xy.x);
        if (r0 < int(lim.y)) {
            if (c0 + 0 < int(lim.x)) p[size_t(r0) * size_t(ld) + size_t(c0 + 0)] = static_cast<U>(src[0]);
            if (c0 + 1 < int(lim.x)) p[size_t(r0) * size_t(ld) + size_t(c0 + 1)] = static_cast<U>(src[1]);
            if (c0 + 2 < int(lim.x)) p[size_t(r0) * size_t(ld) + size_t(c0 + 2)] = static_cast<U>(src[2]);
            if (c0 + 3 < int(lim.x)) p[size_t(r0) * size_t(ld) + size_t(c0 + 3)] = static_cast<U>(src[3]);
        }
        if (r1 < int(lim.y)) {
            if (c0 + 0 < int(lim.x)) p[size_t(r1) * size_t(ld) + size_t(c0 + 0)] = static_cast<U>(src[4]);
            if (c0 + 1 < int(lim.x)) p[size_t(r1) * size_t(ld) + size_t(c0 + 1)] = static_cast<U>(src[5]);
            if (c0 + 2 < int(lim.x)) p[size_t(r1) * size_t(ld) + size_t(c0 + 2)] = static_cast<U>(src[6]);
            if (c0 + 3 < int(lim.x)) p[size_t(r1) * size_t(ld) + size_t(c0 + 3)] = static_cast<U>(src[7]);
        }
    }
};

template <typename T, short R, short C>
struct GemmGatherNaxTile {
    using frag_type = metal::vec<T, 8>;
    static constant constexpr const short kTileRows = R;
    static constant constexpr const short kTileCols = C;
    static constant constexpr const short kNumFrags = R * C;
    static constant constexpr const short kElemsPerFrag = 8;

    frag_type data[R * C];

    template <short RR, short CC>
    QS_DEVICE QS_FORCEINLINE thread frag_type& frag() thread {
        return data[RR * C + CC];
    }

    template <short RR, short CC>
    QS_DEVICE QS_FORCEINLINE const thread frag_type& frag() const thread {
        return data[RR * C + CC];
    }

    QS_DEVICE QS_FORCEINLINE thread frag_type& frag_at(short r, short c) thread {
        return data[r * C + c];
    }

    QS_DEVICE QS_FORCEINLINE const thread frag_type& frag_at(short r, short c) const thread {
        return data[r * C + c];
    }

    template <short I, short N>
    struct ClearRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C]) {
            if constexpr (I < N) {
                d[I] = frag_type(0);
                ClearRec<I + 1, N>::run(d);
            }
        }
    };

    QS_DEVICE QS_FORCEINLINE void clear() thread {
        ClearRec<0, R * C>::run(data);
    }

    template <typename U, int LD, int STRIDE, short IDX>
    struct LoadTgpRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C], const threadgroup U* p, short2 xy) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::load_tgp_frag<T, U, LD, STRIDE>(
                    d[IDX], p + (int(r) * 16) * LD + (int(c) * 16) * STRIDE, xy
                );
                LoadTgpRec<U, LD, STRIDE, IDX + 1>::run(d, p, xy);
            }
        }
    };

    template <typename U, int LD, int STRIDE>
    QS_DEVICE QS_FORCEINLINE void load_tgp(const threadgroup U* p) thread {
        LoadTgpRec<U, LD, STRIDE, 0>::run(data, p, GemmGatherBaseNaxFrag::get_coord());
    }

    template <typename U, short IDX>
    struct LoadDevRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C], const device U* p, int ld, short2 xy) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::load_dev_frag<T, U>(
                    d[IDX], p + size_t(int(r) * 16) * size_t(ld) + size_t(int(c) * 16), ld, xy
                );
                LoadDevRec<U, IDX + 1>::run(d, p, ld, xy);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void load_dev(const device U* p, int ld) thread {
        LoadDevRec<U, 0>::run(data, p, ld, GemmGatherBaseNaxFrag::get_coord());
    }

    template <typename U, short IDX>
    struct LoadDevSafeRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C], const device U* p, int ld, short2 xy, short2 dims) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::load_dev_safe_frag<T, U>(
                    d[IDX],
                    p + size_t(int(r) * 16) * size_t(ld) + size_t(int(c) * 16),
                    ld,
                    xy,
                    short2(dims.x - c * 16, dims.y - r * 16)
                );
                LoadDevSafeRec<U, IDX + 1>::run(d, p, ld, xy, dims);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void load_dev_safe(const device U* p, int ld, short2 dims) thread {
        LoadDevSafeRec<U, 0>::run(data, p, ld, GemmGatherBaseNaxFrag::get_coord(), dims);
    }

    template <typename U, short IDX>
    struct StoreDevRec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* p, int ld, short2 xy) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::store_dev_frag<T, U>(
                    d[IDX], p + size_t(int(r) * 16) * size_t(ld) + size_t(int(c) * 16), ld, xy
                );
                StoreDevRec<U, IDX + 1>::run(d, p, ld, xy);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev(device U* p, int ld) const thread {
        StoreDevRec<U, 0>::run(data, p, ld, GemmGatherBaseNaxFrag::get_coord());
    }

    template <typename U, short IDX>
    struct StoreDevSafeRec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* p, int ld, short2 xy, short2 dims) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::store_dev_safe_frag<T, U>(
                    d[IDX],
                    p + size_t(int(r) * 16) * size_t(ld) + size_t(int(c) * 16),
                    ld,
                    xy,
                    short2(dims.x - c * 16, dims.y - r * 16)
                );
                StoreDevSafeRec<U, IDX + 1>::run(d, p, ld, xy, dims);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev_safe(device U* p, int ld, short2 dims) const thread {
        StoreDevSafeRec<U, 0>::run(data, p, ld, GemmGatherBaseNaxFrag::get_coord(), dims);
    }
};

struct GemmGatherNaxOps {
    template <typename C, typename A, typename B, short M, short N, short K>
    struct MatmadRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread C& d, thread const A& a, thread const B& b) {
            if constexpr (M < C::kTileRows) {
                if constexpr (N < C::kTileCols) {
                    if constexpr (K < A::kTileCols) {
                        GemmGatherBaseNaxFrag::mma(
                            d.template frag<M, N>(),
                            d.template frag<M, N + 1>(),
                            a.template frag<M, K>(),
                            metal::bool_constant<false>{},
                            b.template frag<N, K>(),
                            b.template frag<N + 1, K>(),
                            metal::bool_constant<true>{}
                        );
                        MatmadRec<C, A, B, M, N, K + 1>::run(d, a, b);
                    } else {
                        MatmadRec<C, A, B, M, N + 2, 0>::run(d, a, b);
                    }
                } else {
                    MatmadRec<C, A, B, M + 1, 0, 0>::run(d, a, b);
                }
            }
        }
    };

    template <typename C, typename A, typename B, bool ta, bool tb>
    static QS_DEVICE QS_FORCEINLINE void tile_matmad(
        thread C& d,
        thread const A& a,
        metal::bool_constant<ta>,
        thread const B& b,
        metal::bool_constant<tb>
    ) {
        static_assert(!ta && tb && C::kTileCols % 2 == 0, "GemmGatherNaxOps requires NT tile with even column frags");
        MatmadRec<C, A, B, 0, 0, 0>::run(d, a, b);
    }
};
#endif

} // namespace qs_hooks

#endif // QS_GEMM_GATHER_NAX_COMMON_QKH_HPP
