// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2023-2026 Apple Inc.
// From MLX mlx/backend/metal/kernels/steel/gemm/nax.h,
// mlx/backend/metal/kernels/fp_quantized_nax.h,
// mlx/backend/metal/kernels/fp8.h, and mlx/backend/metal/kernels/fp4.h
// (MIT License, see LICENSE-MIT and NOTICE),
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

// ── Shared FP4 / FP8 Scale Decoders (register bit-ops, bit-exact with MLX fp4_e2m1 / fp8_e4m3 / fp8_e8m0) ──

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct GemmGatherFp4 {
    static QS_DEVICE QS_FORCEINLINE float e4m3_to_float(uint b) {
        const uint v = b & 0x7Fu;
        return float(as_type<half>(ushort((v << 7) | (((v + 1u) >> 7) << 14) | ((b & 0x80u) << 8)))) * 256.0f;
    }

    static QS_DEVICE QS_FORCEINLINE float e8m0_to_float(uint b) {
        return as_type<float>(b == 0u ? 0x00400000u : (b == 0xFFu ? 0x7FC00000u : (b << 23)));
    }

    template <int GS>
    static QS_DEVICE QS_FORCEINLINE float scale_of(uint b) {
        if constexpr (GS == 16) return e4m3_to_float(b);
        return e8m0_to_float(b);
    }

    static QS_DEVICE QS_FORCEINLINE float e2m1_value(uint c) {
        const float v = float(as_type<half>(ushort((c & 0x7u) << 9))) * 16384.0f;
        return (c & 0x8u) ? -v : v;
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
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            a[i] = A[i];
            b[i] = Bn0[i];
            b[8 + i] = Bn1[i];
            c[i] = Cn0[i];
            c[8 + i] = Cn1[i];
        }
        op.run(a, b, c);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            Cn0[i] = c[i];
            Cn1[i] = c[8 + i];
        }
    }

    template <typename T, typename U, int LD, int STRIDE>
    static QS_DEVICE QS_FORCEINLINE void load_tgp_frag(
        thread metal::vec<T, 8>& dst,
        const threadgroup U* p,
        short2 xy
    ) {
        const threadgroup U* r0 = p + int(xy.y) * LD + int(xy.x) * STRIDE;
        const threadgroup U* r1 = p + int(xy.y + 8) * LD + int(xy.x) * STRIDE;
        if constexpr (STRIDE == 1 && metal::is_same<T, U>::value) {
            const metal::vec<U, 4> v0 = *reinterpret_cast<const threadgroup metal::vec<U, 4>*>(r0);
            const metal::vec<U, 4> v1 = *reinterpret_cast<const threadgroup metal::vec<U, 4>*>(r1);
            dst[0] = v0[0];
            dst[1] = v0[1];
            dst[2] = v0[2];
            dst[3] = v0[3];
            dst[4] = v1[0];
            dst[5] = v1[1];
            dst[6] = v1[2];
            dst[7] = v1[3];
        } else {
            dst[0] = static_cast<T>(r0[0 * STRIDE]);
            dst[1] = static_cast<T>(r0[1 * STRIDE]);
            dst[2] = static_cast<T>(r0[2 * STRIDE]);
            dst[3] = static_cast<T>(r0[3 * STRIDE]);
            dst[4] = static_cast<T>(r1[0 * STRIDE]);
            dst[5] = static_cast<T>(r1[1 * STRIDE]);
            dst[6] = static_cast<T>(r1[2 * STRIDE]);
            dst[7] = static_cast<T>(r1[3 * STRIDE]);
        }
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void load_dev_frag(
        thread metal::vec<T, 8>& dst,
        const device U* p,
        int ld,
        short2 xy
    ) {
        const device U* r0 = p + int(xy.y) * ld + int(xy.x);
        const device U* r1 = p + int(xy.y + 8) * ld + int(xy.x);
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
        const device U* p0 = p + r0 * ld + c0;
        const device U* p1 = p + r1 * ld + c0;
        dst[0] = (r0 < int(lim.y) && c0 + 0 < int(lim.x)) ? static_cast<T>(p0[0]) : T(0);
        dst[1] = (r0 < int(lim.y) && c0 + 1 < int(lim.x)) ? static_cast<T>(p0[1]) : T(0);
        dst[2] = (r0 < int(lim.y) && c0 + 2 < int(lim.x)) ? static_cast<T>(p0[2]) : T(0);
        dst[3] = (r0 < int(lim.y) && c0 + 3 < int(lim.x)) ? static_cast<T>(p0[3]) : T(0);
        dst[4] = (r1 < int(lim.y) && c0 + 0 < int(lim.x)) ? static_cast<T>(p1[0]) : T(0);
        dst[5] = (r1 < int(lim.y) && c0 + 1 < int(lim.x)) ? static_cast<T>(p1[1]) : T(0);
        dst[6] = (r1 < int(lim.y) && c0 + 2 < int(lim.x)) ? static_cast<T>(p1[2]) : T(0);
        dst[7] = (r1 < int(lim.y) && c0 + 3 < int(lim.x)) ? static_cast<T>(p1[3]) : T(0);
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void store_dev_frag(
        const thread metal::vec<T, 8>& src,
        device U* p,
        int ld,
        short2 xy
    ) {
        device U* r0 = p + int(xy.y) * ld + int(xy.x);
        device U* r1 = p + int(xy.y + 8) * ld + int(xy.x);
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
    static QS_DEVICE QS_FORCEINLINE void store_dev_vec4_frag(
        const thread metal::vec<T, 8>& src,
        device U* p,
        int ld,
        short2 xy
    ) {
        device U* r0 = p + int(xy.y) * ld + int(xy.x);
        device U* r1 = p + int(xy.y + 8) * ld + int(xy.x);
        metal::vec<U, 4> v0(static_cast<U>(src[0]), static_cast<U>(src[1]), static_cast<U>(src[2]), static_cast<U>(src[3]));
        metal::vec<U, 4> v1(static_cast<U>(src[4]), static_cast<U>(src[5]), static_cast<U>(src[6]), static_cast<U>(src[7]));
        *reinterpret_cast<device metal::vec<U, 4>*>(r0) = v0;
        *reinterpret_cast<device metal::vec<U, 4>*>(r1) = v1;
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
        device U* p0 = p + r0 * ld + c0;
        device U* p1 = p + r1 * ld + c0;
        if (r0 < int(lim.y)) {
            if (c0 + 0 < int(lim.x)) p0[0] = static_cast<U>(src[0]);
            if (c0 + 1 < int(lim.x)) p0[1] = static_cast<U>(src[1]);
            if (c0 + 2 < int(lim.x)) p0[2] = static_cast<U>(src[2]);
            if (c0 + 3 < int(lim.x)) p0[3] = static_cast<U>(src[3]);
        }
        if (r1 < int(lim.y)) {
            if (c0 + 0 < int(lim.x)) p1[0] = static_cast<U>(src[4]);
            if (c0 + 1 < int(lim.x)) p1[1] = static_cast<U>(src[5]);
            if (c0 + 2 < int(lim.x)) p1[2] = static_cast<U>(src[6]);
            if (c0 + 3 < int(lim.x)) p1[3] = static_cast<U>(src[7]);
        }
    }

    template <typename T, typename U>
    static QS_DEVICE QS_FORCEINLINE void store_dev_safe_vec4_frag(
        const thread metal::vec<T, 8>& src,
        device U* p,
        int ld,
        short2 xy,
        short2 lim
    ) {
        const int r0 = int(xy.y);
        const int r1 = int(xy.y) + 8;
        const int c0 = int(xy.x);
        if (c0 + 4 <= int(lim.x)) {
            if (r0 < int(lim.y)) {
                metal::vec<U, 4> v0(static_cast<U>(src[0]), static_cast<U>(src[1]), static_cast<U>(src[2]), static_cast<U>(src[3]));
                *reinterpret_cast<device metal::vec<U, 4>*>(p + r0 * ld + c0) = v0;
            }
            if (r1 < int(lim.y)) {
                metal::vec<U, 4> v1(static_cast<U>(src[4]), static_cast<U>(src[5]), static_cast<U>(src[6]), static_cast<U>(src[7]));
                *reinterpret_cast<device metal::vec<U, 4>*>(p + r1 * ld + c0) = v1;
            }
        } else {
            store_dev_safe_frag<T, U>(src, p, ld, xy, lim);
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
                    d[IDX], p + (int(r) * 16) * ld + int(c) * 16, ld, xy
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
                    p + (int(r) * 16) * ld + int(c) * 16,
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
                    d[IDX], p + (int(r) * 16) * ld + int(c) * 16, ld, xy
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
    struct StoreDevVec4Rec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* p, int ld, short2 xy) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::store_dev_vec4_frag<T, U>(
                    d[IDX], p + (int(r) * 16) * ld + int(c) * 16, ld, xy
                );
                StoreDevVec4Rec<U, IDX + 1>::run(d, p, ld, xy);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev_vec4(device U* p, int ld) const thread {
        StoreDevVec4Rec<U, 0>::run(data, p, ld, GemmGatherBaseNaxFrag::get_coord());
    }

    template <typename U, short IDX>
    struct StoreDevSafeRec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* p, int ld, short2 xy, short2 dims) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::store_dev_safe_frag<T, U>(
                    d[IDX],
                    p + (int(r) * 16) * ld + int(c) * 16,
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

    template <typename U, short IDX>
    struct StoreDevSafeVec4Rec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* p, int ld, short2 xy, short2 dims) {
            if constexpr (IDX < R * C) {
                constexpr short r = IDX / C;
                constexpr short c = IDX % C;
                GemmGatherBaseNaxFrag::store_dev_safe_vec4_frag<T, U>(
                    d[IDX],
                    p + (int(r) * 16) * ld + int(c) * 16,
                    ld,
                    xy,
                    short2(dims.x - c * 16, dims.y - r * 16)
                );
                StoreDevSafeVec4Rec<U, IDX + 1>::run(d, p, ld, xy, dims);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev_safe_vec4(device U* p, int ld, short2 dims) const thread {
        StoreDevSafeVec4Rec<U, 0>::run(data, p, ld, GemmGatherBaseNaxFrag::get_coord(), dims);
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
