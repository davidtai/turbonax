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
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C], const threadgroup U* src) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                const threadgroup U* p0 = src + r0 * LD + c0 * STRIDE;
                const threadgroup U* p1 = src + (r0 + 8) * LD + c0 * STRIDE;
                if constexpr (STRIDE == 1 && metal::is_same<T, U>::value) {
                    const metal::vec<U, 4> v0 = *reinterpret_cast<const threadgroup metal::vec<U, 4>*>(p0);
                    const metal::vec<U, 4> v1 = *reinterpret_cast<const threadgroup metal::vec<U, 4>*>(p1);
                    d[IDX][0] = v0[0];
                    d[IDX][1] = v0[1];
                    d[IDX][2] = v0[2];
                    d[IDX][3] = v0[3];
                    d[IDX][4] = v1[0];
                    d[IDX][5] = v1[1];
                    d[IDX][6] = v1[2];
                    d[IDX][7] = v1[3];
                } else {
                    d[IDX][0] = static_cast<T>(p0[0 * STRIDE]);
                    d[IDX][1] = static_cast<T>(p0[1 * STRIDE]);
                    d[IDX][2] = static_cast<T>(p0[2 * STRIDE]);
                    d[IDX][3] = static_cast<T>(p0[3 * STRIDE]);
                    d[IDX][4] = static_cast<T>(p1[0 * STRIDE]);
                    d[IDX][5] = static_cast<T>(p1[1 * STRIDE]);
                    d[IDX][6] = static_cast<T>(p1[2 * STRIDE]);
                    d[IDX][7] = static_cast<T>(p1[3 * STRIDE]);
                }
                LoadTgpRec<U, LD, STRIDE, IDX + 1>::run(d, src);
            }
        }
    };

    template <typename U, int LD, int STRIDE>
    QS_DEVICE QS_FORCEINLINE void load_tgp(const threadgroup U* p) thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        LoadTgpRec<U, LD, STRIDE, 0>::run(data, p + int(xy.y) * LD + int(xy.x) * STRIDE);
    }

    template <typename U, short IDX>
    struct LoadDevRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C], const device U* src, int ld) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                const device U* p0 = src + r0 * ld + c0;
                const device U* p1 = src + (r0 + 8) * ld + c0;
                d[IDX][0] = static_cast<T>(p0[0]);
                d[IDX][1] = static_cast<T>(p0[1]);
                d[IDX][2] = static_cast<T>(p0[2]);
                d[IDX][3] = static_cast<T>(p0[3]);
                d[IDX][4] = static_cast<T>(p1[0]);
                d[IDX][5] = static_cast<T>(p1[1]);
                d[IDX][6] = static_cast<T>(p1[2]);
                d[IDX][7] = static_cast<T>(p1[3]);
                LoadDevRec<U, IDX + 1>::run(d, src, ld);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void load_dev(const device U* p, int ld) thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        LoadDevRec<U, 0>::run(data, p + int(xy.y) * ld + int(xy.x), ld);
    }

    template <typename U, short IDX>
    struct LoadDevSafeRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread frag_type (&d)[R * C], const device U* src, int ld, int lx, int ly) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                const device U* p0 = src + r0 * ld + c0;
                const device U* p1 = src + (r0 + 8) * ld + c0;
                d[IDX][0] = (r0 < lx && c0 + 0 < ly) ? static_cast<T>(p0[0]) : T(0);
                d[IDX][1] = (r0 < lx && c0 + 1 < ly) ? static_cast<T>(p0[1]) : T(0);
                d[IDX][2] = (r0 < lx && c0 + 2 < ly) ? static_cast<T>(p0[2]) : T(0);
                d[IDX][3] = (r0 < lx && c0 + 3 < ly) ? static_cast<T>(p0[3]) : T(0);
                d[IDX][4] = (r0 + 8 < lx && c0 + 0 < ly) ? static_cast<T>(p1[0]) : T(0);
                d[IDX][5] = (r0 + 8 < lx && c0 + 1 < ly) ? static_cast<T>(p1[1]) : T(0);
                d[IDX][6] = (r0 + 8 < lx && c0 + 2 < ly) ? static_cast<T>(p1[2]) : T(0);
                d[IDX][7] = (r0 + 8 < lx && c0 + 3 < ly) ? static_cast<T>(p1[3]) : T(0);
                LoadDevSafeRec<U, IDX + 1>::run(d, src, ld, lx, ly);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void load_dev_safe(const device U* p, int ld, short2 dims) thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        LoadDevSafeRec<U, 0>::run(
            data,
            p + int(xy.y) * ld + int(xy.x),
            ld,
            int(dims.y) - int(xy.y),
            int(dims.x) - int(xy.x)
        );
    }

    template <typename U, short IDX>
    struct StoreDevRec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* dst, int ld) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                device U* p0 = dst + r0 * ld + c0;
                device U* p1 = dst + (r0 + 8) * ld + c0;
                p0[0] = static_cast<U>(d[IDX][0]);
                p0[1] = static_cast<U>(d[IDX][1]);
                p0[2] = static_cast<U>(d[IDX][2]);
                p0[3] = static_cast<U>(d[IDX][3]);
                p1[0] = static_cast<U>(d[IDX][4]);
                p1[1] = static_cast<U>(d[IDX][5]);
                p1[2] = static_cast<U>(d[IDX][6]);
                p1[3] = static_cast<U>(d[IDX][7]);
                StoreDevRec<U, IDX + 1>::run(d, dst, ld);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev(device U* p, int ld) const thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        StoreDevRec<U, 0>::run(data, p + int(xy.y) * ld + int(xy.x), ld);
    }

    template <typename U, short IDX>
    struct StoreDevVec4Rec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* dst, int ld) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                device U* p0 = dst + r0 * ld + c0;
                device U* p1 = dst + (r0 + 8) * ld + c0;
                metal::vec<U, 4> v0(static_cast<U>(d[IDX][0]), static_cast<U>(d[IDX][1]), static_cast<U>(d[IDX][2]), static_cast<U>(d[IDX][3]));
                metal::vec<U, 4> v1(static_cast<U>(d[IDX][4]), static_cast<U>(d[IDX][5]), static_cast<U>(d[IDX][6]), static_cast<U>(d[IDX][7]));
                *reinterpret_cast<device metal::vec<U, 4>*>(p0) = v0;
                *reinterpret_cast<device metal::vec<U, 4>*>(p1) = v1;
                StoreDevVec4Rec<U, IDX + 1>::run(d, dst, ld);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev_vec4(device U* p, int ld) const thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        StoreDevVec4Rec<U, 0>::run(data, p + int(xy.y) * ld + int(xy.x), ld);
    }

    template <typename U, short IDX>
    struct StoreDevSafeRec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* dst, int ld, int lx, int ly) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                device U* p0 = dst + r0 * ld + c0;
                device U* p1 = dst + (r0 + 8) * ld + c0;
                if (r0 < lx) {
                    if (c0 + 0 < ly) p0[0] = static_cast<U>(d[IDX][0]);
                    if (c0 + 1 < ly) p0[1] = static_cast<U>(d[IDX][1]);
                    if (c0 + 2 < ly) p0[2] = static_cast<U>(d[IDX][2]);
                    if (c0 + 3 < ly) p0[3] = static_cast<U>(d[IDX][3]);
                }
                if (r0 + 8 < lx) {
                    if (c0 + 0 < ly) p1[0] = static_cast<U>(d[IDX][4]);
                    if (c0 + 1 < ly) p1[1] = static_cast<U>(d[IDX][5]);
                    if (c0 + 2 < ly) p1[2] = static_cast<U>(d[IDX][6]);
                    if (c0 + 3 < ly) p1[3] = static_cast<U>(d[IDX][7]);
                }
                StoreDevSafeRec<U, IDX + 1>::run(d, dst, ld, lx, ly);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev_safe(device U* p, int ld, short2 dims) const thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        StoreDevSafeRec<U, 0>::run(
            data,
            p + int(xy.y) * ld + int(xy.x),
            ld,
            int(dims.y) - int(xy.y),
            int(dims.x) - int(xy.x)
        );
    }

    template <typename U, short IDX>
    struct StoreDevSafeVec4Rec {
        static QS_DEVICE QS_FORCEINLINE void run(const thread frag_type (&d)[R * C], device U* dst, int ld, int lx, int ly) {
            if constexpr (IDX < R * C) {
                constexpr int r0 = (IDX / C) * 16;
                constexpr int c0 = (IDX % C) * 16;
                device U* p0 = dst + r0 * ld + c0;
                device U* p1 = dst + (r0 + 8) * ld + c0;
                if (c0 + 4 <= ly) {
                    if (r0 < lx) {
                        metal::vec<U, 4> v0(static_cast<U>(d[IDX][0]), static_cast<U>(d[IDX][1]), static_cast<U>(d[IDX][2]), static_cast<U>(d[IDX][3]));
                        *reinterpret_cast<device metal::vec<U, 4>*>(p0) = v0;
                    }
                    if (r0 + 8 < lx) {
                        metal::vec<U, 4> v1(static_cast<U>(d[IDX][4]), static_cast<U>(d[IDX][5]), static_cast<U>(d[IDX][6]), static_cast<U>(d[IDX][7]));
                        *reinterpret_cast<device metal::vec<U, 4>*>(p1) = v1;
                    }
                } else {
                    if (r0 < lx) {
                        if (c0 + 0 < ly) p0[0] = static_cast<U>(d[IDX][0]);
                        if (c0 + 1 < ly) p0[1] = static_cast<U>(d[IDX][1]);
                        if (c0 + 2 < ly) p0[2] = static_cast<U>(d[IDX][2]);
                        if (c0 + 3 < ly) p0[3] = static_cast<U>(d[IDX][3]);
                    }
                    if (r0 + 8 < lx) {
                        if (c0 + 0 < ly) p1[0] = static_cast<U>(d[IDX][4]);
                        if (c0 + 1 < ly) p1[1] = static_cast<U>(d[IDX][5]);
                        if (c0 + 2 < ly) p1[2] = static_cast<U>(d[IDX][6]);
                        if (c0 + 3 < ly) p1[3] = static_cast<U>(d[IDX][7]);
                    }
                }
                StoreDevSafeVec4Rec<U, IDX + 1>::run(d, dst, ld, lx, ly);
            }
        }
    };

    template <typename U>
    QS_DEVICE QS_FORCEINLINE void store_dev_safe_vec4(device U* p, int ld, short2 dims) const thread {
        const short2 xy = GemmGatherBaseNaxFrag::get_coord();
        StoreDevSafeVec4Rec<U, 0>::run(
            data,
            p + int(xy.y) * ld + int(xy.x),
            ld,
            int(dims.y) - int(xy.y),
            int(dims.x) - int(xy.x)
        );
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
