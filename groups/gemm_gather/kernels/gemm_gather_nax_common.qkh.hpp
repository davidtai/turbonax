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

constant constexpr uint32_t k_gemm_gather_e4m3_bits[256] = {
    0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u, 0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
    0x3c800000u, 0x3c900000u, 0x3ca00000u, 0x3cb00000u, 0x3cc00000u, 0x3cd00000u, 0x3ce00000u, 0x3cf00000u,
    0x3d000000u, 0x3d100000u, 0x3d200000u, 0x3d300000u, 0x3d400000u, 0x3d500000u, 0x3d600000u, 0x3d700000u,
    0x3d800000u, 0x3d900000u, 0x3da00000u, 0x3db00000u, 0x3dc00000u, 0x3dd00000u, 0x3de00000u, 0x3df00000u,
    0x3e000000u, 0x3e100000u, 0x3e200000u, 0x3e300000u, 0x3e400000u, 0x3e500000u, 0x3e600000u, 0x3e700000u,
    0x3e800000u, 0x3e900000u, 0x3ea00000u, 0x3eb00000u, 0x3ec00000u, 0x3ed00000u, 0x3ee00000u, 0x3ef00000u,
    0x3f000000u, 0x3f100000u, 0x3f200000u, 0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
    0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u, 0x3fc00000u, 0x3fd00000u, 0x3fe00000u, 0x3ff00000u,
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
    0x40800000u, 0x40900000u, 0x40a00000u, 0x40b00000u, 0x40c00000u, 0x40d00000u, 0x40e00000u, 0x40f00000u,
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
    0x41800000u, 0x41900000u, 0x41a00000u, 0x41b00000u, 0x41c00000u, 0x41d00000u, 0x41e00000u, 0x41f00000u,
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
    0x42800000u, 0x42900000u, 0x42a00000u, 0x42b00000u, 0x42c00000u, 0x42d00000u, 0x42e00000u, 0x42f00000u,
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
    0x43800000u, 0x43900000u, 0x43a00000u, 0x43b00000u, 0x43c00000u, 0x43d00000u, 0x43e00000u, 0x7fc00000u,
    0x80000000u, 0xbb000000u, 0xbb800000u, 0xbbc00000u, 0xbc000000u, 0xbc200000u, 0xbc400000u, 0xbc600000u,
    0xbc800000u, 0xbc900000u, 0xbca00000u, 0xbcb00000u, 0xbcc00000u, 0xbcd00000u, 0xbce00000u, 0xbcf00000u,
    0xbd000000u, 0xbd100000u, 0xbd200000u, 0xbd300000u, 0xbd400000u, 0xbd500000u, 0xbd600000u, 0xbd700000u,
    0xbd800000u, 0xbd900000u, 0xbda00000u, 0xbdb00000u, 0xbdc00000u, 0xbdd00000u, 0xbde00000u, 0xbdf00000u,
    0xbe000000u, 0xbe100000u, 0xbe200000u, 0xbe300000u, 0xbe400000u, 0xbe500000u, 0xbe600000u, 0xbe700000u,
    0xbe800000u, 0xbe900000u, 0xbea00000u, 0xbeb00000u, 0xbec00000u, 0xbed00000u, 0xbee00000u, 0xbef00000u,
    0xbf000000u, 0xbf100000u, 0xbf200000u, 0xbf300000u, 0xbf400000u, 0xbf500000u, 0xbf600000u, 0xbf700000u,
    0xbf800000u, 0xbf900000u, 0xbfa00000u, 0xbfb00000u, 0xbfc00000u, 0xbfd00000u, 0xbfe00000u, 0xbff00000u,
    0xc0000000u, 0xc0100000u, 0xc0200000u, 0xc0300000u, 0xc0400000u, 0xc0500000u, 0xc0600000u, 0xc0700000u,
    0xc0800000u, 0xc0900000u, 0xc0a00000u, 0xc0b00000u, 0xc0c00000u, 0xc0d00000u, 0xc0e00000u, 0xc0f00000u,
    0xc1000000u, 0xc1100000u, 0xc1200000u, 0xc1300000u, 0xc1400000u, 0xc1500000u, 0xc1600000u, 0xc1700000u,
    0xc1800000u, 0xc1900000u, 0xc1a00000u, 0xc1b00000u, 0xc1c00000u, 0xc1d00000u, 0xc1e00000u, 0xc1f00000u,
    0xc2000000u, 0xc2100000u, 0xc2200000u, 0xc2300000u, 0xc2400000u, 0xc2500000u, 0xc2600000u, 0xc2700000u,
    0xc2800000u, 0xc2900000u, 0xc2a00000u, 0xc2b00000u, 0xc2c00000u, 0xc2d00000u, 0xc2e00000u, 0xc2f00000u,
    0xc3000000u, 0xc3100000u, 0xc3200000u, 0xc3300000u, 0xc3400000u, 0xc3500000u, 0xc3600000u, 0xc3700000u,
    0xc3800000u, 0xc3900000u, 0xc3a00000u, 0xc3b00000u, 0xc3c00000u, 0xc3d00000u, 0xc3e00000u, 0xffc00000u
};

struct GemmGatherFp4 {
    static QS_DEVICE QS_FORCEINLINE float e4m3_to_float(uint b) {
        return as_type<float>(k_gemm_gather_e4m3_bits[b & 255u]);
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
