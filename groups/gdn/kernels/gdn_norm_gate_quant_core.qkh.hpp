// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN Prefill Norm-Gate-Quant Core (`GdnNormGateQuantCore`) and hooks.
//
// Fused prefill GDN epilogue:
//   per-head RMSNorm(128) * norm_w * sigmoid(z) -> SplitMix64 -> FWHT-256 -> B256F INT8 quant
//   (`y [1, M, 32, 128] bf16`, `z_buf [1, M, 12288] bf16` at `Z_OFF=8192`, `norm_w [128] bf16`
//    -> `xq [M, 4096] i8`, `xs [16, M] f32`).
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 3`,
// `tnx_gdn_norm_gate_quant_prefill`, `HV=32, Z_OFF=8192, Z_STRIDE=12288, EPS_BITS=897988541,
// NGQ_FAST=0, ROWS_PER_SG in {1, 4}`). Zero threadgroup memory (`smem_bytes() == 0`), zero
// barriers, strictly zero private stack allocas (8 scalar SSA lanes `v0..v7` + `yf0..yf7`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`GdnNormGateQuantRps1Loader` / `GdnNormGateQuantRps4Loader`):
//                         loads `norm_w` once and `y`/`z_buf` rows with next-row prefetch
//   - `Binding::store_t` (`GdnB256fI8Store`): writes `xq` (`uint2`) and `xs` (`float`)
//
// Grid: `(HV / 2, ceilDiv(M_ROWS, 8 * ROWS_PER_SG), 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_GDN_NORM_GATE_QUANT_CORE_QKH_HPP
#define QS_GDN_NORM_GATE_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HV) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_Z_OFF) || !defined(TNX_GDN_Z_STRIDE) || !defined(TNX_GDN_EPS_BITS) || !defined(TNX_GDN_FWHT_BLOCK)
#error "TNX_GDN_{HV,DV,Z_OFF,Z_STRIDE,EPS_BITS,FWHT_BLOCK} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HV >= 2 && (TNX_GDN_HV % 2) == 0, "GdnNormGateQuantCore requires even HV >= 2");
static_assert(TNX_GDN_DV == 128 && TNX_GDN_FWHT_BLOCK == 256, "GdnNormGateQuantCore requires DV == 128 and FWHT_BLOCK == 256");
static_assert((TNX_GDN_Z_OFF % 8) == 0 && (TNX_GDN_Z_STRIDE % 8) == 0, "GdnNormGateQuantCore uint4 z_buf loads require Z_OFF % 8 == 0 and Z_STRIDE % 8 == 0");
static_assert(TNX_GDN_Z_OFF + TNX_GDN_HV * TNX_GDN_DV <= TNX_GDN_Z_STRIDE, "GdnNormGateQuantCore requires Z_OFF + HV*DV <= Z_STRIDE");

namespace qs_hooks {

template <int RowsPerSg>
struct GdnNormGateQuantLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kZOff = TNX_GDN_Z_OFF;
    QS_STATIC_CONSTEXPR int kZStride = TNX_GDN_Z_STRIDE;
    QS_STATIC_CONSTEXPR qs_u32 kEpsBits = TNX_GDN_EPS_BITS;
    QS_STATIC_CONSTEXPR int kRowsPerSg = RowsPerSg;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)(kHv * 128) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadNormW(
        QS_CONST_REF(Bindings) b,
        uint d_base,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const uint4 nwu = *reinterpret_cast<const device uint4*>(norm_w + d_base);
        nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
        nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadYZ(
        QS_CONST_REF(Bindings) b,
        int row,
        int h,
        uint d_base,
        thread metal::vec<bfloat, 4>& y0,
        thread metal::vec<bfloat, 4>& y1,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1
    ) {
        const device bfloat* y = reinterpret_cast<const device bfloat*>(b.qs__op_y);
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf);
        const size_t y_off = (size_t(row) * size_t(kHv) + size_t(h)) * size_t(TNX_GDN_DV) + size_t(d_base);
        const size_t z_off = size_t(row) * size_t(kZStride) + size_t(kZOff) + size_t(h) * size_t(TNX_GDN_DV) + size_t(d_base);
        const uint4 yu = *reinterpret_cast<const device uint4*>(y + y_off);
        y0 = as_type<metal::vec<bfloat, 4>>(yu.xy);
        y1 = as_type<metal::vec<bfloat, 4>>(yu.zw);
        const uint4 zu = *reinterpret_cast<const device uint4*>(z_buf + z_off);
        z0 = as_type<metal::vec<bfloat, 4>>(zu.xy);
        z1 = as_type<metal::vec<bfloat, 4>>(zu.zw);
    }
#endif
};

struct GdnNormGateQuantRps1Loader {
    typedef GdnNormGateQuantLoader<1> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnNormGateQuantRps4Loader {
    typedef GdnNormGateQuantLoader<4> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnB256fI8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float r = (v >= 0.0f) ? (float)(int)(v + 0.5f) : (float)(int)(v - 0.5f);
        const float c = (r < -127.0f) ? -127.0f : ((r > 127.0f) ? 127.0f : r);
        const qs_i8 q = (qs_i8)(int)c;
        ctx.qs__op_xq[(size_t)ctx.row_idx * 4096u + (size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeRow8(
        QS_CONST_REF(Bindings) b,
        int m,
        int m_rows,
        int blk,
        int hv,
        size_t k_blk,
        uint lane,
        char4 q0,
        char4 q1,
        float sv
    ) {
        device char* xq = reinterpret_cast<device char*>(b.qs__op_xq);
        device float* xs = reinterpret_cast<device float*>(b.qs__op_xs);
        const size_t out_off = size_t(m) * size_t(hv * TNX_GDN_DV) + k_blk;
        *reinterpret_cast<device uint2*>(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) {
            xs[size_t(blk) * size_t(m_rows) + size_t(m)] = sv;
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_ngq_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_ngq_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnNormGateQuantCore {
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
        typedef typename Binding::in_t::Impl InLoader;
        typedef typename qs_gdn_ngq_unwrap_store<typename Binding::store_t>::type Store;

        constexpr int HV = InLoader::kHv;
        constexpr int ROWS_PER_SG = InLoader::kRowsPerSg;
        static_assert(ROWS_PER_SG >= 1 && ROWS_PER_SG <= 8, "GdnNormGateQuantCore requires ROWS_PER_SG in [1, 8]");
        const int M_ROWS = (int)p.qs__op_m_rows;
        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const int blk = (int)QS_BLOCK_IDX_X();

        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;
        const int h = blk * 2 + int(half_sg);
        const uint d_base = sub * 8u;
        const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
        const float eps = as_type<float>(InLoader::kEpsBits);
        const uint smask = tnx_sign_mask8(k_blk);

        metal::vec<bfloat, 4> nw0, nw1;
        InLoader::loadNormW(b, d_base, nw0, nw1);

        const int m_base = (int)QS_BLOCK_IDX_Y() * (8 * ROWS_PER_SG) + int(sgid);
        if (m_base >= M_ROWS) return;

        metal::vec<bfloat, 4> y0, y1, z0, z1;
        InLoader::loadYZ(b, m_base, h, d_base, y0, y1, z0, z1);

        for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
            const int m = m_base + rr * 8;
            if (m >= M_ROWS) break;

            const float yf0 = float(y0[0]); const float yf4 = float(y1[0]);
            const float yf1 = float(y0[1]); const float yf5 = float(y1[1]);
            const float yf2 = float(y0[2]); const float yf6 = float(y1[2]);
            const float yf3 = float(y0[3]); const float yf7 = float(y1[3]);

            float sum_sq = 0.0f;
            sum_sq = metal::fma(yf0, yf0, sum_sq);
            sum_sq = metal::fma(yf4, yf4, sum_sq);
            sum_sq = metal::fma(yf1, yf1, sum_sq);
            sum_sq = metal::fma(yf5, yf5, sum_sq);
            sum_sq = metal::fma(yf2, yf2, sum_sq);
            sum_sq = metal::fma(yf6, yf6, sum_sq);
            sum_sq = metal::fma(yf3, yf3, sum_sq);
            sum_sq = metal::fma(yf7, yf7, sum_sq);

            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(1));
            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(2));
            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(4));
            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(8));

            const float inv_rms = metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps));

            auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
                const float n = float(bfloat(yv * inv_rms)) * float(nwv);
                const float g = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(zv)));
                const float prod = float(bfloat(n * g));
                return (((smask >> bit) & 1u) != 0u) ? -prod : prod;
            };

            float v0 = lane_val(yf0, nw0[0], z0[0], 0u);
            float v4 = lane_val(yf4, nw1[0], z1[0], 4u);
            float v1 = lane_val(yf1, nw0[1], z0[1], 1u);
            float v5 = lane_val(yf5, nw1[1], z1[1], 5u);
            float v2 = lane_val(yf2, nw0[2], z0[2], 2u);
            float v6 = lane_val(yf6, nw1[2], z1[2], 6u);
            float v3 = lane_val(yf3, nw0[3], z0[3], 3u);
            float v7 = lane_val(yf7, nw1[3], z1[3], 7u);

            // Prefetch next row before FWHT shuffles so DRAM fetch overlaps with SIMD shuffles.
            const bool has_nxt = (rr + 1 < ROWS_PER_SG && m + 8 < M_ROWS);
            metal::vec<bfloat, 4> y0_nxt = metal::vec<bfloat, 4>(bfloat(0));
            metal::vec<bfloat, 4> y1_nxt = metal::vec<bfloat, 4>(bfloat(0));
            metal::vec<bfloat, 4> z0_nxt = metal::vec<bfloat, 4>(bfloat(0));
            metal::vec<bfloat, 4> z1_nxt = metal::vec<bfloat, 4>(bfloat(0));
            if (has_nxt) {
                InLoader::loadYZ(b, m + 8, h, d_base, y0_nxt, y1_nxt, z0_nxt, z1_nxt);
            }

            // Exact TNX_FWHT256: 3 local stages + 5 shuffle stages + * 0.0625f
            {
                const float t0 = v0 + v1; const float t1 = v0 - v1;
                const float t2 = v2 + v3; const float t3 = v2 - v3;
                const float t4 = v4 + v5; const float t5 = v4 - v5;
                const float t6 = v6 + v7; const float t7 = v6 - v7;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
            {
                const float t0 = v0 + v2; const float t2 = v0 - v2;
                const float t1 = v1 + v3; const float t3 = v1 - v3;
                const float t4 = v4 + v6; const float t6 = v4 - v6;
                const float t5 = v5 + v7; const float t7 = v5 - v7;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
            {
                const float t0 = v0 + v4; const float t4 = v0 - v4;
                const float t1 = v1 + v5; const float t5 = v1 - v5;
                const float t2 = v2 + v6; const float t6 = v2 - v6;
                const float t3 = v3 + v7; const float t7 = v3 - v7;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
            auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
                const bool hi = (lane & uint(lb)) != 0u;
                const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
                const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
                const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
                const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
                const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4);
                const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5);
                const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6);
                const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7);
            };
            shuf_stage(1u);
            shuf_stage(2u);
            shuf_stage(4u);
            shuf_stage(8u);
            shuf_stage(16u);

            v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
            v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;

            float amax = 0.0f;
            amax = metal::fast::max(amax, metal::fast::abs(v0));
            amax = metal::fast::max(amax, metal::fast::abs(v1));
            amax = metal::fast::max(amax, metal::fast::abs(v2));
            amax = metal::fast::max(amax, metal::fast::abs(v3));
            amax = metal::fast::max(amax, metal::fast::abs(v4));
            amax = metal::fast::max(amax, metal::fast::abs(v5));
            amax = metal::fast::max(amax, metal::fast::abs(v6));
            amax = metal::fast::max(amax, metal::fast::abs(v7));
            amax = metal::simd_max(amax);

            const float sv = metal::fast::max(metal::precise::divide(amax, 127.0f), 1e-20f);
            const float inv = metal::precise::divide(1.0f, sv);
            const char4 q0 = char4(
                char(metal::fast::clamp(metal::fast::rint(v0 * inv), -127.0f, 127.0f)),
                char(metal::fast::clamp(metal::fast::rint(v1 * inv), -127.0f, 127.0f)),
                char(metal::fast::clamp(metal::fast::rint(v2 * inv), -127.0f, 127.0f)),
                char(metal::fast::clamp(metal::fast::rint(v3 * inv), -127.0f, 127.0f))
            );
            const char4 q1 = char4(
                char(metal::fast::clamp(metal::fast::rint(v4 * inv), -127.0f, 127.0f)),
                char(metal::fast::clamp(metal::fast::rint(v5 * inv), -127.0f, 127.0f)),
                char(metal::fast::clamp(metal::fast::rint(v6 * inv), -127.0f, 127.0f)),
                char(metal::fast::clamp(metal::fast::rint(v7 * inv), -127.0f, 127.0f))
            );
            Store::storeRow8(b, m, M_ROWS, blk, HV, k_blk, lane, q0, q1, sv);

            if (has_nxt) {
                y0 = y0_nxt;
                y1 = y1_nxt;
                z0 = z0_nxt;
                z1 = z1_nxt;
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_NORM_GATE_QUANT_CORE_QKH_HPP
