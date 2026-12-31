// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN Decode Replay Core (`GdnDecodeReplayCore`) and swappable hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas (4 scalar SSA
// state lanes `st0..st3` + 4 key lanes `kk0..kk3`). Exact 0-ULP equivalence with verbatim
// `msv_gdn_decode_replay` (`decode_k1r.metal`: `StT=bfloat16, HK=16, HV=32, DK=128, DV=128, C=8192`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`GdnReplayBf16Loader`): loads `state_in`, `pk`, `pv`, `pg`, `path`,
//                         `n_path`, `conv_in`, `conv_rows`
//   - `Binding::store_t` (`GdnReplayBf16Store`): writes `state_out` and `conv_out`
//
// Grid: `(1, 32, 32)` threadgroups, Threadgroup: `(32, 4, 1)` (total threads `32 x 128 x 32`,
// 1 simdgroup per `(dv, hv)` row, `4` dv rows per threadgroup).

#ifndef QS_GDN_DECODE_REPLAY_CORE_QKH_HPP
#define QS_GDN_DECODE_REPLAY_CORE_QKH_HPP

#include "common/request_table.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_STATE_ROWS)
#error "TNX_GDN_{HK,HV,DK,DV,CONV_DIM,CONV_STATE_ROWS} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_DK == 128, "GdnDecodeReplayCore requires DK == 128 (32 lanes x 4)");
static_assert(TNX_GDN_DV >= 4 && (TNX_GDN_DV % 4) == 0, "GdnDecodeReplayCore requires DV >= 4 and DV % 4 == 0");
static_assert(TNX_GDN_HK >= 1 && TNX_GDN_HV >= TNX_GDN_HK && (TNX_GDN_HV % TNX_GDN_HK) == 0, "GdnDecodeReplayCore requires HV >= HK >= 1 and HV % HK == 0");
static_assert(TNX_GDN_CONV_STATE_ROWS == 3, "GdnDecodeReplayCore requires CONV_STATE_ROWS == 3");
static_assert(TNX_GDN_CONV_STATE_ROWS * TNX_GDN_CONV_DIM <= 32 * TNX_GDN_DV * TNX_GDN_HV, "GdnDecodeReplayCore requires 3*C <= 32*DV*HV");

namespace qs_hooks {

struct GdnReplayBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kBatchedPool = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kDk = TNX_GDN_DK;
    QS_STATIC_CONSTEXPR int kDv = TNX_GDN_DV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_state_in[(size_t)ctx.row_idx * (size_t)kDk + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadState4(
        QS_CONST_REF(Bindings) b,
        uint base,
        thread float& st0,
        thread float& st1,
        thread float& st2,
        thread float& st3
    ) {
        const device bfloat* state_in = reinterpret_cast<const device bfloat*>(b.qs__op_state_in);
        st0 = float(state_in[base + 0u]);
        st1 = float(state_in[base + 1u]);
        st2 = float(state_in[base + 2u]);
        st3 = float(state_in[base + 3u]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int loadNumPath(QS_CONST_REF(Bindings) b) {
        return b.qs__op_n_path[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int loadPathStep(QS_CONST_REF(Bindings) b, int p) {
        return b.qs__op_path[p];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadKey4(
        QS_CONST_REF(Bindings) b,
        int t,
        uint hk,
        uint lane,
        thread float& kk0,
        thread float& kk1,
        thread float& kk2,
        thread float& kk3
    ) {
        const device float* pk = reinterpret_cast<const device float*>(b.qs__op_pk);
        const uint off = (uint(t) * uint(kHk) + hk) * uint(kDk) + lane * 4u;
        kk0 = pk[off + 0u];
        kk1 = pk[off + 1u];
        kk2 = pk[off + 2u];
        kk3 = pk[off + 3u];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadGateBeta(
        QS_CONST_REF(Bindings) b,
        int t,
        uint hv,
        thread float& g,
        thread float& beta
    ) {
        const device float* pg = reinterpret_cast<const device float*>(b.qs__op_pg);
        const uint off = (uint(t) * uint(kHv) + hv) * 2u;
        g = pg[off];
        beta = pg[off + 1u];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadValue(
        QS_CONST_REF(Bindings) b,
        int t,
        uint hv,
        uint dv
    ) {
        const device float* pv = reinterpret_cast<const device float*>(b.qs__op_pv);
        return pv[(uint(t) * uint(kHv) + hv) * uint(kDv) + dv];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadConvElem(
        QS_CONST_REF(Bindings) b,
        uint tid
    ) {
        const device bfloat* conv_in = reinterpret_cast<const device bfloat*>(b.qs__op_conv_in);
        const int row = b.qs__op_conv_rows[tid / uint(kConvDim)];
        return conv_in[uint(row) * uint(kConvDim) + (tid % uint(kConvDim))];
    }
#endif
};

struct GdnReplayBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_state_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float roundState(float v) {
        return float(static_cast<bfloat>(v));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeState4(
        QS_CONST_REF(Bindings) b,
        uint base,
        float st0,
        float st1,
        float st2,
        float st3
    ) {
        device bfloat* state_out = reinterpret_cast<device bfloat*>(b.qs__op_state_out);
        state_out[base + 0u] = static_cast<bfloat>(st0);
        state_out[base + 1u] = static_cast<bfloat>(st1);
        state_out[base + 2u] = static_cast<bfloat>(st2);
        state_out[base + 3u] = static_cast<bfloat>(st3);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeConvElem(
        QS_CONST_REF(Bindings) b,
        uint tid,
        bfloat val
    ) {
        device bfloat* conv_out = reinterpret_cast<device bfloat*>(b.qs__op_conv_out);
        conv_out[tid] = val;
    }
#endif
};

template <bool kPkIsBf16Val>
struct GdnReplayPoolLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kBatchedPool = true;
    QS_STATIC_CONSTEXPR bool kPkIsBf16 = kPkIsBf16Val;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kDk = TNX_GDN_DK;
    QS_STATIC_CONSTEXPR int kDv = TNX_GDN_DV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_state_in[(size_t)ctx.row_idx * (size_t)kDk + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadPoolState4(
        QS_CONST_REF(Bindings) b,
        size_t st_head_off,
        uint dv_row,
        uint lane
    ) {
        const size_t off = st_head_off + size_t(dv_row) * 128u + (size_t(lane) << 2u);
        const device bfloat* st = reinterpret_cast<const device bfloat*>(b.qs__op_state_in);
        const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(st + off);
        return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadPoolKey4(
        QS_CONST_REF(Bindings) b,
        uint place,
        uint tl_cap,
        uint node,
        uint hk,
        uint lane
    ) {
        const size_t off =
            ((size_t(place) * size_t(tl_cap) + size_t(node)) * size_t(kHk) + size_t(hk)) * 128u +
            (size_t(lane) << 2u);
        if constexpr (kPkIsBf16) {
            const device bfloat* pk = reinterpret_cast<const device bfloat*>(b.qs__op_pk);
            const metal::vec<bfloat, 4> k4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(pk + off);
            return float4(float(k4[0]), float(k4[1]), float(k4[2]), float(k4[3]));
        } else {
            const device float* pk = reinterpret_cast<const device float*>(b.qs__op_pk);
            return *reinterpret_cast<const device float4*>(pk + off);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPoolGateBeta(
        QS_CONST_REF(Bindings) b,
        uint place,
        uint tl_cap,
        uint node,
        uint hv,
        thread float& g,
        thread float& beta
    ) {
        const device float* pg = reinterpret_cast<const device float*>(b.qs__op_pg);
        const size_t off = ((size_t(place) * size_t(tl_cap) + size_t(node)) * size_t(kHv) + size_t(hv)) * 2u;
        g = pg[off];
        beta = pg[off + 1u];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPoolValue8(
        QS_CONST_REF(Bindings) b,
        uint place,
        uint tl_cap,
        uint node,
        uint hv,
        uint dv_base,
        thread float4& v0,
        thread float4& v1
    ) {
        const size_t off =
            ((size_t(place) * size_t(tl_cap) + size_t(node)) * size_t(kHv) + size_t(hv)) * 128u +
            size_t(dv_base);
        if constexpr (kPkIsBf16) {
            const device bfloat* pv = reinterpret_cast<const device bfloat*>(b.qs__op_pv);
            const metal::vec<bfloat, 4> a0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(pv + off);
            const metal::vec<bfloat, 4> a1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(pv + off + 4u);
            v0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
            v1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
        } else {
            const device float* pv = reinterpret_cast<const device float*>(b.qs__op_pv);
            v0 = *reinterpret_cast<const device float4*>(pv + off);
            v1 = *reinterpret_cast<const device float4*>(pv + off + 4u);
        }
    }
#endif
};

struct GdnReplayPoolBf16Loader {
    typedef GdnReplayPoolLoader<true> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;
    QS_STATIC_CONSTEXPR bool kBatchedPool = Impl::kBatchedPool;
    QS_STATIC_CONSTEXPR bool kPkIsBf16 = Impl::kPkIsBf16;
    QS_STATIC_CONSTEXPR int kHk = Impl::kHk;
    QS_STATIC_CONSTEXPR int kHv = Impl::kHv;
    QS_STATIC_CONSTEXPR int kDk = Impl::kDk;
    QS_STATIC_CONSTEXPR int kDv = Impl::kDv;
    QS_STATIC_CONSTEXPR int kConvDim = Impl::kConvDim;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadPoolState4(QS_CONST_REF(Bindings) b, size_t st_head_off, uint dv_row, uint lane) {
        return Impl::loadPoolState4(b, st_head_off, dv_row, lane);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadPoolKey4(QS_CONST_REF(Bindings) b, uint place, uint tl_cap, uint node, uint hk, uint lane) {
        return Impl::loadPoolKey4(b, place, tl_cap, node, hk, lane);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPoolGateBeta(QS_CONST_REF(Bindings) b, uint place, uint tl_cap, uint node, uint hv, thread float& g, thread float& beta) {
        Impl::loadPoolGateBeta(b, place, tl_cap, node, hv, g, beta);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPoolValue8(QS_CONST_REF(Bindings) b, uint place, uint tl_cap, uint node, uint hv, uint dv_base, thread float4& v0, thread float4& v1) {
        Impl::loadPoolValue8(b, place, tl_cap, node, hv, dv_base, v0, v1);
    }
#endif
};

struct GdnReplayPoolF32Loader {
    typedef GdnReplayPoolLoader<false> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;
    QS_STATIC_CONSTEXPR bool kBatchedPool = Impl::kBatchedPool;
    QS_STATIC_CONSTEXPR bool kPkIsBf16 = Impl::kPkIsBf16;
    QS_STATIC_CONSTEXPR int kHk = Impl::kHk;
    QS_STATIC_CONSTEXPR int kHv = Impl::kHv;
    QS_STATIC_CONSTEXPR int kDk = Impl::kDk;
    QS_STATIC_CONSTEXPR int kDv = Impl::kDv;
    QS_STATIC_CONSTEXPR int kConvDim = Impl::kConvDim;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadPoolState4(QS_CONST_REF(Bindings) b, size_t st_head_off, uint dv_row, uint lane) {
        return Impl::loadPoolState4(b, st_head_off, dv_row, lane);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadPoolKey4(QS_CONST_REF(Bindings) b, uint place, uint tl_cap, uint node, uint hk, uint lane) {
        return Impl::loadPoolKey4(b, place, tl_cap, node, hk, lane);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPoolGateBeta(QS_CONST_REF(Bindings) b, uint place, uint tl_cap, uint node, uint hv, thread float& g, thread float& beta) {
        Impl::loadPoolGateBeta(b, place, tl_cap, node, hv, g, beta);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadPoolValue8(QS_CONST_REF(Bindings) b, uint place, uint tl_cap, uint node, uint hv, uint dv_base, thread float4& v0, thread float4& v1) {
        Impl::loadPoolValue8(b, place, tl_cap, node, hv, dv_base, v0, v1);
    }
#endif
};

struct GdnReplayPoolStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_state_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePoolState4(
        QS_CONST_REF(Bindings) b,
        size_t st_head_off,
        uint dv_row,
        uint lane,
        float4 st
    ) {
        const size_t off = st_head_off + size_t(dv_row) * 128u + (size_t(lane) << 2u);
        device bfloat* so = reinterpret_cast<device bfloat*>(b.qs__op_state_out);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(so + off) =
            metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_replay_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_replay_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnDecodeReplayCore {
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
        typedef typename Binding::in_t InLoader;
        typedef typename qs_gdn_replay_unwrap_store<typename Binding::store_t>::type Store;
        if constexpr (!InLoader::kBatchedPool) {
            (void)p;

            constexpr int HK = InLoader::kHk;
            constexpr int HV = InLoader::kHv;
            constexpr int DK = InLoader::kDk;
            constexpr int DV = InLoader::kDv;
            constexpr int C = InLoader::kConvDim;
            constexpr int GRP = HV / HK;

            const uint lane = QS_HW_LANE_ID();
            const uint dv = QS_BLOCK_IDX_Y() * 4u + QS_HW_WARP_ID();
            const uint hv = QS_BLOCK_IDX_Z();
            const uint hk = hv / uint(GRP);

            const uint tid = (hv * uint(DV) + dv) * 32u + lane;
            if (tid < uint(3 * C)) {
                Store::storeConvElem(b, tid, InLoader::loadConvElem(b, tid));
            }

            const uint base = (hv * uint(DV) + dv) * uint(DK) + lane * 4u;
            float st0, st1, st2, st3;
            InLoader::loadState4(b, base, st0, st1, st2, st3);

            const int n_steps = InLoader::loadNumPath(b);
            for (int step = 0; step < n_steps; ++step) {
                const int t = InLoader::loadPathStep(b, step);
                float kk0, kk1, kk2, kk3;
                InLoader::loadKey4(b, t, hk, lane, kk0, kk1, kk2, kk3);
                float g, beta;
                InLoader::loadGateBeta(b, t, hv, g, beta);

                float kv_mem = 0.0f;
                st0 = st0 * g; kv_mem += st0 * kk0;
                st1 = st1 * g; kv_mem += st1 * kk1;
                st2 = st2 * g; kv_mem += st2 * kk2;
                st3 = st3 * g; kv_mem += st3 * kk3;
                kv_mem = metal::simd_sum(kv_mem);

                const float delta = (InLoader::loadValue(b, t, hv, dv) - kv_mem) * beta;
                st0 = Store::roundState(st0 + kk0 * delta);
                st1 = Store::roundState(st1 + kk1 * delta);
                st2 = Store::roundState(st2 + kk2 * delta);
                st3 = Store::roundState(st3 + kk3 * delta);
            }

            Store::storeState4(b, base, st0, st1, st2, st3);
        } else {
            // Pooled batched commit (`Grid = (1, HV / 2, B)`, `TG = (32, 32, 1)`, 0 SMEM, 0 allocas):
            // same 32-lane float4 simd_sum + per-step BF16 round as solo `GdnDecodeReplayCore`.
            constexpr uint HK = uint(InLoader::kHk);
            constexpr uint HV = uint(InLoader::kHv);
            constexpr uint C = uint(InLoader::kConvDim);
            constexpr uint GRP = HV / HK;
            static_assert(C == 8192u && HV == 32u && HK == 16u,
                          "Pooled GdnDecodeReplayCore requires HK=16, HV=32, C=8192");

            const uint lane = QS_HW_LANE_ID();
            const uint sgid = QS_HW_WARP_ID();
            const uint blk = QS_BLOCK_IDX_Y();
            const uint b_idx = QS_BLOCK_IDX_Z();

            const uint tl_cap = p.qs__op_tl_cap;
            const uint flags = p.qs__op_flags;
            const uint inplace_state = flags & 1u;
            const bool linear_path = (flags & 2u) != 0u;

            const ::tnx_requests::Request req = ::tnx_requests::load_request(b.qs__op_req_table, b_idx);
            const uint place = req.place;
            const uint rows_safe = (req.rows < tl_cap) ? req.rows : tl_cap;
            const uint acc = ::tnx_requests::accepted(b.qs__op_acc_lens, b_idx, rows_safe);

            // Part A: trailing 3-row conv_out[place] computed from acc (+ path when branching).
            {
                const uint gtid = blk * 1024u + sgid * 32u + lane;
                constexpr uint c_v4 = C >> 2u; // 2048
                if (gtid < 3u * c_v4) {
                    const uint r = gtid >> 11u;
                    const uint col4 = (gtid & (c_v4 - 1u)) << 2u;
                    uint src_row;
                    if (linear_path) {
                        src_row = acc + r;
                    } else {
                        const int idx = int(acc) - 3 + int(r);
                        if (idx < 0) {
                            src_row = uint(3 + idx);
                        } else {
                            const uint node = ::tnx_requests::path_row(b.qs__op_path, req, uint(idx));
                            src_row = 3u + ((node < tl_cap - 1u) ? node : (tl_cap - 1u));
                        }
                    }
                    const device bfloat* ci = reinterpret_cast<const device bfloat*>(b.qs__op_conv_in) +
                        size_t(place) * size_t(3u + tl_cap) * size_t(C);
                    device bfloat* co = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
                        size_t(place) * 3u * size_t(C);
                    *reinterpret_cast<device metal::vec<bfloat, 4>*>(co + size_t(r) * size_t(C) + col4) =
                        *reinterpret_cast<const device metal::vec<bfloat, 4>*>(ci + size_t(src_row) * size_t(C) + col4);
                }
            }

            // Part B: SSM state replay (8 scalar SSA float4 rows/SG, skip DRAM R/W on no-op in-place).
            if (acc == 0u && inplace_state != 0u) return;

            const uint h_local = sgid >> 4u;
            const uint hv = (blk << 1u) + h_local;
            const uint dv_base = (sgid & 15u) << 3u;
            const uint hk = hv / GRP;

            // Preload step-0 node before cold state_in DRAM loads when branching; linear path skips path[].
            uint cur_node = 0u;
            if (!linear_path && acc > 0u) {
                const uint raw0 = ::tnx_requests::path_row(b.qs__op_path, req, 0u);
                cur_node = (raw0 < tl_cap - 1u) ? raw0 : (tl_cap - 1u);
            }

            const size_t st_head_off = (size_t(place) * size_t(HV) + size_t(hv)) * 128u * 128u;
            float4 st0 = InLoader::loadPoolState4(b, st_head_off, dv_base + 0u, lane);
            float4 st1 = InLoader::loadPoolState4(b, st_head_off, dv_base + 1u, lane);
            float4 st2 = InLoader::loadPoolState4(b, st_head_off, dv_base + 2u, lane);
            float4 st3 = InLoader::loadPoolState4(b, st_head_off, dv_base + 3u, lane);
            float4 st4 = InLoader::loadPoolState4(b, st_head_off, dv_base + 4u, lane);
            float4 st5 = InLoader::loadPoolState4(b, st_head_off, dv_base + 5u, lane);
            float4 st6 = InLoader::loadPoolState4(b, st_head_off, dv_base + 6u, lane);
            float4 st7 = InLoader::loadPoolState4(b, st_head_off, dv_base + 7u, lane);

            for (uint step = 0u; step < acc; ++step) {
                const uint node = linear_path ? step : cur_node;
                if (!linear_path && (step + 1u) < acc) {
                    const uint raw_next = ::tnx_requests::path_row(b.qs__op_path, req, step + 1u);
                    cur_node = (raw_next < tl_cap - 1u) ? raw_next : (tl_cap - 1u);
                }
                const float4 kk = InLoader::loadPoolKey4(b, place, tl_cap, node, hk, lane);
                float g, beta;
                InLoader::loadPoolGateBeta(b, place, tl_cap, node, hv, g, beta);
                float4 v0, v1;
                InLoader::loadPoolValue8(b, place, tl_cap, node, hv, dv_base, v0, v1);

                auto replay_row = [&](thread float4& st, float vt) __attribute__((always_inline)) {
                    float kv_mem = 0.0f;
                    st.x = st.x * g; kv_mem += st.x * kk.x;
                    st.y = st.y * g; kv_mem += st.y * kk.y;
                    st.z = st.z * g; kv_mem += st.z * kk.z;
                    st.w = st.w * g; kv_mem += st.w * kk.w;
                    kv_mem = metal::simd_sum(kv_mem);
                    const float delta = (vt - kv_mem) * beta;
                    const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(
                        bfloat(st.x + kk.x * delta),
                        bfloat(st.y + kk.y * delta),
                        bfloat(st.z + kk.z * delta),
                        bfloat(st.w + kk.w * delta));
                    st = float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));
                };

                replay_row(st0, v0.x);
                replay_row(st1, v0.y);
                replay_row(st2, v0.z);
                replay_row(st3, v0.w);
                replay_row(st4, v1.x);
                replay_row(st5, v1.y);
                replay_row(st6, v1.z);
                replay_row(st7, v1.w);
            }

            Store::storePoolState4(b, st_head_off, dv_base + 0u, lane, st0);
            Store::storePoolState4(b, st_head_off, dv_base + 1u, lane, st1);
            Store::storePoolState4(b, st_head_off, dv_base + 2u, lane, st2);
            Store::storePoolState4(b, st_head_off, dv_base + 3u, lane, st3);
            Store::storePoolState4(b, st_head_off, dv_base + 4u, lane, st4);
            Store::storePoolState4(b, st_head_off, dv_base + 5u, lane, st5);
            Store::storePoolState4(b, st_head_off, dv_base + 6u, lane, st6);
            Store::storePoolState4(b, st_head_off, dv_base + 7u, lane, st7);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_DECODE_REPLAY_CORE_QKH_HPP
