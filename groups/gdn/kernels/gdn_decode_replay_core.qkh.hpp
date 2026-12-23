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
        const device int* n_path = reinterpret_cast<const device int*>(b.qs__op_n_path);
        return n_path[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int loadPathStep(QS_CONST_REF(Bindings) b, int p) {
        const device int* path = reinterpret_cast<const device int*>(b.qs__op_path);
        return path[p];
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
        const device int* conv_rows = reinterpret_cast<const device int*>(b.qs__op_conv_rows);
        const int row = conv_rows[tid / uint(kConvDim)];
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
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_DECODE_REPLAY_CORE_QKH_HPP
