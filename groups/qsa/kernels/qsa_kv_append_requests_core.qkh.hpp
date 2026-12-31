// SPDX-License-Identifier: Apache-2.0
// Append the accepted K and V rows of many requests to their places in the K/V pools, in one launch
// (`QsaKvAppendRequestsCore`).
//
// Port of the v1 kernels `tnx_qsa_kv_pool_append_batch{,_pathpack}` (`QSA_KERNEL == 41`): the same grid and the same
// 16-byte copies. Two differences: K and V are two buffers, and the accepted rows come from `path` (up to `rows`)
// in place of v1's packed path of at most 4 rows.
//
// Grid: `(most rows of a request, 2 * Hkv, requests)`, TG: `(32, 1, 1)`. One TG copies one row of one head.

#ifndef QS_QSA_KV_APPEND_REQUESTS_CORE_QKH_HPP
#define QS_QSA_KV_APPEND_REQUESTS_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "common/request_table.qkh.hpp"

namespace qs_hooks {

struct QsaKvAppendRequestsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_k_new[(size_t)ctx.col_idx];
    }
};

struct QsaKvAppendRequestsStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_pool[(size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaKvAppendRequestsCore {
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
        const uint j = QS_BLOCK_IDX_X();
        const uint kv_h = QS_BLOCK_IDX_Y();
        const uint req = QS_BLOCK_IDX_Z();
        const uint hkv = p.qs__op_hkv;

        const ::tnx_requests::Request r = ::tnx_requests::load_request(b.qs__op_requests, req);
        if (j >= ::tnx_requests::accepted(b.qs__op_acc_lens, req, r.rows)) return;

        const bool is_v = kv_h >= hkv;
        const uint hk = is_v ? (kv_h - hkv) : kv_h;
        const uint src_row = r.row0 + ::tnx_requests::path_row(b.qs__op_path, r, j);
        const ulong src_off = (ulong(hk) * ulong(p.qs__op_m_tot) + ulong(src_row)) * 256ul;
        const ulong dst_off =
            ((ulong(r.place) * ulong(hkv) + ulong(hk)) * ulong(p.qs__op_kv_cap) + ulong(r.pos + j)) * 256ul;

        const device bfloat* src = reinterpret_cast<const device bfloat*>(is_v ? b.qs__op_v_new : b.qs__op_k_new);
        device bfloat* dst = reinterpret_cast<device bfloat*>(is_v ? b.qs__op_v_pool : b.qs__op_k_pool);
        const uint lane = QS_HW_LANE_ID();
        reinterpret_cast<device uint4*>(dst + dst_off)[lane] = reinterpret_cast<const device uint4*>(src + src_off)[lane];
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_KV_APPEND_REQUESTS_CORE_QKH_HPP
