// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 DFlash2 Split-K Attention Part (`L64`) Core.
//
// Exact 0-ULP port of:
//   - `msv_q4dflash2_attn_part` (`L64`, 2,389 calls):
//     `D=128, HQ=16, HKV=2, BK=16`, SMEM `10,496 B`, TG `(256, 1, 1)`
// Zero user stack allocas. (`dflash2_attn_merge_bf16` runs on shared `qs_cores::MapCore`
// via `Dflash2AttnMergeLoader` in `dflash2_map_hooks.qkh.hpp`.)

#ifndef QS_DFLASH2_ATTN_CORE_QKH_HPP
#define QS_DFLASH2_ATTN_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "common/request_table.qkh.hpp"
#endif

namespace qs_hooks {

struct Dflash2AttnPartLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kPooled = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename B> static QS_DEVICE QS_FORCEINLINE tnx_requests::Request load_req(QS_CONST_REF(B), uint) { return { 0u, 0u, 0u, 0u }; }
    template <typename P> static QS_DEVICE QS_FORCEINLINE int get_q_len(QS_PARAM_REF(P) p, tnx_requests::Request) { return int(p.qs__op_q_len); }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_ctx_start(QS_CONST_REF(B) b, uint) { return b.qs__op_meta[0]; }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_n(QS_CONST_REF(B) b, uint) { return b.qs__op_meta[1]; }
    template <typename B, typename P> static QS_DEVICE QS_FORCEINLINE int get_cap(QS_CONST_REF(B) b, QS_PARAM_REF(P)) { return b.qs__op_meta[2]; }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_kps(QS_CONST_REF(B) b, uint) { return b.qs__op_meta[3]; }
    template <typename B, typename P> static QS_DEVICE QS_FORCEINLINE int get_window(QS_CONST_REF(B) b, QS_PARAM_REF(P)) { return b.qs__op_meta[4]; }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_req_splits(QS_CONST_REF(B), uint) { return 0; }
    template <typename P> static QS_DEVICE QS_FORCEINLINE uint get_stride_rows(QS_PARAM_REF(P), int Q_LEN) { return uint(Q_LEN); }
#endif
};

struct Dflash2AttnPartPoolLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kPooled = true;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename B> static QS_DEVICE QS_FORCEINLINE tnx_requests::Request load_req(QS_CONST_REF(B) b, uint bi) { return tnx_requests::load_request(b.qs__op_req_table, bi); }
    template <typename P> static QS_DEVICE QS_FORCEINLINE int get_q_len(QS_PARAM_REF(P), tnx_requests::Request req) { return int(req.rows); }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_ctx_start(QS_CONST_REF(B) b, uint bi) { return b.qs__op_attn_meta[bi * 4u + 0u]; }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_n(QS_CONST_REF(B) b, uint bi) { return b.qs__op_attn_meta[bi * 4u + 1u]; }
    template <typename B, typename P> static QS_DEVICE QS_FORCEINLINE int get_cap(QS_CONST_REF(B), QS_PARAM_REF(P) p) { return int(p.qs__op_ring_cap); }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_kps(QS_CONST_REF(B) b, uint bi) { return b.qs__op_attn_meta[bi * 4u + 2u]; }
    template <typename B, typename P> static QS_DEVICE QS_FORCEINLINE int get_window(QS_CONST_REF(B), QS_PARAM_REF(P) p) { return int(p.qs__op_window); }
    template <typename B> static QS_DEVICE QS_FORCEINLINE int get_req_splits(QS_CONST_REF(B) b, uint bi) { return b.qs__op_attn_meta[bi * 4u + 3u]; }
    template <typename P> static QS_DEVICE QS_FORCEINLINE uint get_stride_rows(QS_PARAM_REF(P) p, int) { return p.qs__op_total_rows; }
#endif
};

struct Dflash2AttnPartStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_part[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Dflash2AttnPartCore {
    QS_STATIC_CONSTEXPR qs_u32 kD = 128u;
    QS_STATIC_CONSTEXPR qs_u32 kBk = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kLdk = kBk + 8u; // 24
    QS_STATIC_CONSTEXPR qs_u32 kLdv = kD + 8u; // 136
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = (kD * kLdk + kBk * kLdv) * 2u; // 10,496 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t InLoader;
        constexpr int D = 128;
        constexpr int HQ = 16;
        constexpr int HKV = 2;
        constexpr int G = HQ / HKV; // 8
        constexpr int BK = 16;
        constexpr int LDK = BK + 8; // 24
        constexpr int LDV = D + 8; // 136
        constexpr float LOG2E = 1.4426950408889634f;

        const uint bi = InLoader::kPooled ? uint(QS_BLOCK_IDX_Z()) : 0u;
        const tnx_requests::Request req = InLoader::load_req(b, bi);
        const int Q_LEN = InLoader::get_q_len(p, req);
        const bool is_causal = (p.qs__op_is_causal != 0u);
        const int kvh = int(QS_BLOCK_IDX_Y());
        const int split = int(QS_BLOCK_IDX_X());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());

        const int ctx_start = InLoader::get_ctx_start(b, bi);
        const int n = InLoader::get_n(b, bi);
        const int cap = InLoader::get_cap(b, p);
        const int kps = InLoader::get_kps(b, bi);
        const int window = InLoader::get_window(b, p);
        const int head = kvh * G + int(sg);
        const uint stride_rows = InLoader::get_stride_rows(p, Q_LEN);

        const device bfloat* q_head = InLoader::kPooled
            ? (reinterpret_cast<const device bfloat*>(b.qs__op_q) + (size_t(head) * size_t(stride_rows) + size_t(req.row0)) * size_t(D))
            : (reinterpret_cast<const device bfloat*>(b.qs__op_q) + size_t(head) * size_t(Q_LEN) * size_t(D));
        const device bfloat* k_ring = InLoader::kPooled
            ? (reinterpret_cast<const device bfloat*>(b.qs__op_k_ctx) + (size_t(req.place) * size_t(HKV) + size_t(kvh)) * size_t(cap) * size_t(D))
            : (reinterpret_cast<const device bfloat*>(b.qs__op_k_ctx) + size_t(kvh) * size_t(cap) * size_t(D));
        const device bfloat* v_ring = InLoader::kPooled
            ? (reinterpret_cast<const device bfloat*>(b.qs__op_v_ctx) + (size_t(req.place) * size_t(HKV) + size_t(kvh)) * size_t(cap) * size_t(D))
            : (reinterpret_cast<const device bfloat*>(b.qs__op_v_ctx) + size_t(kvh) * size_t(cap) * size_t(D));
        const device bfloat* k_own = InLoader::kPooled
            ? (reinterpret_cast<const device bfloat*>(b.qs__op_kb) + (size_t(kvh) * size_t(stride_rows) + size_t(req.row0)) * size_t(D))
            : (reinterpret_cast<const device bfloat*>(b.qs__op_kb) + size_t(kvh) * size_t(Q_LEN) * size_t(D));
        const device bfloat* v_own = InLoader::kPooled
            ? (reinterpret_cast<const device bfloat*>(b.qs__op_vb) + (size_t(kvh) * size_t(stride_rows) + size_t(req.row0)) * size_t(D))
            : (reinterpret_cast<const device bfloat*>(b.qs__op_vb) + size_t(kvh) * size_t(Q_LEN) * size_t(D));

        const int kbeg = split * kps;
        const int kend = min(n + Q_LEN, kbeg + kps);
        const float qscale = rsqrt(float(D)) * LOG2E;

        const short fm = short(((lane / 4u) & 4u) + ((lane / 2u) % 4u));
        const short fn = short((((lane / 4u) & 2u) * 2u) + ((lane % 2u) * 2u));
        const bool row_ok = (int(fm) < Q_LEN);

        if constexpr (InLoader::kPooled) {
            const int req_splits = InLoader::get_req_splits(b, bi);
            // Inactive split short-circuit (threadgroup-uniform): skip Q/K/V loads & barriers,
            // write zero-weight `ml` so `dflash2_attn_merge_bf16` ignores this split (0-ULP solo match).
            if (split >= req_splits) {
                if (row_ok && fn == 0) {
                    const size_t at = (size_t(split) * size_t(stride_rows) + size_t(req.row0) + size_t(fm)) * size_t(HQ) + size_t(head);
                    b.qs__op_ml[at * 2u] = -1e30f;
                    b.qs__op_ml[at * 2u + 1u] = 0.0f;
                }
                return;
            }
        }

        struct AttnSmem {
            half Ks[D * LDK];
            half Vs[BK * LDV];
        };
        static_assert(sizeof(AttnSmem) == kSmemBytes, "AttnSmem mismatch");
        threadgroup AttnSmem& sm = *reinterpret_cast<threadgroup AttnSmem*>(smem_raw);

#define DF2_FOR_DB16(FN_) \
        FN_(0) FN_(1) FN_(2) FN_(3) FN_(4) FN_(5) FN_(6) FN_(7) \
        FN_(8) FN_(9) FN_(10) FN_(11) FN_(12) FN_(13) FN_(14) FN_(15)

#define DF2_DECL_Q(DB_)                                                                  \
        simdgroup_matrix<half, 8, 8> q_frag_##DB_;                                       \
        {                                                                                \
            half q0_ = half(0), q1_ = half(0);                                           \
            if (row_ok) {                                                                \
                const device bfloat* qr_ = q_head + size_t(fm) * size_t(D) + size_t((DB_) * 8) + size_t(fn); \
                q0_ = half(float(qr_[0]));                                               \
                q1_ = half(float(qr_[1]));                                               \
            }                                                                            \
            q_frag_##DB_.thread_elements()[0] = q0_;                                     \
            q_frag_##DB_.thread_elements()[1] = q1_;                                     \
        }
        DF2_FOR_DB16(DF2_DECL_Q)
#undef DF2_DECL_Q

#define DF2_DECL_ACC(DB_) simdgroup_float8x8 acc_##DB_ = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        DF2_FOR_DB16(DF2_DECL_ACC)
#undef DF2_DECL_ACC

        float row_max = -1e30f;
        float row_sum = 0.0f;

        for (int k0i = kbeg; k0i < kend; k0i += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int c = int(tid); c < (BK * D) / 8; c += 32 * G) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int key = k0i + r;
                vec<bfloat, 4> kv0 = vec<bfloat, 4>(0);
                vec<bfloat, 4> kv1 = vec<bfloat, 4>(0);
                vec<bfloat, 4> vv0 = vec<bfloat, 4>(0);
                vec<bfloat, 4> vv1 = vec<bfloat, 4>(0);
                if (key < kend) {
                    const int rp = ctx_start + key;
                    const int ri = (rp >= cap) ? (rp - cap) : rp;
                    const size_t at = (key < n) ? (size_t(ri) * size_t(D)) : (size_t(key - n) * size_t(D));
                    const device vec<bfloat, 4>* kq = reinterpret_cast<const device vec<bfloat, 4>*>((key < n ? k_ring : k_own) + at + size_t(col));
                    const device vec<bfloat, 4>* vq = reinterpret_cast<const device vec<bfloat, 4>*>((key < n ? v_ring : v_own) + at + size_t(col));
                    kv0 = kq[0]; kv1 = kq[1];
                    vv0 = vq[0]; vv1 = vq[1];
                }
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    sm.Ks[(col + j) * LDK + r] = half(float(kv0[j]));
                    sm.Vs[r * LDV + col + j] = half(float(vv0[j]));
                    sm.Ks[(col + 4 + j) * LDK + r] = half(float(kv1[j]));
                    sm.Vs[r * LDV + col + 4 + j] = half(float(vv1[j]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 scores0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 scores1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define DF2_QK_MMA0(DB_)                                                                 \
            {                                                                            \
                simdgroup_matrix<half, 8, 8> kf_;                                        \
                simdgroup_load(kf_, sm.Ks + (DB_) * 8 * LDK + 0, LDK);                   \
                simdgroup_multiply_accumulate(scores0, q_frag_##DB_, kf_, scores0);      \
            }
#define DF2_QK_MMA1(DB_)                                                                 \
            {                                                                            \
                simdgroup_matrix<half, 8, 8> kf_;                                        \
                simdgroup_load(kf_, sm.Ks + (DB_) * 8 * LDK + 8, LDK);                   \
                simdgroup_multiply_accumulate(scores1, q_frag_##DB_, kf_, scores1);      \
            }
            DF2_FOR_DB16(DF2_QK_MMA0)
            DF2_FOR_DB16(DF2_QK_MMA1)
#undef DF2_QK_MMA0
#undef DF2_QK_MMA1

            float tile_max = -INFINITY;
#define DF2_MASK_SCORE(SC_, KB8_, E_)                                                    \
            {                                                                            \
                const int key_ = k0i + (KB8_) * 8 + int(fn) + (E_);                      \
                bool vis_ = false;                                                       \
                if (row_ok && key_ < kend) {                                             \
                    const int diff_ = (n + int(fm)) - key_;                              \
                    vis_ = is_causal ? (diff_ >= 0 && diff_ < window) : (abs(diff_) < window); \
                }                                                                        \
                const float s_ = vis_ ? ((SC_).thread_elements()[(E_)] * qscale) : -INFINITY; \
                (SC_).thread_elements()[(E_)] = s_;                                      \
                tile_max = max(tile_max, s_);                                            \
            }
            DF2_MASK_SCORE(scores0, 0, 0)
            DF2_MASK_SCORE(scores0, 0, 1)
            DF2_MASK_SCORE(scores1, 1, 0)
            DF2_MASK_SCORE(scores1, 1, 1)
#undef DF2_MASK_SCORE

            tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = max(row_max, tile_max);
            const float factor = fast::exp2(row_max - new_max);
            float tile_sum = 0.0f;
            simdgroup_matrix<half, 8, 8> probs0;
            simdgroup_matrix<half, 8, 8> probs1;
            {
                const float p00 = fast::exp2(scores0.thread_elements()[0] - new_max);
                const float p01 = fast::exp2(scores0.thread_elements()[1] - new_max);
                const float p10 = fast::exp2(scores1.thread_elements()[0] - new_max);
                const float p11 = fast::exp2(scores1.thread_elements()[1] - new_max);
                probs0.thread_elements()[0] = half(p00);
                probs0.thread_elements()[1] = half(p01);
                probs1.thread_elements()[0] = half(p10);
                probs1.thread_elements()[1] = half(p11);
                tile_sum += p00;
                tile_sum += p01;
                tile_sum += p10;
                tile_sum += p11;
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_sum = row_sum * factor + tile_sum;
            row_max = new_max;

#define DF2_PV_MMA(DB_)                                                                  \
            {                                                                            \
                acc_##DB_.thread_elements()[0] *= factor;                                \
                acc_##DB_.thread_elements()[1] *= factor;                                \
                simdgroup_matrix<half, 8, 8> vf0_, vf1_;                                 \
                simdgroup_load(vf0_, sm.Vs + 0 * LDV + (DB_) * 8, LDV);                  \
                simdgroup_multiply_accumulate(acc_##DB_, probs0, vf0_, acc_##DB_);       \
                simdgroup_load(vf1_, sm.Vs + 8 * LDV + (DB_) * 8, LDV);                  \
                simdgroup_multiply_accumulate(acc_##DB_, probs1, vf1_, acc_##DB_);       \
            }
            DF2_FOR_DB16(DF2_PV_MMA)
#undef DF2_PV_MMA
        }

        // Drafter attention keeps this minimal check instead of QsSplitAttnRule: a NaN here only costs a rejected draft, never a wrong token.
        if (simd_any(row_ok && row_sum == 0.0f)) {
            uint q_nf = 0u;
            if (row_ok && row_sum == 0.0f) {
                const device bfloat* qb_ = InLoader::kPooled
                    ? (q_head + size_t(fm) * size_t(D) + size_t(fn))
                    : (reinterpret_cast<const device bfloat*>(b.qs__op_q)
                        + (size_t(head) * size_t(Q_LEN) + size_t(fm)) * size_t(D) + size_t(fn));
                for (int db_ = 0; db_ < 16; ++db_) {
                    const float f0_ = float(qb_[size_t(db_ * 8)]);
                    const float f1_ = float(qb_[size_t(db_ * 8 + 1)]);
                    q_nf |= (uint)(!(metal::fabs(f0_) <= 3.402823466e+38f)) | (uint)(!(metal::fabs(f1_) <= 3.402823466e+38f));
                }
            }
            q_nf |= simd_shuffle_xor(q_nf, ushort(1));
            q_nf |= simd_shuffle_xor(q_nf, ushort(8));
            if (row_ok && row_sum == 0.0f && q_nf != 0u) row_sum = qs_qnan_f32();
        }

        if (row_ok) {
            if (!(metal::fabs(row_max) <= 3.402823466e+38f) || !(metal::fabs(row_sum) <= 3.402823466e+38f)) {
                row_max = qs_qnan_f32();
                row_sum = qs_qnan_f32();
            }
            const size_t at = InLoader::kPooled
                ? ((size_t(split) * size_t(stride_rows) + size_t(req.row0) + size_t(fm)) * size_t(HQ) + size_t(head))
                : ((size_t(split) * size_t(Q_LEN) + size_t(fm)) * size_t(HQ) + size_t(head));
#define DF2_STORE_PART(DB_)                                                              \
            b.qs__op_part[at * size_t(D) + size_t((DB_) * 8) + size_t(fn)] = acc_##DB_.thread_elements()[0]; \
            b.qs__op_part[at * size_t(D) + size_t((DB_) * 8) + size_t(fn) + 1u] = acc_##DB_.thread_elements()[1];
            DF2_FOR_DB16(DF2_STORE_PART)
#undef DF2_STORE_PART
            if (fn == 0) {
                b.qs__op_ml[at * 2u] = row_max;
                b.qs__op_ml[at * 2u + 1u] = row_sum;
            }
        }
#undef DF2_FOR_DB16
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DFLASH2_ATTN_CORE_QKH_HPP
