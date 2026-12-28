// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA KV Statistics & INT8 Quantization Cores (`hd = 256`, BF16):
//   1. `QsaKvStatsPartCore`  (`QSA_KERNEL == 22`, `tnx_qsa_kvstats_part`, `T = bfloat16`)
//   2. `QsaKvStatsMergeCore` (`QSA_KERNEL == 23`, `tnx_qsa_kvstats_merge`)
//   3. `QsaKvPrep256Core`    (`QSA_KERNEL == 24`, `tnx_qsa_kvprep_256`, `T = bfloat16`,
//                             ONE core with swappable `QsaKvBlockPackedStore` (`BLK_KV=1`)
//                             and `QsaKvFlatStore` (`BLK_KV=0`) store hooks!)
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal`, zero direct buffer
// accesses in cores, zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_KVPREP_CORE_QKH_HPP
#define QS_QSA_KVPREP_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "quant/fwht_butterfly.qkh.hpp"

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaKvPrep cores require HEAD_DIM == 256");

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// `max(acc, |x|)` that keeps a NaN. It carries the max as a float, because the K sum uses the same registers and
/// the same threadgroup memory.
static QS_DEVICE QS_FORCEINLINE float qsa_kv_absmax_step(float acc, float x) {
    return as_type<float>(qs_absmax_bits_f32(as_type<uint>(acc), x));
}
#endif

// ── 1. Hooks for `QsaKvStatsPartCore` ────────────────────────────────────────

struct QsaKvStridedBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void accumulate_split(
        QS_CONST_REF(Bindings) b,
        bool is_v,
        uint kvh,
        uint l_beg,
        uint l_end,
        uint sg,
        uint d0,
        uint k_s1,
        uint k_s2,
        uint k_s3,
        uint v_s1,
        uint v_s2,
        uint v_s3,
        thread float& a0,
        thread float& a1,
        thread float& a2,
        thread float& a3,
        thread float& a4,
        thread float& a5,
        thread float& a6,
        thread float& a7
    ) {
        const device bfloat* src = is_v
            ? reinterpret_cast<const device bfloat*>(b.qs__op_v)
            : reinterpret_cast<const device bfloat*>(b.qs__op_k);
        const size_t s1 = is_v ? (size_t)v_s1 : (size_t)k_s1;
        const size_t s2 = is_v ? (size_t)v_s2 : (size_t)k_s2;
        const size_t s3 = is_v ? (size_t)v_s3 : (size_t)k_s3;
        const size_t base = (size_t)kvh * s1;
        const bool vec_ok = (s3 == 1ul) && ((reinterpret_cast<ulong>(src) & 15ul) == 0ul) &&
            ((s1 & 7ul) == 0ul) && ((s2 & 7ul) == 0ul);

        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
        a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;

        for (uint l = l_beg + sg; l < l_end; l += 8u) {
            const size_t row_off = base + (size_t)l * s2;
            float x0, x1, x2, x3, x4, x5, x6, x7;
            if (vec_ok) {
                const metal::vec<bfloat, 8> xv = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(src + row_off + d0);
                x0 = float(xv[0]); x1 = float(xv[1]); x2 = float(xv[2]); x3 = float(xv[3]);
                x4 = float(xv[4]); x5 = float(xv[5]); x6 = float(xv[6]); x7 = float(xv[7]);
            } else {
                x0 = float(src[row_off + (size_t)(d0 + 0u) * s3]);
                x1 = float(src[row_off + (size_t)(d0 + 1u) * s3]);
                x2 = float(src[row_off + (size_t)(d0 + 2u) * s3]);
                x3 = float(src[row_off + (size_t)(d0 + 3u) * s3]);
                x4 = float(src[row_off + (size_t)(d0 + 4u) * s3]);
                x5 = float(src[row_off + (size_t)(d0 + 5u) * s3]);
                x6 = float(src[row_off + (size_t)(d0 + 6u) * s3]);
                x7 = float(src[row_off + (size_t)(d0 + 7u) * s3]);
            }
            if (is_v) {
                a0 = qsa_kv_absmax_step(a0, x0);
                a1 = qsa_kv_absmax_step(a1, x1);
                a2 = qsa_kv_absmax_step(a2, x2);
                a3 = qsa_kv_absmax_step(a3, x3);
                a4 = qsa_kv_absmax_step(a4, x4);
                a5 = qsa_kv_absmax_step(a5, x5);
                a6 = qsa_kv_absmax_step(a6, x6);
                a7 = qsa_kv_absmax_step(a7, x7);
            } else {
                a0 += x0; a1 += x1; a2 += x2; a3 += x3;
                a4 += x4; a5 += x5; a6 += x6; a7 += x7;
            }
        }
    }
#endif
};

struct QsaKvStatsPartStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_part[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_elem(
        QS_CONST_REF(Bindings) b,
        uint yk,
        uint n_splits,
        uint sp,
        uint col,
        float res
    ) {
        device float* part = reinterpret_cast<device float*>(b.qs__op_part);
        part[((size_t)yk * (size_t)n_splits + (size_t)sp) * 256ul + (size_t)col] = res;
    }
#endif
};

// ── 2. Hooks for `QsaKvStatsMergeCore` ───────────────────────────────────────

struct QsaKvStatsPartLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_part[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_and_reduce(
        QS_CONST_REF(Bindings) b,
        uint hkv,
        uint kvh,
        uint n_splits,
        uint col,
        thread float& k_sum,
        thread float& v_mx
    ) {
        const device float* part = reinterpret_cast<const device float*>(b.qs__op_part);
        const size_t k_off = (size_t)kvh * (size_t)n_splits * 256ul + (size_t)col;
        const size_t v_off = ((size_t)hkv + (size_t)kvh) * (size_t)n_splits * 256ul + (size_t)col;
        k_sum = 0.0f;
        v_mx = 0.0f;
        for (uint sp = 0u; sp < n_splits; ++sp) {
            k_sum += part[k_off + (size_t)sp * 256ul];
            v_mx = qsa_kv_absmax_step(v_mx, part[v_off + (size_t)sp * 256ul]);
        }
    }
#endif
};

struct QsaKvStatsMergeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_mu[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_stats(
        QS_CONST_REF(Bindings) b,
        uint kvh,
        uint col,
        float mu_val,
        float vm_val
    ) {
        device float* k_mu = reinterpret_cast<device float*>(b.qs__op_k_mu);
        device float* vm = reinterpret_cast<device float*>(b.qs__op_vm);
        const size_t out_off = (size_t)kvh * 256ul + (size_t)col;
        k_mu[out_off] = mu_val;
        vm[out_off] = vm_val;
    }
#endif
};

// ── 3. Hooks for `QsaKvPrep256Core` (swappable BLK_KV=1 vs BLK_KV=0 store) ───

struct QsaKvPrepBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_k_and_mu(
        QS_CONST_REF(Bindings) b,
        uint h,
        uint l,
        uint c0,
        uint k_s1,
        uint k_s2,
        uint k_s3,
        uint mu_s1,
        uint mu_s2,
        thread float4& kx0,
        thread float4& kx1,
        thread float4& mu0,
        thread float4& mu1
    ) {
        const device float* mu_ptr = reinterpret_cast<const device float*>(b.qs__op_k_mu) + (size_t)h * (size_t)mu_s1;
        const size_t ms2 = (size_t)mu_s2;
        mu0 = (ms2 == 1ul && ((reinterpret_cast<ulong>(mu_ptr + c0)) & 15ul) == 0ul)
            ? *reinterpret_cast<const device float4*>(mu_ptr + c0)
            : float4(mu_ptr[(size_t)(c0 + 0u) * ms2], mu_ptr[(size_t)(c0 + 1u) * ms2],
                     mu_ptr[(size_t)(c0 + 2u) * ms2], mu_ptr[(size_t)(c0 + 3u) * ms2]);
        mu1 = (ms2 == 1ul && ((reinterpret_cast<ulong>(mu_ptr + c0 + 4u)) & 15ul) == 0ul)
            ? *reinterpret_cast<const device float4*>(mu_ptr + c0 + 4u)
            : float4(mu_ptr[(size_t)(c0 + 4u) * ms2], mu_ptr[(size_t)(c0 + 5u) * ms2],
                     mu_ptr[(size_t)(c0 + 6u) * ms2], mu_ptr[(size_t)(c0 + 7u) * ms2]);

        const device bfloat* k = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        const size_t k_off = (size_t)h * (size_t)k_s1 + (size_t)l * (size_t)k_s2;
        const size_t skd = (size_t)k_s3;
        if (skd == 1ul && ((reinterpret_cast<ulong>(k + k_off + c0)) & 7ul) == 0ul) {
            kx0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(k + k_off + c0));
            kx1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(k + k_off + c0 + 4u));
        } else {
            kx0 = float4(
                float(k[k_off + (size_t)(c0 + 0u) * skd]), float(k[k_off + (size_t)(c0 + 1u) * skd]),
                float(k[k_off + (size_t)(c0 + 2u) * skd]), float(k[k_off + (size_t)(c0 + 3u) * skd]));
            kx1 = float4(
                float(k[k_off + (size_t)(c0 + 4u) * skd]), float(k[k_off + (size_t)(c0 + 5u) * skd]),
                float(k[k_off + (size_t)(c0 + 6u) * skd]), float(k[k_off + (size_t)(c0 + 7u) * skd]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_v_and_vm(
        QS_CONST_REF(Bindings) b,
        uint h,
        uint l,
        uint c0,
        uint v_s1,
        uint v_s2,
        uint v_s3,
        uint vm_s1,
        uint vm_s2,
        thread float4& vx0,
        thread float4& vx1,
        thread float4& sc0,
        thread float4& sc1
    ) {
        const device float* vm_ptr = reinterpret_cast<const device float*>(b.qs__op_vm) + (size_t)h * (size_t)vm_s1;
        const size_t vs2 = (size_t)vm_s2;
        sc0 = float4(
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 0u) * vs2], 1e-20f),
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 1u) * vs2], 1e-20f),
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 2u) * vs2], 1e-20f),
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 3u) * vs2], 1e-20f)) / 127.0f;
        sc1 = float4(
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 4u) * vs2], 1e-20f),
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 5u) * vs2], 1e-20f),
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 6u) * vs2], 1e-20f),
            qs_floor_scale_f32(vm_ptr[(size_t)(c0 + 7u) * vs2], 1e-20f)) / 127.0f;

        const device bfloat* v = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        const size_t v_off = (size_t)h * (size_t)v_s1 + (size_t)l * (size_t)v_s2;
        const size_t svd = (size_t)v_s3;
        if (svd == 1ul && ((reinterpret_cast<ulong>(v + v_off + c0)) & 7ul) == 0ul) {
            vx0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(v + v_off + c0));
            vx1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(v + v_off + c0 + 4u));
        } else {
            vx0 = float4(
                float(v[v_off + (size_t)(c0 + 0u) * svd]), float(v[v_off + (size_t)(c0 + 1u) * svd]),
                float(v[v_off + (size_t)(c0 + 2u) * svd]), float(v[v_off + (size_t)(c0 + 3u) * svd]));
            vx1 = float4(
                float(v[v_off + (size_t)(c0 + 4u) * svd]), float(v[v_off + (size_t)(c0 + 5u) * svd]),
                float(v[v_off + (size_t)(c0 + 6u) * svd]), float(v[v_off + (size_t)(c0 + 7u) * svd]));
        }
    }
#endif
};

/// Block-packed `[KVH, n_blk, 8, 4, 32]` store hook matching `BLK_KV=1, BLK_KV_VEC=0` (served L257).
struct QsaKvBlockPackedStore {
    QS_STATIC_CONSTEXPR bool kBlkKv = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_kq[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE size_t byte_offset(
        uint h, uint l, uint r, uint n_blk, uint lane
    ) {
        (void)r;
        const size_t blk_sub = (size_t)((lane & 3u) * 8u);
        return ((size_t)h * (size_t)n_blk + (size_t)(l >> 2u)) * 1024ul +
               (size_t)(lane >> 2u) * 128ul + (size_t)(l & 3u) * 32ul + blk_sub;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_k_pad_zero(
        QS_CONST_REF(Bindings) b, size_t off, uint r, uint lane
    ) {
        device int8_t* kq = reinterpret_cast<device int8_t*>(b.qs__op_kq);
        device int8_t* vq = reinterpret_cast<device int8_t*>(b.qs__op_vq);
        device float* ks = reinterpret_cast<device float*>(b.qs__op_ks);
        *reinterpret_cast<device uint2*>(kq + off) = uint2(0u, 0u);
        *reinterpret_cast<device uint2*>(vq + off) = uint2(0u, 0u);
        if (lane == 0u) ks[r] = 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_kv(
        QS_CONST_REF(Bindings) b,
        size_t off,
        uint r,
        uint lane,
        char4 kq0,
        char4 kq1,
        float ksc,
        char4 vq0,
        char4 vq1
    ) {
        device int8_t* kq = reinterpret_cast<device int8_t*>(b.qs__op_kq);
        device int8_t* vq = reinterpret_cast<device int8_t*>(b.qs__op_vq);
        device float* ks = reinterpret_cast<device float*>(b.qs__op_ks);
        *reinterpret_cast<device uint2*>(kq + off) = uint2(as_type<uint>(kq0), as_type<uint>(kq1));
        if (lane == 0u) ks[r] = ksc;
        *reinterpret_cast<device uint2*>(vq + off) = uint2(as_type<uint>(vq0), as_type<uint>(vq1));
    }
#endif
};

/// Flat `[1, KVH, L, 256]` store hook matching `BLK_KV=0, BLK_KV_VEC=0` (served L761).
struct QsaKvFlatStore {
    QS_STATIC_CONSTEXPR bool kBlkKv = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_kq[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE size_t byte_offset(
        uint h, uint l, uint r, uint n_blk, uint lane
    ) {
        (void)h; (void)l; (void)n_blk;
        return (size_t)r * 256ul + (size_t)lane * 8ul;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_k_pad_zero(
        QS_CONST_REF(Bindings) b, size_t off, uint r, uint lane
    ) {
        (void)b; (void)off; (void)r; (void)lane;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_kv(
        QS_CONST_REF(Bindings) b,
        size_t off,
        uint r,
        uint lane,
        char4 kq0,
        char4 kq1,
        float ksc,
        char4 vq0,
        char4 vq1
    ) {
        device int8_t* kq = reinterpret_cast<device int8_t*>(b.qs__op_kq);
        device int8_t* vq = reinterpret_cast<device int8_t*>(b.qs__op_vq);
        device float* ks = reinterpret_cast<device float*>(b.qs__op_ks);
        *reinterpret_cast<device uint2*>(kq + off) = uint2(as_type<uint>(kq0), as_type<uint>(kq1));
        if (lane == 0u) ks[r] = ksc;
        *reinterpret_cast<device uint2*>(vq + off) = uint2(as_type<uint>(vq0), as_type<uint>(vq1));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Grid: `(n_splits, hkv * 2, 1)`, TG: `(32, 8, 1)` (8 simdgroups per TG, `smem = 8192 B`).
struct QsaKvStatsPartCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 8u * 256u * 4u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint hkv = p.qs__op_hkv;
        const uint k_len = p.qs__op_k_len;
        const uint n_splits = p.qs__op_n_splits;
        const uint sp = QS_BLOCK_IDX_X();
        const uint yk = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        if (sp >= n_splits || yk >= 2u * hkv) return;

        const bool is_v = (yk >= hkv);
        const uint kvh = is_v ? (yk - hkv) : yk;
        const uint l_per_sp = (k_len + n_splits - 1u) / n_splits;
        const uint l_beg = sp * l_per_sp;
        const uint l_end = metal::min(l_beg + l_per_sp, k_len);
        const uint d0 = lane * 8u;

        float a0, a1, a2, a3, a4, a5, a6, a7;
        Loader::accumulate_split(
            b, is_v, kvh, l_beg, l_end, sg, d0,
            p.qs__op_k_s1, p.qs__op_k_s2, p.qs__op_k_s3,
            p.qs__op_v_s1, p.qs__op_v_s2, p.qs__op_v_s3,
            a0, a1, a2, a3, a4, a5, a6, a7);

        threadgroup float* sm = reinterpret_cast<threadgroup float*>(smem);
        const uint sm_row = sg * 256u + d0;
        sm[sm_row + 0u] = a0; sm[sm_row + 1u] = a1; sm[sm_row + 2u] = a2; sm[sm_row + 3u] = a3;
        sm[sm_row + 4u] = a4; sm[sm_row + 5u] = a5; sm[sm_row + 6u] = a6; sm[sm_row + 7u] = a7;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint col = sg * 32u + lane;
        float res = sm[col];
        if (is_v) {
#pragma clang loop unroll(full)
            for (uint r = 1u; r < 8u; ++r) res = ::qs_hooks::qsa_kv_absmax_step(res, sm[r * 256u + col]);
        } else {
#pragma clang loop unroll(full)
            for (uint r = 1u; r < 8u; ++r) res += sm[r * 256u + col];
        }
        Store::store_elem(b, yk, n_splits, sp, col, res);
#else
        (void)b;
        (void)p;
#endif
    }
};

// Grid: `(1, hkv, 1)`, TG: `(256, 1, 1)`, `smem = 0`.
struct QsaKvStatsMergeCore {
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
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint hkv = p.qs__op_hkv;
        const uint k_len = p.qs__op_k_len;
        const uint n_splits = p.qs__op_n_splits;
        const uint col = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const uint kvh = QS_BLOCK_IDX_Y();
        if (kvh >= hkv || col >= 256u) return;

        float k_sum, v_mx;
        Loader::load_and_reduce(b, hkv, kvh, n_splits, col, k_sum, v_mx);
        const float denom = float(metal::max(k_len, 1u));
        Store::store_stats(b, kvh, col, k_sum / denom, v_mx);
#else
        (void)b;
        (void)p;
#endif
    }
};

// Grid: `(ceil(hkv * L_pad / 8), 1, 1)`, TG: `(256, 1, 1)` (8 SGs/TG, 1 SG per `(h, l)` row).
struct QsaKvPrep256Core {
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
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint hkv = p.qs__op_hkv;
        const uint kv_len = p.qs__op_kv_len;
        const uint n_blk = (kv_len + 3u) >> 2u;
        const uint l_pad = Store::kBlkKv ? (n_blk * 4u) : kv_len;
        const uint r = QS_BLOCK_IDX_X() * 8u + QS_HW_WARP_ID();
        if (r >= hkv * l_pad) return;

        const uint h = r / l_pad;
        const uint l = r - h * l_pad;
        const uint lane = QS_HW_LANE_ID();
        const uint c0 = lane * 8u;
        const size_t off = Store::byte_offset(h, l, r, n_blk, lane);

        if (l >= kv_len) {
            Store::store_k_pad_zero(b, off, r, lane);
            return;
        }

        float4 kx0, kx1, mu0, mu1;
        Loader::load_k_and_mu(
            b, h, l, c0,
            p.qs__op_k_s1, p.qs__op_k_s2, p.qs__op_k_s3,
            p.qs__op_mu_s1, p.qs__op_mu_s2,
            kx0, kx1, mu0, mu1);

        const float4 ky0 = kx0 - mu0;
        const float4 ky1 = kx1 - mu1;
        const float amax = qs_simd_absmax_f32(::qs_fwht::absmax8_bits<false>(
            ky0.x, ky0.y, ky0.z, ky0.w, ky1.x, ky1.y, ky1.z, ky1.w));
        const float ksc = qs_floor_scale_f32(amax, 1e-20f) / 127.0f;
        const char4 kq0 = char4(metal::clamp(int4(metal::rint(ky0 / ksc)), int4(-127), int4(127)));
        const char4 kq1 = char4(metal::clamp(int4(metal::rint(ky1 / ksc)), int4(-127), int4(127)));

        float4 vx0, vx1, sc0, sc1;
        Loader::load_v_and_vm(
            b, h, l, c0,
            p.qs__op_v_s1, p.qs__op_v_s2, p.qs__op_v_s3,
            p.qs__op_vm_s1, p.qs__op_vm_s2,
            vx0, vx1, sc0, sc1);

        const char4 vq0 = char4(metal::clamp(int4(metal::rint(vx0 / sc0)), int4(-127), int4(127)));
        const char4 vq1 = char4(metal::clamp(int4(metal::rint(vx1 / sc1)), int4(-127), int4(127)));

        Store::store_kv(b, off, r, lane, kq0, kq1, ksc, vq0, vq1);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_KVPREP_CORE_QKH_HPP
