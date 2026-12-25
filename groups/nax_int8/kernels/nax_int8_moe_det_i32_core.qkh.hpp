// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Deterministic Unbounded `DET_I32=2` (Q31.22) MoE Stage-2 Finalizer
// (`FUSED_MOE_MODE == 45`, `DET_I32_MODE == 2`) with swappable plain vs shared-expert sigmoid-gate store.
//
// Exact 0-ULP match with TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.metal` `FUSED_MOE_MODE == 45`):
//   - `MoeDetI32AccLoader` (`Binding::in_t`): vector-8 `int4` load from `y_acc` scaled by `2^-22`,
//     with lazy row-hoisted `y_ovf[0]` + `y_row_ovf[row >> 5]` bitmask check folding `y_hi * 32.0f`.
//   - `MoeDetI32PlainBf16Store` (`Binding::store_t`): vectorized `uint4` (`bfloat4 x 2`) store.
//   - `MoeDetI32SharedGateBf16Store` (`Binding::store_t`): fuses `sigmoid(gate[row]) * shared[off]`
//     via `simd_broadcast` + `metal::fma` before vectorized `uint4` store.
//
// Grid: `(ceilDiv(k_out / 8, 32), m_rows, 1)`, TG: `(32, 1, 1)`.

#ifndef QS_NAX_INT8_MOE_DET_I32_CORE_QKH_HPP
#define QS_NAX_INT8_MOE_DET_I32_CORE_QKH_HPP

namespace qs_hooks {

struct MoeDetI32AccLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_acc[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_vec8(
        QS_CONST_REF(Bindings) b,
        uint row,
        size_t off,
        thread float4& f0,
        thread float4& f1
    ) {
        constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
        const device int* y_acc = reinterpret_cast<const device int*>(b.qs__op_y_acc);
        const device int* y_hi = reinterpret_cast<const device int*>(b.qs__op_y_hi);
        const device uint* y_ovf = reinterpret_cast<const device uint*>(b.qs__op_y_ovf);
        const device uint* y_row_ovf = reinterpret_cast<const device uint*>(b.qs__op_y_row_ovf);

        const bool has_hi = (y_ovf[0] != 0u);
        const int4 a0 = *reinterpret_cast<const device int4*>(y_acc + off);
        const int4 a1 = *reinterpret_cast<const device int4*>(y_acc + off + 4u);
        f0 = float4(a0) * INV_Q22;
        f1 = float4(a1) * INV_Q22;

        if (has_hi && ((y_row_ovf[row >> 5u] & (1u << (row & 31u))) != 0u)) {
            const int4 h0 = *reinterpret_cast<const device int4*>(y_hi + off);
            const int4 h1 = *reinterpret_cast<const device int4*>(y_hi + off + 4u);
            f0 = metal::fma(float4(h0), float4(32.0f), f0);
            f1 = metal::fma(float4(h1), float4(32.0f), f1);
        }
    }
#endif
};

/// Served Qwen4 INT8 prefill `DET_I32=5` (`FUSED_MOE_MODE == 45`, `DET_I32_MODE == 5`) accumulator
/// loader (`Binding::in_t` swappable onto `MoeDetI32FinalizeCore`).
/// Reads `y_acc` scaled by `2^-22`, checks `ht_stat[0]` (bit 1 -> qNaN overflow poison, bit 0 ->
/// 4096-word bloom filter `ovf_bloom` + 524288-slot linear-probe hash table `ht_key`/`ht_val`).
struct MoeDet5AccLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_acc[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_vec8(
        QS_CONST_REF(Bindings) b,
        uint /*row*/,
        size_t off,
        thread float4& f0,
        thread float4& f1
    ) {
        constexpr uint DET5_HT_SIZE = 524288u;
        constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
        const float qnan = as_type<float>(0x7fc00000u);

        const device int* y_acc = reinterpret_cast<const device int*>(b.qs__op_y_acc);
        const device uint* ht_key = reinterpret_cast<const device uint*>(b.qs__op_ht_key);
        const device int* ht_val = reinterpret_cast<const device int*>(b.qs__op_ht_val);
        const device uint* ovf_bloom = reinterpret_cast<const device uint*>(b.qs__op_ovf_bloom);
        const device uint* ht_stat = reinterpret_cast<const device uint*>(b.qs__op_ht_stat);

        const uint st = ht_stat[0];
        const int4 a0 = *reinterpret_cast<const device int4*>(y_acc + off);
        const int4 a1 = *reinterpret_cast<const device int4*>(y_acc + off + 4u);
        f0 = float4(a0) * INV_Q22;
        f1 = float4(a1) * INV_Q22;

        if ((st & 2u) != 0u) {
            f0 = float4(qnan);
            f1 = float4(qnan);
        } else if ((st & 1u) != 0u) {
            const uint b0 = (uint(off) >> 2u) & 131071u;
            if ((ovf_bloom[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint key = uint(off + size_t(j)) + 1u;
                    uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
                    for (uint p = 0u; p < 128u; ++p) {
                        const uint cur = ht_key[slot];
                        if (cur == key) {
                            f0[j] = metal::fma(float(ht_val[slot]), 32.0f, f0[j]);
                            break;
                        }
                        if (cur == 0u) break;
                        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
                    }
                }
            }
            const uint b1 = (uint(off + 4u) >> 2u) & 131071u;
            if ((ovf_bloom[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint key = uint(off + size_t(4 + j)) + 1u;
                    uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
                    for (uint p = 0u; p < 128u; ++p) {
                        const uint cur = ht_key[slot];
                        if (cur == key) {
                            f1[j] = metal::fma(float(ht_val[slot]), 32.0f, f1[j]);
                            break;
                        }
                        if (cur == 0u) break;
                        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
                    }
                }
            }
        }
    }
#endif
};

/// `DET_I32=5` compact overflow-log loader (`Binding::in_t` for `MoeDet5HashBuildCore`).
struct MoeDet5OvfLogLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_ovf_idx[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_count(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_ovf_cnt)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_entry(
        QS_CONST_REF(Bindings) b,
        uint tid,
        thread uint& idx,
        thread int& hi
    ) {
        idx = reinterpret_cast<const device uint*>(b.qs__op_ovf_idx)[tid];
        hi = reinterpret_cast<const device int*>(b.qs__op_ovf_val)[tid];
    }
#endif
};

/// `DET_I32=5` hash-table value store (`ht_val` [`i32`]) chained after `MoeDet5HashMetaStore`.
struct MoeDet5HashValStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ht_val[ctx.col_idx] = (qs_i32)v;
        return (qs_i32)v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void add_val(QS_CONST_REF(Bindings) b, uint slot, int hi) {
        device int* ht_val = reinterpret_cast<device int*>(b.qs__op_ht_val);
        atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_int*>(ht_val + slot),
            hi,
            memory_order_relaxed
        );
    }
#endif
};

/// `DET_I32=5` hash-table metadata + open-addressed CAS insert store (`ht_key`, `ovf_bloom`, `ht_stat` [`u32`]).
struct MoeDet5HashMetaStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ht_key[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void mark_stat(QS_CONST_REF(Bindings) b, uint bit) {
        device uint* ht_stat = reinterpret_cast<device uint*>(b.qs__op_ht_stat);
        atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(ht_stat), bit, memory_order_relaxed);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool insert_key_and_bloom(
        QS_CONST_REF(Bindings) b,
        uint idx,
        thread uint& out_slot
    ) {
        device uint* ht_key = reinterpret_cast<device uint*>(b.qs__op_ht_key);
        device uint* ovf_bloom = reinterpret_cast<device uint*>(b.qs__op_ovf_bloom);
        const uint key = idx + 1u;
        uint slot = (key * 2654435761u) & 524287u;
        bool ok = false;
        for (uint p = 0u; p < 128u; ++p) {
            const uint cur = atomic_load_explicit(
                reinterpret_cast<device atomic_uint*>(ht_key + slot),
                memory_order_relaxed
            );
            if (cur == key) {
                ok = true;
                break;
            }
            if (cur == 0u) {
                uint exp = 0u;
                while (!atomic_compare_exchange_weak_explicit(
                    reinterpret_cast<device atomic_uint*>(ht_key + slot),
                    &exp,
                    key,
                    memory_order_relaxed,
                    memory_order_relaxed
                )) {
                    if (exp == key) {
                        ok = true;
                        break;
                    }
                    if (exp != 0u) break;
                }
                if (exp == 0u) {
                    ok = true;
                    break;
                }
                if (ok) break;
            }
            slot = (slot + 1u) & 524287u;
        }
        if (ok) {
            out_slot = slot;
            const uint bbit = (idx >> 2u) & 131071u;
            atomic_fetch_or_explicit(
                reinterpret_cast<device atomic_uint*>(ovf_bloom + (bbit >> 5u)),
                1u << (bbit & 31u),
                memory_order_relaxed
            );
            return true;
        }
        return false;
    }
#endif
};

template <typename StoreT>
struct MoeDet5HashStoreUnwrap {
    typedef StoreT meta_t;
    typedef StoreT val_t;
};

template <typename Pro, typename MetaS, typename ValS>
struct MoeDet5HashStoreUnwrap<::QsChain<Pro, MetaS, ValS>> {
    typedef MetaS meta_t;
    typedef ValS val_t;
};

struct MoeDetI32PlainBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gate(QS_CONST_REF(Bindings), uint, uint) {
        return 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finish_and_store_vec8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float /*sg*/,
        float4 f0,
        float4 f1
    ) {
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        *reinterpret_cast<device uint4*>(y_out + off) = uint4(
            as_type<uint2>(vec<bfloat, 4>(f0)),
            as_type<uint2>(vec<bfloat, 4>(f1))
        );
    }
#endif
};

struct MoeDetI32SharedGateBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gate(QS_CONST_REF(Bindings) b, uint row, uint lane) {
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        const float sg_lane0 = (lane == 0u) ? (1.0f / (1.0f + metal::exp(-float(gate[row])))) : 0.0f;
        return simd_broadcast(sg_lane0, ushort(0));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finish_and_store_vec8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float sg,
        float4 f0,
        float4 f1
    ) {
        const device bfloat* shared = reinterpret_cast<const device bfloat*>(b.qs__op_shared);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        const uint4 su = *reinterpret_cast<const device uint4*>(shared + off);
        f0 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.xy)), float4(sg), f0);
        f1 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.zw)), float4(sg), f1);
        *reinterpret_cast<device uint4*>(y_out + off) = uint4(
            as_type<uint2>(vec<bfloat, 4>(f0)),
            as_type<uint2>(vec<bfloat, 4>(f1))
        );
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable Deterministic `DET_I32=2` MoE Stage-2 Finalizer Core (`VEC_W=8`).
/// Grid: `(ceilDiv(k_out / 8, 32), m_rows, 1)`, TG: `(32, 1, 1)`.
struct MoeDetI32FinalizeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint m_rows = p.qs__op_m_rows;
        const uint k_out = p.qs__op_k_out;
        const uint lane = QS_HW_LANE_ID();
        const uint c_idx = qs_tgid3.x * 32u + lane;
        const uint row = qs_tgid3.y;
        if (row >= m_rows) return;

        // Must execute uniformly across all 32 lanes in simdgroup for `simd_broadcast`!
        const float sg = Store::load_gate(b, row, lane);
        if (c_idx * 8u >= k_out) return;

        const size_t off = size_t(row) * size_t(k_out) + size_t(c_idx) * 8u;
        float4 f0 = float4(0.0f);
        float4 f1 = float4(0.0f);
        Loader::load_vec8(b, row, off, f0, f1);
        Store::finish_and_store_vec8(b, off, sg, f0, f1);
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable `DET_I32=5` Compact-Log -> 524288-Slot Hash Table + 4096-Word Bloom Filter Builder
/// (`FUSED_MOE_MODE == 46`, `25b193e:src/w8a8/hint8_moe_fused.metal:10779-10817`).
/// Grid: `(1024, 1, 1)`, TG: `(256, 1, 1)` (262,144 threads matching log capacity).
/// Zero-initialized outputs: `ht_key[524288]`, `ht_val[524288]`, `ovf_bloom[4096]`, `ht_stat[1]`.
struct MoeDet5HashBuildCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename ::qs_hooks::MoeDet5HashStoreUnwrap<typename Binding::store_t>::meta_t MetaStore;
        typedef typename ::qs_hooks::MoeDet5HashStoreUnwrap<typename Binding::store_t>::val_t ValStore;

        const uint max_log = p.qs__op_max_log;
        const uint cnt = Loader::load_count(b);
        if (cnt == 0u) return;
        const uint tid = qs_tgid3.x * 256u + (QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        if (cnt > max_log) {
            if (tid == 0u) MetaStore::mark_stat(b, 2u);
            return;
        }
        if (tid == 0u) MetaStore::mark_stat(b, 1u);
        if (tid >= cnt) return;

        uint idx = 0u;
        int hi = 0;
        Loader::load_entry(b, tid, idx, hi);
        uint slot = 0u;
        if (MetaStore::insert_key_and_bloom(b, idx, slot)) {
            ValStore::add_val(b, slot, hi);
        } else {
            MetaStore::mark_stat(b, 2u);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_MOE_DET_I32_CORE_QKH_HPP
