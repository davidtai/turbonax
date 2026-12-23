// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 KGDAG cores for HINT8 MoE Stage-2 DET5 overflow table construction
//! (`FUSED_MOE_MODE == 46`, `L154`) and deterministic Q31.22 fixed-point finalization with
//! optional fused shared-expert sigmoid-gated residual add (`FUSED_MOE_MODE == 45`,
//! `DET_I32_MODE == 5`, `L158` `WITH_SHARED=1` BF16 & `L316` `WITH_SHARED=0` F32).
//!
//! Zero SMEM (`0 B`), exact op-for-op match against `src/w8a8/hint8_moe_fused.metal`.
#ifndef QS_MOE_DET5_FINALIZE_CORE_QKH_HPP
#define QS_MOE_DET5_FINALIZE_CORE_QKH_HPP

#include "qs_kernel.h"

#if defined(__METAL_VERSION__)
#include <metal_atomic>
#endif

#ifndef TNX_DET5_HT_SIZE
#define TNX_DET5_HT_SIZE 524288u
#endif
#ifndef TNX_DET5_MAX_OVF
#define TNX_DET5_MAX_OVF 262144u
#endif
#ifndef TNX_DET5_BLOOM_WORDS
#define TNX_DET5_BLOOM_WORDS 4096u
#endif
#ifndef TNX_DET5_MAX_PROBE
#define TNX_DET5_MAX_PROBE 128u
#endif
#ifndef TNX_DET5_HASH_MUL
#define TNX_DET5_HASH_MUL 2654435761u
#endif
#ifndef TNX_DET5_K_OUT
#define TNX_DET5_K_OUT 2048u
#endif
#ifndef TNX_DET5_VEC_W
#define TNX_DET5_VEC_W 8u
#endif

static_assert(TNX_DET5_HT_SIZE == 524288u && ((TNX_DET5_HT_SIZE & (TNX_DET5_HT_SIZE - 1u)) == 0u), "DET5 HT_SIZE must be 524288 (power of 2)");
static_assert(TNX_DET5_MAX_OVF == 262144u, "DET5 MAX_OVF must be 262144");
static_assert(TNX_DET5_BLOOM_WORDS == 4096u, "DET5 BLOOM_WORDS must be 4096");
static_assert(TNX_DET5_MAX_PROBE == 128u, "DET5 MAX_PROBE must be 128");
static_assert(TNX_DET5_K_OUT >= 256u && (TNX_DET5_K_OUT % 8u) == 0u, "DET5 K_OUT must be a multiple of 8 >= 256");
static_assert(TNX_DET5_VEC_W == 4u || TNX_DET5_VEC_W == 8u, "DET5 VEC_W must be 4 or 8");

namespace qs_hooks {

struct Det5OvfLogLoader {};
struct Det5TableStore {};

struct Det5AccLoader {
    QS_STATIC_CONSTEXPR qs_u32 kKOut = TNX_DET5_K_OUT;
    QS_STATIC_CONSTEXPR qs_u32 kVecW = TNX_DET5_VEC_W;
};

struct Det5NoSharedPolicyHook {
    QS_STATIC_CONSTEXPR bool kWithShared = false;
};

struct Det5SharedBf16PolicyHook {
    QS_STATIC_CONSTEXPR bool kWithShared = true;
};

struct Det5OutBf16Store {
    QS_STATIC_CONSTEXPR bool kOutIsBf16 = true;
};

struct Det5OutF32Store {
    QS_STATIC_CONSTEXPR bool kOutIsBf16 = false;
};

} // namespace qs_hooks

namespace qs_cores {

template <typename InHook>
struct qs_det5_unwrap_policy {
    typedef InHook loader_t;
    QS_STATIC_CONSTEXPR bool kWithShared = false;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_det5_unwrap_policy<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    QS_STATIC_CONSTEXPR bool kWithShared = Epi::kWithShared;
};

/// `L154` (`hint8_moe_det5_build_table`, `FUSED_MOE_MODE == 46`, zero scalar params):
/// Builds the 524,288-slot open-addressed hash table (`HT_KEY`, `HT_VAL`) + 4,096-word bloom
/// filter (`OVF_BLOOM`) + status word (`HT_STAT`) from the compact DET5 overflow log.
/// Callers must zero-initialize `HT_KEY`, `HT_VAL`, `OVF_BLOOM`, and `HT_STAT` before launch.
struct MoeDet5BuildTableCore {
    template <typename Binding, typename BindingsT, typename ParamsT>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(BindingsT) b,
        QS_PARAM_REF(ParamsT) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__)
        constexpr uint HT_SIZE = TNX_DET5_HT_SIZE;
        constexpr uint HT_MASK = HT_SIZE - 1u;
        constexpr uint MAX_OVF = TNX_DET5_MAX_OVF;
        constexpr uint MAX_PROBE = TNX_DET5_MAX_PROBE;
        constexpr uint HASH_MUL = TNX_DET5_HASH_MUL;
        constexpr uint BLOOM_MASK = (TNX_DET5_BLOOM_WORDS * 32u) - 1u;

        const uint cnt = b.qs__op_ovf_cnt[0];
        if (cnt == 0u) return;

        device metal::atomic_uint* ht_key = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ht_key);
        device metal::atomic_int* ht_val = reinterpret_cast<device metal::atomic_int*>(b.qs__op_ht_val);
        device metal::atomic_uint* ovf_bloom = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_bloom);
        device metal::atomic_uint* ht_stat = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ht_stat);

        const uint tid = qs_tgid3.x * 256u + qs_sgi * 32u + qs_lane;
        if (cnt > MAX_OVF) {
            if (tid == 0u) metal::atomic_fetch_or_explicit(&ht_stat[0], 2u, metal::memory_order_relaxed);
            return;
        }
        if (tid == 0u) metal::atomic_fetch_or_explicit(&ht_stat[0], 1u, metal::memory_order_relaxed);
        if (tid >= cnt) return;

        const uint idx = b.qs__op_ovf_idx[tid];
        const int hi = b.qs__op_ovf_val[tid];
        const uint key = idx + 1u;
        uint slot = (key * HASH_MUL) & HT_MASK;
        bool ok = false;
        for (uint probe = 0u; probe < MAX_PROBE; ++probe) {
            const uint cur = metal::atomic_load_explicit(&ht_key[slot], metal::memory_order_relaxed);
            if (cur == key) {
                ok = true;
                break;
            }
            if (cur == 0u) {
                uint exp = 0u;
                while (!metal::atomic_compare_exchange_weak_explicit(
                           &ht_key[slot], &exp, key, metal::memory_order_relaxed, metal::memory_order_relaxed))
                {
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
            slot = (slot + 1u) & HT_MASK;
        }
        if (ok) {
            metal::atomic_fetch_add_explicit(&ht_val[slot], hi, metal::memory_order_relaxed);
            const uint bbit = (idx >> 2u) & BLOOM_MASK;
            metal::atomic_fetch_or_explicit(&ovf_bloom[bbit >> 5u], 1u << (bbit & 31u), metal::memory_order_relaxed);
        } else {
            metal::atomic_fetch_or_explicit(&ht_stat[0], 2u, metal::memory_order_relaxed);
        }
#else
        (void)b;
#endif
    }
};

/// `L158` (`hint8_moe_det_i32_fin_det5_shared`, `WITH_SHARED=1`, `OUT_T=bf16`, `SH_T=bf16`) and
/// `L316` (`hint8_moe_det_i32_fin_det5`, `WITH_SHARED=0`, `OUT_T=f32`), `FUSED_MOE_MODE == 45`,
/// `DET_I32_MODE == 5`:
/// Finalizes Q31.22 fixed-point `Y_ACC` with DET5 bloom + 524,288-slot overflow hash table
/// (`HT_STAT & 2u -> 0x7fc00000u` canonical qNaN), optionally adding `SHARED * sigmoid(GATE)`.
struct MoeDetI32FinDet5Core {
    template <typename Binding, typename BindingsT, typename ParamsT>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(BindingsT) b,
        QS_PARAM_REF(ParamsT) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef qs_det5_unwrap_policy<typename Binding::in_t> Unwrap;
        typedef typename Unwrap::loader_t Loader;
        typedef typename Binding::store_t Store;

        constexpr uint K_OUT = Loader::kKOut;
        constexpr uint VEC_W = Loader::kVecW;
        constexpr bool WITH_SHARED = Unwrap::kWithShared;
        constexpr bool OUT_IS_BF16 = Store::kOutIsBf16;
        constexpr uint DET5_HT_SIZE = TNX_DET5_HT_SIZE;
        constexpr uint DET5_HT_MASK = DET5_HT_SIZE - 1u;
        constexpr uint DET5_MAX_PROBE = TNX_DET5_MAX_PROBE;
        constexpr uint DET5_HASH_MUL = TNX_DET5_HASH_MUL;
        constexpr uint DET5_BLOOM_MASK = (TNX_DET5_BLOOM_WORDS * 32u) - 1u;
        constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
        const float tnx_nan = as_type<float>(0x7fc00000u);

        static_assert(K_OUT == 2048u && VEC_W == 8u, "Served DET5 finalize requires K_OUT=2048, VEC_W=8");

        const uint c_idx = qs_tgid3.x * 256u + qs_sgi * 32u + qs_lane;
        const uint row = qs_tgid3.y;
        if (row >= p.qs__op_m_rows) return;

        float sg = 0.0f;
        if constexpr (WITH_SHARED) {
            const float sg_lane0 = (qs_lane == 0u) ? (1.0f / (1.0f + metal::exp(-qs_bf16_to_f32(b.qs__op_gate[row])))) : 0.0f;
            sg = metal::simd_broadcast(sg_lane0, 0);
        }
        if (c_idx * VEC_W >= K_OUT) return;

        const size_t col_off = size_t(c_idx) * size_t(VEC_W);
        const size_t off = size_t(row) * size_t(K_OUT) + col_off;

        const uint st = b.qs__op_ht_stat[0];
        const int4 a0 = *(const device int4*)(b.qs__op_y_acc + off);
        float4 f0 = float4(a0) * INV_Q22;
        float4 f1 = float4(0.0f);
        if constexpr (VEC_W == 8u) {
            const int4 a1 = *(const device int4*)(b.qs__op_y_acc + off + 4u);
            f1 = float4(a1) * INV_Q22;
        }

        if ((st & 2u) != 0u) {
            f0 = float4(tnx_nan);
            f1 = float4(tnx_nan);
        } else if ((st & 1u) != 0u) {
            const uint b0 = (uint(off) >> 2u) & DET5_BLOOM_MASK;
            if ((b.qs__op_ovf_bloom[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint key = uint(off + size_t(j)) + 1u;
                    uint slot = (key * DET5_HASH_MUL) & DET5_HT_MASK;
                    for (uint probe = 0u; probe < DET5_MAX_PROBE; ++probe) {
                        const uint cur = b.qs__op_ht_key[slot];
                        if (cur == key) {
                            f0[j] = metal::fma(float(b.qs__op_ht_val[slot]), 32.0f, f0[j]);
                            break;
                        }
                        if (cur == 0u) break;
                        slot = (slot + 1u) & DET5_HT_MASK;
                    }
                }
            }
            if constexpr (VEC_W == 8u) {
                const uint b1 = (uint(off + 4u) >> 2u) & DET5_BLOOM_MASK;
                if ((b.qs__op_ovf_bloom[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        const uint key = uint(off + size_t(4 + j)) + 1u;
                        uint slot = (key * DET5_HASH_MUL) & DET5_HT_MASK;
                        for (uint probe = 0u; probe < DET5_MAX_PROBE; ++probe) {
                            const uint cur = b.qs__op_ht_key[slot];
                            if (cur == key) {
                                f1[j] = metal::fma(float(b.qs__op_ht_val[slot]), 32.0f, f1[j]);
                                break;
                            }
                            if (cur == 0u) break;
                            slot = (slot + 1u) & DET5_HT_MASK;
                        }
                    }
                }
            }
        }

        if constexpr (WITH_SHARED) {
            const uint4 su = *(const device uint4*)(b.qs__op_shared + off);
            f0 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.xy)), float4(sg), f0);
            f1 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.zw)), float4(sg), f1);
        }

        if constexpr (OUT_IS_BF16) {
            *(device uint4*)(b.qs__op_y + off) = uint4(as_type<uint2>(vec<bfloat, 4>(f0)), as_type<uint2>(vec<bfloat, 4>(f1)));
        } else {
            *(device float4*)(b.qs__op_y + off) = f0;
            if constexpr (VEC_W == 8u) {
                *(device float4*)(b.qs__op_y + off + 4u) = f1;
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_DET5_FINALIZE_CORE_QKH_HPP
