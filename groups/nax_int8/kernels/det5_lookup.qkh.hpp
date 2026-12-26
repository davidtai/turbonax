// SPDX-License-Identifier: Apache-2.0
// Single-owner DET5 Q31.22 overflow bloom + open-addressed hash table lookup helpers.
//
// Shared by `MoeDetI32FinDet5Core` (`groups/nax_int8/kernels/moe_det5_finalize_core.qkh.hpp`)
// and `DenseFoldDet5DnBf16Store` (`groups/dense_int8/kernels/dense_int8_hooks.qkh.hpp`).

#ifndef QS_NAX_INT8_DET5_LOOKUP_QKH_HPP
#define QS_NAX_INT8_DET5_LOOKUP_QKH_HPP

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

static_assert(TNX_DET5_HT_SIZE == 524288u && ((TNX_DET5_HT_SIZE & (TNX_DET5_HT_SIZE - 1u)) == 0u), "DET5 HT_SIZE must be 524288 (power of 2)");
static_assert(TNX_DET5_MAX_OVF == 262144u, "DET5 MAX_OVF must be 262144");
static_assert(TNX_DET5_BLOOM_WORDS == 4096u, "DET5 BLOOM_WORDS must be 4096");
static_assert(TNX_DET5_MAX_PROBE == 128u, "DET5 MAX_PROBE must be 128");

#if defined(__METAL_VERSION__)
#include <metal_stdlib>

namespace qs_det5 {

static QS_DEVICE QS_FORCEINLINE float probe_elem(
    uint off,
    float base_val,
    const device uint* ht_key,
    const device int* ht_val
) {
    constexpr uint DET5_HT_MASK = TNX_DET5_HT_SIZE - 1u;
    const uint key = off + 1u;
    uint slot = (key * TNX_DET5_HASH_MUL) & DET5_HT_MASK;
    for (uint probe = 0u; probe < TNX_DET5_MAX_PROBE; ++probe) {
        const uint cur = ht_key[slot];
        if (cur == key) {
            return metal::fma(float(ht_val[slot]), 32.0f, base_val);
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & DET5_HT_MASK;
    }
    return base_val;
}

static QS_DEVICE QS_FORCEINLINE float lookup_elem(
    uint off,
    float base_val,
    const device uint* bloom,
    const device uint* ht_key,
    const device int* ht_val
) {
    constexpr uint DET5_BLOOM_MASK = (TNX_DET5_BLOOM_WORDS * 32u) - 1u;
    const uint bit = (off >> 2u) & DET5_BLOOM_MASK;
    if ((bloom[bit >> 5u] & (1u << (bit & 31u))) != 0u) {
        return probe_elem(off, base_val, ht_key, ht_val);
    }
    return base_val;
}

static QS_DEVICE QS_FORCEINLINE void lookup_vec4(
    uint off_aligned4,
    thread float4& f,
    const device uint* bloom,
    const device uint* ht_key,
    const device int* ht_val
) {
    constexpr uint DET5_BLOOM_MASK = (TNX_DET5_BLOOM_WORDS * 32u) - 1u;
    const uint bit = (off_aligned4 >> 2u) & DET5_BLOOM_MASK;
    if ((bloom[bit >> 5u] & (1u << (bit & 31u))) != 0u) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            f[j] = probe_elem(off_aligned4 + uint(j), f[j], ht_key, ht_val);
        }
    }
}

} // namespace qs_det5
#endif

#endif // QS_NAX_INT8_DET5_LOOKUP_QKH_HPP
