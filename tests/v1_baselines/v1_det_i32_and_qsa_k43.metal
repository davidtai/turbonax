// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.metal`) reference baselines for:
//   - `FUSED_MOE_MODE == 45` (lines 10614-10777): `DET_I32_MODE == 2` and `DET_I32_MODE == 5` finalize (plain & with_shared)
//   - `FUSED_MOE_MODE == 46` (lines 10783-10817): `DET_I32_MODE == 5` hash table & bloom builder
//   - `TNX_M2_ATOMIC_SCATTER` (lines 827-845 for `DET_I32_MODE == 2`, lines 898-925 for `DET_I32_MODE == 5`)
//   - `QSA_KERNEL == 43` (`qsaScoreDecodePooled`)

#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
using namespace metal;

#ifndef TNX_NAN
#define TNX_NAN as_type<float>(0x7fc00000u)
#endif

struct V1DetI32Params {
    uint m_rows;
    uint k_out;
};

// ── 1. Verbatim `FUSED_MOE_MODE == 45` (`DET_I32_MODE == 2`, `WITH_SHARED == 0`) ─
#define DET_I32_MODE 2
#define WITH_SHARED 0
template <int VEC_W, typename OUT_T>
static inline void v1_mode45_det2_plain_body(
    const device int* Y_ACC,
    const device int* Y_HI,
    const device uint* Y_OVF,
    const device uint* Y_ROW_OVF,
    device OUT_T* Y,
    uint m_rows,
    uint K_OUT,
    uint2 thread_position_in_grid,
    uint thread_index_in_simdgroup
) {
    const uint Y_ACC_shape[1] = { m_rows };
    (void)thread_index_in_simdgroup;
const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(Y_ACC_shape[0])) return;

#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t col_off = size_t(c_idx) * size_t(VEC_W);
const size_t off = size_t(row) * size_t(K_OUT) + col_off;
#if DET_I32_MODE == 1
constexpr float INV_Q18 = 3.814697265625e-6f; // 2^-18
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q18;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q18;
}
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint ovf_flags = Y_OVF[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((ovf_flags & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((ovf_flags & 1u) != 0u) {
  if ((OVF_MASK[off >> 11u] & (1u << ((off >> 6u) & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
      }
    }
    if constexpr (VEC_W == 8) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
        }
      }
    }
  }
}
#elif DET_I32_MODE == 5
constexpr uint DET5_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint st = HT_STAT[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((st & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((st & 1u) != 0u) {
  const uint b0 = (uint(off) >> 2u) & 131071u;
  if ((OVF_BLOOM[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
      }
    }
  }
  if constexpr (VEC_W == 8) {
    const uint b1 = (uint(off + 4u) >> 2u) & 131071u;
    if ((OVF_BLOOM[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
        }
      }
    }
  }
}
#else
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const bool has_hi = (Y_OVF[0] != 0u);
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
  const int4 h0 = *(const device int4*)(Y_HI + off);
  f0 = metal::fma(float4(h0), float4(32.0f), f0);
  if constexpr (VEC_W == 8) {
    const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
    f1 = metal::fma(float4(h1), float4(32.0f), f1);
  }
}
#endif

#if WITH_SHARED != 0
if constexpr (sizeof(SH_T) == 2 && VEC_W == 8) {
  const uint4 su = *(const device uint4*)(SHARED + off);
  f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
  f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
} else {
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 = metal::fma(float4(s0), float4(sg), f0);
  if constexpr (VEC_W == 8) {
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f1 = metal::fma(float4(s1), float4(sg), f1);
  }
}
#endif

if constexpr (sizeof(OUT_T) == 2 && VEC_W == 8) {
  *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
} else {
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
  if constexpr (VEC_W == 8) {
    *(device vec<OUT_T, 4>*)(Y + off + 4u) = vec<OUT_T, 4>(f1);
  }
}
}
#undef WITH_SHARED
#undef DET_I32_MODE

// ── 2. Verbatim `FUSED_MOE_MODE == 45` (`DET_I32_MODE == 2`, `WITH_SHARED == 1`) ─
#define DET_I32_MODE 2
#define WITH_SHARED 1
template <int VEC_W, typename SH_T, typename OUT_T>
static inline void v1_mode45_det2_shared_body(
    const device int* Y_ACC,
    const device int* Y_HI,
    const device uint* Y_OVF,
    const device uint* Y_ROW_OVF,
    const device SH_T* SHARED,
    const device bfloat* GATE,
    device OUT_T* Y,
    uint m_rows,
    uint K_OUT,
    uint2 thread_position_in_grid,
    uint thread_index_in_simdgroup
) {
    const uint Y_ACC_shape[1] = { m_rows };
const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(Y_ACC_shape[0])) return;

#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t col_off = size_t(c_idx) * size_t(VEC_W);
const size_t off = size_t(row) * size_t(K_OUT) + col_off;
#if DET_I32_MODE == 1
constexpr float INV_Q18 = 3.814697265625e-6f; // 2^-18
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q18;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q18;
}
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint ovf_flags = Y_OVF[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((ovf_flags & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((ovf_flags & 1u) != 0u) {
  if ((OVF_MASK[off >> 11u] & (1u << ((off >> 6u) & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
      }
    }
    if constexpr (VEC_W == 8) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
        }
      }
    }
  }
}
#elif DET_I32_MODE == 5
constexpr uint DET5_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint st = HT_STAT[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((st & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((st & 1u) != 0u) {
  const uint b0 = (uint(off) >> 2u) & 131071u;
  if ((OVF_BLOOM[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
      }
    }
  }
  if constexpr (VEC_W == 8) {
    const uint b1 = (uint(off + 4u) >> 2u) & 131071u;
    if ((OVF_BLOOM[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
        }
      }
    }
  }
}
#else
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const bool has_hi = (Y_OVF[0] != 0u);
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
  const int4 h0 = *(const device int4*)(Y_HI + off);
  f0 = metal::fma(float4(h0), float4(32.0f), f0);
  if constexpr (VEC_W == 8) {
    const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
    f1 = metal::fma(float4(h1), float4(32.0f), f1);
  }
}
#endif

#if WITH_SHARED != 0
if constexpr (sizeof(SH_T) == 2 && VEC_W == 8) {
  const uint4 su = *(const device uint4*)(SHARED + off);
  f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
  f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
} else {
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 = metal::fma(float4(s0), float4(sg), f0);
  if constexpr (VEC_W == 8) {
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f1 = metal::fma(float4(s1), float4(sg), f1);
  }
}
#endif

if constexpr (sizeof(OUT_T) == 2 && VEC_W == 8) {
  *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
} else {
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
  if constexpr (VEC_W == 8) {
    *(device vec<OUT_T, 4>*)(Y + off + 4u) = vec<OUT_T, 4>(f1);
  }
}
}
#undef WITH_SHARED
#undef DET_I32_MODE

// ── 3. Verbatim `FUSED_MOE_MODE == 45` (`DET_I32_MODE == 5`, `WITH_SHARED == 0`) ─
#define DET_I32_MODE 5
#define WITH_SHARED 0
template <int VEC_W, typename OUT_T>
static inline void v1_mode45_det5_plain_body(
    const device int* Y_ACC,
    const device uint* HT_KEY,
    const device int* HT_VAL,
    const device uint* OVF_BLOOM,
    const device uint* HT_STAT,
    device OUT_T* Y,
    uint m_rows,
    uint K_OUT,
    uint2 thread_position_in_grid,
    uint thread_index_in_simdgroup
) {
    const uint Y_ACC_shape[1] = { m_rows };
    (void)thread_index_in_simdgroup;
const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(Y_ACC_shape[0])) return;

#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t col_off = size_t(c_idx) * size_t(VEC_W);
const size_t off = size_t(row) * size_t(K_OUT) + col_off;
#if DET_I32_MODE == 1
constexpr float INV_Q18 = 3.814697265625e-6f; // 2^-18
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q18;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q18;
}
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint ovf_flags = Y_OVF[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((ovf_flags & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((ovf_flags & 1u) != 0u) {
  if ((OVF_MASK[off >> 11u] & (1u << ((off >> 6u) & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
      }
    }
    if constexpr (VEC_W == 8) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
        }
      }
    }
  }
}
#elif DET_I32_MODE == 5
constexpr uint DET5_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint st = HT_STAT[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((st & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((st & 1u) != 0u) {
  const uint b0 = (uint(off) >> 2u) & 131071u;
  if ((OVF_BLOOM[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
      }
    }
  }
  if constexpr (VEC_W == 8) {
    const uint b1 = (uint(off + 4u) >> 2u) & 131071u;
    if ((OVF_BLOOM[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
        }
      }
    }
  }
}
#else
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const bool has_hi = (Y_OVF[0] != 0u);
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
  const int4 h0 = *(const device int4*)(Y_HI + off);
  f0 = metal::fma(float4(h0), float4(32.0f), f0);
  if constexpr (VEC_W == 8) {
    const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
    f1 = metal::fma(float4(h1), float4(32.0f), f1);
  }
}
#endif

#if WITH_SHARED != 0
if constexpr (sizeof(SH_T) == 2 && VEC_W == 8) {
  const uint4 su = *(const device uint4*)(SHARED + off);
  f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
  f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
} else {
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 = metal::fma(float4(s0), float4(sg), f0);
  if constexpr (VEC_W == 8) {
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f1 = metal::fma(float4(s1), float4(sg), f1);
  }
}
#endif

if constexpr (sizeof(OUT_T) == 2 && VEC_W == 8) {
  *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
} else {
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
  if constexpr (VEC_W == 8) {
    *(device vec<OUT_T, 4>*)(Y + off + 4u) = vec<OUT_T, 4>(f1);
  }
}
}
#undef WITH_SHARED
#undef DET_I32_MODE

// ── 4. Verbatim `FUSED_MOE_MODE == 45` (`DET_I32_MODE == 5`, `WITH_SHARED == 1`) ─
#define DET_I32_MODE 5
#define WITH_SHARED 1
template <int VEC_W, typename SH_T, typename OUT_T>
static inline void v1_mode45_det5_shared_body(
    const device int* Y_ACC,
    const device uint* HT_KEY,
    const device int* HT_VAL,
    const device uint* OVF_BLOOM,
    const device uint* HT_STAT,
    const device SH_T* SHARED,
    const device bfloat* GATE,
    device OUT_T* Y,
    uint m_rows,
    uint K_OUT,
    uint2 thread_position_in_grid,
    uint thread_index_in_simdgroup
) {
    const uint Y_ACC_shape[1] = { m_rows };
const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(Y_ACC_shape[0])) return;

#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t col_off = size_t(c_idx) * size_t(VEC_W);
const size_t off = size_t(row) * size_t(K_OUT) + col_off;
#if DET_I32_MODE == 1
constexpr float INV_Q18 = 3.814697265625e-6f; // 2^-18
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q18;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q18;
}
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint ovf_flags = Y_OVF[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((ovf_flags & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((ovf_flags & 1u) != 0u) {
  if ((OVF_MASK[off >> 11u] & (1u << ((off >> 6u) & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
      }
    }
    if constexpr (VEC_W == 8) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
        }
      }
    }
  }
}
#elif DET_I32_MODE == 5
constexpr uint DET5_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint st = HT_STAT[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((st & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((st & 1u) != 0u) {
  const uint b0 = (uint(off) >> 2u) & 131071u;
  if ((OVF_BLOOM[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
      }
    }
  }
  if constexpr (VEC_W == 8) {
    const uint b1 = (uint(off + 4u) >> 2u) & 131071u;
    if ((OVF_BLOOM[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
        }
      }
    }
  }
}
#else
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const bool has_hi = (Y_OVF[0] != 0u);
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
  const int4 h0 = *(const device int4*)(Y_HI + off);
  f0 = metal::fma(float4(h0), float4(32.0f), f0);
  if constexpr (VEC_W == 8) {
    const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
    f1 = metal::fma(float4(h1), float4(32.0f), f1);
  }
}
#endif

#if WITH_SHARED != 0
if constexpr (sizeof(SH_T) == 2 && VEC_W == 8) {
  const uint4 su = *(const device uint4*)(SHARED + off);
  f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
  f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
} else {
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 = metal::fma(float4(s0), float4(sg), f0);
  if constexpr (VEC_W == 8) {
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f1 = metal::fma(float4(s1), float4(sg), f1);
  }
}
#endif

if constexpr (sizeof(OUT_T) == 2 && VEC_W == 8) {
  *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
} else {
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
  if constexpr (VEC_W == 8) {
    *(device vec<OUT_T, 4>*)(Y + off + 4u) = vec<OUT_T, 4>(f1);
  }
}
}
#undef WITH_SHARED
#undef DET_I32_MODE

kernel void v1_det_i32_finalize_plain(
    const device int* Y_ACC [[buffer(0)]],
    const device int* Y_HI [[buffer(1)]],
    const device uint* Y_OVF [[buffer(2)]],
    const device uint* Y_ROW_OVF [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant V1DetI32Params& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_mode45_det2_plain_body<8, bfloat>(Y_ACC, Y_HI, Y_OVF, Y_ROW_OVF, Y, p.m_rows, p.k_out, gid, lane);
}

kernel void v1_det_i32_finalize_shared(
    const device int* Y_ACC [[buffer(0)]],
    const device int* Y_HI [[buffer(1)]],
    const device uint* Y_OVF [[buffer(2)]],
    const device uint* Y_ROW_OVF [[buffer(3)]],
    const device bfloat* SHARED [[buffer(4)]],
    const device bfloat* GATE [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant V1DetI32Params& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_mode45_det2_shared_body<8, bfloat, bfloat>(Y_ACC, Y_HI, Y_OVF, Y_ROW_OVF, SHARED, GATE, Y, p.m_rows, p.k_out, gid, lane);
}

kernel void v1_det5_finalize_plain(
    const device int* Y_ACC [[buffer(0)]],
    const device uint* HT_KEY [[buffer(1)]],
    const device int* HT_VAL [[buffer(2)]],
    const device uint* OVF_BLOOM [[buffer(3)]],
    const device uint* HT_STAT [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant V1DetI32Params& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_mode45_det5_plain_body<8, bfloat>(Y_ACC, HT_KEY, HT_VAL, OVF_BLOOM, HT_STAT, Y, p.m_rows, p.k_out, gid, lane);
}

kernel void v1_det5_finalize_shared(
    const device int* Y_ACC [[buffer(0)]],
    const device uint* HT_KEY [[buffer(1)]],
    const device int* HT_VAL [[buffer(2)]],
    const device uint* OVF_BLOOM [[buffer(3)]],
    const device uint* HT_STAT [[buffer(4)]],
    const device bfloat* SHARED [[buffer(5)]],
    const device bfloat* GATE [[buffer(6)]],
    device bfloat* Y [[buffer(7)]],
    constant V1DetI32Params& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_mode45_det5_shared_body<8, bfloat, bfloat>(Y_ACC, HT_KEY, HT_VAL, OVF_BLOOM, HT_STAT, SHARED, GATE, Y, p.m_rows, p.k_out, gid, lane);
}

// ── 5. Verbatim `FUSED_MOE_MODE == 46` (`DET_I32_MODE == 5` Hash Builder) ───

kernel void v1_det5_hash_build(
    const device uint* OVF_IDX [[buffer(0)]],
    const device int* OVF_VAL [[buffer(1)]],
    const device uint* OVF_CNT [[buffer(2)]],
    device atomic_uint* HT_KEY [[buffer(3)]],
    device atomic_int* HT_VAL [[buffer(4)]],
    device atomic_uint* OVF_BLOOM [[buffer(5)]],
    device atomic_uint* HT_STAT [[buffer(6)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]
) {
const uint cnt = OVF_CNT[0];
if (cnt == 0u) return;
const uint tid = thread_position_in_grid.x;
if (cnt > 262144u) {
  if (tid == 0u) atomic_fetch_or_explicit(&HT_STAT[0], 2u, memory_order_relaxed);
  return;
}
if (tid == 0u) atomic_fetch_or_explicit(&HT_STAT[0], 1u, memory_order_relaxed);
if (tid >= cnt) return;
const uint idx = OVF_IDX[tid];
const int hi = OVF_VAL[tid];
const uint key = idx + 1u;
uint slot = (key * 2654435761u) & 524287u;
bool ok = false;
for (uint p = 0u; p < 128u; ++p) {
  const uint cur = atomic_load_explicit(&HT_KEY[slot], memory_order_relaxed);
  if (cur == key) { ok = true; break; }
  if (cur == 0u) {
    uint exp = 0u;
    while (!atomic_compare_exchange_weak_explicit(&HT_KEY[slot], &exp, key, memory_order_relaxed, memory_order_relaxed)) {
      if (exp == key) { ok = true; break; }
      if (exp != 0u) break;
    }
    if (exp == 0u) { ok = true; break; }
    if (ok) break;
  }
  slot = (slot + 1u) & 524287u;
}
if (ok) {
  atomic_fetch_add_explicit(&HT_VAL[slot], hi, memory_order_relaxed);
  const uint bbit = (idx >> 2u) & 131071u;
  atomic_fetch_or_explicit(&OVF_BLOOM[bbit >> 5u], 1u << (bbit & 31u), memory_order_relaxed);
} else {
  atomic_fetch_or_explicit(&HT_STAT[0], 2u, memory_order_relaxed);
}
}

// ── 6. Verbatim `TNX_M2_ATOMIC_SCATTER` (`DET_I32_MODE == 2` & `5`) ─────────

struct V1DetScatterParams {
    uint total_assignments;
    uint n_out;
};

kernel void v1_det_i32_scatter_ref(
    const device float* gemm_out [[buffer(0)]],
    const device uint* scatter_indices [[buffer(1)]],
    const device float* route_weights [[buffer(2)]],
    device atomic_int* Y [[buffer(3)]],
    device atomic_int* Y_HI [[buffer(4)]],
    device atomic_uint* Y_OVF [[buffer(5)]],
    device atomic_uint* Y_ROW_OVF [[buffer(6)]],
    constant V1DetScatterParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    const uint N_OUT = p.n_out;
    const bool live = (row < p.total_assignments) && (col < N_OUT);
    const size_t dst_off = live ? (size_t(scatter_indices[row]) * size_t(N_OUT) + size_t(col)) : 0u;
    const float raw_val = live ? (gemm_out[size_t(row) * size_t(N_OUT) + size_t(col)] * route_weights[row]) : 0.0f;
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = (RAW_VAL_);                                                                              \
      if (metal::abs(fv_) < 32.0f) {                                                                             \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - (const device int*)Y);                            \
        const uint row_idx_ = uint(idx_ / size_t(N_OUT));                                                        \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        atomic_fetch_add_explicit(&Y_HI[idx_], hi_, memory_order_relaxed);                                       \
        atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);                                              \
        atomic_fetch_or_explicit(&Y_ROW_OVF[row_idx_ >> 5u], 1u << (row_idx_ & 31u), memory_order_relaxed);      \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
    TNX_M2_ATOMIC_SCATTER(&Y[dst_off], raw_val, false, live);
#undef TNX_M2_ATOMIC_SCATTER
}

kernel void v1_det5_scatter_ref(
    const device float* gemm_out [[buffer(0)]],
    const device uint* scatter_indices [[buffer(1)]],
    const device float* route_weights [[buffer(2)]],
    device atomic_int* Y [[buffer(3)]],
    device atomic_uint* TNX_M2_OVF_IDX_ARR [[buffer(4)]],
    device atomic_int* TNX_M2_OVF_VAL_ARR [[buffer(5)]],
    device atomic_uint* TNX_M2_OVF_CNT_ARR [[buffer(6)]],
    constant V1DetScatterParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    const uint N_OUT = p.n_out;
    const device int* TNX_M2_Y_INT_PTR = (const device int*)Y;
    const bool live = (row < p.total_assignments) && (col < N_OUT);
    const size_t dst_off = live ? (size_t(scatter_indices[row]) * size_t(N_OUT) + size_t(col)) : 0u;
    const float raw_val = live ? (gemm_out[size_t(row) * size_t(N_OUT) + size_t(col)] * route_weights[row]) : 0.0f;
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    const bool tnx_m2_live = (LIVE_);                                                                            \
    const float fv_ = tnx_m2_live ? (RAW_VAL_) : 0.0f;                                                           \
    const bool is_ovf_ = tnx_m2_live && ((HOVER_) || !(metal::abs(fv_) < 32.0f));                                \
    if (!simd_any(is_ovf_)) {                                                                                    \
      if (tnx_m2_live) {                                                                                         \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      }                                                                                                          \
    } else if (tnx_m2_live) {                                                                                    \
      if (!is_ovf_) {                                                                                            \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else if ((HOVER_) || metal::isnan(fv_)) {                                                                \
        atomic_fetch_or_explicit(&TNX_M2_OVF_CNT_ARR[0], 0x80000000u, memory_order_relaxed);                     \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - TNX_M2_Y_INT_PTR);                                \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        const uint pos_ = atomic_fetch_add_explicit(&TNX_M2_OVF_CNT_ARR[0], 1u, memory_order_relaxed);           \
        if (pos_ < 262144u) {                                                                                    \
          atomic_store_explicit(&TNX_M2_OVF_IDX_ARR[pos_], uint(idx_), memory_order_relaxed);                    \
          atomic_store_explicit(&TNX_M2_OVF_VAL_ARR[pos_], hi_, memory_order_relaxed);                           \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
    TNX_M2_ATOMIC_SCATTER(&Y[dst_off], raw_val, false, live);
#undef TNX_M2_ATOMIC_SCATTER
}

// ── 7. Verbatim `QSA_KERNEL == 43` (`qsaScoreDecodePooled`) ─────────────────

static inline void v1_k43_unpack8_f32(uint4 u, thread float (&dst)[8]) {
    const vec<bfloat, 4> lo = as_type<vec<bfloat, 4>>(u.xy);
    const vec<bfloat, 4> hi = as_type<vec<bfloat, 4>>(u.zw);
    dst[0] = float(lo[0]); dst[1] = float(lo[1]); dst[2] = float(lo[2]); dst[3] = float(lo[3]);
    dst[4] = float(hi[0]); dst[5] = float(hi[1]); dst[6] = float(hi[2]); dst[7] = float(hi[3]);
}

struct V1QsaK43Params {
    uint max_rows;
};

kernel void v1_qsa_k43_score_decode_pooled(
    const device bfloat* q_bat [[buffer(0)]],
    const device bfloat* kraw_bat [[buffer(1)]],
    const device bfloat* pooled_k_pool [[buffer(2)]],
    const device bfloat* raw_tail_pool [[buffer(3)]],
    const device bfloat* knorm_b [[buffer(4)]],
    const device int* gids_b [[buffer(5)]],
    const device uchar* vflags_b [[buffer(6)]],
    const device int* slot_rows [[buffer(7)]],
    const device int* meta_b [[buffer(8)]],
    const device int* dep_in [[buffer(9)]],
    device float* out_bat [[buffer(10)]],
    constant V1QsaK43Params& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.z;
    const int dep_tok = dep_in[0];
    if (tid == 0x7fffffffu && dep_tok != 0) out_bat[0] = float(dep_tok);
    const int M_TOT = meta_b[0];
    const int n_lanes = meta_b[1];
    if (b >= uint(n_lanes)) return;
    const int W_MAX = meta_b[2];
    const int NB_MAX = meta_b[3];
    const int ratio = meta_b[4];
    const int rope_dims = meta_b[5];
    const uint n_hist_tgs_max = uint(meta_b[6]);
    const float rope_theta = as_type<float>(meta_b[7]);
    const float eps = as_type<float>(meta_b[8]);
    const int pool_cap = meta_b[9];
    const int nb_cap = meta_b[10];
    const int tail_cap = meta_b[11];
    const int q_is_3d = meta_b[12];
    const int ROWS = int(p.max_rows);

    const int m_base = 16 + int(b) * 8;
    const int row_off_b = meta_b[m_base + 0];
    const int n_q_b = meta_b[m_base + 1];
    const int nb_hist_b = meta_b[m_base + 2];
    const int n_extra_b = meta_b[m_base + 3];
    const int n_htail_b = meta_b[m_base + 4];
    const int abs_blk0_b = meta_b[m_base + 5];
    const int gids_off_b = meta_b[m_base + 6];
    const int vflags_off_b = meta_b[m_base + 7];
    if (n_q_b <= 0) return;

    const int slot_row = slot_rows[b];
    if (slot_row < 0 || slot_row >= pool_cap) return;

    const uint n_hist_tgs_b = (nb_hist_b > 0) ? ((uint(nb_hist_b) + 15u) / 16u) : 0u;
    const uint tg_x = tgid.x;

    if (tg_x < n_hist_tgs_max) {
        if (tg_x >= n_hist_tgs_b) return;
        const uint half_sg = lane >> 4;
        const uint lk = lane & 15u;
        const uint blk = tg_x * 16u + sgid * 2u + half_sg;
        if (blk >= uint(nb_hist_b)) return;

        const device bfloat* pool_b = pooled_k_pool + (ulong)slot_row * (ulong)nb_cap * 128ul;
        float pk[8];
        const device bfloat* p_ptr = pool_b + (ulong)blk * 128ul + (ulong)(lk * 8u);
        if ((reinterpret_cast<ulong>(p_ptr) & 15ul) == 0ul) {
            v1_k43_unpack8_f32(*(const device uint4*)p_ptr, pk);
        } else {
            for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
        }

        for (int r = 0; r < ROWS; ++r) {
            if (r >= n_q_b) break;
            float sum_r = 0.0f;
            for (int h = 0; h < 4; ++h) {
                const ulong q_row_off = (q_is_3d != 0)
                    ? ((ulong)(row_off_b + r) * 4ul + (ulong)h) * 128ul
                    : ((ulong)h * (ulong)M_TOT + (ulong)(row_off_b + r)) * 128ul;
                const device bfloat* q_ptr = q_bat + q_row_off + (ulong)lk * 8ul;
                float qf[8];
                if ((reinterpret_cast<ulong>(q_ptr) & 15ul) == 0ul) {
                    v1_k43_unpack8_f32(*(const device uint4*)q_ptr, qf);
                } else {
                    for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
                }
                float d0 = qf[0] * pk[0], d1 = qf[1] * pk[1];
                d0 = metal::fma(qf[2], pk[2], d0); d1 = metal::fma(qf[3], pk[3], d1);
                d0 = metal::fma(qf[4], pk[4], d0); d1 = metal::fma(qf[5], pk[5], d1);
                d0 = metal::fma(qf[6], pk[6], d0); d1 = metal::fma(qf[7], pk[7], d1);
                float d = d0 + d1;
                d += simd_shuffle_xor(d, ushort(1));
                d += simd_shuffle_xor(d, ushort(2));
                d += simd_shuffle_xor(d, ushort(4));
                d += simd_shuffle_xor(d, ushort(8));
                sum_r += metal::max(d, 0.0f);
            }
            if (lk == 0u) out_bat[((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)blk] = sum_r;
        }
    } else {
        const int b_idx = int(tg_x - n_hist_tgs_max);
        if (b_idx >= n_extra_b) return;
        const device bfloat* tail_slot = raw_tail_pool + (size_t)slot_row * (size_t)tail_cap * 128ul;
        for (int r = int(sgid); r < n_q_b; r += 8) {
            const int vis_idx = b_idx * n_q_b + r;
            const ulong out_idx = ((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)(nb_hist_b + b_idx);
            if (vflags_b[vflags_off_b + vis_idx] == 0) {
                if (lane == 0u) out_bat[out_idx] = -INFINITY;
                continue;
            }
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const int g_base = gids_off_b + vis_idx * ratio;
            for (int j = 0; j < ratio; ++j) {
                const int rid = gids_b[g_base + j];
                const device bfloat* src = (rid < n_htail_b)
                    ? (tail_slot + size_t(rid) * 128u)
                    : (kraw_bat + (size_t(row_off_b) + size_t(rid - n_htail_b)) * 128u);
                acc0 += float(src[lane]);
                acc1 += float(src[lane + 32u]);
                acc2 += float(src[lane + 64u]);
                acc3 += float(src[lane + 96u]);
            }
            const float inv_r = 1.0f / float(ratio);
            float v0 = float(bfloat(acc0 * inv_r));
            float v1 = float(bfloat(acc1 * inv_r));
            float v2 = float(bfloat(acc2 * inv_r));
            float v3 = float(bfloat(acc3 * inv_r));
            const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
            v0 = float(bfloat((v0 * inv_rms) * float(knorm_b[lane])));
            v1 = float(bfloat((v1 * inv_rms) * float(knorm_b[lane + 32u])));
            v2 = float(bfloat((v2 * inv_rms) * float(knorm_b[lane + 64u])));
            v3 = float(bfloat((v3 * inv_rms) * float(knorm_b[lane + 96u])));
            if (rope_dims == 64) {
                const float pos = float(abs_blk0_b + b_idx * ratio);
                const float inv_freq = metal::pow(rope_theta, -float(2u * lane) / 64.0f);
                const float ang = pos * inv_freq;
                const float cs = metal::cos(ang);
                const float sn = metal::sin(ang);
                const float r0 = v0 * cs - v1 * sn;
                const float r1 = v0 * sn + v1 * cs;
                v0 = r0;
                v1 = r1;
            }
            float total = 0.0f;
            for (int h = 0; h < 4; ++h) {
                const size_t q_off = (q_is_3d != 0)
                    ? (size_t(row_off_b + r) * 4u + size_t(h)) * 128u
                    : (size_t(h) * size_t(M_TOT) + size_t(row_off_b + r)) * 128u;
                const float q0 = float(q_bat[q_off + lane]);
                const float q1 = float(q_bat[q_off + lane + 32u]);
                const float q2 = float(q_bat[q_off + lane + 64u]);
                const float q3 = float(q_bat[q_off + lane + 96u]);
                const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
                total += metal::max(0.0f, dh);
            }
            if (lane == 0u) out_bat[out_idx] = total;
        }
    }
}

