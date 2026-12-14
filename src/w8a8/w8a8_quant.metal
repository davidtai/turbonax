// turbonax_quant_* (`quantizeI8`): one row of x [M, K] (bf16 or f32) a threadgroup -> the int8 codes q [M, K] and
// the f32 scales s of one int8 format, by docs/int8-formats.md's steps bit for bit (w8a8_block_f64.quantize):
//   the rotation H<H> (H 0: none): the sign table `sgn` [K] (σ[k], from splitmix64), the radix-2 butterflies on the
//   index bits 0 .. log2 H - 1 in that order, then one multiply by the f32 nearest 1/sqrt(H) (INVB, its bits);
//   F: s = max(a / 127, 1e-20), q = clamp(rint(v * (1 / s))); a group is a row (B 0) or a K-block of B (32..256).
// Outputs: q [M, K] int8; s: per block block-major [K / B, M] f32 (B > 0) or per row [M] f32 (B == 0). Divisions are
// `precise::divide` (correctly rounded, as docs/int8-formats.md requires).
// Layout: the row in segments of SG = max(H, B, 32) values (B 0: max(H, 32)); SIMD group g takes segments g, g + 8, ...;
// lane l holds a segment's values l * RR .. + RR - 1 (RR = SG / 32), so a rotation block and a scale block are lane
// groups (32 H / SG and 32 B / SG lanes) and reduce by simd_max / simd_shuffle_xor inside them. Template ints: K, H, B, INVB.
// Inputs: x, sgn. Grid: (M * 256, B > 0 ? ceil(NSEG / 8) : 1, 1), threadgroup 256.
#ifndef QUANT_FAST
#define QUANT_FAST 0
#endif
#ifndef EMIT_ROT
#define EMIT_ROT 0
#endif

constexpr int NSG = 8;
constexpr int SG0 = H > 32 ? H : 32;
constexpr int SG = B > SG0 ? B : SG0;
constexpr int RR = SG / 32;
constexpr int NSEG = K / SG;
constexpr int SPG = (NSEG + NSG - 1) / NSG;
constexpr int LG = B == 0 ? 32 : 32 * B / SG; // the lanes of one scale block in a segment
static_assert(K % SG == 0 && (B == 0 || K % B == 0) && (H == 0 || K % H == 0), "the shapes");
constexpr float FLOOR_S = 1e-20f; // the f32 0x1E3CE508
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
threadgroup float red[NSG];

#define TNX_LOAD_ROT_SEG(seg_, live_, v_, voff_) \
  do { \
    const int k0_ = (seg_) * SG + int(lane) * RR; \
    if constexpr (RR == 8) { \
      if (live_) { \
        using X_T = metal::remove_cv_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(*x)>>>; \
        float4 xf0, xf1; \
        if constexpr (sizeof(X_T) == 2) { \
          using X4 = metal::conditional_t<sizeof(X_T) == 2, vec<X_T, 4>, half4>; \
          const uint4 raw = *(const device uint4*)(x + row + size_t(k0_)); \
          xf0 = float4(as_type<X4>(raw.xy)); \
          xf1 = float4(as_type<X4>(raw.zw)); \
        } else if constexpr (sizeof(X_T) == 4) { \
          xf0 = *(const device float4*)(x + row + size_t(k0_)); \
          xf1 = *(const device float4*)(x + row + size_t(k0_ + 4)); \
        } else { \
          _Pragma("clang loop unroll(full)") \
          for (int r = 0; r < 4; ++r) { \
            xf0[r] = float(x[row + size_t(k0_ + r)]); \
            xf1[r] = float(x[row + size_t(k0_ + 4 + r)]); \
          } \
        } \
        if constexpr (H > 0) { \
          const float4 slo = *(const device float4*)(sgn + k0_); \
          const float4 shi = *(const device float4*)(sgn + k0_ + 4); \
          xf0 *= slo; \
          xf1 *= shi; \
        } \
        _Pragma("clang loop unroll(full)") \
        for (int r = 0; r < 4; ++r) { \
          (v_)[(voff_) + r] = xf0[r]; \
          (v_)[(voff_) + 4 + r] = xf1[r]; \
        } \
      } else { \
        _Pragma("clang loop unroll(full)") \
        for (int r = 0; r < 8; ++r) (v_)[(voff_) + r] = 0.0f; \
      } \
    } else { \
      _Pragma("clang loop unroll(full)") \
      for (int r = 0; r < RR; ++r) { \
        const float xv = (live_) ? float(x[row + size_t(k0_ + r)]) : 0.0f; \
        (v_)[(voff_) + r] = (H > 0 && (live_)) ? xv * float(sgn[k0_ + r]) : xv; \
      } \
    } \
    if (H > 0) { \
      _Pragma("clang loop unroll(full)") \
      for (int bit = 1; bit < (H > 0 ? H : 1); bit <<= 1) { \
        if (bit < RR) { \
          _Pragma("clang loop unroll(full)") \
          for (int r = 0; r < RR; ++r) { \
            if ((r & bit) == 0) { \
              const float p = (v_)[(voff_) + r]; \
              const float q2 = (v_)[(voff_) + r + bit]; \
              (v_)[(voff_) + r] = p + q2; \
              (v_)[(voff_) + r + bit] = p - q2; \
            } \
          } \
        } else { \
          const ushort lb = ushort(bit / RR); \
          _Pragma("clang loop unroll(full)") \
          for (int r = 0; r < RR; ++r) { \
            const float o = simd_shuffle_xor((v_)[(voff_) + r], lb); \
            (v_)[(voff_) + r] = (lane & lb) != 0 ? o - (v_)[(voff_) + r] : (v_)[(voff_) + r] + o; \
          } \
        } \
      } \
      const float c = as_type<float>(uint(INVB)); \
      _Pragma("clang loop unroll(full)") \
      for (int r = 0; r < RR; ++r) (v_)[(voff_) + r] *= c; \
    } \
  } while (0)

#if EMIT_ROT != 0
#define TNX_ROT_STORE(v_, voff_, k0_) \
  do { \
    if constexpr (RR == 8) { \
      if constexpr (sizeof(ROT_T) == 2) { \
        using R4_ = metal::conditional_t<sizeof(ROT_T) == 2, vec<ROT_T, 4>, half4>; \
        using RS_ = metal::conditional_t<sizeof(ROT_T) == 2, ROT_T, half>; \
        R4_ r0_, r1_; \
        _Pragma("clang loop unroll(full)") \
        for (int j_ = 0; j_ < 4; ++j_) { \
          r0_[j_] = RS_((v_)[(voff_) + j_]); \
          r1_[j_] = RS_((v_)[(voff_) + 4 + j_]); \
        } \
        *(device uint4*)(x_rot + row + size_t(k0_)) = uint4(as_type<uint2>(r0_), as_type<uint2>(r1_)); \
      } else { \
        *(device float4*)(x_rot + row + size_t(k0_)) = float4((v_)[(voff_) + 0], (v_)[(voff_) + 1], (v_)[(voff_) + 2], (v_)[(voff_) + 3]); \
        *(device float4*)(x_rot + row + size_t(k0_) + 4) = float4((v_)[(voff_) + 4], (v_)[(voff_) + 5], (v_)[(voff_) + 6], (v_)[(voff_) + 7]); \
      } \
    } else { \
      _Pragma("clang loop unroll(full)") \
      for (int j_ = 0; j_ < RR; ++j_) { \
        x_rot[row + size_t((k0_) + j_)] = ROT_T((v_)[(voff_) + j_]); \
      } \
    } \
  } while (0)
#else
#define TNX_ROT_STORE(v_, voff_, k0_) do {} while (0)
#endif

#define TNX_QUANT_STORE(inv_, v_, voff_, k0_) \
  do { \
    if constexpr (RR == 8) { \
      char4 q0_, q1_; \
      _Pragma("clang loop unroll(full)") \
      for (int r = 0; r < 4; ++r) { \
        q0_[r] = char(clamp(rint((v_)[(voff_) + r] * (inv_)), -127.0f, 127.0f)); \
        q1_[r] = char(clamp(rint((v_)[(voff_) + 4 + r] * (inv_)), -127.0f, 127.0f)); \
      } \
      *(device uint2*)(q + row + size_t(k0_)) = uint2(as_type<uint>(q0_), as_type<uint>(q1_)); \
    } else { \
      _Pragma("clang loop unroll(full)") \
      for (int r = 0; r < RR; ++r) q[row + size_t((k0_) + r)] = char(clamp(rint((v_)[(voff_) + r] * (inv_)), -127.0f, 127.0f)); \
    } \
  } while (0)

#if QUANT_FAST != 0
if constexpr (B == 256 && H == 256 && RR == 8 && LG == 32 && (K % 256) == 0) {
  constexpr int RPT = (QUANT_FAST == 2) ? 4 : 8;
  const int seg = int(threadgroup_position_in_grid.y) * NSG + int(sgi);
  if (seg >= NSEG) return;
  const int M = int(x_shape[0]);
  const int m_base = int(threadgroup_position_in_grid.x) * RPT;
  if (m_base >= M) return;
  const int k0 = seg * SG + int(lane) * 8;
  const float4 slo = *(const device float4*)(sgn + k0);
  const float4 shi = *(const device float4*)(sgn + k0 + 4);
  using X_T = metal::remove_cv_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(*x)>>>;
  using X4 = metal::conditional_t<sizeof(X_T) == 2, vec<X_T, 4>, half4>;
  uint4 next_raw = uint4(0);
  if constexpr (sizeof(X_T) == 2) {
    next_raw = *(const device uint4*)(x + size_t(m_base) * size_t(K) + size_t(k0));
  }
  float sv_lanes = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < RPT; ++r) {
    const int m = m_base + r;
    if (m >= M) break;
    const size_t row = size_t(m) * size_t(K);
    float4 xf0, xf1;
    if constexpr (sizeof(X_T) == 2) {
      const uint4 cur_raw = next_raw;
      if (r + 1 < RPT && m + 1 < M) {
        next_raw = *(const device uint4*)(x + size_t(m + 1) * size_t(K) + size_t(k0));
      }
      xf0 = float4(as_type<X4>(cur_raw.xy));
      xf1 = float4(as_type<X4>(cur_raw.zw));
    } else if constexpr (sizeof(X_T) == 4) {
      xf0 = *(const device float4*)(x + row + size_t(k0));
      xf1 = *(const device float4*)(x + row + size_t(k0 + 4));
    } else {
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 4; ++j) {
        xf0[j] = float(x[row + size_t(k0 + j)]);
        xf1[j] = float(x[row + size_t(k0 + 4 + j)]);
      }
    }
    xf0 *= slo;
    xf1 *= shi;
    float v[8];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
      v[j] = xf0[j];
      v[4 + j] = xf1[j];
    }
    _Pragma("clang loop unroll(full)")
    for (int bit = 1; bit < 256; bit <<= 1) {
      if (bit < 8) {
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 8; ++j) {
          if ((j & bit) == 0) {
            const float p = v[j];
            const float q2 = v[j + bit];
            v[j] = p + q2;
            v[j + bit] = p - q2;
          }
        }
      } else {
        const ushort lb = ushort(bit / 8);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 8; ++j) {
          const float o = simd_shuffle_xor(v[j], lb);
          v[j] = (lane & lb) != 0 ? o - v[j] : v[j] + o;
        }
      }
    }
    const float c = as_type<float>(uint(INVB));
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 8; ++j) v[j] *= c;
    TNX_ROT_STORE(v, 0, k0);
    float t = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 8; ++j) t = max(t, abs(v[j]));
    const float a = simd_max(t);
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
    char4 q0, q1;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
      q0[j] = char(clamp(rint(v[j] * inv), -127.0f, 127.0f));
      q1[j] = char(clamp(rint(v[4 + j] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(q + row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == uint(r)) sv_lanes = sv;
  }
  const int n_valid = min(RPT, M - m_base);
  if (int(lane) < n_valid) {
    s[size_t(seg) * size_t(M) + size_t(m_base + int(lane))] = sv_lanes;
  }
} else
#endif
{
const int m = int(threadgroup_position_in_grid.x);
const size_t row = size_t(m) * K;
if constexpr (B > 0) {
  const int seg = int(threadgroup_position_in_grid.y) * NSG + int(sgi);
  if (seg >= NSEG) return;
  float v[RR];
  TNX_LOAD_ROT_SEG(seg, true, v, 0);
  const int k0 = seg * SG + int(lane) * RR;
  TNX_ROT_STORE(v, 0, k0);
  float t = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) t = max(t, abs(v[r]));
  float a = 0.0f;
  if constexpr (LG == 32) {
    a = simd_max(t);
  } else {
#pragma clang loop unroll(full)
    for (ushort off = 1; off < LG; off <<= 1) t = max(t, simd_shuffle_xor(t, off));
    a = t;
  }
  const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
  const float inv = precise::divide(1.0f, sv);
  TNX_QUANT_STORE(inv, v, 0, k0);
  if ((lane % LG) == 0) {
    const int g = k0 / B;
    s[size_t(g) * size_t(x_shape[0]) + size_t(m)] = sv;
  }
} else {
  float v[SPG * RR];
#pragma clang loop unroll(full)
  for (int j = 0; j < SPG; ++j) {
    const int seg = int(sgi) + j * NSG;
    const bool live = seg < NSEG;
    TNX_LOAD_ROT_SEG(seg, live, v, j * RR);
  }
  float t = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < SPG * RR; ++i) t = max(t, abs(v[i]));
  t = simd_max(t);
  if (lane == 0) red[sgi] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float a_row = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) a_row = max(a_row, red[i]);
  const float s_row = max(precise::divide(a_row, 127.0f), FLOOR_S);
  const float inv_row = precise::divide(1.0f, s_row);
#pragma clang loop unroll(full)
  for (int j = 0; j < SPG; ++j) {
    const int seg = int(sgi) + j * NSG;
    if (seg >= NSEG) continue;
    const int k0 = seg * SG + int(lane) * RR;
    TNX_ROT_STORE(v, j * RR, k0);
    TNX_QUANT_STORE(inv_row, v, j * RR, k0);
  }
  if (sgi == 0 && lane == 0) s[m] = s_row;
}
}

#undef TNX_LOAD_ROT_SEG
#undef TNX_ROT_STORE
#undef TNX_QUANT_STORE
