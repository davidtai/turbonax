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
// Inputs: x, sgn. Grid (M x 256), threadgroup 256. sgn has K >= 64 values; the kernel only indexes it.
constexpr int NSG = 8;
constexpr int SG0 = H > 32 ? H : 32;
constexpr int SG = B > SG0 ? B : SG0;
constexpr int RR = SG / 32;
constexpr int NSEG = K / SG;
constexpr int SPG = (NSEG + NSG - 1) / NSG;
constexpr int LG = B == 0 ? 32 : 32 * B / SG; // the lanes of one scale block in a segment
static_assert(K % SG == 0 && (B == 0 || K % B == 0) && (H == 0 || K % H == 0), "the shapes");
constexpr float FLOOR_S = 1e-20f; // the f32 0x1E3CE508
const int m = int(threadgroup_position_in_grid.x);
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t row = size_t(m) * K;
float v[SPG * RR];
// Load, sign and rotate.
#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG;
  const bool live = seg < NSEG;
  const int k0 = seg * SG + int(lane) * RR;
  if constexpr (RR == 8) {
    if (live) {
      using X_T = metal::remove_cv_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(*x)>>>;
      float4 xf0, xf1;
      if constexpr (sizeof(X_T) == 2) {
        // The body is not a template, so this branch must compile for an f32 x too, where it is discarded: X4 is
        // vec<X_T, 4> for a 2-byte X_T (the same cast as before) and a stand-in 8-byte type otherwise.
        using X4 = metal::conditional_t<sizeof(X_T) == 2, vec<X_T, 4>, half4>;
        const uint4 raw = *(const device uint4*)(x + row + size_t(k0));
        xf0 = float4(as_type<X4>(raw.xy));
        xf1 = float4(as_type<X4>(raw.zw));
      } else if constexpr (sizeof(X_T) == 4) {
        xf0 = *(const device float4*)(x + row + size_t(k0));
        xf1 = *(const device float4*)(x + row + size_t(k0 + 4));
      } else {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          xf0[r] = float(x[row + size_t(k0 + r)]);
          xf1[r] = float(x[row + size_t(k0 + 4 + r)]);
        }
      }
      if constexpr (H > 0) {
        const float4 slo = *(const device float4*)(sgn + k0);
        const float4 shi = *(const device float4*)(sgn + k0 + 4);
        xf0 *= slo;
        xf1 *= shi;
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        v[j * 8 + r] = xf0[r];
        v[j * 8 + 4 + r] = xf1[r];
      }
    } else {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) v[j * 8 + r] = 0.0f;
    }
  } else {
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      const float xv = live ? float(x[row + size_t(k0 + r)]) : 0.0f;
      v[j * RR + r] = H > 0 && live ? xv * float(sgn[k0 + r]) : xv;
    }
  }
  if (H > 0) {
#pragma clang loop unroll(full)
    for (int bit = 1; bit < (H > 0 ? H : 1); bit <<= 1) {
      if (bit < RR) {
#pragma clang loop unroll(full)
        for (int r = 0; r < RR; ++r) {
          if ((r & bit) == 0) {
            const float p = v[j * RR + r];
            const float q2 = v[j * RR + r + bit];
            v[j * RR + r] = p + q2;
            v[j * RR + r + bit] = p - q2;
          }
        }
      } else {
        const ushort lb = ushort(bit / RR);
#pragma clang loop unroll(full)
        for (int r = 0; r < RR; ++r) {
          const float o = simd_shuffle_xor(v[j * RR + r], lb);
          v[j * RR + r] = (lane & lb) != 0 ? o - v[j * RR + r] : v[j * RR + r] + o;
        }
      }
    }
    const float c = as_type<float>(uint(INVB));
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) v[j * RR + r] *= c;
  }
}
#define TNX_QUANT_STORE(inv_) \
  do { \
    if constexpr (RR == 8) { \
      char4 q0_, q1_; \
      _Pragma("clang loop unroll(full)") \
      for (int r = 0; r < 4; ++r) { \
        q0_[r] = char(clamp(rint(v[j * 8 + r] * (inv_)), -127.0f, 127.0f)); \
        q1_[r] = char(clamp(rint(v[j * 8 + 4 + r] * (inv_)), -127.0f, 127.0f)); \
      } \
      *(device uint2*)(q + row + size_t(k0)) = uint2(as_type<uint>(q0_), as_type<uint>(q1_)); \
    } else { \
      _Pragma("clang loop unroll(full)") \
      for (int r = 0; r < RR; ++r) q[row + size_t(k0 + r)] = char(clamp(rint(v[j * RR + r] * (inv_)), -127.0f, 127.0f)); \
    } \
  } while (0)
if (B == 0) {
  threadgroup float red[NSG];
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
    TNX_QUANT_STORE(inv_row);
  }
  if (sgi == 0 && lane == 0) s[m] = s_row;
} else {
#pragma clang loop unroll(full)
  for (int j = 0; j < SPG; ++j) {
    const int seg = int(sgi) + j * NSG;
    if (seg >= NSEG) continue;
    const int k0 = seg * SG + int(lane) * RR;
    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) t = max(t, abs(v[j * RR + r]));
    float a = 0.0f;
    if (LG == 32) {
      a = simd_max(t);
    } else {
#pragma clang loop unroll(full)
      for (ushort off = 1; off < LG; off <<= 1) t = max(t, simd_shuffle_xor(t, off));
      a = t;
    }
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
    TNX_QUANT_STORE(inv);
    if ((lane % LG) == 0) {
      const int g = k0 / (B > 0 ? B : 1);
      s[size_t(g) * size_t(x_shape[0]) + size_t(m)] = sv;
    }
  }
}
#undef TNX_QUANT_STORE
