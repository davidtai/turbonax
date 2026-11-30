// turbonax_quant_* (`quantizeI8`): one row of x [M, K] (bf16 or f32) a threadgroup -> the int8 codes q [M, K] and
// the scales of one int8 format, by docs/int8-formats.md's steps bit for bit (w8a8_block_f64.quantize):
//   the rotation H<H> (H 0: none): the sign table `sgn` [K] (σ[k], from splitmix64), the radix-2 butterflies on the
//   index bits 0 .. log2 H - 1 in that order, then one multiply by the f32 nearest 1/sqrt(H) (INVB, its bits);
//   QL 0, QE 0 (F): s = max(a / 127, 1e-20), q = clamp(rint(v * (1 / s))); a group is a row (B 0) or a K-block of B;
//   QE 1 (E): subnormals flushed, e = floor(log2 a) (-127 for a = 0), q = clamp(rint(v * 2^(6 - e))), code e + 127;
//   QL 1 (L): the row's s_row = max(a_row / 127, 1e-20), each block's e_g the largest e in 0 .. U with
//   a_g * 2^e <= a_row (U for a zero block), q = clamp(rint((v * (1 / s_row)) * 2^e_g)), offset U - e_g, stored row
//   scale s_row * 2^-U.
// Outputs: q; s: per block block-major [K / B, M] (F f32, E uint8 codes) or per row [M] (B 0; L's row scale, f32);
// o (L): uint8 [K / B, M]. Divisions are `precise::divide` (correctly rounded, as the standard requires).
// Layout: the row in segments of SG = max(H, B, 32) values (B 0: max(H, 32)); SIMD group g takes segments g, g + 8, ...;
// lane l holds a segment's values l * RR .. + RR - 1 (RR = SG / 32), so a rotation block and a scale block are lane
// groups (32 H / SG and 32 B / SG lanes) and reduce by simd_shuffle_xor inside them. Template ints: K, H, B, U, INVB.
// Inputs: x, sgn. Grid (M x 256), threadgroup 256. sgn has K >= 64 values; the kernel only indexes it.
constexpr int NSG = 8;
constexpr int SG0 = H > 32 ? H : 32;
constexpr int SG = B > SG0 ? B : SG0;
constexpr int RR = SG / 32;
constexpr int NSEG = K / SG;
constexpr int SPG = (NSEG + NSG - 1) / NSG;
constexpr int LG = B == 0 ? 32 : 32 * B / SG; // the lanes of one scale block in a segment
static_assert(K % SG == 0 && (B == 0 || K % B == 0) && (H == 0 || K % H == 0), "the shapes");
static_assert(QL == 0 || B > 0, "L needs a block");
constexpr float FLOOR_S = 1e-20f; // the f32 0x1E3CE508
const int m = int(threadgroup_position_in_grid.x);
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t row = size_t(m) * K;
threadgroup float red[NSG];
float v[SPG * RR];
// Load, sign and rotate.
#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG;
  const bool live = seg < NSEG;
  const int k0 = seg * SG + int(lane) * RR;
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) {
    const float xv = live ? float(x[row + size_t(k0 + r)]) : 0.0f;
    v[j * RR + r] = H > 0 && live ? xv * float(sgn[k0 + r]) : xv;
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
// The flush of E (subnormal values count as zero).
#define TNX_FL(t) (QE ? (abs(t) < FLT_MIN ? 0.0f : (t)) : (t))
// The row's largest absolute value (R and L), reduced over the threadgroup.
float a_row = 0.0f;
if (B == 0 || QL) {
  float t = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < SPG * RR; ++i) t = max(t, abs(TNX_FL(v[i])));
  t = simd_max(t);
  if (lane == 0) red[sgi] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) a_row = max(a_row, red[i]);
}
const float s_row = max(precise::divide(a_row, 127.0f), FLOOR_S);
const float inv_row = precise::divide(1.0f, s_row);
// v * 2^p, p from -126 to 133, exact while the result is normal (a smaller one rounds to 0 under rint anyway).
#define TNX_P2(p) as_type<float>(uint((p) + 127) << 23)
#define TNX_LD(t, p) ((p) > 127 ? ((t) * TNX_P2(127)) * TNX_P2((p) - 127) : (t) * TNX_P2(p))
#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG;
  if (seg >= NSEG) continue;
  const int k0 = seg * SG + int(lane) * RR;
  // This lane's scale group: the block (B > 0) or the row.
  float a = a_row;
  if (B > 0) {
    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) t = max(t, abs(TNX_FL(v[j * RR + r])));
#pragma clang loop unroll(full)
    for (ushort off = 1; off < LG; off <<= 1) t = max(t, simd_shuffle_xor(t, off));
    a = t;
  }
  const int g = B > 0 ? k0 / (B > 0 ? B : 1) : 0;
  const bool leader = B > 0 ? (lane % LG) == 0 : (sgi == 0 && lane == 0 && j == 0);
#if QL
  int e = U;
  if (a != 0.0f) {
    e = 0;
    while (e < U && a * TNX_P2(e + 1) <= a_row) ++e;
  }
  const float sc = TNX_P2(e);
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) q[row + size_t(k0 + r)] = char(clamp(rint((v[j * RR + r] * inv_row) * sc), -127.0f, 127.0f));
  if (leader) o[size_t(g) * size_t(x_shape[0]) + size_t(m)] = uchar(U - e);
#elif QE
  const int ee = a == 0.0f ? -127 : int((as_type<uint>(a) >> 23) & 0xFFu) - 127;
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) q[row + size_t(k0 + r)] = char(clamp(rint(TNX_LD(TNX_FL(v[j * RR + r]), 6 - ee)), -127.0f, 127.0f));
  if (leader) s[size_t(g) * size_t(x_shape[0]) + size_t(m)] = uchar(ee + 127);
#else
  const float sv = B > 0 ? max(precise::divide(a, 127.0f), FLOOR_S) : s_row;
  const float inv = B > 0 ? precise::divide(1.0f, sv) : inv_row;
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) q[row + size_t(k0 + r)] = char(clamp(rint(v[j * RR + r] * inv), -127.0f, 127.0f));
  if (leader) s[size_t(g) * size_t(x_shape[0]) + size_t(m)] = sv;
#endif
}
#if QL
if (sgi == 0 && lane == 0) s[m] = s_row * TNX_P2(-U);
#endif
