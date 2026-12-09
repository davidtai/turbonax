// Single-pass 8-bit affine / MXFP8 -> HINT8 (`I8-H<H>-B<B>F` or `I8-H<H>-RF`) converter (0 barrier in block mode).
// Dequantizes packed affine-8 `W [N, K/4]` uint32 + `S [N, K/G]` (T) + `BI [N, K/G]` (T) (when `IS_MXFP8 == 0`),
// or MXFP8 `e4m3` `W [N, K/4]` uint32 + `ue8m0` `S [N, K/32]` (uint8_t, `T = uint8_t`, `IS_MXFP8 == 1`),
// in registers, applies inline splitmix64 sign bits + radix-2 FWHT + INVB + absmax int8 quantization, writing
// `Q [N, K]` int8 and `WS`:
//   - IS_ROW == 0: `[K/B, N]` f32 (block-major) matching `turbonax.quantizeI8(..., .w)`
//   - IS_ROW == 1: `[N]` f32 (single segment K == H)
//   - IS_ROW == 2: `[N]` f32 (full-row I8-H<H>-RF for K > H, 1 threadgroup of 8 SIMD groups per row)
//
// Template args:
//   T: dtype (bfloat, half, float, or uint8_t for MXFP8) for S and B
//   N, K, G, H, B, HAS_BIAS, INVB (u32 bit pattern of 1/sqrt(H))
// Preprocessor #defines injected by hint8.zig header:
//   IS_MXFP8_MODE (0|1), IS_ROW_MODE (0|1|2), USE_ROT_SMEM (0|1)

#define HINT8_SIGN_A8(k_val, sgn_out) \
  do { \
    ulong _az = ulong(k_val) + 0x9E3779B97F4A7C15ul; \
    _az = (_az ^ (_az >> 30)) * 0xBF58476D1CE4E5B9ul; \
    _az = (_az ^ (_az >> 27)) * 0x94D049BB133111EBul; \
    _az = _az ^ (_az >> 31); \
    (sgn_out) = (_az & 1ul) == 0ul ? 1.0f : -1.0f; \
  } while (0)

constexpr int SG0 = H > 32 ? H : 32;
constexpr int SG = B > SG0 ? B : SG0;
constexpr int RR = SG / 32;
constexpr int NSEG = K / SG;
constexpr int LG = 32 * B / SG;
static_assert(K % SG == 0 && K % B == 0 && K % G == 0 && (H == 0 || K % H == 0), "invalid H/B/G/K geometry");
static_assert(RR == 2 || RR == 4 || RR == 8, "RR must be 2, 4, or 8");
static_assert(G >= 16 && (G % RR) == 0, "group size G must be a multiple of RR");

#if IS_MXFP8_MODE != 0
#define A8_DEQUANT_ONLY(row_idx, k0_val, out_v) \
  do { \
    const size_t _sb = (row_idx) * size_t(K / G) + size_t((k0_val) / G); \
    const size_t _wb = (row_idx) * size_t(K / 4) + size_t((k0_val) / 4); \
    const uint _eb = uint(S[_sb]); \
    const float _sm = as_type<float>(_eb == 0u ? 0x400000u : (_eb << 23)); \
    if (RR == 8) { \
      const uint2 _ww = *(const device uint2*)(W + _wb); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 4; ++_r) { \
        const uint _b0 = (_ww.x >> (8u * uint(_r))) & 0xffu; \
        const uint _e0 = _b0 & 127u; \
        const ushort _u0 = ushort((_e0 << 7) | (((_e0 + 1u) >> 7) << 14) | (((_b0 >> 7) & 1u) << 15)); \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_A8((k0_val) + _r, _hs); \
        (out_v)[_r] = _sm * float(half(as_type<half>(_u0) * 256.0)) * _hs; \
        const uint _b1 = (_ww.y >> (8u * uint(_r))) & 0xffu; \
        const uint _e1 = _b1 & 127u; \
        const ushort _u1 = ushort((_e1 << 7) | (((_e1 + 1u) >> 7) << 14) | (((_b1 >> 7) & 1u) << 15)); \
        float _hs1 = 1.0f; \
        if (H > 0) HINT8_SIGN_A8((k0_val) + 4 + _r, _hs1); \
        (out_v)[4 + _r] = _sm * float(half(as_type<half>(_u1) * 256.0)) * _hs1; \
      } \
    } else { \
      const uint _ww = W[_wb]; \
      const uint _byte0 = uint((k0_val) & 3); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < RR; ++_r) { \
        const uint _b0 = (_ww >> (8u * (_byte0 + uint(_r)))) & 0xffu; \
        const uint _e0 = _b0 & 127u; \
        const ushort _u0 = ushort((_e0 << 7) | (((_e0 + 1u) >> 7) << 14) | (((_b0 >> 7) & 1u) << 15)); \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_A8((k0_val) + _r, _hs); \
        (out_v)[_r] = _sm * float(half(as_type<half>(_u0) * 256.0)) * _hs; \
      } \
    } \
  } while (0)
#else
#define A8_DEQUANT_ONLY(row_idx, k0_val, out_v) \
  do { \
    const size_t _sb = (row_idx) * size_t(K / G) + size_t((k0_val) / G); \
    const size_t _wb = (row_idx) * size_t(K / 4) + size_t((k0_val) / 4); \
    const float _sa = float(S[_sb]); \
    const float _ba = HAS_BIAS != 0 ? float(BI[_sb]) : 0.0f; \
    if (RR == 8) { \
      const uint2 _ww = *(const device uint2*)(W + _wb); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 4; ++_r) { \
        float _hs0 = 1.0f; \
        if (H > 0) HINT8_SIGN_A8((k0_val) + _r, _hs0); \
        (out_v)[_r] = (float((_ww.x >> (8u * uint(_r))) & 0xffu) * _sa + _ba) * _hs0; \
        float _hs1 = 1.0f; \
        if (H > 0) HINT8_SIGN_A8((k0_val) + 4 + _r, _hs1); \
        (out_v)[4 + _r] = (float((_ww.y >> (8u * uint(_r))) & 0xffu) * _sa + _ba) * _hs1; \
      } \
    } else { \
      const uint _ww = W[_wb]; \
      const uint _byte0 = uint((k0_val) & 3); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < RR; ++_r) { \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_A8((k0_val) + _r, _hs); \
        (out_v)[_r] = (float((_ww >> (8u * (_byte0 + uint(_r)))) & 0xffu) * _sa + _ba) * _hs; \
      } \
    } \
  } while (0)
#endif

#define A8_FWHT_SEG(lane_id, out_v) \
  do { \
    if (H > 0) { \
      _Pragma("clang loop unroll(full)") \
      for (int _bit = 1; _bit < (H > 0 ? H : 1); _bit <<= 1) { \
        if (_bit < RR) { \
          _Pragma("clang loop unroll(full)") \
          for (int _r = 0; _r < RR; ++_r) { \
            if ((_r & _bit) == 0) { \
              const float _p = (out_v)[_r]; \
              const float _q = (out_v)[_r + _bit]; \
              (out_v)[_r] = _p + _q; \
              (out_v)[_r + _bit] = _p - _q; \
            } \
          } \
        } else { \
          const ushort _lb = ushort(_bit / RR); \
          _Pragma("clang loop unroll(full)") \
          for (int _r = 0; _r < RR; ++_r) { \
            const float _o = simd_shuffle_xor((out_v)[_r], _lb); \
            (out_v)[_r] = ((lane_id) & _lb) != 0 ? _o - (out_v)[_r] : (out_v)[_r] + _o; \
          } \
        } \
      } \
      const float _invb = as_type<float>(uint(INVB)); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < RR; ++_r) (out_v)[_r] *= _invb; \
    } \
  } while (0)

#if IS_ROW_MODE == 2

// Full-row I8-H<H>-RF for K > H: 1 threadgroup (8 SIMD groups = 256 threads) per row.
static_assert((RR == 2 || RR == 4 || RR == 8) && H == B && H >= 64, "IS_ROW_MODE == 2 requires H == B >= 64");
const size_t row = size_t(threadgroup_position_in_grid.x);
if (row >= size_t(N)) return;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup float sg_max[8];
#if USE_ROT_SMEM != 0
threadgroup float rot[K];
#endif

float local_max = 0.0f;
for (int seg = int(sgid); seg < NSEG; seg += 8) {
  const int k0 = seg * SG + int(lane) * RR;
  float v[RR];
  A8_DEQUANT_ONLY(row, k0, v);
  A8_FWHT_SEG(lane, v);
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) {
    local_max = max(local_max, abs(v[r]));
#if USE_ROT_SMEM != 0
    rot[k0 + r] = v[r];
#endif
  }
}

const float smax = simd_max(local_max);
if (lane == 0u) sg_max[sgid] = smax;
threadgroup_barrier(mem_flags::mem_threadgroup);

float row_amax = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < 8; ++i) row_amax = max(row_amax, sg_max[i]);
const float sv = max(precise::divide(row_amax, 127.0f), 1e-20f);
const float inv = precise::divide(1.0f, sv);

for (int seg = int(sgid); seg < NSEG; seg += 8) {
  const int k0 = seg * SG + int(lane) * RR;
  float v[RR];
#if USE_ROT_SMEM != 0
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) v[r] = rot[k0 + r];
#else
  A8_DEQUANT_ONLY(row, k0, v);
  A8_FWHT_SEG(lane, v);
#endif
  const size_t q_off = row * size_t(K) + size_t(k0);
  if (RR == 8) {
    uint p0 = 0u;
    uint p1 = 0u;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      p0 |= (uint(int(clamp(rint(v[r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r));
      p1 |= (uint(int(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r));
    }
    *(device uint2*)(Q + q_off) = uint2(p0, p1);
  } else if (RR == 4) {
    uint p0 = 0u;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      p0 |= (uint(int(clamp(rint(v[r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r));
    }
    *(device uint*)(Q + q_off) = p0;
  } else {
    ushort p0 = 0;
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      p0 |= ushort((uint(int(clamp(rint(v[r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r)));
    }
    *(device ushort*)(Q + q_off) = p0;
  }
}

if (sgid == 0u && lane == 0u) WS[row] = sv;

#else

const size_t sg_global = size_t(threadgroup_position_in_grid.x) * 8 + size_t(simdgroup_index_in_threadgroup);
const size_t total_slices = size_t(N) * size_t(NSEG);
if (sg_global >= total_slices) return;

const uint lane = thread_index_in_simdgroup;
const size_t row = sg_global / size_t(NSEG);
const int seg = int(sg_global % size_t(NSEG));
const int k0 = seg * SG + int(lane) * RR;

float v[RR];
A8_DEQUANT_ONLY(row, k0, v);
A8_FWHT_SEG(lane, v);

float tmax = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < RR; ++r) tmax = max(tmax, abs(v[r]));
float amax = 0.0f;
if (LG == 32) {
  amax = simd_max(tmax);
} else {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < LG; off <<= 1) tmax = max(tmax, simd_shuffle_xor(tmax, off));
  amax = tmax;
}
const float sv = max(precise::divide(amax, 127.0f), 1e-20f);
const float inv = precise::divide(1.0f, sv);

const size_t q_off = row * size_t(K) + size_t(k0);
if (RR == 8) {
  uint p0 = 0u;
  uint p1 = 0u;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    p0 |= (uint(int(clamp(rint(v[r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r));
    p1 |= (uint(int(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r));
  }
  *(device uint2*)(Q + q_off) = uint2(p0, p1);
} else if (RR == 4) {
  uint p0 = 0u;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    p0 |= (uint(int(clamp(rint(v[r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r));
  }
  *(device uint*)(Q + q_off) = p0;
} else {
  ushort p0 = 0;
#pragma clang loop unroll(full)
  for (int r = 0; r < 2; ++r) {
    p0 |= ushort((uint(int(clamp(rint(v[r] * inv), -127.0f, 127.0f))) & 0xffu) << (8u * uint(r)));
  }
  *(device ushort*)(Q + q_off) = p0;
}

if ((lane % LG) == 0) {
#if IS_ROW_MODE != 0
  WS[row] = sv;
#else
  const int b_idx = k0 / B;
  WS[size_t(b_idx) * size_t(N) + row] = sv;
#endif
}

#endif
