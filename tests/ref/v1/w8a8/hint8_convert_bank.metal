// Full-row I8-H*-RF conversion kernels for MoE experts, one SIMD group per row:
//   KERNEL_MODE 1 (h8_nvfp4_to_rf): W [E, N, K/8] u32, SC [E, N, K/16] u8 (e4m3), GS [E] f32 -> Q [E, N, K] i8, S [E, N] f32
//   KERNEL_MODE 2 (h8_mxfp8_to_rf): W [E, N, K/4] u32, SC [E, N, K/32] u8 (ue8m0) -> Q [E, N, K] i8, S [E, N] f32
//   KERNEL_MODE 4 (h8_affine8_to_rf): W [E, N, K/4] u32, SC [E, N, K/G] T, BI [E, N, K/G] T -> Q [E, N, K] i8, S [E, N] f32

#define HINT8_SIGN_OF(k_val, sgn_out) \
  do { \
    ulong _hz = ulong(k_val) + 0x9E3779B97F4A7C15ul; \
    _hz = (_hz ^ (_hz >> 30)) * 0xBF58476D1CE4E5B9ul; \
    _hz = (_hz ^ (_hz >> 27)) * 0x94D049BB133111EBul; \
    _hz = _hz ^ (_hz >> 31); \
    (sgn_out) = (_hz & 1ul) == 0ul ? 1.0f : -1.0f; \
  } while (0)

constexpr int SG0 = H > 32 ? H : 32;
constexpr int SG = B > SG0 ? B : SG0;
constexpr int RR = SG / 32;
constexpr int NSEG = K / SG;
constexpr int EFF_NSG = ROW_NSG;
static_assert(K % SG == 0 && K % B == 0 && (H == 0 || K % H == 0), "invalid H/B/K geometry");
static_assert(RR == 2 || RR == 4 || RR == 8, "RR must be 2, 4, or 8");
static_assert(H > 0 && H == B && SG == H, "I8-H*-RF conversion requires H == B >= 32");

const size_t sg_global = size_t(threadgroup_position_in_grid.x) * size_t(EFF_NSG) + size_t(simdgroup_index_in_threadgroup);
const size_t E_dyn = size_t(W_shape[0]);
const size_t N_EFF = size_t(W_shape[1]);
if (sg_global >= E_dyn * N_EFF) return;
const size_t row = sg_global;

const uint lane = thread_index_in_simdgroup;

#if KERNEL_MODE == 1
// NVFP4: 8 nibbles per u32 word, 16 weights per fp8 e4m3 scale.
#define H8M_DEQ_SEG(k0_v, v_arr) \
  do { \
    const uint _ww = W[row * size_t(K / 8) + size_t((k0_v) / 8)]; \
    const uint _sb = uint(SC[row * size_t(K / 16) + size_t((k0_v) / 16)]); \
    const uint _sv = _sb & 127u; \
    const ushort _su = ushort((_sv << 7) | (((_sv + 1u) >> 7) << 14) | (((_sb >> 7) & 1u) << 15)); \
    float _sc = float(as_type<half>(_su)) * 256.0f; \
    if (HAS_GS != 0) _sc *= float(GS[row / N_EFF]); \
    const uint _nib0 = uint((k0_v) & 7); \
    _Pragma("clang loop unroll(full)") \
    for (int _r = 0; _r < RR; ++_r) { \
      const uint _c = (_ww >> (4u * (_nib0 + uint(_r)))) & 15u; \
      (v_arr)[_r] = (_sc * k_h8m_e2m1[_c]) * SIGNS[size_t((k0_v) + _r)]; \
    } \
  } while (0)
#elif KERNEL_MODE == 4
// Affine-8: 4 bytes per u32 word, G weights per scale/bias.
static_assert(K % G == 0 && G >= 16 && (G % RR) == 0, "invalid affine8 group size G");
#define H8M_BI_OF(idx) ((HAS_BIAS != 0) ? float(BI[(idx)]) : 0.0f)
#define H8M_DEQ_SEG(k0_v, v_arr) \
  do { \
    const size_t _sb_i = row * size_t(K / G) + size_t((k0_v) / G); \
    const float _sc = float(SC[_sb_i]); \
    const float _bi = H8M_BI_OF(_sb_i); \
    const size_t _wb = row * size_t(K / 4) + size_t((k0_v) / 4); \
    if (RR == 8) { \
      const uint2 _ww = *(const device uint2*)(W + _wb); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 4; ++_r) { \
        const float _xv = float((_ww.x >> (8u * uint(_r))) & 0xffu) * _sc + _bi; \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_OF((k0_v) + _r, _hs); \
        (v_arr)[_r] = _xv * _hs; \
      } \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 4; ++_r) { \
        const float _xv = float((_ww.y >> (8u * uint(_r))) & 0xffu) * _sc + _bi; \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_OF((k0_v) + 4 + _r, _hs); \
        (v_arr)[4 + _r] = _xv * _hs; \
      } \
    } else { \
      const uint _ww = W[_wb]; \
      const uint _b0 = uint((k0_v) & 3); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < RR; ++_r) { \
        const float _xv = float((_ww >> (8u * (_b0 + uint(_r)))) & 0xffu) * _sc + _bi; \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_OF((k0_v) + _r, _hs); \
        (v_arr)[_r] = _xv * _hs; \
      } \
    } \
  } while (0)
#else
// MXFP8: 4 e4m3 bytes per u32 word, 32 weights per ue8m0 scale.
#define H8M_DEQ_SEG(k0_v, v_arr) \
  do { \
    const uint _sb = uint(SC[row * size_t(K / 32) + size_t((k0_v) / 32)]); \
    const float _sc = as_type<float>(_sb == 0u ? 0x400000u : (_sb << 23)); \
    const size_t _wb = row * size_t(K / 4) + size_t((k0_v) / 4); \
    if (RR == 8) { \
      const uint2 _ww = *(const device uint2*)(W + _wb); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 4; ++_r) { \
        const uint _bt = (_ww.x >> (8u * uint(_r))) & 0xffu; \
        const uint _ev = _bt & 127u; \
        const ushort _eu = ushort((_ev << 7) | (((_ev + 1u) >> 7) << 14) | (((_bt >> 7) & 1u) << 15)); \
        const float _xv = _sc * float(half(as_type<half>(_eu) * 256.0)); \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_OF((k0_v) + _r, _hs); \
        (v_arr)[_r] = _xv * _hs; \
      } \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 4; ++_r) { \
        const uint _bt = (_ww.y >> (8u * uint(_r))) & 0xffu; \
        const uint _ev = _bt & 127u; \
        const ushort _eu = ushort((_ev << 7) | (((_ev + 1u) >> 7) << 14) | (((_bt >> 7) & 1u) << 15)); \
        const float _xv = _sc * float(half(as_type<half>(_eu) * 256.0)); \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_OF((k0_v) + 4 + _r, _hs); \
        (v_arr)[4 + _r] = _xv * _hs; \
      } \
    } else { \
      const uint _ww = W[_wb]; \
      const uint _b0 = uint((k0_v) & 3); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < RR; ++_r) { \
        const uint _bt = (_ww >> (8u * (_b0 + uint(_r)))) & 0xffu; \
        const uint _ev = _bt & 127u; \
        const ushort _eu = ushort((_ev << 7) | (((_ev + 1u) >> 7) << 14) | (((_bt >> 7) & 1u) << 15)); \
        const float _xv = _sc * float(half(as_type<half>(_eu) * 256.0)); \
        float _hs = 1.0f; \
        if (H > 0) HINT8_SIGN_OF((k0_v) + _r, _hs); \
        (v_arr)[_r] = _xv * _hs; \
      } \
    } \
  } while (0)
#endif

#define H8M_FWHT_AND_SCALE(v_arr) \
  do { \
    if (H > 0) { \
      _Pragma("clang loop unroll(full)") \
      for (int _bit = 1; _bit < (H > 0 ? H : 1); _bit <<= 1) { \
        if (_bit < RR) { \
          _Pragma("clang loop unroll(full)") \
          for (int _r = 0; _r < RR; ++_r) { \
            if ((_r & _bit) == 0) { \
              const float _p = (v_arr)[_r]; \
              const float _q2 = (v_arr)[_r + _bit]; \
              (v_arr)[_r] = _p + _q2; \
              (v_arr)[_r + _bit] = _p - _q2; \
            } \
          } \
        } else { \
          const ushort _lb = ushort(_bit / RR); \
          _Pragma("clang loop unroll(full)") \
          for (int _r = 0; _r < RR; ++_r) { \
            const float _o = simd_shuffle_xor((v_arr)[_r], _lb); \
            (v_arr)[_r] = (lane & _lb) != 0 ? _o - (v_arr)[_r] : (v_arr)[_r] + _o; \
          } \
        } \
      } \
      const float _invb_f = as_type<float>(uint(INVB)); \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < RR; ++_r) (v_arr)[_r] *= _invb_f; \
    } \
  } while (0)

#define H8M_STORE_SEG(k0_v, v_arr, inv_val) \
  do { \
    const size_t _q_off = row * size_t(K) + size_t(k0_v); \
    if (RR == 8) { \
      const float4 _f0 = float4((v_arr)[0], (v_arr)[1], (v_arr)[2], (v_arr)[3]) * (inv_val); \
      const float4 _f1 = float4((v_arr)[4], (v_arr)[5], (v_arr)[6], (v_arr)[7]) * (inv_val); \
      const uint _p0 = as_type<uint>(char4(int4(clamp(rint(_f0), -127.0f, 127.0f)))); \
      const uint _p1 = as_type<uint>(char4(int4(clamp(rint(_f1), -127.0f, 127.0f)))); \
      *(device uint2*)(Q + _q_off) = uint2(_p0, _p1); \
    } else if (RR == 4) { \
      const float4 _f0 = float4((v_arr)[0], (v_arr)[1], (v_arr)[2], (v_arr)[3]) * (inv_val); \
      *(device uint*)(Q + _q_off) = as_type<uint>(char4(int4(clamp(rint(_f0), -127.0f, 127.0f)))); \
    } else { \
      ushort _p0 = 0; \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 2; ++_r) { \
        _p0 |= ushort((uint(int(clamp(rint((v_arr)[_r] * (inv_val)), -127.0f, 127.0f))) & 0xffu) << (8u * uint(_r))); \
      } \
      *(device ushort*)(Q + _q_off) = _p0; \
    } \
  } while (0)

// Full-row I8-H<H>-RF (0 barriers), writing Q [E, N, K] i8 and S [E, N] f32.
constexpr bool USE_ROW_SMEM = (NSEG * RR > 36 && K <= 4096 && ROW_NSG * K * 4 <= 32768);
constexpr int SMEM_FLOATS = (USE_ROW_SMEM && NSEG * RR > 36) ? (ROW_NSG * K) : 1;
threadgroup float row_smem[SMEM_FLOATS];

if constexpr (NSEG * RR <= 36) {
  float rv[NSEG][RR];
  float tmax = 0.0f;
#pragma clang loop unroll(full)
  for (int si = 0; si < NSEG; ++si) {
    const int k0 = si * SG + int(lane) * RR;
    H8M_DEQ_SEG(k0, rv[si]);
    H8M_FWHT_AND_SCALE(rv[si]);
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) tmax = max(tmax, abs(rv[si][r]));
  }
  const float amax = simd_max(tmax);
  const float sv = max(precise::divide(amax, 127.0f), 1e-20f);
  const float inv = precise::divide(1.0f, sv);
#pragma clang loop unroll(full)
  for (int si = 0; si < NSEG; ++si) {
    const int k0 = si * SG + int(lane) * RR;
    H8M_STORE_SEG(k0, rv[si], inv);
  }
  if (lane == 0u) S[row] = sv;
} else if constexpr (USE_ROW_SMEM) {
  const size_t sg_off = size_t(simdgroup_index_in_threadgroup) * size_t(K);
  float tmax = 0.0f;
  for (int si = 0; si < NSEG; ++si) {
    const int k0 = si * SG + int(lane) * RR;
    float v[RR];
    H8M_DEQ_SEG(k0, v);
    H8M_FWHT_AND_SCALE(v);
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      row_smem[sg_off + size_t(k0 + r)] = v[r];
      tmax = max(tmax, abs(v[r]));
    }
  }
  const float amax = simd_max(tmax);
  const float sv = max(precise::divide(amax, 127.0f), 1e-20f);
  const float inv = precise::divide(1.0f, sv);
  for (int si = 0; si < NSEG; ++si) {
    const int k0 = si * SG + int(lane) * RR;
    float v[RR];
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) v[r] = row_smem[sg_off + size_t(k0 + r)];
    H8M_STORE_SEG(k0, v, inv);
  }
  if (lane == 0u) S[row] = sv;
} else {
  float tmax = 0.0f;
  for (int si = 0; si < NSEG; ++si) {
    const int k0 = si * SG + int(lane) * RR;
    float v[RR];
    H8M_DEQ_SEG(k0, v);
    H8M_FWHT_AND_SCALE(v);
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) tmax = max(tmax, abs(v[r]));
  }
  const float amax = simd_max(tmax);
  const float sv = max(precise::divide(amax, 127.0f), 1e-20f);
  const float inv = precise::divide(1.0f, sv);
  for (int si = 0; si < NSEG; ++si) {
    const int k0 = si * SG + int(lane) * RR;
    float v[RR];
    H8M_DEQ_SEG(k0, v);
    H8M_FWHT_AND_SCALE(v);
    H8M_STORE_SEG(k0, v, inv);
  }
  if (lane == 0u) S[row] = sv;
}

#undef H8M_STORE_SEG
#undef H8M_FWHT_AND_SCALE
#undef H8M_DEQ_SEG
#ifdef H8M_BI_OF
#undef H8M_BI_OF
#endif
