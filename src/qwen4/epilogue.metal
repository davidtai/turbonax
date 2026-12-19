// turbonax_hint8_epilogue: Fused attention/GDN epilogue + H=256 FWHT rotation kernels for decode/verify (`M = 1..64`):
//   EPI_MODE == 1: gdnNormGateRot  (per-head RMSNorm(128) * norm_w * sigmoid(z) -> H=256 FWHT -> x_rot [M, HV*128])
//   EPI_MODE == 2: attnGateMulRot  (untransposed SDPA [1, H, M, 256] * sigmoid(q_proj_gate) -> H=256 FWHT -> x_rot [M, H*256])
//   EPI_MODE == 5: gdnRotAndAb     (RotateBlock(x) -> x_rot + joined_ab GEMV -> a_out [1, M, HV], b_out [1, M, HV])

#ifndef TNX_SPLITMIX_SIGN
#define TNX_SPLITMIX_SIGN(k_idx_, out_sgn_)              \
  do {                                                   \
    ulong z_ = ulong(k_idx_) + 0x9E3779B97F4A7C15ul;     \
    z_ = (z_ ^ (z_ >> 30)) * 0xBF58476D1CE4E5B9ul;       \
    z_ = (z_ ^ (z_ >> 27)) * 0x94D049BB133111EBul;       \
    z_ = z_ ^ (z_ >> 31);                                \
    (out_sgn_) = (z_ & 1ul) == 0ul ? 1.0f : -1.0f;       \
  } while (0)
#endif

#define TNX_FWHT256_UNSCALED(v_, off_, lane_)                                               \
  do {                                                                                      \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int bit_ = 1; bit_ < 256; bit_ <<= 1) {                                            \
      if (bit_ < 8) {                                                                       \
        _Pragma("clang loop unroll(full)")                                                  \
        for (int r_ = 0; r_ < 8; ++r_) {                                                    \
          if ((r_ & bit_) == 0) {                                                           \
            const float p_ = (v_)[(off_) + r_];                                             \
            const float q2_ = (v_)[(off_) + r_ + bit_];                                     \
            (v_)[(off_) + r_] = p_ + q2_;                                                   \
            (v_)[(off_) + r_ + bit_] = p_ - q2_;                                            \
          }                                                                                 \
        }                                                                                   \
      } else {                                                                              \
        const ushort lb_ = ushort(bit_ / 8);                                                \
        _Pragma("clang loop unroll(full)")                                                  \
        for (int r_ = 0; r_ < 8; ++r_) {                                                    \
          const float o_ = simd_shuffle_xor((v_)[(off_) + r_], lb_);                        \
          (v_)[(off_) + r_] = ((lane_) & lb_) != 0 ? o_ - (v_)[(off_) + r_] : (v_)[(off_) + r_] + o_; \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  } while (0)

#define TNX_FWHT256(v_, off_, lane_)                                                        \
  do {                                                                                      \
    TNX_FWHT256_UNSCALED(v_, off_, lane_);                                                  \
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)

#define TNX_PREV_CONV_ROW(r_, prev_l_, prev_pack_, prev_tl_)                                \
  ((((prev_l_) + (r_)) < 3)                                                                 \
       ? ((prev_l_) + (r_))                                                                 \
       : (3 + min(int((uint(prev_pack_) >> (4u + 2u * uint((prev_l_) + (r_) - 3))) & 3u),   \
                  (prev_tl_) - 1)))

#define TNX_SOLO_PREV_CONV_ROW(r_, prev_l_, prev_path_, prev_tl_)                           \
  ((((prev_l_) + (r_)) < 3)                                                                 \
       ? ((prev_l_) + (r_))                                                                 \
       : (3 + clamp((prev_path_)[1 + (prev_l_) + (r_) - 3], 0, (prev_tl_) - 1)))

#if EPI_MODE == 1

// Grid: ((HV / 2) * 32, M_ROWS, 1), TG: (32, 1, 1).
// Each TG (1 simdgroup) processes 1 H=256 block = 2 adjacent 128-dim heads (lanes 0..15 and 16..31).
static_assert((HV % 2) == 0 && HV >= 2, "HV must be a positive even integer");
const int blk = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);
const uint lane = thread_index_in_simdgroup;

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int h = blk * 2 + int(half_sg);
const uint d_base = sub * 8u;

const size_t y_off = (size_t(m) * size_t(HV) + size_t(h)) * 128u + size_t(d_base);
const size_t z_off = size_t(m) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(h) * 128u + size_t(d_base);

const vec<YT, 4> y0 = *(const device vec<YT, 4>*)(y + y_off);
const vec<YT, 4> y1 = *(const device vec<YT, 4>*)(y + y_off + 4u);
const vec<ZT, 4> z0 = *(const device vec<ZT, 4>*)(z_buf + z_off);
const vec<ZT, 4> z1 = *(const device vec<ZT, 4>*)(z_buf + z_off + 4u);
const vec<NT, 4> nw0 = *(const device vec<NT, 4>*)(norm_w + d_base);
const vec<NT, 4> nw1 = *(const device vec<NT, 4>*)(norm_w + d_base + 4u);

float yf[8];
float sum_sq = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const float a = float(y0[r]);
  const float b = float(y1[r]);
  yf[r] = a;
  yf[4 + r] = b;
  sum_sq = metal::fma(a, a, sum_sq);
  sum_sq = metal::fma(b, b, sum_sq);
}
sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

const float eps = as_type<float>(uint(EPS_BITS));
const float inv_rms = metal::rsqrt(sum_sq / 128.0f + eps);

const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
  const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
  const float g0 = 1.0f / (1.0f + metal::exp(-float(z0[r])));
  const float g1 = 1.0f / (1.0f + metal::exp(-float(z1[r])));
  float s0, s1;
  TNX_SPLITMIX_SIGN(k_blk + size_t(r), s0);
  TNX_SPLITMIX_SIGN(k_blk + 4u + size_t(r), s1);
  v[r] = float(bfloat(n0 * g0)) * s0;
  v[4 + r] = float(bfloat(n1 * g1)) * s1;
}

TNX_FWHT256(v, 0, lane);

const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
*(device vec<ROT_T, 4>*)(x_rot + out_off) = vec<ROT_T, 4>(ROT_T(v[0]), ROT_T(v[1]), ROT_T(v[2]), ROT_T(v[3]));
*(device vec<ROT_T, 4>*)(x_rot + out_off + 4u) = vec<ROT_T, 4>(ROT_T(v[4]), ROT_T(v[5]), ROT_T(v[6]), ROT_T(v[7]));

#elif EPI_MODE == 2

// Grid: (H_COUNT * 32, M_ROWS, 1), TG: (32, 1, 1).
// Reads untransposed SDPA output attn_out [1, H_COUNT, M_ROWS, 256] directly and gate half of q_proj [..., Q_STRIDE],
// writes H=256 rotated activation x_rot [M_ROWS, H_COUNT * 256].
const int M_ROWS = int(attn_out_shape[2]);
const int h = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);
const uint lane = thread_index_in_simdgroup;
const uint k_local = lane * 8u;

const size_t a_off = (size_t(h) * size_t(M_ROWS) + size_t(m)) * 256u + size_t(k_local);
const size_t q_off = size_t(m) * size_t(Q_STRIDE) + size_t(h) * 512u + 256u + size_t(k_local);

const vec<AT, 4> a0 = *(const device vec<AT, 4>*)(attn_out + a_off);
const vec<AT, 4> a1 = *(const device vec<AT, 4>*)(attn_out + a_off + 4u);
const vec<QT, 4> g0 = *(const device vec<QT, 4>*)(q_proj + q_off);
const vec<QT, 4> g1 = *(const device vec<QT, 4>*)(q_proj + q_off + 4u);

const size_t k_global = size_t(h) * 256u + size_t(k_local);
float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const float sig0 = 1.0f / (1.0f + metal::exp(-float(g0[r])));
  const float sig1 = 1.0f / (1.0f + metal::exp(-float(g1[r])));
  float s0, s1;
  TNX_SPLITMIX_SIGN(k_global + size_t(r), s0);
  TNX_SPLITMIX_SIGN(k_global + 4u + size_t(r), s1);
  v[r] = float(a0[r]) * sig0 * s0;
  v[4 + r] = float(a1[r]) * sig1 * s1;
}

TNX_FWHT256(v, 0, lane);

const size_t out_off = size_t(m) * size_t(H_COUNT * 256) + k_global;
*(device vec<ROT_T, 4>*)(x_rot + out_off) = vec<ROT_T, 4>(ROT_T(v[0]), ROT_T(v[1]), ROT_T(v[2]), ROT_T(v[3]));
*(device vec<ROT_T, 4>*)(x_rot + out_off + 4u) = vec<ROT_T, 4>(ROT_T(v[4]), ROT_T(v[5]), ROT_T(v[6]), ROT_T(v[7]));

#elif EPI_MODE == 3

// Grid: ((HV / 2) * 256, ceilDiv(M_ROWS, 8 * ROWS_PER_SG), 1), TG: (256, 1, 1).
// Fused prefill GDN epilogue: per-head RMSNorm(128) * norm_w * sigmoid(z) -> H=256 FWHT -> INT8 quant (xq [M, HV*128], xs [HV/2, M]).
static_assert((HV % 2) == 0 && HV >= 2, "HV must be a positive even integer");
static_assert(ROWS_PER_SG >= 1 && ROWS_PER_SG <= 8, "ROWS_PER_SG");
const int M_ROWS = y_shape[1];
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int blk = int(threadgroup_position_in_grid.x);

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int h = blk * 2 + int(half_sg);
const uint d_base = sub * 8u;
const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
const float eps = as_type<float>(uint(EPS_BITS));
const uint smask = tnx_sign_mask8(k_blk);

vec<NT, 4> nw0, nw1;
if constexpr (sizeof(NT) == 2) {
  const uint4 nwu = *(const device uint4*)(norm_w + d_base);
  nw0 = as_type<vec<NT, 4>>(nwu.xy);
  nw1 = as_type<vec<NT, 4>>(nwu.zw);
} else {
  nw0 = *(const device vec<NT, 4>*)(norm_w + d_base);
  nw1 = *(const device vec<NT, 4>*)(norm_w + d_base + 4u);
}

#define TNX_LOAD_YZ(row_, y0_, y1_, z0_, z1_)                                                     \
  do {                                                                                            \
    const size_t y_off_ = (size_t(row_) * size_t(HV) + size_t(h)) * 128u + size_t(d_base);        \
    const size_t z_off_ = size_t(row_) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(h) * 128u + size_t(d_base); \
    if constexpr (sizeof(YT) == 2) {                                                              \
      const uint4 yu_ = *(const device uint4*)(y + y_off_);                                       \
      (y0_) = as_type<vec<YT, 4>>(yu_.xy);                                                        \
      (y1_) = as_type<vec<YT, 4>>(yu_.zw);                                                        \
    } else {                                                                                      \
      (y0_) = *(const device vec<YT, 4>*)(y + y_off_);                                            \
      (y1_) = *(const device vec<YT, 4>*)(y + y_off_ + 4u);                                       \
    }                                                                                             \
    if constexpr (sizeof(ZT) == 2 && (Z_OFF % 8) == 0 && (Z_STRIDE % 8) == 0) {                   \
      const uint4 zu_ = *(const device uint4*)(z_buf + z_off_);                                   \
      (z0_) = as_type<vec<ZT, 4>>(zu_.xy);                                                        \
      (z1_) = as_type<vec<ZT, 4>>(zu_.zw);                                                        \
    } else {                                                                                      \
      (z0_) = *(const device vec<ZT, 4>*)(z_buf + z_off_);                                        \
      (z1_) = *(const device vec<ZT, 4>*)(z_buf + z_off_ + 4u);                                   \
    }                                                                                             \
  } while (0)

if constexpr (NGQ_FAST == 2) {
  // 0-ULP bit-exact fast path: contiguous rows per SG, exact exp/divide, unscaled FWHT (-8 FMUL/row), and post-store prefetch commit.
  const int m0 = int(threadgroup_position_in_grid.y) * (8 * ROWS_PER_SG) + int(sgid) * ROWS_PER_SG;
  if (m0 >= M_ROWS) return;

  vec<YT, 4> y0, y1;
  vec<ZT, 4> z0, z1;
  TNX_LOAD_YZ(m0, y0, y1, z0, z1);

  for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
    const int m = m0 + rr;
    if (m >= M_ROWS) break;

    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float a = float(y0[r]);
      const float b = float(y1[r]);
      sum_sq = metal::fma(a, a, sum_sq);
      sum_sq = metal::fma(b, b, sum_sq);
    }
    sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

    const float inv_rms = metal::rsqrt(sum_sq * 0.0078125f + eps);

    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float n0 = float(bfloat(float(y0[r]) * inv_rms)) * float(nw0[r]);
      const float n1 = float(bfloat(float(y1[r]) * inv_rms)) * float(nw1[r]);
      const float g0 = 1.0f / (1.0f + metal::exp(-float(z0[r])));
      const float g1 = 1.0f / (1.0f + metal::exp(-float(z1[r])));
      const float p0 = float(bfloat(n0 * g0));
      const float p1 = float(bfloat(n1 * g1));
      v[r] = (((smask >> uint(r)) & 1u) != 0u) ? -p0 : p0;
      v[4 + r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -p1 : p1;
    }

    vec<YT, 4> y0_nxt, y1_nxt;
    vec<ZT, 4> z0_nxt, z1_nxt;
    if constexpr (ROWS_PER_SG > 1) {
      if (rr + 1 < ROWS_PER_SG && m + 1 < M_ROWS) {
        TNX_LOAD_YZ(m + 1, y0_nxt, y1_nxt, z0_nxt, z1_nxt);
      }
    }

    TNX_FWHT256_UNSCALED(v, 0, lane);

    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) amax = metal::max(amax, metal::abs(v[r]));
    amax = simd_max(amax);
    const float amax_scaled = amax * 0.0625f;
    const float sv = metal::max(precise::divide(amax_scaled, 127.0f), 1e-20f);
    const float inv = precise::divide(0.0625f, sv);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
    *(device uint2*)(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) xs[size_t(blk) * size_t(M_ROWS) + size_t(m)] = sv;

    if constexpr (ROWS_PER_SG > 1) {
      y0 = y0_nxt;
      y1 = y1_nxt;
      z0 = z0_nxt;
      z1 = z1_nxt;
    }
  }
} else if constexpr (NGQ_FAST == 1) {
  const int m_base = int(threadgroup_position_in_grid.y) * (8 * ROWS_PER_SG) + int(sgid);
  if (m_base >= M_ROWS) return;

  vec<YT, 4> y0, y1;
  vec<ZT, 4> z0, z1;
  TNX_LOAD_YZ(m_base, y0, y1, z0, z1);

  for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
    const int m = m_base + rr * 8;
    if (m >= M_ROWS) break;

    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float a = float(y0[r]);
      const float b = float(y1[r]);
      sum_sq = metal::fma(a, a, sum_sq);
      sum_sq = metal::fma(b, b, sum_sq);
    }
    sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

    const float inv_rms = metal::rsqrt(sum_sq * 0.0078125f + eps);

    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float n0 = float(bfloat(float(y0[r]) * inv_rms)) * float(nw0[r]);
      const float n1 = float(bfloat(float(y1[r]) * inv_rms)) * float(nw1[r]);
      const float g0 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z0[r])));
      const float g1 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z1[r])));
      const float p0 = float(bfloat(n0 * g0));
      const float p1 = float(bfloat(n1 * g1));
      v[r] = (((smask >> uint(r)) & 1u) != 0u) ? -p0 : p0;
      v[4 + r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -p1 : p1;
    }

    vec<YT, 4> y0_nxt, y1_nxt;
    vec<ZT, 4> z0_nxt, z1_nxt;
    if constexpr (ROWS_PER_SG > 1) {
      if (rr + 1 < ROWS_PER_SG && m + 8 < M_ROWS) {
        TNX_LOAD_YZ(m + 8, y0_nxt, y1_nxt, z0_nxt, z1_nxt);
      }
    }

    TNX_FWHT256_UNSCALED(v, 0, lane);

    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) amax = metal::max(amax, metal::abs(v[r]));
    amax = simd_max(amax);
    const float amax_c = metal::max(amax, 1.27e-18f * 16.0f);
    const float sv = amax_c * (0.0625f / 127.0f);
    const float inv = metal::fast::divide(127.0f, amax_c);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
    *(device uint2*)(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) xs[size_t(blk) * size_t(M_ROWS) + size_t(m)] = sv;

    if constexpr (ROWS_PER_SG > 1) {
      if (rr + 1 < ROWS_PER_SG) {
        y0 = y0_nxt;
        y1 = y1_nxt;
        z0 = z0_nxt;
        z1 = z1_nxt;
      }
    }
  }
} else {
  const int m_base = int(threadgroup_position_in_grid.y) * (8 * ROWS_PER_SG) + int(sgid);
  if (m_base >= M_ROWS) return;

  vec<YT, 4> y0, y1;
  vec<ZT, 4> z0, z1;
  TNX_LOAD_YZ(m_base, y0, y1, z0, z1);

  for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
    const int m = m_base + rr * 8;
    if (m >= M_ROWS) break;

    float yf[8];
    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float a = float(y0[r]);
      const float b = float(y1[r]);
      yf[r] = a;
      yf[4 + r] = b;
      sum_sq = metal::fma(a, a, sum_sq);
      sum_sq = metal::fma(b, b, sum_sq);
    }
    sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

    const float inv_rms = metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps));

    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
      const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
      const float g0 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z0[r])));
      const float g1 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z1[r])));
      const float p0 = float(bfloat(n0 * g0));
      const float p1 = float(bfloat(n1 * g1));
      v[r] = (((smask >> uint(r)) & 1u) != 0u) ? -p0 : p0;
      v[4 + r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -p1 : p1;
    }

    // Prefetch next row before FWHT shuffles so DRAM fetch overlaps with SIMD shuffles.
    vec<YT, 4> y0_nxt, y1_nxt;
    vec<ZT, 4> z0_nxt, z1_nxt;
    if (rr + 1 < ROWS_PER_SG && m + 8 < M_ROWS) {
      TNX_LOAD_YZ(m + 8, y0_nxt, y1_nxt, z0_nxt, z1_nxt);
    }

    TNX_FWHT256(v, 0, lane);

    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) amax = metal::fast::max(amax, metal::fast::abs(v[r]));
    amax = simd_max(amax);
    const float sv = metal::fast::max(precise::divide(amax, 127.0f), 1e-20f);
    const float inv = precise::divide(1.0f, sv);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(metal::fast::clamp(metal::fast::rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(metal::fast::clamp(metal::fast::rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
    *(device uint2*)(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) xs[size_t(blk) * size_t(M_ROWS) + size_t(m)] = sv;

    y0 = y0_nxt;
    y1 = y1_nxt;
    z0 = z0_nxt;
    z1 = z1_nxt;
  }
}

#undef TNX_LOAD_YZ

#elif EPI_MODE == 4

// Grid: (H_COUNT * 256, ceilDiv(M_ROWS, 8 * ROWS_PER_SG), 1), TG: (256, 1, 1).
// Fused prefill attention epilogue: untransposed SDPA [1, H_COUNT, M, 256] * sigmoid(q_proj_gate) -> H=256 FWHT -> INT8 quant.
static_assert(ROWS_PER_SG >= 1 && ROWS_PER_SG <= 8, "ROWS_PER_SG");
static_assert(EPIQ_FAST != 0 || ROWS_PER_SG == 1, "EPIQ_FAST=0 requires ROWS_PER_SG=1");
const int M_ROWS = attn_out_shape[2];
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int h = int(threadgroup_position_in_grid.x);
const uint k_local = lane * 8u;
const size_t k_global = size_t(h) * 256u + size_t(k_local);

if constexpr (EPIQ_FAST != 0) {
  const int m0 = int(threadgroup_position_in_grid.y) * (8 * ROWS_PER_SG) + int(sgid) * ROWS_PER_SG;
  if (m0 >= M_ROWS) return;
  const uint smask = tnx_sign_mask8(k_global);

#define TNX_LOAD_AG(row_, a0_, a1_, g0_, g1_)                                                        \
  do {                                                                                               \
    const size_t a_off_ = (size_t(h) * size_t(M_ROWS) + size_t(row_)) * 256u + size_t(k_local);      \
    const size_t q_off_ = size_t(row_) * size_t(Q_STRIDE) + size_t(h) * 512u + 256u + size_t(k_local); \
    if constexpr (sizeof(AT) == 2) {                                                                 \
      const uint4 au_ = *(const device uint4*)(attn_out + a_off_);                                   \
      (a0_) = as_type<vec<AT, 4>>(au_.xy);                                                           \
      (a1_) = as_type<vec<AT, 4>>(au_.zw);                                                           \
    } else {                                                                                         \
      (a0_) = *(const device vec<AT, 4>*)(attn_out + a_off_);                                        \
      (a1_) = *(const device vec<AT, 4>*)(attn_out + a_off_ + 4u);                                   \
    }                                                                                                \
    if constexpr (sizeof(QT) == 2) {                                                                 \
      const uint4 gu_ = *(const device uint4*)(q_proj + q_off_);                                     \
      (g0_) = as_type<vec<QT, 4>>(gu_.xy);                                                           \
      (g1_) = as_type<vec<QT, 4>>(gu_.zw);                                                           \
    } else {                                                                                         \
      (g0_) = *(const device vec<QT, 4>*)(q_proj + q_off_);                                          \
      (g1_) = *(const device vec<QT, 4>*)(q_proj + q_off_ + 4u);                                     \
    }                                                                                                \
  } while (0)

  vec<AT, 4> a0, a1;
  vec<QT, 4> g0, g1;
  TNX_LOAD_AG(m0, a0, a1, g0, g1);

  for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
    const int m = m0 + rr;
    if (m >= M_ROWS) break;

    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float sig0, sig1;
      if constexpr (EPIQ_FAST == 2) {
        sig0 = 1.0f / (1.0f + metal::exp(-float(g0[r])));
        sig1 = 1.0f / (1.0f + metal::exp(-float(g1[r])));
      } else {
        sig0 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[r])));
        sig1 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[r])));
      }
      const float p0 = float(a0[r]) * sig0;
      const float p1 = float(a1[r]) * sig1;
      v[r] = (((smask >> uint(r)) & 1u) != 0u) ? -p0 : p0;
      v[4 + r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -p1 : p1;
    }

    vec<AT, 4> a0_nxt, a1_nxt;
    vec<QT, 4> g0_nxt, g1_nxt;
    if constexpr (ROWS_PER_SG > 1) {
      if (rr + 1 < ROWS_PER_SG && m + 1 < M_ROWS) {
        TNX_LOAD_AG(m + 1, a0_nxt, a1_nxt, g0_nxt, g1_nxt);
      }
    }
    TNX_FWHT256_UNSCALED(v, 0, lane);

    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) amax = metal::max(amax, metal::abs(v[r]));
    amax = simd_max(amax);
    float sv, inv;
    if constexpr (EPIQ_FAST == 2) {
      const float amax_scaled = amax * 0.0625f;
      sv = metal::max(precise::divide(amax_scaled, 127.0f), 1e-20f);
      inv = precise::divide(0.0625f, sv);
    } else {
      sv = metal::max(amax * (1.0f / (127.0f * 16.0f)), 1e-20f);
      inv = metal::fast::divide(1.0f / 16.0f, sv);
    }
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    const size_t out_off = size_t(m) * size_t(H_COUNT * 256) + k_global;
    *(device uint2*)(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) xs[size_t(h) * size_t(M_ROWS) + size_t(m)] = sv;

    if constexpr (ROWS_PER_SG > 1) {
      a0 = a0_nxt;
      a1 = a1_nxt;
      g0 = g0_nxt;
      g1 = g1_nxt;
    }
  }

#undef TNX_LOAD_AG
} else {
  const int m = int(threadgroup_position_in_grid.y) * 8 + int(sgid);
  if (m >= M_ROWS) return;

  const size_t a_off = (size_t(h) * size_t(M_ROWS) + size_t(m)) * 256u + size_t(k_local);
  const size_t q_off = size_t(m) * size_t(Q_STRIDE) + size_t(h) * 512u + 256u + size_t(k_local);

  const vec<AT, 4> a0 = *(const device vec<AT, 4>*)(attn_out + a_off);
  const vec<AT, 4> a1 = *(const device vec<AT, 4>*)(attn_out + a_off + 4u);
  const vec<QT, 4> g0 = *(const device vec<QT, 4>*)(q_proj + q_off);
  const vec<QT, 4> g1 = *(const device vec<QT, 4>*)(q_proj + q_off + 4u);

  float v[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float sig0 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[r])));
    const float sig1 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[r])));
    float s0, s1;
    TNX_SPLITMIX_SIGN(k_global + size_t(r), s0);
    TNX_SPLITMIX_SIGN(k_global + 4u + size_t(r), s1);
    v[r] = float(a0[r]) * sig0 * s0;
    v[4 + r] = float(a1[r]) * sig1 * s1;
  }

  TNX_FWHT256(v, 0, lane);

  float amax = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) amax = metal::fast::max(amax, metal::fast::abs(v[r]));
  amax = simd_max(amax);
  const float sv = metal::fast::max(precise::divide(amax, 127.0f), 1e-20f);
  const float inv = precise::divide(1.0f, sv);
  char4 q0, q1;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    q0[r] = char(metal::fast::clamp(metal::fast::rint(v[r] * inv), -127.0f, 127.0f));
    q1[r] = char(metal::fast::clamp(metal::fast::rint(v[4 + r] * inv), -127.0f, 127.0f));
  }
  const size_t out_off = size_t(m) * size_t(H_COUNT * 256) + k_global;
  *(device char4*)(xq + out_off) = q0;
  *(device char4*)(xq + out_off + 4u) = q1;
  if (lane == 0u) xs[size_t(h) * size_t(M_ROWS) + size_t(m)] = sv;
}

#elif EPI_MODE == 5

// Fused GDN prologue (`M = 1..16`):
//   tg_x == 0: RotateBlock(X [M, K] bf16 -> X_ROT [M, K] ROT_T)
//   tg_x >= 1: joined_ab GEMV (X [M, K] bf16 @ W_AB [K, 2*HV] bf16 -> A_OUT [1, M, HV] bf16, B_OUT [1, M, HV] bf16).
// Grid: ((1 + (2 * HV) / 16) * 256, M, 1), TG: (256, 1, 1).
static_assert(K >= 256 && (K % 256) == 0 && K <= 4096, "K must be a multiple of 256 up to 4096");
static_assert(HV >= 8 && (HV % 8) == 0, "HV must be a multiple of 8");
constexpr int NSG = 8;
constexpr int NB = K / 256;
constexpr int MAX_C = (NB + NSG - 1) / NSG;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int tg_x = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);

threadgroup bfloat x_tg[K] __attribute__((aligned(16)));
threadgroup float red_ab[NSG * 2 * 16];

if (tg_x == 0) {
  const size_t x_row = size_t(m) * size_t(K);
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(X + x_row + k_local);
      const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(X + x_row + k_local + 4u);
      const uint smask = tnx_sign_mask8(k_local);
      float rot_v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        rot_v[r] = (((smask >> r) & 1u) != 0u) ? -float(x0[r]) : float(x0[r]);
        rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -float(x1[r]) : float(x1[r]);
      }
      TNX_FWHT256(rot_v, 0, lane);
      *(device vec<ROT_T, 4>*)(X_ROT + x_row + k_local) = vec<ROT_T, 4>(ROT_T(rot_v[0]), ROT_T(rot_v[1]), ROT_T(rot_v[2]), ROT_T(rot_v[3]));
      *(device vec<ROT_T, 4>*)(X_ROT + x_row + k_local + 4u) = vec<ROT_T, 4>(ROT_T(rot_v[4]), ROT_T(rot_v[5]), ROT_T(rot_v[6]), ROT_T(rot_v[7]));
    }
  }
} else {
  const device bfloat* x_row = X + size_t(m) * size_t(K);
  for (int kk = int(tid) * 8; kk < K; kk += 256 * 8) {
    *(threadgroup vec<bfloat, 4>*)(x_tg + kk) = *(const device vec<bfloat, 4>*)(x_row + kk);
    *(threadgroup vec<bfloat, 4>*)(x_tg + kk + 4) = *(const device vec<bfloat, 4>*)(x_row + kk + 4);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Canonical 8-SG x 32-lane x 8 a/b K-reduction order (0-ULP identical to EPI_MODE 6 FUSE_AB and EPI_MODE 11 !EPI11_V2).
  const int col0 = (tg_x - 1) * 16;
  const int w_stride = 2 * HV;
  float acc[16];
#pragma clang loop unroll(full)
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  for (uint k = (sgid * 32u + lane) * 8u; k < uint(K); k += 8u * 256u) {
    float xv[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) xv[r] = float(x_tg[k + uint(r)]);
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const device bfloat* wr = W_AB + size_t(k + uint(r)) * size_t(w_stride) + size_t(col0);
      const vec<bfloat, 4> w0 = *(const device vec<bfloat, 4>*)(wr + 0);
      const vec<bfloat, 4> w1 = *(const device vec<bfloat, 4>*)(wr + 4);
      const vec<bfloat, 4> w2 = *(const device vec<bfloat, 4>*)(wr + 8);
      const vec<bfloat, 4> w3 = *(const device vec<bfloat, 4>*)(wr + 12);
      const float xvr = xv[r];
      acc[0]  = metal::fma(xvr, float(w0[0]), acc[0]);
      acc[1]  = metal::fma(xvr, float(w0[1]), acc[1]);
      acc[2]  = metal::fma(xvr, float(w0[2]), acc[2]);
      acc[3]  = metal::fma(xvr, float(w0[3]), acc[3]);
      acc[4]  = metal::fma(xvr, float(w1[0]), acc[4]);
      acc[5]  = metal::fma(xvr, float(w1[1]), acc[5]);
      acc[6]  = metal::fma(xvr, float(w1[2]), acc[6]);
      acc[7]  = metal::fma(xvr, float(w1[3]), acc[7]);
      acc[8]  = metal::fma(xvr, float(w2[0]), acc[8]);
      acc[9]  = metal::fma(xvr, float(w2[1]), acc[9]);
      acc[10] = metal::fma(xvr, float(w2[2]), acc[10]);
      acc[11] = metal::fma(xvr, float(w2[3]), acc[11]);
      acc[12] = metal::fma(xvr, float(w3[0]), acc[12]);
      acc[13] = metal::fma(xvr, float(w3[1]), acc[13]);
      acc[14] = metal::fma(xvr, float(w3[2]), acc[14]);
      acc[15] = metal::fma(xvr, float(w3[3]), acc[15]);
    }
  }
#pragma clang loop unroll(full)
  for (int c = 0; c < 16; ++c) {
    const float s_ab = simd_sum(acc[c]);
    if (lane == 0u) red_ab[int(sgid) * 16 + c] = s_ab;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u && lane < 16u) {
    float sum = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) sum += red_ab[g * 16 + int(lane)];
    const int gcol = col0 + int(lane);
    if (gcol < HV) {
      A_OUT[size_t(m) * size_t(HV) + size_t(gcol)] = bfloat(sum);
    } else {
      B_OUT[size_t(m) * size_t(HV) + size_t(gcol - HV)] = bfloat(sum);
    }
  }
}

#elif EPI_MODE == 6

// Strided GDN verify tree Launch 1 (K1P_strided): reads j_all [1, T, QS] at offset 0,
// and either a_in/b_in at AOFF/BOFF (FUSE_AB == 0) or x_in [1, T, K] & w_ab [K, 2*HV] (FUSE_AB == 1).
// 0 TG SMEM. Grid: (32, 2 * HK + HV, TL), TG: (32, 1, 1).
#ifndef FUSE_AB
#define FUSE_AB 0
#endif
constexpr int GRP = HV / HK;
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.y;
const uint t = threadgroup_position_in_grid.z;
const int comp = head < uint(HK) ? 0 : (head < uint(2 * HK) ? 1 : 2);
const uint h = comp == 0 ? head : (comp == 1 ? head - uint(HK) : head - uint(2 * HK));
const uint cb = comp == 0 ? h * uint(DK) : (comp == 1 ? uint(HK * DK) + h * uint(DK) : uint(2 * HK * DK) + h * uint(DV));
T act[4];
float sumsq = 0.0f;
for (int i = 0; i < 4; ++i) {
  const uint ch = cb + lane * 4u + uint(i);
  float acc = 0.0f;
  for (int tap = 0; tap < 4; ++tap) {
    const int w = parents[TL + int(t) * 4 + tap];
    const T xv = w < 3 ? conv_state[size_t(w) * size_t(C) + ch] : qkv[size_t(w - 3) * size_t(QS) + ch];
    acc += float(xv) * float(conv_w[ch * 4u + uint(tap)]);
  }
  const T conv = T(acc);
  const T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
  const T sig = conv < T(0) ? sy : T(1) - sy;
  act[i] = conv * sig;
  const float v = float(act[i]);
  sumsq += v * v;
  conv_in[size_t(3u + t) * size_t(C) + ch] = qkv[size_t(t) * size_t(QS) + ch];
  for (int r = int(t); r < 3; r += TL) conv_in[size_t(r) * size_t(C) + ch] = conv_state[size_t(r) * size_t(C) + ch];
}
if (comp < 2) {
  sumsq = simd_sum(sumsq);
  const float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
  const T scale = comp == 0 ? q_scale : k_scale;
  device float* dst = (comp == 0 ? pq : pk) + (size_t(t) * size_t(HK) + h) * size_t(DK);
  for (int i = 0; i < 4; ++i) dst[lane * 4u + uint(i)] = float(scale * T(1) * T(float(act[i]) * inv));
} else {
  for (int i = 0; i < 4; ++i) pv[(size_t(t) * size_t(HV) + h) * size_t(DV) + lane * 4u + uint(i)] = float(act[i]);
#if FUSE_AB
  // Canonical 8-SG x 32-lane x 8 a/b K-reduction order (0-ULP identical to EPI_MODE 5 and EPI_MODE 11 !EPI11_V2).
  float tot_a = 0.0f;
  float tot_b = 0.0f;
  const device T* xr = x_in + size_t(t) * size_t(K);
  const device T* wa = w_ab + size_t(h);
  const size_t w_str = size_t(2 * HV);
  if constexpr ((K % 8) == 0) {
    for (uint ks = 0u; ks < 8u; ++ks) {
      float acc_a = 0.0f;
      float acc_b = 0.0f;
      for (uint k = (ks * 32u + lane) * 8u; k < uint(K); k += 8u * 256u) {
        const uint4 xu = *(const device uint4*)(xr + k);
        const vec<T, 4> x0 = as_type<vec<T, 4>>(xu.xy);
        const vec<T, 4> x1 = as_type<vec<T, 4>>(xu.zw);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float xv0 = float(x0[r]);
          const size_t wr0 = size_t(k + uint(r)) * w_str;
          acc_a = metal::fma(xv0, float(wa[wr0]), acc_a);
          acc_b = metal::fma(xv0, float(wa[wr0 + size_t(HV)]), acc_b);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float xv1 = float(x1[r]);
          const size_t wr1 = size_t(k + 4u + uint(r)) * w_str;
          acc_a = metal::fma(xv1, float(wa[wr1]), acc_a);
          acc_b = metal::fma(xv1, float(wa[wr1 + size_t(HV)]), acc_b);
        }
      }
      tot_a += simd_sum(acc_a);
      tot_b += simd_sum(acc_b);
    }
  } else {
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint k = lane; k < uint(K); k += 32u) {
      const float xv = float(xr[k]);
      const size_t wr = size_t(k) * w_str;
      acc_a = metal::fma(xv, float(wa[wr]), acc_a);
      acc_b = metal::fma(xv, float(wa[wr + size_t(HV)]), acc_b);
    }
    tot_a = simd_sum(acc_a);
    tot_b = simd_sum(acc_b);
  }
  const T av = T(tot_a);
  const T bv = T(tot_b);
#endif
  if (lane == 0u) {
    const float ea = metal::precise::exp(float(A_log[h]));
#if !FUSE_AB
    const T bv = b_in[size_t(t) * size_t(ABS) + size_t(BOFF) + h];
    const T av = a_in[size_t(t) * size_t(ABS) + size_t(AOFF) + h];
#endif
    const T by = T(1) / (T(1) + metal::exp(metal::abs(bv)));
    const T bsig = bv < T(0) ? by : T(1) - by;
    pg[(size_t(t) * size_t(HV) + h) * 2u + 1u] = float(bsig);
    const GT apd = GT(float(av) + float(dt_bias[h]));
    float sp;
    if (float(apd) > 20.0f) {
      sp = float(apd);
    } else {
      const float ex = metal::precise::exp(float(apd));
      const float xp1 = 1.0f + ex;
      if (xp1 == 1.0f) {
        sp = ex;
      } else {
        sp = ex * (metal::log(xp1) / (xp1 - 1.0f));
      }
    }
    pg[(size_t(t) * size_t(HV) + h) * 2u] = float(GT(metal::precise::exp(-(ea * sp))));
  }
}

#elif EPI_MODE == 7

// Strided GDN verify tree Launch 2 (K1TR_vec): vectorized vec<StT, 4> state load/round
// + LINEAR template arg (0/1) to skip kept[TL] on linear MTP verify. 0 TG SMEM.
// Grid: (32, DV, HV), TG: (32, 4, 1).
constexpr int GRP = HV / HK;
const uint lane = thread_index_in_simdgroup;
const uint dv = thread_position_in_grid.y;
const uint hv = thread_position_in_grid.z;
const uint hk = hv / uint(GRP);
const size_t base = (size_t(hv) * size_t(DV) + size_t(dv)) * size_t(DK) + size_t(lane) * 4u;
const vec<StT, 4> st_init = *(const device vec<StT, 4>*)(state_in + base);
float st[4] = { float(st_init[0]), float(st_init[1]), float(st_init[2]), float(st_init[3]) };
float kept[LINEAR != 0 ? 1 : TL][4];
if constexpr (LINEAR != 0) (void)parents;
float4 kn = *(const device float4*)(pk + hk * uint(DK) + lane * 4u);
float4 qn = *(const device float4*)(pq + hk * uint(DK) + lane * 4u);
float gn = pg[hv * 2u], bn = pg[hv * 2u + 1u], vn = pv[hv * uint(DV) + dv];
for (int t = 0; t < TL; ++t) {
  const float4 kk = kn, qq = qn;
  const float g = gn, beta = bn, vt = vn;
  if (t + 1 < TL) {
    kn = *(const device float4*)(pk + (size_t(t + 1) * size_t(HK) + hk) * size_t(DK) + lane * 4u);
    qn = *(const device float4*)(pq + (size_t(t + 1) * size_t(HK) + hk) * size_t(DK) + lane * 4u);
    gn = pg[(size_t(t + 1) * size_t(HV) + hv) * 2u];
    bn = pg[(size_t(t + 1) * size_t(HV) + hv) * 2u + 1u];
    vn = pv[(size_t(t + 1) * size_t(HV) + hv) * size_t(DV) + dv];
  }
  if constexpr (LINEAR == 0) {
    const int p = parents[t];
    if (t > 0 && p != t - 1) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) st[i] = kept[p][i];
    }
  }
  float kv_mem = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    st[i] = st[i] * g;
    kv_mem += st[i] * kk[i];
  }
  kv_mem = simd_sum(kv_mem);
  const float delta = (vt - kv_mem) * beta;
  float out = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    st[i] = st[i] + kk[i] * delta;
    out += st[i] * qq[i];
  }
  out = simd_sum(out);
  if (lane == 0u) y[(size_t(t) * size_t(HV) + hv) * size_t(DV) + dv] = static_cast<T>(out);
  const vec<StT, 4> st_r = vec<StT, 4>(
      static_cast<StT>(st[0]), static_cast<StT>(st[1]), static_cast<StT>(st[2]), static_cast<StT>(st[3]));
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) st[i] = float(st_r[i]);
  if constexpr (LINEAR == 0) {
    if (parents[5 * TL + t] != 0) {
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) kept[t][i] = st[i];
    }
  }
}

#elif EPI_MODE == 8

// Fused attention prep directly from joined_qkvi [1, S, J_STRIDE] or [S, J_STRIDE]:
//   - Q (HQ heads x 256, strided by 512 with gate half): per-head RMSNorm(256) + partial RoPE -> oq [1, HQ, S, 256]
//   - K (HK heads x 256 at offset HQ*512): per-head RMSNorm(256) + partial RoPE -> ok [1, HK, S, 256]
//   - V (HK heads x 256 at offset V_OFF): transpose -> ov [1, HK, S, 256]
//   - Optional K_RAW (IDX_HD at offset KRAW_OFF when WITH_KRAW != 0): -> ok_raw [1, S, IDX_HD]
// Grid: ((HQ + HK + HK + (WITH_KRAW ? 1 : 0)) * S * 64, 1, 1), TG: (64, 1, 1).
#ifndef TNX_WITH_KRAW
#define TNX_WITH_KRAW 0
#endif
#ifndef TNX_WITH_IDX_Q
#define TNX_WITH_IDX_Q 0
#endif

constexpr uint HD = 256u;
constexpr uint half_rd = uint(RD) / 2u;
const uint row = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint simd_lane = thread_index_in_simdgroup;
const uint simd_group = simdgroup_index_in_threadgroup;
const uint S = uint(j_all_shape[j_all_ndim - 2]);
const uint q_rows = uint(HQ) * S;
const uint k_rows = uint(HK) * S;
const uint v_rows = uint(HK) * S;

#if TNX_WITH_IDX_Q
const uint kraw_rows = (TNX_WITH_KRAW != 0) ? S : 0u;
if (row >= q_rows + k_rows + v_rows + kraw_rows) {
  if (tid >= 32u) return;
  const uint lane = tid;
  const uint idx_row = row - q_rows - k_rows - v_rows - kraw_rows;
  const uint ih = idx_row / uint(S);
  const uint seq = idx_row % uint(S);
  const device T* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(IDXQ_OFF) + size_t(ih) * size_t(IDX_HD);
  float v0 = float(src[lane]);
  float v1 = float(src[lane + 32u]);
  float v2 = float(src[lane + 64u]);
  float v3 = float(src[lane + 96u]);
  const float eps = as_type<float>(uint(EPS_BITS));
  const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
  v0 = float(T((v0 * inv_rms) * float(iqw[lane])));
  v1 = float(T((v1 * inv_rms) * float(iqw[lane + 32u])));
  v2 = float(T((v2 * inv_rms) * float(iqw[lane + 64u])));
  v3 = float(T((v3 * inv_rms) * float(iqw[lane + 96u])));
  if constexpr (RD == 32) {
    const device float* arow = angles + size_t(seq) * size_t(RD);
    const float partner = simd_shuffle_xor(v0, ushort(16));
    if (lane < 16u) {
      const float cs = arow[lane];
      const float sn = arow[16u + lane];
      v0 = v0 * cs - partner * sn;
    } else {
      const float cs = arow[lane - 16u];
      const float sn = arow[lane];
      v0 = partner * sn + v0 * cs;
    }
  } else if constexpr (RD == 64) {
    const device float* arow = angles + size_t(seq) * size_t(RD);
    const float cs = arow[lane];
    const float sn = arow[32u + lane];
    const float r0 = v0 * cs - v1 * sn;
    const float r1 = v0 * sn + v1 * cs;
    v0 = r0;
    v1 = r1;
  } else if constexpr (RD == 128) {
    const device float* arow = angles + size_t(seq) * size_t(RD);
    const float cs0 = arow[lane];
    const float sn0 = arow[64u + lane];
    const float r0 = v0 * cs0 - v2 * sn0;
    const float r2 = v0 * sn0 + v2 * cs0;
    const float cs1 = arow[32u + lane];
    const float sn1 = arow[96u + lane];
    const float r1 = v1 * cs1 - v3 * sn1;
    const float r3 = v1 * sn1 + v3 * cs1;
    v0 = r0;
    v1 = r1;
    v2 = r2;
    v3 = r3;
  }
  const size_t out_base = (size_t(ih) * size_t(S) + size_t(seq)) * 128u;
  oq_idx[out_base + lane] = T(v0);
  oq_idx[out_base + lane + 32u] = T(v1);
  oq_idx[out_base + lane + 64u] = T(v2);
  oq_idx[out_base + lane + 96u] = T(v3);
  return;
}
#endif

#if TNX_WITH_KRAW
if (row >= q_rows + k_rows + v_rows) {
  const uint seq = row - q_rows - k_rows - v_rows;
  const device T* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(KRAW_OFF);
  device T* dst = ok_raw + size_t(seq) * size_t(IDX_HD);
  for (uint i = tid; i < uint(IDX_HD); i += 64u) dst[i] = src[i];
  return;
}
#endif

if (row >= q_rows + k_rows) {
  const uint local_row = row - q_rows - k_rows;
  const uint head = local_row / uint(S);
  const uint seq = local_row % uint(S);
  const device T* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(V_OFF) + size_t(head) * HD;
  device T* dst = ov + size_t(local_row) * HD;
  const uint base = tid * 4u;
  *(device vec<T, 4>*)(dst + base) = *(const device vec<T, 4>*)(src + base);
  return;
}

const bool is_q = row < q_rows;
const uint local_row = is_q ? row : (row - q_rows);
const uint head = local_row / uint(S);
const uint seq = local_row % uint(S);
const device T* src = is_q
    ? (j_all + size_t(seq) * size_t(J_STRIDE) + size_t(head) * 512u)
    : (j_all + size_t(seq) * size_t(J_STRIDE) + size_t(HQ) * 512u + size_t(head) * HD);
device T* dst = is_q ? (oq + size_t(local_row) * HD) : (ok + size_t(local_row) * HD);
const uint base = tid * 4u;
const float eps = as_type<float>(uint(EPS_BITS));

threadgroup float local_sums[32];
threadgroup float local_inv[1];
threadgroup T nrm[HD];

float acc = 0.0f;
#pragma clang loop unroll(full)
for (uint i = 0; i < 4; ++i) {
  const float v = float(src[base + i]);
  acc += v * v;
}
acc = simd_sum(acc);
if (simd_group == 0u) local_sums[simd_lane] = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_lane == 0u) local_sums[simd_group] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group == 0u) {
  acc = simd_sum(local_sums[simd_lane]);
  if (simd_lane == 0u) local_inv[0] = metal::precise::rsqrt(acc / float(HD) + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = local_inv[0];

if (is_q) {
  const vec<QT, 4> wv = *(const device vec<QT, 4>*)(qw + base);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    nrm[base + i] = T(T(wv[i]) * T(float(src[base + i]) * inv));
  }
} else {
  const vec<KT, 4> wv = *(const device vec<KT, 4>*)(kw + base);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    nrm[base + i] = T(T(wv[i]) * T(float(src[base + i]) * inv));
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const device float* arow = angles + size_t(seq) * size_t(RD);
#pragma clang loop unroll(full)
for (uint i = 0; i < 4; ++i) {
  const uint j = base + i;
  T r;
  if (j >= uint(RD)) {
    r = nrm[j];
  } else if (j < half_rd) {
    r = T(float(nrm[j]) * arow[j] - float(nrm[j + half_rd]) * arow[half_rd + j]);
  } else {
    r = T(float(nrm[j - half_rd]) * arow[j] + float(nrm[j]) * arow[j - half_rd]);
  }
  dst[j] = r;
}

#elif EPI_MODE == 9

// Fused RMSNorm(NORM_DIM) + per-ROW_DIM H=256 FWHT rotation -> x_rot [M * (NORM_DIM / ROW_DIM), ROW_DIM].
// Grid: (NSG * 32, M_ROWS, 1), TG: (NSG * 32, 1, 1), where NSG = NORM_DIM / 256 (<= 32).
static_assert((NORM_DIM % 256) == 0 && (ROW_DIM % 256) == 0 && (NORM_DIM % ROW_DIM) == 0, "NORM_DIM/ROW_DIM");
constexpr int NSG = NORM_DIM / 256;
constexpr int BLKS_PER_ROW = ROW_DIM / 256;
static_assert(NSG >= 1 && NSG <= 32, "NSG <= 32");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int m = int(threadgroup_position_in_grid.y);
const size_t x_off = size_t(m) * size_t(NORM_DIM) + size_t(sgid) * 256u + size_t(lane) * 8u;
const size_t w_off = size_t(sgid) * 256u + size_t(lane) * 8u;

const vec<XT, 4> x0 = *(const device vec<XT, 4>*)(x + x_off);
const vec<XT, 4> x1 = *(const device vec<XT, 4>*)(x + x_off + 4u);
const vec<NT, 4> w0 = *(const device vec<NT, 4>*)(norm_w + w_off);
const vec<NT, 4> w1 = *(const device vec<NT, 4>*)(norm_w + w_off + 4u);

float xf[8];
float sum_sq = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const float a = float(x0[r]);
  const float b = float(x1[r]);
  xf[r] = a;
  xf[4 + r] = b;
  sum_sq = metal::fma(a, a, sum_sq);
  sum_sq = metal::fma(b, b, sum_sq);
}
sum_sq = simd_sum(sum_sq);

threadgroup float sg_sums[32];
threadgroup float inv_buf[1];
if (lane == 0u) sg_sums[sgid] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgid == 0u) {
  float tot = lane < uint(NSG) ? sg_sums[lane] : 0.0f;
  tot = simd_sum(tot);
  if (lane == 0u) {
    const float eps = as_type<float>(uint(EPS_BITS));
    inv_buf[0] = metal::precise::rsqrt(tot / float(NORM_DIM) + eps);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = inv_buf[0];

const uint row_blk = sgid % uint(BLKS_PER_ROW);
const size_t k_local = size_t(row_blk) * 256u + size_t(lane) * 8u;
const uint smask = tnx_sign_mask8(k_local);

float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const float p0 = float(XT(XT(w0[r]) * XT(xf[r] * inv)));
  const float p1 = float(XT(XT(w1[r]) * XT(xf[4 + r] * inv)));
  v[r] = (((smask >> uint(r)) & 1u) != 0u) ? -p0 : p0;
  v[4 + r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -p1 : p1;
}

TNX_FWHT256(v, 0, lane);

*(device vec<ROT_T, 4>*)(x_rot + x_off) = vec<ROT_T, 4>(ROT_T(v[0]), ROT_T(v[1]), ROT_T(v[2]), ROT_T(v[3]));
*(device vec<ROT_T, 4>*)(x_rot + x_off + 4u) = vec<ROT_T, 4>(ROT_T(v[4]), ROT_T(v[5]), ROT_T(v[6]), ROT_T(v[7]));

#elif EPI_MODE == 10

// Superfused GDN verify tree Launch 2 (K1TR_vec + gdnNormGateRot):
// Computes tree/linear GDN recurrence across 2 adjacent heads (256 dv) per TG,
// stages y in threadgroup SMEM, and executes RMSNorm(128) * norm_w * sigmoid(z) + H=256 FWHT -> x_rot [TL, HV*128].
// Grid: (32, 32 * (HV / 2), 1), TG: (32, 32, 1).
static_assert((HV % 2) == 0 && HV >= 2 && DK == 128 && DV == 128, "HV even, DK=DV=128");
constexpr int GRP = HV / HK;
const uint lane = thread_index_in_simdgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const int blk = int(threadgroup_position_in_grid.y);
const uint h_local = sgid >> 4;
const uint hv_idx = uint(blk) * 2u + h_local;
const uint dv_base = (sgid & 15u) * 8u;
const uint hk_idx = hv_idx / uint(GRP);

float st[8][4];
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) {
  const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
  const vec<StT, 4> st_init = *(const device vec<StT, 4>*)(state_in + base);
  st[r][0] = float(st_init[0]);
  st[r][1] = float(st_init[1]);
  st[r][2] = float(st_init[2]);
  st[r][3] = float(st_init[3]);
}

vec<StT, 4> kept[LINEAR != 0 ? 1 : TL][8];
if constexpr (LINEAR != 0) (void)parents;
threadgroup T y_tg[TL][256] __attribute__((aligned(16)));

float4 kn = *(const device float4*)(pk + hk_idx * 128u + lane * 4u);
float4 qn = *(const device float4*)(pq + hk_idx * 128u + lane * 4u);
float gn = pg[hv_idx * 2u], bn = pg[hv_idx * 2u + 1u];
float4 vn0 = *(const device float4*)(pv + size_t(hv_idx) * 128u + size_t(dv_base));
float4 vn1 = *(const device float4*)(pv + size_t(hv_idx) * 128u + size_t(dv_base) + 4u);

for (int t = 0; t < TL; ++t) {
  const float4 kk = kn, qq = qn;
  const float g = gn, beta = bn;
  const float4 vt0 = vn0, vt1 = vn1;
  if (t + 1 < TL) {
    kn = *(const device float4*)(pk + (size_t(t + 1) * size_t(HK) + hk_idx) * 128u + lane * 4u);
    qn = *(const device float4*)(pq + (size_t(t + 1) * size_t(HK) + hk_idx) * 128u + lane * 4u);
    gn = pg[(size_t(t + 1) * size_t(HV) + hv_idx) * 2u];
    bn = pg[(size_t(t + 1) * size_t(HV) + hv_idx) * 2u + 1u];
    vn0 = *(const device float4*)(pv + (size_t(t + 1) * size_t(HV) + hv_idx) * 128u + size_t(dv_base));
    vn1 = *(const device float4*)(pv + (size_t(t + 1) * size_t(HV) + hv_idx) * 128u + size_t(dv_base) + 4u);
  }
  if constexpr (LINEAR == 0) {
    const int p = parents[t];
    if (t > 0 && p != t - 1) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        const vec<StT, 4> kp = kept[p][r];
        st[r][0] = float(kp[0]);
        st[r][1] = float(kp[1]);
        st[r][2] = float(kp[2]);
        st[r][3] = float(kp[3]);
      }
    }
  }
  const float vt[8] = { vt0[0], vt0[1], vt0[2], vt0[3], vt1[0], vt1[1], vt1[2], vt1[3] };
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    float kv_mem = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      st[r][i] = st[r][i] * g;
      kv_mem += st[r][i] * kk[i];
    }
    kv_mem = simd_sum(kv_mem);
    const float delta = (vt[r] - kv_mem) * beta;
    float out = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      st[r][i] = st[r][i] + kk[i] * delta;
      out += st[r][i] * qq[i];
    }
    out = simd_sum(out);
    if (lane == 0u) y_tg[t][h_local * 128u + dv_base + uint(r)] = static_cast<T>(out);
    const vec<StT, 4> st_r = vec<StT, 4>(
        static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
    if constexpr (LINEAR == 0) {
      if (parents[5 * TL + t] != 0) kept[t][r] = st_r;
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgid < uint(TL)) {
  const int m = int(sgid);
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int h = blk * 2 + int(half_sg);
  const uint d_base = sub * 8u;

  const size_t y_tg_off = size_t(half_sg) * 128u + size_t(d_base);
  const vec<T, 4> y0 = *(const threadgroup vec<T, 4>*)(y_tg[m] + y_tg_off);
  const vec<T, 4> y1 = *(const threadgroup vec<T, 4>*)(y_tg[m] + y_tg_off + 4u);
  const size_t z_off = size_t(m) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(h) * 128u + size_t(d_base);
  const vec<T, 4> z0 = *(const device vec<T, 4>*)(z_buf + z_off);
  const vec<T, 4> z1 = *(const device vec<T, 4>*)(z_buf + z_off + 4u);
  const vec<NT, 4> nw0 = *(const device vec<NT, 4>*)(norm_w + d_base);
  const vec<NT, 4> nw1 = *(const device vec<NT, 4>*)(norm_w + d_base + 4u);

  float yf[8];
  float sum_sq = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float a = float(y0[r]);
    const float b = float(y1[r]);
    yf[r] = a;
    yf[4 + r] = b;
    sum_sq = metal::fma(a, a, sum_sq);
    sum_sq = metal::fma(b, b, sum_sq);
  }
  sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
  sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
  sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
  sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

  const float eps = as_type<float>(uint(EPS_BITS));
  const float inv_rms = metal::rsqrt(sum_sq / 128.0f + eps);

  const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
  float v[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
    const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
    const float g0 = 1.0f / (1.0f + metal::exp(-float(z0[r])));
    const float g1 = 1.0f / (1.0f + metal::exp(-float(z1[r])));
    float s0, s1;
    TNX_SPLITMIX_SIGN(k_blk + size_t(r), s0);
    TNX_SPLITMIX_SIGN(k_blk + 4u + size_t(r), s1);
    v[r] = float(bfloat(n0 * g0)) * s0;
    v[4 + r] = float(bfloat(n1 * g1)) * s1;
  }

  TNX_FWHT256(v, 0, lane);

  const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
  *(device vec<ROT_T, 4>*)(x_rot + out_off) = vec<ROT_T, 4>(ROT_T(v[0]), ROT_T(v[1]), ROT_T(v[2]), ROT_T(v[3]));
  *(device vec<ROT_T, 4>*)(x_rot + out_off + 4u) = vec<ROT_T, 4>(ROT_T(v[4]), ROT_T(v[5]), ROT_T(v[6]), ROT_T(v[7]));
}

#elif EPI_MODE == 11

// Single-dispatch GDN verify/decode kernel (`gdnVerifyTreeSingleDispatch`):
// Fuses conv1d + silu + qk_norm + a/b decay/beta + tree/linear recurrence
// + per-head RMSNorm(128) * norm_w * sigmoid(z) + H=256 FWHT -> x_rot [TL, HV*128].
// Grid: (32, 32 * (HV / 2), 1), TG: (32, 32, 1) -> 1 TG (32 SGs) per H=256 block (2 value heads).
#ifndef FUSE_AB
#define FUSE_AB 0
#endif
#ifndef STATE_OUT
#define STATE_OUT 0
#endif
#ifndef OUT_I8
#define OUT_I8 0
#endif
#ifndef LAZY_COMMIT
#define LAZY_COMMIT 0
#endif
#ifndef ROW_MAP
#define ROW_MAP 0
#endif
#ifndef IN_Q8
#define IN_Q8 0
#endif
#ifndef OUT_Q8
#define OUT_Q8 0
#endif
#ifndef FORK_TREE
#define FORK_TREE 0
#endif
#ifndef PATH_PACK
#define PATH_PACK 0
#endif
#ifndef EPI11_V2
#define EPI11_V2 0
#endif
#ifndef INPLACE_STATE
#define INPLACE_STATE 0
#endif
#ifndef SOLO_LAZY
#define SOLO_LAZY 0
#endif
#ifndef SOLO_LAZY_FUSED
#define SOLO_LAZY_FUSED 0
#endif
#if SOLO_LAZY
static_assert(LAZY_COMMIT == 1 && EPI11_V2 == 1 && INPLACE_STATE == 1 && FUSE_AB == 1 && OUT_I8 == 0 && STATE_OUT == 0, "SOLO_LAZY requires LAZY_COMMIT=1, EPI11_V2=1, INPLACE_STATE=1, FUSE_AB=1, OUT_I8=0, STATE_OUT=0");
static_assert(!ROW_MAP && !FORK_TREE && !PATH_PACK && !IN_Q8 && !OUT_Q8, "SOLO_LAZY is mutually exclusive with ROW_MAP/FORK_TREE/PATH_PACK/Q8");
static_assert(N_DV_BLK == 1 || N_DV_BLK == 2 || N_DV_BLK == 4 || N_DV_BLK == 8, "SOLO_LAZY N_DV_BLK must be 1, 2, 4, or 8");
static_assert((128 % (N_DV_BLK * (TG_SG / 2))) == 0, "SOLO_LAZY 128 must be divisible by N_DV_BLK * (TG_SG / 2)");
static_assert(((128 / (N_DV_BLK * (TG_SG / 2))) % DV_SLICE) == 0, "SOLO_LAZY rows/SG must be divisible by DV_SLICE");
#endif
#if SOLO_LAZY_FUSED
static_assert(SOLO_LAZY == 1 && N_DV_BLK == 1, "SOLO_LAZY_FUSED requires SOLO_LAZY=1 and N_DV_BLK=1");
#endif
#if LAZY_COMMIT
#if SOLO_LAZY
static_assert(FUSE_AB == 1 && OUT_I8 == 0 && STATE_OUT == 0, "SOLO_LAZY requires FUSE_AB=1, OUT_I8=0, STATE_OUT=0");
#else
static_assert(LINEAR == 1 && FUSE_AB == 1 && OUT_I8 == 1 && STATE_OUT == 0, "LAZY_COMMIT requires LINEAR=1, FUSE_AB=1, OUT_I8=1, STATE_OUT=0");
#endif
static_assert(TG_SG == 32 || TG_SG == 16 || TG_SG == 8, "TG_SG must be 32, 16, or 8");
static_assert(TG_SG == 32 ? (DV_SLICE == 8) : (DV_SLICE == 2 || DV_SLICE == 4 || DV_SLICE == 8), "invalid DV_SLICE for TG_SG");
using GDN_PREV_PT = PrevPT;
using GDN_OUT_PT = OutPT;
#else
constexpr int TG_SG = 32;
using GDN_OUT_PT = float;
#endif
#if EPI11_V2
static_assert(LAZY_COMMIT == 1 && FUSE_AB == 1 && (OUT_I8 == 1 || SOLO_LAZY == 1) && STATE_OUT == 0, "EPI11_V2 requires LAZY_COMMIT=1, FUSE_AB=1, (OUT_I8=1 or SOLO_LAZY=1), STATE_OUT=0");
static_assert(!IN_Q8 && !OUT_Q8, "EPI11_V2 requires non-Q8 state");
static_assert((TG_SG == 8 || TG_SG == 16) && (DV_SLICE == 2 || DV_SLICE == 4 || DV_SLICE == 8), "EPI11_V2 requires TG_SG in {8,16} and DV_SLICE in {2,4,8}");
static_assert(sizeof(StT) == 2 && sizeof(T) == 2, "EPI11_V2 requires 16-bit StT and T");
#endif
#if INPLACE_STATE
static_assert(EPI11_V2 == 1 && LAZY_COMMIT == 1 && !IN_Q8 && !OUT_Q8, "INPLACE_STATE requires EPI11_V2=1, LAZY_COMMIT=1, non-Q8");
#endif
#if ROW_MAP
static_assert(LAZY_COMMIT == 1, "ROW_MAP requires LAZY_COMMIT=1");
#endif
#if IN_Q8 || OUT_Q8
static_assert(LAZY_COMMIT == 1 && OUT_Q8 == 1, "EPI_MODE 11 Q8 state requires LAZY_COMMIT=1 and OUT_Q8=1");
#endif
#if FORK_TREE
static_assert(LAZY_COMMIT == 1 && TL <= 4, "FORK_TREE in EPI_MODE 11 requires LAZY_COMMIT=1 and TL<=4");
#if !IN_Q8 && !OUT_Q8
using StRootT = StT;
#else
using StRootT = float;
#endif
#endif
#if PATH_PACK
static_assert(LAZY_COMMIT == 1, "PATH_PACK in EPI_MODE 11 requires LAZY_COMMIT=1");
#endif
static_assert((HV % 2) == 0 && HV >= 2 && DK == 128 && DV == 128, "HV even, DK=DV=128");
static_assert((HV % HK) == 0, "HV must be divisible by HK");
static_assert((HV / HK) == 1 || ((HV / HK) % 2) == 0, "GRP must be 1 or even");
static_assert(TL >= 1 && TL <= 16, "TL must be 1..16");
constexpr int GRP = HV / HK;
constexpr int KH_BLK = (GRP == 1) ? 2 : 1;
constexpr int JOBS_PER_T = (GRP == 1) ? 6 : 4;
const uint lane = thread_index_in_simdgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const int blk = int(threadgroup_position_in_grid.y);
#if SOLO_LAZY
const uint dv_blk = threadgroup_position_in_grid.z;
const uint b_idx = 0u;
#else
const uint b_idx = threadgroup_position_in_grid.z;
#endif
#if INPLACE_STATE
#if SOLO_LAZY
if (dv_blk == 0u && blk == 0 && sgid == 0u && lane == 0u) {
  state_sync[0] = state_dep[0] + 1u;
}
#else
if (b_idx == 0u && blk == 0 && sgid == 0u && lane == 0u) {
  state_sync[0] = state_dep[0] + 1u;
}
#endif
#endif
#if ROW_MAP
const uint s_row = uint(row_map[b_idx]);
#if IN_Q8 || OUT_Q8 || INPLACE_STATE
if (s_row >= uint(prev_pk_shape[0])) return;
#endif
#else
const uint s_row = b_idx;
#endif
const uint hv0 = uint(blk) * 2u;
const uint hv1 = hv0 + 1u;
const uint h_local = (TG_SG == 8) ? (sgid >> 2) : ((TG_SG == 16) ? (sgid >> 3) : (sgid >> 4));
const uint hv_idx = hv0 + h_local;
#if SOLO_LAZY
constexpr uint DV_PER_TG = 128u / uint(N_DV_BLK);
constexpr uint DV_PER_SG = DV_PER_TG / uint(TG_SG / 2);
const uint dv_base = dv_blk * DV_PER_TG + (sgid & uint(TG_SG / 2 - 1)) * DV_PER_SG;
#else
const uint dv_base = (TG_SG == 8) ? ((sgid & 3u) * 32u) : ((TG_SG == 16) ? ((sgid & 7u) * 16u) : ((sgid & 15u) * 8u));
#endif

const device T* qkv_b = qkv + size_t(b_idx) * size_t(TL) * size_t(QS);
#if FUSE_AB
const device T* x_in_b = x_in + size_t(b_idx) * size_t(TL) * size_t(K);
#else
const device T* a_in_b = a_in + size_t(b_idx) * size_t(TL) * size_t(ABS);
const device T* b_in_b = b_in + size_t(b_idx) * size_t(TL) * size_t(ABS);
#endif
#if LAZY_COMMIT
#if FORK_TREE
const int raw_lane_mode = lane_modes[b_idx];
const int lane_mode = (raw_lane_mode == 1 || raw_lane_mode == 2) ? raw_lane_mode : 0;
#endif
const int prev_tl = int(prev_pk_shape[1]);
#if SOLO_LAZY
const int prev_L = clamp(prev_path[0], 0, min(prev_tl, 16));
const device T* prev_conv_slot = prev_conv_in + size_t(s_row) * size_t(3 + prev_tl) * size_t(C);
#elif PATH_PACK
const int prev_pack = prev_path_lens[s_row];
const int prev_L = clamp(int(uint(prev_pack) & 7u), 0, min(prev_tl, 4));
const device T* prev_conv_slot = prev_conv_in + size_t(s_row) * size_t(3 + prev_tl) * size_t(C);
#else
const int prev_L = clamp(prev_path_lens[s_row], 0, prev_tl);
const device T* conv_state_b = prev_conv_in + (size_t(s_row) * size_t(3 + prev_tl) + size_t(prev_L)) * size_t(C);
#endif
const device GDN_PREV_PT* prev_pk_b = prev_pk + size_t(s_row) * size_t(prev_tl) * size_t(HK * 128);
const device GDN_PREV_PT* prev_pv_b = prev_pv + size_t(s_row) * size_t(prev_tl) * size_t(HV * 128);
const device float* prev_pg_b = prev_pg + size_t(s_row) * size_t(prev_tl) * size_t(HV * 2);
#if OUT_Q8
device int8_t* committed_q_b = committed_q + size_t(s_row) * size_t(HV) * 128u * 128u;
device half* committed_s_b = committed_s + size_t(s_row) * size_t(HV) * 128u * 4u;
#elif INPLACE_STATE
device StT* committed_state_b = (device StT*)(state_in + size_t(s_row) * size_t(HV) * 128u * 128u);
#else
device StT* committed_state_b = committed_state + size_t(s_row) * size_t(HV) * 128u * 128u;
#endif
#else
const device T* conv_state_b = conv_state + size_t(s_row) * size_t(3) * size_t(C);
#endif
#if IN_Q8
const device int8_t* state_in_q_b = state_in_q + size_t(s_row) * size_t(HV) * 128u * 128u;
const device half* state_in_s_b = state_in_s + size_t(s_row) * size_t(HV) * 128u * 4u;
#else
const device StT* state_in_b = state_in + size_t(s_row) * size_t(HV) * 128u * 128u;
#endif
#if !SOLO_LAZY || SOLO_LAZY_FUSED
#if LAZY_COMMIT
const device T* z_buf_b = qkv_b;
#else
const device T* z_buf_b = z_buf + size_t(b_idx) * size_t(TL) * size_t(Z_STRIDE);
#endif
#if OUT_I8 == 0
device ROT_T* x_rot_b = x_rot + size_t(b_idx) * size_t(TL) * size_t(HV * 128);
#endif
#endif
#if STATE_OUT != 1
#if SOLO_LAZY
device GDN_OUT_PT* pk_b = pk;
device GDN_OUT_PT* pv_b = pv;
device float* pg_b = pg;
device T* conv_in_b = conv_in;
#else
device GDN_OUT_PT* pk_b = pk + size_t(s_row) * size_t(TL) * size_t(HK * 128);
device GDN_OUT_PT* pv_b = pv + size_t(s_row) * size_t(TL) * size_t(HV * 128);
device float* pg_b = pg + size_t(s_row) * size_t(TL) * size_t(HV * 2);
device T* conv_in_b = conv_in + size_t(s_row) * size_t(3 + TL) * size_t(C);
#endif
#endif
#if STATE_OUT != 0
device T* conv_out_b = conv_out + size_t(b_idx) * size_t(3) * size_t(C);
device StT* state_out_b = state_out + size_t(b_idx) * size_t(HV) * 128u * 128u;
#endif
#if STATE_OUT == 3
device StT* state_root_b = state_root + size_t(b_idx) * size_t(HV) * 128u * 128u;
#endif

threadgroup T q_smem[TL][KH_BLK * 128] __attribute__((aligned(16)));
threadgroup T k_smem[TL][KH_BLK * 128] __attribute__((aligned(16)));
threadgroup T v_smem[TL][256] __attribute__((aligned(16)));
threadgroup float g_smem[TL][2];
threadgroup float b_smem[TL][2];
#if EPI11_V2
#if SOLO_LAZY
constexpr int PREV_STAGE_MAX = (KH_BLK == 1) ? 8 : 4;
#else
constexpr int PREV_STAGE_MAX = (PATH_PACK != 0) ? 4 : ((KH_BLK == 1) ? 6 : 4);
#endif
threadgroup GDN_PREV_PT prev_k_smem[PREV_STAGE_MAX][KH_BLK * 128] __attribute__((aligned(16)));
threadgroup float prev_g_smem[PREV_STAGE_MAX][2];
threadgroup float prev_b_smem[PREV_STAGE_MAX][2];
#endif
#if FUSE_AB
#if EPI11_V2 && (!SOLO_LAZY || SOLO_LAZY_FUSED)
constexpr int N_K_SG = (TL <= 6) ? 8 : ((TL <= 8) ? 4 : 2);
constexpr int RED_AB_N = (TL <= 6) ? (TL * 8) : 32;
threadgroup float red_ab[RED_AB_N][4];
if constexpr ((TG_SG == 8 || TG_SG == 16) && TL <= 6) {
  if (sgid < 8u) {
  // Pair-lane contiguous-k w_ab scan (Wave 21B EPI11_V2):
  //   j = lane >> 1 (0..15) scans 16 strictly contiguous k rows per load instruction;
  //   is_b = lane & 1 (0=a, 1=b) pairs wa and wb on the SAME 128B cache line!
  //   Halves L1 cache-line requests/insn (16 contiguous lines vs 32 scattered @ 1024B stride),
  //   halves accumulator regs (2*TL vs 4*TL -> keeps W=5/6 fused!), and halves reduction shuffles.
  float acc0[TL], acc1[TL];
#pragma clang loop unroll(full)
  for (int t = 0; t < TL; ++t) {
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
  }
  const uint j = lane >> 1;
  const uint is_b = lane & 1u;
  const size_t w_str = size_t(2 * HV);
  const size_t w_col_off = size_t(is_b * uint(HV) + hv0);
  if constexpr ((K % 256) == 0) {
    for (uint kb = sgid * 256u; kb < uint(K); kb += 8u * 256u) {
      for (uint r4 = 0u; r4 < 256u; r4 += 64u) {
        vec<T, 2> w2[4];
#pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 4u; ++ri) {
          const size_t wr = size_t(kb + r4 + ri * 16u + j) * w_str + w_col_off;
          w2[ri] = *(const device vec<T, 2>*)(w_ab + wr);
        }
#pragma clang loop unroll(full)
        for (int t = 0; t < TL; ++t) {
          const device T* xr = x_in_b + size_t(t) * size_t(K) + size_t(kb + r4 + j);
#pragma clang loop unroll(full)
          for (uint ri = 0u; ri < 4u; ++ri) {
            const float xv = float(xr[ri * 16u]);
            acc0[t] = metal::fma(xv, float(w2[ri][0]), acc0[t]);
            acc1[t] = metal::fma(xv, float(w2[ri][1]), acc1[t]);
          }
        }
      }
    }
  } else {
    for (uint kb = sgid * 256u; kb < uint(K); kb += 8u * 256u) {
      for (uint r4 = 0u; r4 < 256u; r4 += 64u) {
        vec<T, 2> w2[4];
#pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 4u; ++ri) {
          const uint kr = kb + r4 + ri * 16u + j;
          w2[ri] = (kr < uint(K))
              ? *(const device vec<T, 2>*)(w_ab + size_t(kr) * w_str + w_col_off)
              : vec<T, 2>(T(0), T(0));
        }
#pragma clang loop unroll(full)
        for (int t = 0; t < TL; ++t) {
          const device T* xr = x_in_b + size_t(t) * size_t(K);
#pragma clang loop unroll(full)
          for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = kb + r4 + ri * 16u + j;
            const float xv = (kr < uint(K)) ? float(xr[kr]) : 0.0f;
            acc0[t] = metal::fma(xv, float(w2[ri][0]), acc0[t]);
            acc1[t] = metal::fma(xv, float(w2[ri][1]), acc1[t]);
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (int t = 0; t < TL; ++t) {
    float s0 = acc0[t];
    float s1 = acc1[t];
    s0 += simd_shuffle_xor(s0, ushort(2));
    s1 += simd_shuffle_xor(s1, ushort(2));
    s0 += simd_shuffle_xor(s0, ushort(4));
    s1 += simd_shuffle_xor(s1, ushort(4));
    s0 += simd_shuffle_xor(s0, ushort(8));
    s1 += simd_shuffle_xor(s1, ushort(8));
    s0 += simd_shuffle_xor(s0, ushort(16));
    s1 += simd_shuffle_xor(s1, ushort(16));
    const uint vsg = uint(t) * 8u + sgid;
    if (lane == 0u) {
      red_ab[vsg][0] = s0;
      red_ab[vsg][2] = s1;
    } else if (lane == 1u) {
      red_ab[vsg][1] = s0;
      red_ab[vsg][3] = s1;
    }
  }
  }
} else
#else
#if !EPI11_V2
// Unified canonical 8-SG x 32-lane x 8 a/b K-reduction order across all TL (0-ULP vs EPI_MODE 5 & 6).
constexpr int N_K_SG = 8;
threadgroup float red_ab[TL * 8][4];
#else
threadgroup float red_ab[32][4];
constexpr int N_K_SG = (TL <= 4) ? 8 : ((TL <= 8) ? 4 : 2);
#endif
if constexpr ((TG_SG == 8 || TG_SG == 16) && TL <= 4 && (K % 8) == 0) {
  if (sgid < 8u) {
  // All 8 SGs active (k_sg == sgid): reuse w_ab across t = 0..TL-1 while preserving exact per-t FMA order (0-ULP).
  float acc_a0[TL], acc_b0[TL], acc_a1[TL], acc_b1[TL];
#pragma clang loop unroll(full)
  for (int t = 0; t < TL; ++t) {
    acc_a0[t] = 0.0f;
    acc_b0[t] = 0.0f;
    acc_a1[t] = 0.0f;
    acc_b1[t] = 0.0f;
  }
  const size_t w_str = size_t(2 * HV);
  for (uint k = (sgid * 32u + lane) * 8u; k < uint(K); k += 8u * 256u) {
    vec<T, 2> wa_v[8], wb_v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t wr = size_t(k + uint(r)) * w_str;
      wa_v[r] = *(const device vec<T, 2>*)(w_ab + wr + size_t(hv0));
      wb_v[r] = *(const device vec<T, 2>*)(w_ab + wr + size_t(HV) + size_t(hv0));
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < TL; ++t) {
      const uint4 xu = *(const device uint4*)(x_in_b + size_t(t) * size_t(K) + k);
      const vec<T, 4> x0 = as_type<vec<T, 4>>(xu.xy);
      const vec<T, 4> x1 = as_type<vec<T, 4>>(xu.zw);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float xv0 = float(x0[r]);
        acc_a0[t] = metal::fma(xv0, float(wa_v[r][0]), acc_a0[t]);
        acc_a1[t] = metal::fma(xv0, float(wa_v[r][1]), acc_a1[t]);
        acc_b0[t] = metal::fma(xv0, float(wb_v[r][0]), acc_b0[t]);
        acc_b1[t] = metal::fma(xv0, float(wb_v[r][1]), acc_b1[t]);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float xv1 = float(x1[r]);
        acc_a0[t] = metal::fma(xv1, float(wa_v[4 + r][0]), acc_a0[t]);
        acc_a1[t] = metal::fma(xv1, float(wa_v[4 + r][1]), acc_a1[t]);
        acc_b0[t] = metal::fma(xv1, float(wb_v[4 + r][0]), acc_b0[t]);
        acc_b1[t] = metal::fma(xv1, float(wb_v[4 + r][1]), acc_b1[t]);
      }
    }
  }
#pragma clang loop unroll(full)
  for (int t = 0; t < TL; ++t) {
    const float sa0 = simd_sum(acc_a0[t]);
    const float sb0 = simd_sum(acc_b0[t]);
    const float sa1 = simd_sum(acc_a1[t]);
    const float sb1 = simd_sum(acc_b1[t]);
    if (lane == 0u) {
      const uint vsg = uint(t) * 8u + sgid;
      red_ab[vsg][0] = sa0;
      red_ab[vsg][1] = sb0;
      red_ab[vsg][2] = sa1;
      red_ab[vsg][3] = sb1;
    }
  }
  }
} else
#endif
{
  for (uint vsg = sgid; vsg < uint(TL * N_K_SG); vsg += uint(TG_SG)) {
    const uint sg_t = vsg / uint(N_K_SG);
    const uint k_sg = vsg % uint(N_K_SG);
    float acc_a0 = 0.0f, acc_b0 = 0.0f, acc_a1 = 0.0f, acc_b1 = 0.0f;
    const device T* xr = x_in_b + size_t(sg_t) * size_t(K);
    const size_t w_str = size_t(2 * HV);
    if constexpr ((K % 8) == 0) {
      for (uint k = (k_sg * 32u + lane) * 8u; k < uint(K); k += uint(N_K_SG) * 256u) {
        const uint4 xu = *(const device uint4*)(xr + k);
        const vec<T, 4> x0 = as_type<vec<T, 4>>(xu.xy);
        const vec<T, 4> x1 = as_type<vec<T, 4>>(xu.zw);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float xv0 = float(x0[r]);
          const size_t wr0 = size_t(k + uint(r)) * w_str;
          const vec<T, 2> wa = *(const device vec<T, 2>*)(w_ab + wr0 + size_t(hv0));
          const vec<T, 2> wb = *(const device vec<T, 2>*)(w_ab + wr0 + size_t(HV) + size_t(hv0));
          acc_a0 = metal::fma(xv0, float(wa[0]), acc_a0);
          acc_a1 = metal::fma(xv0, float(wa[1]), acc_a1);
          acc_b0 = metal::fma(xv0, float(wb[0]), acc_b0);
          acc_b1 = metal::fma(xv0, float(wb[1]), acc_b1);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float xv1 = float(x1[r]);
          const size_t wr1 = size_t(k + 4u + uint(r)) * w_str;
          const vec<T, 2> wa = *(const device vec<T, 2>*)(w_ab + wr1 + size_t(hv0));
          const vec<T, 2> wb = *(const device vec<T, 2>*)(w_ab + wr1 + size_t(HV) + size_t(hv0));
          acc_a0 = metal::fma(xv1, float(wa[0]), acc_a0);
          acc_a1 = metal::fma(xv1, float(wa[1]), acc_a1);
          acc_b0 = metal::fma(xv1, float(wb[0]), acc_b0);
          acc_b1 = metal::fma(xv1, float(wb[1]), acc_b1);
        }
      }
    } else {
      for (uint k = k_sg * 32u + lane; k < uint(K); k += uint(N_K_SG) * 32u) {
        const float xv = float(xr[k]);
        const size_t wr = size_t(k) * w_str;
        const vec<T, 2> wa = *(const device vec<T, 2>*)(w_ab + wr + size_t(hv0));
        const vec<T, 2> wb = *(const device vec<T, 2>*)(w_ab + wr + size_t(HV) + size_t(hv0));
        acc_a0 = metal::fma(xv, float(wa[0]), acc_a0);
        acc_a1 = metal::fma(xv, float(wa[1]), acc_a1);
        acc_b0 = metal::fma(xv, float(wb[0]), acc_b0);
        acc_b1 = metal::fma(xv, float(wb[1]), acc_b1);
      }
    }
    const float sa0 = simd_sum(acc_a0);
    const float sb0 = simd_sum(acc_b0);
    const float sa1 = simd_sum(acc_a1);
    const float sb1 = simd_sum(acc_b1);
    if (lane == 0u) {
      red_ab[vsg][0] = sa0;
      red_ab[vsg][1] = sb0;
      red_ab[vsg][2] = sa1;
      red_ab[vsg][3] = sb1;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#if SOLO_LAZY
static_assert(
    sizeof(q_smem) + sizeof(k_smem) + sizeof(v_smem) + sizeof(g_smem) + sizeof(b_smem) +
    sizeof(prev_k_smem) + sizeof(prev_g_smem) + sizeof(prev_b_smem) + sizeof(red_ab) <= 32768u,
    "SOLO_LAZY SMEM must fit in 32 KB");
#endif
#endif

for (int job = int(sgid); job < TL * JOBS_PER_T; job += TG_SG) {
  const int t = job / JOBS_PER_T;
  const int jc = job % JOBS_PER_T;
  int comp;
  uint h_head;
  uint slot;
  bool write_hk = false;
  if constexpr (GRP == 1) {
    comp = jc >> 1;
    slot = uint(jc & 1);
    h_head = hv0 + slot;
    write_hk = true;
  } else {
    comp = (jc < 2) ? jc : 2;
    slot = (jc < 2) ? 0u : uint(jc - 2);
    h_head = (jc < 2) ? (hv0 / uint(GRP)) : (hv0 + slot);
    write_hk = (jc < 2) && ((uint(blk) % uint(GRP / 2)) == 0u);
  }
  const uint cb = (comp == 0) ? (h_head * 128u) : ((comp == 1) ? (uint(HK * 128) + h_head * 128u) : (uint(2 * HK * 128) + h_head * 128u));
  const uint ch_base = cb + lane * 4u;
  vec<T, 4> tap_v[4];
#if FORK_TREE
  const bool is_fork_child = (t == 2 && lane_mode == 2) || (t == 3 && lane_mode != 0);
#endif
#pragma clang loop unroll(full)
  for (int tap = 0; tap < 4; ++tap) {
#if SOLO_LAZY
    const int w = (LINEAR != 0) ? (t + tap) : parents[TL + t * 4 + tap];
#elif FORK_TREE
    const int w = (is_fork_child && tap < 3) ? (1 + tap) : (t + tap);
#elif LAZY_COMMIT
    const int w = t + tap;
#else
    const int w = (LINEAR != 0) ? (t + tap) : parents[TL + t * 4 + tap];
#endif
#if SOLO_LAZY
    tap_v[tap] = (w < 3)
        ? *(const device vec<T, 4>*)(prev_conv_slot + size_t(TNX_SOLO_PREV_CONV_ROW(max(w, 0), prev_L, prev_path, prev_tl)) * size_t(C) + ch_base)
        : *(const device vec<T, 4>*)(qkv_b + size_t(min(w - 3, TL - 1)) * size_t(QS) + ch_base);
#elif PATH_PACK
    tap_v[tap] = (w < 3)
        ? *(const device vec<T, 4>*)(prev_conv_slot + size_t(TNX_PREV_CONV_ROW(w, prev_L, prev_pack, prev_tl)) * size_t(C) + ch_base)
        : *(const device vec<T, 4>*)(qkv_b + size_t(w - 3) * size_t(QS) + ch_base);
#else
    tap_v[tap] = (w < 3)
        ? *(const device vec<T, 4>*)(conv_state_b + size_t(w) * size_t(C) + ch_base)
        : *(const device vec<T, 4>*)(qkv_b + size_t(w - 3) * size_t(QS) + ch_base);
#endif
  }
  const vec<T, 4> cur_qkv = *(const device vec<T, 4>*)(qkv_b + size_t(t) * size_t(QS) + ch_base);
#if STATE_OUT != 0
  if (t == 0 && (comp == 2 || write_hk)) {
    for (int r = 0; r < 3; ++r) {
      const int sr = r + TL;
      *(device vec<T, 4>*)(conv_out_b + size_t(r) * size_t(C) + ch_base) = (sr < 3)
          ? *(const device vec<T, 4>*)(conv_state_b + size_t(sr) * size_t(C) + ch_base)
          : *(const device vec<T, 4>*)(qkv_b + size_t(sr - 3) * size_t(QS) + ch_base);
    }
  }
#endif
#if STATE_OUT != 1
#if SOLO_LAZY
  if (dv_blk == 0u && (comp == 2 || write_hk)) {
#else
  if (comp == 2 || write_hk) {
#endif
    *(device vec<T, 4>*)(conv_in_b + size_t(3 + t) * size_t(C) + ch_base) = cur_qkv;
    for (int r = t; r < 3; r += TL) {
#if SOLO_LAZY
      const int cr = TNX_SOLO_PREV_CONV_ROW(r, prev_L, prev_path, prev_tl);
      *(device vec<T, 4>*)(conv_in_b + size_t(r) * size_t(C) + ch_base) =
          *(const device vec<T, 4>*)(prev_conv_slot + size_t(cr) * size_t(C) + ch_base);
#elif PATH_PACK
      const int cr = TNX_PREV_CONV_ROW(r, prev_L, prev_pack, prev_tl);
      *(device vec<T, 4>*)(conv_in_b + size_t(r) * size_t(C) + ch_base) =
          *(const device vec<T, 4>*)(prev_conv_slot + size_t(cr) * size_t(C) + ch_base);
#else
      *(device vec<T, 4>*)(conv_in_b + size_t(r) * size_t(C) + ch_base) =
          *(const device vec<T, 4>*)(conv_state_b + size_t(r) * size_t(C) + ch_base);
#endif
    }
  }
#endif
  T act[4];
  float sumsq = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const vec<T, 4> cw = *(const device vec<T, 4>*)(conv_w + (ch_base + uint(i)) * 4u);
    float acc = 0.0f;
#pragma clang loop unroll(full)
    for (int tap = 0; tap < 4; ++tap) {
      acc += float(tap_v[tap][i]) * float(cw[tap]);
    }
    const T conv = T(acc);
    const T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
    const T sig = (conv < T(0)) ? sy : (T(1) - sy);
    act[i] = conv * sig;
    const float v = float(act[i]);
    sumsq += v * v;
  }
  if (comp < 2) {
    sumsq = simd_sum(sumsq);
    const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f);
    const T scale = (comp == 0) ? q_scale : k_scale;
    const vec<T, 4> qkv_v = vec<T, 4>(
        scale * T(1) * T(float(act[0]) * inv),
        scale * T(1) * T(float(act[1]) * inv),
        scale * T(1) * T(float(act[2]) * inv),
        scale * T(1) * T(float(act[3]) * inv));
    threadgroup T* sm = ((comp == 0) ? q_smem[t] : k_smem[t]) + size_t(slot) * 128u;
    *(threadgroup vec<T, 4>*)(sm + lane * 4u) = qkv_v;
#if STATE_OUT != 1
#if SOLO_LAZY
    if (dv_blk == 0u && comp == 1 && write_hk) {
#else
    if (comp == 1 && write_hk) {
#endif
      *(device vec<GDN_OUT_PT, 4>*)(pk_b + (size_t(t) * size_t(HK) + h_head) * 128u + lane * 4u) =
          vec<GDN_OUT_PT, 4>(GDN_OUT_PT(qkv_v[0]), GDN_OUT_PT(qkv_v[1]), GDN_OUT_PT(qkv_v[2]), GDN_OUT_PT(qkv_v[3]));
    }
#endif
  } else {
    threadgroup T* vm = v_smem[t] + size_t(slot) * 128u;
    *(threadgroup vec<T, 4>*)(vm + lane * 4u) = vec<T, 4>(act[0], act[1], act[2], act[3]);
#if STATE_OUT != 1
#if SOLO_LAZY
    if (dv_blk == 0u) {
      *(device vec<GDN_OUT_PT, 4>*)(pv_b + (size_t(t) * size_t(HV) + h_head) * 128u + lane * 4u) =
          vec<GDN_OUT_PT, 4>(GDN_OUT_PT(act[0]), GDN_OUT_PT(act[1]), GDN_OUT_PT(act[2]), GDN_OUT_PT(act[3]));
    }
#else
    *(device vec<GDN_OUT_PT, 4>*)(pv_b + (size_t(t) * size_t(HV) + h_head) * 128u + lane * 4u) =
        vec<GDN_OUT_PT, 4>(GDN_OUT_PT(act[0]), GDN_OUT_PT(act[1]), GDN_OUT_PT(act[2]), GDN_OUT_PT(act[3]));
#endif
#endif
  }
}

if (lane == 0u) {
  for (uint ab_idx = sgid; ab_idx < uint(2 * TL); ab_idx += uint(TG_SG)) {
    const int t_ab = int(ab_idx >> 1);
    const uint h_loc = ab_idx & 1u;
    const uint h_ab = hv0 + h_loc;
#if FUSE_AB
    float tot_a = 0.0f, tot_b = 0.0f;
    for (int ks = 0; ks < N_K_SG; ++ks) {
      tot_a += red_ab[t_ab * N_K_SG + ks][h_loc * 2u];
      tot_b += red_ab[t_ab * N_K_SG + ks][h_loc * 2u + 1u];
    }
    const T av = T(tot_a);
    const T bv = T(tot_b);
#else
    const T av = a_in_b[size_t(t_ab) * size_t(ABS) + size_t(AOFF) + h_ab];
    const T bv = b_in_b[size_t(t_ab) * size_t(ABS) + size_t(BOFF) + h_ab];
#endif
    const float ea = metal::precise::exp(float(A_log[h_ab]));
    const T by = T(1) / (T(1) + metal::exp(metal::abs(bv)));
    const T bsig = (bv < T(0)) ? by : (T(1) - by);
    const GT apd = GT(float(av) + float(dt_bias[h_ab]));
    float sp;
    if (float(apd) > 20.0f) {
      sp = float(apd);
    } else {
      const float ex = metal::precise::exp(float(apd));
      const float xp1 = 1.0f + ex;
      if (xp1 == 1.0f) {
        sp = ex;
      } else {
        sp = ex * (metal::log(xp1) / (xp1 - 1.0f));
      }
    }
    const float gf = float(GT(metal::precise::exp(-(ea * sp))));
    const float bf = float(bsig);
    g_smem[t_ab][h_loc] = gf;
    b_smem[t_ab][h_loc] = bf;
#if STATE_OUT != 1
#if SOLO_LAZY
    if (dv_blk == 0u) {
      pg_b[(size_t(t_ab) * size_t(HV) + h_ab) * 2u] = gf;
      pg_b[(size_t(t_ab) * size_t(HV) + h_ab) * 2u + 1u] = bf;
    }
#else
    pg_b[(size_t(t_ab) * size_t(HV) + h_ab) * 2u] = gf;
    pg_b[(size_t(t_ab) * size_t(HV) + h_ab) * 2u + 1u] = bf;
#endif
#endif
  }
}

#if !LAZY_COMMIT
if constexpr (LINEAR == 0 && sizeof(StT) == 4 && STATE_OUT == 0) {
  constexpr int RC = (TL <= 4) ? 2 : 1;
  const vec<StT, 4> st_r0 = *(const device vec<StT, 4>*)(state_in_b + (size_t(hv_idx) * 128u + size_t(dv_base)) * 128u + size_t(lane) * 4u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kh_slot = (GRP == 1) ? h_local : 0u;
  for (int rb = 0; rb < 8; rb += RC) {
    float st_c[RC][4];
    float kept_c[TL][RC][4];
#pragma clang loop unroll(full)
    for (int rr = 0; rr < RC; ++rr) {
      const int r = rb + rr;
      const vec<StT, 4> st_init = (rb == 0 && rr == 0)
          ? st_r0
          : *(const device vec<StT, 4>*)(state_in_b + (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u);
      st_c[rr][0] = float(st_init[0]);
      st_c[rr][1] = float(st_init[1]);
      st_c[rr][2] = float(st_init[2]);
      st_c[rr][3] = float(st_init[3]);
    }
    for (int t = 0; t < TL; ++t) {
      const vec<T, 4> kt = *(const threadgroup vec<T, 4>*)(k_smem[t] + kh_slot * 128u + lane * 4u);
      const vec<T, 4> qt = *(const threadgroup vec<T, 4>*)(q_smem[t] + kh_slot * 128u + lane * 4u);
      const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
      const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
      const float g = g_smem[t][h_local];
      const float beta = b_smem[t][h_local];
      const int p = parents[t];
      if (t > 0 && p != t - 1) {
#pragma clang loop unroll(full)
        for (int rr = 0; rr < RC; ++rr) {
          st_c[rr][0] = kept_c[p][rr][0];
          st_c[rr][1] = kept_c[p][rr][1];
          st_c[rr][2] = kept_c[p][rr][2];
          st_c[rr][3] = kept_c[p][rr][3];
        }
      }
#pragma clang loop unroll(full)
      for (int rr = 0; rr < RC; ++rr) {
        const int r = rb + rr;
        const float vt_r = float(v_smem[t][h_local * 128u + dv_base + uint(r)]);
        float kv_mem = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st_c[rr][i] = st_c[rr][i] * g;
          kv_mem += st_c[rr][i] * kk[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (vt_r - kv_mem) * beta;
        float out = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st_c[rr][i] = st_c[rr][i] + kk[i] * delta;
          out += st_c[rr][i] * qq[i];
        }
        out = simd_sum(out);
        if (lane == 0u) v_smem[t][h_local * 128u + dv_base + uint(r)] = static_cast<T>(out);
        if (parents[5 * TL + t] != 0) {
          kept_c[t][rr][0] = st_c[rr][0];
          kept_c[t][rr][1] = st_c[rr][1];
          kept_c[t][rr][2] = st_c[rr][2];
          kept_c[t][rr][3] = st_c[rr][3];
        }
      }
    }
  }
} else {
#endif
#if LAZY_COMMIT
if constexpr (TG_SG == 8 || TG_SG == 16) {
#if EPI11_V2
  // Wave 21B EPI11_V2 high-bandwidth BF16/F16 SSM path:
  //   1) Stage prev_pk & prev_pg ONCE into SMEM before the pre-recurrence barrier (0 extra barriers,
  //      eliminates 7/8 redundant device re-reads across sl = 0..N_DV_SLICES-1).
  //   2) Half-SIMD 16-lane uint4 (16B = 8 StT) coalesced state loads/stores (512B contiguous across
  //      all 32 lanes per load/store; 2x fewer LD/ST insns) + 4-stage deterministic half-SIMD xor-sum
  //      (2.5x fewer shuffle ops) + split Pass 1 (kk) / Pass 2 (qq) saving 8 live FP32 regs/thread.
  const uint sub_half = lane >> 4;
  const uint sub_lane = lane & 15u;
  constexpr int DV_H = DV_SLICE / 2;
#if SOLO_LAZY
  constexpr int N_DV_SLICES = int(DV_PER_SG) / DV_SLICE;
#else
  constexpr int N_DV_SLICES = (TG_SG == 16 ? 16 : 32) / DV_SLICE;
#endif

  const int prev_stage_n = min(prev_L, PREV_STAGE_MAX);
  if (prev_stage_n > 0) {
    for (int job = int(sgid); job < prev_stage_n * KH_BLK; job += TG_SG) {
      const int pt = job / KH_BLK;
      const uint kh_s = uint(job % KH_BLK);
      const uint hk_s = (GRP == 1) ? (hv0 + kh_s) : (hv0 / uint(GRP));
#if SOLO_LAZY
      const int pnode = clamp(prev_path[1 + pt], 0, prev_tl - 1);
#elif PATH_PACK
      const int pnode = min(int((uint(prev_pack) >> (4u + 2u * uint(pt))) & 3u), prev_tl - 1);
#else
      const int pnode = pt;
#endif
      const vec<GDN_PREV_PT, 4> pk4 = *(const device vec<GDN_PREV_PT, 4>*)(
          prev_pk_b + (size_t(pnode) * size_t(HK) + size_t(hk_s)) * 128u + size_t(lane) * 4u);
      *(threadgroup vec<GDN_PREV_PT, 4>*)(prev_k_smem[pt] + size_t(kh_s) * 128u + size_t(lane) * 4u) = pk4;
    }
    if (lane == 0u) {
      for (int idx = int(sgid); idx < prev_stage_n * 2; idx += TG_SG) {
        const int pt = idx >> 1;
        const uint h_loc = uint(idx & 1);
        const uint h_g = hv0 + h_loc;
#if SOLO_LAZY
        const int pnode = clamp(prev_path[1 + pt], 0, prev_tl - 1);
#elif PATH_PACK
        const int pnode = min(int((uint(prev_pack) >> (4u + 2u * uint(pt))) & 3u), prev_tl - 1);
#else
        const int pnode = pt;
#endif
        prev_g_smem[pt][h_loc] = prev_pg_b[(size_t(pnode) * size_t(HV) + size_t(h_g)) * 2u];
        prev_b_smem[pt][h_loc] = prev_pg_b[(size_t(pnode) * size_t(HV) + size_t(h_g)) * 2u + 1u];
      }
    }
  }

  uint4 pf_st[DV_H];
#pragma clang loop unroll(full)
  for (int r = 0; r < DV_H; ++r) {
    const uint dv_r = dv_base + uint(r * 2) + sub_half;
    const size_t base = (size_t(hv_idx) * 128u + size_t(dv_r)) * 128u + size_t(sub_lane) * 8u;
    pf_st[r] = *(const device uint4*)(state_in_b + base);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint kh_slot = (GRP == 1) ? h_local : 0u;
  const uint hk_idx = hv_idx / uint(GRP);
#if SOLO_LAZY
  if constexpr (LINEAR != 0) (void)parents;
#endif

  for (int sl = 0; sl < N_DV_SLICES; ++sl) {
    const uint sl_dv_base = dv_base + uint(sl * DV_SLICE);
    float st[DV_H][8];
#if FORK_TREE
    uint4 st_root[DV_H];
#endif
#if SOLO_LAZY
    uint4 kept[(LINEAR == 0) ? TL : 1][DV_H];
#endif
#pragma clang loop unroll(full)
    for (int r = 0; r < DV_H; ++r) {
      const vec<StT, 4> s0 = as_type<vec<StT, 4>>(pf_st[r].xy);
      const vec<StT, 4> s1 = as_type<vec<StT, 4>>(pf_st[r].zw);
      st[r][0] = float(s0[0]);
      st[r][1] = float(s0[1]);
      st[r][2] = float(s0[2]);
      st[r][3] = float(s0[3]);
      st[r][4] = float(s1[0]);
      st[r][5] = float(s1[1]);
      st[r][6] = float(s1[2]);
      st[r][7] = float(s1[3]);
    }

    for (int pt = 0; pt < prev_L; ++pt) {
#if SOLO_LAZY
      const int pnode = clamp(prev_path[1 + pt], 0, prev_tl - 1);
#elif PATH_PACK
      const int pnode = min(int((uint(prev_pack) >> (4u + 2u * uint(pt))) & 3u), prev_tl - 1);
#else
      const int pnode = pt;
#endif
      vec<GDN_PREV_PT, 4> k0, k1;
      float g, beta;
      if (pt < PREV_STAGE_MAX) {
        const threadgroup GDN_PREV_PT* pk_sm = prev_k_smem[pt] + size_t(kh_slot) * 128u + size_t(sub_lane) * 8u;
        k0 = *(const threadgroup vec<GDN_PREV_PT, 4>*)(pk_sm);
        k1 = *(const threadgroup vec<GDN_PREV_PT, 4>*)(pk_sm + 4u);
        g = prev_g_smem[pt][h_local];
        beta = prev_b_smem[pt][h_local];
      } else {
        const device GDN_PREV_PT* pk_dev = prev_pk_b + (size_t(pnode) * size_t(HK) + hk_idx) * 128u + size_t(sub_lane) * 8u;
        k0 = *(const device vec<GDN_PREV_PT, 4>*)(pk_dev);
        k1 = *(const device vec<GDN_PREV_PT, 4>*)(pk_dev + 4u);
        g = prev_pg_b[(size_t(pnode) * size_t(HV) + hv_idx) * 2u];
        beta = prev_pg_b[(size_t(pnode) * size_t(HV) + hv_idx) * 2u + 1u];
      }
      const float kk[8] = {
          float(k0[0]), float(k0[1]), float(k0[2]), float(k0[3]),
          float(k1[0]), float(k1[1]), float(k1[2]), float(k1[3]),
      };
      float vt[DV_H];
      const device GDN_PREV_PT* pv_ptr = prev_pv_b + (size_t(pnode) * size_t(HV) + hv_idx) * 128u + size_t(sl_dv_base);
      if constexpr (DV_SLICE >= 4) {
#pragma clang loop unroll(full)
        for (int g2 = 0; g2 < DV_H; g2 += 2) {
          const vec<GDN_PREV_PT, 4> vn = *(const device vec<GDN_PREV_PT, 4>*)(pv_ptr + uint(g2 * 2));
          vt[g2 + 0] = float((sub_half == 0u) ? vn[0] : vn[1]);
          vt[g2 + 1] = float((sub_half == 0u) ? vn[2] : vn[3]);
        }
      } else {
        vt[0] = float(pv_ptr[sub_half]);
      }
      float kv_mem[DV_H];
      {
#if SOLO_LAZY
#pragma clang fp reassociate(off)
#endif
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_H; ++r) {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
#pragma clang loop unroll(full)
          for (int i = 0; i < 4; ++i) {
            st[r][i] = st[r][i] * g;
            acc0 += st[r][i] * kk[i];
            st[r][4 + i] = st[r][4 + i] * g;
            acc1 += st[r][4 + i] * kk[4 + i];
          }
          kv_mem[r] = acc0 + acc1;
        }
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_H; ++r) {
        kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(1));
        kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(2));
        kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(4));
        kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(8));
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_H; ++r) {
        const float delta = (vt[r] - kv_mem[r]) * beta;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
          st[r][i] = st[r][i] + kk[i] * delta;
        }
        const vec<StT, 4> sr0 = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
        const vec<StT, 4> sr1 = vec<StT, 4>(
            static_cast<StT>(st[r][4]), static_cast<StT>(st[r][5]), static_cast<StT>(st[r][6]), static_cast<StT>(st[r][7]));
        st[r][0] = float(sr0[0]);
        st[r][1] = float(sr0[1]);
        st[r][2] = float(sr0[2]);
        st[r][3] = float(sr0[3]);
        st[r][4] = float(sr1[0]);
        st[r][5] = float(sr1[1]);
        st[r][6] = float(sr1[2]);
        st[r][7] = float(sr1[3]);
      }
    }

    // Store committed_state via 128-bit uint4 (512B contiguous across all 32 lanes).
    // When INPLACE_STATE=1 and prev_L==0, state_in is unchanged -> skip DRAM write completely (0-ULP).
#if INPLACE_STATE
    if (prev_L > 0)
#endif
    {
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_H; ++r) {
        const uint dv_r = sl_dv_base + uint(r * 2) + sub_half;
        const size_t base = (size_t(hv_idx) * 128u + size_t(dv_r)) * 128u + size_t(sub_lane) * 8u;
        const vec<StT, 4> sc0 = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
        const vec<StT, 4> sc1 = vec<StT, 4>(
            static_cast<StT>(st[r][4]), static_cast<StT>(st[r][5]), static_cast<StT>(st[r][6]), static_cast<StT>(st[r][7]));
        *(device uint4*)(committed_state_b + base) = uint4(as_type<uint2>(sc0), as_type<uint2>(sc1));
      }
    }

    // Prefetch slice sl+1 state_in via 128-bit uint4 BEFORE running the TL recurrence of slice sl
    if (sl + 1 < N_DV_SLICES) {
      const uint nxt_dv_base = sl_dv_base + uint(DV_SLICE);
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_H; ++r) {
        const uint dv_r = nxt_dv_base + uint(r * 2) + sub_half;
        const size_t base = (size_t(hv_idx) * 128u + size_t(dv_r)) * 128u + size_t(sub_lane) * 8u;
        pf_st[r] = *(const device uint4*)(state_in_b + base);
      }
    }

    for (int t = 0; t < TL; ++t) {
#if FORK_TREE
      if ((lane_mode == 1 && t == 3) || (lane_mode == 2 && t >= 2)) {
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_H; ++r) {
          const vec<StT, 4> sr0 = as_type<vec<StT, 4>>(st_root[r].xy);
          const vec<StT, 4> sr1 = as_type<vec<StT, 4>>(st_root[r].zw);
          st[r][0] = float(sr0[0]);
          st[r][1] = float(sr0[1]);
          st[r][2] = float(sr0[2]);
          st[r][3] = float(sr0[3]);
          st[r][4] = float(sr1[0]);
          st[r][5] = float(sr1[1]);
          st[r][6] = float(sr1[2]);
          st[r][7] = float(sr1[3]);
        }
      }
#endif
#if SOLO_LAZY
      if constexpr (LINEAR == 0) {
        const int p = parents[t];
        if (t > 0 && p != t - 1) {
          const int ps = clamp(p, 0, TL - 1);
#pragma clang loop unroll(full)
          for (int r = 0; r < DV_H; ++r) {
            const uint4 kp = kept[ps][r];
            const vec<StT, 4> sr0 = as_type<vec<StT, 4>>(kp.xy);
            const vec<StT, 4> sr1 = as_type<vec<StT, 4>>(kp.zw);
            st[r][0] = float(sr0[0]);
            st[r][1] = float(sr0[1]);
            st[r][2] = float(sr0[2]);
            st[r][3] = float(sr0[3]);
            st[r][4] = float(sr1[0]);
            st[r][5] = float(sr1[1]);
            st[r][6] = float(sr1[2]);
            st[r][7] = float(sr1[3]);
          }
        }
      }
#endif
      const float g = g_smem[t][h_local];
      const float beta = b_smem[t][h_local];
      float vt[DV_H];
      const threadgroup T* vp = v_smem[t] + h_local * 128u + sl_dv_base;
      if constexpr (DV_SLICE >= 4) {
#pragma clang loop unroll(full)
        for (int g2 = 0; g2 < DV_H; g2 += 2) {
          const vec<T, 4> vn = *(const threadgroup vec<T, 4>*)(vp + uint(g2 * 2));
          vt[g2 + 0] = float((sub_half == 0u) ? vn[0] : vn[1]);
          vt[g2 + 1] = float((sub_half == 0u) ? vn[2] : vn[3]);
        }
      } else {
        vt[0] = float(vp[sub_half]);
      }

      // Pass 1: decay + kv_mem + state update (kk live, qq not yet loaded -> saves 8 FP32 regs!)
      {
        const uint4 ku = *(const threadgroup uint4*)(k_smem[t] + kh_slot * 128u + sub_lane * 8u);
        const vec<T, 4> k0 = as_type<vec<T, 4>>(ku.xy);
        const vec<T, 4> k1 = as_type<vec<T, 4>>(ku.zw);
        const float kk[8] = {
            float(k0[0]), float(k0[1]), float(k0[2]), float(k0[3]),
            float(k1[0]), float(k1[1]), float(k1[2]), float(k1[3]),
        };
        float kv_mem[DV_H];
        {
#if SOLO_LAZY
#pragma clang fp reassociate(off)
#endif
#pragma clang loop unroll(full)
          for (int r = 0; r < DV_H; ++r) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              st[r][i] = st[r][i] * g;
              acc0 += st[r][i] * kk[i];
              st[r][4 + i] = st[r][4 + i] * g;
              acc1 += st[r][4 + i] * kk[4 + i];
            }
            kv_mem[r] = acc0 + acc1;
          }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_H; ++r) {
          kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(1));
          kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(2));
          kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(4));
          kv_mem[r] += simd_shuffle_xor(kv_mem[r], ushort(8));
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_H; ++r) {
          const float delta = (vt[r] - kv_mem[r]) * beta;
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) {
            st[r][i] = st[r][i] + kk[i] * delta;
          }
        }
      }

      // Pass 2: output projection with qq (reusing kk regs) + v_smem store + StT round
      {
        const uint4 qu = *(const threadgroup uint4*)(q_smem[t] + kh_slot * 128u + sub_lane * 8u);
        const vec<T, 4> q0 = as_type<vec<T, 4>>(qu.xy);
        const vec<T, 4> q1 = as_type<vec<T, 4>>(qu.zw);
        const float qq[8] = {
            float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3]),
            float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3]),
        };
        float out_v[DV_H];
        {
#if SOLO_LAZY
#pragma clang fp reassociate(off)
#endif
#pragma clang loop unroll(full)
          for (int r = 0; r < DV_H; ++r) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              acc0 += st[r][i] * qq[i];
              acc1 += st[r][4 + i] * qq[4 + i];
            }
            out_v[r] = acc0 + acc1;
          }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_H; ++r) {
          out_v[r] += simd_shuffle_xor(out_v[r], ushort(1));
          out_v[r] += simd_shuffle_xor(out_v[r], ushort(2));
          out_v[r] += simd_shuffle_xor(out_v[r], ushort(4));
          out_v[r] += simd_shuffle_xor(out_v[r], ushort(8));
        }
        if (sub_lane == 0u) {
#pragma clang loop unroll(full)
          for (int r = 0; r < DV_H; ++r) {
#if SOLO_LAZY && !SOLO_LAZY_FUSED
            y_out[(size_t(t) * size_t(HV) + size_t(hv_idx)) * 128u + size_t(sl_dv_base + uint(r * 2) + sub_half)] = static_cast<T>(out_v[r]);
#else
            v_smem[t][h_local * 128u + sl_dv_base + uint(r * 2) + sub_half] = static_cast<T>(out_v[r]);
#endif
          }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_H; ++r) {
          const vec<StT, 4> sr0 = vec<StT, 4>(
              static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
          const vec<StT, 4> sr1 = vec<StT, 4>(
              static_cast<StT>(st[r][4]), static_cast<StT>(st[r][5]), static_cast<StT>(st[r][6]), static_cast<StT>(st[r][7]));
          st[r][0] = float(sr0[0]);
          st[r][1] = float(sr0[1]);
          st[r][2] = float(sr0[2]);
          st[r][3] = float(sr0[3]);
          st[r][4] = float(sr1[0]);
          st[r][5] = float(sr1[1]);
          st[r][6] = float(sr1[2]);
          st[r][7] = float(sr1[3]);
#if FORK_TREE
          if (t == 0 && lane_mode != 0) {
            st_root[r] = uint4(as_type<uint2>(sr0), as_type<uint2>(sr1));
          }
#endif
#if SOLO_LAZY
          if constexpr (LINEAR == 0) {
            if (parents[5 * TL + t] != 0) {
              kept[t][r] = uint4(as_type<uint2>(sr0), as_type<uint2>(sr1));
            }
          }
#endif
        }
      }
    }
  }
#else
  // 256-thread (8-SG) fused Phase A + Phase D slice loop with sl+1 software prefetch:
  // Issue slice-0 state_in loads before the TG barrier to hide cold DRAM latency behind
  // conv1d/ab synchronization, then prefetch slice sl+1 before the TL recurrence of slice sl
  // (zero extra SMEM, minimal live regs, 0-ULP bit-exact across IN_Q8/OUT_Q8/FORK_TREE/DV_SLICE).
#if IN_Q8
  char4 pf_q[DV_SLICE];
  half pf_s[DV_SLICE];
#pragma clang loop unroll(full)
  for (int r = 0; r < DV_SLICE; ++r) {
    const size_t q_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
    const size_t s_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 4u + size_t(lane >> 3);
    pf_q[r] = *(const device char4*)(state_in_q_b + q_base);
    pf_s[r] = state_in_s_b[s_base];
  }
#else
  vec<StT, 4> pf_st[DV_SLICE];
#pragma clang loop unroll(full)
  for (int r = 0; r < DV_SLICE; ++r) {
    const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
    pf_st[r] = *(const device vec<StT, 4>*)(state_in_b + base);
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kh_slot = (GRP == 1) ? h_local : 0u;
  const uint hk_idx = hv_idx / uint(GRP);
  constexpr int N_DV_SLICES = (TG_SG == 16 ? 16 : 32) / DV_SLICE;
  for (int sl = 0; sl < N_DV_SLICES; ++sl) {
    const uint sl_dv_base = dv_base + uint(sl * DV_SLICE);
    float st[DV_SLICE][4];
#if FORK_TREE
    vec<StRootT, 4> st_root[DV_SLICE];
#endif
#if IN_Q8
#pragma clang loop unroll(full)
    for (int r = 0; r < DV_SLICE; ++r) {
      const char4 q4 = pf_q[r];
      const float sc_in = float(pf_s[r]);
      st[r][0] = float(q4[0]) * sc_in;
      st[r][1] = float(q4[1]) * sc_in;
      st[r][2] = float(q4[2]) * sc_in;
      st[r][3] = float(q4[3]) * sc_in;
    }
#else
#pragma clang loop unroll(full)
    for (int r = 0; r < DV_SLICE; ++r) {
      const vec<StT, 4> st_init = pf_st[r];
      st[r][0] = float(st_init[0]);
      st[r][1] = float(st_init[1]);
      st[r][2] = float(st_init[2]);
      st[r][3] = float(st_init[3]);
    }
#endif

    for (int pt = 0; pt < prev_L; ++pt) {
#if PATH_PACK
      const int pnode = min(int((uint(prev_pack) >> (4u + 2u * uint(pt))) & 3u), prev_tl - 1);
#else
      const int pnode = pt;
#endif
      const vec<GDN_PREV_PT, 4> k_raw = *(const device vec<GDN_PREV_PT, 4>*)(prev_pk_b + (size_t(pnode) * size_t(HK) + hk_idx) * 128u + lane * 4u);
      const float4 kk = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));
      const float g = prev_pg_b[(size_t(pnode) * size_t(HV) + hv_idx) * 2u];
      const float beta = prev_pg_b[(size_t(pnode) * size_t(HV) + hv_idx) * 2u + 1u];
      float vt[DV_SLICE];
      const device GDN_PREV_PT* pv_ptr = prev_pv_b + (size_t(pnode) * size_t(HV) + hv_idx) * 128u + size_t(sl_dv_base);
      if constexpr (DV_SLICE >= 4) {
#pragma clang loop unroll(full)
        for (int g4 = 0; g4 < DV_SLICE; g4 += 4) {
          const vec<GDN_PREV_PT, 4> vn = *(const device vec<GDN_PREV_PT, 4>*)(pv_ptr + uint(g4));
          vt[g4 + 0] = float(vn[0]);
          vt[g4 + 1] = float(vn[1]);
          vt[g4 + 2] = float(vn[2]);
          vt[g4 + 3] = float(vn[3]);
        }
      } else {
        const vec<GDN_PREV_PT, 2> vn = *(const device vec<GDN_PREV_PT, 2>*)(pv_ptr);
        vt[0] = float(vn[0]);
        vt[1] = float(vn[1]);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_SLICE; ++r) {
        float kv_mem = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] * g;
          kv_mem += st[r][i] * kk[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (vt[r] - kv_mem) * beta;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] + kk[i] * delta;
        }
#if !IN_Q8 && !OUT_Q8
        const vec<StT, 4> st_r = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
#endif
      }
    }

#if OUT_Q8
#pragma clang loop unroll(full)
    for (int r = 0; r < DV_SLICE; ++r) {
      const float v0 = metal::isfinite(st[r][0]) ? st[r][0] : 0.0f;
      const float v1 = metal::isfinite(st[r][1]) ? st[r][1] : 0.0f;
      const float v2 = metal::isfinite(st[r][2]) ? st[r][2] : 0.0f;
      const float v3 = metal::isfinite(st[r][3]) ? st[r][3] : 0.0f;
      float amax = metal::max(metal::max(metal::abs(v0), metal::abs(v1)),
                              metal::max(metal::abs(v2), metal::abs(v3)));
      amax = metal::max(amax, simd_shuffle_xor(amax, ushort(1)));
      amax = metal::max(amax, simd_shuffle_xor(amax, ushort(2)));
      amax = metal::max(amax, simd_shuffle_xor(amax, ushort(4)));
      const half sc_h = (amax > 0.0f) ? half(metal::min(amax * (1.0f / 127.0f), 65504.0f)) : half(0.0h);
      const float sc_f = float(sc_h);
      const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      const char4 q4 = char4(metal::rint(metal::clamp(float4(v0, v1, v2, v3) * inv_s, -127.0f, 127.0f)));
      const size_t q_base = (size_t(hv_idx) * 128u + size_t(sl_dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      *(device char4*)(committed_q_b + q_base) = q4;
      if ((lane & 7u) == 0u) {
        const size_t s_base = (size_t(hv_idx) * 128u + size_t(sl_dv_base + uint(r))) * 4u + size_t(lane >> 3);
        committed_s_b[s_base] = sc_h;
      }
      st[r][0] = float(q4[0]) * sc_f;
      st[r][1] = float(q4[1]) * sc_f;
      st[r][2] = float(q4[2]) * sc_f;
      st[r][3] = float(q4[3]) * sc_f;
    }
#else
#pragma clang loop unroll(full)
    for (int r = 0; r < DV_SLICE; ++r) {
      const size_t base = (size_t(hv_idx) * 128u + size_t(sl_dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      const vec<StT, 4> st_c = vec<StT, 4>(
          static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
      *(device vec<StT, 4>*)(committed_state_b + base) = st_c;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) st[r][i] = float(st_c[i]);
    }
#endif

    // Prefetch slice sl+1 state_in BEFORE running the TL recurrence of slice sl
    // so DRAM latency overlaps with TL iterations of SMEM-resident recurrence ALU.
    if (sl + 1 < N_DV_SLICES) {
      const uint nxt_dv_base = sl_dv_base + uint(DV_SLICE);
#if IN_Q8
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_SLICE; ++r) {
        const size_t q_base = (size_t(hv_idx) * 128u + size_t(nxt_dv_base + uint(r))) * 128u + size_t(lane) * 4u;
        const size_t s_base = (size_t(hv_idx) * 128u + size_t(nxt_dv_base + uint(r))) * 4u + size_t(lane >> 3);
        pf_q[r] = *(const device char4*)(state_in_q_b + q_base);
        pf_s[r] = state_in_s_b[s_base];
      }
#else
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_SLICE; ++r) {
        const size_t base = (size_t(hv_idx) * 128u + size_t(nxt_dv_base + uint(r))) * 128u + size_t(lane) * 4u;
        pf_st[r] = *(const device vec<StT, 4>*)(state_in_b + base);
      }
#endif
    }

    for (int t = 0; t < TL; ++t) {
#if FORK_TREE
      if ((lane_mode == 1 && t == 3) || (lane_mode == 2 && t >= 2)) {
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_SLICE; ++r) {
          const vec<StRootT, 4> sr = st_root[r];
          st[r][0] = float(sr[0]);
          st[r][1] = float(sr[1]);
          st[r][2] = float(sr[2]);
          st[r][3] = float(sr[3]);
        }
      }
#endif
      const vec<T, 4> kt = *(const threadgroup vec<T, 4>*)(k_smem[t] + kh_slot * 128u + lane * 4u);
      const vec<T, 4> qt = *(const threadgroup vec<T, 4>*)(q_smem[t] + kh_slot * 128u + lane * 4u);
      const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
      const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
      const float g = g_smem[t][h_local];
      const float beta = b_smem[t][h_local];
      float vt[DV_SLICE];
      const threadgroup T* vp = v_smem[t] + h_local * 128u + sl_dv_base;
      if constexpr (DV_SLICE >= 4) {
#pragma clang loop unroll(full)
        for (int g4 = 0; g4 < DV_SLICE; g4 += 4) {
          const vec<T, 4> vn = *(const threadgroup vec<T, 4>*)(vp + uint(g4));
          vt[g4 + 0] = float(vn[0]);
          vt[g4 + 1] = float(vn[1]);
          vt[g4 + 2] = float(vn[2]);
          vt[g4 + 3] = float(vn[3]);
        }
      } else {
        const vec<T, 2> vn = *(const threadgroup vec<T, 2>*)(vp);
        vt[0] = float(vn[0]);
        vt[1] = float(vn[1]);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < DV_SLICE; ++r) {
        float kv_mem = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] * g;
          kv_mem += st[r][i] * kk[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (vt[r] - kv_mem) * beta;
        float out = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] + kk[i] * delta;
          out += st[r][i] * qq[i];
        }
        out = simd_sum(out);
        if (lane == 0u) v_smem[t][h_local * 128u + sl_dv_base + uint(r)] = static_cast<T>(out);
#if !IN_Q8 && !OUT_Q8
        const vec<StT, 4> st_r = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
#endif
      }
#if FORK_TREE
      if (t == 0 && lane_mode != 0) {
#pragma clang loop unroll(full)
        for (int r = 0; r < DV_SLICE; ++r) {
          st_root[r] = vec<StRootT, 4>(
              static_cast<StRootT>(st[r][0]), static_cast<StRootT>(st[r][1]),
              static_cast<StRootT>(st[r][2]), static_cast<StRootT>(st[r][3]));
        }
      }
#endif
    }
  }
#endif
} else {
#endif
  float st[8][4];
#if FORK_TREE
  vec<StRootT, 4> st_root[8];
#endif
#if IN_Q8
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    const size_t q_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
    const size_t s_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 4u + size_t(lane >> 3);
    const char4 q4 = *(const device char4*)(state_in_q_b + q_base);
    const float sc_in = float(state_in_s_b[s_base]);
    st[r][0] = float(q4[0]) * sc_in;
    st[r][1] = float(q4[1]) * sc_in;
    st[r][2] = float(q4[2]) * sc_in;
    st[r][3] = float(q4[3]) * sc_in;
  }
#else
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
    const vec<StT, 4> st_init = *(const device vec<StT, 4>*)(state_in_b + base);
    st[r][0] = float(st_init[0]);
    st[r][1] = float(st_init[1]);
    st[r][2] = float(st_init[2]);
    st[r][3] = float(st_init[3]);
  }
#endif

#if LAZY_COMMIT
  {
    const uint hk_idx = hv_idx / uint(GRP);
    for (int pt = 0; pt < prev_L; ++pt) {
#if PATH_PACK
      const int pnode = min(int((uint(prev_pack) >> (4u + 2u * uint(pt))) & 3u), prev_tl - 1);
#else
      const int pnode = pt;
#endif
      const vec<GDN_PREV_PT, 4> k_raw = *(const device vec<GDN_PREV_PT, 4>*)(prev_pk_b + (size_t(pnode) * size_t(HK) + hk_idx) * 128u + lane * 4u);
      const float4 kk = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));
      const float g = prev_pg_b[(size_t(pnode) * size_t(HV) + hv_idx) * 2u];
      const float beta = prev_pg_b[(size_t(pnode) * size_t(HV) + hv_idx) * 2u + 1u];
      const vec<GDN_PREV_PT, 4> vn0 = *(const device vec<GDN_PREV_PT, 4>*)(prev_pv_b + (size_t(pnode) * size_t(HV) + hv_idx) * 128u + size_t(dv_base));
      const vec<GDN_PREV_PT, 4> vn1 = *(const device vec<GDN_PREV_PT, 4>*)(prev_pv_b + (size_t(pnode) * size_t(HV) + hv_idx) * 128u + size_t(dv_base) + 4u);
      const float vt[8] = {
          float(vn0[0]), float(vn0[1]), float(vn0[2]), float(vn0[3]),
          float(vn1[0]), float(vn1[1]), float(vn1[2]), float(vn1[3]),
      };
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        float kv_mem = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] * g;
          kv_mem += st[r][i] * kk[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (vt[r] - kv_mem) * beta;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] + kk[i] * delta;
        }
#if !IN_Q8 && !OUT_Q8
        const vec<StT, 4> st_r = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
#endif
      }
    }
#if OUT_Q8
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const float v0 = metal::isfinite(st[r][0]) ? st[r][0] : 0.0f;
      const float v1 = metal::isfinite(st[r][1]) ? st[r][1] : 0.0f;
      const float v2 = metal::isfinite(st[r][2]) ? st[r][2] : 0.0f;
      const float v3 = metal::isfinite(st[r][3]) ? st[r][3] : 0.0f;
      float amax = metal::max(metal::max(metal::abs(v0), metal::abs(v1)),
                              metal::max(metal::abs(v2), metal::abs(v3)));
      amax = metal::max(amax, simd_shuffle_xor(amax, ushort(1)));
      amax = metal::max(amax, simd_shuffle_xor(amax, ushort(2)));
      amax = metal::max(amax, simd_shuffle_xor(amax, ushort(4)));
      const half sc_h = (amax > 0.0f) ? half(metal::min(amax * (1.0f / 127.0f), 65504.0f)) : half(0.0h);
      const float sc_f = float(sc_h);
      const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      const char4 q4 = char4(metal::rint(metal::clamp(float4(v0, v1, v2, v3) * inv_s, -127.0f, 127.0f)));
      const size_t q_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      *(device char4*)(committed_q_b + q_base) = q4;
      if ((lane & 7u) == 0u) {
        const size_t s_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 4u + size_t(lane >> 3);
        committed_s_b[s_base] = sc_h;
      }
      st[r][0] = float(q4[0]) * sc_f;
      st[r][1] = float(q4[1]) * sc_f;
      st[r][2] = float(q4[2]) * sc_f;
      st[r][3] = float(q4[3]) * sc_f;
    }
#else
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      const vec<StT, 4> st_c = vec<StT, 4>(
          static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
      *(device vec<StT, 4>*)(committed_state_b + base) = st_c;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) st[r][i] = float(st_c[i]);
    }
#endif
  }
#else
  vec<StT, 4> kept[LINEAR != 0 ? 1 : TL][8];
  if constexpr (LINEAR != 0) (void)parents;
#endif

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint kh_slot = (GRP == 1) ? h_local : 0u;
  for (int t = 0; t < TL; ++t) {
#if FORK_TREE
    if ((lane_mode == 1 && t == 3) || (lane_mode == 2 && t >= 2)) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        const vec<StRootT, 4> sr = st_root[r];
        st[r][0] = float(sr[0]);
        st[r][1] = float(sr[1]);
        st[r][2] = float(sr[2]);
        st[r][3] = float(sr[3]);
      }
    }
#endif
    const vec<T, 4> kt = *(const threadgroup vec<T, 4>*)(k_smem[t] + kh_slot * 128u + lane * 4u);
    const vec<T, 4> qt = *(const threadgroup vec<T, 4>*)(q_smem[t] + kh_slot * 128u + lane * 4u);
    const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
    const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
    const float g = g_smem[t][h_local];
    const float beta = b_smem[t][h_local];
    const vec<T, 4> vn0 = *(const threadgroup vec<T, 4>*)(v_smem[t] + h_local * 128u + dv_base);
    const vec<T, 4> vn1 = *(const threadgroup vec<T, 4>*)(v_smem[t] + h_local * 128u + dv_base + 4u);
#if !LAZY_COMMIT
    if constexpr (LINEAR == 0) {
      const int p = parents[t];
      if (t > 0 && p != t - 1) {
  #pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) {
          const vec<StT, 4> kp = kept[p][r];
          st[r][0] = float(kp[0]);
          st[r][1] = float(kp[1]);
          st[r][2] = float(kp[2]);
          st[r][3] = float(kp[3]);
        }
      }
    }
#endif
    const float vt[8] = {
        float(vn0[0]), float(vn0[1]), float(vn0[2]), float(vn0[3]),
        float(vn1[0]), float(vn1[1]), float(vn1[2]), float(vn1[3]),
    };
  #pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      float kv_mem = 0.0f;
  #pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        st[r][i] = st[r][i] * g;
        kv_mem += st[r][i] * kk[i];
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = (vt[r] - kv_mem) * beta;
      float out = 0.0f;
  #pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        st[r][i] = st[r][i] + kk[i] * delta;
        out += st[r][i] * qq[i];
      }
      out = simd_sum(out);
      if (lane == 0u) v_smem[t][h_local * 128u + dv_base + uint(r)] = static_cast<T>(out);
#if !IN_Q8 && !OUT_Q8
      const vec<StT, 4> st_r = vec<StT, 4>(
          static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
  #pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
#endif
#if !LAZY_COMMIT
      if constexpr (LINEAR == 0) {
        if (parents[5 * TL + t] != 0) kept[t][r] = st_r;
      }
#endif
    }
#if FORK_TREE
    if (t == 0 && lane_mode != 0) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        st_root[r] = vec<StRootT, 4>(
            static_cast<StRootT>(st[r][0]), static_cast<StRootT>(st[r][1]),
            static_cast<StRootT>(st[r][2]), static_cast<StRootT>(st[r][3]));
      }
    }
#endif
#if STATE_OUT == 3
    if (t == 0) {
  #pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
        *(device vec<StT, 4>*)(state_root_b + base) = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
      }
    }
#endif
  }

  #if STATE_OUT != 0
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
    *(device vec<StT, 4>*)(state_out_b + base) = vec<StT, 4>(
        static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
  }
  #endif
}

#if !SOLO_LAZY || SOLO_LAZY_FUSED
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int m = int(sgid); m < TL; m += TG_SG) {
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int h = blk * 2 + int(half_sg);
  const uint d_base = sub * 8u;

  const size_t y_tg_off = size_t(half_sg) * 128u + size_t(d_base);
  const vec<T, 4> y0 = *(const threadgroup vec<T, 4>*)(v_smem[m] + y_tg_off);
  const vec<T, 4> y1 = *(const threadgroup vec<T, 4>*)(v_smem[m] + y_tg_off + 4u);
  const size_t z_off = size_t(m) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(h) * 128u + size_t(d_base);
  const vec<T, 4> z0 = *(const device vec<T, 4>*)(z_buf_b + z_off);
  const vec<T, 4> z1 = *(const device vec<T, 4>*)(z_buf_b + z_off + 4u);
  const vec<NT, 4> nw0 = *(const device vec<NT, 4>*)(norm_w + d_base);
  const vec<NT, 4> nw1 = *(const device vec<NT, 4>*)(norm_w + d_base + 4u);

  float yf[8];
  float sum_sq = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float a = float(y0[r]);
    const float b = float(y1[r]);
    yf[r] = a;
    yf[4 + r] = b;
    sum_sq = metal::fma(a, a, sum_sq);
    sum_sq = metal::fma(b, b, sum_sq);
  }
  sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
  sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
  sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
  sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

  const float eps = as_type<float>(uint(EPS_BITS));
  const float inv_rms = metal::rsqrt(sum_sq / 128.0f + eps);

  const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
  float v[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
    const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
    const float g0 = 1.0f / (1.0f + metal::exp(-float(z0[r])));
    const float g1 = 1.0f / (1.0f + metal::exp(-float(z1[r])));
    float s0, s1;
    TNX_SPLITMIX_SIGN(k_blk + size_t(r), s0);
    TNX_SPLITMIX_SIGN(k_blk + 4u + size_t(r), s1);
    v[r] = float(bfloat(n0 * g0)) * s0;
    v[4 + r] = float(bfloat(n1 * g1)) * s1;
  }

  TNX_FWHT256(v, 0, lane);

#if OUT_I8
  const float m0_v = metal::max(metal::abs(v[0]), metal::abs(v[1]));
  const float m1_v = metal::max(metal::abs(v[2]), metal::abs(v[3]));
  const float m2_v = metal::max(metal::abs(v[4]), metal::abs(v[5]));
  const float m3_v = metal::max(metal::abs(v[6]), metal::abs(v[7]));
  const float amax = simd_max(metal::max(metal::max(m0_v, m1_v), metal::max(m2_v, m3_v)));
  const float sv = metal::max(precise::divide(amax, 127.0f), 1e-20f);
  const float inv = precise::divide(1.0f, sv);
  const float4 v0 = float4(v[0], v[1], v[2], v[3]) * inv;
  const float4 v1 = float4(v[4], v[5], v[6], v[7]) * inv;
  const char4 q0 = char4(clamp(rint(v0), -127.0f, 127.0f));
  const char4 q1 = char4(clamp(rint(v1), -127.0f, 127.0f));
  const size_t row = size_t(b_idx) * size_t(TL) + size_t(m);
  const size_t total_rows = size_t(threadgroups_per_grid.z) * size_t(TL);
  *(device uint2*)(out_q + row * size_t(HV * 128) + k_blk) = uint2(as_type<uint>(q0), as_type<uint>(q1));
  if (lane == 0u) out_s[size_t(blk) * total_rows + row] = sv;
#else
  const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
  *(device vec<ROT_T, 4>*)(x_rot_b + out_off) = vec<ROT_T, 4>(ROT_T(v[0]), ROT_T(v[1]), ROT_T(v[2]), ROT_T(v[3]));
  *(device vec<ROT_T, 4>*)(x_rot_b + out_off + 4u) = vec<ROT_T, 4>(ROT_T(v[4]), ROT_T(v[5]), ROT_T(v[6]), ROT_T(v[7]));
#endif
}
#endif

#elif EPI_MODE == 12

// Fused prefill GDN prologue (`M > 16`):
//   Reads X [M, K] (or [1, M, K]) bfloat16 ONCE into registers & SMEM tile,
//   computes AB_OUT [1, M, 2*HV] bfloat16 via NAX matmul2d(BM, 64, 256),
//   and computes XQ [M, K] int8 + XS [K/256, M] float32 via SplitMix64 + FWHT256 + INT8 quant directly from registers.
// Grid: (ceilDiv(M, BM) * 256, 1, 1), TG: (256, 1, 1).
using namespace mpp::tensor_ops;
static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
static_assert(K >= 256 && (K % 256) == 0 && K <= 4096, "K must be a multiple of 256 up to 4096");
static_assert(HV >= 1 && (2 * HV) <= 64, "2 * HV must be <= 64");
constexpr int NSG = 8;
constexpr int NT = NSG * 32;
constexpr int NB = K / 256;
constexpr int ROWS_PER_SG = BM / NSG;
constexpr bool USE_DB = (BM == 16);
constexpr int AB_BN = 64;

const int M = (X_NDIM == 2) ? int(X_shape[0]) : int(X_shape[1]);
const int m0 = int(threadgroup_position_in_grid.x) * BM;
const int m_live = min(BM, M - m0);
if (m_live <= 0) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup bfloat x_tg[USE_DB ? 2 : 1][BM * 256] __attribute__((aligned(16)));

constexpr auto ab_desc = matmul2d_descriptor(BM, AB_BN, 256, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<ab_desc, execution_simdgroups<NSG>> op_ab;
using x_tg_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
using w_ab_tensor = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;

x_tg_tensor tX0(x_tg[0], dextents<int32_t, 2>(256, BM), array<int32_t, 2>({1, 256}));
w_ab_tensor tW_dummy((device bfloat*)W_AB, dextents<int32_t, 2>(2 * HV, 256), array<int32_t, 2>({1, 2 * HV}));
auto sW_dummy = tW_dummy.template slice<AB_BN, 256>(0, 0);
auto c_ab = op_ab.template get_destination_cooperative_tensor<decltype(tX0), decltype(sW_dummy), float>();
TNX_FOR_HELD_V(c_ab, i) c_ab[i] = 0.0f;

uint4 x_reg[ROWS_PER_SG];
#pragma clang loop unroll(full)
for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
  const int r_loc = int(sgid) * ROWS_PER_SG + rr;
  const uint4 xv = (r_loc < m_live)
      ? *(const device uint4*)(X + size_t(m0 + r_loc) * size_t(K) + size_t(lane) * 8u)
      : uint4(0u);
  x_reg[rr] = xv;
  *(threadgroup uint4*)(x_tg[0] + size_t(r_loc) * 256u + size_t(lane) * 8u) = xv;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int kb = 0; kb < NB; ++kb) {
  const size_t k_base = size_t(kb) * 256u;
  const int cur_buf = USE_DB ? (kb & 1) : 0;
  x_tg_tensor tX_cur(x_tg[cur_buf], dextents<int32_t, 2>(256, BM), array<int32_t, 2>({1, 256}));
  w_ab_tensor tW((device bfloat*)W_AB + k_base * size_t(2 * HV), dextents<int32_t, 2>(2 * HV, 256), array<int32_t, 2>({1, 2 * HV}));
  auto sW = tW.template slice<AB_BN, 256>(0, 0);
  op_ab.run(tX_cur, sW, c_ab);

  uint4 x_nxt[ROWS_PER_SG];
  if constexpr (USE_DB) {
    if (kb + 1 < NB) {
      const size_t nxt_k = size_t(kb + 1) * 256u;
      const int nxt_buf = (kb + 1) & 1;
#pragma clang loop unroll(full)
      for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
        const int r_loc = int(sgid) * ROWS_PER_SG + rr;
        const uint4 xv = (r_loc < m_live)
            ? *(const device uint4*)(X + size_t(m0 + r_loc) * size_t(K) + nxt_k + size_t(lane) * 8u)
            : uint4(0u);
        x_nxt[rr] = xv;
        *(threadgroup uint4*)(x_tg[nxt_buf] + size_t(r_loc) * 256u + size_t(lane) * 8u) = xv;
      }
    }
  } else if (kb + 1 < NB) {
    const size_t nxt_k = size_t(kb + 1) * 256u;
#pragma clang loop unroll(full)
    for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
      const int r_loc = int(sgid) * ROWS_PER_SG + rr;
      x_nxt[rr] = (r_loc < m_live)
          ? *(const device uint4*)(X + size_t(m0 + r_loc) * size_t(K) + nxt_k + size_t(lane) * 8u)
          : uint4(0u);
    }
  }

  const size_t k_col = k_base + size_t(lane) * 8u;
  const uint smask = tnx_sign_mask8(k_col);
#pragma clang loop unroll(full)
  for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
    const int r_loc = int(sgid) * ROWS_PER_SG + rr;
    if (r_loc < m_live) {
      const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(x_reg[rr].xy);
      const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(x_reg[rr].zw);
      float v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        v[r] = (((smask >> uint(r)) & 1u) != 0u) ? -float(x0[r]) : float(x0[r]);
        v[4 + r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -float(x1[r]) : float(x1[r]);
      }
      TNX_FWHT256(v, 0, lane);

      const float m0_v = metal::max(metal::abs(v[0]), metal::abs(v[1]));
      const float m1_v = metal::max(metal::abs(v[2]), metal::abs(v[3]));
      const float m2_v = metal::max(metal::abs(v[4]), metal::abs(v[5]));
      const float m3_v = metal::max(metal::abs(v[6]), metal::abs(v[7]));
      const float amax = simd_max(metal::max(metal::max(m0_v, m1_v), metal::max(m2_v, m3_v)));
      const float sv = metal::max(precise::divide(amax, 127.0f), 1e-20f);
      const float inv = precise::divide(1.0f, sv);
      const float4 v0 = float4(v[0], v[1], v[2], v[3]) * inv;
      const float4 v1 = float4(v[4], v[5], v[6], v[7]) * inv;
      const char4 q0 = char4(clamp(rint(v0), -127.0f, 127.0f));
      const char4 q1 = char4(clamp(rint(v1), -127.0f, 127.0f));
      const size_t row = size_t(m0 + r_loc);
      *(device uint2*)(XQ + row * size_t(K) + k_col) = uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) XS[size_t(kb) * size_t(M) + row] = sv;
    }
  }

  if (kb + 1 < NB) {
    if constexpr (!USE_DB) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
      for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
        const int r_loc = int(sgid) * ROWS_PER_SG + rr;
        *(threadgroup uint4*)(x_tg[0] + size_t(r_loc) * 256u + size_t(lane) * 8u) = x_nxt[rr];
      }
    }
#pragma clang loop unroll(full)
    for (int rr = 0; rr < ROWS_PER_SG; ++rr) x_reg[rr] = x_nxt[rr];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (m_live == BM && (2 * HV) == AB_BN) {
  auto d_ab = op_ab.template get_destination_cooperative_tensor<decltype(tX0), decltype(sW_dummy), bfloat>();
  TNX_FOR_HELD_V(c_ab, i) d_ab[i] = bfloat(c_ab[i]);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outAB((device bfloat*)AB_OUT + size_t(m0) * size_t(2 * HV), dextents<int32_t, 2>(2 * HV, BM), array<int32_t, 2>({1, 2 * HV}));
  d_ab.store(outAB);
} else {
  TNX_FOR_HELD(c_ab, i, row, col) {
    if (row < m_live && col < (2 * HV)) {
      AB_OUT[size_t(m0 + row) * size_t(2 * HV) + size_t(col)] = bfloat(c_ab[i]);
    }
  }
}

#elif EPI_MODE == 13

// Pure BF16 NAX GEMM for GDN joined_ab prefill (`M > 16`, 0 B SMEM):
//   X [M, K] (or [1, M, K]) bf16 @ W_AB [K, 2*HV] bf16 -> AB_OUT [1, M, 2*HV] bf16.
// Grid: (ceilDiv(M, BM_T) * NSG_T * 32, 1, 1), TG: (NSG_T * 32, 1, 1).
using namespace mpp::tensor_ops;
static_assert(BM_T == 32 || BM_T == 64 || BM_T == 128, "BM_T must be 32, 64, or 128");
static_assert(NSG_T == 4 || NSG_T == 8, "NSG_T must be 4 or 8");
static_assert(K >= 64 && (K % 64) == 0, "K must be a positive multiple of 64");
static_assert(HV >= 1 && (2 * HV) <= 64, "2 * HV must be <= 64");
constexpr int BK_SAFE = (BK_T > 0) ? BK_T : 64;
static_assert(BK_T == 0 || (K % BK_SAFE) == 0, "K must be a multiple of BK_T");
constexpr int AB_BN = 64;

const int xd = int(X_ndim);
const int M = int(X_shape[xd - 2]);
const int xsm = int(X_strides[xd - 2]);
const int xsk = int(X_strides[xd - 1]);
const int wsm = int(W_AB_strides[0]);
const int wsn = int(W_AB_strides[1]);
const int m0 = int(threadgroup_position_in_grid.x) * BM_T;
const int m_live = min(BM_T, M - m0);
if (m_live <= 0) return;

tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tX(
    (device bfloat*)X + size_t(m0) * size_t(xsm),
    dextents<int32_t, 2>(K, m_live),
    array<int32_t, 2>({xsk, xsm}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW(
    (device bfloat*)W_AB,
    dextents<int32_t, 2>(2 * HV, K),
    array<int32_t, 2>({wsn, wsm}));

#define TNX_EPI13_STORE(op_, c_, tx_t_, tw_t_)                                                           \
  do {                                                                                                   \
    if (m_live == BM_T && (2 * HV) == AB_BN) {                                                           \
      auto d_ab_ = (op_).template get_destination_cooperative_tensor<tx_t_, tw_t_, bfloat>();            \
      TNX_FOR_HELD_V(c_, i) d_ab_[i] = bfloat((c_)[i]);                                                  \
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outAB(                                 \
          (device bfloat*)AB_OUT + size_t(m0) * size_t(2 * HV),                                          \
          dextents<int32_t, 2>(AB_BN, BM_T),                                                             \
          array<int32_t, 2>({1, AB_BN}));                                                                \
      d_ab_.store(outAB);                                                                                \
    } else {                                                                                             \
      TNX_FOR_HELD(c_, i, row, col) {                                                                    \
        if (row < m_live && col < (2 * HV)) {                                                            \
          AB_OUT[size_t(m0 + row) * size_t(2 * HV) + size_t(col)] = bfloat((c_)[i]);                    \
        }                                                                                                \
      }                                                                                                  \
    }                                                                                                    \
  } while (0)

if constexpr (BK_T > 0) {
  constexpr auto ab_desc = matmul2d_descriptor(
      BM_T, AB_BN, BK_SAFE, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<ab_desc, execution_simdgroups<NSG_T>> op_ab;
  auto x0 = tX.template slice<BK_SAFE, BM_T>(0, 0);
  auto w0 = tW.template slice<AB_BN, BK_SAFE>(0, 0);
  auto c_ab = op_ab.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  TNX_FOR_HELD_V(c_ab, i) c_ab[i] = 0.0f;
  for (int kb = 0; kb < K; kb += BK_SAFE) {
    auto sx = tX.template slice<BK_SAFE, BM_T>(kb, 0);
    auto sw = tW.template slice<AB_BN, BK_SAFE>(0, kb);
    op_ab.run(sx, sw, c_ab);
  }
  TNX_EPI13_STORE(op_ab, c_ab, decltype(x0), decltype(w0));
} else {
  constexpr auto ab_desc = matmul2d_descriptor(
      BM_T, AB_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<ab_desc, execution_simdgroups<NSG_T>> op_ab;
  auto c_ab = op_ab.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
  op_ab.run(tX, tW, c_ab);
  TNX_EPI13_STORE(op_ab, c_ab, decltype(tX), decltype(tW));
}
#undef TNX_EPI13_STORE

#elif EPI_MODE == 14

// Single-dispatch batched GDN commit for heterogeneous per-lane accepted lengths (`B = 1..16`, `TL = 2..16`):
//   FROM_IN == 0: reads `state_root [B, HV, 128, 128]` (post t=0), `state_final [B, HV, 128, 128]` (post t=TL-1).
//   FROM_IN == 1: `state_root` slot holds pre-round `state_in [B, HV, 128, 128]` and replays `t = 0..L_safe-1`.
//   FROM_IN == 2: `state_root` slot holds pre-round `state_in`, drops `state_final` input, always replays `t = 0..L_safe-1`.
//   `pk [B, TL, HK, 128]`, `pv [B, TL, HV, 128]`, `pg [B, TL, HV, 2]`, `conv_in [B, 3+TL, C]`, `path_lens [B] i32`.
//   Writes `next_conv [B, 3, C]` and `next_state [B, HV, 128, 128]` in ONE launch per layer (0-ULP vs EPI_MODE==11).
//   Runtime `TL` (from `pk_shape[1]`) and `B` (from `grid.z`): 1 single PSO covers all (B, TL) with zero recompile.
// Grid: (32, 32 * (HV / 2), B), TG: (32, 32, 1).
#ifndef FROM_IN
#define FROM_IN 0
#endif
#ifndef ROW_MAP
#define ROW_MAP 0
#endif
#ifndef IN_Q8
#define IN_Q8 0
#endif
#ifndef PATH_PACK
#define PATH_PACK 0
#endif
#if ROW_MAP
static_assert(FROM_IN == 2, "ROW_MAP requires FROM_IN == 2");
#endif
#if IN_Q8
static_assert(FROM_IN == 2, "IN_Q8 in EPI_MODE 14 requires FROM_IN == 2");
#endif
#if PATH_PACK
static_assert(FROM_IN == 2, "PATH_PACK in EPI_MODE 14 requires FROM_IN == 2");
#endif
static_assert((HV % 2) == 0 && HV >= 2 && DK == 128 && DV == 128, "HV even, DK=DV=128");
static_assert((HV % HK) == 0, "HV must be divisible by HK");
static_assert((C % 4) == 0, "C must be a multiple of 4");
constexpr int GRP = HV / HK;

const uint lane = thread_index_in_simdgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const int blk = int(threadgroup_position_in_grid.y);
const uint b_idx = threadgroup_position_in_grid.z;
#if ROW_MAP
const uint s_row = uint(row_map[b_idx]);
#if IN_Q8
if (s_row >= uint(pk_shape[0])) return;
#endif
#else
const uint s_row = b_idx;
#endif
const int TL = int(pk_shape[1]);
#if PATH_PACK
const int pack = path_lens[s_row];
const int L_safe = clamp(int(uint(pack) & 7u), 0, min(TL, 4));
#elif ROW_MAP || IN_Q8
const int L_safe = clamp(path_lens[s_row], 0, TL);
#else
const int L_safe = clamp(path_lens[b_idx], 1, TL);
#endif

// Part A: conv state copy conv_in[s_row, L_safe + 0..2, 0..C-1] -> next_conv[b_idx, 0..2, 0..C-1]
{
  const uint tid = sgid * 32u + lane;
  const uint c_v4 = uint(C) >> 2;
  const uint total_v4 = 3u * c_v4;
  const device T* ci_b = conv_in + size_t(s_row) * size_t(3 + TL) * size_t(C);
  device T* co_b = next_conv + size_t(b_idx) * size_t(3) * size_t(C);
  for (uint idx = uint(blk) * 1024u + tid; idx < total_v4; idx += uint(HV / 2) * 1024u) {
    const uint r = idx / c_v4;
    const uint col4 = (idx - r * c_v4) * 4u;
#if PATH_PACK
    const int src_row = TNX_PREV_CONV_ROW(int(r), L_safe, pack, TL);
    *(device vec<T, 4>*)(co_b + size_t(r) * size_t(C) + col4) =
        *(const device vec<T, 4>*)(ci_b + size_t(src_row) * size_t(C) + col4);
#else
    *(device vec<T, 4>*)(co_b + size_t(r) * size_t(C) + col4) =
        *(const device vec<T, 4>*)(ci_b + size_t(uint(L_safe) + r) * size_t(C) + col4);
#endif
  }
}

// Part B: SSM state select/replay for lane b_idx (from persistent row s_row)
{
  const uint h_local = sgid >> 4;
  const uint hv_idx = uint(blk) * 2u + h_local;
  const uint dv_base = (sgid & 15u) * 8u;
  const uint hk_idx = hv_idx / uint(GRP);
  const size_t src_st_off = size_t(s_row) * size_t(HV) * 128u * 128u;
  const size_t dst_st_off = size_t(b_idx) * size_t(HV) * 128u * 128u;
#if IN_Q8
  const device int8_t* root_q_b = state_root_q + src_st_off;
  const device half* root_s_b = state_root_s + size_t(s_row) * size_t(HV) * 128u * 4u;
#else
  const device StT* root_b = state_root + src_st_off;
#endif
#if FROM_IN != 2
  const device StT* final_b = state_final + src_st_off;
#endif
  device StT* dst_b = next_state + dst_st_off;

#if FROM_IN == 0
  if (L_safe == 1) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      *(device vec<StT, 4>*)(dst_b + base) = *(const device vec<StT, 4>*)(root_b + base);
    }
  } else
#endif
#if FROM_IN != 2
  if (L_safe == TL) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      *(device vec<StT, 4>*)(dst_b + base) = *(const device vec<StT, 4>*)(final_b + base);
    }
  } else
#endif
  {
    float st[8][4];
#if IN_Q8
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t q_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      const size_t s_base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 4u + size_t(lane >> 3);
      const char4 q4 = *(const device char4*)(root_q_b + q_base);
      const float sc_in = float(root_s_b[s_base]);
      st[r][0] = float(q4[0]) * sc_in;
      st[r][1] = float(q4[1]) * sc_in;
      st[r][2] = float(q4[2]) * sc_in;
      st[r][3] = float(q4[3]) * sc_in;
    }
#else
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      const vec<StT, 4> st_init = *(const device vec<StT, 4>*)(root_b + base);
      st[r][0] = float(st_init[0]);
      st[r][1] = float(st_init[1]);
      st[r][2] = float(st_init[2]);
      st[r][3] = float(st_init[3]);
    }
#endif
    const device PT* pk_b = pk + size_t(s_row) * size_t(TL) * size_t(HK * 128);
    const device PT* pv_b = pv + size_t(s_row) * size_t(TL) * size_t(HV * 128);
    const device float* pg_b = pg + size_t(s_row) * size_t(TL) * size_t(HV * 2);

    for (int t = (FROM_IN != 0 ? 0 : 1); t < L_safe; ++t) {
#if PATH_PACK
      const int t_node = min(int((uint(pack) >> (4u + 2u * uint(t))) & 3u), TL - 1);
#else
      const int t_node = t;
#endif
      const vec<PT, 4> k_raw = *(const device vec<PT, 4>*)(pk_b + (size_t(t_node) * size_t(HK) + hk_idx) * 128u + lane * 4u);
      const float4 kk = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));
      const float g = pg_b[(size_t(t_node) * size_t(HV) + hv_idx) * 2u];
      const float beta = pg_b[(size_t(t_node) * size_t(HV) + hv_idx) * 2u + 1u];
      const vec<PT, 4> vn0 = *(const device vec<PT, 4>*)(pv_b + (size_t(t_node) * size_t(HV) + hv_idx) * 128u + size_t(dv_base));
      const vec<PT, 4> vn1 = *(const device vec<PT, 4>*)(pv_b + (size_t(t_node) * size_t(HV) + hv_idx) * 128u + size_t(dv_base) + 4u);
      const float vt[8] = {
          float(vn0[0]), float(vn0[1]), float(vn0[2]), float(vn0[3]),
          float(vn1[0]), float(vn1[1]), float(vn1[2]), float(vn1[3]),
      };
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        float kv_mem = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] * g;
          kv_mem += st[r][i] * kk[i];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (vt[r] - kv_mem) * beta;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          st[r][i] = st[r][i] + kk[i] * delta;
        }
#if !IN_Q8
        const vec<StT, 4> st_r = vec<StT, 4>(
            static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
#endif
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
      *(device vec<StT, 4>*)(dst_b + base) = vec<StT, 4>(
          static_cast<StT>(st[r][0]), static_cast<StT>(st[r][1]), static_cast<StT>(st[r][2]), static_cast<StT>(st[r][3]));
    }
  }
}

#endif

#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#undef TNX_PREV_CONV_ROW
#undef TNX_SOLO_PREV_CONV_ROW
