// turbonax_hint8_gemv: native HINT8 decode GEMV (M = 1..16, unquantized activations x int8 weights).
//
// Dispatched via `#define HINT8_STEP 1`, `2`, or `5`:
//   Step 1 (`HINT8_STEP == 1`): rotates x [M, K] (bf16, f16 or f32) -> x_rot [M, K] (OT: float, bfloat, or half)
//     using splitmix64 signs + radix-2 FWHT butterflies + INVB (f32 nearest 1 / sqrt(H_BLK)).
//     Template ints: H_BLK (64, 128, or 256), INVB (f32 bit pattern of invSqrt(H_BLK)).
//     Template dtype: OT (float, bfloat, or half).
//     Grid: (ceil(K / (4 * H_BLK)) * 128, M, 1), threadgroup: (128, 1, 1).
//
//   Step 2 / 5 (`HINT8_STEP == 2` single source, `HINT8_STEP == 5` Multi3 sources `x0/x1/x2` split at `N0, N01`):
//     y[m, n] = TY(sum_b ws[b, n] * sum_{k in b} x_rot[m, k] * float(wq[n, k]))
//     (or ws[n] * sum_k ... when IS_ROW_MODE != 0).
//     Each threadgroup of GEMV_NSG simdgroups (2 or 4, 64 or 128 threads) assigns independent output rows per
//     simdgroup (LPR = B_BLK / 16 lanes per row, ROWS_SG = 32 / LPR rows per SG -> BN = GEMV_NSG * ROWS_SG rows/TG):
//     each LPR-lane group reads a full B_BLK block per iteration via uint4 loads and reduces strictly
//     via simd_shuffle_xor (no threadgroup memory, no barriers, the same work in every SIMD group at any K, K = 2304 included).
//     Template ints: BM (1..16), B_BLK (64, 128, or 256) (and N0, N01 when HINT8_STEP == 5).
//     Preprocessor #defines: IS_ROW_MODE (0 or 1), GEMV_NSG (2 or 4).
//     Template dtypes: XT (bfloat or float: `refusalPreRotated` refuses an f16 `x_rot`, and `gemvHint8`
//     rotates to bf16), TY (bfloat, half, or float).
//     Grid: (ceil(N / BN) * GEMV_NSG * 32, 1, 1), threadgroup: (GEMV_NSG * 32, 1, 1).
//     Note: `ws` is only ever indexed, never cast to `device`, so MLX binding < 8 elements in
//     `constant` works cleanly.

#if HINT8_STEP == 1

constexpr int NSG = 4;
constexpr int RR = H_BLK / 32;
static_assert(H_BLK == 64 || H_BLK == 128 || H_BLK == 256, "H_BLK");

const int M = x_shape[0];
const int K = x_shape[1];
const int nb = K / H_BLK;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int seg = int(threadgroup_position_in_grid.x) * NSG + int(sgi);
const int m = int(threadgroup_position_in_grid.y);
if (seg >= nb || m >= M) return;

const size_t row = size_t(m) * size_t(K);
const int k0 = seg * H_BLK + int(lane) * RR;

float v[RR];
#pragma clang loop unroll(full)
for (int r = 0; r < RR; ++r) {
  const ulong idx = ulong(k0 + r);
  ulong z = idx + 0x9E3779B97F4A7C15ul;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
  z = z ^ (z >> 31);
  const float sgn = (z & 1ul) == 0ul ? 1.0f : -1.0f;
  v[r] = float(x[row + size_t(k0 + r)]) * sgn;
}

#pragma clang loop unroll(full)
for (int bit = 1; bit < H_BLK; bit <<= 1) {
  if (bit < RR) {
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      if ((r & bit) == 0) {
        const float p = v[r];
        const float q2 = v[r + bit];
        v[r] = p + q2;
        v[r + bit] = p - q2;
      }
    }
  } else {
    const ushort lb = ushort(bit / RR);
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      const float o = simd_shuffle_xor(v[r], lb);
      v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
    }
  }
}

const float c = as_type<float>(uint(INVB));
#pragma clang loop unroll(full)
for (int r = 0; r < RR; ++r) v[r] *= c;

#pragma clang loop unroll(full)
for (int r = 0; r < RR; r += 2) {
  *(device vec<OT, 2>*)(x_rot + row + size_t(k0 + r)) = vec<OT, 2>(OT(v[r]), OT(v[r + 1]));
}

#elif HINT8_STEP == 2 || HINT8_STEP == 5

#ifndef GEMV_NSG
#define GEMV_NSG 4
#endif
#ifndef GEMV_RPT
#define GEMV_RPT 1
#endif
#ifndef GEMV_PAIR
#define GEMV_PAIR 0
#endif
#ifndef GEMV_SMEM_X
#define GEMV_SMEM_X 0
#endif
constexpr int NSG = GEMV_NSG;
constexpr int RPT = GEMV_RPT;
constexpr int LPR = B_BLK / 16;
constexpr int BASE_ROWS_SG = 32 / LPR;
constexpr int ROWS_SG = BASE_ROWS_SG * RPT;
constexpr int BN = NSG * ROWS_SG;
static_assert(NSG == 2 || NSG == 4 || NSG == 8, "GEMV_NSG");
static_assert(RPT == 1 || RPT == 2, "GEMV_RPT");
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n_tg = int(threadgroup_position_in_grid.x) * BN;

#if HINT8_STEP == 2 && (GEMV_RPT > 1 || GEMV_PAIR != 0 || GEMV_SMEM_X != 0)
const int nb = K / B_BLK;
#if GEMV_SMEM_X != 0
// Paired 2-block lookahead (b, b+1) prefetching b+2, b+3 with cooperative ping-pong threadgroup x_smem.
// Preserves exact fast_mode=0 LPR, dot(), fma(), and simd_shuffle_xor order (0-ULP bit-exact).
static_assert(NSG == 4 && RPT == 1, "GEMV_SMEM_X requires NSG==4, RPT==1");
static_assert(BM >= 1 && BM <= 8, "GEMV_SMEM_X requires BM 1..8");
const int n_row = n_tg + int(sgi) * BASE_ROWS_SG + row_in_sg;
const bool live_n = n_row < N;
const int n_safe = min(n_row, N - 1);
const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

threadgroup XT x_smem[2 * BM * B_BLK] __attribute__((aligned(16)));

#define TNX_H8_GEMV_LOAD_X_SMEM(slot_, blk_idx_)                                                    \
  do {                                                                                              \
    const size_t blk_off_ = size_t(blk_idx_) * size_t(B_BLK);                                       \
    threadgroup XT* dst_base_ = x_smem + (slot_) * (BM * B_BLK);                                    \
    for (int m_l_ = int(sgi); m_l_ < BM; m_l_ += NSG) {                                             \
      const device XT* src_ = x_rot + size_t(m_l_) * size_t(K) + blk_off_;                          \
      threadgroup XT* dst_ = dst_base_ + m_l_ * B_BLK;                                              \
      if constexpr (B_BLK == 256) {                                                                 \
        if constexpr (sizeof(XT) == 2) {                                                            \
          *(threadgroup uint4*)(dst_ + int(lane) * 8) = *(const device uint4*)(src_ + int(lane) * 8); \
        } else {                                                                                    \
          const device uint4* s4_ = (const device uint4*)src_ + lane * 2u;                          \
          threadgroup uint4* d4_ = (threadgroup uint4*)dst_ + lane * 2u;                            \
          d4_[0] = s4_[0];                                                                          \
          d4_[1] = s4_[1];                                                                          \
        }                                                                                           \
      } else if constexpr (B_BLK == 128) {                                                          \
        if constexpr (sizeof(XT) == 2) {                                                            \
          *(threadgroup uint2*)(dst_ + int(lane) * 4) = *(const device uint2*)(src_ + int(lane) * 4); \
        } else {                                                                                    \
          *(threadgroup uint4*)(dst_ + int(lane) * 4) = *(const device uint4*)(src_ + int(lane) * 4); \
        }                                                                                           \
      } else {                                                                                      \
        if constexpr (sizeof(XT) == 2) {                                                            \
          *(threadgroup uint*)(dst_ + int(lane) * 2) = *(const device uint*)(src_ + int(lane) * 2); \
        } else {                                                                                    \
          *(threadgroup uint2*)(dst_ + int(lane) * 2) = *(const device uint2*)(src_ + int(lane) * 2); \
        }                                                                                           \
      }                                                                                             \
    }                                                                                               \
  } while (0)

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

if (nb > 0) {
  uint4 w4_c0 = *(const device uint4*)(w_row + lk * 16);
#if IS_ROW_MODE == 0
  float ws_c0 = float(ws[size_t(n_safe)]);
#endif
  uint4 w4_c1 = uint4(0);
#if IS_ROW_MODE == 0
  float ws_c1 = 0.0f;
#endif
  if (1 < nb) {
    w4_c1 = *(const device uint4*)(w_row + B_BLK + lk * 16);
#if IS_ROW_MODE == 0
    ws_c1 = float(ws[size_t(N) + size_t(n_safe)]);
#endif
  }

  TNX_H8_GEMV_LOAD_X_SMEM(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b = 0; b < nb; b += 2) {
    uint4 w4_n0 = uint4(0);
    uint4 w4_n1 = uint4(0);
#if IS_ROW_MODE == 0
    float ws_n0 = 0.0f;
    float ws_n1 = 0.0f;
#endif
    if (b + 2 < nb) {
      const int k_n0 = (b + 2) * B_BLK + lk * 16;
      w4_n0 = *(const device uint4*)(w_row + k_n0);
#if IS_ROW_MODE == 0
      ws_n0 = float(ws[size_t(b + 2) * size_t(N) + size_t(n_safe)]);
#endif
    }
    if (b + 3 < nb) {
      const int k_n1 = (b + 3) * B_BLK + lk * 16;
      w4_n1 = *(const device uint4*)(w_row + k_n1);
#if IS_ROW_MODE == 0
      ws_n1 = float(ws[size_t(b + 3) * size_t(N) + size_t(n_safe)]);
#endif
    }
    if (b + 1 < nb) {
      TNX_H8_GEMV_LOAD_X_SMEM(1, b + 1);
    }
    {
      const float4 w0 = float4(as_type<char4>(w4_c0.x));
      const float4 w1 = float4(as_type<char4>(w4_c0.y));
      const float4 w2 = float4(as_type<char4>(w4_c0.z));
      const float4 w3 = float4(as_type<char4>(w4_c0.w));
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const threadgroup XT* ptr = x_smem + m * B_BLK + lk * 16;
        float4 x0_f, x1_f, x2_f, x3_f;
        if constexpr (sizeof(XT) == 2) {
          const threadgroup uint4* xu = (const threadgroup uint4*)ptr;
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
          x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
          x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
          x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const threadgroup vec<XT, 4>* xp = (const threadgroup vec<XT, 4>*)ptr;
          x0_f = float4(xp[0]);
          x1_f = float4(xp[1]);
          x2_f = float4(xp[2]);
          x3_f = float4(xp[3]);
        }
        const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
        acc[m] += d;
#else
        acc[m] = fma(d, ws_c0, acc[m]);
#endif
      }
    }
    if (b + 1 < nb) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (b + 2 < nb) {
        TNX_H8_GEMV_LOAD_X_SMEM(0, b + 2);
      }
      {
        const float4 w0 = float4(as_type<char4>(w4_c1.x));
        const float4 w1 = float4(as_type<char4>(w4_c1.y));
        const float4 w2 = float4(as_type<char4>(w4_c1.z));
        const float4 w3 = float4(as_type<char4>(w4_c1.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const threadgroup XT* ptr = x_smem + (BM * B_BLK) + m * B_BLK + lk * 16;
          float4 x0_f, x1_f, x2_f, x3_f;
          if constexpr (sizeof(XT) == 2) {
            const threadgroup uint4* xu = (const threadgroup uint4*)ptr;
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
            x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
            x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
            x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
          } else {
            const threadgroup vec<XT, 4>* xp = (const threadgroup vec<XT, 4>*)ptr;
            x0_f = float4(xp[0]);
            x1_f = float4(xp[1]);
            x2_f = float4(xp[2]);
            x3_f = float4(xp[3]);
          }
          const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
          acc[m] += d;
#else
          acc[m] = fma(d, ws_c1, acc[m]);
#endif
        }
      }
      if (b + 2 < nb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    w4_c0 = w4_n0;
    w4_c1 = w4_n1;
#if IS_ROW_MODE == 0
    ws_c0 = ws_n0;
    ws_c1 = ws_n1;
#endif
  }
}

#undef TNX_H8_GEMV_LOAD_X_SMEM

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < ushort(LPR); off <<= 1) {
    acc[m] += simd_shuffle_xor(acc[m], off);
  }
}

if (lk == 0 && live_n) {
#if IS_ROW_MODE != 0
  const float w_scale = float(ws[n_row]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
    y[size_t(m) * size_t(N) + size_t(n_row)] = TY(acc[m] * w_scale);
#else
    y[size_t(m) * size_t(N) + size_t(n_row)] = TY(acc[m]);
#endif
  }
}
#elif GEMV_PAIR != 0
// Paired 2-block lookahead (b, b+1) prefetching b+2, b+3 with 1 row/thread (0-ULP b=0..nb-1 order).
const int n_row = n_tg + int(sgi) * BASE_ROWS_SG + row_in_sg;
const bool live_n = n_row < N;
const int n_safe = min(n_row, N - 1);
const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

if (nb > 0) {
  uint4 w4_c0 = *(const device uint4*)(w_row + lk * 16);
#if IS_ROW_MODE == 0
  float ws_c0 = float(ws[size_t(n_safe)]);
#endif
  uint4 w4_c1 = uint4(0);
#if IS_ROW_MODE == 0
  float ws_c1 = 0.0f;
#endif
  if (1 < nb) {
    w4_c1 = *(const device uint4*)(w_row + B_BLK + lk * 16);
#if IS_ROW_MODE == 0
    ws_c1 = float(ws[size_t(N) + size_t(n_safe)]);
#endif
  }
  for (int b = 0; b < nb; b += 2) {
    uint4 w4_n0 = uint4(0);
    uint4 w4_n1 = uint4(0);
#if IS_ROW_MODE == 0
    float ws_n0 = 0.0f;
    float ws_n1 = 0.0f;
#endif
    if (b + 2 < nb) {
      const int k_n0 = (b + 2) * B_BLK + lk * 16;
      w4_n0 = *(const device uint4*)(w_row + k_n0);
#if IS_ROW_MODE == 0
      ws_n0 = float(ws[size_t(b + 2) * size_t(N) + size_t(n_safe)]);
#endif
    }
    if (b + 3 < nb) {
      const int k_n1 = (b + 3) * B_BLK + lk * 16;
      w4_n1 = *(const device uint4*)(w_row + k_n1);
#if IS_ROW_MODE == 0
      ws_n1 = float(ws[size_t(b + 3) * size_t(N) + size_t(n_safe)]);
#endif
    }
    {
      const int k = b * B_BLK + lk * 16;
      const float4 w0 = float4(as_type<char4>(w4_c0.x));
      const float4 w1 = float4(as_type<char4>(w4_c0.y));
      const float4 w2 = float4(as_type<char4>(w4_c0.z));
      const float4 w3 = float4(as_type<char4>(w4_c0.w));
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
        float4 x0_f, x1_f, x2_f, x3_f;
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xu = (const device uint4*)ptr;
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
          x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
          x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
          x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)ptr;
          x0_f = float4(xp[0]);
          x1_f = float4(xp[1]);
          x2_f = float4(xp[2]);
          x3_f = float4(xp[3]);
        }
        const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
        acc[m] += d;
#else
        acc[m] = fma(d, ws_c0, acc[m]);
#endif
      }
    }
    if (b + 1 < nb) {
      const int k1 = (b + 1) * B_BLK + lk * 16;
      const float4 w0 = float4(as_type<char4>(w4_c1.x));
      const float4 w1 = float4(as_type<char4>(w4_c1.y));
      const float4 w2 = float4(as_type<char4>(w4_c1.z));
      const float4 w3 = float4(as_type<char4>(w4_c1.w));
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device XT* ptr = x_rot + size_t(m) * size_t(K) + k1;
        float4 x0_f, x1_f, x2_f, x3_f;
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xu = (const device uint4*)ptr;
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
          x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
          x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
          x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)ptr;
          x0_f = float4(xp[0]);
          x1_f = float4(xp[1]);
          x2_f = float4(xp[2]);
          x3_f = float4(xp[3]);
        }
        const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
        acc[m] += d;
#else
        acc[m] = fma(d, ws_c1, acc[m]);
#endif
      }
    }
    w4_c0 = w4_n0;
    w4_c1 = w4_n1;
#if IS_ROW_MODE == 0
    ws_c0 = ws_n0;
    ws_c1 = ws_n1;
#endif
  }
}

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < ushort(LPR); off <<= 1) {
    acc[m] += simd_shuffle_xor(acc[m], off);
  }
}

if (lk == 0 && live_n) {
#if IS_ROW_MODE != 0
  const float w_scale = float(ws[n_row]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
    y[size_t(m) * size_t(N) + size_t(n_row)] = TY(acc[m] * w_scale);
#else
    y[size_t(m) * size_t(N) + size_t(n_row)] = TY(acc[m]);
#endif
  }
}
#else
// Multi-row per thread (RPT=2 -> ROWS_SG=4 at B_BLK=256) with interleaved w4/ws prefetch (0-ULP b=0..nb-1 order).
int n_row[RPT];
bool live_n[RPT];
int n_safe[RPT];
size_t w_off[RPT];
#pragma clang loop unroll(full)
for (int r = 0; r < RPT; ++r) {
  n_row[r] = n_tg + int(sgi) * ROWS_SG + r * BASE_ROWS_SG + row_in_sg;
  live_n[r] = n_row[r] < N;
  n_safe[r] = min(n_row[r], N - 1);
  w_off[r] = size_t(n_safe[r]) * size_t(K);
}

float acc[RPT][BM];
#pragma clang loop unroll(full)
for (int r = 0; r < RPT; ++r) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
}

if (nb > 0) {
  uint4 w4_cur[RPT];
#if IS_ROW_MODE == 0
  float ws_cur[RPT];
#endif
  const int k_init = lk * 16;
#pragma clang loop unroll(full)
  for (int r = 0; r < RPT; ++r) {
    w4_cur[r] = *(const device uint4*)(wq + w_off[r] + k_init);
#if IS_ROW_MODE == 0
    ws_cur[r] = float(ws[size_t(n_safe[r])]);
#endif
  }
  for (int b = 0; b < nb; ++b) {
    uint4 w4_nxt[RPT];
#if IS_ROW_MODE == 0
    float ws_nxt[RPT];
#endif
#pragma clang loop unroll(full)
    for (int r = 0; r < RPT; ++r) {
      w4_nxt[r] = uint4(0);
#if IS_ROW_MODE == 0
      ws_nxt[r] = 0.0f;
#endif
    }
    if (b + 1 < nb) {
      const int k_nxt = (b + 1) * B_BLK + lk * 16;
#pragma clang loop unroll(full)
      for (int r = 0; r < RPT; ++r) {
        w4_nxt[r] = *(const device uint4*)(wq + w_off[r] + k_nxt);
#if IS_ROW_MODE == 0
        ws_nxt[r] = float(ws[size_t(b + 1) * size_t(N) + size_t(n_safe[r])]);
#endif
      }
    }
    const int k = b * B_BLK + lk * 16;
    if constexpr (BM == 1) {
      const device XT* ptr = x_rot + k;
      float4 x0_f, x1_f, x2_f, x3_f;
      if constexpr (sizeof(XT) == 2) {
        const device uint4* xu = (const device uint4*)ptr;
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
        x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
        x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
        x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
      } else {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)ptr;
        x0_f = float4(xp[0]);
        x1_f = float4(xp[1]);
        x2_f = float4(xp[2]);
        x3_f = float4(xp[3]);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < RPT; ++r) {
        const float4 w0 = float4(as_type<char4>(w4_cur[r].x));
        const float4 w1 = float4(as_type<char4>(w4_cur[r].y));
        const float4 w2 = float4(as_type<char4>(w4_cur[r].z));
        const float4 w3 = float4(as_type<char4>(w4_cur[r].w));
        const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
        acc[r][0] += d;
#else
        acc[r][0] = fma(d, ws_cur[r], acc[r][0]);
#endif
      }
    } else {
#pragma clang loop unroll(full)
      for (int r = 0; r < RPT; ++r) {
        const float4 w0 = float4(as_type<char4>(w4_cur[r].x));
        const float4 w1 = float4(as_type<char4>(w4_cur[r].y));
        const float4 w2 = float4(as_type<char4>(w4_cur[r].z));
        const float4 w3 = float4(as_type<char4>(w4_cur[r].w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
          float4 x0_f, x1_f, x2_f, x3_f;
          if constexpr (sizeof(XT) == 2) {
            const device uint4* xu = (const device uint4*)ptr;
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
            x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
            x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
            x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
          } else {
            const device vec<XT, 4>* xp = (const device vec<XT, 4>*)ptr;
            x0_f = float4(xp[0]);
            x1_f = float4(xp[1]);
            x2_f = float4(xp[2]);
            x3_f = float4(xp[3]);
          }
          const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
          acc[r][m] += d;
#else
          acc[r][m] = fma(d, ws_cur[r], acc[r][m]);
#endif
        }
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < RPT; ++r) {
      w4_cur[r] = w4_nxt[r];
#if IS_ROW_MODE == 0
      ws_cur[r] = ws_nxt[r];
#endif
    }
  }
}

#pragma clang loop unroll(full)
for (int r = 0; r < RPT; ++r) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
    for (ushort off = 1; off < ushort(LPR); off <<= 1) {
      acc[r][m] += simd_shuffle_xor(acc[r][m], off);
    }
  }
}

if (lk == 0) {
#pragma clang loop unroll(full)
  for (int r = 0; r < RPT; ++r) {
    if (live_n[r]) {
#if IS_ROW_MODE != 0
      const float w_scale = float(ws[n_row[r]]);
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
        y[size_t(m) * size_t(N) + size_t(n_row[r])] = TY(acc[r][m] * w_scale);
#else
        y[size_t(m) * size_t(N) + size_t(n_row[r])] = TY(acc[r][m]);
#endif
      }
    }
  }
}
#endif
#else

const int n_row = n_tg + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n_row < N;
const int n_safe = min(n_row, N - 1);
const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);
#if HINT8_STEP == 5
const device XT* x_src = (n_safe < N0) ? x0 : ((n_safe < N01) ? x1 : x2);
#else
const device XT* x_src = x_rot;
#endif

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

const int nb = K / B_BLK;
for (int b = 0; b < nb; ++b) {
  const int k = b * B_BLK + lk * 16;
  const uint4 w4 = *(const device uint4*)(w_row + k);
  const float4 w0 = float4(as_type<char4>(w4.x));
  const float4 w1 = float4(as_type<char4>(w4.y));
  const float4 w2 = float4(as_type<char4>(w4.z));
  const float4 w3 = float4(as_type<char4>(w4.w));
#if IS_ROW_MODE == 0
  const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    const device XT* ptr = x_src + size_t(m) * size_t(K) + k;
    float4 x0_f, x1_f, x2_f, x3_f;
    if constexpr (sizeof(XT) == 2) {
      const device uint4* xu = (const device uint4*)ptr;
      const uint4 u0 = xu[0];
      const uint4 u1 = xu[1];
      x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
      x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
      x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
      x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
    } else {
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)ptr;
      x0_f = float4(xp[0]);
      x1_f = float4(xp[1]);
      x2_f = float4(xp[2]);
      x3_f = float4(xp[3]);
    }
    const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
    acc[m] += d;
#else
    acc[m] = fma(d, w_scale, acc[m]);
#endif
  }
}

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < ushort(LPR); off <<= 1) {
    acc[m] += simd_shuffle_xor(acc[m], off);
  }
}

if (lk == 0 && live_n) {
#if IS_ROW_MODE != 0
  const float w_scale = float(ws[n_row]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
    y[size_t(m) * size_t(N) + size_t(n_row)] = TY(acc[m] * w_scale);
#else
    y[size_t(m) * size_t(N) + size_t(n_row)] = TY(acc[m]);
#endif
  }
}
#endif

#endif
