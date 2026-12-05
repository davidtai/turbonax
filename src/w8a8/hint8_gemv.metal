// turbonax_hint8_gemv: native HINT8 decode GEMV (M = 1..16, DRAM-bandwidth optimal).
//
// Two-step dispatch from one source via `#define HINT8_STEP 1` or `2`:
//   Step 1 (`HINT8_STEP == 1`): rotates x [M, K] (bf16, f16 or f32) -> x_rot [M, K] (OT: float, bfloat, or half)
//     using splitmix64 signs + radix-2 FWHT butterflies + INVB (f32 nearest 1 / sqrt(H_BLK)).
//     Template ints: H_BLK (64, 128, or 256), INVB (f32 bit pattern of invSqrt(H_BLK)).
//     Template dtype: OT (float, bfloat, or half).
//     Grid: (ceil(K / (4 * H_BLK)) * 128, M, 1), threadgroup: (128, 1, 1).
//
//   Step 2 (`HINT8_STEP == 2`): y[m, n] = TY(sum_b ws[b, n] * sum_{k in b} x_rot[m, k] * float(wq[n, k]))
//     (or ws[n] * sum_k ... when IS_ROW == 1).
//     Each threadgroup of 4 simdgroups (128 threads) assigns independent output rows per simdgroup
//     (LPR = B_BLK / 16 lanes per row, ROWS_SG = 32 / LPR rows per SG -> BN = 4 * ROWS_SG rows/TG):
//     each LPR-lane group reads a full B_BLK block per iteration via uint4 loads and reduces strictly
//     via simd_shuffle_xor (0 TG SRAM, 0 barriers, 0% SG imbalance at any K including K=2304).
//     Template ints: BM (1..16), B_BLK (64, 128, or 256).
//     Preprocessor #define IS_ROW_MODE (0 or 1, injected by hint8_gemv.zig).
//     Template dtypes: XT (bfloat, half, or float), TY (bfloat, half, or float).
//     Grid: (ceil(N / BN) * 128, 1, 1), threadgroup: (128, 1, 1).
//     Note: `ws` is only ever indexed, never cast to `device`, so MLX binding < 8 elements in
//     `constant` works cleanly.

#if HINT8_STEP == 2 || HINT8_STEP == 5
#define TNX_GEMV_DOT16(ptr_, w0_, w1_, w2_, w3_, d_out_) do { \
  if constexpr (HALF_DOT != 0) { \
    half4 x0_h_, x1_h_, x2_h_, x3_h_; \
    if constexpr (sizeof(XT) == 2) { \
      const device uint4* xu_ = (const device uint4*)(ptr_); \
      const uint4 u0_ = xu_[0]; \
      const uint4 u1_ = xu_[1]; \
      x0_h_ = half4(as_type<vec<XT, 4>>(u0_.xy)); \
      x1_h_ = half4(as_type<vec<XT, 4>>(u0_.zw)); \
      x2_h_ = half4(as_type<vec<XT, 4>>(u1_.xy)); \
      x3_h_ = half4(as_type<vec<XT, 4>>(u1_.zw)); \
    } else { \
      const device vec<XT, 4>* xp_ = (const device vec<XT, 4>*)(ptr_); \
      x0_h_ = half4(xp_[0]); \
      x1_h_ = half4(xp_[1]); \
      x2_h_ = half4(xp_[2]); \
      x3_h_ = half4(xp_[3]); \
    } \
    const half hsum_ = dot(x0_h_, (w0_)) + dot(x1_h_, (w1_)) + dot(x2_h_, (w2_)) + dot(x3_h_, (w3_)); \
    (d_out_) = float(hsum_); \
  } else { \
    float4 x0_f_, x1_f_, x2_f_, x3_f_; \
    if constexpr (sizeof(XT) == 2) { \
      const device uint4* xu_ = (const device uint4*)(ptr_); \
      const uint4 u0_ = xu_[0]; \
      const uint4 u1_ = xu_[1]; \
      x0_f_ = float4(as_type<vec<XT, 4>>(u0_.xy)); \
      x1_f_ = float4(as_type<vec<XT, 4>>(u0_.zw)); \
      x2_f_ = float4(as_type<vec<XT, 4>>(u1_.xy)); \
      x3_f_ = float4(as_type<vec<XT, 4>>(u1_.zw)); \
    } else { \
      const device vec<XT, 4>* xp_ = (const device vec<XT, 4>*)(ptr_); \
      x0_f_ = float4(xp_[0]); \
      x1_f_ = float4(xp_[1]); \
      x2_f_ = float4(xp_[2]); \
      x3_f_ = float4(xp_[3]); \
    } \
    (d_out_) = dot(x0_f_, float4(w0_)) + dot(x1_f_, float4(w1_)) + dot(x2_f_, float4(w2_)) + dot(x3_f_, float4(w3_)); \
  } \
} while (0)
#endif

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

#elif HINT8_STEP == 2

#ifndef GEMV_NSG
#define GEMV_NSG 4
#endif
#ifndef GEMV_RPL
#define GEMV_RPL 1
#endif
#ifndef GEMV_USE_XS_TG
#define GEMV_USE_XS_TG 0
#endif
#ifndef GEMV_HALF_DOT
#define GEMV_HALF_DOT 0
#endif
constexpr int NSG = GEMV_NSG;
constexpr int RPL = GEMV_RPL;
constexpr int HALF_DOT = GEMV_HALF_DOT;
constexpr int LPR = B_BLK / 16;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG * RPL;
static_assert(NSG == 1 || NSG == 2 || NSG == 4, "GEMV_NSG");
static_assert(RPL == 1 || RPL == 2, "GEMV_RPL");
static_assert(HALF_DOT == 0 || HALF_DOT == 1, "GEMV_HALF_DOT");
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n_tg = int(threadgroup_position_in_grid.x) * BN;

int n_rows[RPL];
bool live_n[RPL];
int n_safe[RPL];
const device int8_t* w_rows[RPL];
#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
  n_rows[r] = n_tg + (int(sgi) * ROWS_SG + row_in_sg) * RPL + r;
  live_n[r] = n_rows[r] < N;
  n_safe[r] = min(n_rows[r], N - 1);
  w_rows[r] = wq + size_t(n_safe[r]) * size_t(K);
}

float acc[RPL][BM];
#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
}

const int nb = K / B_BLK;
for (int b = 0; b < nb; ++b) {
  const int k = b * B_BLK + lk * 16;
  if constexpr (RPL == 1) {
    const uint4 w4 = *(const device uint4*)(w_rows[0] + k);
    const half4 w0 = half4(as_type<char4>(w4.x));
    const half4 w1 = half4(as_type<char4>(w4.y));
    const half4 w2 = half4(as_type<char4>(w4.z));
    const half4 w3 = half4(as_type<char4>(w4.w));
#if IS_ROW_MODE == 0
    const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe[0])]);
#endif
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
      float d;
      TNX_GEMV_DOT16(ptr, w0, w1, w2, w3, d);
#if IS_ROW_MODE != 0
      acc[0][m] += d;
#else
      acc[0][m] = fma(d, w_scale, acc[0][m]);
#endif
    }
  } else {
    const uint4 w4_0 = *(const device uint4*)(w_rows[0] + k);
    const uint4 w4_1 = *(const device uint4*)(w_rows[1] + k);
#if IS_ROW_MODE == 0
    const float w_scale0 = float(ws[size_t(b) * size_t(N) + size_t(n_safe[0])]);
    const float w_scale1 = float(ws[size_t(b) * size_t(N) + size_t(n_safe[1])]);
#endif
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const uint4 w4 = (r == 0) ? w4_0 : w4_1;
      const half4 w0 = half4(as_type<char4>(w4.x));
      const half4 w1 = half4(as_type<char4>(w4.y));
      const half4 w2 = half4(as_type<char4>(w4.z));
      const half4 w3 = half4(as_type<char4>(w4.w));
#if IS_ROW_MODE == 0
      const float w_scale = (r == 0) ? w_scale0 : w_scale1;
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
        float d;
        TNX_GEMV_DOT16(ptr, w0, w1, w2, w3, d);
#if IS_ROW_MODE != 0
        acc[r][m] += d;
#else
        acc[r][m] = fma(d, w_scale, acc[r][m]);
#endif
      }
    }
  }
}

#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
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
  for (int r = 0; r < RPL; ++r) {
    if (live_n[r]) {
#if IS_ROW_MODE != 0
      const float w_scale = float(ws[n_rows[r]]);
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
        y[size_t(m) * size_t(N) + size_t(n_rows[r])] = TY(acc[r][m] * w_scale);
#else
        y[size_t(m) * size_t(N) + size_t(n_rows[r])] = TY(acc[r][m]);
#endif
      }
    }
  }
}

#elif HINT8_STEP == 3

// Single-launch fused rotation + GEMV: rotates each K-block of x[0..BM-1] into TG SRAM
// (`BM * B_BLK * 4` bytes <= 16 KB) with splitmix64 signs + FWHT, then streams wq and ws.
// Template ints: BM (1..16), B_BLK (64, 128, or 256), INVB (f32 bit pattern of invSqrt(B_BLK)).
// Template dtype: TY (bfloat, half, or float).
constexpr int NSG = 4;
constexpr int RR = B_BLK / 32;
constexpr int LPR = B_BLK / 16;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);

const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);
threadgroup float xs_rot[BM * B_BLK] __attribute__((aligned(16)));

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

const float c = as_type<float>(uint(INVB));
const int nb = K / B_BLK;
for (int b = 0; b < nb; ++b) {
  if (b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(sgi) < BM) {
    const int k0 = b * B_BLK + int(lane) * RR;
    float sgn[RR];
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      const ulong idx = ulong(k0 + r);
      ulong z = idx + 0x9E3779B97F4A7C15ul;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
      z = z ^ (z >> 31);
      sgn[r] = (z & 1ul) == 0ul ? 1.0f : -1.0f;
    }
    for (int m = int(sgi); m < BM; m += NSG) {
      const size_t x_off = size_t(m) * size_t(K) + size_t(k0);
      float v[RR];
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; ++r) {
        v[r] = float(x[x_off + size_t(r)]) * sgn[r];
      }
#pragma clang loop unroll(full)
      for (int bit = 1; bit < B_BLK; bit <<= 1) {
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
      const int tg_off = m * B_BLK + int(lane) * RR;
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; ++r) {
        xs_rot[tg_off + r] = v[r] * c;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int k = b * B_BLK + lk * 16;
  const uint4 w4 = *(const device uint4*)(w_row + k);
  const char4 c0 = as_type<char4>(w4.x);
  const char4 c1 = as_type<char4>(w4.y);
  const char4 c2 = as_type<char4>(w4.z);
  const char4 c3 = as_type<char4>(w4.w);
  const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
  const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
  const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
  const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#if IS_ROW_MODE == 0
  const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    const threadgroup float4* xp = (const threadgroup float4*)(xs_rot + m * B_BLK + lk * 16);
    const float d = dot(xp[0], w0) + dot(xp[1], w1) + dot(xp[2], w2) + dot(xp[3], w3);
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
  const float w_scale = float(ws[n]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
    y[size_t(m) * size_t(N) + size_t(n)] = TY(acc[m] * w_scale);
#else
    y[size_t(m) * size_t(N) + size_t(n)] = TY(acc[m]);
#endif
  }
}

#elif HINT8_STEP == 4

// Fused LM-head GEMV + softcap + mask + per-shard argmax -> pmass [BM, SHARDS, 4] f32.
// Eliminates materializing [BM, VOCAB] logits between Head.forward and greedy accept.
constexpr int NSG = 4;
constexpr int LPR = B_BLK / 16;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int K = wq_shape[1];
const int nb = K / B_BLK;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int shard = int(threadgroup_position_in_grid.x);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));
const bool defer_softcap = (SOFTCAP_BITS != 0) && (softcap > 0.0f);

float best_v[BM];
int best_i[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
  best_v[m] = -INFINITY;
  best_i[m] = VOCAB;
}

const int n_stride = SHARDS * BN;
for (int n0 = shard * BN; n0 < VOCAB; n0 += n_stride) {
  const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
  const bool live_n = n < VOCAB;
  const int n_safe = min(n, VOCAB - 1);
  const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

  float acc[BM];
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int b = 0; b < nb; ++b) {
    const int k = b * B_BLK + lk * 16;
    const uint4 w4 = *(const device uint4*)(w_row + k);
    const char4 c0 = as_type<char4>(w4.x);
    const char4 c1 = as_type<char4>(w4.y);
    const char4 c2 = as_type<char4>(w4.z);
    const char4 c3 = as_type<char4>(w4.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#if IS_ROW_MODE == 0
    const int N_TOT = wq_shape[0];
    const float w_scale = float(ws[size_t(b) * size_t(N_TOT) + size_t(n_safe)]);
#endif
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
      float d;
      if constexpr (sizeof(XT) == 2) {
        const device uint4* xu = (const device uint4*)(ptr);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        d = dot(float4(as_type<vec<XT, 4>>(u0.xy)), w0)
          + dot(float4(as_type<vec<XT, 4>>(u0.zw)), w1)
          + dot(float4(as_type<vec<XT, 4>>(u1.xy)), w2)
          + dot(float4(as_type<vec<XT, 4>>(u1.zw)), w3);
      } else {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(ptr);
        d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
      }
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
    bool masked = false;
    if constexpr (HAS_MASK != 0) masked = mask[n];
    if (!masked) {
#if IS_ROW_MODE != 0
      const float w_scale = float(ws[n]);
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
        const float raw_v = float(TY(acc[m] * w_scale));
#else
        const float raw_v = float(TY(acc[m]));
#endif
        const float val = (SOFTCAP_BITS != 0 && !defer_softcap) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (!isnan(val) && val != -INFINITY) {
          if (val > best_v[m] || (val == best_v[m] && n < best_i[m])) {
            best_v[m] = val;
            best_i[m] = n;
          }
        }
      }
    }
  }
}

threadgroup float tg_v[BM * NSG];
threadgroup int tg_i[BM * NSG];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
  float bv = best_v[m];
  int bi = best_i[m];
#pragma clang loop unroll(full)
  for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) {
    tg_v[m * NSG + int(sgi)] = bv;
    tg_i[m * NSG + int(sgi)] = bi;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(BM)) {
  const uint m = tid;
  float gmx = tg_v[m * uint(NSG) + 0u];
  int gid = tg_i[m * uint(NSG) + 0u];
#pragma clang loop unroll(full)
  for (uint s = 1u; s < uint(NSG); ++s) {
    const float ov = tg_v[m * uint(NSG) + s];
    const int oi = tg_i[m * uint(NSG) + s];
    if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
  }
  if (defer_softcap && gmx > -INFINITY) gmx = softcap * precise::tanh(gmx * inv_softcap);
  const size_t at = (size_t(m) * size_t(SHARDS) + size_t(shard)) * 4u;
  pmass[at + 0u] = gmx;
  pmass[at + 1u] = 0.0f;
  pmass[at + 2u] = 0.0f;
  pmass[at + 3u] = as_type<float>(gid);
}

#elif HINT8_STEP == 5

// Multi-input HINT8 GEMV over up to 3 pre-rotated sources (e.g., k -> x0, v -> x1, q4 -> x2).
#ifndef GEMV_NSG
#define GEMV_NSG 4
#endif
#ifndef GEMV_RPL
#define GEMV_RPL 1
#endif
#ifndef GEMV_USE_XS_TG
#define GEMV_USE_XS_TG 0
#endif
#ifndef GEMV_HALF_DOT
#define GEMV_HALF_DOT 0
#endif
constexpr int NSG = GEMV_NSG;
constexpr int RPL = GEMV_RPL;
constexpr int HALF_DOT = GEMV_HALF_DOT;
constexpr int LPR = B_BLK / 16;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG * RPL;
static_assert(NSG == 1 || NSG == 2 || NSG == 4, "GEMV_NSG");
static_assert(RPL == 1 || RPL == 2, "GEMV_RPL");
static_assert(HALF_DOT == 0 || HALF_DOT == 1, "GEMV_HALF_DOT");
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n_tg = int(threadgroup_position_in_grid.x) * BN;

int n_rows[RPL];
bool live_n[RPL];
int n_safe[RPL];
const device int8_t* w_rows[RPL];
const device XT* x_srcs[RPL];
#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
  n_rows[r] = n_tg + (int(sgi) * ROWS_SG + row_in_sg) * RPL + r;
  live_n[r] = n_rows[r] < N;
  n_safe[r] = min(n_rows[r], N - 1);
  w_rows[r] = wq + size_t(n_safe[r]) * size_t(K);
  x_srcs[r] = (n_safe[r] < N0) ? x0 : ((n_safe[r] < N01) ? x1 : x2);
}
const bool same_x_src = (RPL == 1) ? true : (x_srcs[0] == x_srcs[1]);

float acc[RPL][BM];
#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
}

const int nb = K / B_BLK;
for (int b = 0; b < nb; ++b) {
  const int k = b * B_BLK + lk * 16;
  if constexpr (RPL == 1) {
    const uint4 w4 = *(const device uint4*)(w_rows[0] + k);
    const half4 w0 = half4(as_type<char4>(w4.x));
    const half4 w1 = half4(as_type<char4>(w4.y));
    const half4 w2 = half4(as_type<char4>(w4.z));
    const half4 w3 = half4(as_type<char4>(w4.w));
#if IS_ROW_MODE == 0
    const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe[0])]);
#endif
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const device XT* ptr0 = x_srcs[0] + size_t(m) * size_t(K) + k;
      float d0;
      TNX_GEMV_DOT16(ptr0, w0, w1, w2, w3, d0);
#if IS_ROW_MODE != 0
      acc[0][m] += d0;
#else
      acc[0][m] = fma(d0, w_scale, acc[0][m]);
#endif
    }
  } else {
    const uint4 w4_0 = *(const device uint4*)(w_rows[0] + k);
    const uint4 w4_1 = *(const device uint4*)(w_rows[1] + k);
#if IS_ROW_MODE == 0
    const float w_scale0 = float(ws[size_t(b) * size_t(N) + size_t(n_safe[0])]);
    const float w_scale1 = float(ws[size_t(b) * size_t(N) + size_t(n_safe[1])]);
#endif
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
      const uint4 w4 = (r == 0) ? w4_0 : w4_1;
      const half4 w0 = half4(as_type<char4>(w4.x));
      const half4 w1 = half4(as_type<char4>(w4.y));
      const half4 w2 = half4(as_type<char4>(w4.z));
      const half4 w3 = half4(as_type<char4>(w4.w));
#if IS_ROW_MODE == 0
      const float w_scale = (r == 0) ? w_scale0 : w_scale1;
#endif
      const device XT* x_src_r = (r == 0 || same_x_src) ? x_srcs[0] : x_srcs[1];
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device XT* ptr = x_src_r + size_t(m) * size_t(K) + k;
        float d;
        TNX_GEMV_DOT16(ptr, w0, w1, w2, w3, d);
#if IS_ROW_MODE != 0
        acc[r][m] += d;
#else
        acc[r][m] = fma(d, w_scale, acc[r][m]);
#endif
      }
    }
  }
}

#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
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
  for (int r = 0; r < RPL; ++r) {
    if (live_n[r]) {
#if IS_ROW_MODE != 0
      const float w_scale = float(ws[n_rows[r]]);
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
        y[size_t(m) * size_t(N) + size_t(n_rows[r])] = TY(acc[r][m] * w_scale);
#else
        y[size_t(m) * size_t(N) + size_t(n_rows[r])] = TY(acc[r][m]);
#endif
      }
    }
  }
}

#elif HINT8_STEP == 6

  // Coalesced STEP=2-layout LM-head GEMV + block argmax -> OUT_V [BM, NUM_TGS] f32, OUT_I [BM, NUM_TGS] int32.
  // Each threadgroup owns BN contiguous output rows (1 single coalesced pass over K) and reduces across its BN rows.
#ifndef GEMV_NSG
#define GEMV_NSG 4
#endif
#ifndef GEMV_RPL
#define GEMV_RPL 1
#endif
#ifndef GEMV_USE_XS_TG
#define GEMV_USE_XS_TG 0
#endif
  constexpr int NSG = GEMV_NSG;
  constexpr int RPL = GEMV_RPL;
  constexpr int LPR = B_BLK / 16;
  constexpr int ROWS_SG = 32 / LPR;
  constexpr int BN = NSG * ROWS_SG * RPL;
  static_assert(NSG == 2 || NSG == 4, "GEMV_NSG");
  static_assert(RPL == 1 || RPL == 2, "GEMV_RPL");
  static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
  static_assert(BM >= 1 && BM <= 16, "BM");

  const int K = wq_shape[1];
  const int nb = K / B_BLK;
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = thread_position_in_threadgroup.x;
  const int row_in_sg = int(lane) / LPR;
  const int lk = int(lane) & (LPR - 1);
  const int tgid = int(threadgroup_position_in_grid.x);
  const int n_tg = tgid * BN;
  const float softcap = as_type<float>(uint(SOFTCAP_BITS));
  const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));
  const bool defer_softcap = (SOFTCAP_BITS != 0) && (softcap > 0.0f);

  int n_rows[RPL];
  bool live_n[RPL];
  int n_safe[RPL];
  const device int8_t* w_rows[RPL];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPL; ++r) {
    n_rows[r] = n_tg + (int(sgi) * ROWS_SG + row_in_sg) * RPL + r;
    live_n[r] = n_rows[r] < VOCAB;
    n_safe[r] = min(n_rows[r], VOCAB - 1);
    w_rows[r] = wq + size_t(n_safe[r]) * size_t(K);
  }

  float acc[RPL][BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
  }

#if GEMV_USE_XS_TG != 0
  threadgroup XT xs_tg[BM][B_BLK] __attribute__((aligned(16)));
  constexpr int V_ELEMS = (sizeof(XT) == 2) ? 8 : 4;
  constexpr int U_PER_ROW = B_BLK / V_ELEMS;
  constexpr int total_u = BM * U_PER_ROW;
  const int bm_rows = x_rot_shape[0];
#endif

  for (int b = 0; b < nb; ++b) {
#if GEMV_USE_XS_TG != 0
    if (b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < total_u; idx += NSG * 32) {
      const int xm = idx / U_PER_ROW;
      const int xk = (idx % U_PER_ROW) * V_ELEMS;
      if (xm < bm_rows && (b * B_BLK + xk + V_ELEMS) <= K) {
        *(threadgroup uint4*)(&xs_tg[xm][xk]) =
            *(const device uint4*)(x_rot + size_t(xm) * size_t(K) + size_t(b * B_BLK + xk));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k_loc = lk * 16;
    const int k = b * B_BLK + k_loc;
#if IS_ROW_MODE == 0
    const int N_TOT = wq_shape[0];
    float w_scales[RPL];
#pragma clang loop unroll(full)
    for (int r = 0; r < RPL; ++r) {
      w_scales[r] = float(ws[size_t(b) * size_t(N_TOT) + size_t(n_safe[r])]);
    }
#endif
    uint4 w4_arr[RPL];
#pragma clang loop unroll(full)
    for (int r = 0; r < RPL; ++r) {
      w4_arr[r] = *(const device uint4*)(w_rows[r] + k);
    }
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const threadgroup XT* ptr = &xs_tg[m][k_loc];
      float4 x0_f, x1_f, x2_f, x3_f;
      if constexpr (sizeof(XT) == 2) {
        const threadgroup uint4* xu = (const threadgroup uint4*)(ptr);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
        x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
        x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
        x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
      } else {
        const threadgroup vec<XT, 4>* xp = (const threadgroup vec<XT, 4>*)(ptr);
        x0_f = float4(xp[0]);
        x1_f = float4(xp[1]);
        x2_f = float4(xp[2]);
        x3_f = float4(xp[3]);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < RPL; ++r) {
        const uint4 w4 = w4_arr[r];
        const half4 w0 = half4(as_type<char4>(w4.x));
        const half4 w1 = half4(as_type<char4>(w4.y));
        const half4 w2 = half4(as_type<char4>(w4.z));
        const half4 w3 = half4(as_type<char4>(w4.w));
        const float d = dot(x0_f, float4(w0))
          + dot(x1_f, float4(w1))
          + dot(x2_f, float4(w2))
          + dot(x3_f, float4(w3));
#if IS_ROW_MODE != 0
        acc[r][m] += d;
#else
        acc[r][m] = fma(d, w_scales[r], acc[r][m]);
#endif
      }
    }
#else
    const int k = b * B_BLK + lk * 16;
#if IS_ROW_MODE == 0
    const int N_TOT = wq_shape[0];
#endif
    if constexpr (RPL == 1) {
      const uint4 w4 = *(const device uint4*)(w_rows[0] + k);
      const char4 c0 = as_type<char4>(w4.x);
      const char4 c1 = as_type<char4>(w4.y);
      const char4 c2 = as_type<char4>(w4.z);
      const char4 c3 = as_type<char4>(w4.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#if IS_ROW_MODE == 0
      const float w_scale = float(ws[size_t(b) * size_t(N_TOT) + size_t(n_safe[0])]);
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
        float4 x0_f, x1_f, x2_f, x3_f;
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xu = (const device uint4*)(ptr);
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
          x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
          x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
          x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(ptr);
          x0_f = float4(xp[0]);
          x1_f = float4(xp[1]);
          x2_f = float4(xp[2]);
          x3_f = float4(xp[3]);
        }
        const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
#if IS_ROW_MODE != 0
        acc[0][m] += d;
#else
        acc[0][m] = fma(d, w_scale, acc[0][m]);
#endif
      }
    } else {
      const uint4 w4_0 = *(const device uint4*)(w_rows[0] + k);
      const uint4 w4_1 = *(const device uint4*)(w_rows[1] + k);
#if IS_ROW_MODE == 0
      const float w_scale0 = float(ws[size_t(b) * size_t(N_TOT) + size_t(n_safe[0])]);
      const float w_scale1 = float(ws[size_t(b) * size_t(N_TOT) + size_t(n_safe[1])]);
#endif
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const uint4 w4 = (r == 0) ? w4_0 : w4_1;
        const half4 w0 = half4(as_type<char4>(w4.x));
        const half4 w1 = half4(as_type<char4>(w4.y));
        const half4 w2 = half4(as_type<char4>(w4.z));
        const half4 w3 = half4(as_type<char4>(w4.w));
#if IS_ROW_MODE == 0
        const float w_scale = (r == 0) ? w_scale0 : w_scale1;
#endif
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* ptr = x_rot + size_t(m) * size_t(K) + k;
          float d;
          if constexpr (sizeof(XT) == 2) {
            const device uint4* xu = (const device uint4*)(ptr);
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            d = dot(float4(as_type<vec<XT, 4>>(u0.xy)), float4(w0))
              + dot(float4(as_type<vec<XT, 4>>(u0.zw)), float4(w1))
              + dot(float4(as_type<vec<XT, 4>>(u1.xy)), float4(w2))
              + dot(float4(as_type<vec<XT, 4>>(u1.zw)), float4(w3));
          } else {
            const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(ptr);
            d = dot(float4(xp[0]), float4(w0))
              + dot(float4(xp[1]), float4(w1))
              + dot(float4(xp[2]), float4(w2))
              + dot(float4(xp[3]), float4(w3));
          }
#if IS_ROW_MODE != 0
          acc[r][m] += d;
#else
          acc[r][m] = fma(d, w_scale, acc[r][m]);
#endif
        }
      }
    }
#endif
  }

#pragma clang loop unroll(full)
  for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
      for (ushort off = 1; off < ushort(LPR); off <<= 1) {
        acc[r][m] += simd_shuffle_xor(acc[r][m], off);
      }
    }
  }

  float row_v[BM];
  int row_i[BM];
  bool masked[RPL];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPL; ++r) {
    masked[r] = false;
    if (lk == 0 && live_n[r]) {
      if constexpr (HAS_MASK != 0) masked[r] = mask[n_rows[r]];
    }
  }
#if IS_ROW_MODE != 0
  float w_scale_out[RPL];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPL; ++r) {
    const bool act = (lk == 0) && live_n[r] && !masked[r];
    w_scale_out[r] = act ? float(ws[n_rows[r]]) : 0.0f;
  }
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    float val = -INFINITY;
    int idx = VOCAB;
#pragma clang loop unroll(full)
    for (int r = 0; r < RPL; ++r) {
      const bool act = (lk == 0) && live_n[r] && !masked[r];
      if (act) {
#if IS_ROW_MODE != 0
        const float raw_v = float(TY(acc[r][m] * w_scale_out[r]));
#else
        const float raw_v = float(TY(acc[r][m]));
#endif
        const float cval = (SOFTCAP_BITS != 0 && !defer_softcap) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (!isnan(cval) && cval != -INFINITY) {
          if (cval > val || (cval == val && n_rows[r] < idx)) {
            val = cval;
            idx = n_rows[r];
          }
        }
      }
    }
    row_v[m] = val;
    row_i[m] = idx;
  }

  threadgroup float tg_v[BM * NSG];
  threadgroup int tg_i[BM * NSG];
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    float bv = row_v[m];
    int bi = row_i[m];
#pragma clang loop unroll(full)
    for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
      tg_v[m * NSG + int(sgi)] = bv;
      tg_i[m * NSG + int(sgi)] = bi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < uint(BM)) {
    const uint m = tid;
    float gmx = tg_v[m * uint(NSG) + 0u];
    int gid = tg_i[m * uint(NSG) + 0u];
#pragma clang loop unroll(full)
    for (uint s = 1u; s < uint(NSG); ++s) {
      const float ov = tg_v[m * uint(NSG) + s];
      const int oi = tg_i[m * uint(NSG) + s];
      if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
    }
    if (defer_softcap && gmx > -INFINITY) gmx = softcap * precise::tanh(gmx * inv_softcap);
    const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
    out_v[at] = gmx;
    out_i[at] = gid;
  }

#elif HINT8_STEP == 7

  // Stage-2 reduction of OUT_V [BM, NUM_TGS] + OUT_I [BM, NUM_TGS] -> PMASS [BM, SHARDS, 4] f32.
  // Grid: (SHARDS * 256, BM, 1), TG: (256, 1, 1).
  const uint m = threadgroup_position_in_grid.y;
  const uint shard = threadgroup_position_in_grid.x;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;

  const uint chunk = (uint(NUM_TGS) + uint(SHARDS) - 1u) / uint(SHARDS);
  const uint lo = shard * chunk;
  const uint hi = min(uint(NUM_TGS), lo + chunk);
  const size_t row_off = size_t(m) * size_t(NUM_TGS);

  float bv = -INFINITY;
  int bi = VOCAB;
  for (uint col = lo + tid; col < hi; col += 256u) {
    const float v = out_v[row_off + col];
    const int id = out_i[row_off + col];
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }

  for (ushort off = 16u; off > 0u; off >>= 1) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }

  threadgroup float tg_mx[8];
  threadgroup int tg_id[8];
  if (lane == 0u) {
    tg_mx[sg] = bv;
    tg_id[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float gmx = tg_mx[0];
    int gid = tg_id[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
        gmx = tg_mx[s];
        gid = tg_id[s];
      }
    }
    const size_t at = (size_t(m) * size_t(SHARDS) + size_t(shard)) * 4u;
    pmass[at + 0u] = gmx;
    pmass[at + 1u] = 0.0f;
    pmass[at + 2u] = 0.0f;
    pmass[at + 3u] = as_type<float>(gid);
  }

#elif HINT8_STEP == 8 || HINT8_STEP == 9

// Cooperative TG-SRAM `xs_tg[BM][B_BLK]` SIMT GEMV for M=2..8 (`STEP 8`: single / fused_rot, `STEP 9`: Multi3).
// Stages x_rot (or fuses splitmix64+FWHT when FUSED_ROT==1) once per B_BLK chunk across all threads,
// then computes RPL=2..4 rows/lane against fast TG-SRAM `xs_tg`.
#ifndef GEMV_NSG
#define GEMV_NSG 4
#endif
#ifndef GEMV_RPL
#define GEMV_RPL 2
#endif
#ifndef GEMV_LPR
#define GEMV_LPR (B_BLK == 64 ? 4 : 8)
#endif
#ifndef FUSED_ROT
#define FUSED_ROT 0
#endif
constexpr int NSG = GEMV_NSG;
constexpr int RPL = GEMV_RPL;
constexpr int LPR = GEMV_LPR;
constexpr int H_STEPS = (B_BLK / 16) / LPR;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG * RPL;
static_assert(NSG == 2 || NSG == 4, "GEMV_NSG");
static_assert(RPL == 2 || RPL == 4, "GEMV_RPL");
static_assert(LPR == 4 || LPR == 8 || LPR == 16, "GEMV_LPR");
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(H_STEPS == 1 || H_STEPS == 2, "H_STEPS");
static_assert(BM >= 2 && BM <= 8, "BM");
static_assert(!(HINT8_STEP == 9 && FUSED_ROT == 1), "FUSED_ROT unsupported with STEP 9");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint tid = thread_position_in_threadgroup.x;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n_tg = int(threadgroup_position_in_grid.x) * BN;

int n_rows[RPL];
bool live_n[RPL];
int n_safe[RPL];
const device int8_t* w_rows[RPL];
#if HINT8_STEP == 9
const device XT* x_srcs[RPL];
#endif
#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
  n_rows[r] = n_tg + (int(sgi) * ROWS_SG + row_in_sg) * RPL + r;
  live_n[r] = n_rows[r] < N;
  n_safe[r] = min(n_rows[r], N - 1);
  w_rows[r] = wq + size_t(n_safe[r]) * size_t(K);
#if HINT8_STEP == 9
  x_srcs[r] = (n_safe[r] < N0) ? x0 : ((n_safe[r] < N01) ? x1 : x2);
#endif
}

#if HINT8_STEP == 9
const bool same_tg_x = (n_tg + BN <= N0) ||
                       (n_tg >= N01) ||
                       (n_tg >= N0 && n_tg + BN <= N01);
const device XT* x_tg_src = (n_tg < N0) ? x0 : ((n_tg < N01) ? x1 : x2);
#else
constexpr bool same_tg_x = true;
#if !FUSED_ROT
const device XT* x_tg_src = x_rot;
#endif
#endif

float acc[RPL][BM];
#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
}

threadgroup XT xs_tg[BM][B_BLK] __attribute__((aligned(16)));
constexpr int V_ELEMS = (sizeof(XT) == 2) ? 8 : 4;
constexpr int U_PER_ROW = B_BLK / V_ELEMS;
constexpr int total_u = BM * U_PER_ROW;
const int nb = K / B_BLK;

#if FUSED_ROT
constexpr int RR = H_BLK / 32;
constexpr int SUBS = B_BLK / H_BLK;
static_assert(H_BLK == 64 || H_BLK == 128 || H_BLK == 256, "H_BLK");
static_assert(B_BLK >= H_BLK && (B_BLK % H_BLK) == 0, "B_BLK % H_BLK == 0");
const float invb = as_type<float>(uint(INVB));
#endif

for (int b = 0; b < nb; ++b) {
  if (same_tg_x) {
    if (b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#if FUSED_ROT
    for (int idx = int(sgi); idx < BM * SUBS; idx += NSG) {
      const int xm = idx / SUBS;
      const int sub = idx & (SUBS - 1);
      const int k0 = b * B_BLK + sub * H_BLK + int(lane) * RR;
      const size_t x_off = size_t(xm) * size_t(K) + size_t(k0);
      float v[RR];
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; ++r) {
        ulong z = ulong(k0 + r) + 0x9E3779B97F4A7C15ul;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
        z = z ^ (z >> 31);
        const float sgn = (z & 1ul) == 0ul ? 1.0f : -1.0f;
        v[r] = float(x[x_off + size_t(r)]) * sgn;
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
      const int tg_k = sub * H_BLK + int(lane) * RR;
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; r += 2) {
        *(threadgroup vec<XT, 2>*)(&xs_tg[xm][tg_k + r]) =
            vec<XT, 2>(XT(v[r] * invb), XT(v[r + 1] * invb));
      }
    }
#else
    for (int idx = int(tid); idx < total_u; idx += NSG * 32) {
      const int xm = idx / U_PER_ROW;
      const int xk = (idx & (U_PER_ROW - 1)) * V_ELEMS;
      *(threadgroup uint4*)(&xs_tg[xm][xk]) =
          *(const device uint4*)(x_tg_src + size_t(xm) * size_t(K) + size_t(b * B_BLK + xk));
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#if IS_ROW_MODE == 0
  float w_scales[RPL];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPL; ++r) {
    w_scales[r] = float(ws[size_t(b) * size_t(N) + size_t(n_safe[r])]);
  }
  float b_dot[RPL][BM];
  if constexpr (H_STEPS > 1) {
#pragma clang loop unroll(full)
    for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) b_dot[r][m] = 0.0f;
    }
  }
#endif

#pragma clang loop unroll(full)
  for (int h = 0; h < H_STEPS; ++h) {
    const int k_loc = h * (LPR * 16) + lk * 16;
    const int k = b * B_BLK + k_loc;
    uint4 w4_arr[RPL];
#pragma clang loop unroll(full)
    for (int r = 0; r < RPL; ++r) {
      w4_arr[r] = *(const device uint4*)(w_rows[r] + k);
    }
    if (same_tg_x) {
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const threadgroup XT* ptr = &xs_tg[m][k_loc];
        float4 x0_f, x1_f, x2_f, x3_f;
        if constexpr (sizeof(XT) == 2) {
          const threadgroup uint4* xu = (const threadgroup uint4*)(ptr);
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0_f = float4(as_type<vec<XT, 4>>(u0.xy));
          x1_f = float4(as_type<vec<XT, 4>>(u0.zw));
          x2_f = float4(as_type<vec<XT, 4>>(u1.xy));
          x3_f = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const threadgroup vec<XT, 4>* xp = (const threadgroup vec<XT, 4>*)(ptr);
          x0_f = float4(xp[0]);
          x1_f = float4(xp[1]);
          x2_f = float4(xp[2]);
          x3_f = float4(xp[3]);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < RPL; ++r) {
          const uint4 w4 = w4_arr[r];
          const half4 w0 = half4(as_type<char4>(w4.x));
          const half4 w1 = half4(as_type<char4>(w4.y));
          const half4 w2 = half4(as_type<char4>(w4.z));
          const half4 w3 = half4(as_type<char4>(w4.w));
          const float d = dot(x0_f, float4(w0))
            + dot(x1_f, float4(w1))
            + dot(x2_f, float4(w2))
            + dot(x3_f, float4(w3));
#if IS_ROW_MODE != 0
          acc[r][m] += d;
#else
          if constexpr (H_STEPS == 1) {
            acc[r][m] = fma(d, w_scales[r], acc[r][m]);
          } else {
            b_dot[r][m] += d;
          }
#endif
        }
      }
    } else {
#if HINT8_STEP == 9
#pragma clang loop unroll(full)
      for (int r = 0; r < RPL; ++r) {
        const uint4 w4 = w4_arr[r];
        const half4 w0 = half4(as_type<char4>(w4.x));
        const half4 w1 = half4(as_type<char4>(w4.y));
        const half4 w2 = half4(as_type<char4>(w4.z));
        const half4 w3 = half4(as_type<char4>(w4.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* ptr = x_srcs[r] + size_t(m) * size_t(K) + k;
          float d;
          if constexpr (sizeof(XT) == 2) {
            const device uint4* xu = (const device uint4*)(ptr);
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            d = dot(float4(as_type<vec<XT, 4>>(u0.xy)), float4(w0))
              + dot(float4(as_type<vec<XT, 4>>(u0.zw)), float4(w1))
              + dot(float4(as_type<vec<XT, 4>>(u1.xy)), float4(w2))
              + dot(float4(as_type<vec<XT, 4>>(u1.zw)), float4(w3));
          } else {
            const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(ptr);
            d = dot(float4(xp[0]), float4(w0))
              + dot(float4(xp[1]), float4(w1))
              + dot(float4(xp[2]), float4(w2))
              + dot(float4(xp[3]), float4(w3));
          }
#if IS_ROW_MODE != 0
          acc[r][m] += d;
#else
          if constexpr (H_STEPS == 1) {
            acc[r][m] = fma(d, w_scales[r], acc[r][m]);
          } else {
            b_dot[r][m] += d;
          }
#endif
        }
      }
#endif
    }
  }

#if IS_ROW_MODE == 0
  if constexpr (H_STEPS > 1) {
#pragma clang loop unroll(full)
    for (int r = 0; r < RPL; ++r) {
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        acc[r][m] = fma(b_dot[r][m], w_scales[r], acc[r][m]);
      }
    }
  }
#endif
}

#pragma clang loop unroll(full)
for (int r = 0; r < RPL; ++r) {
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
  for (int r = 0; r < RPL; ++r) {
    if (live_n[r]) {
#if IS_ROW_MODE != 0
      const float w_scale = float(ws[n_rows[r]]);
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if IS_ROW_MODE != 0
        y[size_t(m) * size_t(N) + size_t(n_rows[r])] = TY(acc[r][m] * w_scale);
#else
        y[size_t(m) * size_t(N) + size_t(n_rows[r])] = TY(acc[r][m]);
#endif
      }
    }
  }
}

#endif

#if HINT8_STEP == 2 || HINT8_STEP == 5
#undef TNX_GEMV_DOT16
#endif
