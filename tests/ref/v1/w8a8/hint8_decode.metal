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
  v[r] = float(x[row + size_t(k0 + r)]) * tnx_splitmix_sign(size_t(k0 + r));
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
#ifndef GEMV_PIPE
#define GEMV_PIPE 0
#endif
#ifndef GEMV_RPT
#define GEMV_RPT 1
#endif
#ifndef GEMV_PAIR
#define GEMV_PAIR 0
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
const int n0 = int(threadgroup_position_in_grid.x) * BN;

#if GEMV_RPT > 1 || GEMV_PAIR != 0
const int nb = K / B_BLK;
#if GEMV_PAIR != 0
// Paired 2-block lookahead (b, b+1) prefetching b+2, b+3 with 1 row/thread (0-ULP b=0..nb-1 order).
const int n = n0 + int(sgi) * BASE_ROWS_SG + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);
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
        const device XT* xp = x_rot + size_t(m) * size_t(K) + k;
        float4 x0, x1, x2, x3;
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xu = (const device uint4*)xp;
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0 = float4(as_type<vec<XT, 4>>(u0.xy));
          x1 = float4(as_type<vec<XT, 4>>(u0.zw));
          x2 = float4(as_type<vec<XT, 4>>(u1.xy));
          x3 = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
          x0 = float4(xf[0]);
          x1 = float4(xf[1]);
          x2 = float4(xf[2]);
          x3 = float4(xf[3]);
        }
        const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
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
        const device XT* xp = x_rot + size_t(m) * size_t(K) + k1;
        float4 x0, x1, x2, x3;
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xu = (const device uint4*)xp;
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0 = float4(as_type<vec<XT, 4>>(u0.xy));
          x1 = float4(as_type<vec<XT, 4>>(u0.zw));
          x2 = float4(as_type<vec<XT, 4>>(u1.xy));
          x3 = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
          x0 = float4(xf[0]);
          x1 = float4(xf[1]);
          x2 = float4(xf[2]);
          x3 = float4(xf[3]);
        }
        const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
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
#else
// Multi-row per thread (RPT=2 -> ROWS_SG=4 at B_BLK=256) with interleaved w4/ws prefetch (0-ULP b=0..nb-1 order).
int n_row[RPT];
bool live_n[RPT];
int n_safe[RPT];
size_t w_off[RPT];
#pragma clang loop unroll(full)
for (int r = 0; r < RPT; ++r) {
  n_row[r] = n0 + int(sgi) * ROWS_SG + r * BASE_ROWS_SG + row_in_sg;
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
      const device XT* xp = x_rot + k;
      float4 x0, x1, x2, x3;
      if constexpr (sizeof(XT) == 2) {
        const device uint4* xu = (const device uint4*)xp;
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<vec<XT, 4>>(u0.xy));
        x1 = float4(as_type<vec<XT, 4>>(u0.zw));
        x2 = float4(as_type<vec<XT, 4>>(u1.xy));
        x3 = float4(as_type<vec<XT, 4>>(u1.zw));
      } else {
        const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
        x0 = float4(xf[0]);
        x1 = float4(xf[1]);
        x2 = float4(xf[2]);
        x3 = float4(xf[3]);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < RPT; ++r) {
        const float4 w0 = float4(as_type<char4>(w4_cur[r].x));
        const float4 w1 = float4(as_type<char4>(w4_cur[r].y));
        const float4 w2 = float4(as_type<char4>(w4_cur[r].z));
        const float4 w3 = float4(as_type<char4>(w4_cur[r].w));
        const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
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
          const device XT* xp = x_rot + size_t(m) * size_t(K) + k;
          float4 x0, x1, x2, x3;
          if constexpr (sizeof(XT) == 2) {
            const device uint4* xu = (const device uint4*)xp;
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            x0 = float4(as_type<vec<XT, 4>>(u0.xy));
            x1 = float4(as_type<vec<XT, 4>>(u0.zw));
            x2 = float4(as_type<vec<XT, 4>>(u1.xy));
            x3 = float4(as_type<vec<XT, 4>>(u1.zw));
          } else {
            const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
            x0 = float4(xf[0]);
            x1 = float4(xf[1]);
            x2 = float4(xf[2]);
            x3 = float4(xf[3]);
          }
          const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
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

const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);

const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

const int nb = K / B_BLK;
if (nb > 0) {
  if constexpr (BM == 1) {
    const int k_init = lk * 16;
    uint4 w4_cur = *(const device uint4*)(w_row + k_init);
#if IS_ROW_MODE == 0
    float ws_cur = float(ws[size_t(n_safe)]);
#endif
    for (int b = 0; b < nb; ++b) {
      uint4 w4_nxt = uint4(0);
#if IS_ROW_MODE == 0
      float ws_nxt = 0.0f;
#endif
      if (b + 1 < nb) {
        const int k_nxt = (b + 1) * B_BLK + lk * 16;
        w4_nxt = *(const device uint4*)(w_row + k_nxt);
#if IS_ROW_MODE == 0
        ws_nxt = float(ws[size_t(b + 1) * size_t(N) + size_t(n_safe)]);
#endif
      }
      const char4 c0 = as_type<char4>(w4_cur.x);
      const char4 c1 = as_type<char4>(w4_cur.y);
      const char4 c2 = as_type<char4>(w4_cur.z);
      const char4 c3 = as_type<char4>(w4_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const int k = b * B_BLK + lk * 16;
      const device XT* xp = x_rot + k;
      float4 x0, x1, x2, x3;
      if constexpr (sizeof(XT) == 2) {
        const device uint4* xu = (const device uint4*)xp;
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<vec<XT, 4>>(u0.xy));
        x1 = float4(as_type<vec<XT, 4>>(u0.zw));
        x2 = float4(as_type<vec<XT, 4>>(u1.xy));
        x3 = float4(as_type<vec<XT, 4>>(u1.zw));
      } else {
        const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
        x0 = float4(xf[0]);
        x1 = float4(xf[1]);
        x2 = float4(xf[2]);
        x3 = float4(xf[3]);
      }
      const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
#if IS_ROW_MODE != 0
      acc[0] += d;
#else
      acc[0] = fma(d, ws_cur, acc[0]);
#endif
      w4_cur = w4_nxt;
#if IS_ROW_MODE == 0
      ws_cur = ws_nxt;
#endif
    }
  } else {
#if GEMV_PIPE != 0
    uint4 w4_cur = *(const device uint4*)(w_row + lk * 16);
#if IS_ROW_MODE == 0
    float ws_cur = float(ws[size_t(n_safe)]);
#endif
    for (int b = 0; b < nb; ++b) {
      uint4 w4_nxt = uint4(0);
#if IS_ROW_MODE == 0
      float ws_nxt = 0.0f;
#endif
      if (b + 1 < nb) {
        const int k_nxt = (b + 1) * B_BLK + lk * 16;
        w4_nxt = *(const device uint4*)(w_row + k_nxt);
#if IS_ROW_MODE == 0
        ws_nxt = float(ws[size_t(b + 1) * size_t(N) + size_t(n_safe)]);
#endif
      }
      const char4 c0 = as_type<char4>(w4_cur.x);
      const char4 c1 = as_type<char4>(w4_cur.y);
      const char4 c2 = as_type<char4>(w4_cur.z);
      const char4 c3 = as_type<char4>(w4_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const int k = b * B_BLK + lk * 16;
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device XT* xp = x_rot + size_t(m) * size_t(K) + k;
        float4 x0, x1, x2, x3;
        if constexpr (sizeof(XT) == 2) {
          const uint4 xu0 = *(const device uint4*)xp;
          const uint4 xu1 = *(const device uint4*)(xp + 8);
          x0 = float4(as_type<vec<XT, 4>>(xu0.xy));
          x1 = float4(as_type<vec<XT, 4>>(xu0.zw));
          x2 = float4(as_type<vec<XT, 4>>(xu1.xy));
          x3 = float4(as_type<vec<XT, 4>>(xu1.zw));
        } else {
          const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
          x0 = float4(xf[0]);
          x1 = float4(xf[1]);
          x2 = float4(xf[2]);
          x3 = float4(xf[3]);
        }
        const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
#if IS_ROW_MODE != 0
        acc[m] += d;
#else
        acc[m] = fma(d, ws_cur, acc[m]);
#endif
      }
      w4_cur = w4_nxt;
#if IS_ROW_MODE == 0
      ws_cur = ws_nxt;
#endif
    }
#else
    for (int b = 0; b < nb; ++b) {
      const int k = b * B_BLK + lk * 16;
      const uint4 w4 = *(const device uint4*)(w_row + k);
#if IS_ROW_MODE == 0
      const float ws_cur = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);
#endif
      {
        const char4 c0 = as_type<char4>(w4.x);
        const char4 c1 = as_type<char4>(w4.y);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* xp = x_rot + size_t(m) * size_t(K) + k;
          float4 x0, x1;
          if constexpr (sizeof(XT) == 2) {
            const uint4 xu = *(const device uint4*)xp;
            x0 = float4(as_type<vec<XT, 4>>(xu.xy));
            x1 = float4(as_type<vec<XT, 4>>(xu.zw));
          } else {
            const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
            x0 = float4(xf[0]);
            x1 = float4(xf[1]);
          }
          const float d = dot(x0, w0) + dot(x1, w1);
#if IS_ROW_MODE != 0
          acc[m] += d;
#else
          acc[m] = fma(d, ws_cur, acc[m]);
#endif
        }
      }
      {
        const char4 c2 = as_type<char4>(w4.z);
        const char4 c3 = as_type<char4>(w4.w);
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* xp = x_rot + size_t(m) * size_t(K) + k + 8;
          float4 x2, x3;
          if constexpr (sizeof(XT) == 2) {
            const uint4 xu = *(const device uint4*)xp;
            x2 = float4(as_type<vec<XT, 4>>(xu.xy));
            x3 = float4(as_type<vec<XT, 4>>(xu.zw));
          } else {
            const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
            x2 = float4(xf[0]);
            x3 = float4(xf[1]);
          }
          const float d = dot(x2, w2) + dot(x3, w3);
#if IS_ROW_MODE != 0
          acc[m] += d;
#else
          acc[m] = fma(d, ws_cur, acc[m]);
#endif
        }
      }
    }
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
#endif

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
  // Pre-issue DRAM weight and scale loads before FWHT/barrier so all 4 SGs overlap load latency.
  const int k = b * B_BLK + lk * 16;
  const uint4 w4 = *(const device uint4*)(w_row + k);
#if IS_ROW_MODE == 0
  const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);
#endif
  if (int(sgi) < BM) {
    const int k0 = b * B_BLK + int(lane) * RR;
    float sgn[RR];
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      sgn[r] = tnx_splitmix_sign(size_t(k0 + r));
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

  const char4 c0 = as_type<char4>(w4.x);
  const char4 c1 = as_type<char4>(w4.y);
  const char4 c2 = as_type<char4>(w4.z);
  const char4 c3 = as_type<char4>(w4.w);
  const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
  const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
  const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
  const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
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

  if (nb > 0) {
#if IS_ROW_MODE == 0
    const int N_TOT = wq_shape[0];
    float ws_cur = float(ws[size_t(n_safe)]);
#endif
    const int k_init = lk * 16;
    uint4 w4_cur = *(const device uint4*)(w_row + k_init);
    for (int b = 0; b < nb; ++b) {
      uint4 w4_nxt = uint4(0);
#if IS_ROW_MODE == 0
      float ws_nxt = 0.0f;
#endif
      if (b + 1 < nb) {
        const int k_nxt = (b + 1) * B_BLK + lk * 16;
        w4_nxt = *(const device uint4*)(w_row + k_nxt);
#if IS_ROW_MODE == 0
        ws_nxt = float(ws[size_t(b + 1) * size_t(N_TOT) + size_t(n_safe)]);
#endif
      }
      const char4 c0 = as_type<char4>(w4_cur.x);
      const char4 c1 = as_type<char4>(w4_cur.y);
      const char4 c2 = as_type<char4>(w4_cur.z);
      const char4 c3 = as_type<char4>(w4_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const int k = b * B_BLK + lk * 16;
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + k);
        const float d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
#if IS_ROW_MODE != 0
        acc[m] += d;
#else
        acc[m] = fma(d, ws_cur, acc[m]);
#endif
      }
      w4_cur = w4_nxt;
#if IS_ROW_MODE == 0
      ws_cur = ws_nxt;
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
        const float val = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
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
  const size_t at = (size_t(m) * size_t(SHARDS) + size_t(shard)) * 4u;
  pmass[at + 0u] = gmx;
  pmass[at + 1u] = 0.0f;
  pmass[at + 2u] = 0.0f;
  pmass[at + 3u] = as_type<float>(gid);
}

#elif HINT8_STEP == 5

// Multi-input HINT8 GEMV over up to 3 pre-rotated sources (e.g., k -> x0, v -> x1, q4 -> x2).
constexpr int NSG = 4;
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
const device XT* x_src = (n_safe < N0) ? x0 : ((n_safe < N01) ? x1 : x2);

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

const int nb = K / B_BLK;
if (nb > 0) {
  const int k_init = lk * 16;
  uint4 w4_cur = *(const device uint4*)(w_row + k_init);
#if IS_ROW_MODE == 0
  float ws_cur = float(ws[size_t(n_safe)]);
#endif
  for (int b = 0; b < nb; ++b) {
    uint4 w4_nxt = uint4(0);
#if IS_ROW_MODE == 0
    float ws_nxt = 0.0f;
#endif
    if (b + 1 < nb) {
      const int k_nxt = (b + 1) * B_BLK + lk * 16;
      w4_nxt = *(const device uint4*)(w_row + k_nxt);
#if IS_ROW_MODE == 0
      ws_nxt = float(ws[size_t(b + 1) * size_t(N) + size_t(n_safe)]);
#endif
    }
    const char4 c0 = as_type<char4>(w4_cur.x);
    const char4 c1 = as_type<char4>(w4_cur.y);
    const char4 c2 = as_type<char4>(w4_cur.z);
    const char4 c3 = as_type<char4>(w4_cur.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const int k = b * B_BLK + lk * 16;
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_src + size_t(m) * size_t(K) + k);
      const float d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
#if IS_ROW_MODE != 0
      acc[m] += d;
#else
      acc[m] = fma(d, ws_cur, acc[m]);
#endif
    }
    w4_cur = w4_nxt;
#if IS_ROW_MODE == 0
    ws_cur = ws_nxt;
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

#elif HINT8_STEP == 6

  // Coalesced STEP=2-layout LM-head GEMV + block argmax -> OUT_V [BM, NUM_TGS] f32, OUT_I [BM, NUM_TGS] int32.
  // Each threadgroup owns BN contiguous output rows (1 single coalesced pass over K) and reduces across its BN rows.
  // Preprocessor overrides for TNX_H8_ARGMAX_M1_FAST:
  //   default (0): BMAX_NSG=8, BMAX_RPT=1, BMAX_PAIR=0 (BN=16, 256 threads/TG, 2x uint4 x_rot loads)
  //   mode 1:      BMAX_NSG=4, BMAX_RPT=2, BMAX_PAIR=0 (BN=16, 128 threads/TG, ROWS_SG=4 interleaved prefetch)
  //   mode 2:      BMAX_NSG=8, BMAX_RPT=2, BMAX_PAIR=0 (BN=32, 256 threads/TG, ROWS_SG=4, halved NUM_TGS)
  //   mode 3:      BMAX_NSG=4, BMAX_RPT=1, BMAX_PAIR=1 (BN=8,  128 threads/TG, paired 2-block lookahead)
#ifndef BMAX_NSG
#define BMAX_NSG 8
#endif
#ifndef BMAX_RPT
#define BMAX_RPT 1
#endif
#ifndef BMAX_PAIR
#define BMAX_PAIR 0
#endif
  constexpr int NSG = BMAX_NSG;
  constexpr int RPT = BMAX_RPT;
  constexpr int LPR = B_BLK / 16;
  constexpr int BASE_ROWS_SG = 32 / LPR;
  constexpr int ROWS_SG = BASE_ROWS_SG * RPT;
  constexpr int BN = NSG * ROWS_SG;
  static_assert(NSG == 4 || NSG == 8, "BMAX_NSG");
  static_assert(RPT == 1 || RPT == 2, "BMAX_RPT");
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
  const int n0 = tgid * BN;
  const float softcap = as_type<float>(uint(SOFTCAP_BITS));
  const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

  int n_row[RPT];
  bool live_n[RPT];
  int n_safe[RPT];
  size_t w_off[RPT];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPT; ++r) {
    n_row[r] = n0 + int(sgi) * ROWS_SG + r * BASE_ROWS_SG + row_in_sg;
    live_n[r] = n_row[r] < VOCAB;
    n_safe[r] = min(n_row[r], VOCAB - 1);
    w_off[r] = size_t(n_safe[r]) * size_t(K);
  }

  float acc[RPT][BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < RPT; ++r) {
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
  }

  if (nb > 0) {
#if IS_ROW_MODE == 0
    const int N_TOT = wq_shape[0];
#endif
    const int k_init = lk * 16;
#if BMAX_PAIR != 0
    static_assert(RPT == 1, "BMAX_PAIR requires RPT == 1");
    uint4 w4_c0 = *(const device uint4*)(wq + w_off[0] + k_init);
#if IS_ROW_MODE == 0
    float ws_c0 = float(ws[size_t(n_safe[0])]);
#endif
    uint4 w4_c1 = uint4(0);
#if IS_ROW_MODE == 0
    float ws_c1 = 0.0f;
#endif
    if (1 < nb) {
      w4_c1 = *(const device uint4*)(wq + w_off[0] + B_BLK + k_init);
#if IS_ROW_MODE == 0
      ws_c1 = float(ws[size_t(N_TOT) + size_t(n_safe[0])]);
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
        const int k_n0 = (b + 2) * B_BLK + k_init;
        w4_n0 = *(const device uint4*)(wq + w_off[0] + k_n0);
#if IS_ROW_MODE == 0
        ws_n0 = float(ws[size_t(b + 2) * size_t(N_TOT) + size_t(n_safe[0])]);
#endif
      }
      if (b + 3 < nb) {
        const int k_n1 = (b + 3) * B_BLK + k_init;
        w4_n1 = *(const device uint4*)(wq + w_off[0] + k_n1);
#if IS_ROW_MODE == 0
        ws_n1 = float(ws[size_t(b + 3) * size_t(N_TOT) + size_t(n_safe[0])]);
#endif
      }
      {
        const int k = b * B_BLK + k_init;
        const char4 c0 = as_type<char4>(w4_c0.x);
        const char4 c1 = as_type<char4>(w4_c0.y);
        const char4 c2 = as_type<char4>(w4_c0.z);
        const char4 c3 = as_type<char4>(w4_c0.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* xp = x_rot + size_t(m) * size_t(K) + k;
          float4 x0, x1, x2, x3;
          if constexpr (sizeof(XT) == 2) {
            const device uint4* xu = (const device uint4*)xp;
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            x0 = float4(as_type<vec<XT, 4>>(u0.xy));
            x1 = float4(as_type<vec<XT, 4>>(u0.zw));
            x2 = float4(as_type<vec<XT, 4>>(u1.xy));
            x3 = float4(as_type<vec<XT, 4>>(u1.zw));
          } else {
            const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
            x0 = float4(xf[0]);
            x1 = float4(xf[1]);
            x2 = float4(xf[2]);
            x3 = float4(xf[3]);
          }
          const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
#if IS_ROW_MODE != 0
          acc[0][m] += d;
#else
          acc[0][m] = fma(d, ws_c0, acc[0][m]);
#endif
        }
      }
      if (b + 1 < nb) {
        const int k1 = (b + 1) * B_BLK + k_init;
        const char4 c0 = as_type<char4>(w4_c1.x);
        const char4 c1 = as_type<char4>(w4_c1.y);
        const char4 c2 = as_type<char4>(w4_c1.z);
        const char4 c3 = as_type<char4>(w4_c1.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
          const device XT* xp = x_rot + size_t(m) * size_t(K) + k1;
          float4 x0, x1, x2, x3;
          if constexpr (sizeof(XT) == 2) {
            const device uint4* xu = (const device uint4*)xp;
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            x0 = float4(as_type<vec<XT, 4>>(u0.xy));
            x1 = float4(as_type<vec<XT, 4>>(u0.zw));
            x2 = float4(as_type<vec<XT, 4>>(u1.xy));
            x3 = float4(as_type<vec<XT, 4>>(u1.zw));
          } else {
            const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
            x0 = float4(xf[0]);
            x1 = float4(xf[1]);
            x2 = float4(xf[2]);
            x3 = float4(xf[3]);
          }
          const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
#if IS_ROW_MODE != 0
          acc[0][m] += d;
#else
          acc[0][m] = fma(d, ws_c1, acc[0][m]);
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
#else
    uint4 w4_cur[RPT];
#if IS_ROW_MODE == 0
    float ws_cur[RPT];
#endif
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
        const int k_nxt = (b + 1) * B_BLK + k_init;
#pragma clang loop unroll(full)
        for (int r = 0; r < RPT; ++r) {
          w4_nxt[r] = *(const device uint4*)(wq + w_off[r] + k_nxt);
#if IS_ROW_MODE == 0
          ws_nxt[r] = float(ws[size_t(b + 1) * size_t(N_TOT) + size_t(n_safe[r])]);
#endif
        }
      }
      const int k = b * B_BLK + k_init;
      if constexpr (BM == 1) {
        const device XT* xp = x_rot + k;
        float4 x0, x1, x2, x3;
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xu = (const device uint4*)xp;
          const uint4 u0 = xu[0];
          const uint4 u1 = xu[1];
          x0 = float4(as_type<vec<XT, 4>>(u0.xy));
          x1 = float4(as_type<vec<XT, 4>>(u0.zw));
          x2 = float4(as_type<vec<XT, 4>>(u1.xy));
          x3 = float4(as_type<vec<XT, 4>>(u1.zw));
        } else {
          const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
          x0 = float4(xf[0]);
          x1 = float4(xf[1]);
          x2 = float4(xf[2]);
          x3 = float4(xf[3]);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < RPT; ++r) {
          const char4 c0 = as_type<char4>(w4_cur[r].x);
          const char4 c1 = as_type<char4>(w4_cur[r].y);
          const char4 c2 = as_type<char4>(w4_cur[r].z);
          const char4 c3 = as_type<char4>(w4_cur[r].w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
          const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
#if IS_ROW_MODE != 0
          acc[r][0] += d;
#else
          acc[r][0] = fma(d, ws_cur[r], acc[r][0]);
#endif
        }
      } else {
#pragma clang loop unroll(full)
        for (int r = 0; r < RPT; ++r) {
          const char4 c0 = as_type<char4>(w4_cur[r].x);
          const char4 c1 = as_type<char4>(w4_cur[r].y);
          const char4 c2 = as_type<char4>(w4_cur[r].z);
          const char4 c3 = as_type<char4>(w4_cur[r].w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
          for (int m = 0; m < BM; ++m) {
            const device XT* xp = x_rot + size_t(m) * size_t(K) + k;
            float4 x0, x1, x2, x3;
            if constexpr (sizeof(XT) == 2) {
              const device uint4* xu = (const device uint4*)xp;
              const uint4 u0 = xu[0];
              const uint4 u1 = xu[1];
              x0 = float4(as_type<vec<XT, 4>>(u0.xy));
              x1 = float4(as_type<vec<XT, 4>>(u0.zw));
              x2 = float4(as_type<vec<XT, 4>>(u1.xy));
              x3 = float4(as_type<vec<XT, 4>>(u1.zw));
            } else {
              const device vec<XT, 4>* xf = (const device vec<XT, 4>*)xp;
              x0 = float4(xf[0]);
              x1 = float4(xf[1]);
              x2 = float4(xf[2]);
              x3 = float4(xf[3]);
            }
            const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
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
#endif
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

  float row_v[BM];
  int row_i[BM];
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    row_v[m] = -INFINITY;
    row_i[m] = VOCAB;
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < RPT; ++r) {
    bool masked = false;
    if (lk == 0 && live_n[r]) {
      if constexpr (HAS_MASK != 0) masked = mask[n_row[r]];
    }
    const bool active = (lk == 0) && live_n[r] && !masked;
#if IS_ROW_MODE != 0
    const float w_scale = active ? float(ws[n_row[r]]) : 0.0f;
#endif
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      if (active) {
#if IS_ROW_MODE != 0
        const float raw_v = float(TY(acc[r][m] * w_scale));
#else
        const float raw_v = float(TY(acc[r][m]));
#endif
        const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (!isnan(cval) && cval != -INFINITY) {
          if (cval > row_v[m] || (cval == row_v[m] && n_row[r] < row_i[m])) {
            row_v[m] = cval;
            row_i[m] = n_row[r];
          }
        }
      }
    }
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

#elif HINT8_STEP == 8

// W8A8 B256F small-M SIMD GEMV (M = 1..16): int8 x int8 -> int32 per 256-block over
// xq [M, K] int8, xs [M, K/256] f32, wq [N, K] int8, ws [K/256, N] f32.
#ifndef GEMV_NSG
#define GEMV_NSG 4
#endif
constexpr int NSG = GEMV_NSG;
constexpr int LPR = 16;
constexpr int ROWS_SG = 2;
constexpr int BN = NSG * ROWS_SG;
static_assert(NSG == 2 || NSG == 4, "GEMV_NSG");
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

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

const int nb = K / 256;
for (int b = 0; b < nb; ++b) {
  const int k = b * 256 + lk * 16;
  const uint4 w4 = *(const device uint4*)(w_row + k);
  const char4 wc0 = as_type<char4>(w4.x);
  const char4 wc1 = as_type<char4>(w4.y);
  const char4 wc2 = as_type<char4>(w4.z);
  const char4 wc3 = as_type<char4>(w4.w);
  const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);

#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    const uint4 x4 = *(const device uint4*)(xq + size_t(m) * size_t(K) + k);
    const char4 xc0 = as_type<char4>(x4.x);
    const char4 xc1 = as_type<char4>(x4.y);
    const char4 xc2 = as_type<char4>(x4.z);
    const char4 xc3 = as_type<char4>(x4.w);
    int32_t d =
        int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
        int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
        int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
        int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(2));
    d += simd_shuffle_xor(d, ushort(4));
    d += simd_shuffle_xor(d, ushort(8));
    const float xs_v = float(xs[size_t(m) * size_t(nb) + size_t(b)]);
    acc[m] = fma(float(d), xs_v * w_scale, acc[m]);
  }
}

if (lk == 0 && live_n) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    y[size_t(m) * size_t(N) + size_t(n)] = TY(acc[m]);
  }
}

#elif HINT8_STEP == 9

// Quantize HINT8 block-256 weight matrix `wq [N, K] int8` + `ws [K/256, N] f32` into
// symmetric Q4-G64 (`[-7..+7]` biased by +8): `wq_q4 [N, K/2] uint8` + `ws_q4 [N, K/64] half`.
const int N = wq_shape[0];
const int K = wq_shape[1];
const int n_g64 = K / 64;
const size_t total_g = size_t(N) * size_t(n_g64);
const size_t idx = size_t(thread_position_in_grid.x);
if (idx >= total_g) return;

const int n = int(idx / size_t(n_g64));
const int g64 = int(idx % size_t(n_g64));
const device uint4* win = (const device uint4*)(wq + size_t(n) * size_t(K) + size_t(g64) * 64u);
const uint4 v0 = win[0];
const uint4 v1 = win[1];
const uint4 v2 = win[2];
const uint4 v3 = win[3];

int max_abs = 0;
const uint4 vs[4] = { v0, v1, v2, v3 };
#pragma clang loop unroll(full)
for (int q = 0; q < 4; ++q) {
  const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const char4 c = as_type<char4>(ws_arr[i]);
    max_abs = metal::max(max_abs, metal::abs(int(c.x)));
    max_abs = metal::max(max_abs, metal::abs(int(c.y)));
    max_abs = metal::max(max_abs, metal::abs(int(c.z)));
    max_abs = metal::max(max_abs, metal::abs(int(c.w)));
  }
}

const float s_blk = float(ws[size_t(g64 >> 2) * size_t(N) + size_t(n)]);
const float s_q4 = (max_abs > 0) ? (float(max_abs) / 7.0f) * s_blk : 0.0f;
const float inv_s = (max_abs > 0) ? (7.0f / float(max_abs)) : 0.0f;
ws_q4[size_t(n) * size_t(n_g64) + size_t(g64)] = half(s_q4);

uint packed_u32[8];
#pragma clang loop unroll(full)
for (int q = 0; q < 4; ++q) {
  const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
#pragma clang loop unroll(full)
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const char4 ca = as_type<char4>(ws_arr[half_idx * 2 + 0]);
    const char4 cb = as_type<char4>(ws_arr[half_idx * 2 + 1]);
    const uint q0 = uint(metal::clamp(int(metal::rint(float(ca.x) * inv_s)), -7, 7) + 8);
    const uint q1 = uint(metal::clamp(int(metal::rint(float(ca.y) * inv_s)), -7, 7) + 8);
    const uint q2 = uint(metal::clamp(int(metal::rint(float(ca.z) * inv_s)), -7, 7) + 8);
    const uint q3 = uint(metal::clamp(int(metal::rint(float(ca.w) * inv_s)), -7, 7) + 8);
    const uint q4 = uint(metal::clamp(int(metal::rint(float(cb.x) * inv_s)), -7, 7) + 8);
    const uint q5 = uint(metal::clamp(int(metal::rint(float(cb.y) * inv_s)), -7, 7) + 8);
    const uint q6 = uint(metal::clamp(int(metal::rint(float(cb.z) * inv_s)), -7, 7) + 8);
    const uint q7 = uint(metal::clamp(int(metal::rint(float(cb.w) * inv_s)), -7, 7) + 8);
    packed_u32[q * 2 + half_idx] =
        q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) |
        (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
  }
}

device uint4* wout = (device uint4*)(wq_q4 + size_t(n) * size_t(K / 2) + size_t(g64) * 32u);
wout[0] = uint4(packed_u32[0], packed_u32[1], packed_u32[2], packed_u32[3]);
wout[1] = uint4(packed_u32[4], packed_u32[5], packed_u32[6], packed_u32[7]);

#elif HINT8_STEP == 10

// Coalesced Q4-G64 LM-head GEMV (uint4 / IEEE-754 0x6400u FP16 bit-trick + half4 FMA) + block argmax.
constexpr int NSG = 8;
constexpr int LPR = 8;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;
static_assert(BM >= 1 && BM <= 16, "BM");

const int K = wq_q4_shape[1] * 2;
const int nb = K / 256;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < VOCAB;
const int n_safe = min(n, VOCAB - 1);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

const device uchar* w_row = wq_q4 + size_t(n_safe) * size_t(K / 2);
const device half* ws_row = ws_q4 + size_t(n_safe) * size_t(ng64);

const ushort4 q4_mask_h = ushort4(0x6400u);
const half4 q4_bias_h = half4(1032.0h);
#define Q4_DECODE8(u_, w_lo_, w_hi_)                                             \
  do {                                                                           \
    const uint uv_ = (u_);                                                       \
    const ushort4 nl_ = ushort4(uv_, uv_ >> 4, uv_ >> 8, uv_ >> 12) & ushort4(0xFu); \
    const ushort4 nh_ = ushort4(uv_ >> 16, uv_ >> 20, uv_ >> 24, uv_ >> 28) & ushort4(0xFu); \
    (w_lo_) = as_type<half4>(nl_ | q4_mask_h) - q4_bias_h;                       \
    (w_hi_) = as_type<half4>(nh_ | q4_mask_h) - q4_bias_h;                       \
  } while (0)

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

if (nb > 0) {
  const int k_init = lk * 32;
  uint4 pw_cur = *(const device uint4*)(w_row + (k_init >> 1));
  float ws_cur = float(ws_row[lk >> 1]);
  for (int b = 0; b < nb; ++b) {
    uint4 pw_nxt = uint4(0);
    float ws_nxt = 0.0f;
    if (b + 1 < nb) {
      const int k_nxt = (b + 1) * 256 + lk * 32;
      pw_nxt = *(const device uint4*)(w_row + (k_nxt >> 1));
      ws_nxt = float(ws_row[(b + 1) * 4 + (lk >> 1)]);
    }
    half4 w0, w1, w2, w3, w4, w5, w6, w7;
    Q4_DECODE8(pw_cur.x, w0, w1);
    Q4_DECODE8(pw_cur.y, w2, w3);
    Q4_DECODE8(pw_cur.z, w4, w5);
    Q4_DECODE8(pw_cur.w, w6, w7);
    const int k = b * 256 + lk * 32;
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + k);
      half4 ha = w0 * half4(xp[0]);
      ha = fma(w1, half4(xp[1]), ha);
      ha = fma(w2, half4(xp[2]), ha);
      ha = fma(w3, half4(xp[3]), ha);
      ha = fma(w4, half4(xp[4]), ha);
      ha = fma(w5, half4(xp[5]), ha);
      ha = fma(w6, half4(xp[6]), ha);
      ha = fma(w7, half4(xp[7]), ha);
      const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
      acc[m] = fma(d, ws_cur, acc[m]);
    }
    pw_cur = pw_nxt;
    ws_cur = ws_nxt;
  }
}
#undef Q4_DECODE8

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < ushort(LPR); off <<= 1) {
    acc[m] += simd_shuffle_xor(acc[m], off);
  }
}

float row_v[BM];
int row_i[BM];
bool masked = false;
if (lk == 0 && live_n) {
  if constexpr (HAS_MASK != 0) masked = mask[n];
}
const bool active = (lk == 0) && live_n && !masked;
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
  float val = -INFINITY;
  int idx = VOCAB;
  if (active) {
    const float raw_v = float(TY(acc[m]));
    const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
    if (!isnan(cval) && cval != -INFINITY) {
      val = cval;
      idx = n;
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
  const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
  out_v[at] = gmx;
  out_i[at] = gid;
}

#elif HINT8_STEP == 11

// Fused SwiGLU + splitmix64 + FWHT256 + HINT8 block-256 GEMV for shared expert (K == 512, M = 1..4).
// Inputs: x_gu [BM, 1024] XT, wq [N, 512] int8, ws [2, N] f32 -> Output: y [BM, N] TY.
// Grid: (ceil(N / 8) * 128, 1, 1), TG: (128, 1, 1).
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

#define TNX_FWHT256(v_, off_, lane_)                                                        \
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
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)

constexpr int NSG = 4;
constexpr int LPR = 16;
constexpr int ROWS_SG = 2;
constexpr int BN = NSG * ROWS_SG;
static_assert(BM >= 1 && BM <= 4, "BM");
static_assert(K == 512, "K=512");

const int N = wq_shape[0];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup bfloat x_rot_tg[BM * 512] __attribute__((aligned(16)));
if (sgi < 2u) {
  const int k0 = int(sgi) * 256 + int(lane) * 8;
  float sgn[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    TNX_SPLITMIX_SIGN(k0 + r, sgn[r]);
    TNX_SPLITMIX_SIGN(k0 + 4 + r, sgn[4 + r]);
  }
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    const size_t base = size_t(m) * 1024u;
    const vec<XT, 4> g0 = *(const device vec<XT, 4>*)(x_gu + base + size_t(k0));
    const vec<XT, 4> g1 = *(const device vec<XT, 4>*)(x_gu + base + size_t(k0) + 4u);
    const vec<XT, 4> u0 = *(const device vec<XT, 4>*)(x_gu + base + 512u + size_t(k0));
    const vec<XT, 4> u1 = *(const device vec<XT, 4>*)(x_gu + base + 512u + size_t(k0) + 4u);
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float gv0 = float(g0[r]);
      const float gv1 = float(g1[r]);
      const float sw0 = (gv0 / (1.0f + metal::exp(-gv0))) * float(u0[r]);
      const float sw1 = (gv1 / (1.0f + metal::exp(-gv1))) * float(u1[r]);
      v[r] = sw0 * sgn[r];
      v[4 + r] = sw1 * sgn[4 + r];
    }
    TNX_FWHT256(v, 0, lane);
    *(threadgroup vec<bfloat, 4>*)(x_rot_tg + size_t(m) * 512u + size_t(k0)) = vec<bfloat, 4>(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
    *(threadgroup vec<bfloat, 4>*)(x_rot_tg + size_t(m) * 512u + size_t(k0) + 4u) = vec<bfloat, 4>(bfloat(v[4]), bfloat(v[5]), bfloat(v[6]), bfloat(v[7]));
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);
const device int8_t* w_row = wq + size_t(n_safe) * 512u;

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

#pragma clang loop unroll(full)
for (int b = 0; b < 2; ++b) {
  const int k = b * 256 + lk * 16;
  const uint4 w4 = *(const device uint4*)(w_row + k);
  const char4 c0 = as_type<char4>(w4.x);
  const char4 c1 = as_type<char4>(w4.y);
  const char4 c2 = as_type<char4>(w4.z);
  const char4 c3 = as_type<char4>(w4.w);
  const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
  const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
  const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
  const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
  const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    const threadgroup vec<bfloat, 4>* xp = (const threadgroup vec<bfloat, 4>*)(x_rot_tg + size_t(m) * 512u + size_t(k));
    const float d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
    acc[m] = fma(d, w_scale, acc[m]);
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
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    y[size_t(m) * size_t(N) + size_t(n)] = TY(acc[m]);
  }
}

#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256

#elif HINT8_STEP == 12

// Pass 1 of fused Q4-G64 Top-K + LogSumExp (M = 1..16, TOPK = 1..8).
// Outputs: out_v [BM, NUM_TGS, TOPK] f32, out_i [BM, NUM_TGS, TOPK] i32,
//          out_max [BM, NUM_TGS] f32, out_sum [BM, NUM_TGS] f32.
constexpr int NSG = 8;
constexpr int LPR = 8;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;
static_assert(BM >= 1 && BM <= 16, "BM");
static_assert(TOPK >= 1 && TOPK <= 8, "TOPK");

const int K = wq_q4_shape[1] * 2;
const int nb = K / 256;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < VOCAB;
const int n_safe = min(n, VOCAB - 1);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

const device uchar* w_row = wq_q4 + size_t(n_safe) * size_t(K / 2);
const device half* ws_row = ws_q4 + size_t(n_safe) * size_t(ng64);

const ushort4 q4_mask_h = ushort4(0x6400u);
const half4 q4_bias_h = half4(1032.0h);
#define Q4_DECODE8(u_, w_lo_, w_hi_)                                             \
  do {                                                                           \
    const uint uv_ = (u_);                                                       \
    const ushort4 nl_ = ushort4(uv_, uv_ >> 4, uv_ >> 8, uv_ >> 12) & ushort4(0xFu); \
    const ushort4 nh_ = ushort4(uv_ >> 16, uv_ >> 20, uv_ >> 24, uv_ >> 28) & ushort4(0xFu); \
    (w_lo_) = as_type<half4>(nl_ | q4_mask_h) - q4_bias_h;                       \
    (w_hi_) = as_type<half4>(nh_ | q4_mask_h) - q4_bias_h;                       \
  } while (0)

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

if (nb > 0) {
  const int k_init = lk * 32;
  uint4 pw_cur = *(const device uint4*)(w_row + (k_init >> 1));
  float ws_cur = float(ws_row[lk >> 1]);
  for (int b = 0; b < nb; ++b) {
    uint4 pw_nxt = uint4(0);
    float ws_nxt = 0.0f;
    if (b + 1 < nb) {
      const int k_nxt = (b + 1) * 256 + lk * 32;
      pw_nxt = *(const device uint4*)(w_row + (k_nxt >> 1));
      ws_nxt = float(ws_row[(b + 1) * 4 + (lk >> 1)]);
    }
    half4 w0, w1, w2, w3, w4, w5, w6, w7;
    Q4_DECODE8(pw_cur.x, w0, w1);
    Q4_DECODE8(pw_cur.y, w2, w3);
    Q4_DECODE8(pw_cur.z, w4, w5);
    Q4_DECODE8(pw_cur.w, w6, w7);
    const int k = b * 256 + lk * 32;
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + k);
      half4 ha = w0 * half4(xp[0]);
      ha = fma(w1, half4(xp[1]), ha);
      ha = fma(w2, half4(xp[2]), ha);
      ha = fma(w3, half4(xp[3]), ha);
      ha = fma(w4, half4(xp[4]), ha);
      ha = fma(w5, half4(xp[5]), ha);
      ha = fma(w6, half4(xp[6]), ha);
      ha = fma(w7, half4(xp[7]), ha);
      const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
      acc[m] = fma(d, ws_cur, acc[m]);
    }
    pw_cur = pw_nxt;
    ws_cur = ws_nxt;
  }
}
#undef Q4_DECODE8

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < ushort(LPR); off <<= 1) {
    acc[m] += simd_shuffle_xor(acc[m], off);
  }
}

bool masked = false;
if (lk == 0 && live_n) {
  if constexpr (HAS_MASK != 0) masked = mask[n];
}
const bool active = (lk == 0) && live_n && !masked;
const int tg_row = int(sgi) * ROWS_SG + row_in_sg;

threadgroup float tg_v[BM * 32];
threadgroup int tg_i[BM * 32];
if (lk == 0) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    float val = -INFINITY;
    int idx = VOCAB;
    if (active) {
      const float raw_v = float(TY(acc[m]));
      const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
      if (!isnan(cval) && cval != -INFINITY) {
        val = cval;
        idx = n;
      }
    }
    tg_v[m * 32 + tg_row] = val;
    tg_i[m * 32 + tg_row] = idx;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int m = int(sgi); m < BM; m += NSG) {
  float v = tg_v[m * 32 + int(lane)];
  int id = tg_i[m * 32 + int(lane)];
  const float bmax = simd_max(v);
  const float term = (v > -INFINITY && bmax > -INFINITY) ? metal::exp(v - bmax) : 0.0f;
  const float bsum = simd_sum(term);
  const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
  if (lane == 0u) {
    out_max[ms_idx] = bmax;
    out_sum[ms_idx] = bsum;
  }
  const size_t base_k = ms_idx * size_t(TOPK);
#pragma clang loop unroll(full)
  for (int r = 0; r < TOPK; ++r) {
    const float best = simd_max(v);
    const uint win = simd_min((v == best) ? lane : 64u);
    const int bid = simd_shuffle(id, ushort(win & 31u));
    if (lane == 0u) {
      out_v[base_k + size_t(r)] = best;
      out_i[base_k + size_t(r)] = bid;
    }
    if (lane == win) {
      v = -INFINITY;
      id = VOCAB;
    }
  }
}

#elif HINT8_STEP == 13

// Pass 2 of fused Q4-G64 Top-K + LogSumExp: merges NUM_TGS blocks -> top_ids [BM, TOPK], top_lps [BM, TOPK].
// Grid: (256, BM, 1), TG: (256, 1, 1).
static_assert(TOPK >= 1 && TOPK <= 8, "TOPK");
const uint m = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;

float lv[TOPK];
int li[TOPK];
#pragma clang loop unroll(full)
for (int j = 0; j < TOPK; ++j) {
  lv[j] = -INFINITY;
  li[j] = VOCAB;
}
float cur_m = -INFINITY;
float cur_s = 0.0f;

const size_t row_off = size_t(m) * size_t(NUM_TGS);
for (uint col = tid; col < uint(NUM_TGS); col += 256u) {
  const size_t ms_idx = row_off + size_t(col);
  const float bm = out_max[ms_idx];
  const float bs = out_sum[ms_idx];
  if (bm > -INFINITY && bs > 0.0f) {
    if (cur_m == -INFINITY) {
      cur_m = bm;
      cur_s = bs;
    } else if (bm > cur_m) {
      cur_s = cur_s * metal::exp(cur_m - bm) + bs;
      cur_m = bm;
    } else {
      cur_s += bs * metal::exp(bm - cur_m);
    }
  }

  const size_t base_k = ms_idx * size_t(TOPK);
#pragma clang loop unroll(full)
  for (int r = 0; r < TOPK; ++r) {
    float c = out_v[base_k + size_t(r)];
    int ci = out_i[base_k + size_t(r)];
    if (!(c > lv[TOPK - 1] || (c == lv[TOPK - 1] && ci < li[TOPK - 1]))) break;
#pragma clang loop unroll(full)
    for (int j = 0; j < TOPK; ++j) {
      const bool gt = (c > lv[j]) || (c == lv[j] && ci < li[j]);
      const float tv = lv[j];
      const int ti = li[j];
      lv[j] = gt ? c : tv;
      li[j] = gt ? ci : ti;
      c = gt ? tv : c;
      ci = gt ? ti : ci;
    }
  }
}

const float sg_m = simd_max(cur_m);
const float sg_s = simd_sum((cur_m > -INFINITY && sg_m > -INFINITY) ? (cur_s * metal::exp(cur_m - sg_m)) : 0.0f);
threadgroup float tg_m[8];
threadgroup float tg_s[8];
if (lane == 0u) {
  tg_m[sgi] = sg_m;
  tg_s[sgi] = sg_s;
}

threadgroup float sv[8 * TOPK];
threadgroup int si[8 * TOPK];
#pragma clang loop unroll(full)
for (int r = 0; r < TOPK; ++r) {
  const float best = simd_max(lv[0]);
  const uint best_idu = simd_min((lv[0] == best) ? uint(li[0]) : 0xFFFFFFFFu);
  const uint win = simd_min((lv[0] == best && uint(li[0]) == best_idu) ? lane : 64u);
  if (lane == 0u) {
    sv[sgi * uint(TOPK) + uint(r)] = best;
    si[sgi * uint(TOPK) + uint(r)] = int(best_idu);
  }
  if (lane == win) {
    for (int j = 0; j + 1 < TOPK; ++j) {
      lv[j] = lv[j + 1];
      li[j] = li[j + 1];
    }
    lv[TOPK - 1] = -INFINITY;
    li[TOPK - 1] = VOCAB;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sgi != 0u) return;

const float tm = (lane < 8u) ? tg_m[lane] : -INFINITY;
const float ts = (lane < 8u) ? tg_s[lane] : 0.0f;
const float gm = simd_max(tm);
const float gs = simd_sum((tm > -INFINITY && gm > -INFINITY) ? (ts * metal::exp(tm - gm)) : 0.0f);
const float lse = (gm > -INFINITY && gs > 0.0f) ? (gm + metal::log(gs)) : 0.0f;

#pragma clang loop unroll(full)
for (int j = 0; j < TOPK; ++j) {
  lv[j] = (lane < 8u) ? sv[lane * uint(TOPK) + uint(j)] : -INFINITY;
  li[j] = (lane < 8u) ? si[lane * uint(TOPK) + uint(j)] : VOCAB;
}
#pragma clang loop unroll(full)
for (int r = 0; r < TOPK; ++r) {
  const float best = simd_max(lv[0]);
  const uint best_idu = simd_min((lv[0] == best) ? uint(li[0]) : 0xFFFFFFFFu);
  const uint win = simd_min((lv[0] == best && uint(li[0]) == best_idu) ? lane : 64u);
  if (lane == 0u) {
    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
    top_ids[out_at] = (best > -INFINITY && gm > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
    top_lps[out_at] = (best > -INFINITY && gm > -INFINITY) ? (best - lse) : -INFINITY;
  }
  if (lane == win) {
    for (int j = 0; j + 1 < TOPK; ++j) {
      lv[j] = lv[j + 1];
      li[j] = li[j + 1];
    }
    lv[TOPK - 1] = -INFINITY;
    li[TOPK - 1] = VOCAB;
  }
}

#elif HINT8_STEP == 14

// Quantize HINT8 block-256 weight matrix `wq [N, K] int8` + `ws [K/256, N] f32` into
// affine Q2-G64 (`0..3` per 2 bits): `wq_q2 [N, K/4] uint8` + `ws_q2 [N, K/64] half` + `wb_q2 [N, K/64] half`.
const int N = wq_shape[0];
const int K = wq_shape[1];
const int n_g64 = K / 64;
const size_t total_g = size_t(N) * size_t(n_g64);
const size_t idx = size_t(thread_position_in_grid.x);
if (idx >= total_g) return;

const int n = int(idx / size_t(n_g64));
const int g64 = int(idx % size_t(n_g64));
const device uint4* win = (const device uint4*)(wq + size_t(n) * size_t(K) + size_t(g64) * 64u);
const uint4 v0 = win[0];
const uint4 v1 = win[1];
const uint4 v2 = win[2];
const uint4 v3 = win[3];

int cmin = 127;
int cmax = -128;
const uint4 vs[4] = { v0, v1, v2, v3 };
#pragma clang loop unroll(full)
for (int q = 0; q < 4; ++q) {
  const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const char4 c = as_type<char4>(ws_arr[i]);
    cmin = metal::min(cmin, metal::min(metal::min(int(c.x), int(c.y)), metal::min(int(c.z), int(c.w))));
    cmax = metal::max(cmax, metal::max(metal::max(int(c.x), int(c.y)), metal::max(int(c.z), int(c.w))));
  }
}

const float s_blk = float(ws[size_t(g64 >> 2) * size_t(N) + size_t(n)]);
const float w0 = float(cmin) * s_blk;
const float w1 = float(cmax) * s_blk;
const float w_min = metal::min(w0, w1);
const float w_max = metal::max(w0, w1);
const float span = w_max - w_min;
const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);
const half qb_h = half(w_min);
ws_q2[idx] = qs_h;
wb_q2[idx] = qb_h;

const float qs_f = float(qs_h);
const float qb_f = float(qb_h);
const float inv_s = (qs_f > 0.0f) ? (1.0f / qs_f) : 0.0f;

uint packed[4];
#pragma clang loop unroll(full)
for (int q = 0; q < 4; ++q) {
  const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
  uint p = 0u;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const char4 c = as_type<char4>(ws_arr[i]);
    const uint q0 = uint(metal::clamp(int(metal::rint((float(c.x) * s_blk - qb_f) * inv_s)), 0, 3));
    const uint q1 = uint(metal::clamp(int(metal::rint((float(c.y) * s_blk - qb_f) * inv_s)), 0, 3));
    const uint q2 = uint(metal::clamp(int(metal::rint((float(c.z) * s_blk - qb_f) * inv_s)), 0, 3));
    const uint q3 = uint(metal::clamp(int(metal::rint((float(c.w) * s_blk - qb_f) * inv_s)), 0, 3));
    const uint byte_v = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
    p |= (byte_v << (i * 8));
  }
  packed[q] = p;
}

*(device uint4*)(wq_q2 + size_t(n) * size_t(K / 4) + size_t(g64) * 16u) = uint4(packed[0], packed[1], packed[2], packed[3]);

#elif HINT8_STEP == 15

// Pass 1 of Coarse-to-Fine Q2-G64 Top-32 + HINT8 rerank (or fast no-rerank argmax):
// Coalesced LPR=8 scan over Q2-G64 (wq_q2 [N, K/4], ws_q2 [N, K/64], wb_q2 [N, K/64]) with
// BN=128 rows/TG (4 passes of 32 rows), optional TG SRAM staging of x_rot (BM<=3, K<=2048) and
// TG-precomputed x_sum64[BM][32] (K<=2048).
// Outputs:
//   NEED_LSE != 0: out_v [BM, NUM_TGS, TOP_K_P1] f32, out_i [BM, NUM_TGS, TOP_K_P1] i32,
//                  out_max [BM, NUM_TGS] f32, out_sum [BM, NUM_TGS] f32.
//   NEED_LSE == 0: out_v [BM, NUM_TGS, TOP_K_P1] f32 (or [BM, NUM_TGS] when TOP_K_P1==1),
//                  out_i [BM, NUM_TGS, TOP_K_P1] i32.
#ifndef NEED_LSE
#define NEED_LSE 1
#endif
#ifndef TOP_K_P1_IS_1
#define TOP_K_P1_IS_1 0
#endif
#ifndef STAGE_X
#define STAGE_X 0
#endif
#ifndef SUM64_TG
#define SUM64_TG 0
#endif
#ifndef Q2_WIDE_M
#define Q2_WIDE_M 0
#endif
#ifndef Q2_WIDE_NAX
#define Q2_WIDE_NAX 0
#endif
#ifndef Q2_WIDE_NAX_SMALLM
#define Q2_WIDE_NAX_SMALLM 0
#endif
#ifndef Q2_WIDE_NAX_M128
#define Q2_WIDE_NAX_M128 0
#endif
#ifndef Q2_WIDE_NAX_M128_BN64
#define Q2_WIDE_NAX_M128_BN64 0
#endif
#ifndef Q2_WIDE_NAX_I8
#define Q2_WIDE_NAX_I8 0
#endif
#ifndef Q2_WIDE_NAX_I8_M128
#define Q2_WIDE_NAX_I8_M128 0
#endif
#ifndef MAX_TILES
#define MAX_TILES 4
#endif
#ifndef WIDE_REG_W
#define WIDE_REG_W 0
#endif

#if Q2_WIDE_NAX_I8_M128 != 0

// NAX W2A8 INT8 weight-stationary BM=128 BN=64 wide-M (M > 64) Q2-G64 Pass 1 scan (opt-in via TNX_Q2_WIDE_NAX_I8_M128=1):
//   NSG = 4 simdgroups (128 threads), BN_SG = 16 rows/SG -> BN = 64 rows/TG (NUM_TGS = ceil(VOCAB / 64)).
//   Exact algebraic identity on the unchanged 151.6 MB Q2-G64 tensors (W = s*q2 + b, q2 in {0,1,2,3}):
//     W = (0.5*s) * (2*q2 - 3) + (b + 1.5*s), where w_i8 = 2*q2 - 3 in {-3, -1, +1, +3}.
//   Each SG independently cooperates 2 lanes/row to unpack its 16 x 64 Q2-G64 weight group directly to
//   signed int8 {-3,-1,+1,+3} in TG SRAM `w_sg[16][80]` (5,120 B, 16B-aligned, conflict-free for uint4 stores)
//   + `sb_sg[16]` half2(s, b + 1.5*s) (256 B) = 5,376 B (5.25 KB <= 12 KB -> high TG residency in 32 KB),
//   multiplies up to 8 x 16 = 128 rows of `xq [M, K]` (int8) on M5 Ultra's 236 TOP/s INT8 NAX
//   `matmul2d(16, 16, 64, transpose_right=true, multiply)` (`execution_simdgroup`, CAP=8, 8 tiles x 8 = 64
//   FP32 acc regs/lane + 8 int32 ct_d regs -> zero spill, ZERO cross-SG barriers in K loop, 2x fewer Q2
//   weight reads & unpacks at M=128/256 vs CHUNK_M=64!), and folds per-group into FP32 `acc`:
//     acc = fma(float(d_i32), (0.5*xs) * s, fma(xsum, b + 1.5*s, acc)).
//   After the K loop for an M-chunk (up to 128 rows), `tg_sram` is aliased to 4 x (16 x 16) float score tiles
//   (4,096 B <= 5,376 B) and reduced across all 64 cols/row in fixed c32=0..1 order.
//   Fixed g=0..ng64-1 and c32=0..1 order, zero atomics -> 0-ULP bit-for-bit deterministic on repeat.
constexpr int NSG = 4;
constexpr int BN_SG = 16;
constexpr int BN = NSG * BN_SG;
constexpr int BK = 64;
constexpr int W_STRIDE = 80; // 80 B/row: 16B-aligned & conflict-free for uint4 writes
constexpr int CAP = (16 * BN_SG) / 32;
constexpr int CHUNK_M = 128;
static_assert(CAP == 8, "Q2_WIDE_NAX_I8_M128 CAP");
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 16, "TOP_K_P1");

const int M = xq_shape[0];
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane >> 1);
const int half_k = int(lane & 1u);
const bool is_sb_lane = (half_k == 0);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n_sg = n0 + int(sgi) * BN_SG;
const int n_row = n_sg + row_in_sg;
const bool live_row = (n_row < VOCAB);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

// Shared 5.25 KB TG SRAM:
//   K-loop: 4 x (16 x 80 int8) = 5,120 B + 4 x (16 half2) = 256 B => 5,376 B (5.25 KB).
//   Epilogue: aliased to 4 x (16 x 16 float) = 4,096 B <= 5,376 B.
constexpr int W_TG_U4 = NSG * BN_SG * (W_STRIDE / 16);
constexpr int SB_TG_U4 = (NSG * BN_SG * 4) / 16;
threadgroup uint4 tg_sram[W_TG_U4 + SB_TG_U4];
static_assert(sizeof(tg_sram) >= size_t(NSG) * 16u * size_t(BN_SG) * sizeof(float), "tg_sram epilogue");
threadgroup int8_t* w_sg = (threadgroup int8_t*)tg_sram + int(sgi) * (BN_SG * W_STRIDE);
threadgroup int8_t* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
threadgroup half2* sb_sg = (threadgroup half2*)(tg_sram + W_TG_U4) + int(sgi) * BN_SG;
threadgroup float* scores_all = (threadgroup float*)tg_sram;
threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

// Branchless 2-bit -> symmetric signed int8 {-3, -1, +1, +3} (= 2*q2 - 3) unpacker (4 weights/byte).
#define Q2_I8_UNPACK4(b_)                                                                 \
  ((((((uint(b_) & 0x33u) * 0x2002u) & 0x00060006u) |                                     \
     (((uint(b_) & 0xCCu) * 0x00080080u) & 0x06000600u)) + 0x7D7D7D7Du) ^ 0x80808080u)
#define Q2_I8_UNPACK16(u_)                                                                \
  uint4(                                                                                  \
      Q2_I8_UNPACK4((u_) & 0xFFu),                                                        \
      Q2_I8_UNPACK4(((u_) >> 8) & 0xFFu),                                                 \
      Q2_I8_UNPACK4(((u_) >> 16) & 0xFFu),                                                \
      Q2_I8_UNPACK4(((u_) >> 24) & 0xFFu))

const device uchar* w_row = live_row ? (wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
const device float2* xs_sum_f2 = (const device float2*)xs_sum;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN_SG, BK, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_ref(
    (device int8_t*)xq,
    dextents<int32_t, 2>(BK, min(16, M)),
    array<int32_t, 2>({1, K}));
tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
    w_sg,
    dextents<int32_t, 2>(BK, BN_SG),
    array<int32_t, 2>({1, W_STRIDE}));
auto ct_d = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), int32_t>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_d, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));
const bool any_over = simd_any(over);

#define Q2_I8_M128_FOLD_TILE(ACC_, ROWS_T_, XS_BASE_)                                            \
  do {                                                                                           \
    if (all_held) {                                                                              \
      _Pragma("clang loop unroll(full)")                                                         \
      TNX_FOR_ALL_IN(CAP, ct_d, i_, r_, c_) {                                                    \
        const float2 xs_ = (r_ < (ROWS_T_)) ? (XS_BASE_)[r_] : float2(0.0f);                     \
        const half2 sb_ = sb_sg[c_];                                                             \
        (ACC_)[i_] = metal::fma(                                                                 \
            float(ct_d[i_]), xs_.x * float(sb_.x), metal::fma(xs_.y, float(sb_.y), (ACC_)[i_])); \
      }                                                                                          \
    } else {                                                                                     \
      _Pragma("clang loop unroll(full)")                                                         \
      TNX_FOR_HELD_IN(hm, CAP, ct_d, i_, r_, c_) {                                               \
        const float2 xs_ = (r_ < (ROWS_T_)) ? (XS_BASE_)[r_] : float2(0.0f);                     \
        const half2 sb_ = sb_sg[c_];                                                             \
        (ACC_)[i_] = metal::fma(                                                                 \
            float(ct_d[i_]), xs_.x * float(sb_.x), metal::fma(xs_.y, float(sb_.y), (ACC_)[i_])); \
      }                                                                                          \
    }                                                                                            \
  } while (0)

#define Q2_I8_M128_STORE_TILE(ACC_)                                    \
  do {                                                                 \
    if (over) {                                                        \
      TNX_FOR_HELD(ct_d, i_, r_, c_) {                                 \
        scores_sg[r_ * BN_SG + c_] = TNX_NAN;                          \
      }                                                                \
    } else if (all_held) {                                             \
      _Pragma("clang loop unroll(full)")                               \
      TNX_FOR_ALL_IN(CAP, ct_d, i_, r_, c_) {                          \
        scores_sg[r_ * BN_SG + c_] = (ACC_)[i_];                       \
      }                                                                \
    } else {                                                           \
      _Pragma("clang loop unroll(full)")                               \
      TNX_FOR_HELD_IN(hm, CAP, ct_d, i_, r_, c_) {                     \
        scores_sg[r_ * BN_SG + c_] = (ACC_)[i_];                       \
      }                                                                \
    }                                                                  \
  } while (0)

float acc0[CAP];
float acc1[CAP];
float acc2[CAP];
float acc3[CAP];
float acc4[CAP];
float acc5[CAP];
float acc6[CAP];
float acc7[CAP];

for (int m_chunk = 0; m_chunk < M; m_chunk += CHUNK_M) {
  const int rows_chunk = min(CHUNK_M, M - m_chunk);
  const int n_tiles = (rows_chunk + 15) / 16;
  const int rows0 = min(16, rows_chunk);
  const int rows1 = max(0, min(16, rows_chunk - 16));
  const int rows2 = max(0, min(16, rows_chunk - 32));
  const int rows3 = max(0, min(16, rows_chunk - 48));
  const int rows4 = max(0, min(16, rows_chunk - 64));
  const int rows5 = max(0, min(16, rows_chunk - 80));
  const int rows6 = max(0, min(16, rows_chunk - 96));
  const int rows7 = max(0, min(16, rows_chunk - 112));

#pragma clang loop unroll(full)
  for (short ai = 0; ai < CAP; ++ai) acc0[ai] = 0.0f;
  if (n_tiles > 1) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc1[ai] = 0.0f;
  }
  if (n_tiles > 2) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc2[ai] = 0.0f;
  }
  if (n_tiles > 3) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc3[ai] = 0.0f;
  }
  if (n_tiles > 4) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc4[ai] = 0.0f;
  }
  if (n_tiles > 5) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc5[ai] = 0.0f;
  }
  if (n_tiles > 6) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc6[ai] = 0.0f;
  }
  if (n_tiles > 7) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc7[ai] = 0.0f;
  }

  const device int8_t* xq_p0 = (const device int8_t*)xq + size_t(m_chunk) * size_t(K);
  const device int8_t* xq_p1 = xq_p0 + size_t(16) * size_t(K);
  const device int8_t* xq_p2 = xq_p0 + size_t(32) * size_t(K);
  const device int8_t* xq_p3 = xq_p0 + size_t(48) * size_t(K);
  const device int8_t* xq_p4 = xq_p0 + size_t(64) * size_t(K);
  const device int8_t* xq_p5 = xq_p0 + size_t(80) * size_t(K);
  const device int8_t* xq_p6 = xq_p0 + size_t(96) * size_t(K);
  const device int8_t* xq_p7 = xq_p0 + size_t(112) * size_t(K);

  uint2 pw_cur = live_row ? *(const device uint2*)(w_row) : uint2(0);
  half qs_cur = (live_row && is_sb_lane) ? ws_q2[sb_row_off] : 0.0h;
  half qb_cur = (live_row && is_sb_lane) ? wb_q2[sb_row_off] : 0.0h;

  for (int g = 0; g < ng64; ++g) {
    uint2 pw_nxt = uint2(0);
    half qs_nxt = 0.0h;
    half qb_nxt = 0.0h;
    const int g_nxt = g + 1;
    if (g_nxt < ng64 && live_row) {
      pw_nxt = *(const device uint2*)(w_row + size_t(g_nxt) * 16u);
      if (is_sb_lane) {
        qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
        qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
      }
    }

    if (live_row) {
      *(threadgroup uint4*)(w_dst + 0)  = Q2_I8_UNPACK16(pw_cur.x);
      *(threadgroup uint4*)(w_dst + 16) = Q2_I8_UNPACK16(pw_cur.y);
      if (is_sb_lane) {
        sb_sg[row_in_sg] = half2(qs_cur, half(metal::fma(1.5f, float(qs_cur), float(qb_cur))));
      }
    } else {
      *(threadgroup uint4*)(w_dst + 0)  = uint4(0);
      *(threadgroup uint4*)(w_dst + 16) = uint4(0);
      if (is_sb_lane) {
        sb_sg[row_in_sg] = half2(0.0h, 0.0h);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t k_off = size_t(g) * 64u;
    const device float2* xs_g = xs_sum_f2 + size_t(g) * size_t(M) + size_t(m_chunk);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA0(
        (device int8_t*)(xq_p0 + k_off),
        dextents<int32_t, 2>(BK, rows0),
        array<int32_t, 2>({1, K}));
    gemm_op.run(tA0, tB, ct_d);
    Q2_I8_M128_FOLD_TILE(acc0, rows0, xs_g);

    if (n_tiles > 1) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA1(
          (device int8_t*)(xq_p1 + k_off),
          dextents<int32_t, 2>(BK, rows1),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA1, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc1, rows1, xs_g + 16);
    }
    if (n_tiles > 2) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA2(
          (device int8_t*)(xq_p2 + k_off),
          dextents<int32_t, 2>(BK, rows2),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA2, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc2, rows2, xs_g + 32);
    }
    if (n_tiles > 3) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA3(
          (device int8_t*)(xq_p3 + k_off),
          dextents<int32_t, 2>(BK, rows3),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA3, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc3, rows3, xs_g + 48);
    }
    if (n_tiles > 4) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA4(
          (device int8_t*)(xq_p4 + k_off),
          dextents<int32_t, 2>(BK, rows4),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA4, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc4, rows4, xs_g + 64);
    }
    if (n_tiles > 5) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA5(
          (device int8_t*)(xq_p5 + k_off),
          dextents<int32_t, 2>(BK, rows5),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA5, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc5, rows5, xs_g + 80);
    }
    if (n_tiles > 6) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA6(
          (device int8_t*)(xq_p6 + k_off),
          dextents<int32_t, 2>(BK, rows6),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA6, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc6, rows6, xs_g + 96);
    }
    if (n_tiles > 7) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA7(
          (device int8_t*)(xq_p7 + k_off),
          dextents<int32_t, 2>(BK, rows7),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA7, tB, ct_d);
      Q2_I8_M128_FOLD_TILE(acc7, rows7, xs_g + 112);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    pw_cur = pw_nxt;
    qs_cur = qs_nxt;
    qb_cur = qb_nxt;
  }

  // Epilogue: store each 16x16 float tile into aliased tg_sram (4 x 16x16 = 4,096 B <= 5,376 B)
  // and reduce across all 64 cols/row in fixed c32 = 0..1 order.
  for (int t = 0; t < n_tiles; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      Q2_I8_M128_STORE_TILE(acc0);
    } else if (t == 1) {
      Q2_I8_M128_STORE_TILE(acc1);
    } else if (t == 2) {
      Q2_I8_M128_STORE_TILE(acc2);
    } else if (t == 3) {
      Q2_I8_M128_STORE_TILE(acc3);
    } else if (t == 4) {
      Q2_I8_M128_STORE_TILE(acc4);
    } else if (t == 5) {
      Q2_I8_M128_STORE_TILE(acc5);
    } else if (t == 6) {
      Q2_I8_M128_STORE_TILE(acc6);
    } else {
      Q2_I8_M128_STORE_TILE(acc7);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_t = m_chunk + t * 16;
    const int rows_t = min(16, M - m_t);
    for (int r = int(sgi); r < rows_t; r += NSG) {
      const int m_row = m_t + r;
      const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
      float best_v = -INFINITY;
      int best_i = VOCAB;
#pragma clang loop unroll(full)
      for (int c32 = 0; c32 < 2; ++c32) {
        const int sg_c = c32 * 2 + int(lane >> 4);
        const int local_col = int(lane & 15u);
        const int col_n = n0 + c32 * 32 + int(lane);
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              if (cval > best_v || (cval == best_v && col_n < best_i)) {
                best_v = cval;
                best_i = col_n;
              }
            }
          }
        }
      }
      const float pmax = simd_max(best_v);
      const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
      if (lane == 0u) {
        out_v[ms_idx] = any_over ? TNX_NAN : pmax;
        out_i[ms_idx] = (!any_over && metal::isfinite(pmax)) ? int(pidu) : VOCAB;
      }
#else
      float top_v = -INFINITY;
      int top_i = VOCAB;
#if NEED_LSE != 0
      float acc_max = -INFINITY;
      float acc_sum = 0.0f;
#endif
#pragma clang loop unroll(full)
      for (int c32 = 0; c32 < 2; ++c32) {
        const int sg_c = c32 * 2 + int(lane >> 4);
        const int local_col = int(lane & 15u);
        const int col_n = n0 + c32 * 32 + int(lane);
        float val = -INFINITY;
        int idx = VOCAB;
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              val = cval;
              idx = col_n;
            }
          }
        }
#if NEED_LSE != 0
        {
          const float lmax = simd_max(val);
          const float lsum = simd_sum((metal::isfinite(val) && metal::isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
          if (metal::isfinite(lmax) && lsum > 0.0f) {
            if (acc_max == -INFINITY) {
              acc_max = lmax;
              acc_sum = lsum;
            } else if (lmax > acc_max) {
              acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
              acc_max = lmax;
            } else {
              acc_sum += lsum * metal::exp(lmax - acc_max);
            }
          }
        }
#endif
        if (c32 == 0) {
#pragma clang loop unroll(full)
          for (int kr = 0; kr < TOP_K_P1; ++kr) {
            const float bval = simd_max(val);
            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
            if (lane == uint(kr)) {
              top_v = bval;
              top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
            }
            if (lane == win) {
              val = -INFINITY;
              idx = VOCAB;
            }
          }
        } else {
          const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
          const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
          const float cmax = simd_max(val);
          const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
          if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(val);
              const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
              const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
              if (lane == uint(TOP_K_P1 + kr)) {
                mv = bval;
                mi = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                val = -INFINITY;
                idx = VOCAB;
              }
            }
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(mv);
              const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
              const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
              if (lane == uint(kr)) {
                top_v = bval;
                top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                mv = -INFINITY;
                mi = VOCAB;
              }
            }
          }
        }
      }
#if NEED_LSE != 0
      if (lane == 0u) {
        out_max[ms_idx] = any_over ? TNX_NAN : acc_max;
        out_sum[ms_idx] = any_over ? TNX_NAN : acc_sum;
      }
#endif
      if (lane < uint(TOP_K_P1)) {
        const size_t base_k = ms_idx * size_t(TOP_K_P1);
        out_v[base_k + size_t(lane)] = any_over ? TNX_NAN : top_v;
        out_i[base_k + size_t(lane)] = (!any_over && metal::isfinite(top_v)) ? top_i : VOCAB;
      }
#endif
    }
  }
  if (m_chunk + CHUNK_M < M) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#undef Q2_I8_M128_STORE_TILE
#undef Q2_I8_M128_FOLD_TILE
#undef Q2_I8_UNPACK16
#undef Q2_I8_UNPACK4

#elif Q2_WIDE_NAX_I8 != 0

// NAX W2A8 INT8 wide-M (M = 17..128) Q2-G64 Pass 1 scan (opt-in via TNX_Q2_WIDE_NAX_I8=1):
//   NSG = 4 simdgroups (128 threads), BN = 128 rows/TG (32 rows/SG -> same NUM_TGS as W2A16/SIMT).
//   Exact algebraic identity on the unchanged 151.6 MB Q2-G64 tensors (W = s*q2 + b, q2 in {0,1,2,3}):
//     W = (0.5*s) * (2*q2 - 3) + (b + 1.5*s), where w_i8 = 2*q2 - 3 in {-3, -1, +1, +3}.
//   Each SG independently unpacks its 32 x 64 Q2-G64 weight group directly to signed int8 {-3,-1,+1,+3}
//   in TG SRAM `w_sg[32][80]` (10,240 B, 16B-aligned, conflict-free for uint4 stores) + `sb_sg[32]`
//   half2(s, b + 1.5*s) (512 B) = 10,752 B (10.5 KB -> 3 TGs/core residency in 32 KB vs 1 TG/core
//   for 18 KB W2A16!), multiplies up to MAX_TILES x 16 rows of `xq [M, K]` (int8) on M5 Ultra's
//   2x-throughput INT8 NAX `matmul2d(16, 32, 64, transpose_right=true, multiply)` (`execution_simdgroup`,
//   int32 dest, zero cross-SG barriers in K loop), and folds per-group into FP32 `acc`:
//     acc = fma(float(d_i32), (0.5*xs) * s, fma(xsum, b + 1.5*s, acc)).
//   After the K loop for an M-chunk (up to MAX_TILES*16 rows), `tg_sram` is aliased to 4 x (16 x 32)
//   float score tiles (8,192 B <= 10,752 B) and reduced across all 128 cols/row.
//   Fixed g=0..ng64-1 and sg_c=0..3 order, zero atomics -> 0-ULP bit-for-bit deterministic on repeat.
constexpr int NSG = 4;
constexpr int BN_SG = 32;
constexpr int BN = NSG * BN_SG;
constexpr int BK = 64;
constexpr int W_STRIDE = 80; // 80 B/row: 16B-aligned & conflict-free for uint4 writes
constexpr int CAP = (16 * BN_SG) / 32;
constexpr int CHUNK_M = MAX_TILES * 16;
static_assert(MAX_TILES >= 1 && MAX_TILES <= 4, "MAX_TILES");
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 16, "TOP_K_P1");

const int M = xq_shape[0];
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n_sg = n0 + int(sgi) * BN_SG;
const int n_row = n_sg + int(lane);
const bool live_row = (n_row < VOCAB);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

// Shared 10.5 KB TG SRAM:
//   K-loop: 4 x (32 x 80 int8) = 10,240 B + 4 x (32 half2) = 512 B => 10,752 B (3 TGs/core in 32 KB).
//   Epilogue: aliased to 4 x (16 x 32 float) = 8,192 B.
constexpr int W_TG_U4 = NSG * BN_SG * (W_STRIDE / 16);
constexpr int SB_TG_U4 = (NSG * BN_SG * 4) / 16;
threadgroup uint4 tg_sram[W_TG_U4 + SB_TG_U4];
threadgroup int8_t* w_sg = (threadgroup int8_t*)tg_sram + int(sgi) * (BN_SG * W_STRIDE);
threadgroup int8_t* w_dst = w_sg + int(lane) * W_STRIDE;
threadgroup half2* sb_sg = (threadgroup half2*)(tg_sram + W_TG_U4) + int(sgi) * BN_SG;
threadgroup float* scores_all = (threadgroup float*)tg_sram;
threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

// Branchless 2-bit -> symmetric signed int8 {-3, -1, +1, +3} (= 2*q2 - 3) unpacker (4 weights/byte).
#define Q2_I8_UNPACK4(b_)                                                                 \
  ((((((uint(b_) & 0x33u) * 0x2002u) & 0x00060006u) |                                     \
     (((uint(b_) & 0xCCu) * 0x00080080u) & 0x06000600u)) + 0x7D7D7D7Du) ^ 0x80808080u)
#define Q2_I8_UNPACK16(u_)                                                                \
  uint4(                                                                                  \
      Q2_I8_UNPACK4((u_) & 0xFFu),                                                        \
      Q2_I8_UNPACK4(((u_) >> 8) & 0xFFu),                                                 \
      Q2_I8_UNPACK4(((u_) >> 16) & 0xFFu),                                                \
      Q2_I8_UNPACK4(((u_) >> 24) & 0xFFu))

const device uchar* w_row = live_row ? (wq_q2 + size_t(n_row) * size_t(K / 4)) : nullptr;
const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
const device float2* xs_sum_f2 = (const device float2*)xs_sum;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN_SG, BK, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_ref(
    (device int8_t*)xq,
    dextents<int32_t, 2>(BK, min(16, M)),
    array<int32_t, 2>({1, K}));
tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
    w_sg,
    dextents<int32_t, 2>(BK, BN_SG),
    array<int32_t, 2>({1, W_STRIDE}));
auto ct_d = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), int32_t>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_d, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));
const bool any_over = simd_any(over);

#define Q2_I8_FOLD_TILE(ACC_, ROWS_T_, XS_BASE_)                                                 \
  do {                                                                                           \
    if (all_held) {                                                                              \
      _Pragma("clang loop unroll(full)")                                                         \
      TNX_FOR_ALL_IN(CAP, ct_d, i_, r_, c_) {                                                    \
        const float2 xs_ = (r_ < (ROWS_T_)) ? (XS_BASE_)[r_] : float2(0.0f);                     \
        const half2 sb_ = sb_sg[c_];                                                             \
        (ACC_)[i_] = metal::fma(                                                                 \
            float(ct_d[i_]), xs_.x * float(sb_.x), metal::fma(xs_.y, float(sb_.y), (ACC_)[i_])); \
      }                                                                                          \
    } else {                                                                                     \
      _Pragma("clang loop unroll(full)")                                                         \
      TNX_FOR_HELD_IN(hm, CAP, ct_d, i_, r_, c_) {                                               \
        const float2 xs_ = (r_ < (ROWS_T_)) ? (XS_BASE_)[r_] : float2(0.0f);                     \
        const half2 sb_ = sb_sg[c_];                                                             \
        (ACC_)[i_] = metal::fma(                                                                 \
            float(ct_d[i_]), xs_.x * float(sb_.x), metal::fma(xs_.y, float(sb_.y), (ACC_)[i_])); \
      }                                                                                          \
    }                                                                                            \
  } while (0)

#define Q2_I8_STORE_TILE(ACC_)                                         \
  do {                                                                 \
    if (over) {                                                        \
      TNX_FOR_HELD(ct_d, i_, r_, c_) {                                 \
        scores_sg[r_ * BN_SG + c_] = TNX_NAN;                          \
      }                                                                \
    } else if (all_held) {                                             \
      _Pragma("clang loop unroll(full)")                               \
      TNX_FOR_ALL_IN(CAP, ct_d, i_, r_, c_) {                          \
        scores_sg[r_ * BN_SG + c_] = (ACC_)[i_];                       \
      }                                                                \
    } else {                                                           \
      _Pragma("clang loop unroll(full)")                               \
      TNX_FOR_HELD_IN(hm, CAP, ct_d, i_, r_, c_) {                     \
        scores_sg[r_ * BN_SG + c_] = (ACC_)[i_];                       \
      }                                                                \
    }                                                                  \
  } while (0)

float acc0[CAP];
#if MAX_TILES > 1
float acc1[CAP];
#endif
#if MAX_TILES > 2
float acc2[CAP];
#endif
#if MAX_TILES > 3
float acc3[CAP];
#endif

for (int m_chunk = 0; m_chunk < M; m_chunk += CHUNK_M) {
  const int rows_chunk = min(CHUNK_M, M - m_chunk);
  const int n_tiles = (rows_chunk + 15) / 16;
  const int rows0 = min(16, rows_chunk);
#if MAX_TILES > 1
  const int rows1 = max(0, min(16, rows_chunk - 16));
#endif
#if MAX_TILES > 2
  const int rows2 = max(0, min(16, rows_chunk - 32));
#endif
#if MAX_TILES > 3
  const int rows3 = max(0, min(16, rows_chunk - 48));
#endif

#pragma clang loop unroll(full)
  for (short ai = 0; ai < CAP; ++ai) acc0[ai] = 0.0f;
#if MAX_TILES > 1
  if (n_tiles > 1) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc1[ai] = 0.0f;
  }
#endif
#if MAX_TILES > 2
  if (n_tiles > 2) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc2[ai] = 0.0f;
  }
#endif
#if MAX_TILES > 3
  if (n_tiles > 3) {
#pragma clang loop unroll(full)
    for (short ai = 0; ai < CAP; ++ai) acc3[ai] = 0.0f;
  }
#endif

  const device int8_t* xq_p0 = (const device int8_t*)xq + size_t(m_chunk) * size_t(K);
#if MAX_TILES > 1
  const device int8_t* xq_p1 = xq_p0 + size_t(16) * size_t(K);
#endif
#if MAX_TILES > 2
  const device int8_t* xq_p2 = xq_p0 + size_t(32) * size_t(K);
#endif
#if MAX_TILES > 3
  const device int8_t* xq_p3 = xq_p0 + size_t(48) * size_t(K);
#endif

  uint4 pw_cur = live_row ? *(const device uint4*)(w_row) : uint4(0);
  half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
  half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

  for (int g = 0; g < ng64; ++g) {
    uint4 pw_nxt = uint4(0);
    half qs_nxt = 0.0h;
    half qb_nxt = 0.0h;
    const int g_nxt = g + 1;
    if (g_nxt < ng64 && live_row) {
      pw_nxt = *(const device uint4*)(w_row + size_t(g_nxt) * 16u);
      qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
      qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
    }

    if (live_row) {
      *(threadgroup uint4*)(w_dst + 0)  = Q2_I8_UNPACK16(pw_cur.x);
      *(threadgroup uint4*)(w_dst + 16) = Q2_I8_UNPACK16(pw_cur.y);
      *(threadgroup uint4*)(w_dst + 32) = Q2_I8_UNPACK16(pw_cur.z);
      *(threadgroup uint4*)(w_dst + 48) = Q2_I8_UNPACK16(pw_cur.w);
      sb_sg[lane] = half2(qs_cur, half(metal::fma(1.5f, float(qs_cur), float(qb_cur))));
    } else {
      *(threadgroup uint4*)(w_dst + 0)  = uint4(0);
      *(threadgroup uint4*)(w_dst + 16) = uint4(0);
      *(threadgroup uint4*)(w_dst + 32) = uint4(0);
      *(threadgroup uint4*)(w_dst + 48) = uint4(0);
      sb_sg[lane] = half2(0.0h, 0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t k_off = size_t(g) * 64u;
    const device float2* xs_g = xs_sum_f2 + size_t(g) * size_t(M) + size_t(m_chunk);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA0(
        (device int8_t*)(xq_p0 + k_off),
        dextents<int32_t, 2>(BK, rows0),
        array<int32_t, 2>({1, K}));
    gemm_op.run(tA0, tB, ct_d);
    Q2_I8_FOLD_TILE(acc0, rows0, xs_g);

#if MAX_TILES > 1
    if (n_tiles > 1) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA1(
          (device int8_t*)(xq_p1 + k_off),
          dextents<int32_t, 2>(BK, rows1),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA1, tB, ct_d);
      Q2_I8_FOLD_TILE(acc1, rows1, xs_g + 16);
    }
#endif
#if MAX_TILES > 2
    if (n_tiles > 2) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA2(
          (device int8_t*)(xq_p2 + k_off),
          dextents<int32_t, 2>(BK, rows2),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA2, tB, ct_d);
      Q2_I8_FOLD_TILE(acc2, rows2, xs_g + 32);
    }
#endif
#if MAX_TILES > 3
    if (n_tiles > 3) {
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA3(
          (device int8_t*)(xq_p3 + k_off),
          dextents<int32_t, 2>(BK, rows3),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA3, tB, ct_d);
      Q2_I8_FOLD_TILE(acc3, rows3, xs_g + 48);
    }
#endif
    simdgroup_barrier(mem_flags::mem_threadgroup);

    pw_cur = pw_nxt;
    qs_cur = qs_nxt;
    qb_cur = qb_nxt;
  }

  // Epilogue: store each 16x32 float tile into aliased tg_sram and reduce across all 128 cols/row.
  for (int t = 0; t < n_tiles; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      Q2_I8_STORE_TILE(acc0);
    }
#if MAX_TILES > 1
    else if (t == 1) {
      Q2_I8_STORE_TILE(acc1);
    }
#endif
#if MAX_TILES > 2
    else if (t == 2) {
      Q2_I8_STORE_TILE(acc2);
    }
#endif
#if MAX_TILES > 3
    else {
      Q2_I8_STORE_TILE(acc3);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_t = m_chunk + t * 16;
    const int rows_t = min(16, M - m_t);
    for (int r = int(sgi); r < rows_t; r += NSG) {
      const int m_row = m_t + r;
      const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
      float best_v = -INFINITY;
      int best_i = VOCAB;
#pragma clang loop unroll(full)
      for (int sg_c = 0; sg_c < NSG; ++sg_c) {
        const int col_n = n0 + sg_c * BN_SG + int(lane);
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              if (cval > best_v || (cval == best_v && col_n < best_i)) {
                best_v = cval;
                best_i = col_n;
              }
            }
          }
        }
      }
      const float pmax = simd_max(best_v);
      const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
      if (lane == 0u) {
        out_v[ms_idx] = any_over ? TNX_NAN : pmax;
        out_i[ms_idx] = (!any_over && metal::isfinite(pmax)) ? int(pidu) : VOCAB;
      }
#else
      float top_v = -INFINITY;
      int top_i = VOCAB;
#if NEED_LSE != 0
      float acc_max = -INFINITY;
      float acc_sum = 0.0f;
#endif
#pragma clang loop unroll(full)
      for (int sg_c = 0; sg_c < NSG; ++sg_c) {
        const int col_n = n0 + sg_c * BN_SG + int(lane);
        float val = -INFINITY;
        int idx = VOCAB;
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              val = cval;
              idx = col_n;
            }
          }
        }
#if NEED_LSE != 0
        {
          const float lmax = simd_max(val);
          const float lsum = simd_sum((metal::isfinite(val) && metal::isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
          if (metal::isfinite(lmax) && lsum > 0.0f) {
            if (acc_max == -INFINITY) {
              acc_max = lmax;
              acc_sum = lsum;
            } else if (lmax > acc_max) {
              acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
              acc_max = lmax;
            } else {
              acc_sum += lsum * metal::exp(lmax - acc_max);
            }
          }
        }
#endif
        if (sg_c == 0) {
#pragma clang loop unroll(full)
          for (int kr = 0; kr < TOP_K_P1; ++kr) {
            const float bval = simd_max(val);
            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
            if (lane == uint(kr)) {
              top_v = bval;
              top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
            }
            if (lane == win) {
              val = -INFINITY;
              idx = VOCAB;
            }
          }
        } else {
          const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
          const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
          const float cmax = simd_max(val);
          const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
          if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(val);
              const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
              const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
              if (lane == uint(TOP_K_P1 + kr)) {
                mv = bval;
                mi = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                val = -INFINITY;
                idx = VOCAB;
              }
            }
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(mv);
              const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
              const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
              if (lane == uint(kr)) {
                top_v = bval;
                top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                mv = -INFINITY;
                mi = VOCAB;
              }
            }
          }
        }
      }
#if NEED_LSE != 0
      if (lane == 0u) {
        out_max[ms_idx] = any_over ? TNX_NAN : acc_max;
        out_sum[ms_idx] = any_over ? TNX_NAN : acc_sum;
      }
#endif
      if (lane < uint(TOP_K_P1)) {
        const size_t base_k = ms_idx * size_t(TOP_K_P1);
        out_v[base_k + size_t(lane)] = any_over ? TNX_NAN : top_v;
        out_i[base_k + size_t(lane)] = (!any_over && metal::isfinite(top_v)) ? top_i : VOCAB;
      }
#endif
    }
  }
  if (m_chunk + CHUNK_M < M) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#undef Q2_I8_STORE_TILE
#undef Q2_I8_FOLD_TILE
#undef Q2_I8_UNPACK16
#undef Q2_I8_UNPACK4

#elif Q2_WIDE_NAX_M128_BN64 != 0

// Compact NAX W2A16 weight-stationary wide-M (M > 64) Q2-G64 Pass 1 scan (opt-in via TNX_Q2_WIDE_NAX_M128_BN64=1):
//   NSG = 4 simdgroups (128 threads/TG -> high occupancy, NOT NSG=8), 2x2 SG grid (`sg_m = sgi>>1`, `sg_n = sgi&1`):
//   BN = 64 vocab cols/TG (`NUM_TGS = ceil(VOCAB/64)`), BN_SG = 32 cols/SG, BM_CHUNK = 128 rows/chunk, BK = 64.
//   All 4 SGs cooperate (2 lanes/row) to decode 64 x 64 Q2 weights ONCE into shared 9 KB TG SRAM `w_tg[64][72]`
//   (64 * 72 * 2 = 9,216 B -> 3 TGs/core = 12 SGs/core residency in 32 KB vs 1 TG/core = 4 SGs/core for 18 KB!).
//   Each decoded 64 x 64 weight block is reused across ALL 128 M-rows (2x fewer Q2 loads & 2x fewer unpacks at
//   M=128/256 vs BM_CHUNK=64, and 2x fewer x_rot reads/TG vs 4-way N-split), using interleaved 16-row M-tiles
//   (sg_m=0: tiles 0,2,4,6; sg_m=1: tiles 1,3,5,7) so M=192 chunk-1 (64 rows) stays 100% balanced (2+2 tiles).
//   Each SG runs up to 4 native FP16 NAX `matmul2d(16, 32, 64, transpose_right=true, multiply_accumulate)` tiles
//   (64 FP32 acc regs/lane -> zero spill). Epilogue aliases `tg_sram` to 4 x (16 x 32 float) = 8,192 B <= 9,216 B
//   and reduces 32 rows/iteration (4 iterations for 128 rows) across all 64 cols/row in fixed sg_c=0..1 order.
//   Fixed g=0..ng64-1 and sg_c=0..1 order, zero atomics -> 0-ULP bit-for-bit deterministic on repeat.
constexpr int NSG = 4;
constexpr int BN_SG = 32;
constexpr int BN = 64;
constexpr int BK = 64;
constexpr int W_STRIDE = 72; // 144 B/row: 16B-aligned & avoids 32-bank conflicts
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 16, "TOP_K_P1");
static_assert(metal::is_same_v<XT, half>, "Q2_WIDE_NAX_M128_BN64 requires half x_rot");

const int M = x_rot_shape[0];
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int sg_m = int(sgi >> 1);
const int sg_n = int(sgi & 1u);
const int decode_row = sg_n * BN_SG + sg_m * 16 + int(lane >> 1);
const int half_k = int(lane & 1u);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n_row = n0 + decode_row;
const bool live_row = (n_row < VOCAB);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

// Shared 9 KB TG SRAM: holds 64 x 72 half = 9,216 B during K loop (3 TGs/core in 32 KB),
// aliased to 4 x (16 x 32 float) = 8,192 B during score epilogue.
threadgroup uint4 tg_sram[BN * (W_STRIDE / 8)];
static_assert(sizeof(tg_sram) >= size_t(NSG) * 16u * size_t(BN_SG) * sizeof(float), "tg_sram epilogue");
threadgroup half* w_tg = (threadgroup half*)tg_sram;
threadgroup half* w_dst = w_tg + decode_row * W_STRIDE + half_k * 32;
threadgroup half* w_sg = w_tg + sg_n * (BN_SG * W_STRIDE);
threadgroup float* scores_all = (threadgroup float*)tg_sram;
threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

const ushort4 q2_mask_h = ushort4(0x6400u);
const half4 q2_bias_h = half4(1024.0h);
#define Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                           \
  do {                                                                                    \
    const uint uv_ = (u_);                                                                \
    const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);         \
    const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
    const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
    const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
    (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                                  \
    (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                                  \
    (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                                  \
    (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                                  \
  } while (0)

const device uchar* w_row = live_row ? (wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN_SG, BK, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
    (device half*)x_rot,
    dextents<int32_t, 2>(BK, min(16, M)),
    array<int32_t, 2>({1, K}));
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
    w_sg,
    dextents<int32_t, 2>(BK, BN_SG),
    array<int32_t, 2>({1, W_STRIDE}));
auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

const int off0 = sg_m * 16;
const int off1 = 32 + sg_m * 16;
const int off2 = 64 + sg_m * 16;
const int off3 = 96 + sg_m * 16;

for (int m_chunk = 0; m_chunk < M; m_chunk += 128) {
  const int rows_chunk = min(128, M - m_chunk);
  const int n_pairs = (rows_chunk + 31) / 32;
  const int rows0 = max(0, min(16, rows_chunk - off0));
  const int rows1 = max(0, min(16, rows_chunk - off1));
  const int rows2 = max(0, min(16, rows_chunk - off2));
  const int rows3 = max(0, min(16, rows_chunk - off3));

  if (rows0 > 0) { TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f; }
  if (rows1 > 0) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
  if (rows2 > 0) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
  if (rows3 > 0) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }

  const device half* x_chunk = (const device half*)x_rot + size_t(m_chunk) * size_t(K);
  const device half* x_p0 = x_chunk + size_t(off0) * size_t(K);
  const device half* x_p1 = x_chunk + size_t(off1) * size_t(K);
  const device half* x_p2 = x_chunk + size_t(off2) * size_t(K);
  const device half* x_p3 = x_chunk + size_t(off3) * size_t(K);

  uint2 pw_cur = live_row ? *(const device uint2*)(w_row) : uint2(0);
  half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
  half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

  for (int g = 0; g < ng64; ++g) {
    uint2 pw_nxt = uint2(0);
    half qs_nxt = 0.0h;
    half qb_nxt = 0.0h;
    const int g_nxt = g + 1;
    if (g_nxt < ng64 && live_row) {
      pw_nxt = *(const device uint2*)(w_row + size_t(g_nxt) * 16u);
      qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
      qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
    }

    if (live_row) {
      const half4 qs4 = half4(qs_cur);
      const half4 qb4 = half4(qb_cur);
      half4 h0, h1, h2, h3;
      Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
      Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
    } else {
#pragma clang loop unroll(full)
      for (int u = 0; u < 4; ++u) {
        *(threadgroup uint4*)(w_dst + u * 8) = uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t k_off = size_t(g) * 64u;
    if (rows0 > 0) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
          (device half*)(x_p0 + k_off),
          dextents<int32_t, 2>(BK, rows0),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA0, tB, c0);
    }
    if (rows1 > 0) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
          (device half*)(x_p1 + k_off),
          dextents<int32_t, 2>(BK, rows1),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA1, tB, c1);
    }
    if (rows2 > 0) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
          (device half*)(x_p2 + k_off),
          dextents<int32_t, 2>(BK, rows2),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA2, tB, c2);
    }
    if (rows3 > 0) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
          (device half*)(x_p3 + k_off),
          dextents<int32_t, 2>(BK, rows3),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA3, tB, c3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    pw_cur = pw_nxt;
    qs_cur = qs_nxt;
    qb_cur = qb_nxt;
  }

  // Epilogue: store 32 rows/iter (2 interleaved 16-row bands x 2 N-halves = 4 x 16x32 float = 8,192 B)
  // into aliased tg_sram and reduce across all 64 cols/row in fixed sg_c = 0..1 order.
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
      scores_sg,
      dextents<int32_t, 2>(BN_SG, 16),
      array<int32_t, 2>({1, BN_SG}));
  for (int t = 0; t < n_pairs; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tile_rows = (t == 0) ? rows0 : ((t == 1) ? rows1 : ((t == 2) ? rows2 : rows3));
    if (tile_rows > 0) {
      if (t == 0) {
        c0.store(tS);
      } else if (t == 1) {
        c1.store(tS);
      } else if (t == 2) {
        c2.store(tS);
      } else {
        c3.store(tS);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_pair = m_chunk + t * 32;
    const int rows_pair = min(32, M - m_pair);
    for (int rp = int(sgi); rp < rows_pair; rp += NSG) {
      const int sm = rp >> 4;
      const int r = rp & 15;
      const int m_row = m_pair + rp;
      const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
      float best_v = -INFINITY;
      int best_i = VOCAB;
#pragma clang loop unroll(full)
      for (int sg_c = 0; sg_c < 2; ++sg_c) {
        const int col_n = n0 + sg_c * BN_SG + int(lane);
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[(sm * 2 + sg_c) * (16 * BN_SG) + r * BN_SG + int(lane)]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              if (cval > best_v || (cval == best_v && col_n < best_i)) {
                best_v = cval;
                best_i = col_n;
              }
            }
          }
        }
      }
      const float pmax = simd_max(best_v);
      const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
      if (lane == 0u) {
        out_v[ms_idx] = pmax;
        out_i[ms_idx] = metal::isfinite(pmax) ? int(pidu) : VOCAB;
      }
#else
      float top_v = -INFINITY;
      int top_i = VOCAB;
#if NEED_LSE != 0
      float acc_max = -INFINITY;
      float acc_sum = 0.0f;
#endif
#pragma clang loop unroll(full)
      for (int sg_c = 0; sg_c < 2; ++sg_c) {
        const int col_n = n0 + sg_c * BN_SG + int(lane);
        float val = -INFINITY;
        int idx = VOCAB;
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[(sm * 2 + sg_c) * (16 * BN_SG) + r * BN_SG + int(lane)]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              val = cval;
              idx = col_n;
            }
          }
        }
#if NEED_LSE != 0
        {
          const float lmax = simd_max(val);
          const float lsum = simd_sum((metal::isfinite(val) && metal::isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
          if (metal::isfinite(lmax) && lsum > 0.0f) {
            if (acc_max == -INFINITY) {
              acc_max = lmax;
              acc_sum = lsum;
            } else if (lmax > acc_max) {
              acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
              acc_max = lmax;
            } else {
              acc_sum += lsum * metal::exp(lmax - acc_max);
            }
          }
        }
#endif
        if (sg_c == 0) {
#pragma clang loop unroll(full)
          for (int kr = 0; kr < TOP_K_P1; ++kr) {
            const float bval = simd_max(val);
            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
            if (lane == uint(kr)) {
              top_v = bval;
              top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
            }
            if (lane == win) {
              val = -INFINITY;
              idx = VOCAB;
            }
          }
        } else {
          const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
          const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
          const float cmax = simd_max(val);
          const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
          if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(val);
              const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
              const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
              if (lane == uint(TOP_K_P1 + kr)) {
                mv = bval;
                mi = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                val = -INFINITY;
                idx = VOCAB;
              }
            }
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(mv);
              const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
              const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
              if (lane == uint(kr)) {
                top_v = bval;
                top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                mv = -INFINITY;
                mi = VOCAB;
              }
            }
          }
        }
      }
#if NEED_LSE != 0
      if (lane == 0u) {
        out_max[ms_idx] = acc_max;
        out_sum[ms_idx] = acc_sum;
      }
#endif
      if (lane < uint(TOP_K_P1)) {
        const size_t base_k = ms_idx * size_t(TOP_K_P1);
        out_v[base_k + size_t(lane)] = top_v;
        out_i[base_k + size_t(lane)] = metal::isfinite(top_v) ? top_i : VOCAB;
      }
#endif
    }
  }
  if (m_chunk + 128 < M) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#undef Q2_NAX_DECODE16

#elif Q2_WIDE_NAX_M128 != 0

// NAX W2A16 weight-stationary wide-M (M = 65..256) Q2-G64 Pass 1 scan (opt-in via TNX_Q2_WIDE_NAX_M128=1):
//   NSG = 8 simdgroups (256 threads), BN_SG = 16 rows/SG -> BN = 128 rows/TG (EXACT same NUM_TGS = ceil(VOCAB/128)).
//   Each SG cooperates 2 lanes/row to decode 16 x 64 Q2 weights ONCE into TG SRAM `w_sg[16][72]` (18,432 B total,
//   EXACT same 18 KB as NSG=4/BN_SG=32, half the decode work/lane) and multiplies up to 8 x 16 = 128 rows of
//   `x_rot [M, K]` (half) on Apple NAX `matmul2d(16, 16, 64, transpose_right=true, multiply_accumulate)`
//   (`execution_simdgroup`, 8 tiles x 8 f32 regs = 64 acc regs/lane -> zero spill, 1.0x W_q2 DRAM at M=128,
//   2.0x at M=256 vs 2.0x/4.0x in BM_CHUNK=64!).
//   Fixed K=0..ng64-1 and c32=0..3 order, zero atomics -> 0-ULP bit-for-bit deterministic on repeat.
constexpr int NSG = 8;
constexpr int BN_SG = 16;
constexpr int BN = NSG * BN_SG;
constexpr int BK = 64;
constexpr int W_STRIDE = 72; // 144 B/row: 16B-aligned & avoids 32-bank conflicts
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 16, "TOP_K_P1");
static_assert(metal::is_same_v<XT, half>, "Q2_WIDE_NAX_M128 requires half x_rot");

const int M = x_rot_shape[0];
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane >> 1);
const int half_k = int(lane & 1u);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n_sg = n0 + int(sgi) * BN_SG;
const int n_row = n_sg + row_in_sg;
const bool live_row = (n_row < VOCAB);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

// Shared 18 KB TG SRAM: holds 8 x (16 x 72 half) = 18,432 B during K loop,
// aliased to 8 x (16 x 16 float) = 8,192 B during score epilogue.
threadgroup uint4 tg_sram[NSG * BN_SG * (W_STRIDE / 8)];
threadgroup half* w_sg = (threadgroup half*)tg_sram + int(sgi) * (BN_SG * W_STRIDE);
threadgroup half* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
threadgroup float* scores_all = (threadgroup float*)tg_sram;
threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

const ushort4 q2_mask_h = ushort4(0x6400u);
const half4 q2_bias_h = half4(1024.0h);
#define Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                           \
  do {                                                                                    \
    const uint uv_ = (u_);                                                                \
    const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);         \
    const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
    const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
    const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
    (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                                  \
    (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                                  \
    (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                                  \
    (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                                  \
  } while (0)

const device uchar* w_row = live_row ? (wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN_SG, BK, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
    (device half*)x_rot,
    dextents<int32_t, 2>(BK, min(16, M)),
    array<int32_t, 2>({1, K}));
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
    w_sg,
    dextents<int32_t, 2>(BK, BN_SG),
    array<int32_t, 2>({1, W_STRIDE}));
auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c4 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c5 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c6 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c7 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

for (int m_chunk = 0; m_chunk < M; m_chunk += 128) {
  const int rows_chunk = min(128, M - m_chunk);
  const int n_tiles = (rows_chunk + 15) / 16;
  const int rows0 = min(16, rows_chunk);
  const int rows1 = max(0, min(16, rows_chunk - 16));
  const int rows2 = max(0, min(16, rows_chunk - 32));
  const int rows3 = max(0, min(16, rows_chunk - 48));
  const int rows4 = max(0, min(16, rows_chunk - 64));
  const int rows5 = max(0, min(16, rows_chunk - 80));
  const int rows6 = max(0, min(16, rows_chunk - 96));
  const int rows7 = max(0, min(16, rows_chunk - 112));

  TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;
  if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
  if (n_tiles > 2) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
  if (n_tiles > 3) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }
  if (n_tiles > 4) { TNX_FOR_HELD_V(c4, ci4) c4[ci4] = 0.0f; }
  if (n_tiles > 5) { TNX_FOR_HELD_V(c5, ci5) c5[ci5] = 0.0f; }
  if (n_tiles > 6) { TNX_FOR_HELD_V(c6, ci6) c6[ci6] = 0.0f; }
  if (n_tiles > 7) { TNX_FOR_HELD_V(c7, ci7) c7[ci7] = 0.0f; }

  const device half* x_p0 = (const device half*)x_rot + size_t(m_chunk) * size_t(K);
  const device half* x_p1 = x_p0 + size_t(16) * size_t(K);
  const device half* x_p2 = x_p0 + size_t(32) * size_t(K);
  const device half* x_p3 = x_p0 + size_t(48) * size_t(K);
  const device half* x_p4 = x_p0 + size_t(64) * size_t(K);
  const device half* x_p5 = x_p0 + size_t(80) * size_t(K);
  const device half* x_p6 = x_p0 + size_t(96) * size_t(K);
  const device half* x_p7 = x_p0 + size_t(112) * size_t(K);

  uint2 pw_cur = live_row ? *(const device uint2*)(w_row) : uint2(0);
  half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
  half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

  for (int g = 0; g < ng64; ++g) {
    uint2 pw_nxt = uint2(0);
    half qs_nxt = 0.0h;
    half qb_nxt = 0.0h;
    const int g_nxt = g + 1;
    if (g_nxt < ng64 && live_row) {
      pw_nxt = *(const device uint2*)(w_row + size_t(g_nxt) * 16u);
      qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
      qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
    }

    if (live_row) {
      const half4 qs4 = half4(qs_cur);
      const half4 qb4 = half4(qb_cur);
      half4 h0, h1, h2, h3;
      Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
      Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
    } else {
#pragma clang loop unroll(full)
      for (int u = 0; u < 4; ++u) {
        *(threadgroup uint4*)(w_dst + u * 8) = uint4(0);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t k_off = size_t(g) * 64u;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
        (device half*)(x_p0 + k_off),
        dextents<int32_t, 2>(BK, rows0),
        array<int32_t, 2>({1, K}));
    gemm_op.run(tA0, tB, c0);
    if (n_tiles > 1) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
          (device half*)(x_p1 + k_off),
          dextents<int32_t, 2>(BK, rows1),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA1, tB, c1);
    }
    if (n_tiles > 2) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
          (device half*)(x_p2 + k_off),
          dextents<int32_t, 2>(BK, rows2),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA2, tB, c2);
    }
    if (n_tiles > 3) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
          (device half*)(x_p3 + k_off),
          dextents<int32_t, 2>(BK, rows3),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA3, tB, c3);
    }
    if (n_tiles > 4) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA4(
          (device half*)(x_p4 + k_off),
          dextents<int32_t, 2>(BK, rows4),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA4, tB, c4);
    }
    if (n_tiles > 5) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA5(
          (device half*)(x_p5 + k_off),
          dextents<int32_t, 2>(BK, rows5),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA5, tB, c5);
    }
    if (n_tiles > 6) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA6(
          (device half*)(x_p6 + k_off),
          dextents<int32_t, 2>(BK, rows6),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA6, tB, c6);
    }
    if (n_tiles > 7) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA7(
          (device half*)(x_p7 + k_off),
          dextents<int32_t, 2>(BK, rows7),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA7, tB, c7);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    pw_cur = pw_nxt;
    qs_cur = qs_nxt;
    qb_cur = qb_nxt;
  }

  // Epilogue: store each 16x16 float tile into aliased tg_sram and reduce across all 128 cols/row.
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
      scores_sg,
      dextents<int32_t, 2>(BN_SG, 16),
      array<int32_t, 2>({1, BN_SG}));
  for (int t = 0; t < n_tiles; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      c0.store(tS);
    } else if (t == 1) {
      c1.store(tS);
    } else if (t == 2) {
      c2.store(tS);
    } else if (t == 3) {
      c3.store(tS);
    } else if (t == 4) {
      c4.store(tS);
    } else if (t == 5) {
      c5.store(tS);
    } else if (t == 6) {
      c6.store(tS);
    } else {
      c7.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_t = m_chunk + t * 16;
    const int rows_t = min(16, M - m_t);
    for (int r = int(sgi); r < rows_t; r += NSG) {
      const int m_row = m_t + r;
      const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
      float best_v = -INFINITY;
      int best_i = VOCAB;
#pragma clang loop unroll(full)
      for (int c32 = 0; c32 < 4; ++c32) {
        const int sg_c = c32 * 2 + int(lane >> 4);
        const int local_col = int(lane & 15u);
        const int col_n = n0 + c32 * 32 + int(lane);
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              if (cval > best_v || (cval == best_v && col_n < best_i)) {
                best_v = cval;
                best_i = col_n;
              }
            }
          }
        }
      }
      const float pmax = simd_max(best_v);
      const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
      if (lane == 0u) {
        out_v[ms_idx] = pmax;
        out_i[ms_idx] = metal::isfinite(pmax) ? int(pidu) : VOCAB;
      }
#else
      float top_v = -INFINITY;
      int top_i = VOCAB;
#if NEED_LSE != 0
      float acc_max = -INFINITY;
      float acc_sum = 0.0f;
#endif
#pragma clang loop unroll(full)
      for (int c32 = 0; c32 < 4; ++c32) {
        const int sg_c = c32 * 2 + int(lane >> 4);
        const int local_col = int(lane & 15u);
        const int col_n = n0 + c32 * 32 + int(lane);
        float val = -INFINITY;
        int idx = VOCAB;
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              val = cval;
              idx = col_n;
            }
          }
        }
#if NEED_LSE != 0
        {
          const float lmax = simd_max(val);
          const float lsum = simd_sum((metal::isfinite(val) && metal::isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
          if (metal::isfinite(lmax) && lsum > 0.0f) {
            if (acc_max == -INFINITY) {
              acc_max = lmax;
              acc_sum = lsum;
            } else if (lmax > acc_max) {
              acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
              acc_max = lmax;
            } else {
              acc_sum += lsum * metal::exp(lmax - acc_max);
            }
          }
        }
#endif
        if (c32 == 0) {
#pragma clang loop unroll(full)
          for (int kr = 0; kr < TOP_K_P1; ++kr) {
            const float bval = simd_max(val);
            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
            if (lane == uint(kr)) {
              top_v = bval;
              top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
            }
            if (lane == win) {
              val = -INFINITY;
              idx = VOCAB;
            }
          }
        } else {
          const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
          const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
          const float cmax = simd_max(val);
          const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
          if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(val);
              const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
              const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
              if (lane == uint(TOP_K_P1 + kr)) {
                mv = bval;
                mi = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                val = -INFINITY;
                idx = VOCAB;
              }
            }
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(mv);
              const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
              const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
              if (lane == uint(kr)) {
                top_v = bval;
                top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                mv = -INFINITY;
                mi = VOCAB;
              }
            }
          }
        }
      }
#if NEED_LSE != 0
      if (lane == 0u) {
        out_max[ms_idx] = acc_max;
        out_sum[ms_idx] = acc_sum;
      }
#endif
      if (lane < uint(TOP_K_P1)) {
        const size_t base_k = ms_idx * size_t(TOP_K_P1);
        out_v[base_k + size_t(lane)] = top_v;
        out_i[base_k + size_t(lane)] = metal::isfinite(top_v) ? top_i : VOCAB;
      }
#endif
    }
  }
  if (m_chunk + 128 < M) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#undef Q2_NAX_DECODE16

#elif Q2_WIDE_NAX != 0

// NAX W2A16 wide-M (M = 17..128) Q2-G64 Pass 1 scan (runtime M = x_rot_shape[0], 1 PSO for all M):
//   NSG = 4 simdgroups (128 threads), BN = 128 rows/TG (32 rows/SG -> same NUM_TGS as SIMT Q2_WIDE_M).
//   Each SG independently decodes its 32 x 64 Q2-G64 weight group ONCE into TG SRAM `w_sg[32][72]`
//   (18 KB total TG SRAM, 16-byte aligned, bank-conflict-free) and multiplies up to 4 x 16 = 64 rows
//   of `x_rot [M, K]` (half) on Apple NAX `matmul2d(16, 32, 64, transpose_right=true, multiply_accumulate)`
//   (`execution_simdgroup`, fp32 accumulators, zero cross-SG barriers inside the K loop).
//   After the K loop for an M-chunk (up to 64 rows), `tg_sram` is reused for the 4 x (16 x 32) float
//   score tiles and reduced across all 128 columns per row into (out_v, out_i[, out_max, out_sum]).
//   Fixed K=0..ng64-1 and sg_c=0..3 order, zero atomics -> 0-ULP bit-for-bit deterministic on repeat.
constexpr int NSG = 4;
constexpr int BN_SG = 32;
constexpr int BN = NSG * BN_SG;
constexpr int BK = 64;
constexpr int W_STRIDE = 72; // 144 B/row: 16B-aligned & avoids 32-bank conflicts
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 16, "TOP_K_P1");
static_assert(metal::is_same_v<XT, half>, "Q2_WIDE_NAX requires half x_rot");

const int M = x_rot_shape[0];
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n_sg = n0 + int(sgi) * BN_SG;
const int n_row = n_sg + int(lane);
const bool live_row = (n_row < VOCAB);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

// Shared 18 KB TG SRAM: holds 4 x (32 x 72 half) = 18,432 B during K loop,
// aliased to 4 x (16 x 32 float) = 8,192 B during score epilogue.
threadgroup uint4 tg_sram[NSG * BN_SG * (W_STRIDE / 8)];
threadgroup half* w_sg = (threadgroup half*)tg_sram + int(sgi) * (BN_SG * W_STRIDE);
threadgroup half* w_dst = w_sg + int(lane) * W_STRIDE;
threadgroup float* scores_all = (threadgroup float*)tg_sram;
threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

const ushort4 q2_mask_h = ushort4(0x6400u);
const half4 q2_bias_h = half4(1024.0h);
#define Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                           \
  do {                                                                                    \
    const uint uv_ = (u_);                                                                \
    const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);         \
    const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
    const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
    const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
    (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                                  \
    (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                                  \
    (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                                  \
    (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                                  \
  } while (0)

const device uchar* w_row = live_row ? (wq_q2 + size_t(n_row) * size_t(K / 4)) : nullptr;
const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN_SG, BK, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
    (device half*)x_rot,
    dextents<int32_t, 2>(BK, min(16, M)),
    array<int32_t, 2>({1, K}));
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
    w_sg,
    dextents<int32_t, 2>(BK, BN_SG),
    array<int32_t, 2>({1, W_STRIDE}));
auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

for (int m_chunk = 0; m_chunk < M; m_chunk += 64) {
  const int rows_chunk = min(64, M - m_chunk);
  const int n_tiles = (rows_chunk + 15) / 16;
  const int rows0 = min(16, rows_chunk);
  const int rows1 = max(0, min(16, rows_chunk - 16));
  const int rows2 = max(0, min(16, rows_chunk - 32));
  const int rows3 = max(0, min(16, rows_chunk - 48));

  TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;
  if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
  if (n_tiles > 2) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
  if (n_tiles > 3) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }

  const device half* x_p0 = (const device half*)x_rot + size_t(m_chunk) * size_t(K);
  const device half* x_p1 = x_p0 + size_t(16) * size_t(K);
  const device half* x_p2 = x_p0 + size_t(32) * size_t(K);
  const device half* x_p3 = x_p0 + size_t(48) * size_t(K);

  uint4 pw_cur = live_row ? *(const device uint4*)(w_row) : uint4(0);
  half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
  half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

  for (int g = 0; g < ng64; ++g) {
    uint4 pw_nxt = uint4(0);
    half qs_nxt = 0.0h;
    half qb_nxt = 0.0h;
    const int g_nxt = g + 1;
    if (g_nxt < ng64 && live_row) {
      pw_nxt = *(const device uint4*)(w_row + size_t(g_nxt) * 16u);
      qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
      qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
    }

    if (live_row) {
      const half4 qs4 = half4(qs_cur);
      const half4 qb4 = half4(qb_cur);
      half4 h0, h1, h2, h3;
      Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
      Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
      Q2_NAX_DECODE16(pw_cur.z, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 32) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 40) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
      Q2_NAX_DECODE16(pw_cur.w, h0, h1, h2, h3);
      *(threadgroup uint4*)(w_dst + 48) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
      *(threadgroup uint4*)(w_dst + 56) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
    } else {
#pragma clang loop unroll(full)
      for (int u = 0; u < 8; ++u) {
        *(threadgroup uint4*)(w_dst + u * 8) = uint4(0);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t k_off = size_t(g) * 64u;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
        (device half*)(x_p0 + k_off),
        dextents<int32_t, 2>(BK, rows0),
        array<int32_t, 2>({1, K}));
    gemm_op.run(tA0, tB, c0);
    if (n_tiles > 1) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
          (device half*)(x_p1 + k_off),
          dextents<int32_t, 2>(BK, rows1),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA1, tB, c1);
    }
    if (n_tiles > 2) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
          (device half*)(x_p2 + k_off),
          dextents<int32_t, 2>(BK, rows2),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA2, tB, c2);
    }
    if (n_tiles > 3) {
      tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
          (device half*)(x_p3 + k_off),
          dextents<int32_t, 2>(BK, rows3),
          array<int32_t, 2>({1, K}));
      gemm_op.run(tA3, tB, c3);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    pw_cur = pw_nxt;
    qs_cur = qs_nxt;
    qb_cur = qb_nxt;
  }

  // Epilogue: store each 16x32 float tile into aliased tg_sram and reduce across all 128 cols/row.
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
      scores_sg,
      dextents<int32_t, 2>(BN_SG, 16),
      array<int32_t, 2>({1, BN_SG}));
  for (int t = 0; t < n_tiles; ++t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      c0.store(tS);
    } else if (t == 1) {
      c1.store(tS);
    } else if (t == 2) {
      c2.store(tS);
    } else {
      c3.store(tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_t = m_chunk + t * 16;
    const int rows_t = min(16, M - m_t);
    for (int r = int(sgi); r < rows_t; r += NSG) {
      const int m_row = m_t + r;
      const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
      float best_v = -INFINITY;
      int best_i = VOCAB;
#pragma clang loop unroll(full)
      for (int sg_c = 0; sg_c < NSG; ++sg_c) {
        const int col_n = n0 + sg_c * BN_SG + int(lane);
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              if (cval > best_v || (cval == best_v && col_n < best_i)) {
                best_v = cval;
                best_i = col_n;
              }
            }
          }
        }
      }
      const float pmax = simd_max(best_v);
      const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
      if (lane == 0u) {
        out_v[ms_idx] = pmax;
        out_i[ms_idx] = metal::isfinite(pmax) ? int(pidu) : VOCAB;
      }
#else
      float top_v = -INFINITY;
      int top_i = VOCAB;
#if NEED_LSE != 0
      float acc_max = -INFINITY;
      float acc_sum = 0.0f;
#endif
#pragma clang loop unroll(full)
      for (int sg_c = 0; sg_c < NSG; ++sg_c) {
        const int col_n = n0 + sg_c * BN_SG + int(lane);
        float val = -INFINITY;
        int idx = VOCAB;
        if (col_n < VOCAB) {
          bool is_masked = false;
          if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
          if (!is_masked) {
            const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)]));
            const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (metal::isfinite(cval)) {
              val = cval;
              idx = col_n;
            }
          }
        }
#if NEED_LSE != 0
        {
          const float lmax = simd_max(val);
          const float lsum = simd_sum((metal::isfinite(val) && metal::isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
          if (metal::isfinite(lmax) && lsum > 0.0f) {
            if (acc_max == -INFINITY) {
              acc_max = lmax;
              acc_sum = lsum;
            } else if (lmax > acc_max) {
              acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
              acc_max = lmax;
            } else {
              acc_sum += lsum * metal::exp(lmax - acc_max);
            }
          }
        }
#endif
        if (sg_c == 0) {
#pragma clang loop unroll(full)
          for (int kr = 0; kr < TOP_K_P1; ++kr) {
            const float bval = simd_max(val);
            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
            if (lane == uint(kr)) {
              top_v = bval;
              top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
            }
            if (lane == win) {
              val = -INFINITY;
              idx = VOCAB;
            }
          }
        } else {
          const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
          const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
          const float cmax = simd_max(val);
          const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
          if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(val);
              const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
              const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
              if (lane == uint(TOP_K_P1 + kr)) {
                mv = bval;
                mi = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                val = -INFINITY;
                idx = VOCAB;
              }
            }
#pragma clang loop unroll(full)
            for (int kr = 0; kr < TOP_K_P1; ++kr) {
              const float bval = simd_max(mv);
              const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
              const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
              if (lane == uint(kr)) {
                top_v = bval;
                top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
              }
              if (lane == win) {
                mv = -INFINITY;
                mi = VOCAB;
              }
            }
          }
        }
      }
#if NEED_LSE != 0
      if (lane == 0u) {
        out_max[ms_idx] = acc_max;
        out_sum[ms_idx] = acc_sum;
      }
#endif
      if (lane < uint(TOP_K_P1)) {
        const size_t base_k = ms_idx * size_t(TOP_K_P1);
        out_v[base_k + size_t(lane)] = top_v;
        out_i[base_k + size_t(lane)] = metal::isfinite(top_v) ? top_i : VOCAB;
      }
#endif
    }
  }
  if (m_chunk + 64 < M) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#undef Q2_NAX_DECODE16

#elif Q2_WIDE_NAX_SMALLM != 0

// Compact NAX W2A16 small-M (M = 4..16) Q2-G64 Pass 1 scan (opt-in via TNX_Q2_WIDE_NAX_SMALLM=1):
//   NSG = 4 simdgroups (128 threads), BN_SG = 16 rows/SG -> BN = 64 rows/TG (NUM_TGS = ceil(VOCAB / 64)).
//   Law 11 tile ratio: (BM * BN) / (NSG * 32) = (16 * 64) / (4 * 32) = 8 (>= 8).
//   Each SG cooperates 2 lanes/row to decode 16 x 64 Q2 weights into TG SRAM `w_sg[16][72]`
//   (4 * 16 * 72 * 2 = 9,216 B = 9 KB -> 3 TGs/core residency in 32 KB = 12 SGs/core!) and executes a
//   single `matmul2d(16, 16, 64, transpose_right=true, multiply_accumulate)` (`execution_simdgroup`,
//   only 8 FP32 acc regs/lane, zero m_chunk loop, zero cross-SG barriers in K loop).
//   Epilogue aliases `tg_sram` to 4 x (16 x 16 float) = 4,096 B and reduces all 64 cols/row in fixed
//   c32 = 0..1 order, zero atomics -> 0-ULP bit-for-bit deterministic on repeat.
constexpr int NSG = 4;
constexpr int BN_SG = 16;
constexpr int BN = NSG * BN_SG;
constexpr int BK = 64;
constexpr int W_STRIDE = 72; // 144 B/row: 16B-aligned & avoids 32-bank conflicts
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 16, "TOP_K_P1");
static_assert(metal::is_same_v<XT, half>, "Q2_WIDE_NAX_SMALLM requires half x_rot");

const int M = x_rot_shape[0];
const int rows0 = min(16, M);
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane >> 1);
const int half_k = int(lane & 1u);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const int n_sg = n0 + int(sgi) * BN_SG;
const int n_row = n_sg + row_in_sg;
const bool live_row = (n_row < VOCAB);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

// Shared 9 KB TG SRAM: holds 4 x (16 x 72 half) = 9,216 B during K loop,
// aliased to 4 x (16 x 16 float) = 4,096 B during score epilogue.
threadgroup uint4 tg_sram[NSG * BN_SG * (W_STRIDE / 8)];
threadgroup half* w_sg = (threadgroup half*)tg_sram + int(sgi) * (BN_SG * W_STRIDE);
threadgroup half* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
threadgroup float* scores_all = (threadgroup float*)tg_sram;
threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

const ushort4 q2_mask_h = ushort4(0x6400u);
const half4 q2_bias_h = half4(1024.0h);
#define Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                           \
  do {                                                                                    \
    const uint uv_ = (u_);                                                                \
    const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);         \
    const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
    const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
    const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
    (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                                  \
    (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                                  \
    (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                                  \
    (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                                  \
  } while (0)

const device uchar* w_row = live_row ? (wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN_SG, BK, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
    (device half*)x_rot,
    dextents<int32_t, 2>(BK, rows0),
    array<int32_t, 2>({1, K}));
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
    w_sg,
    dextents<int32_t, 2>(BK, BN_SG),
    array<int32_t, 2>({1, W_STRIDE}));
auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;

const device half* x_p0 = (const device half*)x_rot;
uint2 pw_cur = live_row ? *(const device uint2*)(w_row) : uint2(0);
half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

for (int g = 0; g < ng64; ++g) {
  uint2 pw_nxt = uint2(0);
  half qs_nxt = 0.0h;
  half qb_nxt = 0.0h;
  const int g_nxt = g + 1;
  if (g_nxt < ng64 && live_row) {
    pw_nxt = *(const device uint2*)(w_row + size_t(g_nxt) * 16u);
    qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
    qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
  }

  if (live_row) {
    const half4 qs4 = half4(qs_cur);
    const half4 qb4 = half4(qb_cur);
    half4 h0, h1, h2, h3;
    Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
    *(threadgroup uint4*)(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
    *(threadgroup uint4*)(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
    Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
    *(threadgroup uint4*)(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
    *(threadgroup uint4*)(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
  } else {
#pragma clang loop unroll(full)
    for (int u = 0; u < 4; ++u) {
      *(threadgroup uint4*)(w_dst + u * 8) = uint4(0);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const size_t k_off = size_t(g) * 64u;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
      (device half*)(x_p0 + k_off),
      dextents<int32_t, 2>(BK, rows0),
      array<int32_t, 2>({1, K}));
  gemm_op.run(tA0, tB, c0);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  pw_cur = pw_nxt;
  qs_cur = qs_nxt;
  qb_cur = qb_nxt;
}

tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
    scores_sg,
    dextents<int32_t, 2>(BN_SG, 16),
    array<int32_t, 2>({1, BN_SG}));
threadgroup_barrier(mem_flags::mem_threadgroup);
c0.store(tS);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int r = int(sgi); r < rows0; r += NSG) {
  const size_t ms_idx = size_t(r) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
  float best_v = -INFINITY;
  int best_i = VOCAB;
#pragma clang loop unroll(full)
  for (int c32 = 0; c32 < 2; ++c32) {
    const int sg_c = c32 * 2 + int(lane >> 4);
    const int local_col = int(lane & 15u);
    const int col_n = n0 + c32 * 32 + int(lane);
    if (col_n < VOCAB) {
      bool is_masked = false;
      if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
      if (!is_masked) {
        const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
        const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (metal::isfinite(cval)) {
          if (cval > best_v || (cval == best_v && col_n < best_i)) {
            best_v = cval;
            best_i = col_n;
          }
        }
      }
    }
  }
  const float pmax = simd_max(best_v);
  const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
  if (lane == 0u) {
    out_v[ms_idx] = pmax;
    out_i[ms_idx] = metal::isfinite(pmax) ? int(pidu) : VOCAB;
  }
#else
  float top_v = -INFINITY;
  int top_i = VOCAB;
#if NEED_LSE != 0
  float acc_max = -INFINITY;
  float acc_sum = 0.0f;
#endif
#pragma clang loop unroll(full)
  for (int c32 = 0; c32 < 2; ++c32) {
    const int sg_c = c32 * 2 + int(lane >> 4);
    const int local_col = int(lane & 15u);
    const int col_n = n0 + c32 * 32 + int(lane);
    float val = -INFINITY;
    int idx = VOCAB;
    if (col_n < VOCAB) {
      bool is_masked = false;
      if constexpr (HAS_MASK != 0) is_masked = mask[col_n];
      if (!is_masked) {
        const float raw_v = float(TY(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
        const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (metal::isfinite(cval)) {
          val = cval;
          idx = col_n;
        }
      }
    }
#if NEED_LSE != 0
    {
      const float lmax = simd_max(val);
      const float lsum = simd_sum((metal::isfinite(val) && metal::isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
      if (metal::isfinite(lmax) && lsum > 0.0f) {
        if (acc_max == -INFINITY) {
          acc_max = lmax;
          acc_sum = lsum;
        } else if (lmax > acc_max) {
          acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
          acc_max = lmax;
        } else {
          acc_sum += lsum * metal::exp(lmax - acc_max);
        }
      }
    }
#endif
    if (c32 == 0) {
#pragma clang loop unroll(full)
      for (int kr = 0; kr < TOP_K_P1; ++kr) {
        const float bval = simd_max(val);
        const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
        const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
        if (lane == uint(kr)) {
          top_v = bval;
          top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
        }
        if (lane == win) {
          val = -INFINITY;
          idx = VOCAB;
        }
      }
    } else {
      const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
      const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
      const float cmax = simd_max(val);
      const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
      if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
        float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
        int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
        for (int kr = 0; kr < TOP_K_P1; ++kr) {
          const float bval = simd_max(val);
          const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
          const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
          if (lane == uint(TOP_K_P1 + kr)) {
            mv = bval;
            mi = metal::isfinite(bval) ? int(bidu) : VOCAB;
          }
          if (lane == win) {
            val = -INFINITY;
            idx = VOCAB;
          }
        }
#pragma clang loop unroll(full)
        for (int kr = 0; kr < TOP_K_P1; ++kr) {
          const float bval = simd_max(mv);
          const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
          const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
          if (lane == uint(kr)) {
            top_v = bval;
            top_i = metal::isfinite(bval) ? int(bidu) : VOCAB;
          }
          if (lane == win) {
            mv = -INFINITY;
            mi = VOCAB;
          }
        }
      }
    }
  }
#if NEED_LSE != 0
  if (lane == 0u) {
    out_max[ms_idx] = acc_max;
    out_sum[ms_idx] = acc_sum;
  }
#endif
  if (lane < uint(TOP_K_P1)) {
    const size_t base_k = ms_idx * size_t(TOP_K_P1);
    out_v[base_k + size_t(lane)] = top_v;
    out_i[base_k + size_t(lane)] = metal::isfinite(top_v) ? top_i : VOCAB;
  }
#endif
}
#undef Q2_NAX_DECODE16

#elif Q2_WIDE_M == 0

constexpr int NSG = 8;
constexpr int LPR = 8;
constexpr int ROWS_SG = 32 / LPR;
constexpr int ROWS_PASS = NSG * ROWS_SG;
constexpr int N_PASSES = 4;
constexpr int BN = ROWS_PASS * N_PASSES;
static_assert(BM >= 1 && BM <= 16, "BM");
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 32, "TOP_K_P1");
static_assert(STAGE_X == 0 || (STAGE_X == 1 && BM <= 7) || (STAGE_X == 2 && BM <= 8), "STAGE_X");

const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

#if STAGE_X == 1
threadgroup half4 x_tg[BM * 512];
#elif STAGE_X == 2
threadgroup half4 x_tg[BM * 256];
#endif
#if SUM64_TG != 0
threadgroup float x_sum64[BM * 32];
#endif

#if STAGE_X != 0 || SUM64_TG != 0
{
  const int k_base = int(tid) * 8;
  const int g64 = int(tid >> 3);
  const int sub = int(tid & 7u);
  const bool valid_k = (k_base < K);
  for (int m = 0; m < BM; ++m) {
#if SUM64_TG != 0
    float s8 = 0.0f;
#endif
    if (valid_k) {
      const device vec<XT, 4>* xr = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + size_t(k_base));
      const half4 x0 = half4(xr[0]);
      const half4 x1 = half4(xr[1]);
#if STAGE_X == 1
      x_tg[size_t(m) * 512u + size_t(tid) * 2u + 0u] = x0;
      x_tg[size_t(m) * 512u + size_t(tid) * 2u + 1u] = x1;
#elif STAGE_X == 2
      if (tid < 128u) {
        x_tg[size_t(m) * 256u + size_t(tid) * 2u + 0u] = x0;
        x_tg[size_t(m) * 256u + size_t(tid) * 2u + 1u] = x1;
      }
#endif
#if SUM64_TG != 0
      s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
         + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
#endif
    }
#if SUM64_TG != 0
    s8 += simd_shuffle_xor(s8, 1);
    s8 += simd_shuffle_xor(s8, 2);
    s8 += simd_shuffle_xor(s8, 4);
    if (sub == 0 && g64 < ng64) {
      x_sum64[m * 32 + g64] = s8;
    }
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif

const ushort4 q2_mask_h = ushort4(0x6400u);
const half4 q2_bias_h = half4(1024.0h);
#define Q2_DECODE16(u_, h0_, h1_, h2_, h3_)                                               \
  do {                                                                                    \
    const uint uv_ = (u_);                                                                \
    const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);         \
    const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
    const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
    const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
    (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                                  \
    (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                                  \
    (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                                  \
    (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                                  \
  } while (0)

#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
threadgroup float tg_v[BM * NSG];
threadgroup int tg_i[BM * NSG];
float best_v[BM];
int best_i[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
  best_v[m] = -INFINITY;
  best_i[m] = VOCAB;
}
#else
threadgroup float tg_v[BM * ROWS_PASS];
threadgroup int tg_i[BM * ROWS_PASS];
constexpr int M_SLOTS = (BM + NSG - 1) / NSG;
#if NEED_LSE != 0
float acc_max[M_SLOTS];
float acc_sum[M_SLOTS];
#pragma clang loop unroll(full)
for (int ms = 0; ms < M_SLOTS; ++ms) {
  acc_max[ms] = -INFINITY;
  acc_sum[ms] = 0.0f;
}
#endif
float top_v[M_SLOTS];
int top_i[M_SLOTS];
#pragma clang loop unroll(full)
for (int ms = 0; ms < M_SLOTS; ++ms) {
  top_v[ms] = -INFINITY;
  top_i[ms] = VOCAB;
}
#endif

for (int p = 0; p < N_PASSES; ++p) {
  const int n = n0 + p * ROWS_PASS + int(sgi) * ROWS_SG + row_in_sg;
  const bool live_n = n < VOCAB;
  const int n_safe = min(n, VOCAB - 1);

  const device uchar* w_row = wq_q2 + size_t(n_safe) * size_t(K / 4);
  const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
  const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

  float acc[BM];
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if (lk < ng64) {
    uint4 pw_cur = *(const device uint4*)(w_row + size_t(lk) * 16u);
    half qs_cur = ws_row[lk];
    half qb_cur = wb_row[lk];
    for (int g = lk; g < ng64; g += LPR) {
      uint4 pw_nxt = uint4(0);
      half qs_nxt = 0.0h;
      half qb_nxt = 0.0h;
      const int g_nxt = g + LPR;
      if (g_nxt < ng64) {
        pw_nxt = *(const device uint4*)(w_row + size_t(g_nxt) * 16u);
        qs_nxt = ws_row[g_nxt];
        qb_nxt = wb_row[g_nxt];
      }
      const float qs_f = float(qs_cur);
      const float qb_f = float(qb_cur);

      half4 h0, h1, h2, h3, h4, h5, h6, h7;
      Q2_DECODE16(pw_cur.x, h0, h1, h2, h3);
      Q2_DECODE16(pw_cur.y, h4, h5, h6, h7);
      float d_grp[BM];
#if SUM64_TG == 0
      float s_grp[BM];
#endif
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if STAGE_X == 1
        const threadgroup half4* xp = &x_tg[size_t(m) * 512u + size_t(g) * 16u];
        const half4 x0 = xp[0]; const half4 x1 = xp[1]; const half4 x2 = xp[2]; const half4 x3 = xp[3];
        const half4 x4 = xp[4]; const half4 x5 = xp[5]; const half4 x6 = xp[6]; const half4 x7 = xp[7];
#elif STAGE_X == 2
        half4 x0, x1, x2, x3, x4, x5, x6, x7;
        if (g < 16) {
          const threadgroup half4* xp = &x_tg[size_t(m) * 256u + size_t(g) * 16u];
          x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
          x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
        } else {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + size_t(g) * 64u);
          x0 = half4(xp[0]); x1 = half4(xp[1]); x2 = half4(xp[2]); x3 = half4(xp[3]);
          x4 = half4(xp[4]); x5 = half4(xp[5]); x6 = half4(xp[6]); x7 = half4(xp[7]);
        }
#else
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + size_t(g) * 64u);
        const half4 x0 = half4(xp[0]); const half4 x1 = half4(xp[1]); const half4 x2 = half4(xp[2]); const half4 x3 = half4(xp[3]);
        const half4 x4 = half4(xp[4]); const half4 x5 = half4(xp[5]); const half4 x6 = half4(xp[6]); const half4 x7 = half4(xp[7]);
#endif
        half4 ha = h0 * x0;
        ha = fma(h1, x1, ha);
        ha = fma(h2, x2, ha);
        ha = fma(h3, x3, ha);
        ha = fma(h4, x4, ha);
        ha = fma(h5, x5, ha);
        ha = fma(h6, x6, ha);
        ha = fma(h7, x7, ha);
        d_grp[m] = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
#if SUM64_TG == 0
        const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        s_grp[m] = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
#endif
      }

      Q2_DECODE16(pw_cur.z, h0, h1, h2, h3);
      Q2_DECODE16(pw_cur.w, h4, h5, h6, h7);
#pragma clang loop unroll(full)
      for (int m = 0; m < BM; ++m) {
#if STAGE_X == 1
        const threadgroup half4* xp = &x_tg[size_t(m) * 512u + size_t(g) * 16u + 8u];
        const half4 x0 = xp[0]; const half4 x1 = xp[1]; const half4 x2 = xp[2]; const half4 x3 = xp[3];
        const half4 x4 = xp[4]; const half4 x5 = xp[5]; const half4 x6 = xp[6]; const half4 x7 = xp[7];
#elif STAGE_X == 2
        half4 x0, x1, x2, x3, x4, x5, x6, x7;
        if (g < 16) {
          const threadgroup half4* xp = &x_tg[size_t(m) * 256u + size_t(g) * 16u + 8u];
          x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
          x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
        } else {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + size_t(g) * 64u + 32u);
          x0 = half4(xp[0]); x1 = half4(xp[1]); x2 = half4(xp[2]); x3 = half4(xp[3]);
          x4 = half4(xp[4]); x5 = half4(xp[5]); x6 = half4(xp[6]); x7 = half4(xp[7]);
        }
#else
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + size_t(g) * 64u + 32u);
        const half4 x0 = half4(xp[0]); const half4 x1 = half4(xp[1]); const half4 x2 = half4(xp[2]); const half4 x3 = half4(xp[3]);
        const half4 x4 = half4(xp[4]); const half4 x5 = half4(xp[5]); const half4 x6 = half4(xp[6]); const half4 x7 = half4(xp[7]);
#endif
        half4 ha = h0 * x0;
        ha = fma(h1, x1, ha);
        ha = fma(h2, x2, ha);
        ha = fma(h3, x3, ha);
        ha = fma(h4, x4, ha);
        ha = fma(h5, x5, ha);
        ha = fma(h6, x6, ha);
        ha = fma(h7, x7, ha);
        const float d = d_grp[m] + ((float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w)));
#if SUM64_TG != 0
        const float sx = x_sum64[m * 32 + g];
#else
        const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        const float sx = s_grp[m] + ((float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w)));
#endif
        acc[m] = fma(d, qs_f, fma(sx, qb_f, acc[m]));
      }

      pw_cur = pw_nxt;
      qs_cur = qs_nxt;
      qb_cur = qb_nxt;
    }
  }

#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    acc[m] += simd_shuffle_xor(acc[m], 1);
    acc[m] += simd_shuffle_xor(acc[m], 2);
    acc[m] += simd_shuffle_xor(acc[m], 4);
  }

  bool masked = false;
  if (lk == 0 && live_n) {
    if constexpr (HAS_MASK != 0) masked = mask[n];
  }
  const bool active = (lk == 0) && live_n && !masked;

#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
  if (lk == 0) {
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      if (active) {
        const float raw_v = float(TY(acc[m]));
        const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (metal::isfinite(cval)) {
          if (cval > best_v[m] || (cval == best_v[m] && n < best_i[m])) {
            best_v[m] = cval;
            best_i[m] = n;
          }
        }
      }
    }
  }
#else
  const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;
  if (lk == 0) {
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
      float val = -INFINITY;
      int idx = VOCAB;
      if (active) {
        const float raw_v = float(TY(acc[m]));
        const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
        if (metal::isfinite(cval)) {
          val = cval;
          idx = n;
        }
      }
      tg_v[m * ROWS_PASS + tg_row32] = val;
      tg_i[m * ROWS_PASS + tg_row32] = idx;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int m = int(sgi), slot = 0; m < BM; m += NSG, ++slot) {
    float v = tg_v[m * ROWS_PASS + int(lane)];
    int id = tg_i[m * ROWS_PASS + int(lane)];
#if NEED_LSE != 0
    const float pmax = simd_max(v);
    const float psum = simd_sum((metal::isfinite(v) && metal::isfinite(pmax)) ? metal::exp(v - pmax) : 0.0f);
    if (metal::isfinite(pmax) && psum > 0.0f) {
      if (acc_max[slot] == -INFINITY) {
        acc_max[slot] = pmax;
        acc_sum[slot] = psum;
      } else if (pmax > acc_max[slot]) {
        acc_sum[slot] = acc_sum[slot] * metal::exp(acc_max[slot] - pmax) + psum;
        acc_max[slot] = pmax;
      } else {
        acc_sum[slot] += psum * metal::exp(pmax - acc_max[slot]);
      }
    }
#endif
    if (p == 0) {
      for (uint kb = 2u; kb <= 32u; kb <<= 1) {
        for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
          const float ov = simd_shuffle_xor(v, ushort(jb));
          const int oi = simd_shuffle_xor(id, ushort(jb));
          const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
          const bool o_gt = (ov > v) || (ov == v && oi < id);
          if (o_gt == want_hi) { v = ov; id = oi; }
        }
      }
      top_v[slot] = v;
      top_i[slot] = id;
    } else {
      for (uint kb = 2u; kb <= 32u; kb <<= 1) {
        for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
          const float ov = simd_shuffle_xor(v, ushort(jb));
          const int oi = simd_shuffle_xor(id, ushort(jb));
          const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
          const bool o_gt = (ov > v) || (ov == v && oi < id);
          if (o_gt == want_hi) { v = ov; id = oi; }
        }
      }
      float mv = top_v[slot];
      int mi = top_i[slot];
      if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
      for (uint jb = 16u; jb > 0u; jb >>= 1) {
        const float ov = simd_shuffle_xor(mv, ushort(jb));
        const int oi = simd_shuffle_xor(mi, ushort(jb));
        const bool want_hi = ((lane & jb) == 0u);
        const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
        if (o_gt == want_hi) { mv = ov; mi = oi; }
      }
      top_v[slot] = mv;
      top_i[slot] = mi;
    }
  }
  if (p + 1 < N_PASSES) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
}
#undef Q2_DECODE16

#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
  float bv = best_v[m];
  int bi = best_i[m];
  const float ov8 = simd_shuffle_xor(bv, 8);
  const int oi8 = simd_shuffle_xor(bi, 8);
  if (ov8 > bv || (ov8 == bv && oi8 < bi)) { bv = ov8; bi = oi8; }
  const float ov16 = simd_shuffle_xor(bv, 16);
  const int oi16 = simd_shuffle_xor(bi, 16);
  if (ov16 > bv || (ov16 == bv && oi16 < bi)) { bv = ov16; bi = oi16; }
  if (lane == 0u) {
    tg_v[m * NSG + int(sgi)] = bv;
    tg_i[m * NSG + int(sgi)] = bi;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int m = int(sgi); m < BM; m += NSG) {
  float bv = (lane < uint(NSG)) ? tg_v[m * NSG + int(lane)] : -INFINITY;
  int bi = (lane < uint(NSG)) ? tg_i[m * NSG + int(lane)] : VOCAB;
#pragma clang loop unroll(full)
  for (ushort off = 1u; off < ushort(NSG); off <<= 1) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) {
    const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
    out_v[ms_idx] = bv;
    out_i[ms_idx] = metal::isfinite(bv) ? bi : VOCAB;
  }
}
#else
for (int m = int(sgi), slot = 0; m < BM; m += NSG, ++slot) {
  const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE != 0
  if (lane == 0u) {
    out_max[ms_idx] = acc_max[slot];
    out_sum[ms_idx] = acc_sum[slot];
  }
#endif
  if (lane < uint(TOP_K_P1)) {
    const size_t base_k = ms_idx * size_t(TOP_K_P1);
    const float bv = top_v[slot];
    out_v[base_k + size_t(lane)] = bv;
    out_i[base_k + size_t(lane)] = metal::isfinite(bv) ? top_i[slot] : VOCAB;
  }
}
#endif

#else // Q2_WIDE_M != 0

// Single-pass wide-M (M = 17..128) Q2-G64 Pass 1 scan (runtime M = x_rot_shape[0], 0-ULP exact vs M<=16):
//   WIDE_REG_W != 0 (K <= 2048, SUM64_TG == 1, TOP_K_P1 <= 8): outer p=0..3 loads pw_reg[4], qs_reg[4], qb_reg[4]
//     ONCE from DRAM into 20 registers and reuses them across all M rows tiled by TM=8 (100% register weight reuse).
//   WIDE_REG_W == 0 (K > 2048 or SUM64_TG == 0 or TOP_K_P1 > 8): outer m_base += 8, inner p=0..3 with M_SLOTS=1.
constexpr int NSG = 8;
constexpr int LPR = 8;
constexpr int ROWS_SG = 32 / LPR;
constexpr int ROWS_PASS = NSG * ROWS_SG;
constexpr int N_PASSES = 4;
constexpr int BN = ROWS_PASS * N_PASSES;
constexpr int TM = 8;

const int M = x_rot_shape[0];
const int K = wq_q2_shape[1] * 4;
const int ng64 = K / 64;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int tgid = int(threadgroup_position_in_grid.x);
const int n0 = tgid * BN;
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

const ushort4 q2_mask_h = ushort4(0x6400u);
const half4 q2_bias_h = half4(1024.0h);
#define Q2_DECODE16(u_, h0_, h1_, h2_, h3_)                                               \
  do {                                                                                    \
    const uint uv_ = (u_);                                                                \
    const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);         \
    const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
    const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
    const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
    (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                                  \
    (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                                  \
    (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                                  \
    (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                                  \
  } while (0)

#if WIDE_REG_W != 0
static_assert(WIDE_CAP >= 17 && WIDE_CAP <= 128, "WIDE_CAP");
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 8, "TOP_K_P1");
static_assert(SUM64_TG != 0, "WIDE_REG_W requires SUM64_TG");

threadgroup float x_sum64[WIDE_CAP * 32];
threadgroup float tg_v[TM * ROWS_PASS];
threadgroup int tg_i[TM * ROWS_PASS];
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
threadgroup float run_v[WIDE_CAP];
threadgroup int run_i[WIDE_CAP];
#else
threadgroup float run_v[WIDE_CAP * TOP_K_P1];
threadgroup int run_i[WIDE_CAP * TOP_K_P1];
#if NEED_LSE != 0
threadgroup float run_max[WIDE_CAP];
threadgroup float run_sum[WIDE_CAP];
#endif
#endif

{
  const int k_base = int(tid) * 8;
  const int g64 = int(tid >> 3);
  const int sub = int(tid & 7u);
  const bool valid_k = (k_base < K);
  for (int m = 0; m < M; ++m) {
    float s8 = 0.0f;
    if (valid_k) {
      const device vec<XT, 4>* xr = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + size_t(k_base));
      const half4 x0 = half4(xr[0]);
      const half4 x1 = half4(xr[1]);
      s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
         + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
    }
    s8 += simd_shuffle_xor(s8, 1);
    s8 += simd_shuffle_xor(s8, 2);
    s8 += simd_shuffle_xor(s8, 4);
    if (sub == 0 && g64 < ng64) {
      x_sum64[m * 32 + g64] = s8;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;
for (int p = 0; p < N_PASSES; ++p) {
  const int n = n0 + p * ROWS_PASS + tg_row32;
  const bool live_n = n < VOCAB;
  const int n_safe = min(n, VOCAB - 1);

  const device uchar* w_row = wq_q2 + size_t(n_safe) * size_t(K / 4);
  const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
  const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

  uint4 pw_reg[4];
  half qs_reg[4];
  half qb_reg[4];
#pragma clang loop unroll(full)
  for (int it = 0; it < 4; ++it) {
    const int g = lk + it * LPR;
    if (g < ng64) {
      pw_reg[it] = *(const device uint4*)(w_row + size_t(g) * 16u);
      qs_reg[it] = ws_row[g];
      qb_reg[it] = wb_row[g];
    } else {
      pw_reg[it] = uint4(0);
      qs_reg[it] = 0.0h;
      qb_reg[it] = 0.0h;
    }
  }

  bool masked = false;
  if (lk == 0 && live_n) {
    if constexpr (HAS_MASK != 0) masked = mask[n];
  }
  const bool active = (lk == 0) && live_n && !masked;

  for (int m_base = 0; m_base < M; m_base += TM) {
    int m_idx[TM];
    float acc[TM];
#pragma clang loop unroll(full)
    for (int ml = 0; ml < TM; ++ml) {
      m_idx[ml] = min(m_base + ml, M - 1);
      acc[ml] = 0.0f;
    }

#pragma clang loop unroll(full)
    for (int it = 0; it < 4; ++it) {
      const int g = lk + it * LPR;
      if (g < ng64) {
        const float qs_f = float(qs_reg[it]);
        const float qb_f = float(qb_reg[it]);
        const uint4 pw = pw_reg[it];

        half4 h0, h1, h2, h3, h4, h5, h6, h7;
        Q2_DECODE16(pw.x, h0, h1, h2, h3);
        Q2_DECODE16(pw.y, h4, h5, h6, h7);
        float d_grp[TM];
#pragma clang loop unroll(full)
        for (int ml = 0; ml < TM; ++ml) {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m_idx[ml]) * size_t(K) + size_t(g) * 64u);
          half4 ha = h0 * half4(xp[0]);
          ha = fma(h1, half4(xp[1]), ha);
          ha = fma(h2, half4(xp[2]), ha);
          ha = fma(h3, half4(xp[3]), ha);
          ha = fma(h4, half4(xp[4]), ha);
          ha = fma(h5, half4(xp[5]), ha);
          ha = fma(h6, half4(xp[6]), ha);
          ha = fma(h7, half4(xp[7]), ha);
          d_grp[ml] = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
        }

        Q2_DECODE16(pw.z, h0, h1, h2, h3);
        Q2_DECODE16(pw.w, h4, h5, h6, h7);
#pragma clang loop unroll(full)
        for (int ml = 0; ml < TM; ++ml) {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m_idx[ml]) * size_t(K) + size_t(g) * 64u + 32u);
          half4 ha = h0 * half4(xp[0]);
          ha = fma(h1, half4(xp[1]), ha);
          ha = fma(h2, half4(xp[2]), ha);
          ha = fma(h3, half4(xp[3]), ha);
          ha = fma(h4, half4(xp[4]), ha);
          ha = fma(h5, half4(xp[5]), ha);
          ha = fma(h6, half4(xp[6]), ha);
          ha = fma(h7, half4(xp[7]), ha);
          const float d = d_grp[ml] + ((float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w)));
          const float sx = x_sum64[m_idx[ml] * 32 + g];
          acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));
        }
      }
    }

#pragma clang loop unroll(full)
    for (int ml = 0; ml < TM; ++ml) {
      acc[ml] += simd_shuffle_xor(acc[ml], 1);
      acc[ml] += simd_shuffle_xor(acc[ml], 2);
      acc[ml] += simd_shuffle_xor(acc[ml], 4);
    }

    if (lk == 0) {
#pragma clang loop unroll(full)
      for (int ml = 0; ml < TM; ++ml) {
        float val = -INFINITY;
        int idx = VOCAB;
        if (active) {
          const float raw_v = float(TY(acc[ml]));
          const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
          if (metal::isfinite(cval)) {
            val = cval;
            idx = n;
          }
        }
        tg_v[ml * ROWS_PASS + tg_row32] = val;
        tg_i[ml * ROWS_PASS + tg_row32] = idx;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_sg = m_base + int(sgi);
    if (m_sg < M) {
      float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
      int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
      const float pmax = simd_max(v);
      const uint pidu = simd_min((v == pmax) ? uint(id) : 0xFFFFFFFFu);
      if (lane == 0u) {
        const int pid = metal::isfinite(pmax) ? int(pidu) : VOCAB;
        if (p == 0) {
          run_v[m_sg] = pmax;
          run_i[m_sg] = pid;
        } else {
          const float prev_v = run_v[m_sg];
          const int prev_i = run_i[m_sg];
          if (pmax > prev_v || (pmax == prev_v && pid < prev_i)) {
            run_v[m_sg] = pmax;
            run_i[m_sg] = pid;
          }
        }
      }
#else
#if NEED_LSE != 0
      const float pmax = simd_max(v);
      const float psum = simd_sum((metal::isfinite(v) && metal::isfinite(pmax)) ? metal::exp(v - pmax) : 0.0f);
      if (lane == 0u) {
        if (p == 0) {
          run_max[m_sg] = (metal::isfinite(pmax) && psum > 0.0f) ? pmax : -INFINITY;
          run_sum[m_sg] = (metal::isfinite(pmax) && psum > 0.0f) ? psum : 0.0f;
        } else if (metal::isfinite(pmax) && psum > 0.0f) {
          const float prev_m = run_max[m_sg];
          const float prev_s = run_sum[m_sg];
          if (prev_m == -INFINITY) {
            run_max[m_sg] = pmax;
            run_sum[m_sg] = psum;
          } else if (pmax > prev_m) {
            run_sum[m_sg] = prev_s * metal::exp(prev_m - pmax) + psum;
            run_max[m_sg] = pmax;
          } else {
            run_sum[m_sg] = prev_s + psum * metal::exp(pmax - prev_m);
          }
        }
      }
#endif
      const int run_base = m_sg * TOP_K_P1;
      if (p == 0) {
#pragma clang loop unroll(full)
        for (int r = 0; r < TOP_K_P1; ++r) {
          const float best = simd_max(v);
          const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
          const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
          if (lane == 0u) {
            run_v[run_base + r] = best;
            run_i[run_base + r] = metal::isfinite(best) ? int(best_idu) : VOCAB;
          }
          if (lane == win) {
            v = -INFINITY;
            id = VOCAB;
          }
        }
      } else {
        const float thresh_v = run_v[run_base + (TOP_K_P1 - 1)];
        const int thresh_i = run_i[run_base + (TOP_K_P1 - 1)];
        const float pass_max = simd_max(v);
        const uint pass_idu = simd_min((v == pass_max) ? uint(id) : 0xFFFFFFFFu);
        if (pass_max > thresh_v || (pass_max == thresh_v && pass_idu < uint(thresh_i))) {
          float mv = -INFINITY;
          int mi = VOCAB;
          if (lane < uint(TOP_K_P1)) {
            mv = run_v[run_base + int(lane)];
            mi = run_i[run_base + int(lane)];
          }
#pragma clang loop unroll(full)
          for (int r = 0; r < TOP_K_P1; ++r) {
            const float best = simd_max(v);
            const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
            const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
            if (lane == uint(TOP_K_P1 + r)) {
              mv = best;
              mi = metal::isfinite(best) ? int(best_idu) : VOCAB;
            }
            if (lane == win) {
              v = -INFINITY;
              id = VOCAB;
            }
          }
#pragma clang loop unroll(full)
          for (int r = 0; r < TOP_K_P1; ++r) {
            const float best = simd_max(mv);
            const uint best_idu = simd_min((mv == best) ? uint(mi) : 0xFFFFFFFFu);
            const uint win = simd_min((mv == best && uint(mi) == best_idu) ? lane : 64u);
            if (lane == 0u) {
              run_v[run_base + r] = best;
              run_i[run_base + r] = metal::isfinite(best) ? int(best_idu) : VOCAB;
            }
            if (lane == win) {
              mv = -INFINITY;
              mi = VOCAB;
            }
          }
        }
      }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

for (int m = int(sgi); m < M; m += NSG) {
  const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
  if (lane == 0u) {
    out_v[ms_idx] = run_v[m];
    out_i[ms_idx] = run_i[m];
  }
#else
#if NEED_LSE != 0
  if (lane == 0u) {
    out_max[ms_idx] = run_max[m];
    out_sum[ms_idx] = run_sum[m];
  }
#endif
  if (lane < uint(TOP_K_P1)) {
    const size_t base_k = ms_idx * size_t(TOP_K_P1);
    out_v[base_k + size_t(lane)] = run_v[m * TOP_K_P1 + int(lane)];
    out_i[base_k + size_t(lane)] = run_i[m * TOP_K_P1 + int(lane)];
  }
#endif
}

#else // WIDE_REG_W == 0
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 32, "TOP_K_P1");

#if SUM64_TG != 0
threadgroup float x_sum64[TM * 32];
#endif
#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
threadgroup float tg_v[TM * NSG];
threadgroup int tg_i[TM * NSG];
#else
threadgroup float tg_v[TM * ROWS_PASS];
threadgroup int tg_i[TM * ROWS_PASS];
#endif

for (int m_base = 0; m_base < M; m_base += TM) {
  int m_idx[TM];
#pragma clang loop unroll(full)
  for (int ml = 0; ml < TM; ++ml) {
    m_idx[ml] = min(m_base + ml, M - 1);
  }

#if SUM64_TG != 0
  {
    const int k_base = int(tid) * 8;
    const int g64 = int(tid >> 3);
    const int sub = int(tid & 7u);
    const bool valid_k = (k_base < K);
#pragma clang loop unroll(full)
    for (int ml = 0; ml < TM; ++ml) {
      float s8 = 0.0f;
      if (valid_k) {
        const device vec<XT, 4>* xr = (const device vec<XT, 4>*)(x_rot + size_t(m_idx[ml]) * size_t(K) + size_t(k_base));
        const half4 x0 = half4(xr[0]);
        const half4 x1 = half4(xr[1]);
        s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
           + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
      }
      s8 += simd_shuffle_xor(s8, 1);
      s8 += simd_shuffle_xor(s8, 2);
      s8 += simd_shuffle_xor(s8, 4);
      if (sub == 0 && g64 < ng64) {
        x_sum64[ml * 32 + g64] = s8;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif

#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
  float best_v[TM];
  int best_i[TM];
#pragma clang loop unroll(full)
  for (int ml = 0; ml < TM; ++ml) {
    best_v[ml] = -INFINITY;
    best_i[ml] = VOCAB;
  }
#else
#if NEED_LSE != 0
  float acc_max = -INFINITY;
  float acc_sum = 0.0f;
#endif
  float top_v = -INFINITY;
  int top_i = VOCAB;
#endif

  for (int p = 0; p < N_PASSES; ++p) {
    const int n = n0 + p * ROWS_PASS + int(sgi) * ROWS_SG + row_in_sg;
    const bool live_n = n < VOCAB;
    const int n_safe = min(n, VOCAB - 1);

    const device uchar* w_row = wq_q2 + size_t(n_safe) * size_t(K / 4);
    const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
    const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

    float acc[TM];
#pragma clang loop unroll(full)
    for (int ml = 0; ml < TM; ++ml) acc[ml] = 0.0f;

    if (lk < ng64) {
      uint4 pw_cur = *(const device uint4*)(w_row + size_t(lk) * 16u);
      half qs_cur = ws_row[lk];
      half qb_cur = wb_row[lk];
      for (int g = lk; g < ng64; g += LPR) {
        uint4 pw_nxt = uint4(0);
        half qs_nxt = 0.0h;
        half qb_nxt = 0.0h;
        const int g_nxt = g + LPR;
        if (g_nxt < ng64) {
          pw_nxt = *(const device uint4*)(w_row + size_t(g_nxt) * 16u);
          qs_nxt = ws_row[g_nxt];
          qb_nxt = wb_row[g_nxt];
        }
        const float qs_f = float(qs_cur);
        const float qb_f = float(qb_cur);

        half4 h0, h1, h2, h3, h4, h5, h6, h7;
        Q2_DECODE16(pw_cur.x, h0, h1, h2, h3);
        Q2_DECODE16(pw_cur.y, h4, h5, h6, h7);
        float d_grp[TM];
#if SUM64_TG == 0
        float s_grp[TM];
#endif
#pragma clang loop unroll(full)
        for (int ml = 0; ml < TM; ++ml) {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m_idx[ml]) * size_t(K) + size_t(g) * 64u);
          const half4 x0 = half4(xp[0]); const half4 x1 = half4(xp[1]); const half4 x2 = half4(xp[2]); const half4 x3 = half4(xp[3]);
          const half4 x4 = half4(xp[4]); const half4 x5 = half4(xp[5]); const half4 x6 = half4(xp[6]); const half4 x7 = half4(xp[7]);
          half4 ha = h0 * x0;
          ha = fma(h1, x1, ha);
          ha = fma(h2, x2, ha);
          ha = fma(h3, x3, ha);
          ha = fma(h4, x4, ha);
          ha = fma(h5, x5, ha);
          ha = fma(h6, x6, ha);
          ha = fma(h7, x7, ha);
          d_grp[ml] = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
#if SUM64_TG == 0
          const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
          s_grp[ml] = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
#endif
        }

        Q2_DECODE16(pw_cur.z, h0, h1, h2, h3);
        Q2_DECODE16(pw_cur.w, h4, h5, h6, h7);
#pragma clang loop unroll(full)
        for (int ml = 0; ml < TM; ++ml) {
          const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m_idx[ml]) * size_t(K) + size_t(g) * 64u + 32u);
          const half4 x0 = half4(xp[0]); const half4 x1 = half4(xp[1]); const half4 x2 = half4(xp[2]); const half4 x3 = half4(xp[3]);
          const half4 x4 = half4(xp[4]); const half4 x5 = half4(xp[5]); const half4 x6 = half4(xp[6]); const half4 x7 = half4(xp[7]);
          half4 ha = h0 * x0;
          ha = fma(h1, x1, ha);
          ha = fma(h2, x2, ha);
          ha = fma(h3, x3, ha);
          ha = fma(h4, x4, ha);
          ha = fma(h5, x5, ha);
          ha = fma(h6, x6, ha);
          ha = fma(h7, x7, ha);
          const float d = d_grp[ml] + ((float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w)));
#if SUM64_TG != 0
          const float sx = x_sum64[ml * 32 + g];
#else
          const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
          const float sx = s_grp[ml] + ((float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w)));
#endif
          acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));
        }

        pw_cur = pw_nxt;
        qs_cur = qs_nxt;
        qb_cur = qb_nxt;
      }
    }

#pragma clang loop unroll(full)
    for (int ml = 0; ml < TM; ++ml) {
      acc[ml] += simd_shuffle_xor(acc[ml], 1);
      acc[ml] += simd_shuffle_xor(acc[ml], 2);
      acc[ml] += simd_shuffle_xor(acc[ml], 4);
    }

    bool masked = false;
    if (lk == 0 && live_n) {
      if constexpr (HAS_MASK != 0) masked = mask[n];
    }
    const bool active = (lk == 0) && live_n && !masked;

#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
    if (lk == 0) {
#pragma clang loop unroll(full)
      for (int ml = 0; ml < TM; ++ml) {
        if (active) {
          const float raw_v = float(TY(acc[ml]));
          const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
          if (metal::isfinite(cval)) {
            if (cval > best_v[ml] || (cval == best_v[ml] && n < best_i[ml])) {
              best_v[ml] = cval;
              best_i[ml] = n;
            }
          }
        }
      }
    }
#else
    const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;
    if (lk == 0) {
#pragma clang loop unroll(full)
      for (int ml = 0; ml < TM; ++ml) {
        float val = -INFINITY;
        int idx = VOCAB;
        if (active) {
          const float raw_v = float(TY(acc[ml]));
          const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
          if (metal::isfinite(cval)) {
            val = cval;
            idx = n;
          }
        }
        tg_v[ml * ROWS_PASS + tg_row32] = val;
        tg_i[ml * ROWS_PASS + tg_row32] = idx;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int m_sg = m_base + int(sgi);
    if (m_sg < M) {
      float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
      int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
#if NEED_LSE != 0
      const float pmax = simd_max(v);
      const float psum = simd_sum((metal::isfinite(v) && metal::isfinite(pmax)) ? metal::exp(v - pmax) : 0.0f);
      if (metal::isfinite(pmax) && psum > 0.0f) {
        if (acc_max == -INFINITY) {
          acc_max = pmax;
          acc_sum = psum;
        } else if (pmax > acc_max) {
          acc_sum = acc_sum * metal::exp(acc_max - pmax) + psum;
          acc_max = pmax;
        } else {
          acc_sum += psum * metal::exp(pmax - acc_max);
        }
      }
#endif
      if (p == 0) {
        for (uint kb = 2u; kb <= 32u; kb <<= 1) {
          for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
            const float ov = simd_shuffle_xor(v, ushort(jb));
            const int oi = simd_shuffle_xor(id, ushort(jb));
            const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
            const bool o_gt = (ov > v) || (ov == v && oi < id);
            if (o_gt == want_hi) { v = ov; id = oi; }
          }
        }
        top_v = v;
        top_i = id;
      } else {
        for (uint kb = 2u; kb <= 32u; kb <<= 1) {
          for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
            const float ov = simd_shuffle_xor(v, ushort(jb));
            const int oi = simd_shuffle_xor(id, ushort(jb));
            const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
            const bool o_gt = (ov > v) || (ov == v && oi < id);
            if (o_gt == want_hi) { v = ov; id = oi; }
          }
        }
        float mv = top_v;
        int mi = top_i;
        if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
        for (uint jb = 16u; jb > 0u; jb >>= 1) {
          const float ov = simd_shuffle_xor(mv, ushort(jb));
          const int oi = simd_shuffle_xor(mi, ushort(jb));
          const bool want_hi = ((lane & jb) == 0u);
          const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
          if (o_gt == want_hi) { mv = ov; mi = oi; }
        }
        top_v = mv;
        top_i = mi;
      }
    }
    if (p + 1 < N_PASSES) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
  }

#if NEED_LSE == 0 && TOP_K_P1_IS_1 != 0
#pragma clang loop unroll(full)
  for (int ml = 0; ml < TM; ++ml) {
    float bv = best_v[ml];
    int bi = best_i[ml];
    const float ov8 = simd_shuffle_xor(bv, 8);
    const int oi8 = simd_shuffle_xor(bi, 8);
    if (ov8 > bv || (ov8 == bv && oi8 < bi)) { bv = ov8; bi = oi8; }
    const float ov16 = simd_shuffle_xor(bv, 16);
    const int oi16 = simd_shuffle_xor(bi, 16);
    if (ov16 > bv || (ov16 == bv && oi16 < bi)) { bv = ov16; bi = oi16; }
    if (lane == 0u) {
      tg_v[ml * NSG + int(sgi)] = bv;
      tg_i[ml * NSG + int(sgi)] = bi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int m_sg = m_base + int(sgi);
  if (m_sg < M) {
    float bv = (lane < uint(NSG)) ? tg_v[int(sgi) * NSG + int(lane)] : -INFINITY;
    int bi = (lane < uint(NSG)) ? tg_i[int(sgi) * NSG + int(lane)] : VOCAB;
#pragma clang loop unroll(full)
    for (ushort off = 1u; off < ushort(NSG); off <<= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
      const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
      out_v[ms_idx] = bv;
      out_i[ms_idx] = metal::isfinite(bv) ? bi : VOCAB;
    }
  }
#else
  const int m_sg = m_base + int(sgi);
  if (m_sg < M) {
    const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
#if NEED_LSE != 0
    if (lane == 0u) {
      out_max[ms_idx] = acc_max;
      out_sum[ms_idx] = acc_sum;
    }
#endif
    if (lane < uint(TOP_K_P1)) {
      const size_t base_k = ms_idx * size_t(TOP_K_P1);
      const float bv = top_v;
      out_v[base_k + size_t(lane)] = bv;
      out_i[base_k + size_t(lane)] = metal::isfinite(bv) ? top_i : VOCAB;
    }
  }
#endif
  if (m_base + TM < M) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif // WIDE_REG_W
#undef Q2_DECODE16
#endif // Q2_WIDE_M

#elif HINT8_STEP == 16

// Pass 2 of fast no-rerank Q2-G64 greedy argmax: 1-pass merge over NUM_TGS pairs -> top_ids [BM] i32.
// Grid: (256, BM, 1), TG: (256, 1, 1).
constexpr uint TG_SIZE = 256u;
constexpr uint NSIMD = TG_SIZE / 32u;

const uint m = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;

float bv = -INFINITY;
int bi = VOCAB;
const size_t row_off = size_t(m) * size_t(NUM_TGS);
for (uint i = tid; i < uint(NUM_TGS); i += TG_SIZE) {
  const float fv = out_v[row_off + size_t(i)];
  const int iv = out_i[row_off + size_t(i)];
  if (metal::isfinite(fv) && iv >= 0 && iv < VOCAB) {
    if (fv > bv || (fv == bv && iv < bi)) {
      bv = fv;
      bi = iv;
    }
  }
}

const float sg_max = simd_max(bv);
const uint sg_idu = simd_min((bv == sg_max) ? uint(bi) : 0xFFFFFFFFu);
threadgroup float tg_v[NSIMD];
threadgroup int tg_i[NSIMD];
if (lane == 0u) {
  tg_v[sgi] = sg_max;
  tg_i[sgi] = metal::isfinite(sg_max) ? int(sg_idu) : VOCAB;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sgi == 0u) {
  const float tv = (lane < NSIMD) ? tg_v[lane] : -INFINITY;
  const int ti = (lane < NSIMD) ? tg_i[lane] : VOCAB;
  const float best = simd_max(tv);
  const uint best_idu = simd_min((tv == best) ? uint(ti) : 0xFFFFFFFFu);
  if (lane == 0u) {
    top_ids[m] = (metal::isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
  }
}

#elif HINT8_STEP == 17

// Pass 2 of Coarse-to-Fine Q2-G64 Top-32 + HINT8 rerank:
// Unified global top-32 extraction over NUM_TGS * TOP_K_P1 candidates (+ LSE reduction when NEED_LSE != 0)
// -> exact HINT8 evaluation of ONLY 32 rows -> top_ids [BM, TOPK], top_lps [BM, TOPK] (or top_ids [BM] when NEED_LSE == 0).
// Grid: (256, BM, 1), TG: (256, 1, 1).
#ifndef NEED_LSE
#define NEED_LSE 1
#endif
#ifndef RETURN_TOPK
#define RETURN_TOPK 0
#endif
#ifndef RERANK_K
#define RERANK_K 32
#endif
constexpr uint TG_SIZE = 256u;
constexpr uint TOPK32 = uint(RERANK_K);
constexpr uint K_LOC = 8u;
constexpr uint SIMD_SIZE = 32u;
constexpr uint NSIMD = TG_SIZE / SIMD_SIZE;
constexpr uint PB = (NSIMD * TOPK32) / SIMD_SIZE;
static_assert(RERANK_K == 16 || RERANK_K == 32, "RERANK_K");
static_assert(RERANK_K == 32 || (NEED_LSE == 0 && RETURN_TOPK == 0), "RERANK_K < 32 only for greedy no-LSE");
static_assert((NEED_LSE == 0 && RETURN_TOPK == 0) || (TOPK >= 1 && TOPK <= 32), "TOPK");
static_assert(TOP_K_P1 >= 1 && TOP_K_P1 <= 32, "TOP_K_P1");

const uint m = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sgi = simdgroup_index_in_threadgroup;

const size_t row_off = size_t(m) * size_t(NUM_TGS);
#if NEED_LSE != 0
// 1. Reduce out_max / out_sum [BM, NUM_TGS] into per-simdgroup LSE accumulators.
float cur_m = -INFINITY;
float cur_s = 0.0f;
for (uint col = tid; col < uint(NUM_TGS); col += TG_SIZE) {
  const size_t ms_idx = row_off + size_t(col);
  const float bm = out_max[ms_idx];
  const float bs = out_sum[ms_idx];
  if (metal::isfinite(bm) && metal::isfinite(bs) && bs > 0.0f) {
    if (cur_m == -INFINITY) {
      cur_m = bm;
      cur_s = bs;
    } else if (bm > cur_m) {
      cur_s = cur_s * metal::exp(cur_m - bm) + bs;
      cur_m = bm;
    } else {
      cur_s += bs * metal::exp(bm - cur_m);
    }
  }
}
const float sg_m = simd_max(cur_m);
const float sg_s = simd_sum((metal::isfinite(cur_m) && metal::isfinite(sg_m)) ? (cur_s * metal::exp(cur_m - sg_m)) : 0.0f);
threadgroup float tg_m[NSIMD];
threadgroup float tg_s[NSIMD];
if (lane == 0u) {
  tg_m[sgi] = sg_m;
  tg_s[sgi] = sg_s;
}
#endif

// 2. Stride over Pass 1 candidates [BM, NUM_TGS * TOP_K_P1], keeping sorted top-K_LOC in registers.
float lv[K_LOC];
int li[K_LOC];
#pragma clang loop unroll(full)
for (uint j = 0; j < K_LOC; ++j) {
  lv[j] = -INFINITY;
  li[j] = VOCAB;
}
const size_t cand_base = row_off * size_t(TOP_K_P1);
const uint total_cands = uint(NUM_TGS) * uint(TOP_K_P1);
for (uint i = tid; i < total_cands; i += TG_SIZE) {
  const float fv = out_v[cand_base + size_t(i)];
  const int iv = out_i[cand_base + size_t(i)];
  if (metal::isfinite(fv) && iv >= 0 && iv < VOCAB) {
    if (fv > lv[K_LOC - 1u] || (fv == lv[K_LOC - 1u] && iv < li[K_LOC - 1u])) {
      float cv = fv;
      int ci = iv;
#pragma clang loop unroll(full)
      for (uint j = 0; j < K_LOC; ++j) {
        const bool gt = (cv > lv[j]) || (cv == lv[j] && ci < li[j]);
        const float tv = lv[j];
        const int ti = li[j];
        lv[j] = gt ? cv : tv;
        li[j] = gt ? ci : ti;
        cv = gt ? tv : cv;
        ci = gt ? ti : ci;
      }
    }
  }
}

// 3. Per-simdgroup top-32 extraction into TG memory.
threadgroup float sc_v[NSIMD * TOPK32];
threadgroup int sc_i[NSIMD * TOPK32];
for (uint r = 0; r < TOPK32; ++r) {
  const float best = simd_max(lv[0]);
  const uint best_idu = simd_min((lv[0] == best) ? uint(li[0]) : 0xFFFFFFFFu);
  const uint win = simd_min((lv[0] == best && uint(li[0]) == best_idu) ? lane : 64u);
  if (lane == 0u) {
    sc_v[sgi * TOPK32 + r] = best;
    sc_i[sgi * TOPK32 + r] = metal::isfinite(best) ? int(best_idu) : VOCAB;
  }
  if (lane == win) {
#pragma clang loop unroll(full)
    for (uint j = 0; j + 1u < K_LOC; ++j) {
      lv[j] = lv[j + 1u];
      li[j] = li[j + 1u];
    }
    lv[K_LOC - 1u] = -INFINITY;
    li[K_LOC - 1u] = VOCAB;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup int tg_cand_ids[TOPK32];
#if NEED_LSE != 0
threadgroup float tg_cand_q2[TOPK32];
threadgroup float tg_q2_gmax;
threadgroup float tg_q2_gsum;
threadgroup float tg_tail_q2;
#endif

if (sgi == 0u) {
  float v2[PB];
  int i2[PB];
#pragma clang loop unroll(full)
  for (uint t = 0; t < PB; ++t) {
    const uint p = t * SIMD_SIZE + lane;
    v2[t] = sc_v[p];
    i2[t] = sc_i[p];
  }
  uint tk2 = 0u;
  float bv2 = -INFINITY;
  int bi2 = VOCAB;
  uint bs2 = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
  for (uint t = 0; t < PB; ++t) {
    if (v2[t] > bv2 || (v2[t] == bv2 && i2[t] < bi2)) {
      bv2 = v2[t]; bi2 = i2[t]; bs2 = t;
    }
  }
  for (uint r = 0; r < TOPK32; ++r) {
    const float best = simd_max(bv2);
    const uint best_idu = simd_min((bv2 == best) ? uint(bi2) : 0xFFFFFFFFu);
    if (bs2 != 0xFFFFFFFFu && bv2 == best && uint(bi2) == best_idu) {
      tk2 |= (1u << bs2);
      bv2 = -INFINITY; bi2 = VOCAB; bs2 = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
      for (uint t = 0; t < PB; ++t) {
        if ((tk2 & (1u << t)) != 0u) continue;
        if (v2[t] > bv2 || (v2[t] == bv2 && i2[t] < bi2)) {
          bv2 = v2[t]; bi2 = i2[t]; bs2 = t;
        }
      }
    }
    if (lane == 0u) {
      const bool valid = metal::isfinite(best) && (best_idu < uint(VOCAB));
      tg_cand_ids[r] = valid ? int(best_idu) : VOCAB;
#if NEED_LSE != 0
      tg_cand_q2[r] = valid ? best : -INFINITY;
#endif
    }
  }
#if NEED_LSE != 0
} else if (sgi == 1u) {
  const float tm = (lane < NSIMD) ? tg_m[lane] : -INFINITY;
  const float ts = (lane < NSIMD) ? tg_s[lane] : 0.0f;
  const float gm = simd_max(tm);
  const float gs = simd_sum((metal::isfinite(tm) && metal::isfinite(gm)) ? (ts * metal::exp(tm - gm)) : 0.0f);
  if (lane == 0u) {
    tg_q2_gmax = gm;
    tg_q2_gsum = gs;
  }
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#if NEED_LSE != 0
if (sgi == 0u) {
  const float q2v = tg_cand_q2[lane];
  const float q2gm = tg_q2_gmax;
  const float s32_q2 = simd_sum((metal::isfinite(q2v) && metal::isfinite(q2gm)) ? metal::exp(q2v - q2gm) : 0.0f);
  if (lane == 0u) {
    tg_tail_q2 = metal::max(0.0f, tg_q2_gsum - s32_q2);
  }
}
#endif

// Exact HINT8 evaluation of ONLY the 32 candidate rows: 8 SGs * 2 rows/SG = 16 rows/pass, 2 passes.
constexpr int LPR = 16;
constexpr int ROWS_SG = 2;
const int N_TOT = wq_shape[0];
const int K = wq_shape[1];
const int nb = K / 256;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const float softcap = as_type<float>(uint(SOFTCAP_BITS));
const float inv_softcap = as_type<float>(uint(INV_SOFTCAP_BITS));

threadgroup float tg_h8_v[TOPK32];

constexpr int N_PASSES = int(TOPK32 / 16u);
for (int pass = 0; pass < N_PASSES; ++pass) {
  const int r = pass * 16 + int(sgi) * ROWS_SG + row_in_sg;
  const int cand_id = tg_cand_ids[r];
  if (cand_id < VOCAB) {
    const device int8_t* w_row = wq + size_t(cand_id) * size_t(K);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      const int k = b * 256 + lk * 16;
      const uint4 w4 = *(const device uint4*)(w_row + k);
      const char4 c0 = as_type<char4>(w4.x);
      const char4 c1 = as_type<char4>(w4.y);
      const char4 c2 = as_type<char4>(w4.z);
      const char4 c3 = as_type<char4>(w4.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + k);
      const float d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
#if IS_ROW_MODE != 0
      acc += d;
#else
      const float ws_cur = float(ws[size_t(b) * size_t(N_TOT) + size_t(cand_id)]);
      acc = fma(d, ws_cur, acc);
#endif
    }
#pragma clang loop unroll(full)
    for (ushort off = 1; off < ushort(LPR); off <<= 1) {
      acc += simd_shuffle_xor(acc, off);
    }
    if (lk == 0) {
#if IS_ROW_MODE != 0
      const float raw_v = float(TY(acc * float(ws[cand_id])));
#else
      const float raw_v = float(TY(acc));
#endif
      const float cval = (SOFTCAP_BITS != 0) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
      tg_h8_v[r] = metal::isfinite(cval) ? cval : -INFINITY;
    }
  } else {
    if (lk == 0) tg_h8_v[r] = -INFINITY;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sgi != 0u) return;

float v = (lane < TOPK32) ? tg_h8_v[lane] : -INFINITY;
int id = (lane < TOPK32) ? tg_cand_ids[lane] : VOCAB;
#if NEED_LSE != 0
const float h8_max = simd_max(v);
const float s32_h8 = simd_sum((metal::isfinite(v) && metal::isfinite(h8_max)) ? metal::exp(v - h8_max) : 0.0f);
const float q2_gm = tg_q2_gmax;
const float tail_rel = (metal::isfinite(q2_gm) && metal::isfinite(h8_max)) ? (tg_tail_q2 * metal::exp(q2_gm - h8_max)) : 0.0f;
const float z_tot = s32_h8 + tail_rel;
const float lse = (h8_max > -INFINITY && z_tot > 0.0f) ? (h8_max + metal::log(z_tot)) : 0.0f;

#pragma clang loop unroll(full)
for (int r = 0; r < TOPK; ++r) {
  const float best = simd_max(v);
  const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
  const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
  if (lane == 0u) {
    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
    top_ids[out_at] = (best > -INFINITY && h8_max > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
    top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best - lse) : -INFINITY;
  }
  if (lane == win) {
    v = -INFINITY;
    id = VOCAB;
  }
}
#elif RETURN_TOPK != 0
#pragma clang loop unroll(full)
for (int r = 0; r < TOPK; ++r) {
  const float best = simd_max(v);
  const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
  const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
  if (lane == 0u) {
    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
    top_ids[out_at] = (best > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
    top_lps[out_at] = (best > -INFINITY) ? best : -INFINITY;
  }
  if (lane == win) {
    v = -INFINITY;
    id = VOCAB;
  }
}
#else
const float best = simd_max(v);
const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
if (lane == 0u) {
  top_ids[m] = (metal::isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
}
#endif

#elif HINT8_STEP == 18

// Coalesced multi-row affine Q4-G64 GEMV (M = 1..16, K % 256 == 0).
// Inputs: x_rot [BM, K] XT, w [N, K/8] uint32 (MLX affine Q4-G64), scales [N, K/64] ST, biases [N, K/64] BT.
// Output: y [BM, N] TY.
// Grid: (ceil(N / 16) * 128, 1, 1), TG: (128, 1, 1).
#ifndef STAGE_X
#define STAGE_X 0
#endif
#ifndef SUM64_TG
#define SUM64_TG 0
#endif

constexpr int NSG = 4;
constexpr int LPR = 8;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;
static_assert(BM >= 1 && BM <= 16, "BM");
static_assert(K_DIM >= 256 && (K_DIM % 256) == 0, "K_DIM");
constexpr int NG64 = K_DIM / 64;
constexpr int NB = K_DIM / 256;
constexpr size_t SMEM_X_BYTES = (STAGE_X != 0) ? (size_t(BM) * size_t(K_DIM / 4) * sizeof(half4)) : 0;
constexpr size_t SMEM_SUM_BYTES = (SUM64_TG != 0) ? (size_t(BM) * size_t(NG64) * sizeof(float)) : 0;
static_assert(SMEM_X_BYTES + SMEM_SUM_BYTES <= 16384, "TG SMEM must be <= 16 KB");

const int N = w_shape[0];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int n = n0 + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);

#if STAGE_X != 0
threadgroup half4 x_tg[BM * (K_DIM / 4)];
#endif
#if SUM64_TG != 0
threadgroup float x_sum64[BM * NG64];
#endif

#if STAGE_X != 0 || SUM64_TG != 0
{
  const int g_step = int(tid >> 4);
  const int sub = int(tid & 15u);
  for (int g = g_step; g < NG64; g += 8) {
    const int idx4 = g * 16 + sub;
    for (int m = 0; m < BM; ++m) {
      const half4 xv = half4(*(const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K_DIM) + size_t(idx4) * 4u));
#if STAGE_X != 0
      x_tg[size_t(m) * size_t(K_DIM / 4) + size_t(idx4)] = xv;
#endif
#if SUM64_TG != 0
      float s4 = (float(xv.x) + float(xv.y)) + (float(xv.z) + float(xv.w));
      s4 += simd_shuffle_xor(s4, ushort(1));
      s4 += simd_shuffle_xor(s4, ushort(2));
      s4 += simd_shuffle_xor(s4, ushort(4));
      s4 += simd_shuffle_xor(s4, ushort(8));
      if (sub == 0) {
        x_sum64[size_t(m) * size_t(NG64) + size_t(g)] = s4;
      }
#endif
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif

const device uint* w_row = w + size_t(n_safe) * size_t(K_DIM / 8);
const device ST* ws_row = scales + size_t(n_safe) * size_t(NG64);
const device BT* wb_row = biases + size_t(n_safe) * size_t(NG64);

const ushort4 q4_mask_h = ushort4(0x6400u);
const half4 q4_bias_h = half4(1024.0h);
#define Q4A_DECODE8(u_, w_lo_, w_hi_)                                                        \
  do {                                                                                       \
    const uint uv_ = (u_);                                                                   \
    const ushort4 nl_ = ushort4(uv_, uv_ >> 4, uv_ >> 8, uv_ >> 12) & ushort4(0xFu);         \
    const ushort4 nh_ = ushort4(uv_ >> 16, uv_ >> 20, uv_ >> 24, uv_ >> 28) & ushort4(0xFu); \
    (w_lo_) = as_type<half4>(nl_ | q4_mask_h) - q4_bias_h;                                   \
    (w_hi_) = as_type<half4>(nh_ | q4_mask_h) - q4_bias_h;                                   \
  } while (0)

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

{
  uint4 pw_cur = *(const device uint4*)(w_row + size_t(lk) * 4u);
  float ws_cur = float(ws_row[lk >> 1]);
  float wb_cur = float(wb_row[lk >> 1]);
  for (int b = 0; b < NB; ++b) {
    uint4 pw_nxt = uint4(0);
    float ws_nxt = 0.0f;
    float wb_nxt = 0.0f;
    if (b + 1 < NB) {
      pw_nxt = *(const device uint4*)(w_row + size_t(b + 1) * 32u + size_t(lk) * 4u);
      const int g_nxt = (b + 1) * 4 + (lk >> 1);
      ws_nxt = float(ws_row[g_nxt]);
      wb_nxt = float(wb_row[g_nxt]);
    }
    half4 w0, w1, w2, w3, w4, w5, w6, w7;
    Q4A_DECODE8(pw_cur.x, w0, w1);
    Q4A_DECODE8(pw_cur.y, w2, w3);
    Q4A_DECODE8(pw_cur.z, w4, w5);
    Q4A_DECODE8(pw_cur.w, w6, w7);
    const int k = b * 256 + lk * 32;
#if SUM64_TG != 0
    const int g = b * 4 + (lk >> 1);
#endif
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
#if STAGE_X != 0
      const threadgroup half4* xp = x_tg + size_t(m) * size_t(K_DIM / 4) + size_t(k >> 2);
      const half4 x0 = xp[0]; const half4 x1 = xp[1]; const half4 x2 = xp[2]; const half4 x3 = xp[3];
      const half4 x4 = xp[4]; const half4 x5 = xp[5]; const half4 x6 = xp[6]; const half4 x7 = xp[7];
      half4 ha = w0 * x0;
      ha = fma(w1, x1, ha);
      ha = fma(w2, x2, ha);
      ha = fma(w3, x3, ha);
      ha = fma(w4, x4, ha);
      ha = fma(w5, x5, ha);
      ha = fma(w6, x6, ha);
      ha = fma(w7, x7, ha);
      const float d = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
#if SUM64_TG != 0
      acc[m] = fma(d, ws_cur, acc[m]);
      if ((lk & 1) == 0) {
        acc[m] = fma(x_sum64[size_t(m) * size_t(NG64) + size_t(g)], wb_cur, acc[m]);
      }
#else
      const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
      const float sx = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
      acc[m] = fma(d, ws_cur, fma(sx, wb_cur, acc[m]));
#endif
#else
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K_DIM) + size_t(k));
      if constexpr (sizeof(XT) == 4) {
        const float4 x0 = float4(xp[0]); const float4 x1 = float4(xp[1]); const float4 x2 = float4(xp[2]); const float4 x3 = float4(xp[3]);
        const float4 x4 = float4(xp[4]); const float4 x5 = float4(xp[5]); const float4 x6 = float4(xp[6]); const float4 x7 = float4(xp[7]);
        const float d = dot(x0, float4(w0)) + dot(x1, float4(w1)) + dot(x2, float4(w2)) + dot(x3, float4(w3))
                      + dot(x4, float4(w4)) + dot(x5, float4(w5)) + dot(x6, float4(w6)) + dot(x7, float4(w7));
#if SUM64_TG != 0
        acc[m] = fma(d, ws_cur, acc[m]);
        if ((lk & 1) == 0) {
          acc[m] = fma(x_sum64[size_t(m) * size_t(NG64) + size_t(g)], wb_cur, acc[m]);
        }
#else
        const float4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        const float sx = (xs.x + xs.y) + (xs.z + xs.w);
        acc[m] = fma(d, ws_cur, fma(sx, wb_cur, acc[m]));
#endif
      } else {
        const half4 x0 = half4(xp[0]); const half4 x1 = half4(xp[1]); const half4 x2 = half4(xp[2]); const half4 x3 = half4(xp[3]);
        const half4 x4 = half4(xp[4]); const half4 x5 = half4(xp[5]); const half4 x6 = half4(xp[6]); const half4 x7 = half4(xp[7]);
        half4 ha = w0 * x0;
        ha = fma(w1, x1, ha);
        ha = fma(w2, x2, ha);
        ha = fma(w3, x3, ha);
        ha = fma(w4, x4, ha);
        ha = fma(w5, x5, ha);
        ha = fma(w6, x6, ha);
        ha = fma(w7, x7, ha);
        const float d = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
#if SUM64_TG != 0
        acc[m] = fma(d, ws_cur, acc[m]);
        if ((lk & 1) == 0) {
          acc[m] = fma(x_sum64[size_t(m) * size_t(NG64) + size_t(g)], wb_cur, acc[m]);
        }
#else
        const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        const float sx = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
        acc[m] = fma(d, ws_cur, fma(sx, wb_cur, acc[m]));
#endif
      }
#endif
    }
    pw_cur = pw_nxt;
    ws_cur = ws_nxt;
    wb_cur = wb_nxt;
  }
}
#undef Q4A_DECODE8

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
  for (ushort off = 1; off < ushort(LPR); off <<= 1) {
    acc[m] += simd_shuffle_xor(acc[m], off);
  }
}

if (lk == 0 && live_n) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    y[size_t(m) * size_t(N) + size_t(n)] = TY(acc[m]);
  }
}

#elif HINT8_STEP == 19

// Fused HINT8 FWHT rotation + per-64-group INT8 activation quantizer + exact FP32 group sum
// for W2A8 INT8-NAX Q2-G64 Pass 1 (`TNX_Q2_WIDE_NAX_I8=1`).
// Outputs:
//   x_rot [M, K] OT (bit-for-bit identical to HINT8_STEP == 1, used by Pass-2 HINT8 rerank)
//   xq    [M, K] int8_t (per-64-group symmetric int8 quantized rotated activations)
//   xs_sum [K/64, M, 2] float (float2(0.5f * scale, exact_sum64), matching centered 2*q2 - 3).
constexpr int NSG = 4;
constexpr int RR = H_BLK / 32;
constexpr int G64_PER_HBLK = H_BLK / 64;
constexpr int LANES_PER_G64 = 64 / RR;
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
  v[r] = float(x[row + size_t(k0 + r)]) * tnx_splitmix_sign(size_t(k0 + r));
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

float amax = 0.0f;
float lsum = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < RR; ++r) {
  amax = metal::max(amax, metal::abs(v[r]));
  lsum += v[r];
}
#pragma clang loop unroll(full)
for (ushort off = 1u; off < ushort(LANES_PER_G64); off <<= 1) {
  amax = metal::max(amax, simd_shuffle_xor(amax, off));
  lsum += simd_shuffle_xor(lsum, off);
}
const bool finite_g = metal::isfinite(amax) && metal::isfinite(lsum);
const bool valid_scale = (amax > 1e-30f) && finite_g;
const float scale = valid_scale ? (amax / 127.0f) : 0.0f;
const float inv_s = valid_scale ? (127.0f / amax) : 0.0f;

if constexpr (RR == 8) {
  if (valid_scale) {
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(metal::clamp(metal::rint(v[r] * inv_s), -127.0f, 127.0f));
      q1[r] = char(metal::clamp(metal::rint(v[4 + r] * inv_s), -127.0f, 127.0f));
    }
    *(device uint2*)(xq + row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
  } else {
    *(device uint2*)(xq + row + size_t(k0)) = uint2(0u, 0u);
  }
} else if constexpr (RR == 4) {
  if (valid_scale) {
    char4 q0;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(metal::clamp(metal::rint(v[r] * inv_s), -127.0f, 127.0f));
    }
    *(device uint*)(xq + row + size_t(k0)) = as_type<uint>(q0);
  } else {
    *(device uint*)(xq + row + size_t(k0)) = 0u;
  }
} else {
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) {
    xq[row + size_t(k0 + r)] = valid_scale ? int8_t(metal::clamp(metal::rint(v[r] * inv_s), -127.0f, 127.0f)) : int8_t(0);
  }
}

if ((lane & uint(LANES_PER_G64 - 1)) == 0u) {
  const int g64 = seg * G64_PER_HBLK + int(lane) / LANES_PER_G64;
  ((device float2*)xs_sum)[size_t(g64) * size_t(M) + size_t(m)] = float2(0.5f * scale, finite_g ? lsum : 0.0f);
}

#endif
