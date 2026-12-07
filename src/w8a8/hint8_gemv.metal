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
constexpr int NSG = GEMV_NSG;
constexpr int LPR = B_BLK / 16;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;
static_assert(NSG == 2 || NSG == 4, "GEMV_NSG");
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane) / LPR;
const int lk = int(lane) & (LPR - 1);
const int n_tg = int(threadgroup_position_in_grid.x) * BN;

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
