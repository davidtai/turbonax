// turbonax_hint8_gemv: native HINT8 decode GEMV (M = 1..16, DRAM-bandwidth optimal).
//
// Two-step dispatch from one source via `#define HINT8_STEP 1` or `2`:
//   Step 1 (`HINT8_STEP == 1`): rotates x [M, K] (bf16 or f32) -> x_rot [M, K] (float) using
//     splitmix64 signs + radix-2 FWHT butterflies + INVB (f32 nearest 1 / sqrt(H_BLK)), keeping
//     full float32 precision (zero activation quantization loss).
//     Template ints: H_BLK (64, 128, or 256), INVB (f32 bit pattern of invSqrt(H_BLK)).
//     Grid: (ceil(K / (4 * H_BLK)) * 128, M, 1), threadgroup: (128, 1, 1).
//
//   Step 2 (`HINT8_STEP == 2`): y[m, n] = TY(sum_b ws[b, n] * sum_{k in b} x_rot[m, k] * float(wq[n, k]))
//     (or ws[n] * sum_k ... when IS_ROW == 1).
//     Each threadgroup of 4 simdgroups (128 threads) computes BN = 8 output columns (weight rows),
//     with 4 lanes per row loading coalesced 16-byte uint4 (16 int8 weights) segments and all 4
//     simdgroups splitting K blocks (or 64-weight steps when IS_ROW == 1).
//     Template ints: BM (1..16), B_BLK (64, 128, or 256), IS_ROW (0 or 1).
//     Template dtype: TY (bfloat, half, or float).
//     Grid: (ceil(N / 8) * 128, 1, 1), threadgroup: (128, 1, 1).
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
  *(device float2*)(x_rot + row + size_t(k0 + r)) = float2(v[r], v[r + 1]);
}

#elif HINT8_STEP == 2

constexpr int NSG = 4;
constexpr int BN = 8;
constexpr int STEPS_PER_BLK = B_BLK / 64;
static_assert(B_BLK == 64 || B_BLK == 128 || B_BLK == 256, "B_BLK");
static_assert(BM >= 1 && BM <= 16, "BM");

const int N = wq_shape[0];
const int K = wq_shape[1];
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane >> 2);
const int lk = int(lane & 3);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int n = n0 + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);

const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

float acc[BM];
#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

#if IS_ROW
for (int st = int(sgi); st < STEPS_PER_BLK; st += NSG) {
  const int k = st * 64 + lk * 16;
  const uint4 w4 = *(const device uint4*)(w_row + k);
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
    const device float4* xp = (const device float4*)(x_rot + size_t(m) * size_t(K) + k);
    acc[m] += dot(xp[0], w0) + dot(xp[1], w1) + dot(xp[2], w2) + dot(xp[3], w3);
  }
}
#else
const int nb = K / B_BLK;
for (int b = int(sgi); b < nb; b += NSG) {
  float block_acc[BM];
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) block_acc[m] = 0.0f;
#pragma clang loop unroll(full)
  for (int st = 0; st < STEPS_PER_BLK; ++st) {
    const int k = b * B_BLK + st * 64 + lk * 16;
    const uint4 w4 = *(const device uint4*)(w_row + k);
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
      const device float4* xp = (const device float4*)(x_rot + size_t(m) * size_t(K) + k);
      block_acc[m] += dot(xp[0], w0) + dot(xp[1], w1) + dot(xp[2], w2) + dot(xp[3], w3);
    }
  }
  const float w_scale = float(ws[size_t(b) * size_t(N) + size_t(n_safe)]);
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    acc[m] = fma(block_acc[m], w_scale, acc[m]);
  }
}
#endif

#pragma clang loop unroll(full)
for (int m = 0; m < BM; ++m) {
  acc[m] += simd_shuffle_xor(acc[m], 1);
  acc[m] += simd_shuffle_xor(acc[m], 2);
}

threadgroup float part[NSG][BN][BM];
if (lk == 0) {
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) part[sgi][row_in_sg][m] = acc[m];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sgi == 0 && lk == 0 && live_n) {
#if IS_ROW
  const float w_scale = float(ws[n]);
#endif
#pragma clang loop unroll(full)
  for (int m = 0; m < BM; ++m) {
    float tot = part[0][row_in_sg][m];
#pragma clang loop unroll(full)
    for (int s = 1; s < NSG; ++s) tot += part[s][row_in_sg][m];
#if IS_ROW
    tot *= w_scale;
#endif
    y[size_t(m) * size_t(N) + size_t(n)] = TY(tot);
  }
}

#endif
