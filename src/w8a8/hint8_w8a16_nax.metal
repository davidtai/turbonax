// turbonax_hint8_w8a16_nax: M=1..16 W8A16 NAX GEMV (bf16 pre-rotated activations x int8 RF weights).
//
// Uses 1-SG 16x32x16 `matmul2d(..., transpose_right=true, relaxed=true, multiply_accumulate)` (`execution_simdgroup`)
// to cast int8 weights to bfloat in registers and accumulate in f32 across K-slices, then multiplies once by `ws[N]`.
//
// Preprocessor defines:
//   W8A16_MULTI3  0: single x_rot [M, K] bf16; 1: multi3 x0, x1, x2 (each [M, K] bf16) with N_SPLIT0, N_SPLIT1.
//   CB_PER_TG     1 (BN=32) or 2 (BN=64).
//   KS_PER_TG     2 or 4 (CB_PER_TG * KS_PER_TG == 4 simdgroups/threadgroup).
//
// Template args:
//   dtype T       bfloat, half, or float (output y [M, N]).
//   int MAX_M     8 or 16.
//   int N_SPLIT0, N_SPLIT1 (when W8A16_MULTI3 == 1; multiples of 32, 0 < N_SPLIT0 <= N_SPLIT1 <= N).
//
// Grid: (ceil(N / (32 * CB_PER_TG)) * 128, 1, 1), threadgroup: (128, 1, 1).
// Compiled with src/mpp.metal header.

static_assert(W8A16_MULTI3 == 0 || W8A16_MULTI3 == 1, "W8A16_MULTI3");
static_assert(CB_PER_TG == 1 || CB_PER_TG == 2, "CB_PER_TG");
static_assert(KS_PER_TG == 2 || KS_PER_TG == 4, "KS_PER_TG");
static_assert(CB_PER_TG * KS_PER_TG == 4, "NSG == 4");
static_assert(MAX_M == 8 || MAX_M == 16, "MAX_M");

#if W8A16_MULTI3
const int M = x0_shape[0];
const int K = x0_shape[1];
#else
const int M = x_rot_shape[0];
const int K = x_rot_shape[1];
#endif
const int N = wq_shape[0];

const int tg_x = int(threadgroup_position_in_grid.x);
const int tg_col0 = tg_x * (32 * CB_PER_TG);
if (tg_col0 >= N) return;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int cb = int(sg) / KS_PER_TG;
const int ks = int(sg) % KS_PER_TG;
const int col0 = tg_col0 + cb * 32;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);

int wrow[4];
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
  wrow[j] = min(col0 + int(fm) + 8 * j, N - 1);
}

#if W8A16_MULTI3
const device bfloat* x_ptr = (col0 < N_SPLIT0) ? x0 : ((col0 < N_SPLIT1) ? x1 : x2);
#else
const device bfloat* x_ptr = x_rot;
#endif

const bool live0 = int(fm) < M;
const device bfloat* xa0 = x_ptr + size_t(live0 ? int(fm) : 0) * size_t(K) + fn;
const bool live1 = (MAX_M > 8) && ((int(fm) + 8) < M);
const device bfloat* xa1 = x_ptr + size_t(live1 ? (int(fm) + 8) : 0) * size_t(K) + fn;

constexpr auto desc = matmul2d_descriptor(
    16, 32, 16, false, true, true,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> gemm_op;
auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = gemm_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>, float>();

bool over = false;
const ulong hm = tnx_held_mask<16>(ct_c, over);

#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, 16, idx_) ct_c[idx_] = 0.0f;

const int nsteps = K / 16;
const int per = nsteps / KS_PER_TG;
const int s0 = ks * per;
const int s1 = s0 + per;

for (int st = s0; st < s1; ++st) {
  const int k = st * 16;
  const metal::vec<bfloat, 4> a0 = live0
      ? *(const device metal::vec<bfloat, 4>*)(xa0 + k)
      : metal::vec<bfloat, 4>(0);
#pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) ct_a[r] = a0[r];

  const metal::vec<bfloat, 4> a1 = live1
      ? *(const device metal::vec<bfloat, 4>*)(xa1 + k)
      : metal::vec<bfloat, 4>(0);
#pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) ct_a[4 + r] = a1[r];

#pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const uint w4 = *(const device uint*)(wq + size_t(wrow[j]) * size_t(K) + size_t(k) + size_t(fn));
    const char4 c = as_type<char4>(w4);
    ct_b[4 * j + 0] = bfloat(float(c.x));
    ct_b[4 * j + 1] = bfloat(float(c.y));
    ct_b[4 * j + 2] = bfloat(float(c.z));
    ct_b[4 * j + 3] = bfloat(float(c.w));
  }

  gemm_op.run(ct_a, ct_b, ct_c);
}

#if KS_PER_TG > 1
threadgroup float red[CB_PER_TG * (KS_PER_TG - 1) * 16 * 32] __attribute__((aligned(16)));
if (ks > 0) {
  const int base = (cb * (KS_PER_TG - 1) + (ks - 1)) * 512;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, 16, idx_) {
    red[base + int(idx_) * 32 + int(lane)] = ct_c[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ks != 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < KS_PER_TG; ++s) {
  const int base = (cb * (KS_PER_TG - 1) + (s - 1)) * 512;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, 16, idx_) {
    ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)];
  }
}
#endif

if (col0 >= N) return;

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (row_ < M && col0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(col0 + col_)] = T(TNX_NAN);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, 16, ct_c, idx_, row_, col_) {
    if (row_ < M && col0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(col0 + col_)] =
          T(ct_c[idx_] * float(ws[col0 + col_]));
    }
  }
}
