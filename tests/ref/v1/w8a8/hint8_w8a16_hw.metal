// turbonax_hint8_w8a16_hw: M=1..16 W8A16 NAX GEMV (bf16 pre-rotated activations x int8 RF weights,
// hardware tensor<device bfloat> x tensor<device int8_t> -> float).
//
// Uses 1-SG 16x32x(dynamic_extent) `matmul2d(..., transpose_right=true, relaxed=false, multiply)`
// (`execution_simdgroup`) directly over device tensors, reduces across K-slices, and multiplies once by `ws[N]`.
//
// Preprocessor defines:
//   W8A16_MULTI3  0: single x_rot [M, K] bf16; 1: multi3 x0, x1, x2 (each [M, K] bf16) with N_SPLIT0, N_SPLIT1.
//   CB_PER_TG     1 (BN=32) or 2 (BN=64).
//   KS_PER_TG     2 or 4 (CB_PER_TG * KS_PER_TG == 4 simdgroups/threadgroup).
//
// Template args:
//   dtype T       bfloat, half, or float (output y [M, N]).
//   int N_SPLIT0, N_SPLIT1 (when W8A16_MULTI3 == 1; multiples of 32, 0 < N_SPLIT0 <= N_SPLIT1 <= N).
//
// Grid: (ceil(N / (32 * CB_PER_TG)) * 128, 1, 1), threadgroup: (128, 1, 1).
// Compiled with src/mpp.metal header.

static_assert(W8A16_MULTI3 == 0 || W8A16_MULTI3 == 1, "W8A16_MULTI3");
static_assert(CB_PER_TG == 1 || CB_PER_TG == 2, "CB_PER_TG");
static_assert(KS_PER_TG == 2 || KS_PER_TG == 4, "KS_PER_TG");
static_assert(CB_PER_TG * KS_PER_TG == 4, "NSG == 4");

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
const int n_live = max(0, min(32, N - col0));

#if W8A16_MULTI3
const device bfloat* x_ptr = (col0 < N_SPLIT0) ? x0 : ((col0 < N_SPLIT1) ? x1 : x2);
#else
const device bfloat* x_ptr = x_rot;
#endif

const int per_k = K / KS_PER_TG;
const int k_begin = ks * per_k;
const int k_len = min(per_k, K - k_begin);

constexpr auto desc = matmul2d_descriptor(
    16, 32, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, metal::execution_simdgroup> gemm_op;

const int safe_col0 = (n_live > 0) ? col0 : 0;
const int safe_n = (n_live > 0) ? n_live : 1;
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
    (device bfloat*)x_ptr + size_t(k_begin),
    dextents<int32_t, 2>(k_len, M),
    array<int32_t, 2>({1, K}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
    (device int8_t*)wq + size_t(safe_col0) * size_t(K) + size_t(k_begin),
    dextents<int32_t, 2>(k_len, safe_n),
    array<int32_t, 2>({1, K}));
auto ct_c = gemm_op.template get_destination_cooperative_tensor<
    decltype(tA), decltype(tB), float>();

bool over = false;
const ulong hm = tnx_held_mask<16>(ct_c, over);

if (n_live > 0) {
  gemm_op.run(tA, tB, ct_c);
}

#if KS_PER_TG > 1
threadgroup float red[CB_PER_TG * (KS_PER_TG - 1) * 16 * 32] __attribute__((aligned(16)));
if (n_live > 0 && ks > 0) {
  const int base = (cb * (KS_PER_TG - 1) + (ks - 1)) * 512;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, 16, idx_) {
    red[base + int(idx_) * 32 + int(lane)] = ct_c[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ks != 0 || n_live == 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < KS_PER_TG; ++s) {
  const int base = (cb * (KS_PER_TG - 1) + (s - 1)) * 512;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, 16, idx_) {
    ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)];
  }
}
#else
if (n_live == 0) return;
#endif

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
