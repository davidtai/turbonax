// turbonax_hint8_w8a16_tg: M=2..8 W8A16 NAX GEMV with cooperative TG-SRAM `xs_tg` and KS_PER_TG=1.
//
// Stages x_rot[0..M-1, k..k+BK-1] (or fuses splitmix64 + FWHT when FUSED_ROT == 1) ONCE per K-tile
// cooperatively across NSG simdgroups into `threadgroup bfloat xs_tg[8][BK]`, then runs independent
// per-SG 16 x TILE_N x BK hardware `matmul2d` (`tensor<threadgroup bfloat> x tensor<device int8_t> -> float`)
// with KS_PER_TG == 1 (ZERO TG `red[]` reduction buffer, ZERO epilogue barriers).
//
// Preprocessor defines:
//   W8A16_MULTI3  0: single x_rot [M, K] (or unrotated x when FUSED_ROT == 1); 1: multi3 x0, x1, x2.
//   IS_ROW_MODE   1: ws [N] f32; 0: ws [K / BK, N] f32.
//   FUSED_ROT     0: pre-rotated bf16 x_rot; 1: unrotated x (bf16/f16/f32) rotated on-the-fly into xs_tg.
//   TILE_N        16 or 32 (per-SG N tile width).
//   NSG           1, 2, or 4 (simdgroups per threadgroup; BN = NSG * TILE_N).
//   BK            64, 128, or 256 (K-tile depth; equals H_BLK when FUSED_ROT == 1, equals B when IS_ROW_MODE == 0).
//
// Template args:
//   dtype T       bfloat, half, or float (output y [M, N]).
//   int INVB      f32 bit pattern of invSqrt(BK) (used only when FUSED_ROT == 1).
//   int N_SPLIT0, N_SPLIT1 (when W8A16_MULTI3 == 1; multiples of TILE_N).
//
// Grid: (ceil(N / (NSG * TILE_N)) * NSG * 32, 1, 1), threadgroup: (NSG * 32, 1, 1).
// Compiled with src/mpp.metal header.

static_assert(W8A16_MULTI3 == 0 || W8A16_MULTI3 == 1, "W8A16_MULTI3");
static_assert(IS_ROW_MODE == 0 || IS_ROW_MODE == 1, "IS_ROW_MODE");
static_assert(FUSED_ROT == 0 || FUSED_ROT == 1, "FUSED_ROT");
static_assert(TILE_N == 16 || TILE_N == 32, "TILE_N");
static_assert(NSG == 1 || NSG == 2 || NSG == 4, "NSG");
static_assert(BK == 64 || BK == 128 || BK == 256, "BK");
static_assert(!(W8A16_MULTI3 == 1 && FUSED_ROT == 1), "FUSED_ROT unsupported with MULTI3");

constexpr int BN = NSG * TILE_N;
constexpr int CAP = (16 * TILE_N) / 32;

#if W8A16_MULTI3
const int M = x0_shape[0];
const int K = x0_shape[1];
#elif FUSED_ROT
const int M = x_shape[0];
const int K = x_shape[1];
#else
const int M = x_rot_shape[0];
const int K = x_rot_shape[1];
#endif
const int N = wq_shape[0];

const int tg_col0 = int(threadgroup_position_in_grid.x) * BN;
if (tg_col0 >= N) return;

const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int col0 = tg_col0 + int(sg) * TILE_N;
const int n_live = max(0, min(TILE_N, N - col0));

#if W8A16_MULTI3
const bool same_tg_x = (tg_col0 + BN <= N_SPLIT0) ||
                       (tg_col0 >= N_SPLIT1) ||
                       (tg_col0 >= N_SPLIT0 && tg_col0 + BN <= N_SPLIT1);
const device bfloat* x_tg_src = (tg_col0 < N_SPLIT0) ? x0 : ((tg_col0 < N_SPLIT1) ? x1 : x2);
const device bfloat* x_sg_src = (col0 < N_SPLIT0) ? x0 : ((col0 < N_SPLIT1) ? x1 : x2);
#elif FUSED_ROT
constexpr bool same_tg_x = true;
#else
constexpr bool same_tg_x = true;
const device bfloat* x_tg_src = x_rot;
#endif

threadgroup bfloat xs_tg[8][BK] __attribute__((aligned(16)));

#if IS_ROW_MODE != 0
constexpr auto desc = matmul2d_descriptor(
    16, TILE_N, BK, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
#else
constexpr auto desc = matmul2d_descriptor(
    16, TILE_N, BK, false, true, false,
    matmul2d_descriptor::mode::multiply);
#endif
matmul2d<desc, metal::execution_simdgroup> gemm_op;

const int safe_col0 = (n_live > 0) ? col0 : 0;
const int safe_n = (n_live > 0) ? n_live : 1;

auto ct_c = gemm_op.template get_destination_cooperative_tensor<
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>,
    float>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);

#if IS_ROW_MODE != 0
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0.0f;
#else
float acc[CAP];
int wcol[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) {
  acc[i] = 0.0f;
  wcol[i] = 0;
}
TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
  wcol[idx_] = min(col0 + col_, N - 1);
}
#endif

constexpr int U_PER_ROW = BK / 8;
const int total_u = M * U_PER_ROW;
const int nb = K / BK;

#if FUSED_ROT
constexpr int RR = BK / 32;
const float invb = as_type<float>(uint(INVB));
#endif

for (int b = 0; b < nb; ++b) {
  if (same_tg_x) {
    if (b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#if FUSED_ROT
    const int k_base = b * BK + int(lane) * RR;
    float sgn[RR];
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      ulong z = ulong(k_base + r) + 0x9E3779B97F4A7C15ul;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
      z = z ^ (z >> 31);
      sgn[r] = (z & 1ul) == 0ul ? 1.0f : -1.0f;
    }
    for (int xm = int(sg); xm < M; xm += NSG) {
      const size_t x_off = size_t(xm) * size_t(K) + size_t(k_base);
      float v[RR];
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; ++r) {
        v[r] = float(x[x_off + size_t(r)]) * sgn[r];
      }
#pragma clang loop unroll(full)
      for (int bit = 1; bit < BK; bit <<= 1) {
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
      const int tg_k = int(lane) * RR;
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; r += 2) {
        *(threadgroup metal::vec<bfloat, 2>*)(&xs_tg[xm][tg_k + r]) =
            metal::vec<bfloat, 2>(bfloat(v[r] * invb), bfloat(v[r + 1] * invb));
      }
    }
#else
    for (int idx = int(tid); idx < total_u; idx += NSG * 32) {
      const int xm = idx / U_PER_ROW;
      const int xk = (idx & (U_PER_ROW - 1)) * 8;
      *(threadgroup uint4*)(&xs_tg[xm][xk]) =
          *(const device uint4*)(x_tg_src + size_t(xm) * size_t(K) + size_t(b * BK + xk));
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_live > 0) {
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(
          &xs_tg[0][0], dextents<int32_t, 2>(BK, M), array<int32_t, 2>({1, BK}));
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
          (device int8_t*)wq + size_t(safe_col0) * size_t(K) + size_t(b * BK),
          dextents<int32_t, 2>(BK, safe_n), array<int32_t, 2>({1, K}));
      gemm_op.run(tA, tB, ct_c);
    }
  } else {
#if W8A16_MULTI3
    if (n_live > 0) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
          (device bfloat*)x_sg_src + size_t(b * BK),
          dextents<int32_t, 2>(BK, M), array<int32_t, 2>({1, K}));
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
          (device int8_t*)wq + size_t(safe_col0) * size_t(K) + size_t(b * BK),
          dextents<int32_t, 2>(BK, safe_n), array<int32_t, 2>({1, K}));
      gemm_op.run(tA, tB, ct_c);
    }
#endif
  }
#if IS_ROW_MODE == 0
  if (n_live > 0) {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
      acc[idx_] = fma(ct_c[idx_], float(ws[size_t(b) * size_t(N) + size_t(wcol[idx_])]), acc[idx_]);
    }
  }
#endif
}

if (n_live == 0) return;

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (row_ < M && col0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(col0 + col_)] = T(TNX_NAN);
    }
  }
} else {
#if IS_ROW_MODE != 0
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (row_ < M && col0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(col0 + col_)] =
          T(ct_c[idx_] * float(ws[col0 + col_]));
    }
  }
#else
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (row_ < M && col0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(col0 + col_)] = T(acc[idx_]);
    }
  }
#endif
}
