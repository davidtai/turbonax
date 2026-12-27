// turbonax_hint8_w8a16_b256: M=1..32 (pre-rotated) / M=1..16 (rot-x) hardware NAX W8A16 GEMV for I8-H256-B256F
// (pre-rotated bfloat16 activations x int8 weights, 256-element K-blocks with f32 scales ws [K/256, N]).
//
// Uses 1-SG BM_TILEx32x256 `matmul2d(..., transpose_right=true, relaxed=false, multiply)`
// (`execution_simdgroup`) directly over device tensors per FG=256 block, multiplies each block
// accumulator by `ws[g * N + col]`, accumulates in f32 across blocks and K-splits in shared memory,
// and writes `y [M, N]` in T (bfloat, half, or float).
//
// Preprocessor defines:
//   W8A16_MULTI3  0: single x_rot [M, K] bf16; 1: multi3 x0, x1, x2 (each [M, K] bf16) with N_SPLIT0, N_SPLIT1.
//   W8A16_ROT_X   0: pre-rotated x_rot [M, K] bf16; 1: single-launch unrotated x [M, K] XT + FWHT256 in TG SRAM.
//   BM_TILE       8 or 16 (default 16).
//   CB_PER_TG     1 (BN=32) or 2 (BN=64).
//   KS_PER_TG     2 or 4 (NSG = CB_PER_TG * KS_PER_TG in {2, 4} simdgroups/threadgroup).
//
// Template args:
//   dtype T       bfloat, half, or float (output y [M, N]).
//   int N_SPLIT0, N_SPLIT1 (when W8A16_MULTI3 == 1; multiples of 32, 0 < N_SPLIT0 <= N_SPLIT1 <= N).
//   dtype XT, int MAX_M    (when W8A16_ROT_X == 1; MAX_M is 4 or 8).
//
// Grid: (ceil(N / (32 * CB_PER_TG)) * (NSG * 32), ceil(M / BM_TILE), 1) when W8A16_ROT_X == 0 (else y = 1),
// threadgroup: (NSG * 32, 1, 1).
// Compiled with src/mpp.metal (+ sign_lut header when W8A16_ROT_X == 1).

#ifndef W8A16_ROT_X
#define W8A16_ROT_X 0
#endif
#ifndef BM_TILE
#define BM_TILE 16
#endif

static_assert(W8A16_MULTI3 == 0 || W8A16_MULTI3 == 1, "W8A16_MULTI3");
static_assert(W8A16_ROT_X == 0 || W8A16_ROT_X == 1, "W8A16_ROT_X");
static_assert(!(W8A16_MULTI3 == 1 && W8A16_ROT_X == 1), "W8A16_MULTI3 and W8A16_ROT_X");
static_assert(BM_TILE == 8 || BM_TILE == 16, "BM_TILE");
static_assert(CB_PER_TG == 1 || CB_PER_TG == 2, "CB_PER_TG");
static_assert(KS_PER_TG == 2 || KS_PER_TG == 4, "KS_PER_TG");
constexpr int NSG = CB_PER_TG * KS_PER_TG;
static_assert(NSG == 2 || NSG == 4, "NSG");

#if W8A16_ROT_X
#ifndef TNX_FWHT256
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
#endif
#endif

constexpr int FG = 256;

#if W8A16_ROT_X
const int M = x_shape[0];
const int K = x_shape[1];
#elif W8A16_MULTI3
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
#if W8A16_ROT_X
static_assert(MAX_M <= BM_TILE, "MAX_M <= BM_TILE");
if (M <= 0 || M > MAX_M) return;
const int m0 = 0;
const int m_tile = M;
#else
const int m0 = int(threadgroup_position_in_grid.y) * BM_TILE;
const int m_tile = min(BM_TILE, M - m0);
if (m_tile <= 0) return;
#endif

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int cb = int(sg) / KS_PER_TG;
const int ks = int(sg) % KS_PER_TG;
const int col0 = tg_col0 + cb * 32;
const int n_live = max(0, min(32, N - col0));

// Keep CAP=16 so both native 8-element and padded 16-element MPP capacities for BM_TILE=8 work without `over`;
// when MPP returns get_capacity()==8, Metal LLVM dead-eliminates acc[8..15] and unused red slots.
constexpr int CAP = 16;
constexpr int RED_STRIDE = CAP * 32;

#if W8A16_ROT_X
// Pad row stride to 264 bfloats (528 B, 16 B aligned) to avoid TG bank conflicts; reuse buffer for cross-SG red.
constexpr int SG_X_STRIDE = 264;
constexpr int TG_X_BYTES = NSG * MAX_M * SG_X_STRIDE * 2;
constexpr int TG_RED_BYTES = (KS_PER_TG > 1) ? (CB_PER_TG * (KS_PER_TG - 1) * RED_STRIDE * 4) : 0;
constexpr int TG_BYTES = (TG_X_BYTES > TG_RED_BYTES) ? TG_X_BYTES : TG_RED_BYTES;
threadgroup uint4 tg_sram[(TG_BYTES + 15) / 16];
threadgroup bfloat* sg_x_ptr = (threadgroup bfloat*)tg_sram + size_t(sg) * size_t(MAX_M) * size_t(SG_X_STRIDE);
#elif W8A16_MULTI3
const device bfloat* x_ptr = (col0 < N_SPLIT0) ? x0 : ((col0 < N_SPLIT1) ? x1 : x2);
#else
const device bfloat* x_ptr = x_rot;
#endif

constexpr auto desc = matmul2d_descriptor(
    BM_TILE, 32, FG, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, metal::execution_simdgroup> gemm_op;

const int safe_col0 = (n_live > 0) ? col0 : 0;
const int safe_n = (n_live > 0) ? n_live : 1;

#if W8A16_ROT_X
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA0(
    sg_x_ptr,
    dextents<int32_t, 2>(FG, M),
    array<int32_t, 2>({1, SG_X_STRIDE}));
#else
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA0(
    (device bfloat*)x_ptr + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(FG, m_tile),
    array<int32_t, 2>({1, K}));
#endif
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB0(
    (device int8_t*)wq + size_t(safe_col0) * size_t(K),
    dextents<int32_t, 2>(FG, safe_n),
    array<int32_t, 2>({1, K}));
auto ct_c = gemm_op.template get_destination_cooperative_tensor<
    decltype(tA0), decltype(tB0), float>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);

float acc[CAP];
#pragma clang loop unroll(full)
for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;

const int nb = K / FG;
const int per_g = (nb + KS_PER_TG - 1) / KS_PER_TG;
const int g0 = ks * per_g;
const int g1 = min(nb, g0 + per_g);

if (n_live > 0) {
  for (int g = g0; g < g1; ++g) {
    const int k_begin = g * FG;
#if W8A16_ROT_X
    const int k0 = k_begin + int(lane) * 8;
    const uint mask = tnx_sign_mask8(size_t(k0));
    for (int m = 0; m < M; ++m) {
      const size_t base = size_t(m) * size_t(K) + size_t(k0);
      float v[8];
      if constexpr (sizeof(XT) == 2) {
        const uint4 xu = *(const device uint4*)(x + base);
        const vec<XT, 4> x0_v = as_type<vec<XT, 4>>(xu.xy);
        const vec<XT, 4> x1_v = as_type<vec<XT, 4>>(xu.zw);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          v[r] = float(x0_v[r]) * (((mask >> r) & 1u) ? -1.0f : 1.0f);
          v[4 + r] = float(x1_v[r]) * (((mask >> (4 + r)) & 1u) ? -1.0f : 1.0f);
        }
      } else {
        const float4 x0_v = *(const device float4*)(x + base);
        const float4 x1_v = *(const device float4*)(x + base + 4);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          v[r] = x0_v[r] * (((mask >> r) & 1u) ? -1.0f : 1.0f);
          v[4 + r] = x1_v[r] * (((mask >> (4 + r)) & 1u) ? -1.0f : 1.0f);
        }
      }
      TNX_FWHT256(v, 0, lane);
      *(threadgroup vec<bfloat, 8>*)(sg_x_ptr + size_t(m) * size_t(SG_X_STRIDE) + size_t(lane) * 8) =
          vec<bfloat, 8>(
              bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]),
              bfloat(v[4]), bfloat(v[5]), bfloat(v[6]), bfloat(v[7]));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        sg_x_ptr,
        dextents<int32_t, 2>(FG, M),
        array<int32_t, 2>({1, SG_X_STRIDE}));
#else
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        (device bfloat*)x_ptr + size_t(m0) * size_t(K) + size_t(k_begin),
        dextents<int32_t, 2>(FG, m_tile),
        array<int32_t, 2>({1, K}));
#endif
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        (device int8_t*)wq + size_t(safe_col0) * size_t(K) + size_t(k_begin),
        dextents<int32_t, 2>(FG, safe_n),
        array<int32_t, 2>({1, K}));
    gemm_op.run(tA, tB, ct_c);
#if W8A16_ROT_X
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
      const int col = safe_col0 + col_;
      const float wsv = (col < N) ? float(ws[size_t(g) * size_t(N) + size_t(col)]) : 0.0f;
      acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_]);
    }
  }
}

#if KS_PER_TG > 1
#if W8A16_ROT_X
// Wait for every simdgroup's tA reads from tg_sram before reusing tg_sram as reduction storage.
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float* red = (threadgroup float*)tg_sram;
#else
threadgroup float red[CB_PER_TG * (KS_PER_TG - 1) * RED_STRIDE] __attribute__((aligned(16)));
#endif
if (n_live > 0 && ks > 0) {
  const int base = (cb * (KS_PER_TG - 1) + (ks - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    red[base + int(idx_) * 32 + int(lane)] = acc[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ks != 0 || n_live == 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < KS_PER_TG; ++s) {
  const int base = (cb * (KS_PER_TG - 1) + (s - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    acc[idx_] += red[base + int(idx_) * 32 + int(lane)];
  }
}
#else
if (n_live == 0) return;
#endif

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (row_ < m_tile && col0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(col0 + col_)] = T(TNX_NAN);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (row_ < m_tile && col0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(col0 + col_)] = T(acc[idx_]);
    }
  }
}
