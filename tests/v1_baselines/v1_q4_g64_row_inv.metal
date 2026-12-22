// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 (`25b193e:src/qwen4/q4_gemv.metal`) template `kernel void` baseline
// with v1's exact `K_DIM`, `XT`, `ST`, `BT`, `TY` template parameters (zero edits to body).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct V1Q4RowInvParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
};

template <typename XT, typename ST, typename BT, typename TY, int K_DIM>
kernel void v1_q4_g64_row_inv_t(
    const device XT* x [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device ST* scales [[buffer(2)]],
    const device BT* biases [[buffer(3)]],
    device TY* y [[buffer(4)]],
    constant V1Q4RowInvParams& p [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
    const int w_q_shape[1] = { int(p.n_dim) };
// Row-invariant affine Q4-G64 GEMV (group_size = 64, bits = 4, MLX affine packing).
//
// Inputs:
//   x      [..., M, K] XT     (bfloat16, float16, or float32; row-contiguous)
//   w_q    [N, K/8]    uint32 (8 unsigned 4-bit nibbles per word, LSB-first)
//   scales [N, K/64]   ST     (bfloat16, float16, or float32)
//   biases [N, K/64]   BT     (bfloat16, float16, or float32)
// Output:
//   y      [..., M, N] TY     (bfloat16, float16, or float32)
//
// Strict 0-ULP Row Invariance:
//   Each threadgroup owns ONE logical row m = threadgroup_position_in_grid.x and BN = 8
//   output columns n = threadgroup_position_in_grid.y * 8 + sgi * 4 + (lane >> 3).
//   The kernel binary has ZERO dependence on M: every row m executes the exact same
//   lane-to-K assignment, ascending K-group order, FP32 FMA sequence, and deterministic
//   butterfly reduction regardless of batch size M (M = 1, 2, ..., 16, ...).
//   Placing m along grid.x schedules rows m = 0..M-1 for the same n_blk concurrently on
//   adjacent cores so w_q/scales/biases broadcast out of L2/SLC across M.
//   Note: scales and biases are indexed directly (never cast to device*) so MLX binding
//   small (< 8 element) tensors in constant address space compiles cleanly.
//
// Grid: (M_TOT * 64, ceil(N / 8), 1), Threadgroup: (64, 1, 1).

constexpr int NSG = 2;
constexpr int LPR = 8;
constexpr int ROWS_SG = 32 / LPR;
constexpr int BN = NSG * ROWS_SG;

static_assert(K_DIM >= 64 && (K_DIM % 64) == 0, "K_DIM must be a positive multiple of 64");
constexpr int NG64 = K_DIM / 64;
constexpr int NB = K_DIM / 256;
constexpr int TAIL_G = NG64 - NB * 4;

const int N = w_q_shape[0];
const int m = int(threadgroup_position_in_grid.x);
const int n_blk = int(threadgroup_position_in_grid.y);
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_in_sg = int(lane >> 3);
const int lk = int(lane & 7u);
const int n = n_blk * BN + int(sgi) * ROWS_SG + row_in_sg;
const bool live_n = n < N;
const int n_safe = min(n, N - 1);

const device XT* x_row = x + size_t(m) * size_t(K_DIM);
const device uint* w_row = w_q + size_t(n_safe) * size_t(K_DIM / 8);
const size_t sb_base = size_t(n_safe) * size_t(NG64);
const bool x_aligned16 = (reinterpret_cast<ulong>(x) & 15ul) == 0ul;
const bool w_aligned16 = (reinterpret_cast<ulong>(w_q) & 15ul) == 0ul;

const ushort4 q4_mask_h = ushort4(0x6400u);
const half4 q4_bias_h = half4(1024.0h);

#define Q4RI_LOAD_W4(dst_, ptr_)                                                             \
  do {                                                                                       \
    const device uint* wp_ = (ptr_);                                                         \
    (dst_) = w_aligned16 ? *(const device uint4*)wp_                                         \
                         : uint4(wp_[0], wp_[1], wp_[2], wp_[3]);                            \
  } while (0)

#define Q4RI_DECODE8(u_, w_lo_, w_hi_)                                                       \
  do {                                                                                       \
    const uint uv_ = (u_);                                                                   \
    const ushort4 nl_ = ushort4(uv_, uv_ >> 4, uv_ >> 8, uv_ >> 12) & ushort4(0xFu);         \
    const ushort4 nh_ = ushort4(uv_ >> 16, uv_ >> 20, uv_ >> 24, uv_ >> 28) & ushort4(0xFu); \
    (w_lo_) = float4(as_type<half4>(nl_ | q4_mask_h) - q4_bias_h);                           \
    (w_hi_) = float4(as_type<half4>(nh_ | q4_mask_h) - q4_bias_h);                           \
  } while (0)

#define Q4RI_WORD8(u_, k_idx_, dp_, xs_)                                                     \
  do {                                                                                       \
    float4 w0_, w1_;                                                                         \
    Q4RI_DECODE8((u_), w0_, w1_);                                                            \
    float4 x0_, x1_;                                                                         \
    if (x_aligned16) {                                                                       \
      if constexpr (sizeof(XT) == 2) {                                                       \
        const uint4 xu_ = *(const device uint4*)(x_row + (k_idx_));                          \
        x0_ = float4(as_type<vec<XT, 4>>(xu_.xy));                                           \
        x1_ = float4(as_type<vec<XT, 4>>(xu_.zw));                                           \
      } else {                                                                               \
        const device vec<XT, 4>* xp_ = (const device vec<XT, 4>*)(x_row + (k_idx_));         \
        x0_ = float4(xp_[0]);                                                                \
        x1_ = float4(xp_[1]);                                                                \
      }                                                                                      \
    } else {                                                                                 \
      const device XT* xs_p_ = x_row + (k_idx_);                                             \
      x0_ = float4(float(xs_p_[0]), float(xs_p_[1]), float(xs_p_[2]), float(xs_p_[3]));      \
      x1_ = float4(float(xs_p_[4]), float(xs_p_[5]), float(xs_p_[6]), float(xs_p_[7]));      \
    }                                                                                        \
    (dp_) = metal::fma(x0_, w0_, (dp_));                                                     \
    (dp_) = metal::fma(x1_, w1_, (dp_));                                                     \
    (xs_) += x0_;                                                                            \
    (xs_) += x1_;                                                                            \
  } while (0)

#define Q4RI_ACCUM32(pw_, ws_, wb_, k_off_, acc_)                                            \
  do {                                                                                       \
    float4 dp_ = float4(0.0f);                                                               \
    float4 xs_ = float4(0.0f);                                                               \
    Q4RI_WORD8((pw_).x, (k_off_) + 0u, dp_, xs_);                                            \
    Q4RI_WORD8((pw_).y, (k_off_) + 8u, dp_, xs_);                                            \
    Q4RI_WORD8((pw_).z, (k_off_) + 16u, dp_, xs_);                                           \
    Q4RI_WORD8((pw_).w, (k_off_) + 24u, dp_, xs_);                                           \
    const float d_ = (dp_.x + dp_.y) + (dp_.z + dp_.w);                                      \
    const float sx_ = (xs_.x + xs_.y) + (xs_.z + xs_.w);                                     \
    (acc_) = metal::fma(d_, (ws_), metal::fma(sx_, (wb_), (acc_)));                          \
  } while (0)

float acc = 0.0f;

{
#pragma clang fp reassociate(off)
if constexpr (NB > 0) {
  uint4 pw_cur;
  Q4RI_LOAD_W4(pw_cur, w_row + size_t(lk) * 4u);
  float ws_cur = float(scales[sb_base + size_t(lk >> 1)]);
  float wb_cur = float(biases[sb_base + size_t(lk >> 1)]);
  for (int b = 0; b < NB; ++b) {
    uint4 pw_nxt = uint4(0u);
    float ws_nxt = 0.0f;
    float wb_nxt = 0.0f;
    if (b + 1 < NB) {
      Q4RI_LOAD_W4(pw_nxt, w_row + size_t(b + 1) * 32u + size_t(lk) * 4u);
      const size_t g_nxt = size_t(b + 1) * 4u + size_t(lk >> 1);
      ws_nxt = float(scales[sb_base + g_nxt]);
      wb_nxt = float(biases[sb_base + g_nxt]);
    }
    const size_t k_off = size_t(b) * 256u + size_t(lk) * 32u;
    Q4RI_ACCUM32(pw_cur, ws_cur, wb_cur, k_off, acc);
    pw_cur = pw_nxt;
    ws_cur = ws_nxt;
    wb_cur = wb_nxt;
  }
}

if constexpr (TAIL_G > 0) {
  if (lk < TAIL_G * 2) {
    uint4 pw_t;
    Q4RI_LOAD_W4(pw_t, w_row + size_t(NB) * 32u + size_t(lk) * 4u);
    const size_t g_t = size_t(NB) * 4u + size_t(lk >> 1);
    const float ws_t = float(scales[sb_base + g_t]);
    const float wb_t = float(biases[sb_base + g_t]);
    const size_t k_t = size_t(NB) * 256u + size_t(lk) * 32u;
    Q4RI_ACCUM32(pw_t, ws_t, wb_t, k_t, acc);
  }
}
}

#undef Q4RI_ACCUM32
#undef Q4RI_WORD8
#undef Q4RI_DECODE8
#undef Q4RI_LOAD_W4

acc += simd_shuffle_xor(acc, ushort(1));
acc += simd_shuffle_xor(acc, ushort(2));
acc += simd_shuffle_xor(acc, ushort(4));

if (lk == 0 && live_n) {
  y[size_t(m) * size_t(N) + size_t(n)] = TY(acc);
}

}

#define INST_Q4(NAME_, T_, K_) \
    template [[host_name(NAME_)]] \
    kernel void v1_q4_g64_row_inv_t<T_, T_, T_, T_, K_>( \
        const device T_*, const device uint*, const device T_*, const device T_*, device T_*, \
        constant V1Q4RowInvParams&, uint3, uint, uint);

INST_Q4("v1_q4_g64_row_inv_bf16_k256",  bfloat, 256)
INST_Q4("v1_q4_g64_row_inv_bf16_k320",  bfloat, 320)
INST_Q4("v1_q4_g64_row_inv_bf16",       bfloat, 2048)
INST_Q4("v1_q4_g64_row_inv_bf16_k4096", bfloat, 4096)
INST_Q4("v1_q4_g64_row_inv_f16_k256",   half,   256)
INST_Q4("v1_q4_g64_row_inv_f16_k320",   half,   320)
INST_Q4("v1_q4_g64_row_inv_f16",        half,   2048)
INST_Q4("v1_q4_g64_row_inv_f16_k4096",  half,   4096)
INST_Q4("v1_q4_g64_row_inv_f32_k256",   float,  256)
INST_Q4("v1_q4_g64_row_inv_f32_k320",   float,  320)
INST_Q4("v1_q4_g64_row_inv_f32",        float,  2048)
INST_Q4("v1_q4_g64_row_inv_f32_k4096",  float,  4096)
