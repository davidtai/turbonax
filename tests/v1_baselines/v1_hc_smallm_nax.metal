// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 small-M NAX Hyper-Connection read baselines (`HC_MODE == 25` + `HC_MODE == 24`,
// `25b193e:src/qwen4/hc.metal`) for M5 Ultra paired microbenchmark cost reporting at M=4, 8, 12, 16, 32.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// TurboNAX's one header for Apple's tensor ops (MetalPerformancePrimitives' matmul2d), and the one rule for reading the
// elements of a matmul2d op's cooperative destination. Every TurboNAX kernel on the tensor ops takes this header.
//
// MPP spreads a destination over the threads of the op's execution scope. Which elements a thread holds, and which of
// them are outputs, is MPP's choice: the OS's MPP library makes it from the descriptor, the operand and destination
// types and the thread count (MPPTensorOpsMatMul2dImpl.h: get_capacity, is_valid_element and
// get_multidimensional_index are external functions of those inputs). MPPTensorOpsMatMul2d.h: "not all threads and even
// all elements within a thread need be valid. Use the valid element check". An unused element's index is not an
// output's coordinate. For example, 32-simdgroup int8 ops of MR x 128 leave elements unused at MR 64, 128, 192, 320 and
// 448, and none at 256, 384 or 512. So a test that passes proves a layout only at its own shape,
// on its own OS.
//
// The rule, for every kernel that reads an element of a destination as an output or turns it into a coordinate:
//   1. An element becomes a (row, column) only through TNX_FOR_HELD or TNX_FOR_HELD_IN. Nothing else calls
//      get_multidimensional_index.
//   2. A loop over a thread's elements stops at get_capacity() (TNX_FOR_HELD, TNX_FOR_HELD_V) or, where the kernel keeps
//      per-element arrays of a fixed size CAP, at CAP with the bits of tnx_held_mask<CAP> (TNX_FOR_HELD_IN,
//      TNX_FOR_HELD_IN_V). CAP is only an upper bound. When get_capacity() is past CAP, tnx_held_mask sets `over`, and
//      the kernel writes NaN (TNX_NAN) to its outputs. It never drops elements without a sign.
//   3. An unused element is skipped. It never gets a sentinel index.
//   4. cooperative_tensor::store() writes only the used elements, so a full tile stored with it needs no check.
// src/mpp_layout.zig checks every launched (descriptor, simdgroups, types) against the MPP map of the OS it runs on:
// the used elements are exactly the M x N outputs, the capacity fits each kernel's CAP, and each hand-coded layout is
// MPP's map.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// tnx_held: whether element i of this thread's cooperative destination `c` is one of the op's outputs.
template <typename C>
inline bool tnx_held(thread C& c, short i) {
  return i < short(c.get_capacity()) && c.is_valid_element(i);
}

// tnx_held_mask: tnx_held of elements 0 .. CAP - 1 as bits, asked once a run (bit i set: element i is an output), for a
// kernel whose per-element arrays hold CAP elements. Elements at or past get_capacity() have no bit, so a loop over the
// bits stops at the capacity. `over`: the capacity is past CAP, a layout the CAP-sized arrays cannot hold. The kernel
// then writes NaN to its outputs.
template <int CAP, typename C>
inline ulong tnx_held_mask(thread C& c, thread bool& over) {
  static_assert(CAP <= 64, "one bit an element");
  over = over || short(c.get_capacity()) > CAP;
  ulong m = 0;
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
  return m;
}

// Whether bit i of a tnx_held_mask is set.
#define TNX_HELD_BIT(hm, i) ((((hm) >> (i)) & 1ul) != 0ul)

// The poison of rule 2 (a quiet NaN).
#define TNX_NAN as_type<float>(0x7fc00000u)

// TNX_FOR_HELD(c, i, row, col) body: the body runs once for each used element i (ushort) of destination `c`, up to
// get_capacity(), with `row` and `col` (int) its coordinates in the op's tile (get_multidimensional_index: [0] the
// column, [1] the row). In the body, `continue` and `break` both go on to the next element.
#define TNX_FOR_HELD(c, i, row, col)                                                       \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)              \
    if ((c).is_valid_element(i))                                                           \
      for (bool i##_go = true; i##_go; i##_go = false)                                     \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FOR_HELD_V(c, i) body: each used element i of `c` up to get_capacity(), for a body that reads or writes only its
// value.
#define TNX_FOR_HELD_V(c, i)                                                  \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i) \
    if ((c).is_valid_element(i))

// TNX_FOR_HELD_IN(hm, CAP, c, i, row, col) body: TNX_FOR_HELD over elements 0 .. CAP - 1 (short i, a constant bound
// the compiler can unroll: put `#pragma clang loop unroll(full)` before it), each with its bit of hm =
// tnx_held_mask<CAP>(c', over), where c' is a destination of the same op and types as `c`, or one that src/mpp_layout.zig
// shows has the same map.
#define TNX_FOR_HELD_IN(hm, CAP, c, i, row, col)                                            \
  for (short i = 0; i < short(CAP); ++i)                                                    \
    if (TNX_HELD_BIT(hm, i))                                                                \
      for (bool i##_go = true; i##_go; i##_go = false)                                      \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FULL_MASK(CAP) and TNX_FOR_ALL_IN(CAP, c, i, row, col): fast path of TNX_FOR_HELD_IN ONLY under
// `if (hm == TNX_FULL_MASK(CAP))`, where every element 0 .. CAP - 1 is known valid so no per-element mask check runs.
#define TNX_FULL_MASK(CAP) ((CAP) == 64 ? ~0ul : ((1ul << (CAP)) - 1ul))
#define TNX_FOR_ALL_IN(CAP, c, i, row, col)                                                 \
  for (short i = 0; i < short(CAP); ++i)                                                    \
    for (bool i##_go = true; i##_go; i##_go = false)                                        \
      for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false)  \
        for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FOR_HELD_IN_V(hm, CAP, i) body: elements 0 .. CAP - 1 with their bit of hm set, for a value-only body.
#define TNX_FOR_HELD_IN_V(hm, CAP, i) \
  for (short i = 0; i < short(CAP); ++i) \
    if (TNX_HELD_BIT(hm, i))


static inline uint tnx_sign_mask8(uint k0) {
    uint m = 0u;
    for (uint j = 0u; j < 8u; ++j) {
        ulong z = ulong(k0 + j) + 0x9E3779B97F4A7C15ul;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
        z = z ^ (z >> 31);
        if ((z & 1ul) != 0ul) m |= (1u << j);
    }
    return m;
}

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

#define TNX_FWHT256_UNSCALED(v_, off_, lane_)                                               \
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
  } while (0)

#define TNX_FWHT256(v_, off_, lane_)                                                        \
  do {                                                                                      \
    TNX_FWHT256_UNSCALED(v_, off_, lane_);                                                  \
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)

#define TNX_HC_REDUCE_INJ(inj_part_, inj_dim2_, inj_, m_base_, bm_, hc_, nsg_, sgid_, lane_) \
  do {                                                                                       \
    if ((inj_dim2_) == (hc_) * 8) {                                                          \
      for (int idx_ = int(sgid_); idx_ < (bm_) * (hc_); idx_ += (nsg_)) {                    \
        const int m_row_ = (m_base_) + idx_ / (hc_);                                         \
        const int o_ = idx_ % (hc_);                                                         \
        float p_ = 0.0f;                                                                     \
        for (uint k_ = (lane_); k_ < uint((hc_) * 8); k_ += 32u) {                           \
          p_ += (inj_part_)[(size_t(m_row_) * size_t(hc_) + size_t(o_)) * size_t((hc_) * 8) + size_t(k_)]; \

#define HC 4
#define HIDDEN 2048
#define EPS_BITS 0x358637BDu
#define HC_WITH_WRITE 0
#define HC_WITH_INJ_OUT 0
#define HC_WITH_INJ_PART 0
#define PART_F16 0
#define HC6_SWZ 0
#define UP_V2 1
#define UP_FAST 0
#define UP_EXP2 0
#define Q_USE_HTILE 0

struct V1Hc25Params {
    uint m_rows;
};

#define BM 16
#define BN 32
#define NSG 2
kernel void v1_hc_smallm_norm_down_fused(
    const device bfloat* h_in [[buffer(0)]],
    const device bfloat* norm_w [[buffer(1)]],
    const device int8_t* down_q [[buffer(2)]],
    const device float* down_s [[buffer(3)]],
    device float* inv_rms [[buffer(4)]],
    device float* down_part [[buffer(5)]],
    constant V1Hc25Params& p [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
    const uint h_in_shape[1] = { p.m_rows };

// Wave 9B (2-launch HC): Fused Launch 1 + Launch 2 (`HC_MODE == 21` + `HC_MODE == 22` with SPLIT_K = HC = 1 split per stream).
// Each TG owns (n_tile, m_tile, stream s_idx in 0..HC-1).
//   Pass 1: Per-row optional hcWrite + RMSNorm sum_sq across stream s_idx (0-ULP identical to HC_MODE 21 for HIDDEN=2048).
//           Only n_tile == 0 writes h_next and inv_rms (exact 1x write, zero atomics, zero overlap).
//   Pass 2: Loops b = 0..HIDDEN/256-1, quantizes xq_blk [BM, 256] + xs_blk [BM] into SMEM (plus optional inj_part on n_tile == 0),
//           then runs NAX matmul2d(BM, BN, 256) against down_q -> down_part [HC, M, 256] f32.
// Eliminates xq [M, 8192] + xs [32, M] DRAM traffic completely and shrinks down_part 4x ([16, M, 256] -> [4, M, 256]).
// Grid: ((256 / BN) * NT, (M + BM - 1) / BM, HC), TG: (NT, 1, 1). Zero M-templated PSOs; M read dynamically from h_in_shape[0].
#ifndef HC_WITH_INJ_OUT
#define HC_WITH_INJ_OUT 0
#endif

using namespace mpp::tensor_ops;
static_assert(HC >= 1 && HC <= 8, "HC_MODE 25 requires HC in 1..8");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HC_MODE 25 requires HIDDEN multiple of 256 up to 4096");
static_assert(BM == 16 || BM == 32, "HC_MODE 25 requires BM in {16, 32}");
static_assert(BN == 32, "HC_MODE 25 requires BN == 32");
static_assert((BM == 16 && NSG == 2) || (BM == 32 && NSG == 4), "HC_MODE 25 requires (BM=16,NSG=2) or (BM=32,NSG=4)");

constexpr int FB_25 = 256;
constexpr int NB_STREAM_25 = HIDDEN / FB_25;
constexpr int K_25 = HC * HIDDEN;
constexpr int NT_25 = 32 * NSG;
constexpr int ROWS_SG_25 = BM / NSG;
constexpr int CAP_25 = (BM * BN) / NT_25;
static_assert(CAP_25 <= 64, "HC_MODE 25 CAP must fit in ulong");
constexpr float FLOOR_S_25 = 1e-20f;

constexpr int XQ_STRIDE_25 = FB_25 + 16;
constexpr int XQ_BYTES_25 = BM * XQ_STRIDE_25;
constexpr int XS_BYTES_25 = BM * 4;
constexpr int WS_BYTES_25 = BN * 4;
constexpr int IR_BYTES_25 = BM * 4;
#if HC_WITH_WRITE != 0
constexpr int PINJ_BYTES_25 = BM * 4;
#else
constexpr int PINJ_BYTES_25 = 0;
#endif
#if HC_WITH_INJ_OUT != 0
constexpr int INJ_TOT_BYTES_25 = BM * HC * 4;
#else
constexpr int INJ_TOT_BYTES_25 = 0;
#endif
constexpr int COMP_BYTES_25 = XQ_BYTES_25 + XS_BYTES_25 + WS_BYTES_25 + IR_BYTES_25 + PINJ_BYTES_25 + INJ_TOT_BYTES_25;
constexpr int OT_ROWS_25 = 16;
constexpr int OTP_25 = BN + 4;
constexpr int OT_BYTES_25 = OT_ROWS_25 * OTP_25 * 4;
constexpr int SMEM_25 = COMP_BYTES_25 > OT_BYTES_25 ? COMP_BYTES_25 : OT_BYTES_25;
static_assert(SMEM_25 <= 16384, "HC_MODE 25 SMEM exceeds 16 KB");

const int M_25 = int(h_in_shape[0]);
const int n_tile_25 = int(threadgroup_position_in_grid.x);
const int n0_25 = n_tile_25 * BN;
const int m0_25 = int(threadgroup_position_in_grid.y) * BM;
const int s_idx_25 = int(threadgroup_position_in_grid.z);
const int m_live_25 = min(BM, M_25 - m0_25);
if (m_live_25 <= 0 || n0_25 >= 256 || s_idx_25 >= HC) return;

const uint sgid_25 = simdgroup_index_in_threadgroup;
const uint lane_25 = thread_index_in_simdgroup;
const uint tid_25 = sgid_25 * 32u + lane_25;
const float eps_25 = as_type<float>(uint(EPS_BITS));
const size_t nw_off_25 = size_t(s_idx_25) * size_t(HIDDEN);

threadgroup uchar smem_25[SMEM_25] __attribute__((aligned(16)));
threadgroup int8_t* xq_t_25 = (threadgroup int8_t*)smem_25;
threadgroup float* xs_t_25 = (threadgroup float*)(smem_25 + XQ_BYTES_25);
threadgroup float* ws_t_25 = xs_t_25 + BM;
threadgroup float* ir_t_25 = ws_t_25 + BN;
#if HC_WITH_WRITE != 0
threadgroup float* pinj_t_25 = ir_t_25 + BM;
#if HC_WITH_INJ_OUT != 0
threadgroup float* inj_tot_25 = pinj_t_25 + BM;
#endif
#else
#if HC_WITH_INJ_OUT != 0
threadgroup float* inj_tot_25 = ir_t_25 + BM;
#endif
#endif

// Pass 1: per-row optional hcWrite + RMSNorm inv_rms over stream s_idx_25.
// Each SG owns ROWS_SG_25 rows; per-block simd_sum summed over b=0..NB_STREAM-1 is 0-ULP vs HC_MODE 21 (HIDDEN=2048).
for (int ri = 0; ri < ROWS_SG_25; ++ri) {
  const int r_loc = int(sgid_25) * ROWS_SG_25 + ri;
  if (r_loc < m_live_25) {
    const int m_row = m0_25 + r_loc;
    const size_t stream_off = (size_t(m_row) * size_t(HC) + size_t(s_idx_25)) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
    const size_t out_off = size_t(m_row) * size_t(HIDDEN);
    const float inj_s = float(prev_inj[size_t(m_row) * size_t(HC) + size_t(s_idx_25)]);
    if (lane_25 == 0u) pinj_t_25[r_loc] = inj_s;
#endif
    float total_sq = 0.0f;
    for (int b_i = 0; b_i < NB_STREAM_25; ++b_i) {
      const size_t k_loc = size_t(b_i) * 256u + size_t(lane_25) * 8u;
      const uint4 hu = *(const device uint4*)(h_in + stream_off + k_loc);
      const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
      const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
      const uint4 pu = *(const device uint4*)(prev_out + out_off + k_loc);
      const float4 p0 = float4(as_type<vec<bfloat, 4>>(pu.xy));
      const float4 p1 = float4(as_type<vec<bfloat, 4>>(pu.zw));
      const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(p0, float4(inj_s), float4(h0)));
      const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(p1, float4(inj_s), float4(h1)));
      if (n_tile_25 == 0) {
        *(device uint4*)(h_next + stream_off + k_loc) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
      }
      const float4 f0 = float4(w0);
      const float4 f1 = float4(w1);
#else
      const float4 f0 = float4(h0);
      const float4 f1 = float4(h1);
#endif
      const float blk_sq = simd_sum(metal::dot(f0, f0) + metal::dot(f1, f1));
      total_sq += blk_sq;
    }
    const float inv_rms_r = metal::rsqrt(total_sq / float(HIDDEN) + eps_25);
    if (lane_25 == 0u) {
      ir_t_25[r_loc] = inv_rms_r;
      if (n_tile_25 == 0) {
        inv_rms[size_t(m_row) * size_t(HC) + size_t(s_idx_25)] = inv_rms_r;
      }
    }
  } else {
    if (lane_25 == 0u) {
      ir_t_25[r_loc] = 0.0f;
#if HC_WITH_WRITE != 0
      pinj_t_25[r_loc] = 0.0f;
#endif
    }
  }
}

#if HC_WITH_INJ_OUT != 0
if (n_tile_25 == 0) {
  for (uint idx = tid_25; idx < uint(BM * HC); idx += uint(NT_25)) {
    inj_tot_25[idx] = 0.0f;
  }
}
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);

// NAX matmul2d setup (SMEM xq_t_25 [BM, 256] x device down_q [BN, 256]^T).
using a_tensor_25 = tensor<threadgroup int8_t, extents<int, FB_25, BM>, tensor_inline>;
using w_tensor_25 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor_25 sA_25(xq_t_25, extents<int, FB_25, BM>(), array<int, 2>({1, XQ_STRIDE_25}));
w_tensor_25 tW_25(
    (device int8_t*)down_q + size_t(n0_25) * size_t(K_25),
    dextents<int32_t, 2>(K_25, BN),
    array<int32_t, 2>({1, K_25}));

constexpr auto desc_m_25 = matmul2d_descriptor(BM, BN, FB_25, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m_25, execution_simdgroups<NSG>> op_m_25;
auto b0_25 = tW_25.template slice<FB_25, BN>(0, 0);
auto cT_25 = op_m_25.template get_destination_cooperative_tensor<a_tensor_25, decltype(b0_25), int32_t>();

bool hover_25 = false;
const ulong hm_25 = tnx_held_mask<CAP_25>(cT_25, hover_25);
const bool all_held_25 = (hm_25 == TNX_FULL_MASK(CAP_25));

float acc_25[CAP_25];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP_25; ++i_) acc_25[i_] = 0.0f;

// Pass 2: block-by-block quantize into SMEM + NAX down GEMM across stream s_idx_25.
for (int b_i = 0; b_i < NB_STREAM_25; ++b_i) {
  if (b_i > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int g_cur = s_idx_25 * NB_STREAM_25 + b_i;

  if (tid_25 < uint(BN / 4)) {
    *(threadgroup float4*)(ws_t_25 + tid_25 * 4u) =
        *(const device float4*)(down_s + size_t(g_cur) * 256u + size_t(n0_25) + size_t(tid_25 * 4u));
  }

  const size_t k_loc = size_t(b_i) * 256u + size_t(lane_25) * 8u;
  const uint4 nwu = *(const device uint4*)(norm_w + nw_off_25 + k_loc);
  const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
  const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
  const uint smask_25 = tnx_sign_mask8(nw_off_25 + k_loc);

#if HC_WITH_INJ_OUT != 0
  uint4 iw0_25 = uint4(0), iw1_25 = uint4(0), iw2_25 = uint4(0), iw3_25 = uint4(0);
  if (n_tile_25 == 0) {
    if constexpr (HC == 4) {
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off_25 + k_loc) * 4u);
      iw0_25 = iw_ptr[0];
      iw1_25 = iw_ptr[1];
      iw2_25 = iw_ptr[2];
      iw3_25 = iw_ptr[3];
    }
  }
#endif

  for (int ri = 0; ri < ROWS_SG_25; ++ri) {
    const int r_loc = int(sgid_25) * ROWS_SG_25 + ri;
    if (r_loc < m_live_25) {
      const int m_row = m0_25 + r_loc;
      const size_t stream_off = (size_t(m_row) * size_t(HC) + size_t(s_idx_25)) * size_t(HIDDEN);
      const uint4 hu = *(const device uint4*)(h_in + stream_off + k_loc);
      const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
      const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
      const size_t out_off = size_t(m_row) * size_t(HIDDEN);
      const float inj_s = pinj_t_25[r_loc];
      const uint4 pu = *(const device uint4*)(prev_out + out_off + k_loc);
      const float4 p0 = float4(as_type<vec<bfloat, 4>>(pu.xy));
      const float4 p1 = float4(as_type<vec<bfloat, 4>>(pu.zw));
      const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(p0, float4(inj_s), float4(h0)));
      const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(p1, float4(inj_s), float4(h1)));
      const float4 f0 = float4(w0);
      const float4 f1 = float4(w1);
#else
      const float4 f0 = float4(h0);
      const float4 f1 = float4(h1);
#endif
      const float inv_rms_r = ir_t_25[r_loc];
      float rot_v[8];
      bfloat n4_0[4];
      bfloat n4_1[4];
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        const bfloat bf0 = bfloat(float(bfloat(f0[r_i] * inv_rms_r)) * float(nw0[r_i]));
        const bfloat bf1 = bfloat(float(bfloat(f1[r_i] * inv_rms_r)) * float(nw1[r_i]));
        n4_0[r_i] = bf0;
        n4_1[r_i] = bf1;
        rot_v[r_i] = (((smask_25 >> uint(r_i)) & 1u) != 0u) ? -float(bf0) : float(bf0);
        rot_v[4 + r_i] = (((smask_25 >> uint(4 + r_i)) & 1u) != 0u) ? -float(bf1) : float(bf1);
      }

#if HC_WITH_INJ_OUT != 0
      if (n_tile_25 == 0) {
        if constexpr (HC == 4) {
          float4 ia = float4(0.0f);
          ia = metal::fma(float4(float(n4_0[0])), float4(as_type<vec<bfloat, 4>>(iw0_25.xy)), ia);
          ia = metal::fma(float4(float(n4_0[1])), float4(as_type<vec<bfloat, 4>>(iw0_25.zw)), ia);
          ia = metal::fma(float4(float(n4_0[2])), float4(as_type<vec<bfloat, 4>>(iw1_25.xy)), ia);
          ia = metal::fma(float4(float(n4_0[3])), float4(as_type<vec<bfloat, 4>>(iw1_25.zw)), ia);
          ia = metal::fma(float4(float(n4_1[0])), float4(as_type<vec<bfloat, 4>>(iw2_25.xy)), ia);
          ia = metal::fma(float4(float(n4_1[1])), float4(as_type<vec<bfloat, 4>>(iw2_25.zw)), ia);
          ia = metal::fma(float4(float(n4_1[2])), float4(as_type<vec<bfloat, 4>>(iw3_25.xy)), ia);
          ia = metal::fma(float4(float(n4_1[3])), float4(as_type<vec<bfloat, 4>>(iw3_25.zw)), ia);
          const float s0 = simd_sum(ia[0]);
          const float s1 = simd_sum(ia[1]);
          const float s2 = simd_sum(ia[2]);
          const float s3 = simd_sum(ia[3]);
          if (lane_25 == 0u) {
            inj_tot_25[r_loc * 4 + 0] += s0;
            inj_tot_25[r_loc * 4 + 1] += s1;
            inj_tot_25[r_loc * 4 + 2] += s2;
            inj_tot_25[r_loc * 4 + 3] += s3;
          }
        } else {
          float ia_g[HC];
#pragma clang loop unroll(full)
          for (int o_i = 0; o_i < HC; ++o_i) ia_g[o_i] = 0.0f;
          for (int r_i = 0; r_i < 4; ++r_i) {
            const size_t w0_row = (nw_off_25 + k_loc + size_t(r_i)) * size_t(HC);
            const size_t w1_row = (nw_off_25 + k_loc + 4u + size_t(r_i)) * size_t(HC);
            for (int o_i = 0; o_i < HC; ++o_i) {
              ia_g[o_i] = metal::fma(float(n4_0[r_i]), float(inj_w[w0_row + size_t(o_i)]), ia_g[o_i]);
              ia_g[o_i] = metal::fma(float(n4_1[r_i]), float(inj_w[w1_row + size_t(o_i)]), ia_g[o_i]);
            }
          }
#pragma clang loop unroll(full)
          for (int o_i = 0; o_i < HC; ++o_i) {
            const float ss_o = simd_sum(ia_g[o_i]);
            if (lane_25 == 0u) inj_tot_25[r_loc * HC + o_i] += ss_o;
          }
        }
      }
#endif

      TNX_FWHT256(rot_v, 0, lane_25);
      float t_max = 0.0f;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 8; ++r_i) t_max = metal::max(t_max, metal::abs(rot_v[r_i]));
      const float a_max = simd_max(t_max);
      const float sv = metal::max(precise::divide(a_max, 127.0f), FLOOR_S_25);
      const float inv_s = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        q0[r_i] = char(clamp(rint(rot_v[r_i] * inv_s), -127.0f, 127.0f));
        q1[r_i] = char(clamp(rint(rot_v[4 + r_i] * inv_s), -127.0f, 127.0f));
      }
      *(threadgroup uint2*)(xq_t_25 + size_t(r_loc) * size_t(XQ_STRIDE_25) + size_t(lane_25) * 8u) =
          uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane_25 == 0u) xs_t_25[r_loc] = sv;
    } else {
      *(threadgroup uint2*)(xq_t_25 + size_t(r_loc) * size_t(XQ_STRIDE_25) + size_t(lane_25) * 8u) = uint2(0u, 0u);
      if (lane_25 == 0u) xs_t_25[r_loc] = 0.0f;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto sb_25 = tW_25.template slice<FB_25, BN>(g_cur * FB_25, 0);
  op_m_25.run(sA_25, sb_25, cT_25);

  if (all_held_25) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP_25, cT_25, i_, r_c, n_c) {
      acc_25[i_] = metal::fma(float(cT_25[i_]), xs_t_25[r_c] * ws_t_25[n_c], acc_25[i_]);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm_25, CAP_25, cT_25, i_, r_c, n_c) {
      acc_25[i_] = metal::fma(float(cT_25[i_]), xs_t_25[r_c] * ws_t_25[n_c], acc_25[i_]);
    }
  }
}

#if HC_WITH_INJ_OUT != 0
// Flush inj_part before the epilogue barrier lets ot_25 alias smem_25.
if (n_tile_25 == 0) {
  for (int ri = 0; ri < ROWS_SG_25; ++ri) {
    const int r_loc = int(sgid_25) * ROWS_SG_25 + ri;
    if (r_loc < m_live_25 && lane_25 == 0u) {
      const size_t inj_base = (size_t(s_idx_25) * size_t(M_25) + size_t(m0_25 + r_loc)) * size_t(HC);
#pragma clang loop unroll(full)
      for (int o_i = 0; o_i < HC; ++o_i) {
        inj_part[inj_base + size_t(o_i)] = inj_tot_25[r_loc * HC + o_i];
      }
    }
  }
}
#endif

if (hover_25) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_25; ++i_) acc_25[i_] = TNX_NAN;
}

// Epilogue: coalesced float4 write of down_part [HC, M, 256] f32.
threadgroup float* ot_25 = (threadgroup float*)smem_25;
constexpr int N_OT_CH_25 = BM / OT_ROWS_25;
ulong ot_mask_25[N_OT_CH_25];
#pragma clang loop unroll(full)
for (int ch_i = 0; ch_i < N_OT_CH_25; ++ch_i) ot_mask_25[ch_i] = 0ul;
if (all_held_25) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP_25, cT_25, i_, r_c, n_c) {
    if (r_c < m_live_25) ot_mask_25[r_c / OT_ROWS_25] |= (1ul << i_);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm_25, CAP_25, cT_25, i_, r_c, n_c) {
    if (r_c < m_live_25) ot_mask_25[r_c / OT_ROWS_25] |= (1ul << i_);
  }
}

constexpr int VN4_25 = BN / 4;
for (int ch_i = 0; ch_i < N_OT_CH_25; ++ch_i) {
  const int row_base = ch_i * OT_ROWS_25;
  if (row_base >= m_live_25) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask_25[ch_i], CAP_25, cT_25, i_, r_c, n_c) {
    ot_25[(r_c - row_base) * OTP_25 + n_c] = acc_25[i_];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid_25); idx < OT_ROWS_25 * VN4_25; idx += NT_25) {
    const int lr = idx / VN4_25;
    const int c4 = idx % VN4_25;
    const int row = row_base + lr;
    if (row < m_live_25) {
      *(device float4*)(down_part + (size_t(s_idx_25) * size_t(M_25) + size_t(m0_25 + row)) * 256u + size_t(n0_25) + size_t(c4 * 4)) =
          *(const threadgroup float4*)(ot_25 + lr * OTP_25 + c4 * 4);
    }
  }
}

}
#undef BM
#undef BN
#undef NSG

struct V1Hc24Params {
    uint sk_cnt;
    uint m_rows;
};

#define BM 16
#define BN 64
#define NSG 4
kernel void v1_hc_smallm_silu_up_mix(
    const device float* down_part [[buffer(0)]],
    const device int8_t* up_q [[buffer(1)]],
    const device float* up_s [[buffer(2)]],
    const device bfloat* h_cur [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    const device float* inv_rms [[buffer(5)]],
    device bfloat* mixed [[buffer(6)]],
    constant V1Hc24Params& p [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
    const uint down_part_shape[2] = { p.sk_cnt, p.m_rows };

// Wave 9A (3-launch HC): Fused Launch 3 + Launch 4 (`HC_MODE == 23` prologue + `HC_MODE == 6` FROM_H=1 NAX up-mix).
// Reduces down_part [SK, M, 256] f32 (or f16 when PART_F16 != 0) -> SiLU + SplitMix64 + FWHT256 + INT8-RF quant directly into SMEM
// (act_q_t [BM, 272] int8, act_s_t [BM] f32), optionally reduces inj_part [HC, M, HC] -> inj [1, M, HC, 1] bf16
// on tg_x == 0 (1 TG per M-tile, zero atomics, zero overlap), then runs exact HC_MODE == 6 FROM_H=1 NAX up-mix -> mixed.
// Grid: ((HIDDEN / BN) * NT, (M + BM - 1) / BM, 1), TG: (NT, 1, 1). Zero M-templated PSOs; M read dynamically from down_part_shape[1].
#ifndef HC_WITH_INJ_PART
#define HC_WITH_INJ_PART 0
#endif
#ifndef PART_F16
#define PART_F16 0
#endif

using namespace mpp::tensor_ops;
static_assert(HC >= 1 && HC <= 8, "HC_MODE 24 requires HC in 1..8");
static_assert(BM == 16 || BM == 32 || BM == 64, "HC_MODE 24 requires BM in {16, 32, 64}");
static_assert(BN == 64 || BN == 128, "HC_MODE 24 requires BN in {64, 128}");
static_assert(NSG == 4, "HC_MODE 24 requires NSG == 4");
static_assert(HIDDEN >= BN && (HIDDEN % BN) == 0, "HC_MODE 24 requires HIDDEN multiple of BN");

constexpr int NT_24 = 32 * NSG;
constexpr int AK_24 = 256;
constexpr int CAP_24 = (BM * BN) / NT_24;
static_assert(CAP_24 <= 64, "HC_MODE 24 CAP must fit in ulong");
constexpr float FLOOR_S_24 = 1e-20f;
constexpr int ACT_Q_STRIDE_24 = AK_24 + 16;
constexpr int ACT_Q_BYTES_24 = BM * ACT_Q_STRIDE_24;
constexpr int ACT_S_BYTES_24 = BM * 4;
constexpr int WS_BYTES_24 = HC * BN * 4;
constexpr int IR_BYTES_24 = HC * BM * 4;
constexpr int NW_BYTES_24 = HC * BN * 2;
constexpr int SMEM_24 = ACT_Q_BYTES_24 + ACT_S_BYTES_24 + WS_BYTES_24 + IR_BYTES_24 + NW_BYTES_24;
static_assert(SMEM_24 <= ((BM == 64) ? ((HC <= 4) ? 20480 : 24576) : 16384), "HC_MODE 24 SMEM exceeds limit");

const int sk_cnt_24 = int(down_part_shape[0]);
const int M_24 = int(down_part_shape[1]);
constexpr int HC24_TN = HIDDEN / BN;
const int HC24_TM = (M_24 + BM - 1) / BM;
constexpr int HC24_SWZ_W = (HC24_TN >= 8) ? 8 : HC24_TN;
int n_tile_24, m_tile_24;
if (HC6_SWZ != 0) {
  const int swz_tg_24 = int(threadgroup_position_in_grid.x);
  const int blk_n_24 = swz_tg_24 / (HC24_TM * HC24_SWZ_W);
  const int rem_24 = swz_tg_24 % (HC24_TM * HC24_SWZ_W);
  n_tile_24 = blk_n_24 * HC24_SWZ_W + (rem_24 % HC24_SWZ_W);
  m_tile_24 = rem_24 / HC24_SWZ_W;
  if (n_tile_24 >= HC24_TN || m_tile_24 >= HC24_TM) return;
} else {
  n_tile_24 = int(threadgroup_position_in_grid.x);
  m_tile_24 = int(threadgroup_position_in_grid.y);
}
const int d0_24 = n_tile_24 * BN;
const int m0_24 = m_tile_24 * BM;
const int m_live_24 = min(BM, M_24 - m0_24);
if (m_live_24 <= 0 || d0_24 >= HIDDEN) return;

const uint sgid_24 = simdgroup_index_in_threadgroup;
const uint lane_24 = thread_index_in_simdgroup;
const uint tid_24 = sgid_24 * 32u + lane_24;

threadgroup uchar smem_24[SMEM_24] __attribute__((aligned(16)));
threadgroup int8_t* act_q_t_24 = (threadgroup int8_t*)smem_24;
threadgroup float* act_s_t_24 = (threadgroup float*)(smem_24 + ACT_Q_BYTES_24);
threadgroup float* ws_t_24 = act_s_t_24 + BM;
threadgroup float* ir_t_24 = ws_t_24 + HC * BN;
threadgroup bfloat* nw_t_24 = (threadgroup bfloat*)(ir_t_24 + HC * BM);

// Load up_s, norm_w, and inv_rms into SMEM (all share the single prologue barrier with act_q_t/act_s_t).
{
  constexpr uint WS_VECS_24 = uint(HC * BN) / 4u;
  constexpr uint WS_VECS_PER_S_24 = uint(BN) / 4u;
  for (uint vi = tid_24; vi < WS_VECS_24; vi += uint(NT_24)) {
    const uint ws_s = vi / WS_VECS_PER_S_24;
    const uint ws_c = (vi % WS_VECS_PER_S_24) * 4u;
    *(threadgroup float4*)(ws_t_24 + vi * 4u) =
        *(const device float4*)(up_s + size_t(ws_s) * size_t(HIDDEN) + size_t(d0_24) + size_t(ws_c));
  }
  constexpr uint NW_VECS_24 = uint(HC * BN) / 8u;
  constexpr uint NW_VECS_PER_S_24 = uint(BN) / 8u;
  for (uint vi = tid_24; vi < NW_VECS_24; vi += uint(NT_24)) {
    const uint nw_s = vi / NW_VECS_PER_S_24;
    const uint nw_c = (vi % NW_VECS_PER_S_24) * 8u;
    *(threadgroup uint4*)(nw_t_24 + vi * 8u) =
        *(const device uint4*)(norm_w + size_t(nw_s) * size_t(HIDDEN) + size_t(d0_24) + size_t(nw_c));
  }
  for (uint ii = tid_24; ii < uint(HC * BM); ii += uint(NT_24)) {
    const int ir_s = int(ii / uint(BM));
    const int ir_r = min(int(ii % uint(BM)), m_live_24 - 1);
    ir_t_24[ii] = inv_rms[size_t(m0_24 + ir_r) * size_t(HC) + size_t(ir_s)];
  }
}

// Prologue: exact HC_MODE == 23 deterministic down_part reduction + SiLU + FWHT256 + INT8-RF quant into SMEM.
{
  const size_t col_off_24 = size_t(lane_24) * 8u;
  const size_t m_stride_24 = size_t(M_24) * 256u;
  const uint smask_24 = tnx_sign_mask8(col_off_24);
#if HC_WITH_INJ_PART != 0
  const size_t inj_m_stride_24 = size_t(M_24) * size_t(HC);
#endif

  for (int r_loc = int(sgid_24); r_loc < BM; r_loc += NSG) {
    if (r_loc < m_live_24) {
      const int m_row = m0_24 + r_loc;
      const size_t base_24 = size_t(m_row) * 256u + col_off_24;
      float4 d0_v = float4(0.0f);
      float4 d1_v = float4(0.0f);
      if (sk_cnt_24 == 16) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        float4 b0 = float4(0.0f), b1 = float4(0.0f);
        float4 c0 = float4(0.0f), c1 = float4(0.0f);
        float4 e0 = float4(0.0f), e1 = float4(0.0f);
#pragma clang loop unroll(full)
        for (int k_i = 0; k_i < 4; ++k_i) {
#if PART_F16 != 0
          const uint4 u0 = *(const device uint4*)(down_part + size_t(k_i * 4 + 0) * m_stride_24 + base_24);
          const uint4 u1 = *(const device uint4*)(down_part + size_t(k_i * 4 + 1) * m_stride_24 + base_24);
          const uint4 u2 = *(const device uint4*)(down_part + size_t(k_i * 4 + 2) * m_stride_24 + base_24);
          const uint4 u3 = *(const device uint4*)(down_part + size_t(k_i * 4 + 3) * m_stride_24 + base_24);
          a0 += float4(as_type<half4>(u0.xy)); a1 += float4(as_type<half4>(u0.zw));
          b0 += float4(as_type<half4>(u1.xy)); b1 += float4(as_type<half4>(u1.zw));
          c0 += float4(as_type<half4>(u2.xy)); c1 += float4(as_type<half4>(u2.zw));
          e0 += float4(as_type<half4>(u3.xy)); e1 += float4(as_type<half4>(u3.zw));
#else
          const device float4* p0 = (const device float4*)(down_part + size_t(k_i * 4 + 0) * m_stride_24 + base_24);
          const device float4* p1 = (const device float4*)(down_part + size_t(k_i * 4 + 1) * m_stride_24 + base_24);
          const device float4* p2 = (const device float4*)(down_part + size_t(k_i * 4 + 2) * m_stride_24 + base_24);
          const device float4* p3 = (const device float4*)(down_part + size_t(k_i * 4 + 3) * m_stride_24 + base_24);
          a0 += p0[0]; a1 += p0[1];
          b0 += p1[0]; b1 += p1[1];
          c0 += p2[0]; c1 += p2[1];
          e0 += p3[0]; e1 += p3[1];
#endif
        }
        d0_v = (a0 + b0) + (c0 + e0);
        d1_v = (a1 + b1) + (c1 + e1);
      } else if (sk_cnt_24 == 8) {
#if PART_F16 != 0
        const uint4 u0 = *(const device uint4*)(down_part + 0u * m_stride_24 + base_24);
        const uint4 u1 = *(const device uint4*)(down_part + 1u * m_stride_24 + base_24);
        const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride_24 + base_24);
        const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride_24 + base_24);
        const uint4 u4 = *(const device uint4*)(down_part + 4u * m_stride_24 + base_24);
        const uint4 u5 = *(const device uint4*)(down_part + 5u * m_stride_24 + base_24);
        const uint4 u6 = *(const device uint4*)(down_part + 6u * m_stride_24 + base_24);
        const uint4 u7 = *(const device uint4*)(down_part + 7u * m_stride_24 + base_24);
        d0_v = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                (float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)))) +
               ((float4(as_type<half4>(u4.xy)) + float4(as_type<half4>(u5.xy))) +
                (float4(as_type<half4>(u6.xy)) + float4(as_type<half4>(u7.xy))));
        d1_v = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                (float4(as_type<half4>(u2.zw)) + float4(as_type<half4>(u3.zw)))) +
               ((float4(as_type<half4>(u4.zw)) + float4(as_type<half4>(u5.zw))) +
                (float4(as_type<half4>(u6.zw)) + float4(as_type<half4>(u7.zw))));
#else
        const device float4* p0 = (const device float4*)(down_part + 0u * m_stride_24 + base_24);
        const device float4* p1 = (const device float4*)(down_part + 1u * m_stride_24 + base_24);
        const device float4* p2 = (const device float4*)(down_part + 2u * m_stride_24 + base_24);
        const device float4* p3 = (const device float4*)(down_part + 3u * m_stride_24 + base_24);
        const device float4* p4 = (const device float4*)(down_part + 4u * m_stride_24 + base_24);
        const device float4* p5 = (const device float4*)(down_part + 5u * m_stride_24 + base_24);
        const device float4* p6 = (const device float4*)(down_part + 6u * m_stride_24 + base_24);
        const device float4* p7 = (const device float4*)(down_part + 7u * m_stride_24 + base_24);
        d0_v = ((p0[0] + p1[0]) + (p2[0] + p3[0])) + ((p4[0] + p5[0]) + (p6[0] + p7[0]));
        d1_v = ((p0[1] + p1[1]) + (p2[1] + p3[1])) + ((p4[1] + p5[1]) + (p6[1] + p7[1]));
#endif
      } else if (sk_cnt_24 == 4) {
#if PART_F16 != 0
        const uint4 u0 = *(const device uint4*)(down_part + 0u * m_stride_24 + base_24);
        const uint4 u1 = *(const device uint4*)(down_part + 1u * m_stride_24 + base_24);
        const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride_24 + base_24);
        const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride_24 + base_24);
        d0_v = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                float4(as_type<half4>(u2.xy))) + float4(as_type<half4>(u3.xy));
        d1_v = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                float4(as_type<half4>(u2.zw))) + float4(as_type<half4>(u3.zw));
#else
        const device float4* p0 = (const device float4*)(down_part + 0u * m_stride_24 + base_24);
        const device float4* p1 = (const device float4*)(down_part + 1u * m_stride_24 + base_24);
        const device float4* p2 = (const device float4*)(down_part + 2u * m_stride_24 + base_24);
        const device float4* p3 = (const device float4*)(down_part + 3u * m_stride_24 + base_24);
        d0_v = ((p0[0] + p1[0]) + p2[0]) + p3[0];
        d1_v = ((p0[1] + p1[1]) + p2[1]) + p3[1];
#endif
      } else {
        for (int sk_i = 0; sk_i < sk_cnt_24; ++sk_i) {
#if PART_F16 != 0
          const uint4 u = *(const device uint4*)(down_part + size_t(sk_i) * m_stride_24 + base_24);
          d0_v += float4(as_type<half4>(u.xy));
          d1_v += float4(as_type<half4>(u.zw));
#else
          const device float4* dp = (const device float4*)(down_part + size_t(sk_i) * m_stride_24 + base_24);
          d0_v += dp[0];
          d1_v += dp[1];
#endif
        }
      }

      float v_24[8];
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        const float a0 = d0_v[r_i];
        const float a1 = d1_v[r_i];
        const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
        const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
        v_24[r_i] = (((smask_24 >> uint(r_i)) & 1u) != 0u) ? -sw0 : sw0;
        v_24[4 + r_i] = (((smask_24 >> uint(4 + r_i)) & 1u) != 0u) ? -sw1 : sw1;
      }
      TNX_FWHT256(v_24, 0, lane_24);

      float t_24 = 0.0f;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 8; ++r_i) t_24 = metal::max(t_24, metal::abs(v_24[r_i]));
      const float a_24 = simd_max(t_24);
      const float sv_24 = metal::max(precise::divide(a_24, 127.0f), FLOOR_S_24);
      const float inv_24 = precise::divide(1.0f, sv_24);
      char4 q0_24, q1_24;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        q0_24[r_i] = char(clamp(rint(v_24[r_i] * inv_24), -127.0f, 127.0f));
        q1_24[r_i] = char(clamp(rint(v_24[4 + r_i] * inv_24), -127.0f, 127.0f));
      }
      *(threadgroup uint2*)(act_q_t_24 + size_t(r_loc) * size_t(ACT_Q_STRIDE_24) + col_off_24) =
          uint2(as_type<uint>(q0_24), as_type<uint>(q1_24));
      if (lane_24 == 0u) act_s_t_24[r_loc] = sv_24;

#if HC_WITH_INJ_PART != 0
      if (n_tile_24 == 0 && int(lane_24) < HC) {
        const int o_i = int(lane_24);
        float tot_i = 0.0f;
#pragma clang loop unroll(full)
        for (int s_i = 0; s_i < HC; ++s_i) {
          tot_i += inj_part[size_t(s_i) * inj_m_stride_24 + size_t(m_row) * size_t(HC) + size_t(o_i)];
        }
        const float raw_bf_24 = float(bfloat(tot_i));
        inj[size_t(m_row) * size_t(HC) + size_t(o_i)] = bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf_24)));
      }
#endif
    } else {
      *(threadgroup uint2*)(act_q_t_24 + size_t(r_loc) * size_t(ACT_Q_STRIDE_24) + col_off_24) = uint2(0u, 0u);
      if (lane_24 == 0u) act_s_t_24[r_loc] = 0.0f;
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

// Body: exact HC_MODE == 6 (FROM_H=1, UP_V2=1, Q_USE_HTILE=0, UP_FAST=0, UP_EXP2=0) NAX up-mix.
using a_tensor_24 = tensor<threadgroup int8_t, extents<int, AK_24, BM>, tensor_inline>;
using w_tensor_24 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor_24 sAct_24(act_q_t_24, extents<int, AK_24, BM>(), array<int, 2>({1, ACT_Q_STRIDE_24}));
w_tensor_24 tW0_24(
    (device int8_t*)up_q + size_t(d0_24) * 256u,
    dextents<int32_t, 2>(256, BN),
    array<int32_t, 2>({1, 256}));
auto sW0_24 = tW0_24.template slice<AK_24, BN>(0, 0);

constexpr auto desc_m_24 = matmul2d_descriptor(BM, BN, AK_24, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m_24, execution_simdgroups<NSG>> op_m_24;
auto cT_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), int>();

bool hover_24 = false;
const ulong hm_24 = tnx_held_mask<CAP_24>(cT_24, hover_24);
const bool all_held_24 = (hm_24 == TNX_FULL_MASK(CAP_24));
const bool all_live_24 = all_held_24 && (m_live_24 == BM);

ulong live_mask_24 = 0ul;
if (!all_live_24) {
  if (all_held_24) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP_24, cT_24, i_, r_c, n_c) {
      if (r_c < m_live_24) live_mask_24 |= (1ul << i_);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm_24, CAP_24, cT_24, i_, r_c, n_c) {
      if (r_c < m_live_24) live_mask_24 |= (1ul << i_);
    }
  }
}

float mix_acc_24[CAP_24];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP_24; ++i_) mix_acc_24[i_] = 0.0f;

if constexpr ((BM == 32 || BM == 64) && CAP_24 <= 32) {
  if (m_live_24 == BM) {
    auto hT_0_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
    auto hT_1_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
    {
      const device bfloat* h_s0_base = h_cur + size_t(m0_24) * size_t(HC) * size_t(HIDDEN) + size_t(d0_24);
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH0_24(
          (device bfloat*)h_s0_base,
          dextents<int32_t, 2>(BN, BM),
          array<int32_t, 2>({1, HC * HIDDEN}));
      hT_0_24.load(tH0_24);
    }
#define TNX_HC24_DB_STEP(h_cur_t_, h_nxt_t_)                                                                    \
  do {                                                                                                          \
    if (s_i + 1 < HC) {                                                                                         \
      const device bfloat* h_nxt_base =                                                                         \
          h_cur + (size_t(m0_24) * size_t(HC) + size_t(s_i + 1)) * size_t(HIDDEN) + size_t(d0_24);              \
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH_nxt_24(                                     \
          (device bfloat*)h_nxt_base,                                                                           \
          dextents<int32_t, 2>(BN, BM),                                                                         \
          array<int32_t, 2>({1, HC * HIDDEN}));                                                                 \
      (h_nxt_t_).load(tH_nxt_24);                                                                               \
    }                                                                                                           \
    w_tensor_24 tW_24(                                                                                          \
        (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,                           \
        dextents<int32_t, 2>(256, BN),                                                                          \
        array<int32_t, 2>({1, 256}));                                                                           \
    auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);                                                         \
    op_m_24.run(sAct_24, sW_24, cT_24);                                                                         \
    const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;                                                     \
    const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;                                                     \
    const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;                                                    \
    if (all_held_24) {                                                                                          \
      _Pragma("clang loop unroll(full)")                                                                        \
      TNX_FOR_ALL_IN(CAP_24, cT_24, i_, r_c, col_c) {                                                           \
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];                               \
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));                           \
        const float n_norm = float(bfloat(float((h_cur_t_)[i_]) * ir_s_ptr[r_c]));                              \
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));                                       \
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);                                                  \
      }                                                                                                         \
    } else {                                                                                                    \
      _Pragma("clang loop unroll(full)")                                                                        \
      TNX_FOR_HELD_IN(hm_24, CAP_24, cT_24, i_, r_c, col_c) {                                                   \
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];                               \
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));                           \
        const float n_norm = float(bfloat(float((h_cur_t_)[i_]) * ir_s_ptr[r_c]));                              \
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));                                       \
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);                                                  \
      }                                                                                                         \
    }                                                                                                           \
  } while (0)
    for (int s_i = 0; s_i < HC; ++s_i) {
      if ((s_i & 1) == 0) {
        TNX_HC24_DB_STEP(hT_0_24, hT_1_24);
      } else {
        TNX_HC24_DB_STEP(hT_1_24, hT_0_24);
      }
    }
#undef TNX_HC24_DB_STEP
  } else {
    for (int s_i = 0; s_i < HC; ++s_i) {
      const device bfloat* h_s_base = h_cur + (size_t(m0_24) * size_t(HC) + size_t(s_i)) * size_t(HIDDEN) + size_t(d0_24);
      bfloat h_reg_24[CAP_24];
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
        h_reg_24[i_] = h_s_base[size_t(r_c) * size_t(HC * HIDDEN) + size_t(col_c)];
      }

      w_tensor_24 tW_24(
          (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);
      op_m_24.run(sAct_24, sW_24, cT_24);

      const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;
      const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;
      const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
        const float n_norm = float(bfloat(float(h_reg_24[i_]) * ir_s_ptr[r_c]));
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
      }
    }
  }
} else {
for (int s_i = 0; s_i < HC; ++s_i) {
  const device bfloat* h_s_base = h_cur + (size_t(m0_24) * size_t(HC) + size_t(s_i)) * size_t(HIDDEN) + size_t(d0_24);
  if (m_live_24 == BM) {
    auto hT_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH_24(
        (device bfloat*)h_s_base,
        dextents<int32_t, 2>(BN, BM),
        array<int32_t, 2>({1, HC * HIDDEN}));
    hT_24.load(tH_24);

    w_tensor_24 tW_24(
        (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,
        dextents<int32_t, 2>(256, BN),
        array<int32_t, 2>({1, 256}));
    auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);
    op_m_24.run(sAct_24, sW_24, cT_24);

    const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;
    const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;
    const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;
    if (all_held_24) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP_24, cT_24, i_, r_c, col_c) {
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
        const float n_norm = float(bfloat(float(hT_24[i_]) * ir_s_ptr[r_c]));
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm_24, CAP_24, cT_24, i_, r_c, col_c) {
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
        const float n_norm = float(bfloat(float(hT_24[i_]) * ir_s_ptr[r_c]));
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
      }
    }
  } else {
    bfloat h_reg_24[CAP_24];
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
      h_reg_24[i_] = h_s_base[size_t(r_c) * size_t(HC * HIDDEN) + size_t(col_c)];
    }

    w_tensor_24 tW_24(
        (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,
        dextents<int32_t, 2>(256, BN),
        array<int32_t, 2>({1, 256}));
    auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);
    op_m_24.run(sAct_24, sW_24, cT_24);

    const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;
    const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;
    const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
      const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
      const float n_norm = float(bfloat(float(h_reg_24[i_]) * ir_s_ptr[r_c]));
      const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
      mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
    }
  }
}
}

const float inv_hc_24 = 1.0f / float(HC);
if (hover_24) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_24; ++i_) mix_acc_24[i_] = TNX_NAN;
} else {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_24; ++i_) mix_acc_24[i_] *= inv_hc_24;
}

auto dT_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
if (all_held_24) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_24; ++i_) dT_24[i_] = bfloat(mix_acc_24[i_]);
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm_24, CAP_24, i_) dT_24[i_] = bfloat(mix_acc_24[i_]);
}
if (hover_24) TNX_FOR_HELD_V(dT_24, i_) dT_24[i_] = bfloat(TNX_NAN);

if (m_live_24 == BM) {
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC_24(
      (device bfloat*)mixed + size_t(m0_24) * size_t(HIDDEN) + size_t(d0_24),
      dextents<int32_t, 2>(BN, BM),
      array<int32_t, 2>({1, HIDDEN}));
  dT_24.store(tC_24);
} else {
  TNX_FOR_HELD(dT_24, i_, r_c, n_c) {
    if (r_c < m_live_24) mixed[size_t(m0_24 + r_c) * size_t(HIDDEN) + size_t(d0_24 + n_c)] = dT_24[i_];
  }
}

}
#undef BM
#undef BN
#undef NSG
