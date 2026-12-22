// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 (`25b193e:src/mpp.metal` + `25b193e:src/w8a8/hint8_moe_fused.metal`)
// reference baselines for:
//   - `FUSED_MOE_MODE == 27` (lines 6030-6215): decode 1-launch MoE router + shared gate (all branches intact)
//   - `FUSED_MOE_MODE == 35` (lines 8792-9041): prefill INT8 NAX 1-launch MoE router (all branches intact)
//   - `FUSED_MOE_MODE == 28` (lines 6222-6303): single-TG consecutive tile pairer
// Zero hand-specialization: extracted unchanged as template `kernel void`s with v1's exact template parameters.

#include <metal_stdlib>
#include <metal_simdgroup>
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


// ── 1. Verbatim `FUSED_MOE_MODE == 27` (lines 6030-6215) ────────────────────

template <typename XT, typename TOUT, int K, int E, int NK, int NSG>
kernel void v1_mode27_router_decode_t(
    const device XT* X [[buffer(0)]],
    const device XT* W_R [[buffer(1)]],
    const device XT* W_SG [[buffer(2)]],
    device uint* INDS [[buffer(3)]],
    device TOUT* SCORES [[buffer(4)]],
    device TOUT* SG_LOGIT [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
static_assert(K >= 1 && E >= NK && E <= 2048 && NK >= 1 && NK <= 32, "invalid MODE 27 dims");
static_assert(NSG == 8 || NSG == 16, "invalid MODE 27 NSG");

constexpr int TG = NSG * 32;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int m = int(threadgroup_position_in_grid.y);

constexpr int RED_COLS = (E <= 256) ? E : 256;
constexpr int X_PAD = (K + 7) & ~7;
constexpr size_t MODE27_SMEM_BYTES = size_t(X_PAD) * sizeof(XT) + size_t(E) * 4u + size_t(NSG * RED_COLS) * 4u + size_t(NSG) * 4u + size_t(NK) * 4u;
static_assert(MODE27_SMEM_BYTES <= 32768u, "MODE 27 SMEM exceeds 32 KB");
threadgroup XT x_tg[X_PAD] __attribute__((aligned(16)));
threadgroup float rk[E];
threadgroup float red_r[NSG * RED_COLS];
threadgroup float sg_part[NSG];
threadgroup uint sel[NK];

const size_t x_row = size_t(m) * size_t(K);
float sg_acc = 0.0f;
if constexpr ((K % 8) == 0) {
  for (int k = int(tid) * 8; k < K; k += TG * 8) {
    const uint4 xv = *(const device uint4*)(X + x_row + size_t(k));
    const uint4 wv = *(const device uint4*)(W_SG + size_t(k));
    *(threadgroup uint4*)(x_tg + k) = xv;
    const vec<XT, 4> x0 = as_type<vec<XT, 4>>(xv.xy);
    const vec<XT, 4> x1 = as_type<vec<XT, 4>>(xv.zw);
    const vec<XT, 4> w0 = as_type<vec<XT, 4>>(wv.xy);
    const vec<XT, 4> w1 = as_type<vec<XT, 4>>(wv.zw);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      sg_acc = metal::fma(float(x0[r]), float(w0[r]), sg_acc);
      sg_acc = metal::fma(float(x1[r]), float(w1[r]), sg_acc);
    }
  }
} else {
  for (int k = int(tid); k < K; k += TG) {
    const XT xv = X[x_row + size_t(k)];
    x_tg[k] = xv;
    sg_acc = metal::fma(float(xv), float(W_SG[size_t(k)]), sg_acc);
  }
}
sg_acc = simd_sum(sg_acc);
if (lane == 0u) sg_part[sgid] = sg_acc;

threadgroup_barrier(mem_flags::mem_threadgroup);

if constexpr ((E % 8) == 0 && E <= 256 && ((32 % (E / 8)) == 0)) {
  constexpr int V4 = E / 8;
  constexpr int R_PER_SG = 32 / V4;
  const int col_blk = int(lane) & (V4 - 1);
  const int k_off = int(lane) / V4;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k_base = int(sgid) * R_PER_SG; k_base < K; k_base += NSG * R_PER_SG) {
    const int k = k_base + k_off;
    if (k < K) {
      const float xv = float(x_tg[k]);
      const uint4 wv = *(const device uint4*)(W_R + size_t(k) * size_t(E) + size_t(col_blk) * 8u);
      const vec<XT, 4> w0 = as_type<vec<XT, 4>>(wv.xy);
      const vec<XT, 4> w1 = as_type<vec<XT, 4>>(wv.zw);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
        acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
      }
    }
  }
  if constexpr (R_PER_SG > 1) {
#pragma clang loop unroll(full)
    for (ushort sh = ushort(V4); sh < 32u; sh <<= 1) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) acc[r] += simd_shuffle_xor(acc[r], sh);
    }
  }
  if (k_off == 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      red_r[int(sgid) * E + col_blk * 8 + r] = acc[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(tid); e < E; e += TG) {
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_r[g * E + e];
    rk[e] = float(XT(tot));
  }
} else {
  for (int e0 = 0; e0 < E; e0 += 256) {
    const int e_cnt = metal::min(256, E - e0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = int(sgid); k < K; k += NSG) {
      const float xv = float(x_tg[k]);
      const device XT* wrow = W_R + size_t(k) * size_t(E) + size_t(e0);
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        const int lc = int(lane) * 8 + r;
        if (lc < e_cnt) acc[r] = metal::fma(xv, float(wrow[lc]), acc[r]);
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const int lc = int(lane) * 8 + r;
      if (lc < e_cnt) red_r[int(sgid) * RED_COLS + lc] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int lc = int(tid); lc < e_cnt; lc += TG) {
      float tot = 0.0f;
#pragma clang loop unroll(full)
      for (int g = 0; g < NSG; ++g) tot += red_r[g * RED_COLS + lc];
      rk[e0 + lc] = float(XT(tot));
    }
    if (e0 + 256 < E) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 32u) {
  if (lane == 0u) {
    float gt = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) gt += sg_part[g];
    SG_LOGIT[m] = TOUT(gt);
  }
  constexpr int VT = (E + 3) / 4;
  constexpr int SIMDS = (VT + 31) / 32;
  float lane_max = -INFINITY;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float mx = -INFINITY;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      if (e < E) mx = metal::max(mx, rk[e]);
    }
    const float mg = simd_max(mx);
    if (int(lane) == g) lane_max = mg;
  }
  const float smax = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float acc_s = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      acc_s += (e < E) ? fast::exp(rk[e] - smax) : 0.0f;
    }
    const float pg = simd_sum(acc_s);
    if (int(lane) == g) lane_sum = pg;
  }
  const float snorm = 1.0f / simd_sum(lane_sum);

  constexpr uint EPL = (E + 31) / 32;
  float mine[EPL];
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    mine[i] = (e < uint(E)) ? rk[e] : -INFINITY;
  }
  for (int r = 0; r < NK; ++r) {
    float best = -INFINITY;
    uint bslot = 0xFFFFFFFFu;
    for (uint i = 0; i < EPL; ++i) {
      if (mine[i] > best) { best = mine[i]; bslot = i; }
    }
    const float gmax = simd_max(best);
    const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0xFFFFFFFFu;
    const uint gidx = metal::min(simd_min(cand), uint(E - 1));
    if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
    if (lane == 0u) sel[r] = gidx;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float w = 0.0f;
  uint myidx = 0u;
  if (int(lane) < NK) {
    myidx = sel[lane];
    w = float(TOUT(fast::exp(rk[myidx] - smax) * snorm));
  }
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));
  w = w / float(TOUT(tot));
  if (int(lane) < NK) {
    INDS[size_t(m) * size_t(NK) + size_t(lane)] = myidx;
    SCORES[size_t(m) * size_t(NK) + size_t(lane)] = TOUT(w);
  }
}
}

template [[host_name("v1_mode27_router_decode_bf16")]]
kernel void v1_mode27_router_decode_t<bfloat, bfloat, 2048, 256, 8, 8>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    device uint*, device bfloat*, device bfloat*, uint3, uint, uint);

template [[host_name("v1_mode27_router_decode_f32")]]
kernel void v1_mode27_router_decode_t<bfloat, float, 2048, 256, 8, 8>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    device uint*, device float*, device float*, uint3, uint, uint);

template [[host_name("v1_mode27_router_decode_e64_bf16")]]
kernel void v1_mode27_router_decode_t<bfloat, bfloat, 2048, 64, 8, 16>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    device uint*, device bfloat*, device bfloat*, uint3, uint, uint);

template [[host_name("v1_mode27_router_decode_e64_f32")]]
kernel void v1_mode27_router_decode_t<bfloat, float, 2048, 64, 8, 16>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    device uint*, device float*, device float*, uint3, uint, uint);

// ── 2. Verbatim `FUSED_MOE_MODE == 35` (lines 8792-9041) ────────────────────

struct V1Mode35Params {
    uint m_rows;
};

template <typename TOUT, int BM_T, int K, int E, int NK, int NSG_T>
kernel void v1_mode35_router_prefill_i8_t(
    const device int8_t* XQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    const device int8_t* WR_Q [[buffer(2)]],
    const device float* WR_S [[buffer(3)]],
    const device float* WSG_ROT [[buffer(4)]],
    device uint* INDS [[buffer(5)]],
    device TOUT* SCORES [[buffer(6)]],
    device TOUT* SG_LOGIT [[buffer(7)]],
    constant V1Mode35Params& p [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
    const int XQ_shape[1] = { int(p.m_rows) };
constexpr int BM = BM_T, BN = 256, FG = 256, NSG = NSG_T, NT = 32 * NSG, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int SG_B = KG < 8 ? KG : 8;
constexpr int OT_ROWS = 16;
constexpr int SC_BYTES = SG_B * (BM + BN) * 4;
constexpr int OT_BYTES = OT_ROWS * E * 4;
constexpr int SMEM = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;
static_assert(K >= FG && (K % FG) == 0 && E >= NK && E <= 256 && NK >= 1 && NK <= 16, "invalid MODE 35 dims");
static_assert(BM == 16 || BM == 32 || BM == 64, "MODE 35 BM_T must be 16, 32, or 64");
static_assert(NSG == 8, "MODE 35 NSG_T must be 8");
static_assert(SMEM <= 16384, "MODE 35 SMEM exceeds 16384B");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const int M = XQ_shape[0];
const int tm = int(threadgroup_position_in_grid.x);
const int m0 = tm * BM;
const int rows = min(BM, M - m0);
if (m0 >= M || rows <= 0) return;

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tX(
    (device int8_t*)XQ + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, rows),
    array<int32_t, 2>({1, K}));
mat_i8_t tW(
    (device int8_t*)WR_Q,
    dextents<int32_t, 2>(K, E),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto a0 = tX.template slice<FG, BM>(0, 0);
auto b0 = tW.template slice<FG, BN>(0, 0);
auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

constexpr int TPR = NT / BM;
constexpr int KPT = FG / TPR;
const int r_sg = int(tid) / TPR;
const int k_sg = (int(tid) % TPR) * KPT;
const bool sg_row_valid = (r_sg < rows);
const size_t x_sg_base = sg_row_valid ? (size_t(m0 + r_sg) * size_t(K) + size_t(k_sg)) : 0u;
float sg_acc = 0.0f;

#define TNX_M35_LOAD_XS(DST_, G0_, CNT_)                                                           \
  for (int idx_ = int(tid); idx_ < (CNT_) * BM; idx_ += NT) {                                      \
    const int b_ = idx_ / BM;                                                                      \
    const int r_ = idx_ % BM;                                                                      \
    (DST_)[b_ * BM + r_] = float(XS[size_t((G0_) + b_) * size_t(M) + size_t(min(m0 + r_, M - 1))]); \
  }

#define TNX_M35_LOAD_WS(DST_, G0_, CNT_)                                                           \
  if constexpr (E == BN) {                                                                         \
    for (int idx_ = int(tid); idx_ < (CNT_) * 64; idx_ += NT) {                                    \
      const int b_ = idx_ / 64;                                                                    \
      const int c4_ = (idx_ % 64) * 4;                                                             \
      *(threadgroup float4*)((DST_) + b_ * BN + c4_) =                                             \
          *(const device float4*)(WR_S + size_t((G0_) + b_) * size_t(E) + size_t(c4_));            \
    }                                                                                              \
  } else {                                                                                         \
    for (int idx_ = int(tid); idx_ < (CNT_) * BN; idx_ += NT) {                                    \
      const int b_ = idx_ / BN;                                                                    \
      const int c_ = idx_ % BN;                                                                    \
      (DST_)[b_ * BN + c_] = (c_ < E) ? float(WR_S[size_t((G0_) + b_) * size_t(E) + size_t(c_)]) : 0.0f; \
    }                                                                                              \
  }

#define TNX_M35_ACC_SET(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]);   \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]);   \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M35_ACC_FMA(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M35_SG_DOT_BLK(G_IDX_, OUT_DOT_)                                                       \
  float OUT_DOT_ = 0.0f;                                                                           \
  if (sg_row_valid) {                                                                              \
    const size_t k_off_ = size_t(G_IDX_) * size_t(FG);                                             \
    const device uint4* xp_ = (const device uint4*)(XQ + x_sg_base + k_off_);                      \
    const device float4* wp_ = (const device float4*)(WSG_ROT + k_off_ + size_t(k_sg));            \
    _Pragma("clang loop unroll(full)")                                                             \
    for (int j_ = 0; j_ < KPT / 16; ++j_) {                                                        \
      const uint4 xv_ = xp_[j_];                                                                   \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int c_ = 0; c_ < 4; ++c_) {                                                             \
        const char4 q4_ = as_type<char4>(xv_[c_]);                                                 \
        const float4 w4_ = wp_[j_ * 4 + c_];                                                       \
        OUT_DOT_ = metal::fma(float(q4_.x), w4_.x, OUT_DOT_);                                      \
        OUT_DOT_ = metal::fma(float(q4_.y), w4_.y, OUT_DOT_);                                      \
        OUT_DOT_ = metal::fma(float(q4_.z), w4_.z, OUT_DOT_);                                      \
        OUT_DOT_ = metal::fma(float(q4_.w), w4_.w, OUT_DOT_);                                      \
      }                                                                                            \
    }                                                                                              \
  }

threadgroup float* sx = (threadgroup float*)smem;
threadgroup float* sw = sx + SG_B * BM;
float acc[CAP];

for (int g0 = 0; g0 < KG; g0 += SG_B) {
  if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = min(SG_B, KG - g0);
  TNX_M35_LOAD_XS(sx, g0, cnt);
  TNX_M35_LOAD_WS(sw, g0, cnt);
  auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
  auto sb0 = tW.template slice<FG, BN>(g0 * FG, 0);
  op_m.run(sa0, sb0, c0);
  TNX_M35_SG_DOT_BLK(g0, sg_dot0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_row_valid) sg_acc = metal::fma(sg_dot0, sx[r_sg], sg_acc);
  if (g0 == 0) {
    TNX_M35_ACC_SET(sx, sw, acc);
  } else {
    TNX_M35_ACC_FMA(sx, sw, acc);
  }
  for (int b = 1; b < cnt; ++b) {
    const int g = g0 + b;
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op_m.run(sa, sb, c0);
    TNX_M35_SG_DOT_BLK(g, sg_dot_b);
    if (sg_row_valid) sg_acc = metal::fma(sg_dot_b, sx[b * BM + r_sg], sg_acc);
    TNX_M35_ACC_FMA(sx + b * BM, sw + b * BN, acc);
  }
}

#undef TNX_M35_LOAD_XS
#undef TNX_M35_LOAD_WS
#undef TNX_M35_ACC_SET
#undef TNX_M35_ACC_FMA
#undef TNX_M35_SG_DOT_BLK

#pragma clang loop unroll(full)
for (ushort sh = 1; sh < ushort(TPR); sh <<= 1) {
  sg_acc += simd_shuffle_xor(sg_acc, sh);
}
if ((int(tid) & (TPR - 1)) == 0 && sg_row_valid) {
  SG_LOGIT[m0 + r_sg] = hover ? TOUT(TNX_NAN) : TOUT(sg_acc);
}

constexpr int N_CH = BM / OT_ROWS;
ulong ot_mask[N_CH];
_Pragma("clang loop unroll(full)")
for (int h = 0; h < N_CH; ++h) ot_mask[h] = 0ul;
if (all_held) {
  _Pragma("clang loop unroll(full)")
  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
    if (r_c < rows && n_c < E) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
} else {
  _Pragma("clang loop unroll(full)")
  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
    if (r_c < rows && n_c < E) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
}

threadgroup float* s_logits = (threadgroup float*)smem;
constexpr uint EPL = (E + 31) / 32;

for (int h = 0; h < N_CH; ++h) {
  const int rb = h * OT_ROWS;
  if (rb >= rows) break;
  const int ch_rows = min(OT_ROWS, rows - rb);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)")
  TNX_FOR_HELD_IN(ot_mask[h], CAP, c0, i, r_c, n_c) {
    s_logits[(r_c - rb) * E + n_c] = hover ? TNX_NAN : acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int lr = int(sgid); lr < ch_rows; lr += NSG) {
    const int m_g = m0 + rb + lr;
    const threadgroup float* rk = s_logits + lr * E;
    float mine[EPL];
    float mx = -INFINITY;
    for (uint i = 0; i < EPL; ++i) {
      const uint e = lane + 32u * i;
      const float v = (e < uint(E)) ? rk[e] : -INFINITY;
      mine[i] = v;
      mx = metal::max(mx, v);
    }
    const float smax = simd_max(mx);
    float acc_s = 0.0f;
    for (uint i = 0; i < EPL; ++i) {
      const uint e = lane + 32u * i;
      acc_s += (e < uint(E)) ? fast::exp(mine[i] - smax) : 0.0f;
    }
    const float snorm = 1.0f / simd_sum(acc_s);

    uint my_sel_idx = 0u;
    float my_sel_val = 0.0f;
    for (int k_r = 0; k_r < NK; ++k_r) {
      float best = -INFINITY;
      uint bslot = 0xFFFFFFFFu;
      for (uint i = 0; i < EPL; ++i) {
        if (mine[i] > best) { best = mine[i]; bslot = i; }
      }
      const float gmax = simd_max(best);
      const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0xFFFFFFFFu;
      const uint gidx = metal::min(simd_min(cand), uint(E - 1));
      if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
      if (int(lane) == k_r) {
        my_sel_idx = gidx;
        my_sel_val = rk[gidx];
      }
    }

    float w = 0.0f;
    if (int(lane) < NK) {
      w = metal::exp(my_sel_val - smax) * snorm;
    }
    float tot = 0.0f;
    for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
    w = w / tot;
    if (int(lane) < NK) {
      const size_t out_off = size_t(m_g) * size_t(NK) + size_t(lane);
      INDS[out_off] = my_sel_idx;
      SCORES[out_off] = TOUT(w);
    }
  }
}
}

template [[host_name("v1_mode35_router_prefill_i8_bf16")]]
kernel void v1_mode35_router_prefill_i8_t<bfloat, 32, 2048, 256, 8, 8>(
    const device int8_t*, const device float*, const device int8_t*, const device float*, const device float*,
    device uint*, device bfloat*, device bfloat*, constant V1Mode35Params&, uint3, uint, uint);

// ── 3. Verbatim `FUSED_MOE_MODE == 28` (lines 6222-6303) ────────────────────

kernel void v1_mode28_pair_tiles(
    const device uint* TILES [[buffer(0)]],
    const device uint* TCOUNT [[buffer(1)]],
    device uint* PTILES [[buffer(2)]],
    device uint* PTCOUNT [[buffer(3)]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
const uint tid = thread_index_in_threadgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tc = TCOUNT[0];
if (tc == 0u) {
  if (tid == 0u) PTCOUNT[0] = 0u;
  return;
}

threadgroup uint4 s_td[257];
threadgroup uint s_warp_max[8];
threadgroup uint s_warp_emit[9];

uint4 prev_last_td = uint4(0u, 0xFFFFFFFFu, 0u, 0u);
uint cur_exp_start = 0u;
uint out_base = 0u;

for (uint base = 0u; base < tc; base += 256u) {
  if (base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint t = base + tid;
  const bool valid = (t < tc);
  const uint4 td = valid ? ((const device uint4*)TILES)[t] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
  s_td[tid] = td;
  if (tid == 0u) {
    s_td[256] = (base + 256u < tc) ? ((const device uint4*)TILES)[base + 256u] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint4 td_prev = (tid == 0u) ? prev_last_td : s_td[tid - 1u];
  const bool cont_prev = valid && (t > 0u) && (td.y == td_prev.y) && (td_prev.z == 64u) && (td.x == td_prev.x + 64u) && (td.z > 0u);
  uint my_start = (valid && !cont_prev) ? t : 0u;

  for (ushort d = 1; d <= 16; d <<= 1) {
    const uint o = simd_shuffle_up(my_start, d);
    if (lane >= d) my_start = max(my_start, o);
  }
  if (lane == 31u) s_warp_max[sgid] = my_start;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    uint wv = (lane < 8u) ? s_warp_max[lane] : 0u;
    for (ushort d = 1; d <= 4; d <<= 1) {
      const uint o = simd_shuffle_up(wv, d);
      if (lane >= d) wv = max(wv, o);
    }
    if (lane < 8u) s_warp_max[lane] = max(wv, cur_exp_start);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint prefix_before = (sgid == 0u) ? cur_exp_start : s_warp_max[sgid - 1u];
  my_start = max(my_start, prefix_before);
  const uint next_exp_start = s_warp_max[7];
  const uint4 next_last_td = s_td[255];

  const bool is_head = valid && (td.z > 0u) && (((t - my_start) & 1u) == 0u);
  const uint4 td1 = s_td[tid + 1u];
  const bool can_pair = is_head && (t + 1u < tc) && (td1.y == td.y) && (td.z == 64u) && (td1.x == td.x + 64u) && (td1.z > 0u);

  const uint emit = is_head ? 1u : 0u;
  const uint p_sg = simd_prefix_exclusive_sum(emit);
  if (lane == 31u) s_warp_emit[sgid] = p_sg + emit;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    const uint wv = (lane < 8u) ? s_warp_emit[lane] : 0u;
    const uint wp = simd_prefix_exclusive_sum(wv);
    if (lane < 8u) s_warp_emit[lane] = wp;
    if (lane == 7u) s_warp_emit[8] = wp + wv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (is_head) {
    const uint out_idx = out_base + s_warp_emit[sgid] + p_sg;
    ((device uint4*)PTILES)[out_idx] = uint4(td.x, td.y, td.z, can_pair ? td1.z : 0u);
  }

  out_base += s_warp_emit[8];
  cur_exp_start = next_exp_start;
  prev_last_td = next_last_td;
}

if (tid == 0u) PTCOUNT[0] = out_base;
}
