// turbonax_gemm_*: y[M, N] = x[M, K] . w[N, K]^T on the matrix units (matmul2d), one threadgroup a BM x BN output
// tile, NSG simdgroups sharing one tensor op (execution_simdgroups<NSG>). M is read at run time (x_shape[0]), so one
// pipeline serves every row count; N and K are template ints (fixed by the weight); T is the output type.
// Defines (src/root.zig writes them before this text):
//   TX, TACC   the operand type (int8_t or bfloat) and the accumulator (int32_t or float);
//   INT8 1     y = T(float(acc) * xs[m] * ws[n]) (one f32 scale an x row and a w row); INT8 0: y = T(acc);
//   MODE 0     device tensors, the library's own K loop (one run over the whole K, or the whole K slice);
//   MODE 1     device tensors, a K loop of BK-deep slices (multiply_accumulate);
//   MODE 2     a block fold (gemmI8Block, below): FB (the K-block: 32, 64, 128 or 256), WROW;
//   SWZ        tiles in groups of 2^SWZ tile rows (consecutive threadgroups share w's rows: cache reuse);
//   ORDER2D 1  tiles in blocks of 2^SWZ x 2^SWZ, the blocks row-major, each block's tiles column-major;
//   SPLIT S    S > 1: split-K. The threadgroups run slice-major (every tile of K slice 0, then of slice 1, ...); each
//              stores its slice's raw sums (TACC) to y[slice * M + m, n], and kernels/reduce.metal adds the slices and
//              applies the epilogue.
// The grid is padded to whole groups (blocks); a threadgroup past the last tile returns at once. A tile past M or N
// (an edge tile) stores element by element; a full tile stores through the destination tensor. Every read of a
// destination element as an output or a coordinate follows src/mpp.metal's rule (TNX_FOR_HELD: MPP may leave elements
// of a thread unused).
#ifndef MULTI3
#define MULTI3 0
#endif
using namespace mpp::tensor_ops;
#if MULTI3
const int M = xq0_shape[0];
#else
const int M = x_shape[0];
#endif
constexpr int TN = (N + BN - 1) / BN;
const int TM = (M + BM - 1) / BM;
const int GRP = min(1 << SWZ, TM);
#if ORDER2D
constexpr int GC = (1 << SWZ) < TN ? (1 << SWZ) : TN;
constexpr int BC = (TN + GC - 1) / GC;
const int per_slice = ((TM + GRP - 1) / GRP) * GRP * BC * GC;
#else
const int per_slice = ((TM + GRP - 1) / GRP) * GRP * TN;
#endif
const int ks = int(threadgroup_position_in_grid.x) / per_slice;
const int t = int(threadgroup_position_in_grid.x) % per_slice;
#if ORDER2D
const int blk = t / (GRP * GC);
const int w_ = t % (GRP * GC);
const int tm = (blk / BC) * GRP + w_ % GRP;
const int tn = (blk % BC) * GC + w_ / GRP;
#else
const int gi = t / (GRP * TN);
const int rr = t % (GRP * TN);
const int tm = gi * GRP + rr % GRP;
const int tn = rr / GRP;
#endif
if (tm >= TM || tn >= TN) return;
constexpr int KL = K / SPLIT;
const int m0 = tm * BM;
const int n0 = tn * BN;
const int rows = min(BM, M - m0);
const int cols = min(BN, N - n0);
#if MULTI3
const int src_id = (n0 < N_SPLIT0) ? 0 : ((n0 < N_SPLIT1) ? 1 : 2);
const device TX* x_ptr = (src_id == 0) ? xq0 : ((src_id == 1) ? xq1 : xq2);
const device TX* w_ptr = wq;
#else
const device TX* x_ptr = x;
const device TX* w_ptr = w;
#endif
// Each tile's tensors start at its own rows and K slice (64-bit offsets; rows K apart): a whole-matrix tensor indexes
// in int and wraps past 2^31.
tensor<device TX, dextents<int32_t, 2>, tensor_inline> tA((device TX*)x_ptr + size_t(m0) * K + size_t(ks) * KL, dextents<int32_t, 2>(KL, rows), array<int32_t, 2>({1, K}));
tensor<device TX, dextents<int32_t, 2>, tensor_inline> tB((device TX*)w_ptr + size_t(n0) * K + size_t(ks) * KL, dextents<int32_t, 2>(KL, cols), array<int32_t, 2>({1, K}));
#if MODE == 2
// MODE 2 (gemmI8Block; the numerics are docs/int8-formats.md's B and B/R folds): K in FB-deep blocks (FB in 32, 64,
// 128, 256), one `multiply` run a block (it overwrites the destination, so no reset), then the block's fold into the
// thread's f32 accumulator `acc`:
//   B (WROW 0):   acc = fma(float(C_g), xs[g, m] * ws[g, n], acc), g in order, y = T(acc);
//   B/R (WROW 1): acc = fma(float(C_g), xs[g, m], acc), y = T(acc * ws[n]).
// Per-block scales are block-major ([K / FB, M], [K / FB, N]), f32. Up to SG_B blocks of the tile's scales (all NB
// blocks at once when NB <= 16, else chunks of 8) are staged together in threadgroup memory with coalesced flat loads,
// so NB <= 16 needs one prologue barrier and zero barriers in the K loop. SPLIT > 1: each K slice folds its own blocks
// from 0 and stores acc ([SPLIT * M, N] f32); kernels/reduce.metal adds the slices in order and applies the epilogue.
// The scale inputs are only indexed, never cast or passed on, so they work in either address space MLX binds (an input
// under 8 elements is bound `constant`).
constexpr int NB = KL / FB;
constexpr int NT = NSG * 32;
constexpr int CAP = BM * BN / NT;
constexpr int SG_B = NB <= 16 ? NB : 8;
static_assert(KL % FB == 0, "the fold's blocks");
const int tid = int(simdgroup_index_in_threadgroup) * 32 + int(thread_index_in_simdgroup);
const size_t kb0 = size_t(ks) * NB;
constexpr auto desc = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto a0 = tA.template slice<FB, BM>(0, 0);
auto b0 = tB.template slice<FB, BN>(0, 0);
auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
// The used elements of the op's destinations (c0 and the T or float ones below share its map: src/mpp_layout.zig);
// a capacity past CAP poisons the outputs (src/mpp.metal). When all CAP elements are held (every NSG <= 16 tile),
// `all_held` takes the unpredicated TNX_FOR_ALL_IN fast path inside the K loop.
bool over = false;
const ulong hm = tnx_held_mask<CAP>(c0, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));
float acc[CAP];
threadgroup float sx[SG_B][BM];
#if !WROW
threadgroup float sw[SG_B][BN];
#endif
#pragma clang loop unroll(full)
for (int i = 0; i < CAP; ++i) acc[i] = 0.0f;
#if WROW
#define TNX_FOLD_ONE(i_, r_, n_, b_) acc[i_] = metal::fma(float(c0[i_]), sx[b_][r_], acc[i_])
#else
#define TNX_FOLD_ONE(i_, r_, n_, b_) acc[i_] = metal::fma(float(c0[i_]), sx[b_][r_] * sw[b_][n_], acc[i_])
#endif
for (int g0 = 0; g0 < NB; g0 += SG_B) {
  if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = min(SG_B, NB - g0);
  for (int idx = tid; idx < cnt * BM; idx += NT) {
    const int b = idx / BM;
    const int r = idx % BM;
    sx[b][r] = float(xs[(kb0 + size_t(g0 + b)) * size_t(M) + size_t(min(m0 + r, M - 1))]);
  }
#if !WROW
  for (int idx = tid; idx < cnt * BN; idx += NT) {
    const int b = idx / BN;
    const int col = idx % BN;
    sw[b][col] = float(ws[(kb0 + size_t(g0 + b)) * size_t(N) + size_t(min(n0 + col, N - 1))]);
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int b = 0; b < cnt; ++b) {
    const int g = g0 + b;
    auto sa = tA.template slice<FB, BM>(g * FB, 0);
    auto sb = tB.template slice<FB, BN>(g * FB, 0);
    op.run(sa, sb, c0);
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) TNX_FOLD_ONE(i_, r_, n_, b);
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) TNX_FOLD_ONE(i_, r_, n_, b);
    }
  }
}
#if SPLIT > 1
// The slice's acc, at rows ks * M + m of y ([SPLIT * M, N] of f32).
auto pT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, i) pT[i] = acc[i];
if (over) TNX_FOR_HELD_V(pT, i) pT[i] = TNX_NAN;
const size_t base = size_t(ks) * size_t(M) * N;
if (rows == BM && cols == BN) {
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tP((device float*)y + base + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
  pT.store(tP);
} else {
  TNX_FOR_HELD(pT, i, r, c) {
    const int n = n0 + c;
    const int m = m0 + r;
    if (m < M && n < N) ((device float*)y)[base + size_t(m) * N + n] = pT[i];
  }
}
#else
auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
#if !WROW
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, i) dT[i] = T(acc[i]);
#else
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN(hm, CAP, dT, i, r, c) {
  (void)r;
  const int n = min(n0 + c, N - 1);
  dT[i] = T(acc[i] * float(ws[n]));
}
#endif
if (over) TNX_FOR_HELD_V(dT, i) dT[i] = T(TNX_NAN);
if (rows == BM && cols == BN) {
  tensor<device T, dextents<int32_t, 2>, tensor_inline> tC((device T*)y + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
  dT.store(tC);
} else {
  TNX_FOR_HELD(dT, i, r, c) {
    const int n = n0 + c;
    const int m = m0 + r;
    if (m < M && n < N) y[size_t(m) * N + n] = dT[i];
  }
}
#endif
#else
#if MODE == 0
constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TACC>();
op.run(tA, tB, cT);
#if SPLIT == 1
auto dT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), T>();
#endif
#else
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto a0 = tA.template slice<BK, BM>(0, 0);
auto b0 = tB.template slice<BK, BN>(0, 0);
auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), TACC>();
TNX_FOR_HELD_V(cT, i) cT[i] = 0;
for (int kb = 0; kb < KL / BK; ++kb) {
  auto sa = tA.template slice<BK, BM>(kb * BK, 0);
  auto sb = tB.template slice<BK, BN>(kb * BK, 0);
  op.run(sa, sb, cT);
}
#if SPLIT == 1
auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
#endif
#endif
#if SPLIT > 1
// The slice's raw sums, at rows ks * M + m of y ([SPLIT * M, N] of TACC).
const size_t base = size_t(ks) * size_t(M) * N;
if (rows == BM && cols == BN) {
  tensor<device TACC, dextents<int32_t, 2>, tensor_inline> tP((device TACC*)y + base + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
  cT.store(tP);
} else {
  TNX_FOR_HELD(cT, i, r, c) {
    const int n = n0 + c;
    const int m = m0 + r;
    if (m < M && n < N) ((device TACC*)y)[base + size_t(m) * N + n] = cT[i];
  }
}
#else
#if INT8
TNX_FOR_HELD(cT, i, r, c) {
  const int n = min(n0 + c, N - 1);
  const int m = min(m0 + r, M - 1);
#if MULTI3
  const float xs_val = (src_id == 0) ? xs0[m] : ((src_id == 1) ? xs1[m] : xs2[m]);
  dT[i] = T(float(cT[i]) * xs_val * ws[n]);
#else
  dT[i] = T(float(cT[i]) * xs[m] * ws[n]);
#endif
}
#else
TNX_FOR_HELD_V(cT, i) dT[i] = T(cT[i]);
#endif
if (rows == BM && cols == BN) {
  tensor<device T, dextents<int32_t, 2>, tensor_inline> tC((device T*)y + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
  dT.store(tC);
} else {
  TNX_FOR_HELD(dT, i, r, c) {
    const int n = n0 + c;
    const int m = m0 + r;
    if (m < M && n < N) y[size_t(m) * N + n] = dT[i];
  }
}
#endif
#endif
