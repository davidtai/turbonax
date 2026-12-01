// turbonax_gemm_*: y[M, N] = x[M, K] . w[N, K]^T on the matrix units (matmul2d), one threadgroup a BM x BN output
// tile, NSG simdgroups sharing one tensor op (execution_simdgroups<NSG>). M is read at run time (x_shape[0]), so one
// pipeline serves every row count; N and K are template ints (fixed by the weight); T is the output type.
// Defines (src/root.zig writes them before this text):
//   TX, TACC   the operand type (int8_t or bfloat) and the accumulator (int32_t or float);
//   INT8 1     y = T(float(acc) * xs[m] * ws[n]) (one f32 scale an x row and a w row); INT8 0: y = T(acc);
//   MODE 0     device tensors, the library's own K loop (one run over the whole K, or the whole K slice);
//   MODE 1     device tensors, a K loop of BK-deep slices (multiply_accumulate);
//   MODE 2     a block fold (gemmI8Block, below): FOLD (1 B, 2 L), FB (the K-block), WROW, SCE, PING;
//   SWZ        tiles in groups of 2^SWZ tile rows (consecutive threadgroups share w's rows: cache reuse);
//   ORDER2D 1  tiles in blocks of 2^SWZ x 2^SWZ, the blocks row-major, each block's tiles column-major;
//   SPLIT S    S > 1: split-K. The threadgroups run slice-major (every tile of K slice 0, then of slice 1, ...); each
//              stores its slice's raw sums (TACC) to y[slice * M + m, n], and kernels/reduce.metal adds the slices and
//              applies the epilogue.
// The grid is padded to whole groups (blocks); a threadgroup past the last tile returns at once. A tile past M or N
// (an edge tile) stores element by element; a full tile stores through the destination tensor. Every read of a
// destination element as an output or a coordinate follows src/mpp.metal's rule (TNX_FOR_HELD: MPP may leave elements
// of a thread unused).
using namespace mpp::tensor_ops;
const int M = x_shape[0];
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
// Each tile's tensors start at its own rows and K slice (64-bit offsets; rows K apart): a whole-matrix tensor indexes
// in int and wraps past 2^31.
tensor<device TX, dextents<int32_t, 2>, tensor_inline> tA((device TX*)x + size_t(m0) * K + size_t(ks) * KL, dextents<int32_t, 2>(KL, rows), array<int32_t, 2>({1, K}));
tensor<device TX, dextents<int32_t, 2>, tensor_inline> tB((device TX*)w + size_t(n0) * K + size_t(ks) * KL, dextents<int32_t, 2>(KL, cols), array<int32_t, 2>({1, K}));
#if MODE == 2
// MODE 2 (gemmI8Block; the numerics are docs/int8-formats.md's folds): K in FB-deep blocks, one `multiply` run a
// block (it overwrites the destination, so no reset), then the block's fold into the thread's accumulator `acc`:
//   FOLD 1 (B): acc = fma(float(C_g), xs[g, m] * ws[g, n], acc) in f32, g in order, y = T(acc); WROW (B/R):
//               acc = fma(float(C_g), xs[g, m], acc), y = T(acc * ws[n]); SCE: the scales are e8m0 codes (uint8),
//               value 2^(c - 133), 0 for c < 7;
//   FOLD 2 (L): acc += C_g * 2^(ox[g, m] + ow[g, n]) in int32 (WROW: ox only), y = T((float(acc) * xs[m]) * ws[n]),
//               xs [M] and ws [N] the stored row scales.
// Per-block scales, codes and offsets are block-major ([K / FB, M], [K / FB, N]). Each block's BM + BN of them for
// the tile are staged in threadgroup memory, double-buffered: block g + 1's load while block g runs and folds. PING:
// two destination tensors in turn, block g + 1's MMAs issued before block g's fold (KL / FB even). SPLIT > 1: each K
// slice folds its own blocks from 0 and stores acc ([SPLIT * M, N], f32 or int32); kernels/reduce.metal adds the slices
// in order and applies the epilogue. The scale and offset inputs are only indexed, never cast or passed on, so they
// work in either address space MLX binds (an input under 8 elements is bound `constant`).
constexpr int NB = KL / FB;
constexpr int NT = NSG * 32;
constexpr int CAP = BM * BN / NT;
static_assert(KL % FB == 0 && (PING == 0 || NB % 2 == 0), "the fold's blocks");
const int tid = int(simdgroup_index_in_threadgroup) * 32 + int(thread_index_in_simdgroup);
const size_t kb0 = size_t(ks) * NB;
constexpr auto desc = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto a0 = tA.template slice<FB, BM>(0, 0);
auto b0 = tB.template slice<FB, BN>(0, 0);
auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
// The used elements of the op's destinations (c0, c1, and the T or TPART ones below share its map: src/mpp_layout.zig);
// a capacity past CAP poisons the outputs (src/mpp.metal).
bool over = false;
const ulong hm = tnx_held_mask<CAP>(c0, over);
#if PING
auto c1 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
#endif
#if SCE
#define TNX_SC(v) (uint(v) < 7u ? 0.0f : as_type<float>((uint(v) - 6u) << 23))
#else
#define TNX_SC(v) float(v)
#endif
#if FOLD == 1
float acc[CAP];
threadgroup float sx[2][BM];
#if !WROW
threadgroup float sw[2][BN];
#endif
#define TNX_X(i) TNX_SC(xs[i])
#define TNX_W(i) TNX_SC(ws[i])
#else
int acc[CAP];
threadgroup uchar sx[2][BM];
#if !WROW
threadgroup uchar sw[2][BN];
#endif
#define TNX_X(i) ox[i]
#define TNX_W(i) ow[i]
#endif
#pragma clang loop unroll(full)
for (int i = 0; i < CAP; ++i) acc[i] = 0;
#if WROW
#define TNX_STAGE_W(g)
#else
#define TNX_STAGE_W(g) for (int i_ = tid; i_ < BN; i_ += NT) sw[(g) & 1][i_] = TNX_W((kb0 + size_t(g)) * size_t(N) + size_t(min(n0 + i_, N - 1)));
#endif
#define TNX_STAGE(g) do { \
    for (int i_ = tid; i_ < BM; i_ += NT) sx[(g) & 1][i_] = TNX_X((kb0 + size_t(g)) * size_t(M) + size_t(min(m0 + i_, M - 1))); \
    TNX_STAGE_W(g) \
  } while (0)
#if FOLD == 1 && WROW
#define TNX_FOLD_ONE(c, i_, r_, n_, p_) acc[i_] = metal::fma(float(c[i_]), sx[p_][r_], acc[i_])
#elif FOLD == 1
// The scale product flushed to zero below 2^-126 (the standard's rule), whatever the GPU does with subnormals.
#define TNX_FOLD_ONE(c, i_, r_, n_, p_) do { \
    const float sp_ = sx[p_][r_] * sw[p_][n_]; \
    acc[i_] = metal::fma(float(c[i_]), abs(sp_) < FLT_MIN ? 0.0f * sp_ : sp_, acc[i_]); \
  } while (0)
#elif WROW
#define TNX_FOLD_ONE(c, i_, r_, n_, p_) acc[i_] += c[i_] * int(1u << uint(sx[p_][r_]))
#else
#define TNX_FOLD_ONE(c, i_, r_, n_, p_) acc[i_] += c[i_] * int(1u << (uint(sx[p_][r_]) + uint(sw[p_][n_])))
#endif
#define TNX_FOLD(c, g) do { \
    const int p_ = (g) & 1; \
    _Pragma("clang loop unroll(full)") \
    TNX_FOR_HELD_IN(hm, CAP, c, i_, r_, n_) TNX_FOLD_ONE(c, i_, r_, n_, p_); \
  } while (0)
#define TNX_RUN(c, g) do { auto sa_ = tA.template slice<FB, BM>((g) * FB, 0); auto sb_ = tB.template slice<FB, BN>((g) * FB, 0); op.run(sa_, sb_, c); } while (0)
TNX_STAGE(0);
threadgroup_barrier(mem_flags::mem_threadgroup);
#if PING
TNX_RUN(c0, 0);
for (int g = 0; g < NB; g += 2) {
  TNX_STAGE(g + 1);
  TNX_RUN(c1, g + 1);
  TNX_FOLD(c0, g);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (g + 2 < NB) {
    TNX_STAGE(g + 2);
    TNX_RUN(c0, g + 2);
  }
  TNX_FOLD(c1, g + 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#else
for (int g = 0; g < NB; ++g) {
  TNX_RUN(c0, g);
  if (g + 1 < NB) TNX_STAGE(g + 1);
  TNX_FOLD(c0, g);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif
#if SPLIT > 1
// The slice's acc, at rows ks * M + m of y ([SPLIT * M, N] of f32 (FOLD 1) or int32 (FOLD 2)).
#if FOLD == 1
typedef float TPART;
#else
typedef int32_t TPART;
#endif
auto pT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), TPART>();
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, i) pT[i] = acc[i];
// A capacity past CAP: every partial poisoned (NaN for f32; INT_MIN for int32, which has no NaN).
#if FOLD == 1
if (over) TNX_FOR_HELD_V(pT, i) pT[i] = TNX_NAN;
#else
if (over) TNX_FOR_HELD_V(pT, i) pT[i] = as_type<int32_t>(0x80000000u);
#endif
const size_t base = size_t(ks) * size_t(M) * N;
if (rows == BM && cols == BN) {
  tensor<device TPART, dextents<int32_t, 2>, tensor_inline> tP((device TPART*)y + base + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
  pT.store(tP);
} else {
  TNX_FOR_HELD(pT, i, r, c) {
    const int n = n0 + c;
    const int m = m0 + r;
    if (m < M && n < N) ((device TPART*)y)[base + size_t(m) * N + n] = pT[i];
  }
}
#else
auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
#if FOLD == 1 && !WROW
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, i) dT[i] = T(acc[i]);
#elif FOLD == 1
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN(hm, CAP, dT, i, r, c) {
  const int n = min(n0 + c, N - 1);
  dT[i] = T(acc[i] * TNX_SC(ws[n]));
}
#else
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN(hm, CAP, dT, i, r, c) {
  const int n = min(n0 + c, N - 1);
  const int m = min(m0 + r, M - 1);
  dT[i] = T(float(acc[i]) * xs[m] * ws[n]);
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
  dT[i] = T(float(cT[i]) * xs[m] * ws[n]);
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
