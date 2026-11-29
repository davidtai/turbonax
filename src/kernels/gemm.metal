// turbonax_gemm_*: y[M, N] = x[M, K] . w[N, K]^T on the matrix units (matmul2d), one threadgroup a BM x BN output
// tile, NSG simdgroups sharing one tensor op (execution_simdgroups<NSG>). M is read at run time (x_shape[0]), so one
// pipeline serves every row count; N and K are template ints (fixed by the weight); T is the output type.
// Defines (src/root.zig writes them before this text):
//   TX, TACC   the operand type (int8_t or bfloat) and the accumulator (int32_t or float);
//   INT8 1     y = T(float(acc) * xs[m] * ws[n]) (one f32 scale an x row and a w row); INT8 0: y = T(acc);
//   MODE 0     device tensors, the library's own K loop (one run over the whole K, or the whole K slice);
//   MODE 1     device tensors, a K loop of BK-deep slices (multiply_accumulate);
//   SWZ        tiles in groups of 2^SWZ tile rows (consecutive threadgroups share w's rows: cache reuse);
//   ORDER2D 1  tiles in blocks of 2^SWZ x 2^SWZ, the blocks row-major, each block's tiles column-major;
//   SPLIT S    S > 1: split-K. The threadgroups run slice-major (every tile of K slice 0, then of slice 1, ...); each
//              stores its slice's raw sums (TACC) to y[slice * M + m, n], and kernels/reduce.metal adds the slices and
//              applies the epilogue.
// The grid is padded to whole groups (blocks); a threadgroup past the last tile returns at once. A tile past M or N
// (an edge tile) stores element by element; a full tile stores through the destination tensor.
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
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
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
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    auto ids = cT.get_multidimensional_index(i);
    const int n = n0 + int(ids[0]);
    const int m = m0 + int(ids[1]);
    if (m < M && n < N) ((device TACC*)y)[base + size_t(m) * N + n] = cT[i];
  }
}
#else
for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
#if INT8
  auto ids = cT.get_multidimensional_index(i);
  const int n = min(n0 + int(ids[0]), N - 1);
  const int m = min(m0 + int(ids[1]), M - 1);
  dT[i] = T(float(cT[i]) * xs[m] * ws[n]);
#else
  dT[i] = T(cT[i]);
#endif
}
if (rows == BM && cols == BN) {
  tensor<device T, dextents<int32_t, 2>, tensor_inline> tC((device T*)y + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
  dT.store(tC);
} else {
  for (uint16_t i = 0; i < dT.get_capacity(); ++i) {
    auto ids = dT.get_multidimensional_index(i);
    const int n = n0 + int(ids[0]);
    const int m = m0 + int(ids[1]);
    if (m < M && n < N) y[size_t(m) * N + n] = dT[i];
  }
}
#endif
