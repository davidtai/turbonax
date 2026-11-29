// turbonax_bmm_*: batched GEMMs y[b] = x[b] . w[b] on the matrix units (matmul2d), one threadgroup a BM x BN output
// tile of one batch (the grid's z), NSG simdgroups sharing one tensor op (execution_simdgroups<NSG>). The sums are f32;
// y = T(sum). Every operand is read in place through its strides (MLX passes x_strides and w_strides; the inputs are not
// made row-contiguous), so a strided view (one projection's heads, a slice of a stacked weight) is never copied.
// Template ints: N, K (the weight's), B (the batches); T the output type. M is read at run time (x's second-last dim),
// so one pipeline serves every row count. x is [B, M, K] or [1, B, M, K]; w is [B, N, K] or [B, K, N] (WKN).
// Defines (src/batched/batched.zig writes them before this text):
//   MODE, BM, BN, NSG, BK, SWZ, ORDER2D   as in kernels/gemm.metal (no split-K: the batches fill the grid);
//   WKN 0   w is [B, N, K]: y = x . w^T (the weight's K stride the small one, a linear layer's layout);
//   WKN 1   w is [B, K, N]: y = x . w (its N stride the small one);
//   YMBN 0  y is [B, M, N], contiguous;
//   YMBN 1  y is [M, B * N], contiguous: row m holds batch b's N outputs at columns b * N (the heads of one row side by
//           side, as a following projection reads them).
// The grid is padded to whole groups (blocks); a threadgroup past the last tile returns at once. A tile past M or N
// (an edge tile) stores element by element; a full tile stores through the destination tensor.
using namespace mpp::tensor_ops;
const int XD = int(x_ndim);
const int M = x_shape[XD - 2];
const size_t xsb = size_t(x_strides[XD - 3]);
const int xsm = int(x_strides[XD - 2]);
const int xsk = int(x_strides[XD - 1]);
const size_t wsb = size_t(w_strides[0]);
const int ws1 = int(w_strides[1]);
const int ws2 = int(w_strides[2]);
constexpr int TN = (N + BN - 1) / BN;
const int TM = (M + BM - 1) / BM;
const int GRP = min(1 << SWZ, TM);
const int t = int(threadgroup_position_in_grid.x);
#if ORDER2D
constexpr int GC = (1 << SWZ) < TN ? (1 << SWZ) : TN;
constexpr int BC = (TN + GC - 1) / GC;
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
const int b = int(threadgroup_position_in_grid.z);
const int m0 = tm * BM;
const int n0 = tn * BN;
const int rows = min(BM, M - m0);
const int cols = min(BN, N - n0);
// Each tile's tensors start at its own batch and rows (64-bit offsets); within a tile every index fits in int.
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)x + size_t(b) * xsb + size_t(m0) * size_t(xsm), dextents<int32_t, 2>(K, rows), array<int32_t, 2>({xsk, xsm}));
#if WKN
// w [B, K, N]: the right operand untransposed, dims (n, k).
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)w + size_t(b) * wsb + size_t(n0) * size_t(ws2), dextents<int32_t, 2>(cols, K), array<int32_t, 2>({ws2, ws1}));
#define TRANS_R false
#else
// w [B, N, K]: the right operand transposed, dims (k, n).
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)w + size_t(b) * wsb + size_t(n0) * size_t(ws1), dextents<int32_t, 2>(K, cols), array<int32_t, 2>({ws2, ws1}));
#define TRANS_R true
#endif
#if MODE == 0
constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, TRANS_R, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
op.run(tA, tB, cT);
auto dT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), T>();
#else
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, TRANS_R, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto a0 = tA.template slice<BK, BM>(0, 0);
#if WKN
auto b0 = tB.template slice<BN, BK>(0, 0);
#else
auto b0 = tB.template slice<BK, BN>(0, 0);
#endif
auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
for (int kb = 0; kb < K / BK; ++kb) {
  auto sa = tA.template slice<BK, BM>(kb * BK, 0);
#if WKN
  auto sb = tB.template slice<BN, BK>(0, kb * BK);
#else
  auto sb = tB.template slice<BK, BN>(kb * BK, 0);
#endif
  op.run(sa, sb, cT);
}
auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
#endif
for (uint16_t i = 0; i < cT.get_capacity(); ++i) dT[i] = T(cT[i]);
#if YMBN
constexpr int ysr = B * N;
const size_t base = size_t(m0) * size_t(ysr) + size_t(b) * N + n0;
#else
constexpr int ysr = N;
const size_t base = (size_t(b) * size_t(M) + size_t(m0)) * N + n0;
#endif
if (rows == BM && cols == BN) {
  tensor<device T, dextents<int32_t, 2>, tensor_inline> tC(y + base, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, ysr}));
  dT.store(tC);
} else {
  for (uint16_t i = 0; i < dT.get_capacity(); ++i) {
    auto ids = dT.get_multidimensional_index(i);
    const int n = int(ids[0]);
    const int m = int(ids[1]);
    if (m < rows && n < cols) y[base + size_t(m) * ysr + n] = dT[i];
  }
}
