// turbonax_sat_* (the format saturation sweep, src/sweep.zig; a benchmark, never a served kernel): C[M, N] = A[M, K] x B[N, K]^T on matmul2d, one
// threadgroup a BM x BN tile, NSG simdgroups (execution_simdgroups<NSG>). Template ints: M, N, K. Defines:
//   TA, TB, TC   operand and destination types; AP, BP the pointer types their tensors take (uchar for a format type);
//   ABITS, BBITS stored bits a value; ASCALE / BSCALE native ue8m0 block scales (32-deep) on an operand (MODE 0 / 1);
//   MODE 0       device tensors, the library's own K loop (one run over the whole K);
//   MODE 1       device tensors, a K loop of BK-deep slices (multiply_accumulate);
//   MODE 2       BK-deep A and B steps staged in threadgroup memory (double-buffered: step k + 1 loads while step k runs);
//   SWZ          tiles in groups of 2^SWZ tile rows (consecutive threadgroups share B columns: cache reuse); TWOD 1:
//                in 2^SWZ x 2^SWZ blocks of tiles (both operands' panels stay small enough to reuse at 16384);
//   NEED_TYPE    0 where an operand type is missing from this compile (out[0] = -12345, nothing else runs).
using namespace mpp::tensor_ops;
constexpr int TM = M / BM;
constexpr int TN = N / BN;
constexpr int GRP = (1 << SWZ) < TM ? (1 << SWZ) : TM;
const uint t = threadgroup_position_in_grid.x;
#if defined(NEED_TYPE) && !(NEED_TYPE)
if (t == 0 && thread_index_in_threadgroup == 0) out[0] = TC(-12345);
return;
#else
#if TWOD
// Blocks of GRP x GRP tiles, the blocks row-major, each block's tiles column-major.
constexpr int GC = (1 << SWZ) < TN ? (1 << SWZ) : TN;
const uint blk = t / uint(GRP * GC);
const uint w_ = t % uint(GRP * GC);
const int m0 = int((blk / uint(TN / GC)) * GRP + w_ % GRP) * BM;
const int n0 = int((blk % uint(TN / GC)) * GC + w_ / GRP) * BN;
#else
const uint per = uint(GRP * TN);
const uint gi = t / per;
const uint rr = t % per;
const int m0 = int(gi * GRP + rr % GRP) * BM;
const int n0 = int(rr / GRP) * BN;
#endif
const device uchar* ab = (const device uchar*)a + size_t(m0) * K * ABITS / 8;
const device uchar* wb = (const device uchar*)w + size_t(n0) * K * BBITS / 8;
tensor<device TC, dextents<int32_t, 2>, tensor_inline> tC((device TC*)out + size_t(m0) * N + n0, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N}));
#if MODE == 0 || MODE == 1
#if ASCALE || BSCALE
using SB = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
#endif
#if ASCALE
SB pa(((device uchar*)asc + size_t(m0) * (K / 32)));
tensor<device TA, dextents<int32_t, 2>, tensor_inline, SB> tA((device AP*)ab, dextents<int32_t, 2>(K, BM), pa);
#else
tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA((device AP*)ab, dextents<int32_t, 2>(K, BM));
#endif
#if BSCALE
SB pw(((device uchar*)wsc + size_t(n0) * (K / 32)));
tensor<device TB, dextents<int32_t, 2>, tensor_inline, SB> tB((device BP*)wb, dextents<int32_t, 2>(K, BN), pw);
#else
tensor<device TB, dextents<int32_t, 2>, tensor_inline> tB((device BP*)wb, dextents<int32_t, 2>(K, BN));
#endif
#if MODE == 0
constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TC>();
op.run(tA, tB, cT);
#else
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto a0 = tA.template slice<BK, BM>(0, 0);
auto b0 = tB.template slice<BK, BN>(0, 0);
auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), TC>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
for (int kb = 0; kb < K / BK; ++kb) {
  auto sa = tA.template slice<BK, BM>(kb * BK, 0);
  auto sb = tB.template slice<BK, BN>(kb * BK, 0);
  op.run(sa, sb, cT);
}
#endif
#else
constexpr int RA = BK * ABITS / 8;
constexpr int RB = BK * BBITS / 8;
constexpr int NT = NSG * 32;
threadgroup uint4 As4[2][BM * RA / 16];
threadgroup uint4 Bs4[2][BN * RB / 16];
const uint tid = thread_index_in_threadgroup;
tensor<threadgroup TA, dextents<int, 2>, tensor_inline> tA0((threadgroup AP*)&As4[0][0], dextents<int, 2>(BK, BM));
tensor<threadgroup TA, dextents<int, 2>, tensor_inline> tA1((threadgroup AP*)&As4[1][0], dextents<int, 2>(BK, BM));
tensor<threadgroup TB, dextents<int, 2>, tensor_inline> tB0((threadgroup BP*)&Bs4[0][0], dextents<int, 2>(BK, BN));
tensor<threadgroup TB, dextents<int, 2>, tensor_inline> tB1((threadgroup BP*)&Bs4[1][0], dextents<int, 2>(BK, BN));
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), TC>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
#define SAT_STAGE(kb, b)                                                                             \
  {                                                                                                  \
    for (uint i = tid; i < uint(BM * RA / 16); i += NT)                                              \
      As4[b][i] = *((const device uint4*)(ab + size_t(i / (RA / 16)) * (K * ABITS / 8) + (kb) * RA) + i % (RA / 16)); \
    for (uint i = tid; i < uint(BN * RB / 16); i += NT)                                              \
      Bs4[b][i] = *((const device uint4*)(wb + size_t(i / (RB / 16)) * (K * BBITS / 8) + (kb) * RB) + i % (RB / 16)); \
  }
SAT_STAGE(0, 0)
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int kb = 0; kb < K / BK; ++kb) {
  if (kb + 1 < K / BK) SAT_STAGE(kb + 1, (kb + 1) & 1)
  if ((kb & 1) == 0) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#undef SAT_STAGE
#endif
cT.store(tC);
#endif
