// turbonax_peak_* (the compute-only ceiling, src/sweep.zig; a benchmark, never a served kernel): the matrix units' rate with no memory term.
// Each threadgroup loads one BM x BK A tile and one BN x BK B tile once (threadgroup memory; device tensors for the MX
// forms, whose scale planes come from device memory), then runs the same multiply_accumulate ITERS times into a live
// accumulator and stores it once (threadgroup 0's tile is the checked output; every threadgroup stores, so none of the
// work can be dropped). Template ints: ITERS. Defines as sat_gemm.metal, plus:
//   PERSG 0   one BM x BN x BK op on execution_simdgroups<NSG>;
//   PERSG 1   each simdgroup its own SGM x SGN x BK op (execution_simdgroup) on its slice of the tile.
using namespace mpp::tensor_ops;
const uint t = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
#if defined(NEED_TYPE) && !(NEED_TYPE)
if (t == 0 && tid == 0) out[0] = TC(-12345);
return;
#else
constexpr int RA = BK * ABITS / 8;
constexpr int RB = BK * BBITS / 8;
constexpr int NT = NSG * 32;
#if ASCALE || BSCALE
using SB = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
#endif
#if ASCALE
SB pa(((device uchar*)asc));
tensor<device TA, dextents<int32_t, 2>, tensor_inline, SB> tA((device AP*)a, dextents<int32_t, 2>(BK, BM), pa);
#elif BSCALE
tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA((device AP*)a, dextents<int32_t, 2>(BK, BM));
#endif
#if BSCALE
SB pw(((device uchar*)wsc));
tensor<device TB, dextents<int32_t, 2>, tensor_inline, SB> tB((device BP*)w, dextents<int32_t, 2>(BK, BN), pw);
#else
threadgroup uint4 As4[BM * RA / 16];
threadgroup uint4 Bs4[BN * RB / 16];
for (uint i = tid; i < uint(BM * RA / 16); i += NT) As4[i] = ((const device uint4*)a)[i];
for (uint i = tid; i < uint(BN * RB / 16); i += NT) Bs4[i] = ((const device uint4*)w)[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
tensor<threadgroup TA, dextents<int, 2>, tensor_inline> tA((threadgroup AP*)&As4[0], dextents<int, 2>(BK, BM));
tensor<threadgroup TB, dextents<int, 2>, tensor_inline> tB((threadgroup BP*)&Bs4[0], dextents<int, 2>(BK, BN));
#endif
#if PERSG
const uint sg = simdgroup_index_in_threadgroup;
const int sm0 = int(sg / uint(BN / SGN)) * SGM;
const int sn0 = int(sg % uint(BN / SGN)) * SGN;
constexpr auto desc = matmul2d_descriptor(SGM, SGN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto sa = tA.template slice<BK, SGM>(0, sm0);
auto sb = tB.template slice<BK, SGN>(0, sn0);
auto cT = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), TC>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
for (int it = 0; it < ITERS; ++it) op.run(sa, sb, cT);
tensor<device TC, dextents<int32_t, 2>, tensor_inline> tC((device TC*)out + size_t(t) * BM * BN + size_t(sm0) * BN + sn0, dextents<int32_t, 2>(SGN, SGM), array<int32_t, 2>({1, BN}));
#else
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TC>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;
for (int it = 0; it < ITERS; ++it) op.run(tA, tB, cT);
tensor<device TC, dextents<int32_t, 2>, tensor_inline> tC((device TC*)out + size_t(t) * BM * BN, dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, BN}));
#endif
cT.store(tC);
#endif
