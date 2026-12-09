// tnx_mpp_layout_* (src/mpp_layout.zig): this OS's MPP map of one matmul2d op's cooperative tensors, one threadgroup of
// the op's threads. MPP decides the map from the descriptor, the operand and destination element types and the thread
// count (MPPTensorOpsMatMul2dImpl.h), so the operands here are plain device tensors of the launched kernels' element
// types. No op runs.
// Defines (src/mpp_layout.zig writes them before this text):
//   OPER 0     destinations: record 0 is the destination of element type DT, record 1 the one of DT2 (when DT2_ON);
//   OPER 1     a one-simdgroup op's inputs and destination: record 0 the left input, 1 the right, 2 the destination;
//   BM, BN, BK the descriptor (BK 0: a dynamic K, the kernels' whole-K run); NSG the simdgroups (0: execution_simdgroup);
//   TRANS_R, RELAXED, MACC (multiply_accumulate, else multiply); LT, RT the operand types, LPT, RPT their pointer types.
// out [threads][3][1 + CMAX] int32: record r of a thread at (tid * 3 + r) * (1 + CMAX): [0] the capacity (-1: no such
// record), then element i: (row << 16) | column for a used element, -1 for an unused one, -2 past the capacity. Input
// records have no validity check (MPP has none for inputs before 26.2): every element below the capacity is recorded.
using namespace mpp::tensor_ops;
constexpr int CMAX = 128;
const uint tid = thread_position_in_threadgroup.x;
device int* o = out + tid * 3 * (1 + CMAX);
for (int i = 0; i < 3 * (1 + CMAX); ++i) o[i] = (i % (1 + CMAX)) == 0 ? -1 : -2;
// A destination through the header's own loop: every element below the capacity starts unused, TNX_FOR_HELD marks the
// used ones.
#define TNX_PUT_DEST(r, c) do {                                              \
    device int* o_ = o + (r) * (1 + CMAX);                                   \
    const int cap_ = int((c).get_capacity());                                \
    o_[0] = cap_;                                                            \
    for (int i_ = 0; i_ < min(cap_, CMAX); ++i_) o_[1 + i_] = -1;            \
    TNX_FOR_HELD(c, e_, row_, col_) {                                        \
      if (e_ < CMAX) o_[1 + e_] = (row_ << 16) | col_;                       \
    }                                                                        \
  } while (0)
#define TNX_PUT_IN(r, c) do {                                                \
    device int* o_ = o + (r) * (1 + CMAX);                                   \
    const int cap_ = int((c).get_capacity());                                \
    o_[0] = cap_;                                                            \
    for (ushort i_ = 0; i_ < ushort(min(cap_, CMAX)); ++i_) {                \
      const auto ids_ = (c).get_multidimensional_index(i_);                  \
      o_[1 + i_] = (int(ids_[1]) << 16) | int(ids_[0]);                      \
    }                                                                        \
  } while (0)
#if MACC
#define TNX_MODE_ matmul2d_descriptor::mode::multiply_accumulate
#else
#define TNX_MODE_ matmul2d_descriptor::mode::multiply
#endif
#if NSG == 0
#define TNX_SCOPE_ execution_simdgroup
#else
#define TNX_SCOPE_ execution_simdgroups<NSG>
#endif
#if OPER == 1
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, TRANS_R, RELAXED, TNX_MODE_);
matmul2d<desc, TNX_SCOPE_> op;
auto a = op.template get_left_input_cooperative_tensor<LT, RT, DT>();
auto b = op.template get_right_input_cooperative_tensor<LT, RT, DT>();
auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, DT>();
TNX_PUT_IN(0, a);
TNX_PUT_IN(1, b);
TNX_PUT_DEST(2, c);
#else
#if BK == 0
constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, TRANS_R, RELAXED, TNX_MODE_);
constexpr int KD = 256;
#else
constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, TRANS_R, RELAXED, TNX_MODE_);
constexpr int KD = BK;
#endif
matmul2d<desc, TNX_SCOPE_> op;
tensor<device LT, dextents<int32_t, 2>, tensor_inline> tA((device LPT*)x, dextents<int32_t, 2>(KD, BM));
#if TRANS_R
tensor<device RT, dextents<int32_t, 2>, tensor_inline> tB((device RPT*)x, dextents<int32_t, 2>(KD, BN));
#else
tensor<device RT, dextents<int32_t, 2>, tensor_inline> tB((device RPT*)x, dextents<int32_t, 2>(BN, KD));
#endif
#if BK == 0
auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), DT>();
#if DT2_ON
auto d = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), DT2>();
#endif
#else
auto a0 = tA.template slice<BK, BM>(0, 0);
#if TRANS_R
auto b0 = tB.template slice<BK, BN>(0, 0);
#else
auto b0 = tB.template slice<BN, BK>(0, 0);
#endif
auto c = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), DT>();
#if DT2_ON
auto d = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), DT2>();
#endif
#endif
TNX_PUT_DEST(0, c);
#if DT2_ON
TNX_PUT_DEST(1, d);
#endif
#endif
