//! TurboNAX HINT4 (L4G16-H256-B256F & L4G32-H256-B256F) 3D MoE kernels:
//!   - `unpackHint4lMoeToI8`: decode packed U8 + U64/U32 micro-scales -> exact INT8 [E, N, K]
//!   - `moeGemvHint4lB256`: decode gather-GEMV (M=1..32, Stage-1 or Stage-2)
//!   - `moeGemvHint4lStage2WeightedSum`: decode Stage-2 across topk + weighted sum -> [M, K_OUT]
//!   - `coopGemmHint4lB256`: prefill BM=64 BN=128 cooperative NAX grouped GEMM
//!   - `coopGemmHint4lStage2ScatterB256`: prefill BM=64 BN=128 NAX Stage-2 + weighted atomic scatter-reduce

const std = @import("std");
const dispatch_env = @import("../dispatch_env.zig");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("../w8a8/w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const hint8_gemv = @import("../w8a8/hint8_gemv.zig");
const hint8_moe = @import("../w8a8/hint8_moe.zig");
const hint8_moe_fused = @import("../w8a8/hint8_moe_fused.zig");

const SIGN_LUT_HEADER = @import("../w8a8/sign_lut.zig").SIGN_LUT_HEADER;

pub const MOE_SRC = @embedFile("moe.metal");
pub const LUT_HEADER = SIGN_LUT_HEADER ++ "\n" ++ @embedFile("lut.metal");
pub const MPP_HEADER = @embedFile("../mpp.metal");

const H4L_NAX_V2_HEADER =
    \\inline short2 h4_nax_coord(uint lane) {
    \\  const short qid = short(lane >> 2);
    \\  return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1) & 3u));
    \\}
    \\inline void h4_nax_mma_16x32x16(
    \\    thread float4& cn0_lo, thread float4& cn0_hi,
    \\    thread float4& cn1_lo, thread float4& cn1_hi,
    \\    metal::vec<bfloat, 4> a_lo, metal::vec<bfloat, 4> a_hi,
    \\    metal::vec<bfloat, 4> bn0_lo, metal::vec<bfloat, 4> bn0_hi,
    \\    metal::vec<bfloat, 4> bn1_lo, metal::vec<bfloat, 4> bn1_hi) {
    \\  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\      16, 32, 16, false, true, true,
    \\      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\  auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\  auto b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\  auto c = op.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a)>,
    \\      metal::remove_addrspace_t<decltype(b)>, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < 4; ++i) {
    \\    a[i] = a_lo[i];
    \\    a[4 + i] = a_hi[i];
    \\    b[i] = bn0_lo[i];
    \\    b[4 + i] = bn0_hi[i];
    \\    b[8 + i] = bn1_lo[i];
    \\    b[12 + i] = bn1_hi[i];
    \\    c[i] = cn0_lo[i];
    \\    c[4 + i] = cn0_hi[i];
    \\    c[8 + i] = cn1_lo[i];
    \\    c[12 + i] = cn1_hi[i];
    \\  }
    \\  op.run(a, b, c);
    \\  #pragma clang loop unroll(full)
    \\  for (short i = 0; i < 4; ++i) {
    \\    cn0_lo[i] = c[i];
    \\    cn0_hi[i] = c[4 + i];
    \\    cn1_lo[i] = c[8 + i];
    \\    cn1_hi[i] = c[12 + i];
    \\  }
    \\}
    \\
;

const H4L_FAST_HEADER =
    \\constant float HINT4_LUT_G16_F32[256] = {
    \\  -36.0f, -27.0f, -21.0f, -16.0f, -12.0f,  -9.0f,  -5.0f,  -2.0f,   2.0f,   5.0f,   9.0f,  12.0f,  16.0f,  21.0f,  27.0f,  36.0f,
    \\  -42.0f, -32.0f, -25.0f, -19.0f, -14.0f, -10.0f,  -6.0f,  -2.0f,   2.0f,   6.0f,  10.0f,  14.0f,  19.0f,  25.0f,  32.0f,  42.0f,
    \\  -48.0f, -36.0f, -28.0f, -22.0f, -16.0f, -11.0f,  -7.0f,  -2.0f,   2.0f,   7.0f,  11.0f,  16.0f,  22.0f,  28.0f,  36.0f,  48.0f,
    \\  -54.0f, -41.0f, -32.0f, -25.0f, -19.0f, -13.0f,  -8.0f,  -3.0f,   3.0f,   8.0f,  13.0f,  19.0f,  25.0f,  32.0f,  41.0f,  54.0f,
    \\  -60.0f, -45.0f, -35.0f, -28.0f, -21.0f, -14.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  14.0f,  21.0f,  28.0f,  35.0f,  45.0f,  60.0f,
    \\  -66.0f, -50.0f, -39.0f, -30.0f, -23.0f, -16.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  16.0f,  23.0f,  30.0f,  39.0f,  50.0f,  66.0f,
    \\  -72.0f, -55.0f, -43.0f, -33.0f, -25.0f, -17.0f, -10.0f,  -3.0f,   3.0f,  10.0f,  17.0f,  25.0f,  33.0f,  43.0f,  55.0f,  72.0f,
    \\  -78.0f, -59.0f, -46.0f, -36.0f, -27.0f, -19.0f, -11.0f,  -4.0f,   4.0f,  11.0f,  19.0f,  27.0f,  36.0f,  46.0f,  59.0f,  78.0f,
    \\  -83.0f, -64.0f, -50.0f, -39.0f, -29.0f, -20.0f, -12.0f,  -4.0f,   4.0f,  12.0f,  20.0f,  29.0f,  39.0f,  50.0f,  64.0f,  83.0f,
    \\  -90.0f, -68.0f, -54.0f, -42.0f, -31.0f, -22.0f, -13.0f,  -4.0f,   4.0f,  13.0f,  22.0f,  31.0f,  42.0f,  54.0f,  68.0f,  90.0f,
    \\ -100.0f, -71.0f, -57.0f, -44.0f, -33.0f, -23.0f, -14.0f,  -5.0f,   5.0f,  14.0f,  23.0f,  33.0f,  44.0f,  57.0f,  71.0f, 100.0f,
    \\  -94.0f, -78.0f, -61.0f, -47.0f, -35.0f, -25.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  25.0f,  35.0f,  47.0f,  61.0f,  78.0f,  94.0f,
    \\ -110.0f, -76.0f, -64.0f, -50.0f, -37.0f, -26.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  26.0f,  37.0f,  50.0f,  64.0f,  76.0f, 110.0f,
    \\ -104.0f, -84.0f, -68.0f, -53.0f, -40.0f, -28.0f, -16.0f,  -5.0f,   5.0f,  16.0f,  28.0f,  40.0f,  53.0f,  68.0f,  84.0f, 104.0f,
    \\ -117.0f, -88.0f, -73.0f, -56.0f, -42.0f, -29.0f, -17.0f,  -6.0f,   6.0f,  17.0f,  29.0f,  42.0f,  56.0f,  73.0f,  88.0f, 117.0f,
    \\ -127.0f, -91.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,   6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  91.0f, 127.0f
    \\};
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_const_f32_dev(uint2 pw, uint m4, const device XT_T* xp) {
    \\  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
    \\  const uint w0 = pw.x;
    \\  const uint w1 = pw.y;
    \\  float d0, d1;
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
    \\       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    \\    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
    \\       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), float4(xf[0]))
    \\       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), float4(xf[1]));
    \\    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), float4(xf[2]))
    \\       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), float4(xf[3]));
    \\  }
    \\  return d0 + d1;
    \\}
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_const_f32_tg(uint2 pw, uint m4, const threadgroup XT_T* xp) {
    \\  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
    \\  const uint w0 = pw.x;
    \\  const uint w1 = pw.y;
    \\  float d0, d1;
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
    \\       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    \\    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
    \\       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
    \\  } else {
    \\    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    \\    d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), float4(xf[0]))
    \\       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), float4(xf[1]));
    \\    d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), float4(xf[2]))
    \\       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), float4(xf[3]));
    \\  }
    \\  return d0 + d1;
    \\}
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_i8_dev(uint4 wq, const device XT_T* xp) {
    \\  const float4 w0 = float4(as_type<char4>(wq.x));
    \\  const float4 w1 = float4(as_type<char4>(wq.y));
    \\  const float4 w2 = float4(as_type<char4>(wq.z));
    \\  const float4 w3 = float4(as_type<char4>(wq.w));
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    return (metal::dot(w0, float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
    \\          + metal::dot(w1, float4(as_type<metal::vec<XT_T, 4>>(u0.zw))))
    \\         + (metal::dot(w2, float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
    \\          + metal::dot(w3, float4(as_type<metal::vec<XT_T, 4>>(u1.zw))));
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    return (metal::dot(w0, float4(xf[0])) + metal::dot(w1, float4(xf[1])))
    \\         + (metal::dot(w2, float4(xf[2])) + metal::dot(w3, float4(xf[3])));
    \\  }
    \\}
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_i8_tg(uint4 wq, const threadgroup XT_T* xp) {
    \\  const float4 w0 = float4(as_type<char4>(wq.x));
    \\  const float4 w1 = float4(as_type<char4>(wq.y));
    \\  const float4 w2 = float4(as_type<char4>(wq.z));
    \\  const float4 w3 = float4(as_type<char4>(wq.w));
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    return (metal::dot(w0, float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
    \\          + metal::dot(w1, float4(as_type<metal::vec<XT_T, 4>>(u0.zw))))
    \\         + (metal::dot(w2, float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
    \\          + metal::dot(w3, float4(as_type<metal::vec<XT_T, 4>>(u1.zw))));
    \\  } else {
    \\    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    \\    return (metal::dot(w0, float4(xf[0])) + metal::dot(w1, float4(xf[1])))
    \\         + (metal::dot(w2, float4(xf[2])) + metal::dot(w3, float4(xf[3])));
    \\  }
    \\}
    \\
    \\template <typename XT_T>
    \\inline void h4_load_x16_dev(const device XT_T* xp, thread float4& x0, thread float4& x1, thread float4& x2, thread float4& x3) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    x0 = float4(xf[0]);
    \\    x1 = float4(xf[1]);
    \\    x2 = float4(xf[2]);
    \\    x3 = float4(xf[3]);
    \\  }
    \\}
    \\
    \\template <typename XT_T>
    \\inline void h4_load_x16_tg(const threadgroup XT_T* xp, thread float4& x0, thread float4& x1, thread float4& x2, thread float4& x3) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\  } else {
    \\    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    \\    x0 = float4(xf[0]);
    \\    x1 = float4(xf[1]);
    \\    x2 = float4(xf[2]);
    \\    x3 = float4(xf[3]);
    \\  }
    \\}
    \\
    \\inline float h4_dot16_const_f32_regs(uint2 pw, uint m4, float4 x0, float4 x1, float4 x2, float4 x3) {
    \\  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
    \\  const uint w0 = pw.x;
    \\  const uint w1 = pw.y;
    \\  const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
    \\                 + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    \\  const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
    \\                 + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
    \\  return d0 + d1;
    \\}
    \\
    \\inline void h4_decode16_const_f32(uint2 pw, uint m4, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
    \\  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
    \\  const uint u0 = pw.x;
    \\  const uint u1 = pw.y;
    \\  w0 = float4(row[u0 & 0xFu], row[(u0 >> 4) & 0xFu], row[(u0 >> 8) & 0xFu], row[(u0 >> 12) & 0xFu]);
    \\  w1 = float4(row[(u0 >> 16) & 0xFu], row[(u0 >> 20) & 0xFu], row[(u0 >> 24) & 0xFu], row[u0 >> 28]);
    \\  w2 = float4(row[u1 & 0xFu], row[(u1 >> 4) & 0xFu], row[(u1 >> 8) & 0xFu], row[(u1 >> 12) & 0xFu]);
    \\  w3 = float4(row[(u1 >> 16) & 0xFu], row[(u1 >> 20) & 0xFu], row[(u1 >> 24) & 0xFu], row[u1 >> 28]);
    \\}
    \\
    \\inline float h4_dot16_wregs_f32(float4 w0, float4 w1, float4 w2, float4 w3, float4 x0, float4 x1, float4 x2, float4 x3) {
    \\  const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1);
    \\  const float d1 = metal::dot(w2, x2) + metal::dot(w3, x3);
    \\  return d0 + d1;
    \\}
    \\
    \\template <typename XT_T>
    \\inline void h4_load_x8_dev(const device XT_T* xp, thread float4& x0, thread float4& x1) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const uint4 u0 = *(const device uint4*)xp;
    \\    x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    x0 = float4(xf[0]);
    \\    x1 = float4(xf[1]);
    \\  }
    \\}
    \\
    \\inline void h4_decode8_const_f32(uint w_u32, uint m4, thread float4& w0, thread float4& w1) {
    \\  constant float* row = HINT4_LUT_G16_F32 + (m4 << 4);
    \\  w0 = float4(row[w_u32 & 0xFu], row[(w_u32 >> 4) & 0xFu], row[(w_u32 >> 8) & 0xFu], row[(w_u32 >> 12) & 0xFu]);
    \\  w1 = float4(row[(w_u32 >> 16) & 0xFu], row[(w_u32 >> 20) & 0xFu], row[(w_u32 >> 24) & 0xFu], row[w_u32 >> 28]);
    \\}
    \\
    \\inline float h4_dot8_wregs_f32(float4 w0, float4 w1, float4 x0, float4 x1) {
    \\  return metal::dot(w0, x0) + metal::dot(w1, x1);
    \\}
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_i8_lowreg_dev(uint4 wq, const device XT_T* xp) {
    \\  float d = 0.0f;
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    d = metal::dot(float4(as_type<char4>(wq.x)), float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
    \\      + metal::dot(float4(as_type<char4>(wq.y)), float4(as_type<metal::vec<XT_T, 4>>(u0.zw)));
    \\    const uint4 u1 = xu[1];
    \\    d += metal::dot(float4(as_type<char4>(wq.z)), float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
    \\       + metal::dot(float4(as_type<char4>(wq.w)), float4(as_type<metal::vec<XT_T, 4>>(u1.zw)));
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    d = metal::dot(float4(as_type<char4>(wq.x)), float4(xf[0]))
    \\      + metal::dot(float4(as_type<char4>(wq.y)), float4(xf[1]));
    \\    d += metal::dot(float4(as_type<char4>(wq.z)), float4(xf[2]))
    \\       + metal::dot(float4(as_type<char4>(wq.w)), float4(xf[3]));
    \\  }
    \\  return d;
    \\}
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_i8_lowreg_tg(uint4 wq, const threadgroup XT_T* xp) {
    \\  float d = 0.0f;
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    d = metal::dot(float4(as_type<char4>(wq.x)), float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
    \\      + metal::dot(float4(as_type<char4>(wq.y)), float4(as_type<metal::vec<XT_T, 4>>(u0.zw)));
    \\    const uint4 u1 = xu[1];
    \\    d += metal::dot(float4(as_type<char4>(wq.z)), float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
    \\       + metal::dot(float4(as_type<char4>(wq.w)), float4(as_type<metal::vec<XT_T, 4>>(u1.zw)));
    \\  } else {
    \\    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    \\    d = metal::dot(float4(as_type<char4>(wq.x)), float4(xf[0]))
    \\      + metal::dot(float4(as_type<char4>(wq.y)), float4(xf[1]));
    \\    d += metal::dot(float4(as_type<char4>(wq.z)), float4(xf[2]))
    \\       + metal::dot(float4(as_type<char4>(wq.w)), float4(xf[3]));
    \\  }
    \\  return d;
    \\}
    \\
    \\template <typename XT_T>
    \\inline void h4_dot16_i8_2row_lowreg_dev(uint4 wq0, uint4 wq1, const device XT_T* xp, thread float& d0, thread float& d1) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    \\    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    \\    const uint4 u1 = xu[1];
    \\    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    \\    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    const float4 x0 = float4(xf[0]);
    \\    const float4 x1 = float4(xf[1]);
    \\    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    \\    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    \\    const float4 x2 = float4(xf[2]);
    \\    const float4 x3 = float4(xf[3]);
    \\    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    \\    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
    \\  }
    \\}
    \\
    \\template <typename XT_T>
    \\inline void h4_dot16_i8_2row_lowreg_tg(uint4 wq0, uint4 wq1, const threadgroup XT_T* xp, thread float& d0, thread float& d1) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const threadgroup uint4* xu = (const threadgroup uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    \\    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    \\    const uint4 u1 = xu[1];
    \\    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    \\    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
    \\  } else {
    \\    const threadgroup metal::vec<XT_T, 4>* xf = (const threadgroup metal::vec<XT_T, 4>*)xp;
    \\    const float4 x0 = float4(xf[0]);
    \\    const float4 x1 = float4(xf[1]);
    \\    d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
    \\    d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
    \\    const float4 x2 = float4(xf[2]);
    \\    const float4 x3 = float4(xf[3]);
    \\    d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
    \\    d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
    \\  }
    \\}
    \\
    \\inline half h4_lut_sym32_f16(uint nib, uint pos_lo, uint pos_hi) {
    \\  const bool is_pos = (nib & 8u) != 0u;
    \\  const uint idx = is_pos ? nib : ~nib;
    \\  const uint w = ((idx & 4u) != 0u) ? pos_hi : pos_lo;
    \\  const half mag = half((w >> ((idx & 3u) << 3)) & 0xFFu);
    \\  return is_pos ? mag : -mag;
    \\}
    \\
    \\inline half4 h4_decode4_sym32_h4(uint w16, uint pos_lo, uint pos_hi) {
    \\  return half4(
    \\      h4_lut_sym32_f16(w16 & 0xFu, pos_lo, pos_hi),
    \\      h4_lut_sym32_f16((w16 >> 4) & 0xFu, pos_lo, pos_hi),
    \\      h4_lut_sym32_f16((w16 >> 8) & 0xFu, pos_lo, pos_hi),
    \\      h4_lut_sym32_f16((w16 >> 12) & 0xFu, pos_lo, pos_hi));
    \\}
    \\
    \\inline void h4_decode16_sym32_h4(
    \\    uint2 pw, uint pos_lo, uint pos_hi,
    \\    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3) {
    \\  const uint a = pw.x;
    \\  const uint b = pw.y;
    \\  w0 = h4_decode4_sym32_h4(a, pos_lo, pos_hi);
    \\  w1 = h4_decode4_sym32_h4(a >> 16, pos_lo, pos_hi);
    \\  w2 = h4_decode4_sym32_h4(b, pos_lo, pos_hi);
    \\  w3 = h4_decode4_sym32_h4(b >> 16, pos_lo, pos_hi);
    \\}
    \\
    \\template <typename XT_T>
    \\inline float h4_dot16_h4_dev(half4 w0, half4 w1, half4 w2, half4 w3, const device XT_T* xp) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    return (metal::dot(float4(w0), float4(as_type<metal::vec<XT_T, 4>>(u0.xy)))
    \\          + metal::dot(float4(w1), float4(as_type<metal::vec<XT_T, 4>>(u0.zw))))
    \\         + (metal::dot(float4(w2), float4(as_type<metal::vec<XT_T, 4>>(u1.xy)))
    \\          + metal::dot(float4(w3), float4(as_type<metal::vec<XT_T, 4>>(u1.zw))));
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    return (metal::dot(float4(w0), float4(xf[0])) + metal::dot(float4(w1), float4(xf[1])))
    \\         + (metal::dot(float4(w2), float4(xf[2])) + metal::dot(float4(w3), float4(xf[3])));
    \\  }
    \\}
    \\
    \\template <typename XT_T>
    \\inline void h4_dot16_h4_2row_dev(
    \\    half4 w00, half4 w01, half4 w02, half4 w03,
    \\    half4 w10, half4 w11, half4 w12, half4 w13,
    \\    const device XT_T* xp, thread float& d0, thread float& d1) {
    \\  if constexpr (sizeof(XT_T) == 2) {
    \\    const device uint4* xu = (const device uint4*)xp;
    \\    const uint4 u0 = xu[0];
    \\    const uint4 u1 = xu[1];
    \\    const float4 x0 = float4(as_type<metal::vec<XT_T, 4>>(u0.xy));
    \\    const float4 x1 = float4(as_type<metal::vec<XT_T, 4>>(u0.zw));
    \\    d0 = metal::dot(float4(w00), x0) + metal::dot(float4(w01), x1);
    \\    d1 = metal::dot(float4(w10), x0) + metal::dot(float4(w11), x1);
    \\    const float4 x2 = float4(as_type<metal::vec<XT_T, 4>>(u1.xy));
    \\    const float4 x3 = float4(as_type<metal::vec<XT_T, 4>>(u1.zw));
    \\    d0 += metal::dot(float4(w02), x2) + metal::dot(float4(w03), x3);
    \\    d1 += metal::dot(float4(w12), x2) + metal::dot(float4(w13), x3);
    \\  } else {
    \\    const device metal::vec<XT_T, 4>* xf = (const device metal::vec<XT_T, 4>*)xp;
    \\    const float4 x0 = float4(xf[0]);
    \\    const float4 x1 = float4(xf[1]);
    \\    const float4 x2 = float4(xf[2]);
    \\    const float4 x3 = float4(xf[3]);
    \\    d0 = (metal::dot(float4(w00), x0) + metal::dot(float4(w01), x1))
    \\       + (metal::dot(float4(w02), x2) + metal::dot(float4(w03), x3));
    \\    d1 = (metal::dot(float4(w10), x0) + metal::dot(float4(w11), x1))
    \\       + (metal::dot(float4(w12), x2) + metal::dot(float4(w13), x3));
    \\  }
    \\}
    \\
;

const H4L_PAIR_LUT_HEADER =
    \\constant ushort HINT4_LUT_G16_PAIR[4096] __attribute__((aligned(16))) = {
    \\  0xDCDCu, 0xDCE5u, 0xDCEBu, 0xDCF0u, 0xDCF4u, 0xDCF7u, 0xDCFBu, 0xDCFEu, 0xDC02u, 0xDC05u, 0xDC09u, 0xDC0Cu, 0xDC10u, 0xDC15u, 0xDC1Bu, 0xDC24u,
    \\  0xE5DCu, 0xE5E5u, 0xE5EBu, 0xE5F0u, 0xE5F4u, 0xE5F7u, 0xE5FBu, 0xE5FEu, 0xE502u, 0xE505u, 0xE509u, 0xE50Cu, 0xE510u, 0xE515u, 0xE51Bu, 0xE524u,
    \\  0xEBDCu, 0xEBE5u, 0xEBEBu, 0xEBF0u, 0xEBF4u, 0xEBF7u, 0xEBFBu, 0xEBFEu, 0xEB02u, 0xEB05u, 0xEB09u, 0xEB0Cu, 0xEB10u, 0xEB15u, 0xEB1Bu, 0xEB24u,
    \\  0xF0DCu, 0xF0E5u, 0xF0EBu, 0xF0F0u, 0xF0F4u, 0xF0F7u, 0xF0FBu, 0xF0FEu, 0xF002u, 0xF005u, 0xF009u, 0xF00Cu, 0xF010u, 0xF015u, 0xF01Bu, 0xF024u,
    \\  0xF4DCu, 0xF4E5u, 0xF4EBu, 0xF4F0u, 0xF4F4u, 0xF4F7u, 0xF4FBu, 0xF4FEu, 0xF402u, 0xF405u, 0xF409u, 0xF40Cu, 0xF410u, 0xF415u, 0xF41Bu, 0xF424u,
    \\  0xF7DCu, 0xF7E5u, 0xF7EBu, 0xF7F0u, 0xF7F4u, 0xF7F7u, 0xF7FBu, 0xF7FEu, 0xF702u, 0xF705u, 0xF709u, 0xF70Cu, 0xF710u, 0xF715u, 0xF71Bu, 0xF724u,
    \\  0xFBDCu, 0xFBE5u, 0xFBEBu, 0xFBF0u, 0xFBF4u, 0xFBF7u, 0xFBFBu, 0xFBFEu, 0xFB02u, 0xFB05u, 0xFB09u, 0xFB0Cu, 0xFB10u, 0xFB15u, 0xFB1Bu, 0xFB24u,
    \\  0xFEDCu, 0xFEE5u, 0xFEEBu, 0xFEF0u, 0xFEF4u, 0xFEF7u, 0xFEFBu, 0xFEFEu, 0xFE02u, 0xFE05u, 0xFE09u, 0xFE0Cu, 0xFE10u, 0xFE15u, 0xFE1Bu, 0xFE24u,
    \\  0x02DCu, 0x02E5u, 0x02EBu, 0x02F0u, 0x02F4u, 0x02F7u, 0x02FBu, 0x02FEu, 0x0202u, 0x0205u, 0x0209u, 0x020Cu, 0x0210u, 0x0215u, 0x021Bu, 0x0224u,
    \\  0x05DCu, 0x05E5u, 0x05EBu, 0x05F0u, 0x05F4u, 0x05F7u, 0x05FBu, 0x05FEu, 0x0502u, 0x0505u, 0x0509u, 0x050Cu, 0x0510u, 0x0515u, 0x051Bu, 0x0524u,
    \\  0x09DCu, 0x09E5u, 0x09EBu, 0x09F0u, 0x09F4u, 0x09F7u, 0x09FBu, 0x09FEu, 0x0902u, 0x0905u, 0x0909u, 0x090Cu, 0x0910u, 0x0915u, 0x091Bu, 0x0924u,
    \\  0x0CDCu, 0x0CE5u, 0x0CEBu, 0x0CF0u, 0x0CF4u, 0x0CF7u, 0x0CFBu, 0x0CFEu, 0x0C02u, 0x0C05u, 0x0C09u, 0x0C0Cu, 0x0C10u, 0x0C15u, 0x0C1Bu, 0x0C24u,
    \\  0x10DCu, 0x10E5u, 0x10EBu, 0x10F0u, 0x10F4u, 0x10F7u, 0x10FBu, 0x10FEu, 0x1002u, 0x1005u, 0x1009u, 0x100Cu, 0x1010u, 0x1015u, 0x101Bu, 0x1024u,
    \\  0x15DCu, 0x15E5u, 0x15EBu, 0x15F0u, 0x15F4u, 0x15F7u, 0x15FBu, 0x15FEu, 0x1502u, 0x1505u, 0x1509u, 0x150Cu, 0x1510u, 0x1515u, 0x151Bu, 0x1524u,
    \\  0x1BDCu, 0x1BE5u, 0x1BEBu, 0x1BF0u, 0x1BF4u, 0x1BF7u, 0x1BFBu, 0x1BFEu, 0x1B02u, 0x1B05u, 0x1B09u, 0x1B0Cu, 0x1B10u, 0x1B15u, 0x1B1Bu, 0x1B24u,
    \\  0x24DCu, 0x24E5u, 0x24EBu, 0x24F0u, 0x24F4u, 0x24F7u, 0x24FBu, 0x24FEu, 0x2402u, 0x2405u, 0x2409u, 0x240Cu, 0x2410u, 0x2415u, 0x241Bu, 0x2424u,
    \\  0xD6D6u, 0xD6E0u, 0xD6E7u, 0xD6EDu, 0xD6F2u, 0xD6F6u, 0xD6FAu, 0xD6FEu, 0xD602u, 0xD606u, 0xD60Au, 0xD60Eu, 0xD613u, 0xD619u, 0xD620u, 0xD62Au,
    \\  0xE0D6u, 0xE0E0u, 0xE0E7u, 0xE0EDu, 0xE0F2u, 0xE0F6u, 0xE0FAu, 0xE0FEu, 0xE002u, 0xE006u, 0xE00Au, 0xE00Eu, 0xE013u, 0xE019u, 0xE020u, 0xE02Au,
    \\  0xE7D6u, 0xE7E0u, 0xE7E7u, 0xE7EDu, 0xE7F2u, 0xE7F6u, 0xE7FAu, 0xE7FEu, 0xE702u, 0xE706u, 0xE70Au, 0xE70Eu, 0xE713u, 0xE719u, 0xE720u, 0xE72Au,
    \\  0xEDD6u, 0xEDE0u, 0xEDE7u, 0xEDEDu, 0xEDF2u, 0xEDF6u, 0xEDFAu, 0xEDFEu, 0xED02u, 0xED06u, 0xED0Au, 0xED0Eu, 0xED13u, 0xED19u, 0xED20u, 0xED2Au,
    \\  0xF2D6u, 0xF2E0u, 0xF2E7u, 0xF2EDu, 0xF2F2u, 0xF2F6u, 0xF2FAu, 0xF2FEu, 0xF202u, 0xF206u, 0xF20Au, 0xF20Eu, 0xF213u, 0xF219u, 0xF220u, 0xF22Au,
    \\  0xF6D6u, 0xF6E0u, 0xF6E7u, 0xF6EDu, 0xF6F2u, 0xF6F6u, 0xF6FAu, 0xF6FEu, 0xF602u, 0xF606u, 0xF60Au, 0xF60Eu, 0xF613u, 0xF619u, 0xF620u, 0xF62Au,
    \\  0xFAD6u, 0xFAE0u, 0xFAE7u, 0xFAEDu, 0xFAF2u, 0xFAF6u, 0xFAFAu, 0xFAFEu, 0xFA02u, 0xFA06u, 0xFA0Au, 0xFA0Eu, 0xFA13u, 0xFA19u, 0xFA20u, 0xFA2Au,
    \\  0xFED6u, 0xFEE0u, 0xFEE7u, 0xFEEDu, 0xFEF2u, 0xFEF6u, 0xFEFAu, 0xFEFEu, 0xFE02u, 0xFE06u, 0xFE0Au, 0xFE0Eu, 0xFE13u, 0xFE19u, 0xFE20u, 0xFE2Au,
    \\  0x02D6u, 0x02E0u, 0x02E7u, 0x02EDu, 0x02F2u, 0x02F6u, 0x02FAu, 0x02FEu, 0x0202u, 0x0206u, 0x020Au, 0x020Eu, 0x0213u, 0x0219u, 0x0220u, 0x022Au,
    \\  0x06D6u, 0x06E0u, 0x06E7u, 0x06EDu, 0x06F2u, 0x06F6u, 0x06FAu, 0x06FEu, 0x0602u, 0x0606u, 0x060Au, 0x060Eu, 0x0613u, 0x0619u, 0x0620u, 0x062Au,
    \\  0x0AD6u, 0x0AE0u, 0x0AE7u, 0x0AEDu, 0x0AF2u, 0x0AF6u, 0x0AFAu, 0x0AFEu, 0x0A02u, 0x0A06u, 0x0A0Au, 0x0A0Eu, 0x0A13u, 0x0A19u, 0x0A20u, 0x0A2Au,
    \\  0x0ED6u, 0x0EE0u, 0x0EE7u, 0x0EEDu, 0x0EF2u, 0x0EF6u, 0x0EFAu, 0x0EFEu, 0x0E02u, 0x0E06u, 0x0E0Au, 0x0E0Eu, 0x0E13u, 0x0E19u, 0x0E20u, 0x0E2Au,
    \\  0x13D6u, 0x13E0u, 0x13E7u, 0x13EDu, 0x13F2u, 0x13F6u, 0x13FAu, 0x13FEu, 0x1302u, 0x1306u, 0x130Au, 0x130Eu, 0x1313u, 0x1319u, 0x1320u, 0x132Au,
    \\  0x19D6u, 0x19E0u, 0x19E7u, 0x19EDu, 0x19F2u, 0x19F6u, 0x19FAu, 0x19FEu, 0x1902u, 0x1906u, 0x190Au, 0x190Eu, 0x1913u, 0x1919u, 0x1920u, 0x192Au,
    \\  0x20D6u, 0x20E0u, 0x20E7u, 0x20EDu, 0x20F2u, 0x20F6u, 0x20FAu, 0x20FEu, 0x2002u, 0x2006u, 0x200Au, 0x200Eu, 0x2013u, 0x2019u, 0x2020u, 0x202Au,
    \\  0x2AD6u, 0x2AE0u, 0x2AE7u, 0x2AEDu, 0x2AF2u, 0x2AF6u, 0x2AFAu, 0x2AFEu, 0x2A02u, 0x2A06u, 0x2A0Au, 0x2A0Eu, 0x2A13u, 0x2A19u, 0x2A20u, 0x2A2Au,
    \\  0xD0D0u, 0xD0DCu, 0xD0E4u, 0xD0EAu, 0xD0F0u, 0xD0F5u, 0xD0F9u, 0xD0FEu, 0xD002u, 0xD007u, 0xD00Bu, 0xD010u, 0xD016u, 0xD01Cu, 0xD024u, 0xD030u,
    \\  0xDCD0u, 0xDCDCu, 0xDCE4u, 0xDCEAu, 0xDCF0u, 0xDCF5u, 0xDCF9u, 0xDCFEu, 0xDC02u, 0xDC07u, 0xDC0Bu, 0xDC10u, 0xDC16u, 0xDC1Cu, 0xDC24u, 0xDC30u,
    \\  0xE4D0u, 0xE4DCu, 0xE4E4u, 0xE4EAu, 0xE4F0u, 0xE4F5u, 0xE4F9u, 0xE4FEu, 0xE402u, 0xE407u, 0xE40Bu, 0xE410u, 0xE416u, 0xE41Cu, 0xE424u, 0xE430u,
    \\  0xEAD0u, 0xEADCu, 0xEAE4u, 0xEAEAu, 0xEAF0u, 0xEAF5u, 0xEAF9u, 0xEAFEu, 0xEA02u, 0xEA07u, 0xEA0Bu, 0xEA10u, 0xEA16u, 0xEA1Cu, 0xEA24u, 0xEA30u,
    \\  0xF0D0u, 0xF0DCu, 0xF0E4u, 0xF0EAu, 0xF0F0u, 0xF0F5u, 0xF0F9u, 0xF0FEu, 0xF002u, 0xF007u, 0xF00Bu, 0xF010u, 0xF016u, 0xF01Cu, 0xF024u, 0xF030u,
    \\  0xF5D0u, 0xF5DCu, 0xF5E4u, 0xF5EAu, 0xF5F0u, 0xF5F5u, 0xF5F9u, 0xF5FEu, 0xF502u, 0xF507u, 0xF50Bu, 0xF510u, 0xF516u, 0xF51Cu, 0xF524u, 0xF530u,
    \\  0xF9D0u, 0xF9DCu, 0xF9E4u, 0xF9EAu, 0xF9F0u, 0xF9F5u, 0xF9F9u, 0xF9FEu, 0xF902u, 0xF907u, 0xF90Bu, 0xF910u, 0xF916u, 0xF91Cu, 0xF924u, 0xF930u,
    \\  0xFED0u, 0xFEDCu, 0xFEE4u, 0xFEEAu, 0xFEF0u, 0xFEF5u, 0xFEF9u, 0xFEFEu, 0xFE02u, 0xFE07u, 0xFE0Bu, 0xFE10u, 0xFE16u, 0xFE1Cu, 0xFE24u, 0xFE30u,
    \\  0x02D0u, 0x02DCu, 0x02E4u, 0x02EAu, 0x02F0u, 0x02F5u, 0x02F9u, 0x02FEu, 0x0202u, 0x0207u, 0x020Bu, 0x0210u, 0x0216u, 0x021Cu, 0x0224u, 0x0230u,
    \\  0x07D0u, 0x07DCu, 0x07E4u, 0x07EAu, 0x07F0u, 0x07F5u, 0x07F9u, 0x07FEu, 0x0702u, 0x0707u, 0x070Bu, 0x0710u, 0x0716u, 0x071Cu, 0x0724u, 0x0730u,
    \\  0x0BD0u, 0x0BDCu, 0x0BE4u, 0x0BEAu, 0x0BF0u, 0x0BF5u, 0x0BF9u, 0x0BFEu, 0x0B02u, 0x0B07u, 0x0B0Bu, 0x0B10u, 0x0B16u, 0x0B1Cu, 0x0B24u, 0x0B30u,
    \\  0x10D0u, 0x10DCu, 0x10E4u, 0x10EAu, 0x10F0u, 0x10F5u, 0x10F9u, 0x10FEu, 0x1002u, 0x1007u, 0x100Bu, 0x1010u, 0x1016u, 0x101Cu, 0x1024u, 0x1030u,
    \\  0x16D0u, 0x16DCu, 0x16E4u, 0x16EAu, 0x16F0u, 0x16F5u, 0x16F9u, 0x16FEu, 0x1602u, 0x1607u, 0x160Bu, 0x1610u, 0x1616u, 0x161Cu, 0x1624u, 0x1630u,
    \\  0x1CD0u, 0x1CDCu, 0x1CE4u, 0x1CEAu, 0x1CF0u, 0x1CF5u, 0x1CF9u, 0x1CFEu, 0x1C02u, 0x1C07u, 0x1C0Bu, 0x1C10u, 0x1C16u, 0x1C1Cu, 0x1C24u, 0x1C30u,
    \\  0x24D0u, 0x24DCu, 0x24E4u, 0x24EAu, 0x24F0u, 0x24F5u, 0x24F9u, 0x24FEu, 0x2402u, 0x2407u, 0x240Bu, 0x2410u, 0x2416u, 0x241Cu, 0x2424u, 0x2430u,
    \\  0x30D0u, 0x30DCu, 0x30E4u, 0x30EAu, 0x30F0u, 0x30F5u, 0x30F9u, 0x30FEu, 0x3002u, 0x3007u, 0x300Bu, 0x3010u, 0x3016u, 0x301Cu, 0x3024u, 0x3030u,
    \\  0xCACAu, 0xCAD7u, 0xCAE0u, 0xCAE7u, 0xCAEDu, 0xCAF3u, 0xCAF8u, 0xCAFDu, 0xCA03u, 0xCA08u, 0xCA0Du, 0xCA13u, 0xCA19u, 0xCA20u, 0xCA29u, 0xCA36u,
    \\  0xD7CAu, 0xD7D7u, 0xD7E0u, 0xD7E7u, 0xD7EDu, 0xD7F3u, 0xD7F8u, 0xD7FDu, 0xD703u, 0xD708u, 0xD70Du, 0xD713u, 0xD719u, 0xD720u, 0xD729u, 0xD736u,
    \\  0xE0CAu, 0xE0D7u, 0xE0E0u, 0xE0E7u, 0xE0EDu, 0xE0F3u, 0xE0F8u, 0xE0FDu, 0xE003u, 0xE008u, 0xE00Du, 0xE013u, 0xE019u, 0xE020u, 0xE029u, 0xE036u,
    \\  0xE7CAu, 0xE7D7u, 0xE7E0u, 0xE7E7u, 0xE7EDu, 0xE7F3u, 0xE7F8u, 0xE7FDu, 0xE703u, 0xE708u, 0xE70Du, 0xE713u, 0xE719u, 0xE720u, 0xE729u, 0xE736u,
    \\  0xEDCAu, 0xEDD7u, 0xEDE0u, 0xEDE7u, 0xEDEDu, 0xEDF3u, 0xEDF8u, 0xEDFDu, 0xED03u, 0xED08u, 0xED0Du, 0xED13u, 0xED19u, 0xED20u, 0xED29u, 0xED36u,
    \\  0xF3CAu, 0xF3D7u, 0xF3E0u, 0xF3E7u, 0xF3EDu, 0xF3F3u, 0xF3F8u, 0xF3FDu, 0xF303u, 0xF308u, 0xF30Du, 0xF313u, 0xF319u, 0xF320u, 0xF329u, 0xF336u,
    \\  0xF8CAu, 0xF8D7u, 0xF8E0u, 0xF8E7u, 0xF8EDu, 0xF8F3u, 0xF8F8u, 0xF8FDu, 0xF803u, 0xF808u, 0xF80Du, 0xF813u, 0xF819u, 0xF820u, 0xF829u, 0xF836u,
    \\  0xFDCAu, 0xFDD7u, 0xFDE0u, 0xFDE7u, 0xFDEDu, 0xFDF3u, 0xFDF8u, 0xFDFDu, 0xFD03u, 0xFD08u, 0xFD0Du, 0xFD13u, 0xFD19u, 0xFD20u, 0xFD29u, 0xFD36u,
    \\  0x03CAu, 0x03D7u, 0x03E0u, 0x03E7u, 0x03EDu, 0x03F3u, 0x03F8u, 0x03FDu, 0x0303u, 0x0308u, 0x030Du, 0x0313u, 0x0319u, 0x0320u, 0x0329u, 0x0336u,
    \\  0x08CAu, 0x08D7u, 0x08E0u, 0x08E7u, 0x08EDu, 0x08F3u, 0x08F8u, 0x08FDu, 0x0803u, 0x0808u, 0x080Du, 0x0813u, 0x0819u, 0x0820u, 0x0829u, 0x0836u,
    \\  0x0DCAu, 0x0DD7u, 0x0DE0u, 0x0DE7u, 0x0DEDu, 0x0DF3u, 0x0DF8u, 0x0DFDu, 0x0D03u, 0x0D08u, 0x0D0Du, 0x0D13u, 0x0D19u, 0x0D20u, 0x0D29u, 0x0D36u,
    \\  0x13CAu, 0x13D7u, 0x13E0u, 0x13E7u, 0x13EDu, 0x13F3u, 0x13F8u, 0x13FDu, 0x1303u, 0x1308u, 0x130Du, 0x1313u, 0x1319u, 0x1320u, 0x1329u, 0x1336u,
    \\  0x19CAu, 0x19D7u, 0x19E0u, 0x19E7u, 0x19EDu, 0x19F3u, 0x19F8u, 0x19FDu, 0x1903u, 0x1908u, 0x190Du, 0x1913u, 0x1919u, 0x1920u, 0x1929u, 0x1936u,
    \\  0x20CAu, 0x20D7u, 0x20E0u, 0x20E7u, 0x20EDu, 0x20F3u, 0x20F8u, 0x20FDu, 0x2003u, 0x2008u, 0x200Du, 0x2013u, 0x2019u, 0x2020u, 0x2029u, 0x2036u,
    \\  0x29CAu, 0x29D7u, 0x29E0u, 0x29E7u, 0x29EDu, 0x29F3u, 0x29F8u, 0x29FDu, 0x2903u, 0x2908u, 0x290Du, 0x2913u, 0x2919u, 0x2920u, 0x2929u, 0x2936u,
    \\  0x36CAu, 0x36D7u, 0x36E0u, 0x36E7u, 0x36EDu, 0x36F3u, 0x36F8u, 0x36FDu, 0x3603u, 0x3608u, 0x360Du, 0x3613u, 0x3619u, 0x3620u, 0x3629u, 0x3636u,
    \\  0xC4C4u, 0xC4D3u, 0xC4DDu, 0xC4E4u, 0xC4EBu, 0xC4F2u, 0xC4F7u, 0xC4FDu, 0xC403u, 0xC409u, 0xC40Eu, 0xC415u, 0xC41Cu, 0xC423u, 0xC42Du, 0xC43Cu,
    \\  0xD3C4u, 0xD3D3u, 0xD3DDu, 0xD3E4u, 0xD3EBu, 0xD3F2u, 0xD3F7u, 0xD3FDu, 0xD303u, 0xD309u, 0xD30Eu, 0xD315u, 0xD31Cu, 0xD323u, 0xD32Du, 0xD33Cu,
    \\  0xDDC4u, 0xDDD3u, 0xDDDDu, 0xDDE4u, 0xDDEBu, 0xDDF2u, 0xDDF7u, 0xDDFDu, 0xDD03u, 0xDD09u, 0xDD0Eu, 0xDD15u, 0xDD1Cu, 0xDD23u, 0xDD2Du, 0xDD3Cu,
    \\  0xE4C4u, 0xE4D3u, 0xE4DDu, 0xE4E4u, 0xE4EBu, 0xE4F2u, 0xE4F7u, 0xE4FDu, 0xE403u, 0xE409u, 0xE40Eu, 0xE415u, 0xE41Cu, 0xE423u, 0xE42Du, 0xE43Cu,
    \\  0xEBC4u, 0xEBD3u, 0xEBDDu, 0xEBE4u, 0xEBEBu, 0xEBF2u, 0xEBF7u, 0xEBFDu, 0xEB03u, 0xEB09u, 0xEB0Eu, 0xEB15u, 0xEB1Cu, 0xEB23u, 0xEB2Du, 0xEB3Cu,
    \\  0xF2C4u, 0xF2D3u, 0xF2DDu, 0xF2E4u, 0xF2EBu, 0xF2F2u, 0xF2F7u, 0xF2FDu, 0xF203u, 0xF209u, 0xF20Eu, 0xF215u, 0xF21Cu, 0xF223u, 0xF22Du, 0xF23Cu,
    \\  0xF7C4u, 0xF7D3u, 0xF7DDu, 0xF7E4u, 0xF7EBu, 0xF7F2u, 0xF7F7u, 0xF7FDu, 0xF703u, 0xF709u, 0xF70Eu, 0xF715u, 0xF71Cu, 0xF723u, 0xF72Du, 0xF73Cu,
    \\  0xFDC4u, 0xFDD3u, 0xFDDDu, 0xFDE4u, 0xFDEBu, 0xFDF2u, 0xFDF7u, 0xFDFDu, 0xFD03u, 0xFD09u, 0xFD0Eu, 0xFD15u, 0xFD1Cu, 0xFD23u, 0xFD2Du, 0xFD3Cu,
    \\  0x03C4u, 0x03D3u, 0x03DDu, 0x03E4u, 0x03EBu, 0x03F2u, 0x03F7u, 0x03FDu, 0x0303u, 0x0309u, 0x030Eu, 0x0315u, 0x031Cu, 0x0323u, 0x032Du, 0x033Cu,
    \\  0x09C4u, 0x09D3u, 0x09DDu, 0x09E4u, 0x09EBu, 0x09F2u, 0x09F7u, 0x09FDu, 0x0903u, 0x0909u, 0x090Eu, 0x0915u, 0x091Cu, 0x0923u, 0x092Du, 0x093Cu,
    \\  0x0EC4u, 0x0ED3u, 0x0EDDu, 0x0EE4u, 0x0EEBu, 0x0EF2u, 0x0EF7u, 0x0EFDu, 0x0E03u, 0x0E09u, 0x0E0Eu, 0x0E15u, 0x0E1Cu, 0x0E23u, 0x0E2Du, 0x0E3Cu,
    \\  0x15C4u, 0x15D3u, 0x15DDu, 0x15E4u, 0x15EBu, 0x15F2u, 0x15F7u, 0x15FDu, 0x1503u, 0x1509u, 0x150Eu, 0x1515u, 0x151Cu, 0x1523u, 0x152Du, 0x153Cu,
    \\  0x1CC4u, 0x1CD3u, 0x1CDDu, 0x1CE4u, 0x1CEBu, 0x1CF2u, 0x1CF7u, 0x1CFDu, 0x1C03u, 0x1C09u, 0x1C0Eu, 0x1C15u, 0x1C1Cu, 0x1C23u, 0x1C2Du, 0x1C3Cu,
    \\  0x23C4u, 0x23D3u, 0x23DDu, 0x23E4u, 0x23EBu, 0x23F2u, 0x23F7u, 0x23FDu, 0x2303u, 0x2309u, 0x230Eu, 0x2315u, 0x231Cu, 0x2323u, 0x232Du, 0x233Cu,
    \\  0x2DC4u, 0x2DD3u, 0x2DDDu, 0x2DE4u, 0x2DEBu, 0x2DF2u, 0x2DF7u, 0x2DFDu, 0x2D03u, 0x2D09u, 0x2D0Eu, 0x2D15u, 0x2D1Cu, 0x2D23u, 0x2D2Du, 0x2D3Cu,
    \\  0x3CC4u, 0x3CD3u, 0x3CDDu, 0x3CE4u, 0x3CEBu, 0x3CF2u, 0x3CF7u, 0x3CFDu, 0x3C03u, 0x3C09u, 0x3C0Eu, 0x3C15u, 0x3C1Cu, 0x3C23u, 0x3C2Du, 0x3C3Cu,
    \\  0xBEBEu, 0xBECEu, 0xBED9u, 0xBEE2u, 0xBEE9u, 0xBEF0u, 0xBEF7u, 0xBEFDu, 0xBE03u, 0xBE09u, 0xBE10u, 0xBE17u, 0xBE1Eu, 0xBE27u, 0xBE32u, 0xBE42u,
    \\  0xCEBEu, 0xCECEu, 0xCED9u, 0xCEE2u, 0xCEE9u, 0xCEF0u, 0xCEF7u, 0xCEFDu, 0xCE03u, 0xCE09u, 0xCE10u, 0xCE17u, 0xCE1Eu, 0xCE27u, 0xCE32u, 0xCE42u,
    \\  0xD9BEu, 0xD9CEu, 0xD9D9u, 0xD9E2u, 0xD9E9u, 0xD9F0u, 0xD9F7u, 0xD9FDu, 0xD903u, 0xD909u, 0xD910u, 0xD917u, 0xD91Eu, 0xD927u, 0xD932u, 0xD942u,
    \\  0xE2BEu, 0xE2CEu, 0xE2D9u, 0xE2E2u, 0xE2E9u, 0xE2F0u, 0xE2F7u, 0xE2FDu, 0xE203u, 0xE209u, 0xE210u, 0xE217u, 0xE21Eu, 0xE227u, 0xE232u, 0xE242u,
    \\  0xE9BEu, 0xE9CEu, 0xE9D9u, 0xE9E2u, 0xE9E9u, 0xE9F0u, 0xE9F7u, 0xE9FDu, 0xE903u, 0xE909u, 0xE910u, 0xE917u, 0xE91Eu, 0xE927u, 0xE932u, 0xE942u,
    \\  0xF0BEu, 0xF0CEu, 0xF0D9u, 0xF0E2u, 0xF0E9u, 0xF0F0u, 0xF0F7u, 0xF0FDu, 0xF003u, 0xF009u, 0xF010u, 0xF017u, 0xF01Eu, 0xF027u, 0xF032u, 0xF042u,
    \\  0xF7BEu, 0xF7CEu, 0xF7D9u, 0xF7E2u, 0xF7E9u, 0xF7F0u, 0xF7F7u, 0xF7FDu, 0xF703u, 0xF709u, 0xF710u, 0xF717u, 0xF71Eu, 0xF727u, 0xF732u, 0xF742u,
    \\  0xFDBEu, 0xFDCEu, 0xFDD9u, 0xFDE2u, 0xFDE9u, 0xFDF0u, 0xFDF7u, 0xFDFDu, 0xFD03u, 0xFD09u, 0xFD10u, 0xFD17u, 0xFD1Eu, 0xFD27u, 0xFD32u, 0xFD42u,
    \\  0x03BEu, 0x03CEu, 0x03D9u, 0x03E2u, 0x03E9u, 0x03F0u, 0x03F7u, 0x03FDu, 0x0303u, 0x0309u, 0x0310u, 0x0317u, 0x031Eu, 0x0327u, 0x0332u, 0x0342u,
    \\  0x09BEu, 0x09CEu, 0x09D9u, 0x09E2u, 0x09E9u, 0x09F0u, 0x09F7u, 0x09FDu, 0x0903u, 0x0909u, 0x0910u, 0x0917u, 0x091Eu, 0x0927u, 0x0932u, 0x0942u,
    \\  0x10BEu, 0x10CEu, 0x10D9u, 0x10E2u, 0x10E9u, 0x10F0u, 0x10F7u, 0x10FDu, 0x1003u, 0x1009u, 0x1010u, 0x1017u, 0x101Eu, 0x1027u, 0x1032u, 0x1042u,
    \\  0x17BEu, 0x17CEu, 0x17D9u, 0x17E2u, 0x17E9u, 0x17F0u, 0x17F7u, 0x17FDu, 0x1703u, 0x1709u, 0x1710u, 0x1717u, 0x171Eu, 0x1727u, 0x1732u, 0x1742u,
    \\  0x1EBEu, 0x1ECEu, 0x1ED9u, 0x1EE2u, 0x1EE9u, 0x1EF0u, 0x1EF7u, 0x1EFDu, 0x1E03u, 0x1E09u, 0x1E10u, 0x1E17u, 0x1E1Eu, 0x1E27u, 0x1E32u, 0x1E42u,
    \\  0x27BEu, 0x27CEu, 0x27D9u, 0x27E2u, 0x27E9u, 0x27F0u, 0x27F7u, 0x27FDu, 0x2703u, 0x2709u, 0x2710u, 0x2717u, 0x271Eu, 0x2727u, 0x2732u, 0x2742u,
    \\  0x32BEu, 0x32CEu, 0x32D9u, 0x32E2u, 0x32E9u, 0x32F0u, 0x32F7u, 0x32FDu, 0x3203u, 0x3209u, 0x3210u, 0x3217u, 0x321Eu, 0x3227u, 0x3232u, 0x3242u,
    \\  0x42BEu, 0x42CEu, 0x42D9u, 0x42E2u, 0x42E9u, 0x42F0u, 0x42F7u, 0x42FDu, 0x4203u, 0x4209u, 0x4210u, 0x4217u, 0x421Eu, 0x4227u, 0x4232u, 0x4242u,
    \\  0xB8B8u, 0xB8C9u, 0xB8D5u, 0xB8DFu, 0xB8E7u, 0xB8EFu, 0xB8F6u, 0xB8FDu, 0xB803u, 0xB80Au, 0xB811u, 0xB819u, 0xB821u, 0xB82Bu, 0xB837u, 0xB848u,
    \\  0xC9B8u, 0xC9C9u, 0xC9D5u, 0xC9DFu, 0xC9E7u, 0xC9EFu, 0xC9F6u, 0xC9FDu, 0xC903u, 0xC90Au, 0xC911u, 0xC919u, 0xC921u, 0xC92Bu, 0xC937u, 0xC948u,
    \\  0xD5B8u, 0xD5C9u, 0xD5D5u, 0xD5DFu, 0xD5E7u, 0xD5EFu, 0xD5F6u, 0xD5FDu, 0xD503u, 0xD50Au, 0xD511u, 0xD519u, 0xD521u, 0xD52Bu, 0xD537u, 0xD548u,
    \\  0xDFB8u, 0xDFC9u, 0xDFD5u, 0xDFDFu, 0xDFE7u, 0xDFEFu, 0xDFF6u, 0xDFFDu, 0xDF03u, 0xDF0Au, 0xDF11u, 0xDF19u, 0xDF21u, 0xDF2Bu, 0xDF37u, 0xDF48u,
    \\  0xE7B8u, 0xE7C9u, 0xE7D5u, 0xE7DFu, 0xE7E7u, 0xE7EFu, 0xE7F6u, 0xE7FDu, 0xE703u, 0xE70Au, 0xE711u, 0xE719u, 0xE721u, 0xE72Bu, 0xE737u, 0xE748u,
    \\  0xEFB8u, 0xEFC9u, 0xEFD5u, 0xEFDFu, 0xEFE7u, 0xEFEFu, 0xEFF6u, 0xEFFDu, 0xEF03u, 0xEF0Au, 0xEF11u, 0xEF19u, 0xEF21u, 0xEF2Bu, 0xEF37u, 0xEF48u,
    \\  0xF6B8u, 0xF6C9u, 0xF6D5u, 0xF6DFu, 0xF6E7u, 0xF6EFu, 0xF6F6u, 0xF6FDu, 0xF603u, 0xF60Au, 0xF611u, 0xF619u, 0xF621u, 0xF62Bu, 0xF637u, 0xF648u,
    \\  0xFDB8u, 0xFDC9u, 0xFDD5u, 0xFDDFu, 0xFDE7u, 0xFDEFu, 0xFDF6u, 0xFDFDu, 0xFD03u, 0xFD0Au, 0xFD11u, 0xFD19u, 0xFD21u, 0xFD2Bu, 0xFD37u, 0xFD48u,
    \\  0x03B8u, 0x03C9u, 0x03D5u, 0x03DFu, 0x03E7u, 0x03EFu, 0x03F6u, 0x03FDu, 0x0303u, 0x030Au, 0x0311u, 0x0319u, 0x0321u, 0x032Bu, 0x0337u, 0x0348u,
    \\  0x0AB8u, 0x0AC9u, 0x0AD5u, 0x0ADFu, 0x0AE7u, 0x0AEFu, 0x0AF6u, 0x0AFDu, 0x0A03u, 0x0A0Au, 0x0A11u, 0x0A19u, 0x0A21u, 0x0A2Bu, 0x0A37u, 0x0A48u,
    \\  0x11B8u, 0x11C9u, 0x11D5u, 0x11DFu, 0x11E7u, 0x11EFu, 0x11F6u, 0x11FDu, 0x1103u, 0x110Au, 0x1111u, 0x1119u, 0x1121u, 0x112Bu, 0x1137u, 0x1148u,
    \\  0x19B8u, 0x19C9u, 0x19D5u, 0x19DFu, 0x19E7u, 0x19EFu, 0x19F6u, 0x19FDu, 0x1903u, 0x190Au, 0x1911u, 0x1919u, 0x1921u, 0x192Bu, 0x1937u, 0x1948u,
    \\  0x21B8u, 0x21C9u, 0x21D5u, 0x21DFu, 0x21E7u, 0x21EFu, 0x21F6u, 0x21FDu, 0x2103u, 0x210Au, 0x2111u, 0x2119u, 0x2121u, 0x212Bu, 0x2137u, 0x2148u,
    \\  0x2BB8u, 0x2BC9u, 0x2BD5u, 0x2BDFu, 0x2BE7u, 0x2BEFu, 0x2BF6u, 0x2BFDu, 0x2B03u, 0x2B0Au, 0x2B11u, 0x2B19u, 0x2B21u, 0x2B2Bu, 0x2B37u, 0x2B48u,
    \\  0x37B8u, 0x37C9u, 0x37D5u, 0x37DFu, 0x37E7u, 0x37EFu, 0x37F6u, 0x37FDu, 0x3703u, 0x370Au, 0x3711u, 0x3719u, 0x3721u, 0x372Bu, 0x3737u, 0x3748u,
    \\  0x48B8u, 0x48C9u, 0x48D5u, 0x48DFu, 0x48E7u, 0x48EFu, 0x48F6u, 0x48FDu, 0x4803u, 0x480Au, 0x4811u, 0x4819u, 0x4821u, 0x482Bu, 0x4837u, 0x4848u,
    \\  0xB2B2u, 0xB2C5u, 0xB2D2u, 0xB2DCu, 0xB2E5u, 0xB2EDu, 0xB2F5u, 0xB2FCu, 0xB204u, 0xB20Bu, 0xB213u, 0xB21Bu, 0xB224u, 0xB22Eu, 0xB23Bu, 0xB24Eu,
    \\  0xC5B2u, 0xC5C5u, 0xC5D2u, 0xC5DCu, 0xC5E5u, 0xC5EDu, 0xC5F5u, 0xC5FCu, 0xC504u, 0xC50Bu, 0xC513u, 0xC51Bu, 0xC524u, 0xC52Eu, 0xC53Bu, 0xC54Eu,
    \\  0xD2B2u, 0xD2C5u, 0xD2D2u, 0xD2DCu, 0xD2E5u, 0xD2EDu, 0xD2F5u, 0xD2FCu, 0xD204u, 0xD20Bu, 0xD213u, 0xD21Bu, 0xD224u, 0xD22Eu, 0xD23Bu, 0xD24Eu,
    \\  0xDCB2u, 0xDCC5u, 0xDCD2u, 0xDCDCu, 0xDCE5u, 0xDCEDu, 0xDCF5u, 0xDCFCu, 0xDC04u, 0xDC0Bu, 0xDC13u, 0xDC1Bu, 0xDC24u, 0xDC2Eu, 0xDC3Bu, 0xDC4Eu,
    \\  0xE5B2u, 0xE5C5u, 0xE5D2u, 0xE5DCu, 0xE5E5u, 0xE5EDu, 0xE5F5u, 0xE5FCu, 0xE504u, 0xE50Bu, 0xE513u, 0xE51Bu, 0xE524u, 0xE52Eu, 0xE53Bu, 0xE54Eu,
    \\  0xEDB2u, 0xEDC5u, 0xEDD2u, 0xEDDCu, 0xEDE5u, 0xEDEDu, 0xEDF5u, 0xEDFCu, 0xED04u, 0xED0Bu, 0xED13u, 0xED1Bu, 0xED24u, 0xED2Eu, 0xED3Bu, 0xED4Eu,
    \\  0xF5B2u, 0xF5C5u, 0xF5D2u, 0xF5DCu, 0xF5E5u, 0xF5EDu, 0xF5F5u, 0xF5FCu, 0xF504u, 0xF50Bu, 0xF513u, 0xF51Bu, 0xF524u, 0xF52Eu, 0xF53Bu, 0xF54Eu,
    \\  0xFCB2u, 0xFCC5u, 0xFCD2u, 0xFCDCu, 0xFCE5u, 0xFCEDu, 0xFCF5u, 0xFCFCu, 0xFC04u, 0xFC0Bu, 0xFC13u, 0xFC1Bu, 0xFC24u, 0xFC2Eu, 0xFC3Bu, 0xFC4Eu,
    \\  0x04B2u, 0x04C5u, 0x04D2u, 0x04DCu, 0x04E5u, 0x04EDu, 0x04F5u, 0x04FCu, 0x0404u, 0x040Bu, 0x0413u, 0x041Bu, 0x0424u, 0x042Eu, 0x043Bu, 0x044Eu,
    \\  0x0BB2u, 0x0BC5u, 0x0BD2u, 0x0BDCu, 0x0BE5u, 0x0BEDu, 0x0BF5u, 0x0BFCu, 0x0B04u, 0x0B0Bu, 0x0B13u, 0x0B1Bu, 0x0B24u, 0x0B2Eu, 0x0B3Bu, 0x0B4Eu,
    \\  0x13B2u, 0x13C5u, 0x13D2u, 0x13DCu, 0x13E5u, 0x13EDu, 0x13F5u, 0x13FCu, 0x1304u, 0x130Bu, 0x1313u, 0x131Bu, 0x1324u, 0x132Eu, 0x133Bu, 0x134Eu,
    \\  0x1BB2u, 0x1BC5u, 0x1BD2u, 0x1BDCu, 0x1BE5u, 0x1BEDu, 0x1BF5u, 0x1BFCu, 0x1B04u, 0x1B0Bu, 0x1B13u, 0x1B1Bu, 0x1B24u, 0x1B2Eu, 0x1B3Bu, 0x1B4Eu,
    \\  0x24B2u, 0x24C5u, 0x24D2u, 0x24DCu, 0x24E5u, 0x24EDu, 0x24F5u, 0x24FCu, 0x2404u, 0x240Bu, 0x2413u, 0x241Bu, 0x2424u, 0x242Eu, 0x243Bu, 0x244Eu,
    \\  0x2EB2u, 0x2EC5u, 0x2ED2u, 0x2EDCu, 0x2EE5u, 0x2EEDu, 0x2EF5u, 0x2EFCu, 0x2E04u, 0x2E0Bu, 0x2E13u, 0x2E1Bu, 0x2E24u, 0x2E2Eu, 0x2E3Bu, 0x2E4Eu,
    \\  0x3BB2u, 0x3BC5u, 0x3BD2u, 0x3BDCu, 0x3BE5u, 0x3BEDu, 0x3BF5u, 0x3BFCu, 0x3B04u, 0x3B0Bu, 0x3B13u, 0x3B1Bu, 0x3B24u, 0x3B2Eu, 0x3B3Bu, 0x3B4Eu,
    \\  0x4EB2u, 0x4EC5u, 0x4ED2u, 0x4EDCu, 0x4EE5u, 0x4EEDu, 0x4EF5u, 0x4EFCu, 0x4E04u, 0x4E0Bu, 0x4E13u, 0x4E1Bu, 0x4E24u, 0x4E2Eu, 0x4E3Bu, 0x4E4Eu,
    \\  0xADADu, 0xADC0u, 0xADCEu, 0xADD9u, 0xADE3u, 0xADECu, 0xADF4u, 0xADFCu, 0xAD04u, 0xAD0Cu, 0xAD14u, 0xAD1Du, 0xAD27u, 0xAD32u, 0xAD40u, 0xAD53u,
    \\  0xC0ADu, 0xC0C0u, 0xC0CEu, 0xC0D9u, 0xC0E3u, 0xC0ECu, 0xC0F4u, 0xC0FCu, 0xC004u, 0xC00Cu, 0xC014u, 0xC01Du, 0xC027u, 0xC032u, 0xC040u, 0xC053u,
    \\  0xCEADu, 0xCEC0u, 0xCECEu, 0xCED9u, 0xCEE3u, 0xCEECu, 0xCEF4u, 0xCEFCu, 0xCE04u, 0xCE0Cu, 0xCE14u, 0xCE1Du, 0xCE27u, 0xCE32u, 0xCE40u, 0xCE53u,
    \\  0xD9ADu, 0xD9C0u, 0xD9CEu, 0xD9D9u, 0xD9E3u, 0xD9ECu, 0xD9F4u, 0xD9FCu, 0xD904u, 0xD90Cu, 0xD914u, 0xD91Du, 0xD927u, 0xD932u, 0xD940u, 0xD953u,
    \\  0xE3ADu, 0xE3C0u, 0xE3CEu, 0xE3D9u, 0xE3E3u, 0xE3ECu, 0xE3F4u, 0xE3FCu, 0xE304u, 0xE30Cu, 0xE314u, 0xE31Du, 0xE327u, 0xE332u, 0xE340u, 0xE353u,
    \\  0xECADu, 0xECC0u, 0xECCEu, 0xECD9u, 0xECE3u, 0xECECu, 0xECF4u, 0xECFCu, 0xEC04u, 0xEC0Cu, 0xEC14u, 0xEC1Du, 0xEC27u, 0xEC32u, 0xEC40u, 0xEC53u,
    \\  0xF4ADu, 0xF4C0u, 0xF4CEu, 0xF4D9u, 0xF4E3u, 0xF4ECu, 0xF4F4u, 0xF4FCu, 0xF404u, 0xF40Cu, 0xF414u, 0xF41Du, 0xF427u, 0xF432u, 0xF440u, 0xF453u,
    \\  0xFCADu, 0xFCC0u, 0xFCCEu, 0xFCD9u, 0xFCE3u, 0xFCECu, 0xFCF4u, 0xFCFCu, 0xFC04u, 0xFC0Cu, 0xFC14u, 0xFC1Du, 0xFC27u, 0xFC32u, 0xFC40u, 0xFC53u,
    \\  0x04ADu, 0x04C0u, 0x04CEu, 0x04D9u, 0x04E3u, 0x04ECu, 0x04F4u, 0x04FCu, 0x0404u, 0x040Cu, 0x0414u, 0x041Du, 0x0427u, 0x0432u, 0x0440u, 0x0453u,
    \\  0x0CADu, 0x0CC0u, 0x0CCEu, 0x0CD9u, 0x0CE3u, 0x0CECu, 0x0CF4u, 0x0CFCu, 0x0C04u, 0x0C0Cu, 0x0C14u, 0x0C1Du, 0x0C27u, 0x0C32u, 0x0C40u, 0x0C53u,
    \\  0x14ADu, 0x14C0u, 0x14CEu, 0x14D9u, 0x14E3u, 0x14ECu, 0x14F4u, 0x14FCu, 0x1404u, 0x140Cu, 0x1414u, 0x141Du, 0x1427u, 0x1432u, 0x1440u, 0x1453u,
    \\  0x1DADu, 0x1DC0u, 0x1DCEu, 0x1DD9u, 0x1DE3u, 0x1DECu, 0x1DF4u, 0x1DFCu, 0x1D04u, 0x1D0Cu, 0x1D14u, 0x1D1Du, 0x1D27u, 0x1D32u, 0x1D40u, 0x1D53u,
    \\  0x27ADu, 0x27C0u, 0x27CEu, 0x27D9u, 0x27E3u, 0x27ECu, 0x27F4u, 0x27FCu, 0x2704u, 0x270Cu, 0x2714u, 0x271Du, 0x2727u, 0x2732u, 0x2740u, 0x2753u,
    \\  0x32ADu, 0x32C0u, 0x32CEu, 0x32D9u, 0x32E3u, 0x32ECu, 0x32F4u, 0x32FCu, 0x3204u, 0x320Cu, 0x3214u, 0x321Du, 0x3227u, 0x3232u, 0x3240u, 0x3253u,
    \\  0x40ADu, 0x40C0u, 0x40CEu, 0x40D9u, 0x40E3u, 0x40ECu, 0x40F4u, 0x40FCu, 0x4004u, 0x400Cu, 0x4014u, 0x401Du, 0x4027u, 0x4032u, 0x4040u, 0x4053u,
    \\  0x53ADu, 0x53C0u, 0x53CEu, 0x53D9u, 0x53E3u, 0x53ECu, 0x53F4u, 0x53FCu, 0x5304u, 0x530Cu, 0x5314u, 0x531Du, 0x5327u, 0x5332u, 0x5340u, 0x5353u,
    \\  0xA6A6u, 0xA6BCu, 0xA6CAu, 0xA6D6u, 0xA6E1u, 0xA6EAu, 0xA6F3u, 0xA6FCu, 0xA604u, 0xA60Du, 0xA616u, 0xA61Fu, 0xA62Au, 0xA636u, 0xA644u, 0xA65Au,
    \\  0xBCA6u, 0xBCBCu, 0xBCCAu, 0xBCD6u, 0xBCE1u, 0xBCEAu, 0xBCF3u, 0xBCFCu, 0xBC04u, 0xBC0Du, 0xBC16u, 0xBC1Fu, 0xBC2Au, 0xBC36u, 0xBC44u, 0xBC5Au,
    \\  0xCAA6u, 0xCABCu, 0xCACAu, 0xCAD6u, 0xCAE1u, 0xCAEAu, 0xCAF3u, 0xCAFCu, 0xCA04u, 0xCA0Du, 0xCA16u, 0xCA1Fu, 0xCA2Au, 0xCA36u, 0xCA44u, 0xCA5Au,
    \\  0xD6A6u, 0xD6BCu, 0xD6CAu, 0xD6D6u, 0xD6E1u, 0xD6EAu, 0xD6F3u, 0xD6FCu, 0xD604u, 0xD60Du, 0xD616u, 0xD61Fu, 0xD62Au, 0xD636u, 0xD644u, 0xD65Au,
    \\  0xE1A6u, 0xE1BCu, 0xE1CAu, 0xE1D6u, 0xE1E1u, 0xE1EAu, 0xE1F3u, 0xE1FCu, 0xE104u, 0xE10Du, 0xE116u, 0xE11Fu, 0xE12Au, 0xE136u, 0xE144u, 0xE15Au,
    \\  0xEAA6u, 0xEABCu, 0xEACAu, 0xEAD6u, 0xEAE1u, 0xEAEAu, 0xEAF3u, 0xEAFCu, 0xEA04u, 0xEA0Du, 0xEA16u, 0xEA1Fu, 0xEA2Au, 0xEA36u, 0xEA44u, 0xEA5Au,
    \\  0xF3A6u, 0xF3BCu, 0xF3CAu, 0xF3D6u, 0xF3E1u, 0xF3EAu, 0xF3F3u, 0xF3FCu, 0xF304u, 0xF30Du, 0xF316u, 0xF31Fu, 0xF32Au, 0xF336u, 0xF344u, 0xF35Au,
    \\  0xFCA6u, 0xFCBCu, 0xFCCAu, 0xFCD6u, 0xFCE1u, 0xFCEAu, 0xFCF3u, 0xFCFCu, 0xFC04u, 0xFC0Du, 0xFC16u, 0xFC1Fu, 0xFC2Au, 0xFC36u, 0xFC44u, 0xFC5Au,
    \\  0x04A6u, 0x04BCu, 0x04CAu, 0x04D6u, 0x04E1u, 0x04EAu, 0x04F3u, 0x04FCu, 0x0404u, 0x040Du, 0x0416u, 0x041Fu, 0x042Au, 0x0436u, 0x0444u, 0x045Au,
    \\  0x0DA6u, 0x0DBCu, 0x0DCAu, 0x0DD6u, 0x0DE1u, 0x0DEAu, 0x0DF3u, 0x0DFCu, 0x0D04u, 0x0D0Du, 0x0D16u, 0x0D1Fu, 0x0D2Au, 0x0D36u, 0x0D44u, 0x0D5Au,
    \\  0x16A6u, 0x16BCu, 0x16CAu, 0x16D6u, 0x16E1u, 0x16EAu, 0x16F3u, 0x16FCu, 0x1604u, 0x160Du, 0x1616u, 0x161Fu, 0x162Au, 0x1636u, 0x1644u, 0x165Au,
    \\  0x1FA6u, 0x1FBCu, 0x1FCAu, 0x1FD6u, 0x1FE1u, 0x1FEAu, 0x1FF3u, 0x1FFCu, 0x1F04u, 0x1F0Du, 0x1F16u, 0x1F1Fu, 0x1F2Au, 0x1F36u, 0x1F44u, 0x1F5Au,
    \\  0x2AA6u, 0x2ABCu, 0x2ACAu, 0x2AD6u, 0x2AE1u, 0x2AEAu, 0x2AF3u, 0x2AFCu, 0x2A04u, 0x2A0Du, 0x2A16u, 0x2A1Fu, 0x2A2Au, 0x2A36u, 0x2A44u, 0x2A5Au,
    \\  0x36A6u, 0x36BCu, 0x36CAu, 0x36D6u, 0x36E1u, 0x36EAu, 0x36F3u, 0x36FCu, 0x3604u, 0x360Du, 0x3616u, 0x361Fu, 0x362Au, 0x3636u, 0x3644u, 0x365Au,
    \\  0x44A6u, 0x44BCu, 0x44CAu, 0x44D6u, 0x44E1u, 0x44EAu, 0x44F3u, 0x44FCu, 0x4404u, 0x440Du, 0x4416u, 0x441Fu, 0x442Au, 0x4436u, 0x4444u, 0x445Au,
    \\  0x5AA6u, 0x5ABCu, 0x5ACAu, 0x5AD6u, 0x5AE1u, 0x5AEAu, 0x5AF3u, 0x5AFCu, 0x5A04u, 0x5A0Du, 0x5A16u, 0x5A1Fu, 0x5A2Au, 0x5A36u, 0x5A44u, 0x5A5Au,
    \\  0x9C9Cu, 0x9CB9u, 0x9CC7u, 0x9CD4u, 0x9CDFu, 0x9CE9u, 0x9CF2u, 0x9CFBu, 0x9C05u, 0x9C0Eu, 0x9C17u, 0x9C21u, 0x9C2Cu, 0x9C39u, 0x9C47u, 0x9C64u,
    \\  0xB99Cu, 0xB9B9u, 0xB9C7u, 0xB9D4u, 0xB9DFu, 0xB9E9u, 0xB9F2u, 0xB9FBu, 0xB905u, 0xB90Eu, 0xB917u, 0xB921u, 0xB92Cu, 0xB939u, 0xB947u, 0xB964u,
    \\  0xC79Cu, 0xC7B9u, 0xC7C7u, 0xC7D4u, 0xC7DFu, 0xC7E9u, 0xC7F2u, 0xC7FBu, 0xC705u, 0xC70Eu, 0xC717u, 0xC721u, 0xC72Cu, 0xC739u, 0xC747u, 0xC764u,
    \\  0xD49Cu, 0xD4B9u, 0xD4C7u, 0xD4D4u, 0xD4DFu, 0xD4E9u, 0xD4F2u, 0xD4FBu, 0xD405u, 0xD40Eu, 0xD417u, 0xD421u, 0xD42Cu, 0xD439u, 0xD447u, 0xD464u,
    \\  0xDF9Cu, 0xDFB9u, 0xDFC7u, 0xDFD4u, 0xDFDFu, 0xDFE9u, 0xDFF2u, 0xDFFBu, 0xDF05u, 0xDF0Eu, 0xDF17u, 0xDF21u, 0xDF2Cu, 0xDF39u, 0xDF47u, 0xDF64u,
    \\  0xE99Cu, 0xE9B9u, 0xE9C7u, 0xE9D4u, 0xE9DFu, 0xE9E9u, 0xE9F2u, 0xE9FBu, 0xE905u, 0xE90Eu, 0xE917u, 0xE921u, 0xE92Cu, 0xE939u, 0xE947u, 0xE964u,
    \\  0xF29Cu, 0xF2B9u, 0xF2C7u, 0xF2D4u, 0xF2DFu, 0xF2E9u, 0xF2F2u, 0xF2FBu, 0xF205u, 0xF20Eu, 0xF217u, 0xF221u, 0xF22Cu, 0xF239u, 0xF247u, 0xF264u,
    \\  0xFB9Cu, 0xFBB9u, 0xFBC7u, 0xFBD4u, 0xFBDFu, 0xFBE9u, 0xFBF2u, 0xFBFBu, 0xFB05u, 0xFB0Eu, 0xFB17u, 0xFB21u, 0xFB2Cu, 0xFB39u, 0xFB47u, 0xFB64u,
    \\  0x059Cu, 0x05B9u, 0x05C7u, 0x05D4u, 0x05DFu, 0x05E9u, 0x05F2u, 0x05FBu, 0x0505u, 0x050Eu, 0x0517u, 0x0521u, 0x052Cu, 0x0539u, 0x0547u, 0x0564u,
    \\  0x0E9Cu, 0x0EB9u, 0x0EC7u, 0x0ED4u, 0x0EDFu, 0x0EE9u, 0x0EF2u, 0x0EFBu, 0x0E05u, 0x0E0Eu, 0x0E17u, 0x0E21u, 0x0E2Cu, 0x0E39u, 0x0E47u, 0x0E64u,
    \\  0x179Cu, 0x17B9u, 0x17C7u, 0x17D4u, 0x17DFu, 0x17E9u, 0x17F2u, 0x17FBu, 0x1705u, 0x170Eu, 0x1717u, 0x1721u, 0x172Cu, 0x1739u, 0x1747u, 0x1764u,
    \\  0x219Cu, 0x21B9u, 0x21C7u, 0x21D4u, 0x21DFu, 0x21E9u, 0x21F2u, 0x21FBu, 0x2105u, 0x210Eu, 0x2117u, 0x2121u, 0x212Cu, 0x2139u, 0x2147u, 0x2164u,
    \\  0x2C9Cu, 0x2CB9u, 0x2CC7u, 0x2CD4u, 0x2CDFu, 0x2CE9u, 0x2CF2u, 0x2CFBu, 0x2C05u, 0x2C0Eu, 0x2C17u, 0x2C21u, 0x2C2Cu, 0x2C39u, 0x2C47u, 0x2C64u,
    \\  0x399Cu, 0x39B9u, 0x39C7u, 0x39D4u, 0x39DFu, 0x39E9u, 0x39F2u, 0x39FBu, 0x3905u, 0x390Eu, 0x3917u, 0x3921u, 0x392Cu, 0x3939u, 0x3947u, 0x3964u,
    \\  0x479Cu, 0x47B9u, 0x47C7u, 0x47D4u, 0x47DFu, 0x47E9u, 0x47F2u, 0x47FBu, 0x4705u, 0x470Eu, 0x4717u, 0x4721u, 0x472Cu, 0x4739u, 0x4747u, 0x4764u,
    \\  0x649Cu, 0x64B9u, 0x64C7u, 0x64D4u, 0x64DFu, 0x64E9u, 0x64F2u, 0x64FBu, 0x6405u, 0x640Eu, 0x6417u, 0x6421u, 0x642Cu, 0x6439u, 0x6447u, 0x6464u,
    \\  0xA2A2u, 0xA2B2u, 0xA2C3u, 0xA2D1u, 0xA2DDu, 0xA2E7u, 0xA2F1u, 0xA2FBu, 0xA205u, 0xA20Fu, 0xA219u, 0xA223u, 0xA22Fu, 0xA23Du, 0xA24Eu, 0xA25Eu,
    \\  0xB2A2u, 0xB2B2u, 0xB2C3u, 0xB2D1u, 0xB2DDu, 0xB2E7u, 0xB2F1u, 0xB2FBu, 0xB205u, 0xB20Fu, 0xB219u, 0xB223u, 0xB22Fu, 0xB23Du, 0xB24Eu, 0xB25Eu,
    \\  0xC3A2u, 0xC3B2u, 0xC3C3u, 0xC3D1u, 0xC3DDu, 0xC3E7u, 0xC3F1u, 0xC3FBu, 0xC305u, 0xC30Fu, 0xC319u, 0xC323u, 0xC32Fu, 0xC33Du, 0xC34Eu, 0xC35Eu,
    \\  0xD1A2u, 0xD1B2u, 0xD1C3u, 0xD1D1u, 0xD1DDu, 0xD1E7u, 0xD1F1u, 0xD1FBu, 0xD105u, 0xD10Fu, 0xD119u, 0xD123u, 0xD12Fu, 0xD13Du, 0xD14Eu, 0xD15Eu,
    \\  0xDDA2u, 0xDDB2u, 0xDDC3u, 0xDDD1u, 0xDDDDu, 0xDDE7u, 0xDDF1u, 0xDDFBu, 0xDD05u, 0xDD0Fu, 0xDD19u, 0xDD23u, 0xDD2Fu, 0xDD3Du, 0xDD4Eu, 0xDD5Eu,
    \\  0xE7A2u, 0xE7B2u, 0xE7C3u, 0xE7D1u, 0xE7DDu, 0xE7E7u, 0xE7F1u, 0xE7FBu, 0xE705u, 0xE70Fu, 0xE719u, 0xE723u, 0xE72Fu, 0xE73Du, 0xE74Eu, 0xE75Eu,
    \\  0xF1A2u, 0xF1B2u, 0xF1C3u, 0xF1D1u, 0xF1DDu, 0xF1E7u, 0xF1F1u, 0xF1FBu, 0xF105u, 0xF10Fu, 0xF119u, 0xF123u, 0xF12Fu, 0xF13Du, 0xF14Eu, 0xF15Eu,
    \\  0xFBA2u, 0xFBB2u, 0xFBC3u, 0xFBD1u, 0xFBDDu, 0xFBE7u, 0xFBF1u, 0xFBFBu, 0xFB05u, 0xFB0Fu, 0xFB19u, 0xFB23u, 0xFB2Fu, 0xFB3Du, 0xFB4Eu, 0xFB5Eu,
    \\  0x05A2u, 0x05B2u, 0x05C3u, 0x05D1u, 0x05DDu, 0x05E7u, 0x05F1u, 0x05FBu, 0x0505u, 0x050Fu, 0x0519u, 0x0523u, 0x052Fu, 0x053Du, 0x054Eu, 0x055Eu,
    \\  0x0FA2u, 0x0FB2u, 0x0FC3u, 0x0FD1u, 0x0FDDu, 0x0FE7u, 0x0FF1u, 0x0FFBu, 0x0F05u, 0x0F0Fu, 0x0F19u, 0x0F23u, 0x0F2Fu, 0x0F3Du, 0x0F4Eu, 0x0F5Eu,
    \\  0x19A2u, 0x19B2u, 0x19C3u, 0x19D1u, 0x19DDu, 0x19E7u, 0x19F1u, 0x19FBu, 0x1905u, 0x190Fu, 0x1919u, 0x1923u, 0x192Fu, 0x193Du, 0x194Eu, 0x195Eu,
    \\  0x23A2u, 0x23B2u, 0x23C3u, 0x23D1u, 0x23DDu, 0x23E7u, 0x23F1u, 0x23FBu, 0x2305u, 0x230Fu, 0x2319u, 0x2323u, 0x232Fu, 0x233Du, 0x234Eu, 0x235Eu,
    \\  0x2FA2u, 0x2FB2u, 0x2FC3u, 0x2FD1u, 0x2FDDu, 0x2FE7u, 0x2FF1u, 0x2FFBu, 0x2F05u, 0x2F0Fu, 0x2F19u, 0x2F23u, 0x2F2Fu, 0x2F3Du, 0x2F4Eu, 0x2F5Eu,
    \\  0x3DA2u, 0x3DB2u, 0x3DC3u, 0x3DD1u, 0x3DDDu, 0x3DE7u, 0x3DF1u, 0x3DFBu, 0x3D05u, 0x3D0Fu, 0x3D19u, 0x3D23u, 0x3D2Fu, 0x3D3Du, 0x3D4Eu, 0x3D5Eu,
    \\  0x4EA2u, 0x4EB2u, 0x4EC3u, 0x4ED1u, 0x4EDDu, 0x4EE7u, 0x4EF1u, 0x4EFBu, 0x4E05u, 0x4E0Fu, 0x4E19u, 0x4E23u, 0x4E2Fu, 0x4E3Du, 0x4E4Eu, 0x4E5Eu,
    \\  0x5EA2u, 0x5EB2u, 0x5EC3u, 0x5ED1u, 0x5EDDu, 0x5EE7u, 0x5EF1u, 0x5EFBu, 0x5E05u, 0x5E0Fu, 0x5E19u, 0x5E23u, 0x5E2Fu, 0x5E3Du, 0x5E4Eu, 0x5E5Eu,
    \\  0x9292u, 0x92B4u, 0x92C0u, 0x92CEu, 0x92DBu, 0x92E6u, 0x92F1u, 0x92FBu, 0x9205u, 0x920Fu, 0x921Au, 0x9225u, 0x9232u, 0x9240u, 0x924Cu, 0x926Eu,
    \\  0xB492u, 0xB4B4u, 0xB4C0u, 0xB4CEu, 0xB4DBu, 0xB4E6u, 0xB4F1u, 0xB4FBu, 0xB405u, 0xB40Fu, 0xB41Au, 0xB425u, 0xB432u, 0xB440u, 0xB44Cu, 0xB46Eu,
    \\  0xC092u, 0xC0B4u, 0xC0C0u, 0xC0CEu, 0xC0DBu, 0xC0E6u, 0xC0F1u, 0xC0FBu, 0xC005u, 0xC00Fu, 0xC01Au, 0xC025u, 0xC032u, 0xC040u, 0xC04Cu, 0xC06Eu,
    \\  0xCE92u, 0xCEB4u, 0xCEC0u, 0xCECEu, 0xCEDBu, 0xCEE6u, 0xCEF1u, 0xCEFBu, 0xCE05u, 0xCE0Fu, 0xCE1Au, 0xCE25u, 0xCE32u, 0xCE40u, 0xCE4Cu, 0xCE6Eu,
    \\  0xDB92u, 0xDBB4u, 0xDBC0u, 0xDBCEu, 0xDBDBu, 0xDBE6u, 0xDBF1u, 0xDBFBu, 0xDB05u, 0xDB0Fu, 0xDB1Au, 0xDB25u, 0xDB32u, 0xDB40u, 0xDB4Cu, 0xDB6Eu,
    \\  0xE692u, 0xE6B4u, 0xE6C0u, 0xE6CEu, 0xE6DBu, 0xE6E6u, 0xE6F1u, 0xE6FBu, 0xE605u, 0xE60Fu, 0xE61Au, 0xE625u, 0xE632u, 0xE640u, 0xE64Cu, 0xE66Eu,
    \\  0xF192u, 0xF1B4u, 0xF1C0u, 0xF1CEu, 0xF1DBu, 0xF1E6u, 0xF1F1u, 0xF1FBu, 0xF105u, 0xF10Fu, 0xF11Au, 0xF125u, 0xF132u, 0xF140u, 0xF14Cu, 0xF16Eu,
    \\  0xFB92u, 0xFBB4u, 0xFBC0u, 0xFBCEu, 0xFBDBu, 0xFBE6u, 0xFBF1u, 0xFBFBu, 0xFB05u, 0xFB0Fu, 0xFB1Au, 0xFB25u, 0xFB32u, 0xFB40u, 0xFB4Cu, 0xFB6Eu,
    \\  0x0592u, 0x05B4u, 0x05C0u, 0x05CEu, 0x05DBu, 0x05E6u, 0x05F1u, 0x05FBu, 0x0505u, 0x050Fu, 0x051Au, 0x0525u, 0x0532u, 0x0540u, 0x054Cu, 0x056Eu,
    \\  0x0F92u, 0x0FB4u, 0x0FC0u, 0x0FCEu, 0x0FDBu, 0x0FE6u, 0x0FF1u, 0x0FFBu, 0x0F05u, 0x0F0Fu, 0x0F1Au, 0x0F25u, 0x0F32u, 0x0F40u, 0x0F4Cu, 0x0F6Eu,
    \\  0x1A92u, 0x1AB4u, 0x1AC0u, 0x1ACEu, 0x1ADBu, 0x1AE6u, 0x1AF1u, 0x1AFBu, 0x1A05u, 0x1A0Fu, 0x1A1Au, 0x1A25u, 0x1A32u, 0x1A40u, 0x1A4Cu, 0x1A6Eu,
    \\  0x2592u, 0x25B4u, 0x25C0u, 0x25CEu, 0x25DBu, 0x25E6u, 0x25F1u, 0x25FBu, 0x2505u, 0x250Fu, 0x251Au, 0x2525u, 0x2532u, 0x2540u, 0x254Cu, 0x256Eu,
    \\  0x3292u, 0x32B4u, 0x32C0u, 0x32CEu, 0x32DBu, 0x32E6u, 0x32F1u, 0x32FBu, 0x3205u, 0x320Fu, 0x321Au, 0x3225u, 0x3232u, 0x3240u, 0x324Cu, 0x326Eu,
    \\  0x4092u, 0x40B4u, 0x40C0u, 0x40CEu, 0x40DBu, 0x40E6u, 0x40F1u, 0x40FBu, 0x4005u, 0x400Fu, 0x401Au, 0x4025u, 0x4032u, 0x4040u, 0x404Cu, 0x406Eu,
    \\  0x4C92u, 0x4CB4u, 0x4CC0u, 0x4CCEu, 0x4CDBu, 0x4CE6u, 0x4CF1u, 0x4CFBu, 0x4C05u, 0x4C0Fu, 0x4C1Au, 0x4C25u, 0x4C32u, 0x4C40u, 0x4C4Cu, 0x4C6Eu,
    \\  0x6E92u, 0x6EB4u, 0x6EC0u, 0x6ECEu, 0x6EDBu, 0x6EE6u, 0x6EF1u, 0x6EFBu, 0x6E05u, 0x6E0Fu, 0x6E1Au, 0x6E25u, 0x6E32u, 0x6E40u, 0x6E4Cu, 0x6E6Eu,
    \\  0x9898u, 0x98ACu, 0x98BCu, 0x98CBu, 0x98D8u, 0x98E4u, 0x98F0u, 0x98FBu, 0x9805u, 0x9810u, 0x981Cu, 0x9828u, 0x9835u, 0x9844u, 0x9854u, 0x9868u,
    \\  0xAC98u, 0xACACu, 0xACBCu, 0xACCBu, 0xACD8u, 0xACE4u, 0xACF0u, 0xACFBu, 0xAC05u, 0xAC10u, 0xAC1Cu, 0xAC28u, 0xAC35u, 0xAC44u, 0xAC54u, 0xAC68u,
    \\  0xBC98u, 0xBCACu, 0xBCBCu, 0xBCCBu, 0xBCD8u, 0xBCE4u, 0xBCF0u, 0xBCFBu, 0xBC05u, 0xBC10u, 0xBC1Cu, 0xBC28u, 0xBC35u, 0xBC44u, 0xBC54u, 0xBC68u,
    \\  0xCB98u, 0xCBACu, 0xCBBCu, 0xCBCBu, 0xCBD8u, 0xCBE4u, 0xCBF0u, 0xCBFBu, 0xCB05u, 0xCB10u, 0xCB1Cu, 0xCB28u, 0xCB35u, 0xCB44u, 0xCB54u, 0xCB68u,
    \\  0xD898u, 0xD8ACu, 0xD8BCu, 0xD8CBu, 0xD8D8u, 0xD8E4u, 0xD8F0u, 0xD8FBu, 0xD805u, 0xD810u, 0xD81Cu, 0xD828u, 0xD835u, 0xD844u, 0xD854u, 0xD868u,
    \\  0xE498u, 0xE4ACu, 0xE4BCu, 0xE4CBu, 0xE4D8u, 0xE4E4u, 0xE4F0u, 0xE4FBu, 0xE405u, 0xE410u, 0xE41Cu, 0xE428u, 0xE435u, 0xE444u, 0xE454u, 0xE468u,
    \\  0xF098u, 0xF0ACu, 0xF0BCu, 0xF0CBu, 0xF0D8u, 0xF0E4u, 0xF0F0u, 0xF0FBu, 0xF005u, 0xF010u, 0xF01Cu, 0xF028u, 0xF035u, 0xF044u, 0xF054u, 0xF068u,
    \\  0xFB98u, 0xFBACu, 0xFBBCu, 0xFBCBu, 0xFBD8u, 0xFBE4u, 0xFBF0u, 0xFBFBu, 0xFB05u, 0xFB10u, 0xFB1Cu, 0xFB28u, 0xFB35u, 0xFB44u, 0xFB54u, 0xFB68u,
    \\  0x0598u, 0x05ACu, 0x05BCu, 0x05CBu, 0x05D8u, 0x05E4u, 0x05F0u, 0x05FBu, 0x0505u, 0x0510u, 0x051Cu, 0x0528u, 0x0535u, 0x0544u, 0x0554u, 0x0568u,
    \\  0x1098u, 0x10ACu, 0x10BCu, 0x10CBu, 0x10D8u, 0x10E4u, 0x10F0u, 0x10FBu, 0x1005u, 0x1010u, 0x101Cu, 0x1028u, 0x1035u, 0x1044u, 0x1054u, 0x1068u,
    \\  0x1C98u, 0x1CACu, 0x1CBCu, 0x1CCBu, 0x1CD8u, 0x1CE4u, 0x1CF0u, 0x1CFBu, 0x1C05u, 0x1C10u, 0x1C1Cu, 0x1C28u, 0x1C35u, 0x1C44u, 0x1C54u, 0x1C68u,
    \\  0x2898u, 0x28ACu, 0x28BCu, 0x28CBu, 0x28D8u, 0x28E4u, 0x28F0u, 0x28FBu, 0x2805u, 0x2810u, 0x281Cu, 0x2828u, 0x2835u, 0x2844u, 0x2854u, 0x2868u,
    \\  0x3598u, 0x35ACu, 0x35BCu, 0x35CBu, 0x35D8u, 0x35E4u, 0x35F0u, 0x35FBu, 0x3505u, 0x3510u, 0x351Cu, 0x3528u, 0x3535u, 0x3544u, 0x3554u, 0x3568u,
    \\  0x4498u, 0x44ACu, 0x44BCu, 0x44CBu, 0x44D8u, 0x44E4u, 0x44F0u, 0x44FBu, 0x4405u, 0x4410u, 0x441Cu, 0x4428u, 0x4435u, 0x4444u, 0x4454u, 0x4468u,
    \\  0x5498u, 0x54ACu, 0x54BCu, 0x54CBu, 0x54D8u, 0x54E4u, 0x54F0u, 0x54FBu, 0x5405u, 0x5410u, 0x541Cu, 0x5428u, 0x5435u, 0x5444u, 0x5454u, 0x5468u,
    \\  0x6898u, 0x68ACu, 0x68BCu, 0x68CBu, 0x68D8u, 0x68E4u, 0x68F0u, 0x68FBu, 0x6805u, 0x6810u, 0x681Cu, 0x6828u, 0x6835u, 0x6844u, 0x6854u, 0x6868u,
    \\  0x8B8Bu, 0x8BA8u, 0x8BB7u, 0x8BC8u, 0x8BD6u, 0x8BE3u, 0x8BEFu, 0x8BFAu, 0x8B06u, 0x8B11u, 0x8B1Du, 0x8B2Au, 0x8B38u, 0x8B49u, 0x8B58u, 0x8B75u,
    \\  0xA88Bu, 0xA8A8u, 0xA8B7u, 0xA8C8u, 0xA8D6u, 0xA8E3u, 0xA8EFu, 0xA8FAu, 0xA806u, 0xA811u, 0xA81Du, 0xA82Au, 0xA838u, 0xA849u, 0xA858u, 0xA875u,
    \\  0xB78Bu, 0xB7A8u, 0xB7B7u, 0xB7C8u, 0xB7D6u, 0xB7E3u, 0xB7EFu, 0xB7FAu, 0xB706u, 0xB711u, 0xB71Du, 0xB72Au, 0xB738u, 0xB749u, 0xB758u, 0xB775u,
    \\  0xC88Bu, 0xC8A8u, 0xC8B7u, 0xC8C8u, 0xC8D6u, 0xC8E3u, 0xC8EFu, 0xC8FAu, 0xC806u, 0xC811u, 0xC81Du, 0xC82Au, 0xC838u, 0xC849u, 0xC858u, 0xC875u,
    \\  0xD68Bu, 0xD6A8u, 0xD6B7u, 0xD6C8u, 0xD6D6u, 0xD6E3u, 0xD6EFu, 0xD6FAu, 0xD606u, 0xD611u, 0xD61Du, 0xD62Au, 0xD638u, 0xD649u, 0xD658u, 0xD675u,
    \\  0xE38Bu, 0xE3A8u, 0xE3B7u, 0xE3C8u, 0xE3D6u, 0xE3E3u, 0xE3EFu, 0xE3FAu, 0xE306u, 0xE311u, 0xE31Du, 0xE32Au, 0xE338u, 0xE349u, 0xE358u, 0xE375u,
    \\  0xEF8Bu, 0xEFA8u, 0xEFB7u, 0xEFC8u, 0xEFD6u, 0xEFE3u, 0xEFEFu, 0xEFFAu, 0xEF06u, 0xEF11u, 0xEF1Du, 0xEF2Au, 0xEF38u, 0xEF49u, 0xEF58u, 0xEF75u,
    \\  0xFA8Bu, 0xFAA8u, 0xFAB7u, 0xFAC8u, 0xFAD6u, 0xFAE3u, 0xFAEFu, 0xFAFAu, 0xFA06u, 0xFA11u, 0xFA1Du, 0xFA2Au, 0xFA38u, 0xFA49u, 0xFA58u, 0xFA75u,
    \\  0x068Bu, 0x06A8u, 0x06B7u, 0x06C8u, 0x06D6u, 0x06E3u, 0x06EFu, 0x06FAu, 0x0606u, 0x0611u, 0x061Du, 0x062Au, 0x0638u, 0x0649u, 0x0658u, 0x0675u,
    \\  0x118Bu, 0x11A8u, 0x11B7u, 0x11C8u, 0x11D6u, 0x11E3u, 0x11EFu, 0x11FAu, 0x1106u, 0x1111u, 0x111Du, 0x112Au, 0x1138u, 0x1149u, 0x1158u, 0x1175u,
    \\  0x1D8Bu, 0x1DA8u, 0x1DB7u, 0x1DC8u, 0x1DD6u, 0x1DE3u, 0x1DEFu, 0x1DFAu, 0x1D06u, 0x1D11u, 0x1D1Du, 0x1D2Au, 0x1D38u, 0x1D49u, 0x1D58u, 0x1D75u,
    \\  0x2A8Bu, 0x2AA8u, 0x2AB7u, 0x2AC8u, 0x2AD6u, 0x2AE3u, 0x2AEFu, 0x2AFAu, 0x2A06u, 0x2A11u, 0x2A1Du, 0x2A2Au, 0x2A38u, 0x2A49u, 0x2A58u, 0x2A75u,
    \\  0x388Bu, 0x38A8u, 0x38B7u, 0x38C8u, 0x38D6u, 0x38E3u, 0x38EFu, 0x38FAu, 0x3806u, 0x3811u, 0x381Du, 0x382Au, 0x3838u, 0x3849u, 0x3858u, 0x3875u,
    \\  0x498Bu, 0x49A8u, 0x49B7u, 0x49C8u, 0x49D6u, 0x49E3u, 0x49EFu, 0x49FAu, 0x4906u, 0x4911u, 0x491Du, 0x492Au, 0x4938u, 0x4949u, 0x4958u, 0x4975u,
    \\  0x588Bu, 0x58A8u, 0x58B7u, 0x58C8u, 0x58D6u, 0x58E3u, 0x58EFu, 0x58FAu, 0x5806u, 0x5811u, 0x581Du, 0x582Au, 0x5838u, 0x5849u, 0x5858u, 0x5875u,
    \\  0x758Bu, 0x75A8u, 0x75B7u, 0x75C8u, 0x75D6u, 0x75E3u, 0x75EFu, 0x75FAu, 0x7506u, 0x7511u, 0x751Du, 0x752Au, 0x7538u, 0x7549u, 0x7558u, 0x7575u,
    \\  0x8181u, 0x81A5u, 0x81B5u, 0x81C6u, 0x81D4u, 0x81E1u, 0x81EEu, 0x81FAu, 0x8106u, 0x8112u, 0x811Fu, 0x812Cu, 0x813Au, 0x814Bu, 0x815Bu, 0x817Fu,
    \\  0xA581u, 0xA5A5u, 0xA5B5u, 0xA5C6u, 0xA5D4u, 0xA5E1u, 0xA5EEu, 0xA5FAu, 0xA506u, 0xA512u, 0xA51Fu, 0xA52Cu, 0xA53Au, 0xA54Bu, 0xA55Bu, 0xA57Fu,
    \\  0xB581u, 0xB5A5u, 0xB5B5u, 0xB5C6u, 0xB5D4u, 0xB5E1u, 0xB5EEu, 0xB5FAu, 0xB506u, 0xB512u, 0xB51Fu, 0xB52Cu, 0xB53Au, 0xB54Bu, 0xB55Bu, 0xB57Fu,
    \\  0xC681u, 0xC6A5u, 0xC6B5u, 0xC6C6u, 0xC6D4u, 0xC6E1u, 0xC6EEu, 0xC6FAu, 0xC606u, 0xC612u, 0xC61Fu, 0xC62Cu, 0xC63Au, 0xC64Bu, 0xC65Bu, 0xC67Fu,
    \\  0xD481u, 0xD4A5u, 0xD4B5u, 0xD4C6u, 0xD4D4u, 0xD4E1u, 0xD4EEu, 0xD4FAu, 0xD406u, 0xD412u, 0xD41Fu, 0xD42Cu, 0xD43Au, 0xD44Bu, 0xD45Bu, 0xD47Fu,
    \\  0xE181u, 0xE1A5u, 0xE1B5u, 0xE1C6u, 0xE1D4u, 0xE1E1u, 0xE1EEu, 0xE1FAu, 0xE106u, 0xE112u, 0xE11Fu, 0xE12Cu, 0xE13Au, 0xE14Bu, 0xE15Bu, 0xE17Fu,
    \\  0xEE81u, 0xEEA5u, 0xEEB5u, 0xEEC6u, 0xEED4u, 0xEEE1u, 0xEEEEu, 0xEEFAu, 0xEE06u, 0xEE12u, 0xEE1Fu, 0xEE2Cu, 0xEE3Au, 0xEE4Bu, 0xEE5Bu, 0xEE7Fu,
    \\  0xFA81u, 0xFAA5u, 0xFAB5u, 0xFAC6u, 0xFAD4u, 0xFAE1u, 0xFAEEu, 0xFAFAu, 0xFA06u, 0xFA12u, 0xFA1Fu, 0xFA2Cu, 0xFA3Au, 0xFA4Bu, 0xFA5Bu, 0xFA7Fu,
    \\  0x0681u, 0x06A5u, 0x06B5u, 0x06C6u, 0x06D4u, 0x06E1u, 0x06EEu, 0x06FAu, 0x0606u, 0x0612u, 0x061Fu, 0x062Cu, 0x063Au, 0x064Bu, 0x065Bu, 0x067Fu,
    \\  0x1281u, 0x12A5u, 0x12B5u, 0x12C6u, 0x12D4u, 0x12E1u, 0x12EEu, 0x12FAu, 0x1206u, 0x1212u, 0x121Fu, 0x122Cu, 0x123Au, 0x124Bu, 0x125Bu, 0x127Fu,
    \\  0x1F81u, 0x1FA5u, 0x1FB5u, 0x1FC6u, 0x1FD4u, 0x1FE1u, 0x1FEEu, 0x1FFAu, 0x1F06u, 0x1F12u, 0x1F1Fu, 0x1F2Cu, 0x1F3Au, 0x1F4Bu, 0x1F5Bu, 0x1F7Fu,
    \\  0x2C81u, 0x2CA5u, 0x2CB5u, 0x2CC6u, 0x2CD4u, 0x2CE1u, 0x2CEEu, 0x2CFAu, 0x2C06u, 0x2C12u, 0x2C1Fu, 0x2C2Cu, 0x2C3Au, 0x2C4Bu, 0x2C5Bu, 0x2C7Fu,
    \\  0x3A81u, 0x3AA5u, 0x3AB5u, 0x3AC6u, 0x3AD4u, 0x3AE1u, 0x3AEEu, 0x3AFAu, 0x3A06u, 0x3A12u, 0x3A1Fu, 0x3A2Cu, 0x3A3Au, 0x3A4Bu, 0x3A5Bu, 0x3A7Fu,
    \\  0x4B81u, 0x4BA5u, 0x4BB5u, 0x4BC6u, 0x4BD4u, 0x4BE1u, 0x4BEEu, 0x4BFAu, 0x4B06u, 0x4B12u, 0x4B1Fu, 0x4B2Cu, 0x4B3Au, 0x4B4Bu, 0x4B5Bu, 0x4B7Fu,
    \\  0x5B81u, 0x5BA5u, 0x5BB5u, 0x5BC6u, 0x5BD4u, 0x5BE1u, 0x5BEEu, 0x5BFAu, 0x5B06u, 0x5B12u, 0x5B1Fu, 0x5B2Cu, 0x5B3Au, 0x5B4Bu, 0x5B5Bu, 0x5B7Fu,
    \\  0x7F81u, 0x7FA5u, 0x7FB5u, 0x7FC6u, 0x7FD4u, 0x7FE1u, 0x7FEEu, 0x7FFAu, 0x7F06u, 0x7F12u, 0x7F1Fu, 0x7F2Cu, 0x7F3Au, 0x7F4Bu, 0x7F5Bu, 0x7F7Fu
    \\};
    \\inline uint h4_decode4_pair(uint m4_off, uint w16) {
    \\  return uint(HINT4_LUT_G16_PAIR[m4_off | (w16 & 0xFFu)])
    \\       | (uint(HINT4_LUT_G16_PAIR[m4_off | ((w16 >> 8) & 0xFFu)]) << 16);
    \\}
    \\
;

pub const HINT4_LUT_G16 = [16][16]i8{
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ -42, -32, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ -48, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ -60, -45, -35, -28, -21, -14, -9, -3, 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ -66, -50, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ -72, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ -78, -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ -83, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ -90, -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ -94, -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127 },
};

pub const HINT4_LUT_G32 = [16][16]i8{
    .{ -56, -42, -33, -26, -19, -13, -8, -3, 3, 8, 13, 19, 26, 33, 42, 56 },
    .{ -61, -46, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 46, 61 },
    .{ -65, -49, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 49, 65 },
    .{ -70, -53, -42, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 42, 53, 70 },
    .{ -74, -57, -44, -34, -26, -18, -11, -4, 4, 11, 18, 26, 34, 44, 57, 74 },
    .{ -80, -60, -47, -37, -27, -19, -11, -4, 4, 11, 19, 27, 37, 47, 60, 80 },
    .{ -82, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 82 },
    .{ -89, -67, -53, -41, -31, -21, -13, -4, 4, 13, 21, 31, 41, 53, 67, 89 },
    .{ -92, -71, -56, -43, -32, -23, -13, -4, 4, 13, 23, 32, 43, 56, 71, 92 },
    .{ -98, -75, -58, -45, -34, -24, -14, -5, 5, 14, 24, 34, 45, 58, 75, 98 },
    .{ -103, -78, -61, -47, -36, -25, -15, -5, 5, 15, 25, 36, 47, 61, 78, 103 },
    .{ -108, -82, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 82, 108 },
    .{ -111, -88, -67, -52, -39, -27, -16, -5, 5, 16, 27, 39, 52, 67, 88, 111 },
    .{ -127, -83, -68, -54, -41, -28, -17, -6, 6, 17, 28, 41, 54, 68, 83, 127 },
    .{ -116, -92, -72, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 72, 92, 116 },
    .{ -127, -97, -73, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 73, 97, 127 },
};

pub const HINT4_LUT_G16_M8 = [256][16]i8{
    .{ -20, -15, -12, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 12, 15, 20 }, // m=0
    .{ -21, -16, -12, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 12, 16, 21 }, // m=1
    .{ -21, -16, -13, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 13, 16, 21 }, // m=2
    .{ -22, -16, -13, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 13, 16, 22 }, // m=3
    .{ -22, -17, -13, -10, -8, -5, -3, -1, 1, 3, 5, 8, 10, 13, 17, 22 }, // m=4
    .{ -22, -17, -13, -10, -8, -5, -3, -1, 1, 3, 5, 8, 10, 13, 17, 22 }, // m=5
    .{ -23, -17, -14, -10, -8, -5, -3, -1, 1, 3, 5, 8, 10, 14, 17, 23 }, // m=6
    .{ -23, -18, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 11, 14, 18, 23 }, // m=7
    .{ -24, -18, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 11, 14, 18, 24 }, // m=8
    .{ -24, -18, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 11, 14, 18, 24 }, // m=9
    .{ -25, -17, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 10, 15, 19, 25 }, // m=10
    .{ -25, -19, -15, -11, -9, -6, -4, -1, 1, 4, 6, 9, 11, 15, 19, 25 }, // m=11
    .{ -25, -19, -15, -12, -9, -6, -4, -1, 1, 4, 6, 9, 12, 15, 19, 25 }, // m=12
    .{ -26, -20, -15, -12, -9, -7, -4, -1, 1, 4, 6, 9, 12, 15, 20, 26 }, // m=13
    .{ -26, -20, -15, -12, -9, -6, -4, -1, 1, 4, 6, 9, 12, 15, 20, 26 }, // m=14
    .{ -26, -20, -16, -13, -10, -6, -3, -1, 2, 4, 7, 8, 11, 17, 20, 28 }, // m=15
    .{ -27, -20, -16, -12, -9, -6, -4, -1, 1, 4, 6, 9, 12, 16, 20, 27 }, // m=16
    .{ -26, -21, -16, -14, -10, -6, -4, -2, 1, 3, 7, 10, 14, 16, 21, 27 }, // m=17
    .{ -29, -21, -15, -13, -10, -7, -3, -1, 1, 5, 7, 10, 13, 15, 21, 28 }, // m=18
    .{ -27, -21, -17, -13, -10, -7, -4, -1, 1, 4, 7, 10, 13, 17, 21, 29 }, // m=19
    .{ -29, -22, -17, -13, -10, -7, -4, -1, 1, 4, 7, 10, 13, 17, 22, 29 }, // m=20
    .{ -29, -22, -17, -13, -10, -7, -4, -1, 1, 4, 7, 10, 13, 17, 22, 29 }, // m=21
    .{ -30, -22, -17, -14, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 22, 30 }, // m=22
    .{ -30, -23, -18, -15, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 24, 30 }, // m=23
    .{ -30, -24, -19, -14, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 23, 28 }, // m=24
    .{ -33, -23, -18, -14, -11, -7, -4, -1, 1, 4, 7, 11, 14, 18, 23, 31 }, // m=25
    .{ -31, -24, -18, -14, -11, -7, -4, -1, 1, 4, 8, 11, 14, 18, 25, 31 }, // m=26
    .{ -32, -24, -19, -15, -11, -8, -4, -1, 1, 4, 8, 11, 15, 19, 24, 32 }, // m=27
    .{ -32, -24, -19, -16, -11, -8, -5, -2, 2, 5, 8, 11, 15, 19, 24, 32 }, // m=28
    .{ -32, -26, -19, -15, -11, -8, -5, -2, 2, 5, 8, 11, 15, 19, 27, 32 }, // m=29
    .{ -33, -25, -19, -15, -11, -8, -5, -2, 1, 5, 8, 11, 15, 18, 25, 34 }, // m=30
    .{ -33, -25, -20, -15, -11, -8, -5, -2, 2, 5, 8, 11, 15, 20, 25, 33 }, // m=31
    .{ -34, -26, -20, -15, -12, -8, -5, -2, 2, 5, 8, 12, 15, 20, 26, 34 }, // m=32
    .{ -34, -26, -20, -16, -12, -8, -5, -2, 2, 5, 8, 12, 16, 20, 26, 34 }, // m=33
    .{ -35, -26, -19, -16, -12, -8, -5, -2, 2, 5, 8, 12, 15, 19, 26, 37 }, // m=34
    .{ -35, -26, -21, -16, -12, -8, -5, -2, 2, 5, 8, 12, 16, 22, 26, 35 }, // m=35
    .{ -35, -30, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 35 }, // m=36
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 39 }, // m=37
    .{ -36, -27, -21, -17, -12, -9, -5, -2, 2, 5, 9, 12, 17, 21, 27, 36 }, // m=38
    .{ -37, -28, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 28, 37 }, // m=39
    .{ -37, -28, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 28, 37 }, // m=40
    .{ -37, -28, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 28, 37 }, // m=41
    .{ -38, -29, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 29, 38 }, // m=42
    .{ -38, -29, -24, -18, -13, -9, -5, -2, 2, 5, 9, 13, 18, 23, 29, 36 }, // m=43
    .{ -41, -28, -23, -18, -13, -9, -6, -2, 2, 6, 9, 13, 18, 23, 29, 39 }, // m=44
    .{ -36, -30, -23, -18, -14, -9, -6, -2, 2, 6, 9, 14, 18, 23, 30, 39 }, // m=45
    .{ -40, -30, -23, -18, -14, -10, -6, -2, 2, 6, 10, 14, 18, 23, 30, 40 }, // m=46
    .{ -40, -30, -25, -18, -14, -10, -6, -2, 2, 6, 10, 14, 18, 25, 30, 40 }, // m=47
    .{ -39, -32, -24, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 24, 32, 39 }, // m=48
    .{ -41, -31, -24, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 24, 31, 45 }, // m=49
    .{ -44, -31, -24, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 24, 31, 39 }, // m=50
    .{ -42, -32, -27, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 }, // m=51
    .{ -42, -32, -25, -19, -15, -10, -6, -2, 2, 6, 10, 15, 19, 25, 32, 42 }, // m=52
    .{ -41, -32, -25, -20, -15, -10, -6, -2, 2, 6, 10, 15, 20, 25, 32, 41 }, // m=53
    .{ -44, -31, -25, -20, -15, -10, -6, -2, 2, 6, 10, 15, 20, 25, 32, 44 }, // m=54
    .{ -41, -34, -26, -20, -15, -10, -6, -2, 2, 6, 10, 15, 20, 26, 34, 43 }, // m=55
    .{ -44, -33, -26, -20, -15, -11, -6, -2, 2, 6, 11, 15, 20, 26, 33, 44 }, // m=56
    .{ -44, -33, -26, -20, -15, -11, -6, -2, 2, 6, 11, 15, 20, 26, 33, 44 }, // m=57
    .{ -45, -34, -26, -20, -15, -11, -6, -2, 2, 6, 11, 15, 20, 26, 34, 49 }, // m=58
    .{ -45, -34, -27, -21, -16, -11, -6, -2, 2, 6, 11, 16, 21, 27, 34, 45 }, // m=59
    .{ -45, -34, -27, -21, -16, -11, -6, -2, 2, 6, 11, 16, 21, 27, 34, 45 }, // m=60
    .{ -46, -35, -27, -21, -16, -11, -7, -2, 2, 7, 11, 16, 21, 27, 38, 46 }, // m=61
    .{ -46, -38, -27, -21, -16, -11, -7, -2, 2, 7, 11, 16, 21, 27, 35, 46 }, // m=62
    .{ -47, -34, -28, -21, -16, -11, -7, -2, 2, 7, 11, 16, 21, 28, 34, 47 }, // m=63
    .{ -46, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 23, 28, 36, 43 }, // m=64
    .{ -54, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 49 }, // m=65
    .{ -48, -36, -28, -22, -17, -12, -7, -2, 2, 7, 12, 17, 22, 28, 34, 48 }, // m=66
    .{ -47, -38, -30, -22, -17, -12, -7, -2, 2, 7, 12, 17, 22, 30, 38, 46 }, // m=67
    .{ -48, -37, -29, -21, -17, -12, -7, -2, 2, 7, 12, 17, 21, 29, 37, 53 }, // m=68
    .{ -45, -37, -29, -24, -17, -12, -7, -2, 2, 7, 12, 17, 24, 29, 37, 49 }, // m=69
    .{ -50, -38, -28, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 28, 38, 50 }, // m=70
    .{ -50, -38, -32, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 32, 38, 47 }, // m=71
    .{ -50, -38, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 38, 50 }, // m=72
    .{ -51, -40, -30, -23, -18, -12, -7, -2, 2, 7, 12, 18, 22, 30, 42, 51 }, // m=73
    .{ -49, -41, -30, -25, -18, -12, -7, -2, 2, 7, 12, 18, 25, 30, 39, 49 }, // m=74
    .{ -52, -38, -33, -24, -18, -12, -7, -2, 2, 7, 12, 18, 24, 31, 38, 52 }, // m=75
    .{ -52, -37, -31, -24, -18, -13, -7, -2, 2, 7, 13, 18, 24, 31, 37, 52 }, // m=76
    .{ -53, -40, -31, -24, -18, -13, -7, -2, 2, 7, 13, 18, 24, 31, 44, 53 }, // m=77
    .{ -53, -40, -31, -24, -18, -13, -8, -2, 2, 8, 13, 18, 24, 31, 40, 53 }, // m=78
    .{ -55, -40, -33, -25, -18, -13, -8, -3, 3, 8, 13, 18, 25, 33, 40, 49 }, // m=79
    .{ -52, -44, -32, -25, -19, -13, -8, -3, 3, 8, 13, 20, 25, 32, 41, 52 }, // m=80
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 }, // m=81
    .{ -56, -39, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 39, 56 }, // m=82
    .{ -50, -42, -35, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 35, 42, 53 }, // m=83
    .{ -55, -42, -33, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 33, 42, 55 }, // m=84
    .{ -61, -41, -33, -26, -19, -13, -8, -3, 3, 8, 13, 19, 26, 33, 41, 59 }, // m=85
    .{ -54, -45, -33, -26, -19, -14, -8, -3, 3, 8, 14, 19, 26, 33, 45, 54 }, // m=86
    .{ -57, -42, -36, -26, -20, -14, -8, -3, 3, 8, 14, 20, 26, 34, 41, 57 }, // m=87
    .{ -57, -43, -34, -26, -20, -14, -8, -3, 3, 8, 14, 20, 26, 34, 43, 57 }, // m=88
    .{ -58, -44, -33, -25, -20, -14, -8, -3, 3, 8, 14, 20, 25, 33, 44, 64 }, // m=89
    .{ -58, -44, -33, -28, -20, -14, -8, -3, 3, 8, 14, 20, 28, 33, 44, 58 }, // m=90
    .{ -55, -44, -36, -27, -20, -14, -8, -3, 3, 8, 14, 20, 27, 37, 44, 56 }, // m=91
    .{ -59, -47, -35, -27, -19, -14, -8, -3, 3, 8, 14, 19, 27, 35, 50, 59 }, // m=92
    .{ -59, -45, -35, -27, -20, -14, -8, -3, 3, 8, 14, 20, 27, 35, 45, 59 }, // m=93
    .{ -67, -45, -35, -27, -21, -14, -8, -3, 3, 8, 14, 21, 27, 35, 42, 61 }, // m=94
    .{ -60, -44, -37, -29, -21, -14, -9, -3, 3, 9, 14, 21, 29, 37, 44, 60 }, // m=95
    .{ -57, -48, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 48, 57 }, // m=96
    .{ -63, -43, -34, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 35, 46, 67 }, // m=97
    .{ -61, -51, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 44, 61 }, // m=98
    .{ -62, -47, -39, -27, -21, -15, -9, -3, 3, 9, 15, 21, 27, 37, 47, 62 }, // m=99
    .{ -61, -47, -37, -31, -21, -15, -9, -3, 3, 9, 15, 21, 31, 37, 47, 57 }, // m=100
    .{ -64, -45, -37, -29, -22, -15, -9, -3, 3, 9, 15, 23, 29, 37, 45, 64 }, // m=101
    .{ -62, -50, -36, -29, -22, -15, -9, -3, 3, 9, 15, 22, 29, 36, 50, 62 }, // m=102
    .{ -58, -48, -40, -29, -22, -15, -9, -3, 3, 9, 15, 22, 29, 40, 48, 59 }, // m=103
    .{ -71, -47, -38, -28, -22, -15, -9, -3, 3, 9, 15, 22, 28, 38, 47, 69 }, // m=104
    .{ -62, -54, -38, -31, -22, -15, -9, -3, 3, 9, 15, 22, 31, 38, 51, 62 }, // m=105
    .{ -67, -49, -37, -30, -22, -16, -9, -3, 3, 9, 16, 22, 30, 37, 49, 67 }, // m=106
    .{ -65, -48, -40, -30, -22, -16, -9, -3, 3, 9, 16, 22, 30, 41, 48, 63 }, // m=107
    .{ -66, -50, -39, -30, -25, -16, -9, -3, 3, 9, 16, 25, 30, 39, 50, 66 }, // m=108
    .{ -66, -50, -39, -28, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 }, // m=109
    .{ -66, -50, -39, -33, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 }, // m=110
    .{ -71, -51, -40, -31, -23, -16, -8, -3, 3, 8, 16, 23, 33, 40, 51, 61 }, // m=111
    .{ -60, -51, -40, -31, -23, -16, -11, -3, 3, 11, 16, 23, 31, 40, 51, 64 }, // m=112
    .{ -72, -49, -39, -31, -23, -16, -10, -3, 3, 10, 16, 23, 31, 39, 49, 75 }, // m=113
    .{ -68, -51, -40, -31, -23, -16, -10, -3, 3, 10, 16, 23, 31, 40, 51, 68 }, // m=114
    .{ -63, -52, -42, -31, -24, -16, -10, -3, 3, 10, 16, 24, 31, 42, 55, 65 }, // m=115
    .{ -69, -50, -41, -34, -24, -18, -10, -3, 3, 10, 17, 24, 33, 41, 50, 69 }, // m=116
    .{ -69, -52, -41, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 41, 52, 69 }, // m=117
    .{ -70, -57, -39, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 39, 55, 70 }, // m=118
    .{ -65, -53, -44, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 44, 53, 63 }, // m=119
    .{ -76, -51, -42, -31, -24, -17, -10, -3, 3, 10, 17, 24, 31, 42, 51, 74 }, // m=120
    .{ -65, -55, -42, -34, -23, -17, -10, -3, 3, 10, 17, 23, 34, 42, 57, 68 }, // m=121
    .{ -69, -54, -42, -35, -27, -17, -10, -3, 3, 10, 17, 27, 33, 42, 54, 68 }, // m=122
    .{ -72, -52, -45, -33, -26, -17, -10, -3, 3, 10, 17, 25, 33, 45, 52, 72 }, // m=123
    .{ -68, -57, -45, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 45, 57, 68 }, // m=124
    .{ -79, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 32, 43, 55, 83 }, // m=125
    .{ -73, -53, -43, -36, -25, -18, -10, -3, 3, 10, 18, 25, 34, 43, 53, 78 }, // m=126
    .{ -72, -58, -43, -36, -25, -18, -10, -3, 3, 10, 18, 25, 34, 43, 60, 72 }, // m=127
    .{ -69, -55, -43, -31, -24, -16, -9, -5, 0, 9, 16, 28, 36, 42, 56, 79 }, // m=128
    .{ -83, -54, -47, -34, -25, -19, -12, -5, 4, 10, 20, 27, 34, 44, 57, 74 }, // m=129
    .{ -79, -54, -42, -32, -25, -17, -11, -1, 4, 10, 19, 25, 37, 46, 54, 70 }, // m=130
    .{ -75, -62, -47, -35, -24, -17, -9, -1, 6, 12, 18, 26, 33, 44, 56, 70 }, // m=131
    .{ -71, -60, -48, -37, -24, -17, -10, -4, 5, 11, 18, 24, 36, 47, 58, 73 }, // m=132
    .{ -76, -60, -42, -33, -27, -18, -8, -2, 5, 11, 16, 28, 35, 42, 53, 76 }, // m=133
    .{ -72, -60, -44, -32, -25, -19, -10, -4, 1, 8, 19, 25, 36, 44, 56, 74 }, // m=134
    .{ -78, -56, -46, -36, -25, -16, -11, -3, 4, 12, 18, 27, 35, 46, 63, 74 }, // m=135
    .{ -77, -58, -47, -38, -30, -20, -11, -5, 3, 14, 21, 26, 32, 47, 55, 76 }, // m=136
    .{ -78, -56, -49, -35, -28, -21, -9, -2, 4, 14, 20, 30, 39, 47, 57, 76 }, // m=137
    .{ -78, -61, -44, -34, -28, -20, -14, -6, 3, 14, 22, 28, 37, 46, 55, 77 }, // m=138
    .{ -72, -60, -48, -38, -27, -21, -8, -1, 4, 11, 21, 27, 36, 45, 59, 80 }, // m=139
    .{ -84, -65, -45, -37, -26, -20, -11, -5, 3, 12, 18, 28, 38, 46, 57, 79 }, // m=140
    .{ -74, -57, -46, -37, -30, -19, -12, -3, 6, 12, 21, 28, 36, 49, 62, 82 }, // m=141
    .{ -74, -63, -48, -34, -28, -21, -10, -2, 6, 13, 19, 25, 39, 46, 62, 82 }, // m=142
    .{ -76, -65, -44, -36, -28, -17, -9, -4, 2, 11, 18, 26, 35, 45, 65, 79 }, // m=143
    .{ -84, -63, -49, -38, -29, -16, -8, -1, 6, 11, 17, 26, 34, 51, 59, 80 }, // m=144
    .{ -83, -58, -50, -37, -25, -18, -9, -1, 6, 14, 20, 29, 39, 47, 64, 85 }, // m=145
    .{ -82, -63, -46, -36, -30, -23, -14, -4, 2, 12, 20, 31, 39, 46, 64, 83 }, // m=146
    .{ -82, -61, -49, -37, -30, -19, -9, -1, 4, 11, 21, 28, 40, 48, 60, 74 }, // m=147
    .{ -79, -67, -50, -35, -26, -18, -12, -6, 6, 13, 22, 28, 36, 50, 60, 83 }, // m=148
    .{ -90, -64, -52, -35, -27, -20, -13, -3, 3, 12, 18, 27, 38, 46, 64, 77 }, // m=149
    .{ -88, -60, -47, -36, -26, -18, -11, -4, 7, 15, 21, 31, 40, 52, 66, 81 }, // m=150
    .{ -79, -60, -50, -41, -31, -23, -13, -7, 2, 10, 20, 27, 41, 48, 67, 82 }, // m=151
    .{ -83, -68, -51, -38, -32, -22, -15, -6, 1, 9, 20, 28, 39, 54, 67, 81 }, // m=152
    .{ -80, -61, -50, -39, -31, -19, -14, -6, 6, 13, 19, 26, 37, 52, 64, 89 }, // m=153
    .{ -78, -62, -53, -42, -28, -21, -11, -5, 2, 9, 19, 30, 36, 52, 63, 84 }, // m=154
    .{ -84, -60, -50, -37, -30, -23, -10, -2, 6, 15, 20, 27, 40, 52, 62, 86 }, // m=155
    .{ -90, -64, -49, -42, -30, -20, -13, -3, 7, 14, 22, 32, 39, 50, 60, 88 }, // m=156
    .{ -90, -61, -51, -38, -32, -23, -13, -7, 4, 13, 22, 28, 38, 51, 66, 91 }, // m=157
    .{ -79, -67, -53, -42, -27, -20, -10, -3, 4, 10, 21, 29, 41, 48, 61, 90 }, // m=158
    .{ -86, -64, -51, -41, -31, -22, -11, -4, 3, 10, 21, 28, 38, 50, 72, 87 }, // m=159
    .{ -86, -70, -53, -38, -28, -20, -11, -5, 2, 9, 19, 32, 43, 49, 66, 81 }, // m=160
    .{ -84, -70, -51, -43, -28, -18, -11, -5, 5, 12, 23, 32, 40, 53, 68, 84 }, // m=161
    .{ -95, -67, -54, -37, -28, -21, -14, -3, 4, 10, 22, 30, 37, 54, 67, 90 }, // m=162
    .{ -86, -66, -53, -42, -30, -24, -15, -4, 7, 15, 23, 29, 39, 49, 72, 89 }, // m=163
    .{ -96, -64, -50, -38, -31, -23, -12, -6, 1, 13, 21, 30, 38, 55, 66, 97 }, // m=164
    .{ -88, -64, -51, -40, -33, -19, -12, -5, 3, 12, 19, 29, 44, 55, 69, 91 }, // m=165
    .{ -95, -66, -55, -41, -33, -23, -14, -5, 4, 10, 21, 33, 41, 53, 63, 85 }, // m=166
    .{ -84, -68, -57, -39, -29, -23, -16, -3, 3, 15, 22, 30, 43, 50, 63, 94 }, // m=167
    .{ -81, -66, -57, -44, -32, -21, -10, -2, 5, 14, 21, 28, 42, 51, 70, 97 }, // m=168
    .{ -97, -72, -56, -44, -31, -21, -10, -3, 7, 15, 23, 30, 42, 58, 71, 85 }, // m=169
    .{ -88, -67, -56, -45, -34, -22, -15, -7, 1, 12, 21, 31, 42, 56, 67, 90 }, // m=170
    .{ -90, -74, -49, -39, -31, -20, -13, -1, 5, 11, 19, 31, 44, 52, 70, 87 }, // m=171
    .{ -93, -75, -51, -42, -30, -24, -15, -6, 4, 16, 23, 32, 45, 53, 65, 93 }, // m=172
    .{ -86, -72, -57, -43, -30, -23, -11, -4, 5, 14, 22, 32, 46, 54, 73, 95 }, // m=173
    .{ -95, -66, -56, -45, -34, -25, -14, -7, 4, 16, 25, 34, 41, 52, 72, 96 }, // m=174
    .{ -90, -75, -52, -43, -32, -22, -13, -1, 6, 12, 24, 31, 42, 56, 76, 89 }, // m=175
    .{ -94, -73, -53, -43, -30, -21, -13, -2, 6, 15, 26, 34, 45, 57, 67, 103 }, // m=176
    .{ -93, -69, -52, -41, -34, -24, -14, -6, 1, 15, 25, 31, 42, 60, 73, 95 }, // m=177
    .{ -89, -73, -53, -41, -32, -25, -14, -5, 2, 10, 21, 36, 44, 58, 72, 99 }, // m=178
    .{ -104, -76, -55, -42, -33, -22, -12, -3, 6, 16, 22, 32, 42, 55, 66, 96 }, // m=179
    .{ -100, -69, -55, -45, -33, -22, -15, -6, 1, 14, 23, 33, 41, 53, 74, 105 }, // m=180
    .{ -93, -78, -56, -41, -31, -23, -14, -6, 2, 15, 23, 33, 47, 59, 78, 91 }, // m=181
    .{ -92, -73, -58, -45, -36, -20, -13, -6, 8, 14, 20, 33, 41, 57, 77, 91 }, // m=182
    .{ -93, -70, -58, -47, -36, -25, -16, -2, 5, 12, 25, 33, 47, 59, 78, 96 }, // m=183
    .{ -110, -74, -59, -43, -34, -23, -12, -4, 2, 14, 23, 35, 46, 61, 72, 88 }, // m=184
    .{ -101, -73, -59, -46, -36, -21, -11, -5, 4, 13, 20, 36, 48, 58, 68, 94 }, // m=185
    .{ -102, -68, -56, -46, -35, -23, -16, -3, 8, 16, 26, 35, 47, 55, 77, 92 }, // m=186
    .{ -93, -70, -61, -44, -34, -24, -12, -4, 7, 15, 22, 35, 44, 57, 68, 97 }, // m=187
    .{ -100, -78, -58, -46, -36, -24, -14, -2, 5, 13, 23, 33, 49, 58, 70, 100 }, // m=188
    .{ -97, -72, -61, -43, -32, -25, -15, -7, 4, 17, 24, 34, 49, 61, 71, 88 }, // m=189
    .{ -102, -72, -61, -47, -34, -24, -17, -7, 7, 13, 22, 36, 46, 62, 72, 100 }, // m=190
    .{ -96, -72, -58, -46, -33, -25, -13, -5, 4, 12, 24, 34, 46, 60, 80, 111 }, // m=191
    .{ -97, -82, -64, -44, -34, -22, -14, -5, 3, 11, 22, 36, 47, 58, 74, 102 }, // m=192
    .{ -102, -78, -63, -45, -32, -25, -15, -5, 3, 14, 27, 36, 44, 58, 71, 109 }, // m=193
    .{ -95, -78, -57, -48, -37, -26, -15, -8, 6, 13, 27, 37, 46, 61, 80, 95 }, // m=194
    .{ -101, -80, -64, -48, -31, -22, -15, -5, 7, 17, 22, 33, 48, 61, 79, 104 }, // m=195
    .{ -103, -74, -64, -48, -37, -27, -12, -5, 2, 14, 22, 32, 46, 61, 73, 103 }, // m=196
    .{ -103, -84, -59, -50, -36, -27, -13, -5, 8, 18, 24, 32, 43, 59, 77, 100 }, // m=197
    .{ -96, -78, -60, -50, -39, -25, -17, -7, 2, 13, 27, 38, 47, 59, 78, 104 }, // m=198
    .{ -107, -79, -58, -49, -36, -23, -14, -6, 6, 17, 24, 39, 51, 62, 75, 94 }, // m=199
    .{ -119, -78, -59, -47, -37, -23, -13, -7, 2, 16, 23, 39, 46, 57, 77, 103 }, // m=200
    .{ -105, -84, -58, -46, -35, -22, -12, -2, 6, 16, 27, 37, 50, 63, 77, 104 }, // m=201
    .{ -112, -72, -58, -47, -34, -26, -16, -5, 3, 12, 24, 38, 46, 63, 81, 101 }, // m=202
    .{ -103, -78, -58, -46, -39, -26, -16, -8, 3, 12, 25, 34, 46, 61, 87, 105 }, // m=203
    .{ -112, -76, -66, -51, -37, -22, -13, -4, 4, 16, 23, 35, 48, 60, 77, 114 }, // m=204
    .{ -100, -82, -66, -52, -40, -25, -17, -4, 6, 14, 23, 35, 51, 66, 82, 98 }, // m=205
    .{ -101, -76, -64, -53, -38, -24, -15, -8, 8, 15, 25, 34, 50, 63, 76, 109 }, // m=206
    .{ -103, -87, -67, -51, -34, -24, -13, -3, 8, 16, 27, 38, 48, 61, 84, 112 }, // m=207
    .{ -100, -85, -60, -47, -34, -25, -17, -4, 4, 14, 26, 39, 47, 67, 78, 107 }, // m=208
    .{ -111, -86, -65, -46, -37, -25, -17, -7, 8, 17, 26, 35, 53, 64, 74, 111 }, // m=209
    .{ -112, -82, -67, -51, -36, -27, -16, -8, 3, 13, 27, 35, 46, 60, 86, 99 }, // m=210
    .{ -107, -82, -64, -52, -38, -24, -12, -2, 6, 13, 23, 38, 50, 64, 82, 105 }, // m=211
    .{ -110, -93, -60, -46, -36, -26, -13, -3, 4, 12, 28, 39, 50, 69, 87, 113 }, // m=212
    .{ -115, -88, -65, -50, -40, -27, -16, -3, 7, 14, 24, 35, 48, 67, 80, 109 }, // m=213
    .{ -107, -83, -63, -46, -35, -27, -17, -8, 7, 15, 23, 36, 48, 60, 78, 119 }, // m=214
    .{ -114, -75, -64, -50, -38, -26, -14, -5, 6, 16, 28, 40, 53, 66, 78, 112 }, // m=215
    .{ -105, -83, -66, -54, -38, -26, -14, -5, 3, 14, 27, 39, 54, 69, 85, 106 }, // m=216
    .{ -107, -75, -64, -49, -40, -28, -18, -7, 7, 15, 28, 38, 49, 69, 81, 102 }, // m=217
    .{ -119, -90, -62, -48, -37, -24, -15, -8, 2, 14, 25, 36, 52, 69, 80, 121 }, // m=218
    .{ -107, -93, -66, -52, -38, -29, -16, -5, 5, 19, 30, 38, 53, 63, 76, 108 }, // m=219
    .{ -101, -84, -66, -50, -39, -27, -15, -7, 8, 17, 28, 43, 55, 70, 88, 105 }, // m=220
    .{ -109, -80, -70, -53, -36, -25, -18, -8, 5, 19, 27, 37, 52, 67, 88, 115 }, // m=221
    .{ -108, -83, -67, -55, -41, -30, -18, -7, 7, 15, 29, 38, 54, 63, 89, 111 }, // m=222
    .{ -116, -89, -68, -48, -37, -29, -18, -8, 2, 15, 29, 42, 54, 64, 82, 109 }, // m=223
    .{ -120, -75, -63, -53, -41, -24, -15, -2, 5, 15, 24, 41, 52, 66, 86, 114 }, // m=224
    .{ -107, -87, -71, -52, -37, -25, -15, -7, 4, 17, 30, 41, 55, 64, 86, 123 }, // m=225
    .{ -117, -83, -71, -57, -42, -25, -14, -7, 4, 13, 29, 39, 50, 71, 90, 105 }, // m=226
    .{ -116, -80, -69, -52, -37, -30, -16, -2, 8, 17, 30, 40, 53, 71, 89, 116 }, // m=227
    .{ -115, -81, -68, -57, -37, -26, -17, -6, 6, 18, 29, 43, 50, 74, 88, 114 }, // m=228
    .{ -127, -88, -71, -49, -40, -25, -15, -6, 4, 19, 29, 39, 55, 68, 84, 119 }, // m=229
    .{ -127, -86, -67, -54, -42, -29, -20, -5, 5, 14, 25, 37, 56, 69, 80, 117 }, // m=230
    .{ -114, -84, -70, -51, -40, -30, -17, -7, 4, 15, 26, 38, 54, 73, 95, 111 }, // m=231
    .{ -111, -94, -73, -50, -38, -30, -19, -9, 9, 18, 26, 42, 53, 69, 89, 116 }, // m=232
    .{ -117, -96, -68, -55, -38, -27, -14, -6, 7, 16, 31, 43, 58, 71, 91, 112 }, // m=233
    .{ -122, -89, -73, -58, -41, -25, -18, -8, 8, 16, 28, 37, 49, 68, 91, 120 }, // m=234
    .{ -121, -85, -75, -51, -41, -25, -15, -7, 8, 17, 32, 42, 53, 73, 87, 118 }, // m=235
    .{ -111, -91, -67, -58, -42, -32, -15, -6, 4, 14, 31, 39, 58, 70, 83, 113 }, // m=236
    .{ -119, -97, -74, -48, -38, -28, -15, -6, 7, 18, 28, 38, 55, 66, 85, 127 }, // m=237
    .{ -118, -87, -74, -54, -39, -30, -14, -6, 5, 14, 30, 39, 59, 68, 80, 119 }, // m=238
    .{ -119, -87, -74, -59, -43, -31, -15, -3, 5, 16, 28, 40, 52, 65, 92, 123 }, // m=239
    .{ -120, -89, -74, -55, -41, -28, -20, -9, 7, 16, 26, 43, 57, 76, 90, 127 }, // m=240
    .{ -112, -90, -67, -56, -44, -32, -20, -3, 5, 14, 26, 38, 55, 73, 89, 127 }, // m=241
    .{ -118, -89, -74, -56, -41, -31, -18, -9, 4, 19, 28, 45, 58, 67, 106, 127 }, // m=242
    .{ -112, -96, -67, -57, -43, -29, -19, -9, 8, 17, 31, 40, 52, 75, 93, 127 }, // m=243
    .{ -127, -89, -66, -52, -38, -27, -15, -3, 9, 20, 29, 42, 52, 63, 97, 119 }, // m=244
    .{ -127, -79, -65, -51, -40, -30, -16, -6, 3, 16, 31, 42, 59, 76, 90, 127 }, // m=245
    .{ -127, -96, -70, -59, -44, -31, -17, -4, 9, 20, 33, 46, 61, 74, 86, 116 }, // m=246
    .{ -127, -88, -74, -61, -43, -27, -15, -8, 5, 18, 30, 46, 56, 73, 86, 120 }, // m=247
    .{ -127, -89, -77, -56, -44, -33, -20, -8, 5, 15, 32, 43, 60, 69, 105, 124 }, // m=248
    .{ -117, -102, -65, -55, -40, -30, -18, -4, 5, 21, 33, 44, 59, 74, 95, 127 }, // m=249
    .{ -123, -102, -71, -53, -42, -31, -16, -4, 7, 17, 30, 44, 55, 82, 100, 122 }, // m=250
    .{ -127, -91, -71, -60, -43, -30, -16, -6, 7, 15, 27, 41, 52, 78, 94, 118 }, // m=251
    .{ -127, -94, -80, -55, -42, -27, -19, -3, 7, 20, 32, 41, 54, 79, 95, 127 }, // m=252
    .{ -127, -92, -79, -56, -47, -29, -19, -6, 5, 16, 26, 44, 62, 74, 94, 118 }, // m=253
    .{ -127, -100, -79, -54, -38, -27, -17, -7, 8, 16, 28, 42, 58, 70, 101, 127 }, // m=254
    .{ -119, -94, -77, -61, -47, -31, -17, -7, 9, 19, 30, 43, 59, 69, 101, 127 }, // m=255
};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
const GemvH4CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, batch_topk: bool, rows_sg: c_int, gs: c_int, n_lut: u32, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4CfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, rows_sg: c_int, gs: c_int, n_lut: u32, with_shared: bool, inline_act_rot: u8, act_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1SwigluH4CfgKey = struct { total_pairs: c_int, inter: c_int, k: c_int, topk: c_int, gs: c_int, n_lut: u32, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const UnpackH4CfgKey = struct { e: c_int, n: c_int, k: c_int, row_off: c_int, gs: c_int, n_lut: u32, with_dep: bool, unpack_mode: u8, tg_stage: bool, v3_shuf: bool, unpack_v4: u8 };
const GroupedH4CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, apply_score: bool, gs: c_int, n_lut: u32, max_u: c_int, s2_iters: c_int, reuse_variant: u8 = 0, x_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GroupedH4S1SharedCfgKey = struct { m_rows: c_int, total_pairs: c_int, n: c_int, k: c_int, topk: c_int, max_u: c_int, fix57: bool, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GroupedH4S2SharedCfgKey = struct { m_rows: c_int, total_pairs: c_int, n: c_int, k: c_int, topk: c_int, max_u: c_int, s2_iters: c_int, s2_reuse: u8, x_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GemvH4I8CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, gs: c_int, n_lut: u32, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4I8CfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32, with_shared: bool, out_dt: mlx.mlx_dtype };
const CoopGemmH4CfgKey = struct { total_pairs: c_int, max_tiles: c_int, n: c_int, k: c_int, is_mapped: bool, gs: c_int, n_lut: u32, out_dt: mlx.mlx_dtype };
const Stage1SwqH4CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k: c_int, is_mapped: bool, gs: c_int, n_lut: u32 };
const Stage2ScH4CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32 };
const Stage2Det5InlineH4CfgKey = struct { m_rows: c_int, pt_max: c_int, k_dim: c_int, inter: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype };
const Stage2Det5InlineQuadH4CfgKey = struct { m_rows: c_int, qt_max: c_int, k_dim: c_int, inter: c_int, topk: c_int, tile_quad: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype };
const RoutePairH4CfgKey = struct { max_tiles: c_int };
const RouteQuadH4CfgKey = struct { max_quad: c_int, max_tiles: c_int };
const Stage1PairMH4CfgKey = struct { total_pairs: c_int, max_ptiles: c_int, inter: c_int, k: c_int, is_mapped: bool, gs: c_int, n_lut: u32, s1_mode: u8 };
const Stage2PairMH4CfgKey = struct { m_rows: c_int, max_ptiles: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32, det_mode: u8 };
const Stage2H4DetI32FinCfgKey = struct { m_rows: c_int, k_out: c_int, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int, tg_x: c_int, tg_y: c_int, shared_mode: u8, with_sync: bool = false };
const Det2ZeroInitCfgKey = struct { m_rows: c_int, k_dim: c_int };
const GemvH4SharedCfgKey = struct { m_rows: c_int, n: c_int, k: c_int, topk: c_int, gs: c_int, n_lut: u32, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4InlineSharedCfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32, inline_act_rot: u8, act_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GemvH4S1FastCfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, fast_mode: u8, sgs: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GemvH4S1SharedFastCfgKey = struct { m_rows: c_int, n: c_int, k: c_int, topk: c_int, fast_mode: u8, sgs: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4S2FastCfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, fast_mode: u8, sgs: c_int, with_shared: bool, inline_act_rot: u8, act_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4InlineSharedFastCfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, fast_mode: u8, sgs: c_int, inline_act_rot: u8, act_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GroupedS1SwigluRotRegLutCfgKey = struct { total_pairs: c_int, inter: c_int, k: c_int, topk: c_int, max_u: c_int, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GroupedS2RegLutDet5CfgKey = struct { m_rows: c_int, n: c_int, k: c_int, topk: c_int, max_u: c_int, act_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype };
var g_gemv_h4_cfgs: std.AutoHashMapUnmanaged(GemvH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_cfgs: std.AutoHashMapUnmanaged(Stage2H4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_unpack_h4_cfgs: std.AutoHashMapUnmanaged(UnpackH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h4_cfgs: std.AutoHashMapUnmanaged(GroupedH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h4_fast_cfgs: std.AutoHashMapUnmanaged(GroupedH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h4_s1_shared_cfgs: std.AutoHashMapUnmanaged(GroupedH4S1SharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h4_s2_shared_cfgs: std.AutoHashMapUnmanaged(GroupedH4S2SharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_h4_i8_cfgs: std.AutoHashMapUnmanaged(GemvH4I8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_i8_cfgs: std.AutoHashMapUnmanaged(Stage2H4I8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_coop_h4_cfgs: std.AutoHashMapUnmanaged(CoopGemmH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_swiglu_h4_cfgs: std.AutoHashMapUnmanaged(Stage1SwigluH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_swq_h4_cfgs: std.AutoHashMapUnmanaged(Stage1SwqH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_sc_h4_cfgs: std.AutoHashMapUnmanaged(Stage2ScH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_sc_h4_det_cfgs: std.AutoHashMapUnmanaged(Stage2ScH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_det5_inline_h4_cfgs: std.AutoHashMapUnmanaged(Stage2Det5InlineH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_det5_inline_quad_h4_cfgs: std.AutoHashMapUnmanaged(Stage2Det5InlineQuadH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_route_pair_h4_cfgs: std.AutoHashMapUnmanaged(RoutePairH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_route_quad_h4_cfgs: std.AutoHashMapUnmanaged(RouteQuadH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_pairm_h4_cfgs: std.AutoHashMapUnmanaged(Stage1PairMH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_pairm_h4_cfgs: std.AutoHashMapUnmanaged(Stage2PairMH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_pairm_h4_det_cfgs: std.AutoHashMapUnmanaged(Stage2PairMH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_h4_fin_cfgs: std.AutoHashMapUnmanaged(Stage2H4DetI32FinCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_h4_shared_cfgs: std.AutoHashMapUnmanaged(GemvH4SharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_inline_shared_cfgs: std.AutoHashMapUnmanaged(Stage2H4InlineSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_h4_s1_fast_cfgs: std.AutoHashMapUnmanaged(GemvH4S1FastCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_h4_s1_shared_fast_cfgs: std.AutoHashMapUnmanaged(GemvH4S1SharedFastCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_s2_fast_cfgs: std.AutoHashMapUnmanaged(Stage2H4S2FastCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_inline_shared_fast_cfgs: std.AutoHashMapUnmanaged(Stage2H4InlineSharedFastCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_s1_swrot_reglut_cfgs: std.AutoHashMapUnmanaged(GroupedS1SwigluRotRegLutCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_s2_reglut_det5_cfgs: std.AutoHashMapUnmanaged(GroupedS2RegLutDet5CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const GroupSm2048CfgKey = struct { total_pairs: c_int, e_cnt: c_int, max_u: c_int, emit_inv: bool };
var g_group_sm_2048_cfgs: std.AutoHashMapUnmanaged(GroupSm2048CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const GroupHybridCfgKey = struct { total_pairs: c_int, e_cnt: c_int, max_u: c_int, max_hot_tiles: c_int, t_hot: c_int };
var g_group_hybrid_cfgs: std.AutoHashMapUnmanaged(GroupHybridCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const HotS1WsBf16CfgKey = struct { n: c_int, k: c_int, topk: c_int, max_hot_tiles: c_int, out_dt: mlx.mlx_dtype };
var g_hot_s1_ws_bf16_cfgs: std.AutoHashMapUnmanaged(HotS1WsBf16CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const HotS1WsBf16PureCfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, max_hot_tiles: c_int, out_dt: mlx.mlx_dtype };
var g_hot_s1_ws_bf16_pure_cfgs: std.AutoHashMapUnmanaged(HotS1WsBf16PureCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const HotS2WsBf16CfgKey = struct { n: c_int, k: c_int, max_hot_tiles: c_int, apply_score: bool, out_dt: mlx.mlx_dtype };
var g_hot_s2_ws_bf16_cfgs: std.AutoHashMapUnmanaged(HotS2WsBf16CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const HotS2WsBf16PureCfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, max_hot_tiles: c_int, apply_score: bool, out_dt: mlx.mlx_dtype };
var g_hot_s2_ws_bf16_pure_cfgs: std.AutoHashMapUnmanaged(HotS2WsBf16PureCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RouteNaxV2CfgKey = struct { total_pairs: c_int, e_cnt: c_int, max_tiles: c_int };
var g_route_nax_v2_cfgs: std.AutoHashMapUnmanaged(RouteNaxV2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const NaxV2S1CfgKey = struct { total_pairs: c_int, inter: c_int, k: c_int, topk: c_int, max_tiles: c_int, out_dt: mlx.mlx_dtype };
var g_nax_v2_s1_cfgs: std.AutoHashMapUnmanaged(NaxV2S1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const NaxV2S2CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, max_tiles: c_int, apply_score: bool, out_dt: mlx.mlx_dtype };
var g_nax_v2_s2_cfgs: std.AutoHashMapUnmanaged(NaxV2S2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const InlineI8NaxS1CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, is_mapped: bool, fast_silu: bool, tile_pair: c_int };
var g_inline_i8_nax_s1_cfgs: std.AutoHashMapUnmanaged(InlineI8NaxS1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const InlineI8NaxS2CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, topk: c_int, tile_pair: c_int, bn_tile: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype };
var g_inline_i8_nax_s2_cfgs: std.AutoHashMapUnmanaged(InlineI8NaxS2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RouteBm1632CfgKey = struct { total_pairs: c_int, e_cnt: c_int, topk: c_int, tile_bm: c_int, max_tiles: c_int };
var g_route_bm1632_cfgs: std.AutoHashMapUnmanaged(RouteBm1632CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_route_bm16_inv_cfgs: std.AutoHashMapUnmanaged(RouteBm1632CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RouteSplitInvCfgKey = struct { total_pairs: c_int, e_cnt: c_int, topk: c_int, tile_bm: c_int, hot_min_m: c_int, max_tiles: c_int };
var g_route_split_inv_cfgs: std.AutoHashMapUnmanaged(RouteSplitInvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_route_par_fast_inv_cfgs: std.AutoHashMapUnmanaged(RouteSplitInvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RouteParPass1CfgKey = struct { total_pairs: c_int, e_cnt: c_int, num_blocks: c_int };
var g_route_par_pass1_cfgs: std.AutoHashMapUnmanaged(RouteParPass1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RouteParPass2CfgKey = struct { total_pairs: c_int, e_cnt: c_int, topk: c_int, tile_bm: c_int, hot_min_m: c_int, max_tiles: c_int, num_blocks: c_int };
var g_route_par_pass2_inv_cfgs: std.AutoHashMapUnmanaged(RouteParPass2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const TwoPassS1CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, max_msteps: c_int, simt_max_cnt: c_int };
var g_2pass_s1_cfgs: std.AutoHashMapUnmanaged(TwoPassS1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const TwoPassS2CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, topk: c_int, max_msteps: c_int, simt_max_cnt: c_int, sc_dt: mlx.mlx_dtype };
var g_2pass_s2_cfgs: std.AutoHashMapUnmanaged(TwoPassS2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RegDirectS1CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, tile_bm: c_int, nsg: c_int, grid_swap: u8, bn_sg: c_int, w_pref: u8, bucket_mode: u8, inplace: bool };
var g_regdirect_s1_cfgs: std.AutoHashMapUnmanaged(RegDirectS1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RegDirectS1FuseRqCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, tile_bm: c_int, nsg: c_int, grid_swap: u8, bn_sg: c_int, w_pref: u8 };
var g_regdirect_s1_fuse_rq_cfgs: std.AutoHashMapUnmanaged(RegDirectS1FuseRqCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const RegDirectS2CfgKey = struct { total_pairs: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, tile_bm: c_int, nsg: c_int, grid_swap: u8, bn_sg: c_int, w_pref: u8, bucket_mode: u8, inplace: bool, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
var g_regdirect_s2_cfgs: std.AutoHashMapUnmanaged(RegDirectS2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_det2_zero_init_cfgs: std.AutoHashMapUnmanaged(Det2ZeroInitCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const SelfGrpS1CfgKey = struct { m_rows: c_int, n: c_int, k: c_int, topk: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
var g_selfgrp_s1_cfgs: std.AutoHashMapUnmanaged(SelfGrpS1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
const SelfGrpS2CfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, act_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, gt_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
var g_selfgrp_s2_cfgs: std.AutoHashMapUnmanaged(SelfGrpS2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var unpack_kernel: [2][2][13]?mlx.mlx_fast_metal_kernel = .{
    .{ @splat(null), @splat(null) },
    .{ @splat(null), @splat(null) },
};
var gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var gemv_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage1_swiglu_gemv_kernel: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_inline_shared_kernel: [5][3]?mlx.mlx_fast_metal_kernel = .{
    .{ null, null, null },
    .{ null, null, null },
    .{ null, null, null },
    .{ null, null, null },
    .{ null, null, null },
};
var stage2_rot_gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_rot_gemv_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_swrot_gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_swrot_gemv_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage1_gemv_i8_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_i8_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_i8_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var coop_gemm_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_scatter_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_scatter_det_i32_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_swiglu_quant_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var route_pair_tiles_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_quad_tiles_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_swiglu_quant_pairm_kernel: [2][3]?mlx.mlx_fast_metal_kernel = .{
    .{ null, null, null },
    .{ null, null, null },
};
var stage2_scatter_pairm_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_scatter_pairm_det_i32_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_scatter_pairm_det5_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_det5_inline_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det5_inline_quad_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_fin_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_fin_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_fin_shared_add_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_fin_sync_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
var det2_zero_init_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_build_table_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_build_table_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var grouped_gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var grouped_gemv_fast_kernel: [2][17]?mlx.mlx_fast_metal_kernel = .{
    @splat(null),
    @splat(null),
};
var grouped_s1_shared_kernel: [2][2]?mlx.mlx_fast_metal_kernel = .{
    .{ null, null },
    .{ null, null },
};
var grouped_s2_shared_kernel: [2][3]?mlx.mlx_fast_metal_kernel = .{
    .{ null, null, null },
    .{ null, null, null },
};
var group_small_m_2048_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var group_hybrid_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hot_s1_ws_bf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hot_s1_ws_bf16_pure_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hot_s2_ws_bf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var hot_s2_ws_bf16_pure_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_nax_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_v2_s1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_v2_s2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var inline_i8_nax_s1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var inline_i8_nax_s2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_bm1632_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_bm16_inv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_split_inv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_par_pass1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_par_fast_inv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_par_pass2_inv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var two_pass_s1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var two_pass_s2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var regdirect_s1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var regdirect_s1_inplace_kernel: ?mlx.mlx_fast_metal_kernel = null;
var regdirect_s1_fuse_rq_kernel: ?mlx.mlx_fast_metal_kernel = null;
var regdirect_s2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var regdirect_s2_inplace_kernel: ?mlx.mlx_fast_metal_kernel = null;
var selfgrp_s1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var selfgrp_s2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_s1_swrot_reglut_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_s2_reglut_det5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reuse_logged = std.atomic.Value(bool).init(false);
var s1_reuse_logged = std.atomic.Value(bool).init(false);
var m17_reglut_logged = std.atomic.Value(bool).init(false);
var m17_cnt1_fast_logged = std.atomic.Value(bool).init(false);
var gemv_s1_fast_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var gemv_s1_shared_fast_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_s2_fast_kernel: [2][2][3]?mlx.mlx_fast_metal_kernel = .{
    .{ .{ null, null, null }, .{ null, null, null } },
    .{ .{ null, null, null }, .{ null, null, null } },
};
var stage2_inline_shared_fast_kernel: [2][3]?mlx.mlx_fast_metal_kernel = .{
    .{ null, null, null },
    .{ null, null, null },
};

var g_h4l_s1_fast_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_grp_fast_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_s1_reuse_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_s2_reuse_atomic: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);
var g_h4l_s2_reuse_min_p_atomic: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);
var g_h4l_m17_reglut_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_m17_reglut_s2_iters_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_m17_cnt1_fast_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_s1_fix57_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_2pass_tile_bm_atomic: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);
var g_h4l_2pass_simt_max_atomic: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);
var g_h4l_regdir_bm32_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_s1_nsg_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_s2_nsg_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_grid_swap_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_bn16_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_wpref_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_split_bm_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_hot_min_m_atomic: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);
var g_h4l_regdir_par_route_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_h4l_regdir_s1_fuse_rq_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);
var g_dummy_one_arr: mlx.mlx_array = .{ .ctx = null };

fn getDummyOneArr() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_dummy_one_arr.ctx == null) {
        const one: f32 = 1.0;
        g_dummy_one_arr = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
    }
    return g_dummy_one_arr;
}

fn h4lS1FastMode() u8 {
    const cached = g_h4l_s1_fast_atomic.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: u8 = dispatch_env.mode("TNX_H4L_S1_FAST", "012345", 0);
    g_h4l_s1_fast_atomic.store(@intCast(val), .monotonic);
    return val;
}

fn h4lS2FastMode() u8 {
    return dispatch_env.mode("TNX_H4L_S2_FAST", "012345678", 0);
}

var g_h4l_grp_s2_iters_atomic: std.atomic.Value(i8) = std.atomic.Value(i8).init(-1);

fn h4lGrpS2Iters() c_int {
    const cached = g_h4l_grp_s2_iters_atomic.load(.monotonic);
    if (cached >= 0) return cached;
    const val: i8 = @intCast(dispatch_env.mode("TNX_H4L_GRP_S2_ITERS", "124", 1));
    g_h4l_grp_s2_iters_atomic.store(val, .monotonic);
    return val;
}

fn h4lGrpFastMode() u8 {
    const cached = g_h4l_grp_fast_atomic.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: u8 = dispatch_env.mode("TNX_H4L_GRP_FAST", "0123", 0);
    g_h4l_grp_fast_atomic.store(@intCast(val), .monotonic);
    return val;
}

fn h4lS1ReuseEnabled() bool {
    const cached = g_h4l_s1_reuse_atomic.load(.monotonic);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_S1_REUSE")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.mem.eql(u8, sp, "true")) val = 1;
    }
    g_h4l_s1_reuse_atomic.store(val, .monotonic);
    return val != 0;
}

fn h4lS2ReuseMode() u8 {
    const cached = g_h4l_s2_reuse_atomic.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = dispatch_env.mode("TNX_H4L_S2_REUSE", "012", 0);
    g_h4l_s2_reuse_atomic.store(val, .monotonic);
    return @intCast(val);
}

/// Optional minimum `total_pairs` override for Constant-LUT `MODE 17` S2 reuse (`TNX_H4L_S2_REUSE_MIN_P`).
/// Returns `0` when unset (preserving legacy per-mode thresholds: `128` for mode 1, `192` for mode 2),
/// or the clamped `>= 1` override (e.g. `32` to unlock `MODE 17` S2 reuse for `B=1` `W=4..16` `P=32..128`).
pub fn h4lS2ReuseMinP() c_int {
    const cached = g_h4l_s2_reuse_min_p_atomic.load(.monotonic);
    if (cached >= 0) return cached;
    var val: i32 = 0;
    if (std.c.getenv("TNX_H4L_S2_REUSE_MIN_P")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(i32, sp, 10)) |parsed| {
            if (parsed > 0) val = parsed;
        } else |_| {}
    }
    g_h4l_s2_reuse_min_p_atomic.store(val, .monotonic);
    return val;
}

/// Explicit override for `TNX_H4L_S2_REUSE_MIN_P` (`null` restores env-driven cache, `0` uses legacy defaults).
pub fn setH4lS2ReuseMinPOverride(val: ?c_int) void {
    g_h4l_s2_reuse_min_p_atomic.store(if (val) |v| @max(@as(i32, 0), v) else -1, .monotonic);
}

/// Reloads grouped S2 reuse / fast / iters / cnt1-fast env caches (for parity/microbench harnesses).
pub fn reloadH4lS2ReuseEnv() void {
    g_h4l_s2_reuse_atomic.store(-1, .monotonic);
    g_h4l_s2_reuse_min_p_atomic.store(-1, .monotonic);
    g_h4l_grp_fast_atomic.store(-1, .monotonic);
    g_h4l_grp_s2_iters_atomic.store(-1, .monotonic);
    g_h4l_m17_cnt1_fast_atomic.store(-1, .release);
}

/// Opt-in Wave 23B MODE 17 `cnt == 1` `half4` Reg-LUT + double-buffered `uint4` weight prefetch
/// (`TNX_H4L_M17_CNT1_FAST`: `0`=off [default], `1`=S1+S2, `2`=S2 only).
pub fn h4lM17Cnt1FastMode() u8 {
    const cached = g_h4l_m17_cnt1_fast_atomic.load(.acquire);
    if (cached >= 0) return @intCast(cached);
    const val: u8 = dispatch_env.mode("TNX_H4L_M17_CNT1_FAST", "012", 0);
    g_h4l_m17_cnt1_fast_atomic.store(@intCast(val), .release);
    return val;
}

/// Explicit override for `TNX_H4L_M17_CNT1_FAST` parity/benchmark harnesses (`null` restores env-driven cache).
pub fn setH4lM17Cnt1FastOverride(val: ?u8) void {
    g_h4l_m17_cnt1_fast_atomic.store(if (val) |v| @as(i8, @intCast(@min(v, @as(u8, 2)))) else -1, .release);
}

fn resolveH4lS2ReuseMode(total_pairs: c_int) u8 {
    const mode = h4lS2ReuseMode();
    const ovr_min_p = h4lS2ReuseMinP();
    if (mode == 1) {
        const min_p: c_int = if (ovr_min_p > 0) ovr_min_p else 128;
        if (total_pairs >= min_p) return 1;
    } else if (mode == 2) {
        const min_p: c_int = if (ovr_min_p > 0) ovr_min_p else 192;
        if (total_pairs >= min_p) return 2;
    }
    return 0;
}

/// Opt-in Wave 6 MODE 17 Reg-LUT grouped HINT4L MoE (`TNX_H4L_M17_REGLUT=1` or `MLX_SERVE_QWEN4_H4L_M17_REGLUT=1`, default OFF).
pub fn h4lM17RegLutEnabled() bool {
    const cached = g_h4l_m17_reglut_atomic.load(.monotonic);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_M17_REGLUT")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    } else if (std.c.getenv("MLX_SERVE_QWEN4_H4L_M17_REGLUT")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_m17_reglut_atomic.store(val, .monotonic);
    return val != 0;
}

fn h4lM17RegLutS2Iters() c_int {
    const cached = g_h4l_m17_reglut_s2_iters_atomic.load(.monotonic);
    if (cached >= 0) return cached;
    const raw_opt = std.c.getenv("TNX_H4L_M17_REGLUT_S2_ITERS") orelse std.c.getenv("TNX_H4L_GRP_S2_ITERS");
    const val: i8 = if (raw_opt) |raw| @intCast(dispatch_env.parseMode(std.mem.span(raw), "124", 2)) else 2;
    g_h4l_m17_reglut_s2_iters_atomic.store(val, .monotonic);
    return val;
}

/// Opt-in Wave 10C MODE 17 Stage-1 `cnt=5..7` 1-pass weight-read fix (`TNX_H4L_S1_FIX57=1`, default OFF).
pub fn h4lS1Fix57Enabled() bool {
    const cached = g_h4l_s1_fix57_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_S1_FIX57")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_s1_fix57_atomic.store(val, .release);
    return val != 0;
}

/// Explicit override for Wave 10C `H4_S1_FIX57` parity/benchmark harnesses (`null` restores env-driven cache).
pub fn setH4lS1Fix57Override(enable: ?bool) void {
    g_h4l_s1_fix57_atomic.store(if (enable) |v| @as(i8, @intFromBool(v)) else -1, .release);
}

/// Reads `TNX_H4L_2PASS_TILE_BM` (`16`, `24` [D4 dual-bucket BM32+SIMT<=3], or `32`, default `32`), atomically cached.
pub fn h4l2PassTileBm() c_int {
    const cached = g_h4l_2pass_tile_bm_atomic.load(.acquire);
    if (cached >= 0) return cached;
    var val: i32 = 32;
    if (std.c.getenv("TNX_H4L_2PASS_TILE_BM")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "16")) {
            val = 16;
        } else if (std.mem.eql(u8, sp, "24")) {
            val = 24;
        } else if (std.mem.eql(u8, sp, "32")) {
            val = 32;
        }
    }
    g_h4l_2pass_tile_bm_atomic.store(val, .release);
    return val;
}

/// Explicit override for `TNX_H4L_2PASS_TILE_BM` parity/benchmark harnesses (`null` restores env-driven cache).
pub fn setH4l2PassTileBmOverride(tile_bm: ?c_int) void {
    g_h4l_2pass_tile_bm_atomic.store(tile_bm orelse -1, .release);
}

/// Reads `TNX_H4L_2PASS_SIMT_MAX` (`0`, `3`, `4`) or `TNX_H4L_2PASS_DUAL_BM=1` (-> `3`), default `0` (OFF), atomically cached.
pub fn h4l2PassSimtMaxCnt() c_int {
    const cached = g_h4l_2pass_simt_max_atomic.load(.acquire);
    if (cached >= 0) return cached;
    var val: i32 = 0;
    if (std.c.getenv("TNX_H4L_2PASS_SIMT_MAX")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) {
            val = 0;
        } else if (std.mem.eql(u8, sp, "3")) {
            val = 3;
        } else if (std.mem.eql(u8, sp, "4")) {
            val = 4;
        }
    } else if (std.c.getenv("TNX_H4L_2PASS_DUAL_BM")) |raw_db| {
        const sp_db = std.mem.trim(u8, std.mem.span(raw_db), " \t\r\n");
        if (std.mem.eql(u8, sp_db, "1") or std.ascii.eqlIgnoreCase(sp_db, "true")) {
            val = 3;
        }
    }
    g_h4l_2pass_simt_max_atomic.store(val, .release);
    return val;
}

/// Explicit override for `TNX_H4L_2PASS_SIMT_MAX` / `TNX_H4L_2PASS_DUAL_BM` parity/benchmark harnesses (`null` restores env cache).
pub fn setH4l2PassSimtMaxOverride(simt_max: ?c_int) void {
    g_h4l_2pass_simt_max_atomic.store(simt_max orelse -1, .release);
}

/// Wave 17 opt-in `TNX_H4L_REGDIR_BM32=1` (default `0`): dynamic BM=32 dual-M-step weight reuse in RegDirect S1/S2.
pub fn h4lRegDirBm32Enabled() bool {
    const cached = g_h4l_regdir_bm32_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_BM32")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_bm32_atomic.store(val, .release);
    return val != 0;
}

/// Wave 17 opt-in `TNX_H4L_REGDIR_S1_NSG=4|8` (default `8`): simdgroups per TG for RegDirect Stage-1 (`MODE 36`).
pub fn h4lRegDirS1Nsg() c_int {
    const cached = g_h4l_regdir_s1_nsg_atomic.load(.acquire);
    if (cached > 0) return cached;
    var val: i8 = 8;
    if (std.c.getenv("TNX_H4L_REGDIR_S1_NSG")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "4")) {
            val = 4;
        } else if (std.mem.eql(u8, sp, "8")) {
            val = 8;
        }
    }
    g_h4l_regdir_s1_nsg_atomic.store(val, .release);
    return val;
}

/// Wave 17 opt-in `TNX_H4L_REGDIR_S2_NSG=4|8` (default `8`): simdgroups per TG for RegDirect Stage-2 (`MODE 37`).
pub fn h4lRegDirS2Nsg() c_int {
    const cached = g_h4l_regdir_s2_nsg_atomic.load(.acquire);
    if (cached > 0) return cached;
    var val: i8 = 8;
    if (std.c.getenv("TNX_H4L_REGDIR_S2_NSG")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "4")) {
            val = 4;
        } else if (std.mem.eql(u8, sp, "8")) {
            val = 8;
        }
    }
    g_h4l_regdir_s2_nsg_atomic.store(val, .release);
    return val;
}

/// Wave 17 opt-in `TNX_H4L_REGDIR_GRID_SWAP=1` (default `0`): swap grid X/Y to `(max_tiles * tg_threads, n_blocks, 1)` in RegDirect S1/S2.
pub fn h4lRegDirGridSwapEnabled() bool {
    const cached = g_h4l_regdir_grid_swap_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_GRID_SWAP")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_grid_swap_atomic.store(val, .release);
    return val != 0;
}

/// Wave 19B opt-in `TNX_H4L_REGDIR_BN16=1` (default `0`): use `BN_SG_T=16` (`matmul2d(16, 16, 32)`) in RegDirect S1/S2 for zero-spill `BM=32`.
pub fn h4lRegDirBn16Enabled() bool {
    const cached = g_h4l_regdir_bn16_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_BN16")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_bn16_atomic.store(val, .release);
    return val != 0;
}

/// Wave 19B opt-in `TNX_H4L_REGDIR_WPREF=1` (default `0`): software-prefetch next `(g, h)` `W_Q`/`W_M` before the 4 `s`-step MMAs in RegDirect S1/S2.
pub fn h4lRegDirWPrefEnabled() bool {
    const cached = g_h4l_regdir_wpref_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_WPREF")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_wpref_atomic.store(val, .release);
    return val != 0;
}

/// Wave 20 opt-in `TNX_H4L_REGDIR_SPLIT_BM=1` (default `0`): 2-bucket Hot `BM=32` (`BN16, NSG=8`) / Cold `BM=16` (`NSG=4`) RegDirect MoE dispatch.
pub fn h4lRegDirSplitBmEnabled() bool {
    const cached = g_h4l_regdir_split_bm_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_SPLIT_BM")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_split_bm_atomic.store(val, .release);
    return val != 0;
}

/// Wave 20 opt-in `TNX_H4L_REGDIR_HOT_MIN_M` (default `17`, valid `1..32`): minimum chunk size routed to the Hot `BM=32` bucket when `SPLIT_BM=1`.
pub fn h4lRegDirHotMinM() c_int {
    const cached = g_h4l_regdir_hot_min_m_atomic.load(.acquire);
    if (cached > 0) return cached;
    var val: i32 = 17;
    if (std.c.getenv("TNX_H4L_REGDIR_HOT_MIN_M")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, sp, 10) catch 17;
        if (parsed >= 1 and parsed <= 32) val = parsed;
    }
    g_h4l_regdir_hot_min_m_atomic.store(val, .release);
    return val;
}

/// Wave 20 opt-in `TNX_H4L_REGDIR_PAR_ROUTE=1` (default `0`): multi-TG parallel deterministic route (`MODE 38`+`39` for `P>512`, 1-launch parallel scatter for `P<=512`).
pub fn h4lRegDirParRouteEnabled() bool {
    const cached = g_h4l_regdir_par_route_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_PAR_ROUTE")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_par_route_atomic.store(val, .release);
    return val != 0;
}

/// Wave 30C opt-in `TNX_H4L_REGDIR_S1_FUSE_RQ=1` (default `0`): fused RegDirect Stage-1 + 0-ULP `rotQuant256` (`MODE 40`, zero `ACT_SW`).
pub fn h4lRegDirS1FuseRqEnabled() bool {
    const cached = g_h4l_regdir_s1_fuse_rq_atomic.load(.acquire);
    if (cached >= 0) return cached != 0;
    var val: i8 = 0;
    if (std.c.getenv("TNX_H4L_REGDIR_S1_FUSE_RQ")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) val = 1;
    }
    g_h4l_regdir_s1_fuse_rq_atomic.store(val, .release);
    return val != 0;
}

/// Invalidates cached RegDirect v2/v3/Wave 20/Wave 30C env vars so in-process parity/benchmark sweeps see updated `setenv`/`unsetenv` values.
pub fn reloadHint4lMoeEnv() void {
    g_h4l_regdir_bm32_atomic.store(-1, .release);
    g_h4l_regdir_s1_nsg_atomic.store(-1, .release);
    g_h4l_regdir_s2_nsg_atomic.store(-1, .release);
    g_h4l_regdir_grid_swap_atomic.store(-1, .release);
    g_h4l_regdir_bn16_atomic.store(-1, .release);
    g_h4l_regdir_wpref_atomic.store(-1, .release);
    g_h4l_regdir_split_bm_atomic.store(-1, .release);
    g_h4l_regdir_hot_min_m_atomic.store(-1, .release);
    g_h4l_regdir_par_route_atomic.store(-1, .release);
    g_h4l_regdir_s1_fuse_rq_atomic.store(-1, .release);
}

fn h4lUnpackMode() u8 {
    if (std.c.getenv("TNX_H4L_UNPACK_V3")) |raw_v3| {
        const sp3 = std.mem.trim(u8, std.mem.span(raw_v3), " \t\r\n");
        if (std.mem.eql(u8, sp3, "1") or std.mem.eql(u8, sp3, "true")) return 3;
    }
    return dispatch_env.mode("TNX_H4L_UNPACK_V", "0123", 0);
}

fn h4lUnpackV3TgStage() bool {
    if (std.c.getenv("TNX_H4L_UNPACK_V3_TG_STAGE")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.mem.eql(u8, sp, "true")) return true;
    }
    return false;
}

fn unpackV3ShufEnabled() bool {
    if (std.c.getenv("TNX_H4L_UNPACK_V3_SHUF")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.mem.eql(u8, sp, "true")) return true;
    }
    return false;
}

pub fn h4lUnpackV4() u8 {
    if (std.c.getenv("TNX_H4L_UNPACK_V4")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const v = std.fmt.parseInt(u8, sp, 10) catch return 0;
        if (v >= 1 and v <= 12) return v;
    }
    return 0;
}

fn resolveH4lS2FastMode(mode: u8, m_rows: c_int, with_shared2: bool, inline_act_rot: u8) u8 {
    if (mode == 7) return if (m_rows >= 9) 2 else 0;
    if (mode == 8) return if (m_rows >= 9) 1 else 0;
    if (mode == 6) {
        if (with_shared2 and inline_act_rot == 0) return if (m_rows <= 5) 0 else 1;
        if (with_shared2) return if (m_rows <= 1) 0 else 2;
        if (m_rows <= 1) return 0;
        if (m_rows <= 5) return 2;
        return 0;
    }
    if (mode == 5) return 1;
    if (mode == 4) {
        if (with_shared2) return if (m_rows <= 5) 1 else 0;
        return if (m_rows <= 8) 1 else 0;
    }
    if (mode != 3) return mode;
    if (inline_act_rot != 0) {
        if (with_shared2) return if (m_rows >= 5) 2 else 1;
        return if (m_rows >= 2) 2 else 1;
    }
    if (with_shared2) return if (m_rows >= 5) 2 else 1;
    return if (m_rows >= 2) 2 else 1;
}

fn hint4lDetI32Mode() u8 {
    return dispatch_env.mode("TNX_HINT4L_MOE_S2_DET_I32", "025", 2);
}

fn hint4lDetI32Enabled() bool {
    return hint4lDetI32Mode() != 0;
}

fn h4lPairS1Mode() u8 {
    return dispatch_env.mode("TNX_H4L_PAIR_S1_MODE", "012", 1);
}

fn lutIdx(n_lut: u32) usize {
    return if (n_lut == 256) 1 else 0;
}

fn m8LutModeForM(m_rows: c_int) usize {
    if (std.c.getenv("TNX_HINT4_M8_LUT_MODE")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "0")) return 0;
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "3")) return 3;
    }
    return if (m_rows <= 1) 3 else 1;
}

fn decodeSlotIdxForM(n_lut: u32, m_rows: c_int) usize {
    return if (n_lut == 256) (1 + m8LutModeForM(m_rows)) else 0;
}

fn m8Stage1RowsSg(total_pairs: c_int, n: c_int) c_int {
    _ = total_pairs;
    if (@rem(n, 16) != 0) return 1;
    if (std.c.getenv("TNX_HINT4_M8_ROWS_SG")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
    }
    return 1;
}

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [*:0]const u8,
    atomic_out: bool,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const compact = @import("../mode_source.zig").forKernel(MOE_SRC, hdr, "HINT4_MOE_MODE", "40");
    defer if (compact) |buf| std.heap.c_allocator.free(buf);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, in_vec, out_vec, if (compact) |buf| buf.ptr else MOE_SRC, hdr, true, atomic_out);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn unpackV4Name(comptime v4: u8, with_dep: bool) [*:0]const u8 {
    const base = std.fmt.comptimePrint("hint4l_moe_unpack_i8_v4_{d}", .{v4});
    return if (with_dep) base ++ "_dep" else base;
}

fn unpackV4Header(comptime v4: u8, with_dep: bool) [*:0]const u8 {
    const base = std.fmt.comptimePrint("#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define UNPACK_V4 {d}\n", .{v4});
    return if (with_dep)
        base ++ "#define WITH_DEP 1\n" ++ LUT_HEADER
    else
        base ++ "#define WITH_DEP 0\n" ++ LUT_HEADER;
}

fn getUnpackKernel(n_lut: u32, with_dep: bool, unpack_mode: u8, tg_stage: bool, v3_shuf: bool, unpack_v4: u8) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    const di: usize = @intFromBool(with_dep);
    const eff_v4: u8 = if (n_lut == 16 and unpack_v4 >= 1 and unpack_v4 <= 8) unpack_v4 else 0;
    const eff_mode: u8 = if (eff_v4 == 0 and n_lut == 16 and (unpack_mode == 1 or unpack_mode == 3)) unpack_mode else 0;
    const eff_shuf: bool = (eff_mode == 3) and v3_shuf;
    const eff_tg: bool = (eff_mode == 3) and !eff_shuf and tg_stage;
    const vi: usize = if (eff_v4 >= 1) (4 + @as(usize, eff_v4)) else if (eff_mode == 1) 1 else if (eff_mode == 3) (if (eff_shuf) 4 else if (eff_tg) 3 else 2) else 0;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (unpack_kernel[li][di][vi]) |k| return k;
    const kname: [*:0]const u8 = switch (vi) {
        5 => unpackV4Name(1, with_dep),
        6 => unpackV4Name(2, with_dep),
        7 => unpackV4Name(3, with_dep),
        8 => unpackV4Name(4, with_dep),
        9 => unpackV4Name(5, with_dep),
        10 => unpackV4Name(6, with_dep),
        11 => unpackV4Name(7, with_dep),
        12 => unpackV4Name(8, with_dep),
        1 => if (with_dep) "hint4l_moe_unpack_i8_v1_dep" else "hint4l_moe_unpack_i8_v1",
        2 => if (with_dep) "hint4l_moe_unpack_i8_v3_dep" else "hint4l_moe_unpack_i8_v3",
        3 => if (with_dep) "hint4l_moe_unpack_i8_v3_tgs_dep" else "hint4l_moe_unpack_i8_v3_tgs",
        4 => if (with_dep) "hint4l_moe_unpack_i8_v3_shuf_dep" else "hint4l_moe_unpack_i8_v3_shuf",
        else => switch (li * 2 + di) {
            0 => "hint4l_moe_unpack_i8",
            1 => "hint4l_moe_unpack_i8_dep",
            2 => "hint4l_moe_unpack_i8_m8",
            else => "hint4l_moe_unpack_i8_m8_dep",
        },
    };
    const hdr: [*:0]const u8 = switch (vi) {
        5 => unpackV4Header(1, with_dep),
        6 => unpackV4Header(2, with_dep),
        7 => unpackV4Header(3, with_dep),
        8 => unpackV4Header(4, with_dep),
        9 => unpackV4Header(5, with_dep),
        10 => unpackV4Header(6, with_dep),
        11 => unpackV4Header(7, with_dep),
        12 => unpackV4Header(8, with_dep),
        1 => if (with_dep)
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 1\n#define UNPACK_V1 1\n" ++ LUT_HEADER
        else
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 0\n#define UNPACK_V1 1\n" ++ LUT_HEADER,
        2 => if (with_dep)
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 1\n#define UNPACK_V3 1\n#define UNPACK_V3_TG_STAGE 0\n" ++ LUT_HEADER
        else
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 0\n#define UNPACK_V3 1\n#define UNPACK_V3_TG_STAGE 0\n" ++ LUT_HEADER,
        3 => if (with_dep)
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 1\n#define UNPACK_V3 1\n#define UNPACK_V3_TG_STAGE 1\n" ++ LUT_HEADER
        else
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 0\n#define UNPACK_V3 1\n#define UNPACK_V3_TG_STAGE 1\n" ++ LUT_HEADER,
        4 => if (with_dep)
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 1\n#define UNPACK_V3 1\n#define UNPACK_V3_SHUF 1\n#define UNPACK_V3_TG_STAGE 0\n" ++ LUT_HEADER
        else
            "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 0\n#define UNPACK_V3 1\n#define UNPACK_V3_SHUF 1\n#define UNPACK_V3_TG_STAGE 0\n" ++ LUT_HEADER,
        else => switch (li * 2 + di) {
            0 => "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 0\n" ++ LUT_HEADER,
            1 => "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define WITH_DEP 1\n" ++ LUT_HEADER,
            2 => "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 256\n#define WITH_DEP 0\n" ++ LUT_HEADER,
            else => "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 256\n#define WITH_DEP 1\n" ++ LUT_HEADER,
        },
    };
    const ins: []const [*:0]const u8 = if (with_dep) &.{ "W", "MS", "DEP" } else &.{ "W", "MS" };
    const k = try buildKernel(kname, ins, &.{"Q"}, hdr, false);
    unpack_kernel[li][di][vi] = k;
    return k;
}

fn m8Header(comptime prefix: [:0]const u8, mode: usize) [:0]const u8 {
    return switch (mode) {
        0 => prefix ++ "#define HINT4_M8_LUT_MODE 0\n" ++ LUT_HEADER,
        1 => prefix ++ "#define HINT4_M8_LUT_MODE 1\n" ++ LUT_HEADER,
        2 => prefix ++ "#define HINT4_M8_LUT_MODE 2\n" ++ LUT_HEADER,
        else => prefix ++ "#define HINT4_M8_LUT_MODE 3\n" ++ LUT_HEADER,
    };
}

fn m8Name(comptime base: []const u8, mode: usize) [*:0]const u8 {
    return switch (mode) {
        0 => base ++ "_l0",
        1 => base ++ "_l1",
        2 => base ++ "_l2",
        else => base ++ "_l3",
    };
}

fn getGemvKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (gemv_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_m8", slot - 1) else "hint4l_moe_gemv",
        &.{ "X_ROT", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 256\n", slot - 1) else "#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    gemv_kernel[slot] = k;
    return k;
}

fn getGemvS1FastKernel(fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    const idx: usize = if (fast_mode == 2) 1 else 0;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (gemv_s1_fast_kernel[idx]) |k| return k;
    const k = try buildKernel(
        if (idx == 1) "hint4l_moe_gemv_s1_fast_sgs4_r2" else "hint4l_moe_gemv_s1_fast_sgs2_r2",
        &.{ "X_ROT", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        "#define HINT4_MOE_MODE 15\n#define HINT4_N_LUT 16\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER,
        false,
    );
    gemv_s1_fast_kernel[idx] = k;
    return k;
}

fn getGemvS1SharedFastKernel(fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    const idx: usize = if (fast_mode == 2) 1 else 0;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (gemv_s1_shared_fast_kernel[idx]) |k| return k;
    const k = try buildKernel(
        if (idx == 1) "hint4l_moe_gemv_s1_shared_fast_sgs4_r2" else "hint4l_moe_gemv_s1_shared_fast_sgs2_r2",
        &.{ "X_ROT", "W", "MS", "WS", "INDS", "W_SGU", "WS_SGU" },
        &.{"Y"},
        "#define HINT4_MOE_MODE 15\n#define HINT4_N_LUT 16\n#define WITH_SHARED_S1 1\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER,
        false,
    );
    gemv_s1_shared_fast_kernel[idx] = k;
    return k;
}

fn getStage2InlineSharedFastKernel(fast_mode: u8, inline_act_rot: u8) !mlx.mlx_fast_metal_kernel {
    const fm_idx: usize = if (fast_mode == 2) 1 else 0;
    const rot_idx: usize = @min(@as(usize, inline_act_rot), 2);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_inline_shared_fast_kernel[fm_idx][rot_idx]) |k| return k;
    const kname: [*:0]const u8 = switch (rot_idx) {
        0 => if (fm_idx == 1) "hint4l_moe_gemv_s2_inline_shared_fast_sgs2_r2" else "hint4l_moe_gemv_s2_inline_shared_fast_sgs2_r1",
        1 => if (fm_idx == 1) "hint4l_moe_gemv_s2_rot_inline_shared_fast_nsg8_r2" else "hint4l_moe_gemv_s2_rot_inline_shared_fast_nsg8_r1",
        else => if (fm_idx == 1) "hint4l_moe_gemv_s2_swrot_inline_shared_fast_nsg8_r2" else "hint4l_moe_gemv_s2_swrot_inline_shared_fast_nsg8_r1",
    };
    const hdr: [*:0]const u8 = switch (rot_idx) {
        0 => if (fm_idx == 1)
            "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 0\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
        else
            "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 0\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER,
        1 => if (fm_idx == 1)
            "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 1\n#define FAST_NSG 8\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
        else
            "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 1\n#define FAST_NSG 8\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER,
        else => if (fm_idx == 1)
            "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 2\n#define FAST_NSG 8\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
        else
            "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 2\n#define FAST_NSG 8\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER,
    };
    const k = try buildKernel(
        kname,
        &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "W_SDN", "WS_SDN", "GATE" },
        &.{"OUT"},
        hdr,
        false,
    );
    stage2_inline_shared_fast_kernel[fm_idx][rot_idx] = k;
    return k;
}

fn getStage2S2FastKernel(fast_mode: u8, with_shared: bool, inline_act_rot: u8) !mlx.mlx_fast_metal_kernel {
    const fm_idx: usize = if (fast_mode == 2) 1 else 0;
    const sh_idx: usize = @intFromBool(with_shared);
    const rot_idx: usize = @min(@as(usize, inline_act_rot), 2);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_s2_fast_kernel[fm_idx][sh_idx][rot_idx]) |k| return k;

    const kname: [*:0]const u8 = switch (rot_idx) {
        0 => if (with_shared)
            (if (fm_idx == 1) "hint4l_moe_gemv_s2_fast_shared_sgs2_r2" else "hint4l_moe_gemv_s2_fast_shared_sgs2_r1")
        else
            (if (fm_idx == 1) "hint4l_moe_gemv_s2_fast_sgs2_r2" else "hint4l_moe_gemv_s2_fast_sgs2_r1"),
        1 => if (with_shared)
            (if (fm_idx == 1) "hint4l_moe_gemv_s2_rot_fast_shared_nsg8_r2" else "hint4l_moe_gemv_s2_rot_fast_shared_nsg8_r1")
        else
            (if (fm_idx == 1) "hint4l_moe_gemv_s2_rot_fast_nsg8_r2" else "hint4l_moe_gemv_s2_rot_fast_nsg8_r1"),
        else => if (with_shared)
            (if (fm_idx == 1) "hint4l_moe_gemv_s2_swrot_fast_shared_nsg8_r2" else "hint4l_moe_gemv_s2_swrot_fast_shared_nsg8_r1")
        else
            (if (fm_idx == 1) "hint4l_moe_gemv_s2_swrot_fast_nsg8_r2" else "hint4l_moe_gemv_s2_swrot_fast_nsg8_r1"),
    };
    const hdr: [*:0]const u8 = switch (rot_idx) {
        0 => if (with_shared)
            (if (fm_idx == 1)
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 0\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
            else
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 0\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER)
        else
            (if (fm_idx == 1)
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 0\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
            else
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 0\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER),
        1 => if (with_shared)
            (if (fm_idx == 1)
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 1\n#define FAST_NSG 8\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
            else
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 1\n#define FAST_NSG 8\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER)
        else
            (if (fm_idx == 1)
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 1\n#define FAST_NSG 8\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
            else
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 1\n#define FAST_NSG 8\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER),
        else => if (with_shared)
            (if (fm_idx == 1)
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 2\n#define FAST_NSG 8\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
            else
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 2\n#define FAST_NSG 8\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER)
        else
            (if (fm_idx == 1)
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 2\n#define FAST_NSG 8\n#define FAST_ROWS_SG 2\n" ++ H4L_FAST_HEADER
            else
                "#define HINT4_MOE_MODE 16\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 2\n#define FAST_NSG 8\n#define FAST_ROWS_SG 1\n" ++ H4L_FAST_HEADER),
    };
    const k = if (with_shared)
        try buildKernel(kname, &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" }, &.{"OUT"}, hdr, false)
    else
        try buildKernel(kname, &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" }, &.{"OUT"}, hdr, false);
    stage2_s2_fast_kernel[fm_idx][sh_idx][rot_idx] = k;
    return k;
}

fn getGemvSharedKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (gemv_shared_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_shared_m8", slot - 1) else "hint4l_moe_gemv_shared",
        &.{ "X_ROT", "W", "MS", "WS", "INDS", "W_SGU", "WS_SGU" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 256\n#define WITH_SHARED_S1 1\n", slot - 1) else "#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 16\n#define WITH_SHARED_S1 1\n" ++ LUT_HEADER,
        false,
    );
    gemv_shared_kernel[slot] = k;
    return k;
}

fn getStage2InlineSharedKernel(n_lut: u32, m_rows: c_int, inline_act_rot: u8) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    const rot_idx: usize = @min(@as(usize, inline_act_rot), 2);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_inline_shared_kernel[slot][rot_idx]) |k| return k;
    const kname: [*:0]const u8 = switch (rot_idx) {
        0 => if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_inline_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_inline_shared",
        1 => if (slot != 0) m8Name("hint4l_moe_gemv_stage2_rot_wsum_inline_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_rot_wsum_inline_shared",
        else => if (slot != 0) m8Name("hint4l_moe_gemv_stage2_swrot_wsum_inline_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_swrot_wsum_inline_shared",
    };
    const hdr: [*:0]const u8 = switch (rot_idx) {
        0 => if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 2\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n" ++ LUT_HEADER,
        1 => if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 1\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 1\n" ++ LUT_HEADER,
        else => if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 2\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n#define INLINE_ACT_ROT 2\n" ++ LUT_HEADER,
    };
    const k = try buildKernel(
        kname,
        &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "W_SDN", "WS_SDN", "GATE" },
        &.{"OUT"},
        hdr,
        false,
    );
    stage2_inline_shared_kernel[slot][rot_idx] = k;
    return k;
}

fn getStage1SwigluGemvKernel(m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const mode = m8LutModeForM(m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_swiglu_gemv_kernel[mode]) |k| return k;
    const k = try buildKernel(
        m8Name("hint4l_moe_gemv_stage1_swiglu_m8", mode),
        &.{ "X_ROT", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        m8Header("#define HINT4_MOE_MODE 10\n#define HINT4_N_LUT 256\n", mode),
        false,
    );
    stage1_swiglu_gemv_kernel[mode] = k;
    return k;
}

fn getStage2GemvKernel(with_shared: bool, inline_act_rot: u8, n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    if (inline_act_rot != 0) {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        if (inline_act_rot == 2) {
            if (with_shared) {
                if (stage2_swrot_gemv_shared_kernel[slot]) |k| return k;
                const k = try buildKernel(
                    if (slot != 0) m8Name("hint4l_moe_gemv_stage2_swrot_wsum_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_swrot_wsum_shared",
                    &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
                    &.{"OUT"},
                    if (slot != 0)
                        m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 2\n", slot - 1)
                    else
                        "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 2\n" ++ LUT_HEADER,
                    false,
                );
                stage2_swrot_gemv_shared_kernel[slot] = k;
                return k;
            }
            if (stage2_swrot_gemv_kernel[slot]) |k| return k;
            const k = try buildKernel(
                if (slot != 0) m8Name("hint4l_moe_gemv_stage2_swrot_wsum_m8", slot - 1) else "hint4l_moe_gemv_stage2_swrot_wsum",
                &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
                &.{"OUT"},
                if (slot != 0)
                    m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 2\n", slot - 1)
                else
                    "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 2\n" ++ LUT_HEADER,
                false,
            );
            stage2_swrot_gemv_kernel[slot] = k;
            return k;
        }
        if (with_shared) {
            if (stage2_rot_gemv_shared_kernel[slot]) |k| return k;
            const k = try buildKernel(
                if (slot != 0) m8Name("hint4l_moe_gemv_stage2_rot_wsum_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_rot_wsum_shared",
                &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
                &.{"OUT"},
                if (slot != 0)
                    m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 1\n", slot - 1)
                else
                    "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 1\n" ++ LUT_HEADER,
                false,
            );
            stage2_rot_gemv_shared_kernel[slot] = k;
            return k;
        }
        if (stage2_rot_gemv_kernel[slot]) |k| return k;
        const k = try buildKernel(
            if (slot != 0) m8Name("hint4l_moe_gemv_stage2_rot_wsum_m8", slot - 1) else "hint4l_moe_gemv_stage2_rot_wsum",
            &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
            &.{"OUT"},
            if (slot != 0)
                m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 1\n", slot - 1)
            else
                "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 1\n" ++ LUT_HEADER,
            false,
        );
        stage2_rot_gemv_kernel[slot] = k;
        return k;
    }
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (with_shared) {
        if (stage2_gemv_shared_kernel[slot]) |k| return k;
        const k = try buildKernel(
            if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_shared",
            &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n" ++ LUT_HEADER,
            false,
        );
        stage2_gemv_shared_kernel[slot] = k;
        return k;
    }
    if (stage2_gemv_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum",
        &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n" ++ LUT_HEADER,
        false,
    );
    stage2_gemv_kernel[slot] = k;
    return k;
}

fn getStage1GemvI8Kernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_gemv_i8_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_i8_m8", slot - 1) else "hint4l_moe_gemv_i8",
        &.{ "XQ", "XS", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 8\n#define HINT4_N_LUT 256\n", slot - 1) else "#define HINT4_MOE_MODE 8\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    stage1_gemv_i8_kernel[slot] = k;
    return k;
}

fn getStage2GemvI8Kernel(with_shared: bool, n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (with_shared) {
        if (stage2_gemv_i8_shared_kernel[slot]) |k| return k;
        const k = try buildKernel(
            if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_shared_i8_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_shared_i8",
            &.{ "ACT_Q", "ACT_S", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            if (slot != 0) m8Header("#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n", slot - 1) else "#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n" ++ LUT_HEADER,
            false,
        );
        stage2_gemv_i8_shared_kernel[slot] = k;
        return k;
    }
    if (stage2_gemv_i8_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_i8_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_i8",
        &.{ "ACT_Q", "ACT_S", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n", slot - 1) else "#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n" ++ LUT_HEADER,
        false,
    );
    stage2_gemv_i8_kernel[slot] = k;
    return k;
}

fn getCoopGemmKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (coop_gemm_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_b256_gemm_m8" else "hint4l_moe_coop_b256_gemm",
        &.{ "XQ", "W", "MS", "XS", "WS", "TILES", "TCOUNT", "RMAP" },
        &.{"Y"},
        if (li == 1) "#define HINT4_MOE_MODE 4\n#define HINT4_N_LUT 256\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 4\n#define HINT4_N_LUT 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    coop_gemm_kernel[li] = k;
    return k;
}

fn getStage2ScatterKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage2_scatter_b256_m8" else "hint4l_moe_coop_stage2_scatter_b256",
        &.{ "XQ", "W", "MS", "XS", "WS", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        if (li == 1) "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 256\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_kernel[li] = k;
    return k;
}

fn getStage2ScatterDetI32Kernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_det_i32_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage2_scatter_det_i32_b256_m8" else "hint4l_moe_coop_stage2_scatter_det_i32_b256",
        &.{ "XQ", "W", "MS", "XS", "WS", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "Y_HI", "Y_OVF" },
        if (li == 1) "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 256\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 16\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_det_i32_kernel[li] = k;
    return k;
}

fn getStage1SwigluQuantKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_swiglu_quant_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage1_swiglu_quant_b256_m8" else "hint4l_moe_coop_stage1_swiglu_quant_b256",
        &.{ "XQ", "W_GU", "MS_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        if (li == 1) "#define HINT4_MOE_MODE 6\n#define HINT4_N_LUT 256\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 6\n#define HINT4_N_LUT 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    stage1_swiglu_quant_kernel[li] = k;
    return k;
}

fn getRoutePairTilesKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (route_pair_tiles_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_pair_tiles",
        &.{ "TILES", "TCOUNT" },
        &.{ "PTILES", "PCOUNT" },
        "#define HINT4_MOE_MODE 13\n",
        false,
    );
    route_pair_tiles_kernel = k;
    return k;
}

fn getRouteQuadTilesKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (route_quad_tiles_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_quad_tiles",
        &.{ "TILES", "TCOUNT" },
        &.{ "QUADS", "QCOUNT" },
        "#define HINT4_MOE_MODE 20\n",
        false,
    );
    route_quad_tiles_kernel = k;
    return k;
}

fn getStage1SwigluQuantPairMKernel(n_lut: u32, s1_mode: u8) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    const mi: usize = @min(@as(usize, s1_mode), 2);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_swiglu_quant_pairm_kernel[li][mi]) |k| return k;
    const kname: [*:0]const u8 = if (li == 1) switch (mi) {
        0 => "hint4l_moe_coop_stage1_swiglu_quant_pairm_m8_s0",
        1 => "hint4l_moe_coop_stage1_swiglu_quant_pairm_m8_s1",
        else => "hint4l_moe_coop_stage1_swiglu_quant_pairm_m8_s2",
    } else switch (mi) {
        0 => "hint4l_moe_coop_stage1_swiglu_quant_pairm_n16_s0",
        1 => "hint4l_moe_coop_stage1_swiglu_quant_pairm_n16_s1",
        else => "hint4l_moe_coop_stage1_swiglu_quant_pairm_n16_s2",
    };
    const hdr: [*:0]const u8 = if (li == 1) switch (mi) {
        0 => "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 256\n#define PAIR_S1_MODE 0\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        1 => "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 256\n#define PAIR_S1_MODE 1\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        else => "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 256\n#define PAIR_S1_MODE 2\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
    } else switch (mi) {
        0 => "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 16\n#define PAIR_S1_MODE 0\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        1 => "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 16\n#define PAIR_S1_MODE 1\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        else => "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 16\n#define PAIR_S1_MODE 2\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
    };
    const k = try buildKernel(
        kname,
        &.{ "XQ", "W_GU", "MS_GU", "XS", "WS_GU", "PTILES", "PCOUNT", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_swiglu_quant_pairm_kernel[li][mi] = k;
    return k;
}

fn getStage2ScatterPairMKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_pairm_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage2_scatter_pairm_m8" else "hint4l_moe_coop_stage2_scatter_pairm_n16",
        &.{ "XQ", "W", "MS", "XS", "WS", "PTILES", "PCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        if (li == 1)
            "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 256\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER
        else
            "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_pairm_kernel[li] = k;
    return k;
}

fn getStage2ScatterPairMDetI32Kernel(n_lut: u32, det_mode: u8) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (det_mode == 5) {
        if (stage2_scatter_pairm_det5_kernel[li]) |k| return k;
        const k = try buildKernel(
            if (li == 1) "hint4l_moe_coop_stage2_scatter_pairm_det5_m8" else "hint4l_moe_coop_stage2_scatter_pairm_det5_n16",
            &.{ "XQ", "W", "MS", "XS", "WS", "PTILES", "PCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" },
            if (li == 1)
                "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 256\n#define HINT4_DET_I32_MODE 5\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER
            else
                "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 16\n#define HINT4_DET_I32_MODE 5\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
            true,
        );
        stage2_scatter_pairm_det5_kernel[li] = k;
        return k;
    }
    if (stage2_scatter_pairm_det_i32_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage2_scatter_pairm_det_i32_m8" else "hint4l_moe_coop_stage2_scatter_pairm_det_i32_n16",
        &.{ "XQ", "W", "MS", "XS", "WS", "PTILES", "PCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "Y_HI", "Y_OVF" },
        if (li == 1)
            "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 256\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER
        else
            "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 16\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_pairm_det_i32_kernel[li] = k;
    return k;
}

fn getStage2Det5InlineKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_det5_inline_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_stage2_det5_inline_b256",
        &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" },
        "#define HINT4_MOE_MODE 18\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_det5_inline_kernel = k;
    return k;
}

fn getStage2Det5InlineQuadKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_det5_inline_quad_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_stage2_det5_inline_quad_b256",
        &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "QUADS", "QCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" },
        "#define HINT4_MOE_MODE 19\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_det5_inline_quad_kernel = k;
    return k;
}

fn getDet5BuildTableKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (det5_build_table_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "OVF_IDX", "OVF_VAL", "OVF_CNT" };
    const outs = [_][*:0]const u8{ "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT" };
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(
        "hint4l_moe_det5_build_table",
        in_vec,
        out_vec,
        hint8_moe_fused.FUSED_SRC,
        "#define FUSED_MOE_MODE 46\n#include <metal_atomic>\n",
        true,
        true,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    det5_build_table_kernel = k;
    return k;
}

fn finalizeHint4lDet5(
    y_acc: mlx.mlx_array,
    ovf_idx: mlx.mlx_array,
    ovf_val: mlx.mlx_array,
    ovf_cnt: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const k_bt = try getDet5BuildTableKernel();
    _ = std.c.pthread_mutex_lock(&g_mu);
    const c_bt = det5_build_table_cfg orelse blk_bt: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const ht_sh = [_]c_int{524288};
        const bloom_sh = [_]c_int{4096};
        const stat_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &bloom_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &stat_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 262144, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        det5_build_table_cfg = c;
        break :blk_bt c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const bt_ins = [_]mlx.mlx_array{ ovf_idx, ovf_val, ovf_cnt };
    const bt_iv = mlx.mlx_vector_array_new_data(&bt_ins, bt_ins.len);
    defer _ = mlx.mlx_vector_array_free(bt_iv);
    var bt_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bt_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&bt_ov, k_bt, bt_iv, c_bt, s));

    var ht_key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ht_key);
    var ht_val = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ht_val);
    var ovf_bloom = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ovf_bloom);
    var ht_stat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ht_stat);
    try mlx.check(mlx.mlx_vector_array_get(&ht_key, bt_ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ht_val, bt_ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&ovf_bloom, bt_ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&ht_stat, bt_ov, 3));

    return try hint8_moe_fused.finalizeDetI32Det5Prepared(
        y_acc,
        ht_key,
        ht_val,
        ovf_bloom,
        ht_stat,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_out,
        out_dt,
        s,
    );
}

fn getStage2DetI32FinKernel(shared_mode: u8, with_sync: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (with_sync) {
        if (stage2_det_i32_fin_sync_kernels[shared_mode]) |k| return k;
        const k = switch (shared_mode) {
            2 => try buildKernel(
                "hint4l_moe_det_i32_fin_dual_shared_add_sync",
                &.{ "Y_ACC", "Y_HI", "Y_OVF", "Y_ROW_OVF", "SYNC_IN", "SHARED" },
                &.{"Y"},
                "#define HINT4_MOE_MODE 14\n#define WITH_SHARED 2\n#define WITH_SYNC 1\n",
                false,
            ),
            1 => try buildKernel(
                "hint4l_moe_det_i32_fin_dual_shared_sync",
                &.{ "Y_ACC", "Y_HI", "Y_OVF", "Y_ROW_OVF", "SYNC_IN", "SHARED", "GATE" },
                &.{"Y"},
                "#define HINT4_MOE_MODE 14\n#define WITH_SHARED 1\n#define WITH_SYNC 1\n",
                false,
            ),
            else => try buildKernel(
                "hint4l_moe_det_i32_fin_dual_sync",
                &.{ "Y_ACC", "Y_HI", "Y_OVF", "Y_ROW_OVF", "SYNC_IN" },
                &.{"Y"},
                "#define HINT4_MOE_MODE 14\n#define WITH_SHARED 0\n#define WITH_SYNC 1\n",
                false,
            ),
        };
        stage2_det_i32_fin_sync_kernels[shared_mode] = k;
        return k;
    }
    if (shared_mode == 2) {
        if (stage2_det_i32_fin_shared_add_kernel) |k| return k;
        const k = try buildKernel(
            "hint4l_moe_det_i32_fin_dual_shared_add",
            &.{ "Y_ACC", "Y_HI", "Y_OVF", "SHARED" },
            &.{"Y"},
            "#define HINT4_MOE_MODE 14\n#define WITH_SHARED 2\n",
            false,
        );
        stage2_det_i32_fin_shared_add_kernel = k;
        return k;
    }
    if (shared_mode == 1) {
        if (stage2_det_i32_fin_shared_kernel) |k| return k;
        const k = try buildKernel(
            "hint4l_moe_det_i32_fin_dual_shared",
            &.{ "Y_ACC", "Y_HI", "Y_OVF", "SHARED", "GATE" },
            &.{"Y"},
            "#define HINT4_MOE_MODE 14\n#define WITH_SHARED 1\n",
            false,
        );
        stage2_det_i32_fin_shared_kernel = k;
        return k;
    }
    if (stage2_det_i32_fin_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_det_i32_fin_dual",
        &.{ "Y_ACC", "Y_HI", "Y_OVF" },
        &.{"Y"},
        "#define HINT4_MOE_MODE 14\n#define WITH_SHARED 0\n",
        false,
    );
    stage2_det_i32_fin_kernel = k;
    return k;
}

fn finalizeHint4lDetI32(
    y_acc: mlx.mlx_array,
    y_hi: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return finalizeHint4lDetI32WithShared(y_acc, y_hi, y_ovf, null, null, m_rows, k_out, out_dt, s);
}

fn finalizeHint4lDetI32WithShared(
    y_acc: mlx.mlx_array,
    y_hi: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return finalizeHint4lDetI32WithSharedImpl(y_acc, y_hi, y_ovf, null, null, shared_down_opt, gate_opt, m_rows, k_out, out_dt, s);
}

fn finalizeHint4lDetI32WithSharedSync(
    y_acc: mlx.mlx_array,
    y_hi: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    y_row_ovf: mlx.mlx_array,
    sync_in: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return finalizeHint4lDetI32WithSharedImpl(y_acc, y_hi, y_ovf, y_row_ovf, sync_in, shared_down_opt, gate_opt, m_rows, k_out, out_dt, s);
}

fn finalizeHint4lDetI32WithSharedImpl(
    y_acc: mlx.mlx_array,
    y_hi: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    y_row_ovf_opt: ?mlx.mlx_array,
    sync_in_opt: ?mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const with_sync = y_row_ovf_opt != null and sync_in_opt != null;
    const shared_mode: u8 = if (shared_down_opt != null and gate_opt != null) 1 else if (shared_down_opt != null) 2 else 0;
    const sh_dt: mlx.mlx_dtype = if (shared_mode != 0) mlx.mlx_array_dtype(shared_down_opt.?) else .bfloat16;
    const vec_w: c_int = if (@rem(k_out, 8) == 0 and @divExact(k_out, 8) >= 32) 8 else if (@rem(k_out, 4) == 0) 4 else 1;
    const c_tot = @divExact(k_out, vec_w);
    const tg_x: c_int = @min(@as(c_int, 256), c_tot);
    const tg_y: c_int = if (tg_x <= 32) 4 else if (tg_x == 64) 2 else 1;
    const kern = try getStage2DetI32FinKernel(shared_mode, with_sync);
    const key = Stage2H4DetI32FinCfgKey{
        .m_rows = m_rows,
        .k_out = k_out,
        .sh_dt = sh_dt,
        .out_dt = out_dt,
        .vec_w = vec_w,
        .tg_x = tg_x,
        .tg_y = tg_y,
        .shared_mode = shared_mode,
        .with_sync = with_sync,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_h4_fin_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const grid_x = @divTrunc(c_tot + tg_x - 1, tg_x) * tg_x;
        const grid_y = @divTrunc(m_rows + tg_y - 1, tg_y) * tg_y;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", out_dt));
        if (shared_mode != 0) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SH_T", sh_dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_ROWS", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VEC_W", vec_w));
        try g_s2_h4_fin_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (shared_mode == 1) {
        const gsh = mlx.getShape(gate_opt.?);
        if (gsh.len == 1 and gsh[0] == m_rows) {
            try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
        } else {
            try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, s));
        }
    }

    var ins_buf: [7]mlx.mlx_array = undefined;
    ins_buf[0] = y_acc;
    ins_buf[1] = y_hi;
    ins_buf[2] = y_ovf;
    var n_ins: usize = 3;
    if (with_sync) {
        ins_buf[n_ins] = y_row_ovf_opt.?;
        ins_buf[n_ins + 1] = sync_in_opt.?;
        n_ins += 2;
    }
    if (shared_mode == 1) {
        ins_buf[n_ins] = shared_down_opt.?;
        ins_buf[n_ins + 1] = gate_1d;
        n_ins += 2;
    } else if (shared_mode == 2) {
        ins_buf[n_ins] = shared_down_opt.?;
        n_ins += 1;
    }
    const iv = mlx.mlx_vector_array_new_data(&ins_buf, n_ins);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn getGroupedGemvKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (grouped_gemv_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_grouped_gemv_b256_m8", slot - 1) else "hint4l_moe_grouped_gemv_b256",
        &.{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 7\n#define HINT4_N_LUT 256\n", slot - 1) else "#define HINT4_MOE_MODE 7\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    grouped_gemv_kernel[slot] = k;
    return k;
}

fn getGroupedGemvFastKernel(variant: u8, cnt1_fast: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const slot: usize = @min(@as(usize, variant), 16);
    const slot_ok_cnt1 = (slot <= 2) or (slot >= 8 and slot <= 16);
    const use_c1 = cnt1_fast and slot_ok_cnt1;
    const c_idx: usize = @intFromBool(use_c1);
    if (grouped_gemv_fast_kernel[c_idx][slot]) |k| return k;
    const kname: [*:0]const u8 = if (use_c1) switch (slot) {
        1 => "hint4l_moe_s2_reuse_cnt1f",
        2 => "hint4l_moe_s2_reuse2_cnt1f",
        8 => "hint4l_moe_s2_reuse2_coalesced_cnt1f",
        9 => "hint4l_moe_s2_reuse2_sorted_io_cnt1f",
        10 => "hint4l_moe_s1_swiglu_sorted_cnt1f",
        11 => "hint4l_moe_s1_fix57_cnt1f",
        12 => "hint4l_moe_s1_sorted_out_cnt1f",
        13 => "hint4l_moe_s1_sorted_out_fix57_cnt1f",
        14 => "hint4l_moe_s1_swiglu_sorted_fix57_cnt1f",
        15 => "hint4l_moe_s1_sorted_out_cold_cnt1f",
        16 => "hint4l_moe_s2_reuse2_sorted_io_cold_cnt1f",
        else => "hint4l_moe_grouped_gemv_fast_cnt1f",
    } else switch (slot) {
        1 => "hint4l_moe_s2_reuse",
        2 => "hint4l_moe_s2_reuse2",
        3 => "hint4l_moe_s1_reuse",
        4 => "hint4l_moe_s2_reglut",
        5 => "hint4l_moe_s2_reglut_sx",
        6 => "hint4l_moe_s1_reglut",
        7 => "hint4l_moe_s1_reglut_sy",
        8 => "hint4l_moe_s2_reuse2_coalesced",
        9 => "hint4l_moe_s2_reuse2_sorted_io",
        10 => "hint4l_moe_s1_swiglu_sorted",
        11 => "hint4l_moe_s1_fix57",
        12 => "hint4l_moe_s1_sorted_out",
        13 => "hint4l_moe_s1_sorted_out_fix57",
        14 => "hint4l_moe_s1_swiglu_sorted_fix57",
        15 => "hint4l_moe_s1_sorted_out_cold",
        16 => "hint4l_moe_s2_reuse2_sorted_io_cold",
        else => "hint4l_moe_grouped_gemv_fast",
    };
    const hdr: [*:0]const u8 = if (use_c1) switch (slot) {
        1 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        2 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        8 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 0\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        9 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        10 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_SWIGLU 1\n#define H4_S1_OUT_SORTED 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        11 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_FIX57 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        12 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 0\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        13 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        14 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_SWIGLU 1\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        15 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 0\n#define H4_COLD_OFFSET 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        16 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 1\n#define H4_COLD_OFFSET 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        else => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
    } else switch (slot) {
        1 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 1\n" ++ H4L_FAST_HEADER,
        2 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n" ++ H4L_FAST_HEADER,
        3 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 1\n" ++ H4L_FAST_HEADER,
        4 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 3\n#define H4_SORTED_X 0\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        5 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 3\n#define H4_SORTED_X 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        6 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 2\n#define H4_OUT_SORTED 0\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        7 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 2\n#define H4_OUT_SORTED 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        8 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 0\n" ++ H4L_FAST_HEADER,
        9 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 1\n" ++ H4L_FAST_HEADER,
        10 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_SWIGLU 1\n#define H4_S1_OUT_SORTED 1\n" ++ H4L_FAST_HEADER,
        11 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_FIX57 1\n" ++ H4L_FAST_HEADER,
        12 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 0\n" ++ H4L_FAST_HEADER,
        13 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 1\n" ++ H4L_FAST_HEADER,
        14 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_SWIGLU 1\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 1\n" ++ H4L_FAST_HEADER,
        15 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 0\n#define H4_COLD_OFFSET 1\n" ++ H4L_FAST_HEADER,
        16 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 1\n#define H4_COLD_OFFSET 1\n" ++ H4L_FAST_HEADER,
        else => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ H4L_FAST_HEADER,
    };
    const ins: []const [*:0]const u8 = if (slot == 15 or slot == 16)
        &.{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES", "HOT_META" }
    else
        &.{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" };
    const k = try buildKernel(kname, ins, &.{"Y"}, hdr, false);
    grouped_gemv_fast_kernel[c_idx][slot] = k;
    return k;
}

fn getGroupedS1SharedKernel(fix57: bool, cnt1_fast: bool) !mlx.mlx_fast_metal_kernel {
    const slot: usize = @intFromBool(fix57);
    const c_idx: usize = @intFromBool(cnt1_fast);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (grouped_s1_shared_kernel[c_idx][slot]) |k| return k;
    const kname: [*:0]const u8 = if (cnt1_fast)
        (if (fix57) "hint4l_moe_grp_s1_shared_fix57_cnt1f" else "hint4l_moe_grp_s1_shared_cnt1f")
    else
        (if (fix57) "hint4l_moe_grp_s1_shared_fix57" else "hint4l_moe_grp_s1_shared");
    const hdr: [*:0]const u8 = if (cnt1_fast) (if (fix57)
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 1\n#define H4_S1_REUSE 0\n#define H4_S1_FIX57 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER
    else
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 1\n#define H4_S1_REUSE 0\n#define H4_S1_FIX57 0\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER) else (if (fix57)
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 1\n#define H4_S1_REUSE 0\n#define H4_S1_FIX57 1\n" ++ H4L_FAST_HEADER
    else
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 1\n#define H4_S1_REUSE 0\n#define H4_S1_FIX57 0\n" ++ H4L_FAST_HEADER);
    const ins = [_][*:0]const u8{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES", "W_SH", "WS_SH" };
    const k = try buildKernel(kname, &ins, &.{"Y"}, hdr, false);
    grouped_s1_shared_kernel[c_idx][slot] = k;
    return k;
}

fn getGroupedS2SharedKernel(s2_reuse: u8, cnt1_fast: bool) !mlx.mlx_fast_metal_kernel {
    const slot: usize = @min(@as(usize, s2_reuse), 2);
    const c_idx: usize = @intFromBool(cnt1_fast);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (grouped_s2_shared_kernel[c_idx][slot]) |k| return k;
    const kname: [*:0]const u8 = if (cnt1_fast) switch (slot) {
        1 => "hint4l_moe_grp_s2_shared_r1_cnt1f",
        2 => "hint4l_moe_grp_s2_shared_r2_cnt1f",
        else => "hint4l_moe_grp_s2_shared_cnt1f",
    } else switch (slot) {
        1 => "hint4l_moe_grp_s2_shared_r1",
        2 => "hint4l_moe_grp_s2_shared_r2",
        else => "hint4l_moe_grp_s2_shared",
    };
    const hdr: [*:0]const u8 = if (cnt1_fast) switch (slot) {
        1 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 2\n#define H4_S2_REUSE 1\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        2 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 2\n#define H4_S2_REUSE 2\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        else => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 2\n#define H4_CNT1_FAST 1\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
    } else switch (slot) {
        1 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 2\n#define H4_S2_REUSE 1\n" ++ H4L_FAST_HEADER,
        2 => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 2\n#define H4_S2_REUSE 2\n" ++ H4L_FAST_HEADER,
        else => "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_WITH_SHARED 2\n" ++ H4L_FAST_HEADER,
    };
    const ins = [_][*:0]const u8{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES", "W_SH", "WS_SH" };
    const outs = [_][*:0]const u8{ "Y", "Y_SH" };
    const k = try buildKernel(kname, &ins, &outs, hdr, false);
    grouped_s2_shared_kernel[c_idx][slot] = k;
    return k;
}

fn getGroupSmallM2048Kernel(emit_inv: bool) !mlx.mlx_fast_metal_kernel {
    const slot: usize = @intFromBool(emit_inv);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (group_small_m_2048_kernel[slot]) |k| return k;
    const kname: [*:0]const u8 = if (emit_inv) "hint4l_moe_group_small_m_2048_inv" else "hint4l_moe_group_small_m_2048";
    const hdr: [*:0]const u8 = if (emit_inv)
        "#define HINT4_MOE_MODE 23\n#define EMIT_INV 1\n#include <metal_atomic>\n"
    else
        "#define HINT4_MOE_MODE 23\n#define EMIT_INV 0\n#include <metal_atomic>\n";
    const outs: []const [*:0]const u8 = if (emit_inv)
        &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "INV_PAIR" }
    else
        &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR" };
    const k = try buildKernel(kname, &.{"INDS"}, outs, hdr, false);
    group_small_m_2048_kernel[slot] = k;
    return k;
}

fn getGroupSmallMHybridKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (group_hybrid_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_group_small_m_hybrid",
        &.{"INDS"},
        &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "INV_PAIR", "HOT_TILES", "HOT_META" },
        "#define HINT4_MOE_MODE 23\n#define EMIT_INV 1\n#define EMIT_HOT 1\n#include <metal_atomic>\n",
        false,
    );
    group_hybrid_kernel = k;
    return k;
}

fn getHotS1WsBf16Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (hot_s1_ws_bf16_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_hot_s1_ws_bf16",
        &.{ "X_ROT", "W", "MS", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR", "Y_IN" },
        &.{"SYNC"},
        "#define HINT4_MOE_MODE 24\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    hot_s1_ws_bf16_kernel = k;
    return k;
}

fn getHotS1WsBf16PureOutKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (hot_s1_ws_bf16_pure_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_hot_s1_ws_bf16_pure",
        &.{ "X_ROT", "W", "MS", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR" },
        &.{"Y_OUT"},
        "#define HINT4_MOE_MODE 24\n#define H4_HOT_PURE_OUT 1\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    hot_s1_ws_bf16_pure_kernel = k;
    return k;
}

fn getHotS2WsBf16Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (hot_s2_ws_bf16_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_hot_s2_ws_bf16",
        &.{ "ACT_ROT_SORTED", "W", "MS", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR", "SCORES", "Y_IN" },
        &.{"SYNC"},
        "#define HINT4_MOE_MODE 25\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    hot_s2_ws_bf16_kernel = k;
    return k;
}

fn getHotS2WsBf16PureOutKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (hot_s2_ws_bf16_pure_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_hot_s2_ws_bf16_pure",
        &.{ "ACT_ROT_SORTED", "W", "MS", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR", "SCORES" },
        &.{"Y_OUT"},
        "#define HINT4_MOE_MODE 25\n#define H4_HOT_PURE_OUT 1\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    hot_s2_ws_bf16_pure_kernel = k;
    return k;
}

fn getRouteNaxV2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (route_nax_v2_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_nax_v2",
        &.{"INDS"},
        &.{ "SORTED_PAIR", "INV_PAIR", "TILES", "TILE_META" },
        "#define HINT4_MOE_MODE 26\n#include <metal_atomic>\n",
        false,
    );
    route_nax_v2_kernel = k;
    return k;
}

fn getNaxV2S1Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (nax_v2_s1_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_nax_v2_s1_swiglu",
        &.{ "X_ROT", "W", "MS", "WS", "TILES", "TILE_META", "SORTED_PAIR" },
        &.{"Y_OUT"},
        "#define HINT4_MOE_MODE 27\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER ++ "\n" ++ H4L_NAX_V2_HEADER,
        false,
    );
    nax_v2_s1_kernel = k;
    return k;
}

fn getNaxV2S2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (nax_v2_s2_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_nax_v2_s2",
        &.{ "ACT_ROT_SORTED", "W", "MS", "WS", "TILES", "TILE_META", "SORTED_PAIR", "SCORES" },
        &.{"Y_OUT"},
        "#define HINT4_MOE_MODE 28\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER ++ "\n" ++ H4L_NAX_V2_HEADER,
        false,
    );
    nax_v2_s2_kernel = k;
    return k;
}

fn getInlineI8NaxS1Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (inline_i8_nax_s1_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_inline_i8_nax_s1_swiglu",
        &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TCOUNT", "RMAP" },
        &.{"ACT_SW"},
        "#define HINT4_MOE_MODE 29\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    inline_i8_nax_s1_kernel = k;
    return k;
}

fn getInlineI8NaxS2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (inline_i8_nax_s2_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_inline_i8_nax_s2_det2",
        &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "Y_HI", "Y_OVF", "Y_ROW_OVF" },
        "#define HINT4_MOE_MODE 30\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    inline_i8_nax_s2_kernel = k;
    return k;
}

fn getRouteBm1632KernelLocked() !mlx.mlx_fast_metal_kernel {
    if (route_bm1632_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_bm16_32",
        &.{"INDS"},
        &.{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META" },
        "#define HINT4_MOE_MODE 31\n#include <metal_atomic>\n",
        false,
    );
    route_bm1632_kernel = k;
    return k;
}

fn getRouteBm16WithInvKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (route_bm16_inv_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_bm16_inv",
        &.{"INDS"},
        &.{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" },
        "#define HINT4_MOE_MODE 31\n#define EMIT_INV_PAIR 1\n#include <metal_atomic>\n",
        false,
    );
    route_bm16_inv_kernel = k;
    return k;
}

fn getRouteSplitWithInvKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (route_split_inv_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_split_inv",
        &.{"INDS"},
        &.{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" },
        "#define HINT4_MOE_MODE 31\n#define EMIT_INV_PAIR 1\n#define USE_HOT_MIN_M 1\n#include <metal_atomic>\n",
        false,
    );
    route_split_inv_kernel = k;
    return k;
}

fn getRouteParPass1KernelLocked() !mlx.mlx_fast_metal_kernel {
    if (route_par_pass1_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_par_pass1",
        &.{"INDS"},
        &.{ "LOCAL_RANK", "BLOCK_HIST" },
        "#define HINT4_MOE_MODE 38\n#include <metal_atomic>\n",
        false,
    );
    route_par_pass1_kernel = k;
    return k;
}

fn getRouteParFastInvKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (route_par_fast_inv_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_par_fast_inv",
        &.{"INDS"},
        &.{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" },
        "#define HINT4_MOE_MODE 39\n#define EMIT_INV_PAIR 1\n#define PAR_SINGLE_PASS 1\n#include <metal_atomic>\n",
        false,
    );
    route_par_fast_inv_kernel = k;
    return k;
}

fn getRouteParPass2InvKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (route_par_pass2_inv_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_par_pass2_inv",
        &.{ "INDS", "LOCAL_RANK", "BLOCK_HIST" },
        &.{ "SORTED_PAIR", "RMAP", "TILES", "TILE_META", "INV_PAIR" },
        "#define HINT4_MOE_MODE 39\n#define EMIT_INV_PAIR 1\n#define PAR_SINGLE_PASS 0\n#include <metal_atomic>\n",
        false,
    );
    route_par_pass2_inv_kernel = k;
    return k;
}

fn getRegDirectS1KernelLocked() !mlx.mlx_fast_metal_kernel {
    if (regdirect_s1_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_regdirect_s1_swiglu",
        &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TILE_META", "RMAP" },
        &.{"ACT_SW"},
        "#define HINT4_MOE_MODE 36\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ H4L_PAIR_LUT_HEADER,
        false,
    );
    regdirect_s1_kernel = k;
    return k;
}

fn getRegDirectS1InplaceKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (regdirect_s1_inplace_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_regdirect_s1_swiglu_inplace",
        &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TILE_META", "RMAP", "ACT_SW_IN" },
        &.{"SYNC"},
        "#define HINT4_MOE_MODE 36\n#define INPLACE_OUT 1\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ H4L_PAIR_LUT_HEADER,
        false,
    );
    regdirect_s1_inplace_kernel = k;
    return k;
}

fn getRegDirectS1FuseRqKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (regdirect_s1_fuse_rq_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_regdirect_s1_swiglu_rq",
        &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TILE_META", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        "#define HINT4_MOE_MODE 40\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ SIGN_LUT_HEADER ++ "\n" ++ MPP_HEADER ++ "\n" ++ H4L_PAIR_LUT_HEADER,
        false,
    );
    regdirect_s1_fuse_rq_kernel = k;
    return k;
}

fn getRegDirectS2KernelLocked() !mlx.mlx_fast_metal_kernel {
    if (regdirect_s2_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_regdirect_s2_sorted",
        &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TILE_META", "SORTED_PAIR", "SCORES" },
        &.{"Y2_SORTED"},
        "#define HINT4_MOE_MODE 37\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ H4L_PAIR_LUT_HEADER,
        false,
    );
    regdirect_s2_kernel = k;
    return k;
}

fn getRegDirectS2InplaceKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (regdirect_s2_inplace_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_regdirect_s2_sorted_inplace",
        &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TILE_META", "SORTED_PAIR", "SCORES", "Y2_IN" },
        &.{"SYNC"},
        "#define HINT4_MOE_MODE 37\n#define INPLACE_OUT 1\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ H4L_PAIR_LUT_HEADER,
        false,
    );
    regdirect_s2_inplace_kernel = k;
    return k;
}

fn get2PassS1SwigluRotQKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (two_pass_s1_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_2pass_s1_swiglu_rotq",
        &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TILE_META", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        "#define HINT4_MOE_MODE 32\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    two_pass_s1_kernel = k;
    return k;
}

const DET2_ZERO_INIT_SRC: [*:0]const u8 =
    \\const uint gid = thread_position_in_grid.x;
    \\(void)DEP;
    \\if (gid == 0u) {
    \\  Y_OVF[0] = 0u;
    \\}
    \\for (uint j = gid; j < uint(ROW_OVF_N); j += uint(GRID_X)) {
    \\  Y_ROW_OVF[j] = 0u;
    \\}
    \\device uint4* y4 = (device uint4*)Y;
    \\device uint4* yhi4 = (device uint4*)Y_HI;
    \\for (size_t i = size_t(gid); i < size_t(TOTAL_U4); i += size_t(GRID_X)) {
    \\  y4[i] = uint4(0u);
    \\  yhi4[i] = uint4(0u);
    \\}
;

fn getDet2ZeroInitKernelLocked() !mlx.mlx_fast_metal_kernel {
    if (det2_zero_init_kernel) |k| return k;
    const ins = [_][*:0]const u8{"DEP"};
    const outs = [_][*:0]const u8{ "Y", "Y_HI", "Y_OVF", "Y_ROW_OVF" };
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("hint4l_moe_det2_zero_init", in_vec, out_vec, DET2_ZERO_INIT_SRC, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    det2_zero_init_kernel = k;
    return k;
}

const Det2ZeroBufs = struct {
    y_acc: mlx.mlx_array,
    y_hi: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    y_row_ovf: mlx.mlx_array,

    fn deinit(self: *Det2ZeroBufs) void {
        _ = mlx.mlx_array_free(self.y_acc);
        _ = mlx.mlx_array_free(self.y_hi);
        _ = mlx.mlx_array_free(self.y_ovf);
        _ = mlx.mlx_array_free(self.y_row_ovf);
    }
};

fn det2ZeroInit(dep: mlx.mlx_array, m_rows: c_int, k_dim: c_int, st: mlx.mlx_stream) !Det2ZeroBufs {
    const key = Det2ZeroInitCfgKey{ .m_rows = m_rows, .k_dim = k_dim };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = try getDet2ZeroInitKernelLocked();
        kcfg = g_det2_zero_init_cfgs.get(key) orelse blk_zcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            // MLX fast::metal_kernel promotes inputs <= 4096 bytes to `constant` address space,
            // which forbids casting to `device atomic_uint*` in MODE 33. Pad to >= 8192 bytes
            // (>= 2048 u32s) so Y_OVF and Y_ROW_OVF are always `device` buffers; det2ZeroInit
            // still only zeros `[0]` and `[0..row_ovf_n-1]`.
            const ysh = [_]c_int{ m_rows, k_dim };
            const ovf_sh = [_]c_int{2048};
            const row_ovf_n: c_int = @divTrunc(m_rows + 31, 32);
            const row_ovf_sh = [_]c_int{@max(row_ovf_n, @as(c_int, 2048))};
            const total_u4: c_int = m_rows * @divExact(k_dim, 4);
            const grid_x: c_int = @min(@as(c_int, 65536), @divTrunc(total_u4 + 255, 256) * 256);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ysh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ysh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &row_ovf_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_U4", total_u4));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROW_OVF_N", row_ovf_n));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GRID_X", grid_x));
            try g_det2_zero_init_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_zcfg c;
        };
    }

    const ins = [_]mlx.mlx_array{dep};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var y_acc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_acc);
    var y_hi = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_hi);
    var y_ovf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_ovf);
    var y_row_ovf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_row_ovf);
    try mlx.check(mlx.mlx_vector_array_get(&y_acc, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y_hi, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&y_ovf, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&y_row_ovf, ov, 3));
    return .{ .y_acc = y_acc, .y_hi = y_hi, .y_ovf = y_ovf, .y_row_ovf = y_row_ovf };
}

fn get2PassS2Det2KernelLocked() !mlx.mlx_fast_metal_kernel {
    if (two_pass_s2_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_2pass_s2_det2",
        &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TILE_META", "SORTED_PAIR", "SCORES", "Y_IN", "Y_HI_IN", "Y_OVF_IN", "Y_ROW_OVF_IN" },
        &.{"SYNC_OUT"},
        "#define HINT4_MOE_MODE 33\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    two_pass_s2_kernel = k;
    return k;
}

fn getSelfGrpS1WithSharedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (selfgrp_s1_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_selfgrp_s1_with_shared",
        &.{ "X_ROT", "W", "MS", "WS", "INDS", "W_SGU", "WS_SGU" },
        &.{"Y"},
        "#define HINT4_MOE_MODE 34\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ H4L_FAST_HEADER,
        false,
    );
    selfgrp_s1_kernel = k;
    return k;
}

fn getSelfGrpS2WsumInlineSharedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (selfgrp_s2_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_selfgrp_s2_wsum_inline_shared",
        &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "W_SDN", "WS_SDN", "GATE" },
        &.{"OUT"},
        "#define HINT4_MOE_MODE 35\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ H4L_FAST_HEADER,
        false,
    );
    selfgrp_s2_kernel = k;
    return k;
}

fn getGroupedS1SwigluRotRegLutKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (grouped_s1_swrot_reglut_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_grouped_s1_swiglu_rot_reglut",
        &.{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR" },
        &.{"ACT_ROT_SORTED"},
        "#define HINT4_MOE_MODE 21\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        false,
    );
    grouped_s1_swrot_reglut_kernel = k;
    return k;
}

fn getGroupedS2RegLutDet5Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (grouped_s2_reglut_det5_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_grouped_s2_reglut_det5",
        &.{ "ACT_ROT_SORTED", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" },
        &.{ "Y_ACC", "Y_HI", "Y_OVF" },
        "#define HINT4_MOE_MODE 22\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#include <metal_atomic>\n" ++ LUT_HEADER ++ "\n" ++ H4L_FAST_HEADER,
        true,
    );
    grouped_s2_reglut_det5_kernel = k;
    return k;
}

const GroupMsInfo = struct { gs: c_int, n_lut: u32 };

fn validateGroupAndMs(ms: mlx.mlx_array, group_size: u32, k: c_int) !GroupMsInfo {
    if (group_size != 16 and group_size != 32) return error.TurboNaxBadShape;
    const dt = mlx.mlx_array_dtype(ms);
    if (group_size == 16 and dt == .uint8) {
        const sh = mlx.getShape(ms);
        if (sh.len < 1 or sh[sh.len - 1] != @divExact(k, 16)) return error.TurboNaxBadShape;
        return .{ .gs = 16, .n_lut = 256 };
    }
    const expected_dt: mlx.mlx_dtype = if (group_size == 16) .uint64 else .uint32;
    if (dt != expected_dt) return error.TurboNaxBadShape;
    return .{ .gs = @intCast(group_size), .n_lut = 16 };
}

/// Bit-exact GPU decode of 3D HINT4 MoE weights (`[E, N, K/2] uint8` + `mscales`) to `[E, N, K] int8`.
pub fn unpackHint4lMoeToI8(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return unpackHint4lMoeToI8WithDep(w, ms, null, e, n, k, group_size, s);
}

/// Bit-exact GPU decode of 3D HINT4L MoE weights (`[E, N, K/2] uint8` + `mscales`) to `[E, N, K] int8`,
/// optionally attaching a read-only dependency array (`dep_opt`) to sequence kernel execution on `s`.
pub fn unpackHint4lMoeToI8WithDep(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const unpack_v4 = h4lUnpackV4();
    const umode = h4lUnpackMode();
    const unpack_mode: u8 = if (umode == 3) 3 else if ((umode == 1) or (umode == 2 and k >= 1024)) 1 else 0;
    const v3_shuf = (unpack_mode == 3) and unpackV3ShufEnabled();
    const tg_stage = (unpack_mode == 3) and !v3_shuf and h4lUnpackV3TgStage();
    return unpackHint4lMoeToI8ImplFull(w, ms, dep_opt, 0, e, n, k, group_size, unpack_mode, tg_stage, v3_shuf, unpack_v4, s);
}

/// Bit-exact GPU decode of 3D HINT4L MoE weights (`[E, N, K/2] uint8` + `mscales`) to `[E, N, K] int8`,
/// optionally attaching `dep_opt` and selecting `v1` (zero-shuffle coalesced uint2->uint4) when `n_lut=16, gs=16`.
pub fn unpackHint4lMoeToI8WithDepMode(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    v1: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return unpackHint4lMoeToI8WithDepUnpackMode(w, ms, dep_opt, e, n, k, group_size, if (v1) 1 else 0, false, s);
}

/// Bit-exact GPU decode of 3D HINT4L MoE weights (`[E, N, K/2] uint8` + `mscales`) to `[E, N, K] int8`,
/// explicitly selecting `unpack_mode` (`0`=V0, `1`=V1, `3`=V3 `lut_u16`) and `tg_stage` (V3 coalesced TG staging).
pub fn unpackHint4lMoeToI8WithDepUnpackMode(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    unpack_mode: u8,
    tg_stage: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return unpackHint4lMoeToI8Impl(w, ms, dep_opt, 0, e, n, k, group_size, unpack_mode, tg_stage, false, s);
}

/// Bit-exact GPU decode of 3D HINT4L MoE weights (`[E, N, K/2] uint8` + `mscales`) to `[E, N, K] int8`
/// with explicit `unpack_v4` variant selection (e.g., `6` = register-LUT `0 B` SMEM).
pub fn unpackHint4lMoeToI8WithDepV4(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    unpack_v4: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return unpackHint4lMoeToI8ImplFull(w, ms, dep_opt, 0, e, n, k, group_size, 0, false, false, unpack_v4, s);
}

/// Bit-exact GPU decode of a contiguous expert slice `[e_off .. e_off + e_count]` from `[E, N, K/2]`
/// into a standalone `[e_count, N, K] int8` buffer (honoring `TNX_H4L_UNPACK_V3` / `TNX_H4L_UNPACK_V`).
pub fn unpackHint4lMoeSliceToI8(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e_off: c_int,
    e_count: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const unpack_v4 = h4lUnpackV4();
    const umode = h4lUnpackMode();
    const unpack_mode: u8 = if (umode == 3) 3 else if ((umode == 1) or (umode == 2 and k >= 1024)) 1 else 0;
    const v3_shuf = (unpack_mode == 3) and unpackV3ShufEnabled();
    const tg_stage = (unpack_mode == 3) and !v3_shuf and h4lUnpackV3TgStage();
    if (e_off < 0 or e_count < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    const w_sh = mlx.getShape(w);
    const ms_sh = mlx.getShape(ms);
    if (w_sh.len != 3 or w_sh[0] < e_off + e_count or w_sh[1] != n or w_sh[2] != @divExact(k, 2)) {
        return error.TurboNaxBadShape;
    }
    if (ms_sh.len != 3 or ms_sh[0] < e_off + e_count or ms_sh[1] != n) {
        return error.TurboNaxBadShape;
    }
    return unpackHint4lMoeToI8ImplFull(w, ms, dep_opt, e_off * n, e_count, n, k, group_size, unpack_mode, tg_stage, v3_shuf, unpack_v4, s);
}

/// Bit-exact GPU decode of a contiguous expert slice `[e_off .. e_off + e_count]` from `[E, N, K/2]`
/// into `[e_count, N, K] int8` with explicit `unpack_mode` (`0`=V0, `1`=V1, `3`=V3) and `tg_stage`.
pub fn unpackHint4lMoeSliceToI8UnpackMode(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e_off: c_int,
    e_count: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    unpack_mode: u8,
    tg_stage: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (e_off < 0 or e_count < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    const w_sh = mlx.getShape(w);
    const ms_sh = mlx.getShape(ms);
    if (w_sh.len != 3 or w_sh[0] < e_off + e_count or w_sh[1] != n or w_sh[2] != @divExact(k, 2)) {
        return error.TurboNaxBadShape;
    }
    if (ms_sh.len != 3 or ms_sh[0] < e_off + e_count or ms_sh[1] != n) {
        return error.TurboNaxBadShape;
    }
    return unpackHint4lMoeToI8Impl(w, ms, dep_opt, e_off * n, e_count, n, k, group_size, unpack_mode, tg_stage, false, s);
}

/// Bit-exact GPU decode of expert slice `[e_off .. e_off + e_count]` with explicit `unpack_v4` selection.
pub fn unpackHint4lMoeSliceToI8V4(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    e_off: c_int,
    e_count: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    unpack_v4: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (e_off < 0 or e_count < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    const w_sh = mlx.getShape(w);
    const ms_sh = mlx.getShape(ms);
    if (w_sh.len != 3 or w_sh[0] < e_off + e_count or w_sh[1] != n or w_sh[2] != @divExact(k, 2)) {
        return error.TurboNaxBadShape;
    }
    if (ms_sh.len != 3 or ms_sh[0] < e_off + e_count or ms_sh[1] != n) {
        return error.TurboNaxBadShape;
    }
    return unpackHint4lMoeToI8ImplFull(w, ms, dep_opt, e_off * n, e_count, n, k, group_size, 0, false, false, unpack_v4, s);
}

fn unpackHint4lMoeToI8Impl(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    row_off: c_int,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    unpack_mode: u8,
    tg_stage: bool,
    v3_shuf: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return unpackHint4lMoeToI8ImplFull(w, ms, dep_opt, row_off, e, n, k, group_size, unpack_mode, tg_stage, v3_shuf, 0, s);
}

fn unpackHint4lMoeToI8ImplFull(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    row_off: c_int,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    unpack_mode: u8,
    tg_stage: bool,
    v3_shuf: bool,
    unpack_v4: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (row_off < 0 or e < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;
    const with_dep = dep_opt != null;
    const k_chunks16: usize = @intCast(@divExact(k, 16));
    const w_off16_even: bool = @rem(@as(usize, @intCast(row_off)) * k_chunks16, 2) == 0;
    const resolved_v4: u8 = switch (unpack_v4) {
        9 => if (k >= 1024) @as(u8, 5) else 3,
        10 => if (k >= 1024) @as(u8, 5) else 6,
        11 => if (k >= 1024) @as(u8, 4) else 3,
        12 => if (k >= 1024) @as(u8, 7) else 3,
        else => unpack_v4,
    };
    const eff_v4: u8 = if (gm.n_lut == 16 and gs == 16 and ((resolved_v4 >= 1 and resolved_v4 <= 3) or resolved_v4 == 6 or ((resolved_v4 == 4 or resolved_v4 == 5 or resolved_v4 == 7 or resolved_v4 == 8) and @rem(k, 32) == 0 and w_off16_even))) resolved_v4 else 0;
    const eff_mode: u8 = if (eff_v4 == 0 and gm.n_lut == 16 and gs == 16 and (unpack_mode == 1 or unpack_mode == 3)) unpack_mode else 0;
    const eff_shuf: bool = (eff_mode == 3) and v3_shuf;
    const eff_tg: bool = (eff_mode == 3) and !eff_shuf and tg_stage;

    const kern = try getUnpackKernel(gm.n_lut, with_dep, eff_mode, eff_tg, eff_shuf, eff_v4);
    const key = UnpackH4CfgKey{
        .e = e,
        .n = n,
        .k = k,
        .row_off = row_off,
        .gs = gs,
        .n_lut = gm.n_lut,
        .with_dep = with_dep,
        .unpack_mode = eff_mode,
        .tg_stage = eff_tg,
        .v3_shuf = eff_shuf,
        .unpack_v4 = eff_v4,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_unpack_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ e, n, k };
        const total_rows = e * n;
        const total_chunks16: usize = @as(usize, @intCast(total_rows)) * k_chunks16;
        const chunks_per_tg: usize = if (eff_v4 >= 3) (256 * 32) else if (gm.n_lut == 16 and gs == 16 and eff_v4 == 0 and (eff_mode == 0 or eff_shuf)) (256 * 16) else (256 * 8);
        const num_tgs: usize = (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg;
        const grid_x: c_int = @intCast(num_tgs * 256);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 3, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_ROWS", total_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROW_OFF", row_off));
        try g_unpack_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const in_vec = if (dep_opt) |dep| blk_in: {
        const ins_dep = [_]mlx.mlx_array{ w, ms, dep };
        break :blk_in mlx.mlx_vector_array_new_data(&ins_dep, ins_dep.len);
    } else blk_in: {
        const ins_no = [_]mlx.mlx_array{ w, ms };
        break :blk_in mlx.mlx_vector_array_new_data(&ins_no, ins_no.len);
    };
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_vector_array_get(&q, out_vec, 0));
    return q;
}

/// Gather-GEMV over pre-rotated activations (`X_ROT`) for HINT4 3D experts (`M = 1..32`).
pub fn moeGemvHint4lB256(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeGemvHint4lB256Mode(x_rot, w, ms, ws, inds, total_pairs, n, k, topk, is_stage1, group_size, out_dt, h4lS1FastMode(), s);
}

fn moeGemvHint4lB256Mode(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast_mode: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    if (fast_mode != 0 and gm.n_lut == 16 and gs == 16) {
        const eff_fast_mode: u8 = switch (fast_mode) {
            3 => if (total_pairs <= 2 * topk) 1 else 2,
            4, 5 => 1,
            else => fast_mode,
        };
        const sgs: c_int = if (fast_mode == 5 and total_pairs > 5 * topk) 8 else if (eff_fast_mode == 2) 4 else 2;
        const rows_sg: c_int = 2;
        const kern = try getGemvS1FastKernel(eff_fast_mode);
        const fkey = GemvH4S1FastCfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .fast_mode = eff_fast_mode, .sgs = sgs, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_gemv_h4_s1_fast_cfgs.get(fkey) orelse blk_fcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ total_pairs, n };
            const n_blocks = @divTrunc(n + sgs * rows_sg - 1, sgs * rows_sg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, total_pairs));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
            try g_gemv_h4_s1_fast_cfgs.put(std.heap.c_allocator, fkey, c);
            break :blk_fcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
        return y;
    }

    const batch_topk = false;
    const est_m: c_int = @max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk));
    const rows_sg: c_int = if (!batch_topk and gm.n_lut == 256 and is_stage1) m8Stage1RowsSg(total_pairs, n) else 1;
    const grid_y = if (batch_topk) @divExact(total_pairs, topk) else total_pairs;
    const kern = try getGemvKernel(gm.n_lut, est_m);
    const key = GemvH4CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .batch_topk = batch_topk, .rows_sg = rows_sg, .gs = gs, .n_lut = gm.n_lut, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_gemv_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = if (rows_sg == 2) @divExact(n, 16) else @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BATCH_TOPK", @intFromBool(batch_topk)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_gemv_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Fused Stage-1 gather-GEMV over HINT4 routed experts + dense HINT8 `shared_gate_up [N, K]` -> `[M*topk + M, N]`.
pub fn moeGemvHint4lB256WithShared(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [N, K] int8
    ws_sgu: mlx.mlx_array, // [K/256, N] f32
    m_rows: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeGemvHint4lB256WithSharedMode(x_rot, w, ms, ws, inds, w_sgu, ws_sgu, m_rows, n, k, topk, group_size, out_dt, h4lS1FastMode(), s);
}

fn moeGemvHint4lB256WithSharedMode(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [N, K] int8
    ws_sgu: mlx.mlx_array, // [K/256, N] f32
    m_rows: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast_mode: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const total_pairs = m_rows * topk;
    if (m_rows < 1 or topk < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;
    const wsg_sh = mlx.getShape(w_sgu);
    const wss_sh = mlx.getShape(ws_sgu);
    if (wsg_sh.len != 2 or wsg_sh[0] != n or wsg_sh[1] != k) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(k, 256) or wss_sh[1] != n) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;
    const total_rows = total_pairs + m_rows;

    if (fast_mode != 0 and !(fast_mode == 4 and m_rows >= 6) and gm.n_lut == 16 and gs == 16) {
        const eff_fast_mode: u8 = switch (fast_mode) {
            3 => if (m_rows <= 2) 1 else 2,
            4, 5 => 1,
            else => fast_mode,
        };
        const sgs: c_int = if (fast_mode == 5 and m_rows >= 6) 8 else if (eff_fast_mode == 2) 4 else 2;
        const rows_sg: c_int = 2;
        const kern = try getGemvS1SharedFastKernel(eff_fast_mode);
        const fkey = GemvH4S1SharedFastCfgKey{ .m_rows = m_rows, .n = n, .k = k, .topk = topk, .fast_mode = eff_fast_mode, .sgs = sgs, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_gemv_h4_s1_shared_fast_cfgs.get(fkey) orelse blk_fcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ total_rows, n };
            const n_blocks = @divTrunc(n + sgs * rows_sg - 1, sgs * rows_sg);
            const sh_blocks = m_rows;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, total_pairs + sh_blocks));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
            try g_gemv_h4_s1_shared_fast_cfgs.put(std.heap.c_allocator, fkey, c);
            break :blk_fcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds, w_sgu, ws_sgu };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
        return y;
    }

    const kern = try getGemvSharedKernel(gm.n_lut, m_rows);
    const key = GemvH4SharedCfgKey{ .m_rows = m_rows, .n = n, .k = k, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_gemv_h4_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_rows, n };
        const n_blocks = @divTrunc(n + 7, 8);
        const sh_blocks = @divTrunc(m_rows + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs + sh_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BATCH_TOPK", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_gemv_h4_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds, w_sgu, ws_sgu };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}
pub fn moeGemvHint4lStage1Swiglu(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    inter: c_int,
    k: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or inter < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    if (gm.n_lut != 256) return error.TurboNaxBadShape;
    const gs = gm.gs;

    const kern = try getStage1SwigluGemvKernel(@max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk)));
    const key = Stage1SwigluH4CfgKey{ .total_pairs = total_pairs, .inter = inter, .k = k, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_swiglu_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, inter };
        const n_blocks = @divTrunc(inter + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s1_swiglu_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Expert-grouped small-M HINT4 GEMV (`M = 4..32`, Stage-1 or Stage-2 with optional score scaling).
pub fn moeGroupedGemvHint4lB256(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const gm_mode = h4lGrpFastMode();
    const use_fast = (gm_mode == 1) or (gm_mode == 2 and !is_stage1) or (gm_mode == 3 and is_stage1);
    return moeGroupedGemvHint4lB256Mode(x_rot, w, ms, ws, grp, scores_opt, total_pairs, n, k, topk, is_stage1, group_size, out_dt, use_fast, s);
}

fn moeGroupedGemvHint4lB256Mode(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeGroupedGemvHint4lB256ModeWithIters(x_rot, w, ms, ws, grp, scores_opt, total_pairs, n, k, topk, is_stage1, group_size, out_dt, fast, h4lGrpS2Iters(), s);
}

fn moeGroupedGemvHint4lB256ModeWithIters(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast: bool,
    req_s2_iters: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const s2_mode: u8 = if (k == 512 and !is_stage1) resolveH4lS2ReuseMode(total_pairs) else 0;
    const s1_reuse: bool = is_stage1 and k >= 1024 and h4lS1ReuseEnabled();
    return groupedWithReuse(x_rot, w, ms, ws, grp, scores_opt, total_pairs, n, k, topk, is_stage1, group_size, out_dt, fast, req_s2_iters, s2_mode, s1_reuse, s);
}

/// Output of `moeGroupedGemvHint4lS2WithShared`: disjoint `[P, N]` routed weighted outputs
/// and `[M, N]` shared down outputs, ready for zero-copy `hint8_moe_fused.moeSumTopKWithShared`.
pub const GroupedS2WithSharedOut = struct {
    y_routed: mlx.mlx_array,
    y_shared: mlx.mlx_array,

    pub fn deinit(self: *GroupedS2WithSharedOut) void {
        if (self.y_routed.ctx != null) {
            _ = mlx.mlx_array_free(self.y_routed);
            self.y_routed.ctx = null;
        }
        if (self.y_shared.ctx != null) {
            _ = mlx.mlx_array_free(self.y_shared);
            self.y_shared.ctx = null;
        }
    }
};

/// Wave 22B Parallel Grouped+Shared HINT4L Stage-1 (`MODE 17`, `H4_WITH_SHARED == 1`, `grid.z = max_u + ceil(M/8)`):
///   - `z < max_u`: parallel expert-grouped HINT4L L4G16 Stage-1 -> `Y[0 .. P, N]`
///   - `z >= max_u`: parallel HINT8 B256F `shared_gate_up` (`W_SH [N, K]` i8, `WS_SH [K/256, N]` f32) -> `Y[P .. P+M, N]`
/// Emits `Y1_ALL [P + M, N]` for a single fused `swigluRotHint8` launch. Zero host sync, 0-ULP deterministic.
pub fn moeGroupedGemvHint4lS1WithShared(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    w_sgu: mlx.mlx_array,
    ws_sgu: mlx.mlx_array,
    m_rows: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 16 or topk < 1 or topk > 128 or n < 1 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const total_pairs = m_rows * topk;
    if (total_pairs < 1 or total_pairs > 128 or grp.max_u < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .uint8 or mlx.mlx_array_dtype(ms_gu) != .uint64 or mlx.mlx_array_dtype(ws_gu) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;

    const nb_k = @divExact(k, 256);
    const x_sh = mlx.getShape(x_rot);
    if (x_sh.len < 2 or x_sh[x_sh.len - 1] != k or mlx.mlx_array_size(x_rot) < @as(usize, @intCast(m_rows)) * @as(usize, @intCast(k))) {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_gu);
    const wm_sh = mlx.getShape(ms_gu);
    const ws_sh = mlx.getShape(ws_gu);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != n or wq_sh[2] != @divExact(k, 2)) return error.TurboNaxBadShape;
    if (wm_sh.len != 3 or wm_sh[0] != wq_sh[0] or wm_sh[1] != n or wm_sh[2] != nb_k) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != wq_sh[0] or ws_sh[1] != n or ws_sh[2] != nb_k) return error.TurboNaxBadShape;
    const wsg_sh = mlx.getShape(w_sgu);
    const wss_sh = mlx.getShape(ws_sgu);
    if (wsg_sh.len != 2 or wsg_sh[0] != n or wsg_sh[1] != k) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != nb_k or wss_sh[1] != n) return error.TurboNaxBadShape;

    const scores_arr = getDummyOneArr();
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    const fix57 = (k >= 1024) and h4lS1Fix57Enabled();
    const cnt1_fast_s1 = (k >= 1024) and (h4lM17Cnt1FastMode() == 1);
    const kern = try getGroupedS1SharedKernel(fix57, cnt1_fast_s1);
    const sgs: c_int = 8;
    const rows_per_sg: c_int = 2;
    const n_blocks = @divTrunc(n + sgs * rows_per_sg - 1, sgs * rows_per_sg);
    const sh_z_slices: c_int = @divTrunc(m_rows + 7, 8);
    const key = GroupedH4S1SharedCfgKey{
        .m_rows = m_rows,
        .total_pairs = total_pairs,
        .n = n,
        .k = k,
        .topk = topk,
        .max_u = grp.max_u,
        .fix57 = fix57,
        .x_dt = x_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_grouped_h4_s1_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs + m_rows, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, grp.max_u + sh_z_slices));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S2_ITERS", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_U", grp.max_u));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_grouped_h4_s1_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w_gu, ms_gu, ws_gu, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr, w_sgu, ws_sgu };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Wave 22B Parallel Grouped+Shared HINT4L Stage-2 (`MODE 17`, `H4_WITH_SHARED == 2`, `grid.z = max_u + ceil(M/8)`):
///   - `z < max_u`: parallel expert-grouped HINT4L L4G16 Stage-2 (honoring `TNX_H4L_S2_REUSE` + `TNX_H4L_S2_REUSE_MIN_P`) -> `y_routed [P, N]`
///   - `z >= max_u`: parallel HINT8 B256F `shared_down` (`W_SH [N, K]` i8, `WS_SH [K/256, N]` f32) -> `y_shared [M, N]`
/// Consumes `ACT_ROT_ALL [P + M, K]` and emits disjoint `y_routed` + `y_shared` directly for `moeSumTopKWithShared`.
pub fn moeGroupedGemvHint4lS2WithShared(
    act_rot_all: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array,
    ws_sdn: mlx.mlx_array,
    m_rows: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !GroupedS2WithSharedOut {
    if (m_rows < 1 or m_rows > 16 or topk < 1 or topk > 128 or n < 1 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const total_pairs = m_rows * topk;
    if (total_pairs < 1 or total_pairs > 128 or grp.max_u < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(act_rot_all);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ms_dn) != .uint64 or mlx.mlx_array_dtype(ws_dn) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(w_sdn) != .int8 or mlx.mlx_array_dtype(ws_sdn) != .float32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const nb_k = @divExact(k, 256);
    const act_sh = mlx.getShape(act_rot_all);
    if (act_sh.len != 2 or act_sh[0] != total_pairs + m_rows or act_sh[1] != k) return error.TurboNaxBadShape;
    const wq_sh = mlx.getShape(w_dn);
    const wm_sh = mlx.getShape(ms_dn);
    const ws_sh = mlx.getShape(ws_dn);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != n or wq_sh[2] != @divExact(k, 2)) return error.TurboNaxBadShape;
    if (wm_sh.len != 3 or wm_sh[0] != wq_sh[0] or wm_sh[1] != n or wm_sh[2] != nb_k) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != wq_sh[0] or ws_sh[1] != n or ws_sh[2] != nb_k) return error.TurboNaxBadShape;
    const wsd_sh = mlx.getShape(w_sdn);
    const wss_sh = mlx.getShape(ws_sdn);
    if (wsd_sh.len != 2 or wsd_sh[0] != n or wsd_sh[1] != k) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != nb_k or wss_sh[1] != n) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(scores) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    var flat_sc = mlx.mlx_array{ .ctx = null };
    defer if (flat_sc.ctx != null) {
        _ = mlx.mlx_array_free(flat_sc);
    };
    const scores_arr = if (mlx.mlx_array_ndim(scores) != 1) blk_s1: {
        flat_sc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat_sc, scores, &[_]c_int{total_pairs}, 1, st));
        break :blk_s1 flat_sc;
    } else scores;

    const sgs: c_int = 8;
    const req_s2_iters = h4lGrpS2Iters();
    const s2_iters: c_int = if (k == 512) blk_s2i: {
        if (req_s2_iters == 4 and @rem(n, sgs * 8) == 0) break :blk_s2i 4;
        if (req_s2_iters >= 2 and @rem(n, sgs * 4) == 0) break :blk_s2i 2;
        break :blk_s2i 1;
    } else 1;
    const req_reuse = if (k == 512) resolveH4lS2ReuseMode(total_pairs) else 0;
    const s2_reuse: u8 = if (req_reuse == 2 and k == 512 and sdk.mlx_device.naxAvailable())
        2
    else if (req_reuse == 1 and k == 512 and s2_iters == 2 and @rem(n, 32) == 0 and
        topk == 8 and x_dt == .bfloat16 and out_dt == .bfloat16 and sdk.mlx_device.naxAvailable())
        1
    else
        0;

    const cnt1_mode_s2 = h4lM17Cnt1FastMode();
    const cnt1_fast_s2 = (k == 512) and (cnt1_mode_s2 == 1 or cnt1_mode_s2 == 2);
    const kern = try getGroupedS2SharedKernel(s2_reuse, cnt1_fast_s2);
    const rows_per_sg: c_int = 2 * s2_iters;
    const n_blocks = @divTrunc(n + sgs * rows_per_sg - 1, sgs * rows_per_sg);
    const sh_z_slices: c_int = @divTrunc(m_rows + 7, 8);
    const key = GroupedH4S2SharedCfgKey{
        .m_rows = m_rows,
        .total_pairs = total_pairs,
        .n = n,
        .k = k,
        .topk = topk,
        .max_u = grp.max_u,
        .s2_iters = s2_iters,
        .s2_reuse = s2_reuse,
        .x_dt = x_dt,
        .sc_dt = sc_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_grouped_h4_s2_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh_r = [_]c_int{ total_pairs, n };
        const osh_s = [_]c_int{ m_rows, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_r, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh_s, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, grp.max_u + sh_z_slices));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S2_ITERS", s2_iters));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_U", grp.max_u));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_grouped_h4_s2_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_rot_all, w_dn, ms_dn, ws_dn, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr, w_sdn, ws_sdn };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var y_routed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_routed);
    var y_shared = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_shared);
    try mlx.check(mlx.mlx_vector_array_get(&y_routed, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y_shared, ov, 1));
    return .{ .y_routed = y_routed, .y_shared = y_shared };
}

/// Wave 6 MODE 17 Reg-LUT Stage-1 emitting contiguous sorted rows `y1_sorted[p, N]`
/// (feeds `swigluRotHint8` -> `moeGroupedGemvM17RegLutS2SortedX`).
pub fn moeGroupedGemvM17RegLutS1Sorted(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (k < 1024 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    return groupedWithVariant(x_rot, w, ms, ws, grp, null, total_pairs, n, k, topk, true, 16, out_dt, true, 1, 7, s);
}

/// Wave 6 MODE 17 Reg-LUT Stage-2 consuming contiguous sorted `act_rot_sorted[p, K]`
/// and writing standard unsorted `Y[id, N]` (feeds `moeSumTopK[WithShared]` unchanged).
pub fn moeGroupedGemvM17RegLutS2SortedX(
    act_rot_sorted: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (k != 512) return error.TurboNaxBadShape;
    return groupedWithVariant(act_rot_sorted, w, ms, ws, grp, scores, total_pairs, n, k, topk, false, 16, out_dt, true, h4lM17RegLutS2Iters(), 5, s);
}

/// Wave 8A Constant-LUT MODE 17 (`H4_S2_REUSE=2`, `H4_S2_OUT_SORTED=1`, `H4_S2_SORTED_X=0`, `S2_ITERS=2`)
/// Stage-2 reading unsorted `act_rot [total_pairs, K]` and writing coalesced contiguous `y2_sorted [total_pairs, N]`.
pub fn moeGroupedGemvM17S2Coalesced(
    act_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (k != 512) return error.TurboNaxBadShape;
    return groupedWithVariant(act_rot, w, ms, ws, grp, scores_opt, total_pairs, n, k, topk, false, 16, out_dt, true, 2, 8, s);
}

/// Wave 8A Constant-LUT MODE 17 (`H4_S2_REUSE=2`, `H4_S2_OUT_SORTED=1`, `H4_S2_SORTED_X=1`, `S2_ITERS=2`)
/// Stage-2 reading contiguous sorted `act_rot_sorted [total_pairs, K]` and writing coalesced contiguous `y2_sorted [total_pairs, N]`.
pub fn moeGroupedGemvM17S2SortedInOut(
    act_rot_sorted: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (k != 512) return error.TurboNaxBadShape;
    return groupedWithVariant(act_rot_sorted, w, ms, ws, grp, scores_opt, total_pairs, n, k, topk, false, 16, out_dt, true, 2, 9, s);
}

/// Wave 8A Constant-LUT MODE 17 (`H4_S1_REUSE=0`, `H4_S1_SWIGLU=1`, `H4_S1_OUT_SORTED=1`)
/// Stage-1 Gate+Up paired GEMV with fused FP32 SwiGLU, emitting contiguous sorted `act_sw_sorted [total_pairs, inter]`
/// (feeds `hint8_gemv.rotateHint8` -> `moeGroupedGemvM17S2SortedInOut`). Honors `TNX_H4L_S1_FIX57`.
pub fn moeGroupedGemvM17S1SwigluSorted(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    total_pairs: c_int,
    inter: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (k < 1024 or @rem(k, 256) != 0 or inter < 1) return error.TurboNaxBadShape;
    const w_sh = mlx.getShape(w);
    if (w_sh.len != 3 or w_sh[1] != 2 * inter) return error.TurboNaxBadShape;
    const variant: u8 = if (h4lS1Fix57Enabled()) 14 else 10;
    return groupedWithVariant(x_rot, w, ms, ws, grp, null, total_pairs, inter, k, topk, true, 16, out_dt, true, 1, variant, s);
}

/// Wave 10C Constant-LUT MODE 17 (`H4_S1_REUSE=0`, `H4_S1_OUT_SORTED=1`, honoring `TNX_H4L_S1_FIX57`)
/// Stage-1 GEMV emitting contiguous sorted `y1_sorted [total_pairs, 2*inter]`
/// (feeds `swigluRotHint8` -> `moeGroupedGemvM17S2SortedInOut` -> `moeSumTopK[WithShared]Inv`).
pub fn moeGroupedGemvM17S1SortedOut(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (k < 1024 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    const variant: u8 = if (h4lS1Fix57Enabled()) 13 else 12;
    return groupedWithVariant(x_rot, w, ms, ws, grp, null, total_pairs, n, k, topk, true, 16, out_dt, true, 1, variant, s);
}

/// Single owner for the maximum `total_pairs` accepted by all 1-TG 512-pair chunked MoE routers
/// (`moeGroupSmallM2048Impl`, `moeGroupSmallMHybrid`, `moeRouteNaxV2`, `moeRouteBm1632`, `moeRouteBmInvImpl`,
/// and their forward wrappers). Matches `M <= 1024, topk = 8, E <= 256` and fits safely in 16-bit `pair_pack`.
pub const MOE_ROUTE_MAX_PAIRS: c_int = 8192;

fn moeGroupSmallM2048Impl(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    emit_inv: bool,
    st: mlx.mlx_stream,
) !hint8_moe_fused.GroupSmallMOut {
    if (total_pairs <= 1024) {
        return if (emit_inv)
            hint8_moe_fused.moeGroupSmallMWithInv(inds_u32, total_pairs, e_cnt, st)
        else
            hint8_moe_fused.moeGroupSmallM(inds_u32, total_pairs, e_cnt, st);
    }
    if (e_cnt < 1 or e_cnt > 256 or total_pairs > MOE_ROUTE_MAX_PAIRS) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    var inds_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u);
    if (ind_dt == .uint32) {
        try mlx.check(mlx.mlx_array_set(&inds_u, inds_u32));
    } else {
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
    }
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_u) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_u, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_u;

    const max_u = @min(e_cnt, total_pairs);
    const kern = try getGroupSmallM2048Kernel(emit_inv);
    const key = GroupSm2048CfgKey{ .total_pairs = total_pairs, .e_cnt = e_cnt, .max_u = max_u, .emit_inv = emit_inv };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_group_sm_2048_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const ae_sh = [_]c_int{max_u};
        const off_sh = [_]c_int{max_u + 1};
        const one_sh = [_]c_int{1};
        const pair_sh = [_]c_int{total_pairs};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ae_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &off_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        if (emit_inv) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try g_group_sm_2048_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{inds_in};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var active_exp = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(active_exp);
    var exp_off = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(exp_off);
    var num_active = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(num_active);
    var sorted_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_pair);
    var inv_pair: mlx.mlx_array = .{ .ctx = null };
    errdefer if (inv_pair.ctx != null) {
        _ = mlx.mlx_array_free(inv_pair);
    };
    try mlx.check(mlx.mlx_vector_array_get(&active_exp, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&exp_off, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&num_active, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 3));
    if (emit_inv) {
        inv_pair = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&inv_pair, ov, 4));
    }
    return .{
        .active_exp = active_exp,
        .exp_off = exp_off,
        .num_active = num_active,
        .sorted_pair = sorted_pair,
        .max_u = max_u,
        .inv_pair = inv_pair,
    };
}

/// Deterministic expert grouping for up to 8192 pairs (`M <= 1024, topk = 8, E <= 256`).
pub fn moeGroupSmallM2048(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.GroupSmallMOut {
    return moeGroupSmallM2048Impl(inds_u32, total_pairs, e_cnt, false, st);
}

/// Deterministic expert grouping with inverse pair mapping (`inv_pair[orig_pair] = p_sorted`) for up to 8192 pairs.
pub fn moeGroupSmallM2048WithInv(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.GroupSmallMOut {
    return moeGroupSmallM2048Impl(inds_u32, total_pairs, e_cnt, true, st);
}

/// Deterministic expert-grouped + Hot/Cold tile routing for `total_pairs <= 8192` (`M <= 1024, topk = 8, E <= 256`).
pub const GroupHybridOut = struct {
    grp: hint8_moe_fused.GroupSmallMOut,
    hot_tiles: mlx.mlx_array, // [max_hot_tiles, 4] uint32: (ex_id, p_base, cnt, 0)
    hot_meta: mlx.mlx_array, // [2] uint32: (num_hot, num_hot_tiles)
    max_hot_tiles: c_int,
    t_hot: c_int,

    pub fn deinit(self: *GroupHybridOut) void {
        self.grp.deinit();
        if (self.hot_tiles.ctx != null) {
            _ = mlx.mlx_array_free(self.hot_tiles);
            self.hot_tiles.ctx = null;
        }
        if (self.hot_meta.ctx != null) {
            _ = mlx.mlx_array_free(self.hot_meta);
            self.hot_meta.ctx = null;
        }
    }
};

/// Deterministic expert grouping + inverse pair mapping + Hot/Cold tile descriptors (`T_HOT ∈ 1..64`) for ALL `total_pairs <= MOE_ROUTE_MAX_PAIRS`.
pub fn moeGroupSmallMHybrid(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    t_hot: c_int,
    st: mlx.mlx_stream,
) !GroupHybridOut {
    if (total_pairs < 1 or total_pairs > MOE_ROUTE_MAX_PAIRS or e_cnt < 1 or e_cnt > 256 or t_hot < 1 or t_hot > 64) {
        return error.TurboNaxBadShape;
    }
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    var inds_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u);
    if (ind_dt == .uint32) {
        try mlx.check(mlx.mlx_array_set(&inds_u, inds_u32));
    } else {
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
    }
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_u) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_u, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_u;

    const max_u = @min(e_cnt, total_pairs);
    const max_hot_tiles: c_int = @max(@as(c_int, 1), @min(e_cnt, @divTrunc(total_pairs, t_hot)) + @divTrunc(total_pairs, 64));
    const kern = try getGroupSmallMHybridKernel();
    const key = GroupHybridCfgKey{
        .total_pairs = total_pairs,
        .e_cnt = e_cnt,
        .max_u = max_u,
        .max_hot_tiles = max_hot_tiles,
        .t_hot = t_hot,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_group_hybrid_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const ae_sh = [_]c_int{max_u};
        const off_sh = [_]c_int{max_u + 1};
        const one_sh = [_]c_int{1};
        const pair_sh = [_]c_int{total_pairs};
        const ht_sh = [_]c_int{ max_hot_tiles, 4 };
        const hm_sh = [_]c_int{2};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ae_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &off_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &hm_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "T_HOT", t_hot));
        try g_group_hybrid_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{inds_in};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var active_exp = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(active_exp);
    var exp_off = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(exp_off);
    var num_active = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(num_active);
    var sorted_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_pair);
    var inv_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inv_pair);
    var hot_tiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(hot_tiles);
    var hot_meta = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(hot_meta);
    try mlx.check(mlx.mlx_vector_array_get(&active_exp, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&exp_off, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&num_active, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&inv_pair, ov, 4));
    try mlx.check(mlx.mlx_vector_array_get(&hot_tiles, ov, 5));
    try mlx.check(mlx.mlx_vector_array_get(&hot_meta, ov, 6));

    return .{
        .grp = .{
            .active_exp = active_exp,
            .exp_off = exp_off,
            .num_active = num_active,
            .sorted_pair = sorted_pair,
            .max_u = max_u,
            .inv_pair = inv_pair,
        },
        .hot_tiles = hot_tiles,
        .hot_meta = hot_meta,
        .max_hot_tiles = max_hot_tiles,
        .t_hot = t_hot,
    };
}

fn bindDepends(x: mlx.mlx_array, dep: mlx.mlx_array) !mlx.mlx_array {
    const ins = [_]mlx.mlx_array{x};
    const deps = [_]mlx.mlx_array{dep};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    const dv = mlx.mlx_vector_array_new_data(&deps, deps.len);
    defer _ = mlx.mlx_vector_array_free(dv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_depends(&ov, iv, dv));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Output of Wave 11 Hot/Cold Stage-1 and Stage-2.
/// Caller owns both `y` and (when non-null) `dep`, and must pass `dep` into the downstream
/// consumer (`swigluRotHint8WithDep` / `moeSumTopK[WithShared]InvWithDep`) so MLX emits an
/// intra-encoder barrier or cross-encoder fence after the in-place Hot write.
/// When `t_hot == 1` (pure-hot), `dep` is `null` and `y` is a direct MLX output (`Y_OUT`).
pub const HybridStageOut = struct {
    y: mlx.mlx_array,
    dep: ?mlx.mlx_array,
};

/// Wave 11 Zero-Copy Hybrid Hot/Cold Stage-1 (`t_hot == 1`: pure-hot `MODE 24` direct `Y_OUT` with 0 Cold launches;
/// `t_hot > 1`: `MODE 17` Cold tail `FIX57=0` + `MODE 24` BF16 NAX WS Hot head -> `y1_sorted [total_pairs, N]` + `dep`).
pub fn moeHybridHotColdStage1(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    hgrp: *const GroupHybridOut,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !HybridStageOut {
    if (total_pairs < 1 or n < 64 or @rem(n, 64) != 0 or k < 1024 or @rem(k, 256) != 0 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(x_rot) != .bfloat16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, 16, k);
    if (gm.n_lut != 16 or gm.gs != 16) return error.TurboNaxBadShape;

    const n_tiles = @divExact(n, 64);

    if (hgrp.t_hot == 1) {
        // Pure-hot path: 0 Cold launches, direct MLX output Y_OUT [total_pairs, N], dep = null.
        const kern_pure = try getHotS1WsBf16PureOutKernel();
        const pkey = HotS1WsBf16PureCfgKey{
            .total_pairs = total_pairs,
            .n = n,
            .k = k,
            .topk = topk,
            .max_hot_tiles = hgrp.max_hot_tiles,
            .out_dt = out_dt,
        };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg_pure = g_hot_s1_ws_bf16_pure_cfgs.get(pkey) orelse blk_pcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const out_sh = [_]c_int{ total_pairs, n };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * 128, hgrp.max_hot_tiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
            try g_hot_s1_ws_bf16_pure_cfgs.put(std.heap.c_allocator, pkey, c);
            break :blk_pcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins_p = [_]mlx.mlx_array{ x_rot, w, ms, ws, hgrp.hot_tiles, hgrp.hot_meta, hgrp.grp.sorted_pair };
        const iv_p = mlx.mlx_vector_array_new_data(&ins_p, ins_p.len);
        defer _ = mlx.mlx_vector_array_free(iv_p);
        var ov_p = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov_p);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov_p, kern_pure, iv_p, kcfg_pure, s));

        var y_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_out);
        try mlx.check(mlx.mlx_vector_array_get(&y_out, ov_p, 0));
        return .{ .y = y_out, .dep = null };
    }

    // 1. Run Cold S1 first (allocates y1_cold [total_pairs, N], writes cold rows [EXP_OFF[num_hot], total_pairs)).
    const y1_cold = try groupedWithVariantCold(x_rot, w, ms, ws, &hgrp.grp, hgrp.hot_meta, null, total_pairs, n, k, topk, true, 16, out_dt, true, 1, 15, s);
    defer _ = mlx.mlx_array_free(y1_cold);

    // 2. Run Hot S1 second, writing disjoint hot rows [0, EXP_OFF[num_hot]) directly into y1_cold + emitting sync1 [1].
    const kern = try getHotS1WsBf16Kernel();
    const key = HotS1WsBf16CfgKey{
        .n = n,
        .k = k,
        .topk = topk,
        .max_hot_tiles = hgrp.max_hot_tiles,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_hot_s1_ws_bf16_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const sync_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * 128, hgrp.max_hot_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try g_hot_s1_ws_bf16_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, hgrp.hot_tiles, hgrp.hot_meta, hgrp.grp.sorted_pair, y1_cold };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));

    var sync1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync1);
    try mlx.check(mlx.mlx_vector_array_get(&sync1, ov, 0));

    // 3. Bind host-side eval dependency AND return sync1 so downstream kernels bind DEP for Metal barrier/fence.
    const y1_done = try bindDepends(y1_cold, sync1);
    return .{ .y = y1_done, .dep = sync1 };
}

/// Wave 11 Zero-Copy Hybrid Hot/Cold Stage-2 (`t_hot == 1`: pure-hot `MODE 25` direct `Y_OUT` with 0 Cold launches;
/// `t_hot > 1`: `MODE 17` Cold tail `S2_REUSE=2` + `MODE 25` BF16 NAX WS DIRECT_X Hot head -> `y2_sorted [total_pairs, N]` + `dep`).
pub fn moeHybridHotColdStage2(
    act_rot_sorted: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    hgrp: *const GroupHybridOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !HybridStageOut {
    if (total_pairs < 1 or n < 64 or @rem(n, 64) != 0 or k != 512 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_rot_sorted) != .bfloat16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, 16, k);
    if (gm.n_lut != 16 or gm.gs != 16) return error.TurboNaxBadShape;

    var flat_sc = mlx.mlx_array{ .ctx = null };
    defer if (flat_sc.ctx != null) {
        _ = mlx.mlx_array_free(flat_sc);
    };
    const scores_arr = if (scores_opt) |sc| blk_s: {
        flat_sc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat_sc, sc, &[_]c_int{total_pairs}, 1, s));
        break :blk_s flat_sc;
    } else getDummyOneArr();
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const n_tiles = @divExact(n, 64);
    const apply_score = (scores_opt != null);

    if (hgrp.t_hot == 1) {
        // Pure-hot path: 0 Cold launches, direct MLX output Y_OUT [total_pairs, N], dep = null.
        const kern_pure = try getHotS2WsBf16PureOutKernel();
        const pkey = HotS2WsBf16PureCfgKey{
            .total_pairs = total_pairs,
            .n = n,
            .k = k,
            .max_hot_tiles = hgrp.max_hot_tiles,
            .apply_score = apply_score,
            .out_dt = out_dt,
        };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg_pure = g_hot_s2_ws_bf16_pure_cfgs.get(pkey) orelse blk_pcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const out_sh = [_]c_int{ total_pairs, n };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * 128, hgrp.max_hot_tiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(apply_score)));
            try g_hot_s2_ws_bf16_pure_cfgs.put(std.heap.c_allocator, pkey, c);
            break :blk_pcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins_p = [_]mlx.mlx_array{ act_rot_sorted, w, ms, ws, hgrp.hot_tiles, hgrp.hot_meta, hgrp.grp.sorted_pair, scores_arr };
        const iv_p = mlx.mlx_vector_array_new_data(&ins_p, ins_p.len);
        defer _ = mlx.mlx_vector_array_free(iv_p);
        var ov_p = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov_p);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov_p, kern_pure, iv_p, kcfg_pure, s));

        var y_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_out);
        try mlx.check(mlx.mlx_vector_array_get(&y_out, ov_p, 0));
        return .{ .y = y_out, .dep = null };
    }

    // 1. Run Cold S2 first (allocates y2_cold [total_pairs, N], writes cold rows [EXP_OFF[num_hot], total_pairs)).
    const y2_cold = try groupedWithVariantCold(act_rot_sorted, w, ms, ws, &hgrp.grp, hgrp.hot_meta, scores_opt, total_pairs, n, k, topk, false, 16, out_dt, true, 2, 16, s);
    defer _ = mlx.mlx_array_free(y2_cold);

    // 2. Run Hot S2 second, writing disjoint hot rows [0, EXP_OFF[num_hot]) directly into y2_cold + emitting sync2 [1].
    const kern = try getHotS2WsBf16Kernel();
    const key = HotS2WsBf16CfgKey{
        .n = n,
        .k = k,
        .max_hot_tiles = hgrp.max_hot_tiles,
        .apply_score = apply_score,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_hot_s2_ws_bf16_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const sync_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * 128, hgrp.max_hot_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(apply_score)));
        try g_hot_s2_ws_bf16_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_rot_sorted, w, ms, ws, hgrp.hot_tiles, hgrp.hot_meta, hgrp.grp.sorted_pair, scores_arr, y2_cold };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));

    var sync2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync2);
    try mlx.check(mlx.mlx_vector_array_get(&sync2, ov, 0));

    // 3. Bind host-side eval dependency AND return sync2 so downstream kernels bind DEP for Metal barrier/fence.
    const y2_done = try bindDepends(y2_cold, sync2);
    return .{ .y = y2_done, .dep = sync2 };
}

/// Output of Wave 12A deterministic bitmask route + `BM=32` tile emitter (`HINT4_MOE_MODE == 26`).
pub const RouteNaxV2Out = struct {
    sorted_pair: mlx.mlx_array, // [total_pairs] uint32
    inv_pair: mlx.mlx_array, // [total_pairs] uint32
    tiles: mlx.mlx_array, // [max_tiles, 4] uint32: (ex, p0, cnt <= 32, 0)
    tile_meta: mlx.mlx_array, // [2] uint32: (num_active, num_tiles)
    max_tiles: c_int,

    pub fn deinit(self: *RouteNaxV2Out) void {
        if (self.sorted_pair.ctx != null) {
            _ = mlx.mlx_array_free(self.sorted_pair);
            self.sorted_pair.ctx = null;
        }
        if (self.inv_pair.ctx != null) {
            _ = mlx.mlx_array_free(self.inv_pair);
            self.inv_pair.ctx = null;
        }
        if (self.tiles.ctx != null) {
            _ = mlx.mlx_array_free(self.tiles);
            self.tiles.ctx = null;
        }
        if (self.tile_meta.ctx != null) {
            _ = mlx.mlx_array_free(self.tile_meta);
            self.tile_meta.ctx = null;
        }
    }
};

/// Wave 12A `HINT4_MOE_MODE == 26`: deterministic bitmask route + `BM=32` tile emitter
/// for `total_pairs <= MOE_ROUTE_MAX_PAIRS` (8192) and `E <= 256`.
pub fn moeRouteNaxV2(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    st: mlx.mlx_stream,
) !RouteNaxV2Out {
    if (total_pairs < 1 or total_pairs > MOE_ROUTE_MAX_PAIRS or e_cnt < 1 or e_cnt > 256) {
        return error.TurboNaxBadShape;
    }
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    var inds_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u);
    if (ind_dt == .uint32) {
        try mlx.check(mlx.mlx_array_set(&inds_u, inds_u32));
    } else {
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
    }
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_u) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_u, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_u;

    const max_tiles: c_int = @max(@as(c_int, 1), @min(e_cnt, total_pairs) + @divTrunc(total_pairs, 32));
    const kern = try getRouteNaxV2Kernel();
    const key = RouteNaxV2CfgKey{
        .total_pairs = total_pairs,
        .e_cnt = e_cnt,
        .max_tiles = max_tiles,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_route_nax_v2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const pair_sh = [_]c_int{total_pairs};
        const tile_sh = [_]c_int{ max_tiles, 4 };
        const meta_sh = [_]c_int{2};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tile_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &meta_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try g_route_nax_v2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{inds_in};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var sorted_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_pair);
    var inv_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inv_pair);
    var tiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tiles);
    var tile_meta = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tile_meta);
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&inv_pair, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&tile_meta, ov, 3));

    return .{
        .sorted_pair = sorted_pair,
        .inv_pair = inv_pair,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .max_tiles = max_tiles,
    };
}

/// Wave 12A `HINT4_MOE_MODE == 27`: Stage-1 Fused Gate + Up + SwiGLU BF16 NAX (`BM=32, BN=64 [32g+32u], BK=64, NSG=2`,
/// `DIRECT_X`, double-buffered XOR-swizzled 16KB SMEM, `simdgroup_barrier` only -> `[total_pairs, inter]`).
pub fn moeNaxV2Stage1Swiglu(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    rt: *const RouteNaxV2Out,
    total_pairs: c_int,
    inter: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or inter < 32 or @rem(inter, 32) != 0 or k < 256 or @rem(k, 256) != 0 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    if (rt.max_tiles < 1 or mlx.mlx_array_size(rt.sorted_pair) != @as(usize, @intCast(total_pairs))) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(x_rot) != .bfloat16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, 16, k);
    if (gm.n_lut != 16 or gm.gs != 16) return error.TurboNaxBadShape;

    const n_tiles = @divExact(inter, 32);
    const kern = try getNaxV2S1Kernel();
    const key = NaxV2S1CfgKey{
        .total_pairs = total_pairs,
        .inter = inter,
        .k = k,
        .topk = topk,
        .max_tiles = rt.max_tiles,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_nax_v2_s1_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const out_sh = [_]c_int{ total_pairs, inter };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * 64, rt.max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try g_nax_v2_s1_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, rt.tiles, rt.tile_meta, rt.sorted_pair };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, ov, 0));
    return y_out;
}

/// Wave 12A `HINT4_MOE_MODE == 28`: Stage-2 Down BF16 NAX (`BM=32, BN=64, BK=64, NSG=2`, `DIRECT_X`,
/// double-buffered XOR-swizzled 16KB SMEM, `simdgroup_barrier` only -> pure MLX `[total_pairs, n]`).
pub fn moeNaxV2Stage2(
    act_rot_sorted: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    rt: *const RouteNaxV2Out,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 64 or @rem(n, 64) != 0 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (rt.max_tiles < 1 or mlx.mlx_array_size(rt.sorted_pair) != @as(usize, @intCast(total_pairs))) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_rot_sorted) != .bfloat16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, 16, k);
    if (gm.n_lut != 16 or gm.gs != 16) return error.TurboNaxBadShape;

    var flat_sc = mlx.mlx_array{ .ctx = null };
    defer if (flat_sc.ctx != null) {
        _ = mlx.mlx_array_free(flat_sc);
    };
    const scores_arr = if (scores_opt) |sc| blk_s: {
        flat_sc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat_sc, sc, &[_]c_int{total_pairs}, 1, s));
        break :blk_s flat_sc;
    } else getDummyOneArr();
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const n_tiles = @divExact(n, 64);
    const apply_score = (scores_opt != null);
    const kern = try getNaxV2S2Kernel();
    const key = NaxV2S2CfgKey{
        .total_pairs = total_pairs,
        .n = n,
        .k = k,
        .max_tiles = rt.max_tiles,
        .apply_score = apply_score,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_nax_v2_s2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const out_sh = [_]c_int{ total_pairs, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * 64, rt.max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(apply_score)));
        try g_nax_v2_s2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_rot_sorted, w, ms, ws, rt.tiles, rt.tile_meta, rt.sorted_pair, scores_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, ov, 0));
    return y_out;
}

fn moeInlineI8NaxStage1SwigluImpl(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    tile_pair: c_int,
    prepaired: bool,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or inter < 64 or @rem(inter, 64) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (tile_pair != 1 and tile_pair != 2) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu_q) != .uint8 or mlx.mlx_array_dtype(w_gu_m) != .uint64 or
        mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_gu_q);
    const wm_sh = mlx.getShape(w_gu_m);
    const ws_sh = mlx.getShape(ws_gu);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != 2 * inter or wq_sh[2] != @divExact(k_dim, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg = @divExact(k_dim, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != 2 * inter or wm_sh[2] != kg) {
        return error.TurboNaxBadShape;
    }
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != 2 * inter or ws_sh[2] != kg) {
        return error.TurboNaxBadShape;
    }
    const xq_sh = mlx.getShape(xq);
    const xs_sh = mlx.getShape(xs);
    if (xq_sh.len < 2 or xq_sh[xq_sh.len - 1] != k_dim) return error.TurboNaxBadShape;
    if (xs_sh.len < 2 or xs_sh[0] != kg) return error.TurboNaxBadShape;

    const pt_max: c_int = if (tile_pair == 2 and !prepaired)
        @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs))
    else
        max_tiles;
    var pt_out: ?hint8_moe_fused.PairTilesOut = if (tile_pair == 2 and !prepaired)
        try hint8_moe_fused.buildPairTiles(tiles, tcount, pt_max, st)
    else
        null;
    defer if (pt_out) |*pt| pt.deinit();
    const tiles_use = if (pt_out) |pt| pt.tiles else tiles;
    const tcount_use = if (pt_out) |pt| pt.count else tcount;

    const fast_silu = false;
    const kern = try getInlineI8NaxS1Kernel();
    const key = InlineI8NaxS1CfgKey{
        .total_pairs = total_pairs,
        .max_tiles = pt_max,
        .inter = inter,
        .k_dim = k_dim,
        .is_mapped = is_mapped,
        .fast_silu = fast_silu,
        .tile_pair = tile_pair,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_inline_i8_nax_s1_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const sw_sh = [_]c_int{ total_pairs, inter };
        const n_tiles = @divExact(inter, 64);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sw_sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, pt_max * 256, n_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FAST_SILU", @intFromBool(fast_silu)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", tile_pair));
        try g_inline_i8_nax_s1_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_gu_q, w_gu_m, xs, ws_gu, tiles_use, tcount_use, rmap_use };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var act_sw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_sw);
    try mlx.check(mlx.mlx_vector_array_get(&act_sw, ov, 0));
    return act_sw;
}

/// Wave 14A-1 Direct Weight-Stationary Inline HINT4L (`L4G16-H256-B256F`) INT8 NAX Stage-1 + SwiGLU (`MODE 29`).
/// `BM=64, BN=64, BK=64, NSG=8`, `16,384 B` SMEM (2 TGs/core), constant-cache `HINT4_LUT_G16`, 1 scale-fold/FG=256.
/// `tile_pair` = `1` or `2` (`2` pairs consecutive same-expert tiles for hot-expert 2x weight reuse).
/// Emits `act_sw [total_pairs, inter]` (`bfloat16`).
pub fn moeInlineI8NaxStage1Swiglu(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    tile_pair: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeInlineI8NaxStage1SwigluImpl(
        xq,
        w_gu_q,
        w_gu_m,
        xs,
        ws_gu,
        tiles,
        tcount,
        rmap,
        total_pairs,
        max_tiles,
        inter,
        k_dim,
        is_mapped,
        tile_pair,
        false,
        st,
    );
}

/// Wave 14A-1 `moeInlineI8NaxStage1Swiglu` (`MODE 29`) + `hint8_moe_fused.rotQuant256` -> `QuantI8 { q, s }`.
pub fn moeInlineI8NaxStage1SwigluQuant(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    tile_pair: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    if (inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const act_sw = try moeInlineI8NaxStage1SwigluImpl(
        xq,
        w_gu_q,
        w_gu_m,
        xs,
        ws_gu,
        tiles,
        tcount,
        rmap,
        total_pairs,
        max_tiles,
        inter,
        k_dim,
        is_mapped,
        tile_pair,
        false,
        st,
    );
    defer _ = mlx.mlx_array_free(act_sw);
    return try hint8_moe_fused.rotQuant256(act_sw, total_pairs, inter, .bfloat16, st);
}

fn moeInlineI8NaxStage2Det2Impl(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    tile_pair: c_int,
    bn_tile: c_int,
    prepaired: bool,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or m_rows * topk != total_pairs or
        inter < 256 or @rem(inter, 256) != 0)
    {
        return error.TurboNaxBadShape;
    }
    if (tile_pair != 1 and tile_pair != 2) return error.TurboNaxBadShape;
    if (bn_tile != 64 and bn_tile != 128) return error.TurboNaxBadShape;
    if (k_dim < bn_tile or @rem(k_dim, bn_tile) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn_q) != .uint8 or mlx.mlx_array_dtype(w_dn_m) != .uint64 or
        mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (shared_down_opt == null and gate_opt != null) return error.TurboNaxBadShape;
    if (shared_down_opt) |sh_arr| {
        const sh_dt = mlx.mlx_array_dtype(sh_arr);
        if (sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) return error.TurboNaxBadShape;
    }
    if (gate_opt) |gt_arr| {
        const gt_dt = mlx.mlx_array_dtype(gt_arr);
        if (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_dn_q);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != k_dim or wq_sh[2] != @divExact(inter, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg_dn = @divExact(inter, 256);
    const wm_sh = mlx.getShape(w_dn_m);
    const ws_sh = mlx.getShape(ws_dn);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != k_dim or wm_sh[2] != kg_dn) {
        return error.TurboNaxBadShape;
    }
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != k_dim or ws_sh[2] != kg_dn) {
        return error.TurboNaxBadShape;
    }
    const aq_sh = mlx.getShape(act_q);
    const as_sh = mlx.getShape(act_s);
    if (aq_sh.len < 2 or aq_sh[aq_sh.len - 1] != inter) return error.TurboNaxBadShape;
    if (as_sh.len < 2 or as_sh[0] != kg_dn) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(order) < @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(scores) < @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    if (shared_down_opt) |sh_arr| {
        if (mlx.mlx_array_size(sh_arr) < @as(usize, @intCast(m_rows)) * @as(usize, @intCast(k_dim))) {
            return error.TurboNaxBadShape;
        }
    }

    var scores_1d = mlx.mlx_array{ .ctx = null };
    defer if (scores_1d.ctx != null) {
        _ = mlx.mlx_array_free(scores_1d);
    };
    const scores_in = if (mlx.mlx_array_ndim(scores) != 1) blk_sc: {
        scores_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&scores_1d, scores, &[_]c_int{total_pairs}, 1, st));
        break :blk_sc scores_1d;
    } else scores;

    const pt_max: c_int = if (tile_pair == 2 and !prepaired)
        @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs))
    else
        max_tiles;
    var pt_out: ?hint8_moe_fused.PairTilesOut = if (tile_pair == 2 and !prepaired)
        try hint8_moe_fused.buildPairTiles(tiles, tcount, pt_max, st)
    else
        null;
    defer if (pt_out) |*pt| pt.deinit();
    const tiles_use = if (pt_out) |pt| pt.tiles else tiles;
    const tcount_use = if (pt_out) |pt| pt.count else tcount;

    const kern = try getInlineI8NaxS2Kernel();
    const key = InlineI8NaxS2CfgKey{
        .m_rows = m_rows,
        .max_tiles = pt_max,
        .k_dim = k_dim,
        .inter = inter,
        .topk = topk,
        .tile_pair = tile_pair,
        .bn_tile = bn_tile,
        .sc_dt = sc_dt,
        .ord_dt = ord_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_inline_i8_nax_s2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        try hint8_moe_fused.addDetI32Outputs(c, m_rows, k_dim, 2);
        const n_blocks = @divExact(k_dim, bn_tile);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, pt_max * 256, n_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_tile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", tile_pair));
        try g_inline_i8_nax_s2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, tiles_use, tcount_use, order, scores_in };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    if (shared_down_opt != null and gate_opt == null) {
        var y_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_acc);
        var y_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_hi);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&y_hi, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, ov, 2));
        return try finalizeHint4lDetI32WithShared(y_acc, y_hi, y_ovf, shared_down_opt, null, m_rows, k_dim, out_dt, st);
    }
    return try hint8_moe_fused.dispatchDetI32Finalize(ov, shared_down_opt, gate_opt, m_rows, k_dim, 2, out_dt, st);
}

/// Wave 14A-1 Direct Weight-Stationary Inline HINT4L (`L4G16-H256-B256F`) INT8 NAX Stage-2 + Unbounded `DET_I32=2` (`MODE 30`).
/// `BM=64, BN=bn_tile (64 -> 8,192 B SMEM, 64 acc regs; 128 -> 16,384 B SMEM), BK=64, NSG=8`,
/// constant-cache `HINT4_LUT_G16`, 1 scale-fold/FG=256, ZERO float atomics, ZERO `y2_sorted` roundtrip.
/// Shared-expert fusion:
///   - `shared_down_opt == null, gate_opt == null`: pure routed output `[m_rows, k_dim]`
///   - `shared_down_opt != null, gate_opt != null`: fuses `routed + shared_down * sigmoid(gate)` in `DET_I32=2` finalizer
///   - `shared_down_opt != null, gate_opt == null`: fuses pre-gated `routed + shared_down` in `MODE 14` finalizer
pub fn moeInlineI8NaxStage2Det2(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    tile_pair: c_int,
    bn_tile: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeInlineI8NaxStage2Det2Impl(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        shared_down_opt,
        gate_opt,
        total_pairs,
        max_tiles,
        k_dim,
        inter,
        m_rows,
        topk,
        tile_pair,
        bn_tile,
        false,
        out_dt,
        st,
    );
}

/// End-to-end Wave 14A-1 Direct Weight-Stationary Inline INT8 NAX MoE (`M <= 1024`, `total_pairs <= 8192` or larger):
///   1. `hint8_moe_fused.moeRouteTilesB256` (`BM=64` counting sort + tile scan)
///   2. `hint8_moe_fused.buildPairTiles` (once, shared by S1 & S2 when `tile_pair == 2`)
///   3. `MODE 29` (`BM=64 BN=64 BK=64 NSG=8`, `16,384 B` SMEM) + `rotQuant256`
///   4. `MODE 30` (`BM=64 BN=s2_bn BK=64 NSG=8`, `8,192 B` at `64` / `16,384 B` at `128`) + unbounded `DET_I32=2` finalizer
///      (with optional fused `shared_down * sigmoid(gate)` or pre-gated `shared_down` add when `gate_opt == null`).
/// 100% 0-ULP bit-for-bit deterministic (ZERO float atomics, ZERO `y2_sorted` roundtrip).
pub fn moeInlineI8NaxForward(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    inds_u32: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    e_cnt: c_int,
    topk: c_int,
    tile_pair: c_int,
    s2_bn: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or e_cnt < 1 or e_cnt > 256) return error.TurboNaxBadShape;
    if (tile_pair != 1 and tile_pair != 2) return error.TurboNaxBadShape;
    if (s2_bn != 64 and s2_bn != 128) return error.TurboNaxBadShape;
    const total_pairs = m_rows * topk;
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    var inds_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u);
    if (ind_dt == .uint32) {
        try mlx.check(mlx.mlx_array_set(&inds_u, inds_u32));
    } else {
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
    }
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_u) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_u, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_u;

    var rt = try hint8_moe_fused.moeRouteTilesB256(inds_in, total_pairs, e_cnt, topk, st);
    defer rt.deinit();

    const pt_max: c_int = if (tile_pair == 2)
        @min(rt.max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs))
    else
        rt.max_tiles;
    var pt_out: ?hint8_moe_fused.PairTilesOut = if (tile_pair == 2)
        try hint8_moe_fused.buildPairTiles(rt.tiles, rt.count, pt_max, st)
    else
        null;
    defer if (pt_out) |*pt| pt.deinit();
    const tiles_use = if (pt_out) |pt| pt.tiles else rt.tiles;
    const tcount_use = if (pt_out) |pt| pt.count else rt.count;

    const act_sw = try moeInlineI8NaxStage1SwigluImpl(
        xq,
        w_gu_q,
        w_gu_m,
        xs,
        ws_gu,
        tiles_use,
        tcount_use,
        rt.rmap,
        total_pairs,
        pt_max,
        inter,
        k_dim,
        true,
        tile_pair,
        true,
        st,
    );
    defer _ = mlx.mlx_array_free(act_sw);

    var qa = try hint8_moe_fused.rotQuant256(act_sw, total_pairs, inter, .bfloat16, st);
    defer qa.deinit();

    return try moeInlineI8NaxStage2Det2Impl(
        qa.q,
        w_dn_q,
        w_dn_m,
        qa.s,
        ws_dn,
        tiles_use,
        tcount_use,
        rt.order,
        scores,
        shared_down_opt,
        gate_opt,
        total_pairs,
        pt_max,
        k_dim,
        inter,
        m_rows,
        topk,
        tile_pair,
        s2_bn,
        true,
        out_dt,
        st,
    );
}

/// Output of Big Swing #1A deterministic 1-TG bitmask route + exact 2-bucket (`big 17..32` first, then `small 1..16`) tile emitter (`MODE 31`).
pub const RouteBm1632Out = struct {
    sorted_pair: mlx.mlx_array, // [total_pairs] uint32
    rmap: mlx.mlx_array, // [total_pairs] uint32 (sorted_pair[p] / topk)
    tiles: mlx.mlx_array, // [max_tiles, 4] uint32: (ex, p0, cnt <= tile_bm, 0)
    tile_meta: mlx.mlx_array, // [4] uint32: (num_active, num_tiles, num_big_tiles, num_sml_tiles)
    max_tiles: c_int,
    tile_bm: c_int,

    pub fn deinit(self: *RouteBm1632Out) void {
        if (self.sorted_pair.ctx != null) {
            _ = mlx.mlx_array_free(self.sorted_pair);
            self.sorted_pair.ctx = null;
        }
        if (self.rmap.ctx != null) {
            _ = mlx.mlx_array_free(self.rmap);
            self.rmap.ctx = null;
        }
        if (self.tiles.ctx != null) {
            _ = mlx.mlx_array_free(self.tiles);
            self.tiles.ctx = null;
        }
        if (self.tile_meta.ctx != null) {
            _ = mlx.mlx_array_free(self.tile_meta);
            self.tile_meta.ctx = null;
        }
    }
};

/// Big Swing #1A `HINT4_MOE_MODE == 31` (`hint4l_moe_route_bm16_32`):
/// 1-TG (`16,384 B` SMEM union `hist`/`masks[16][256]`) deterministic bitmask scatter (`<= 512` single-pass fast path) +
/// exact 2-bucket (`big 17..32` first, then `small 1..16`) tile emitter (`tile_bm` = `32` or `16`) for `total_pairs <= 8192`, `e_cnt <= 256`.
pub fn moeRouteBm1632(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    tile_bm: c_int,
    st: mlx.mlx_stream,
) !RouteBm1632Out {
    if (total_pairs < 1 or total_pairs > MOE_ROUTE_MAX_PAIRS or e_cnt < 1 or e_cnt > 256 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    if (tile_bm != 16 and tile_bm != 32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    // Zero-overhead fast path when caller already provides 1D uint32 (avoids per-layer mlx_array_new/set/free).
    var inds_u = mlx.mlx_array{ .ctx = null };
    defer if (inds_u.ctx != null) {
        _ = mlx.mlx_array_free(inds_u);
    };
    const inds_typed = if (ind_dt == .uint32) inds_u32 else blk_cast: {
        inds_u = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
        break :blk_cast inds_u;
    };
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_typed) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_typed, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_typed;

    const max_tiles: c_int = @max(@as(c_int, 1), @min(e_cnt, total_pairs) + @divTrunc(total_pairs, tile_bm));
    const key = RouteBm1632CfgKey{
        .total_pairs = total_pairs,
        .e_cnt = e_cnt,
        .topk = topk,
        .tile_bm = tile_bm,
        .max_tiles = max_tiles,
    };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = try getRouteBm1632KernelLocked();
        kcfg = g_route_bm1632_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const pair_sh = [_]c_int{total_pairs};
            const tile_sh = [_]c_int{ max_tiles, 4 };
            const meta_sh = [_]c_int{4};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tile_sh, 2, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &meta_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM", tile_bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try g_route_bm1632_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
    }

    const ins = [_]mlx.mlx_array{inds_in};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var sorted_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_pair);
    var rmap = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rmap);
    var tiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tiles);
    var tile_meta = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tile_meta);
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&rmap, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&tile_meta, ov, 3));

    return .{
        .sorted_pair = sorted_pair,
        .rmap = rmap,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .max_tiles = max_tiles,
        .tile_bm = tile_bm,
    };
}

fn moe2PassH4lStage1SwigluRotQImpl(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm1632Out,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    simt_max_cnt: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    if (total_pairs < 1 or route.max_tiles < 1 or (route.tile_bm != 16 and route.tile_bm != 32) or
        inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0 or
        simt_max_cnt < 0 or simt_max_cnt > 4)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu_q) != .uint8 or mlx.mlx_array_dtype(w_gu_m) != .uint64 or
        mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_gu_q);
    const wm_sh = mlx.getShape(w_gu_m);
    const ws_sh = mlx.getShape(ws_gu);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != 2 * inter or wq_sh[2] != @divExact(k_dim, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg = @divExact(k_dim, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != 2 * inter or wm_sh[2] != kg) {
        return error.TurboNaxBadShape;
    }
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != 2 * inter or ws_sh[2] != kg) {
        return error.TurboNaxBadShape;
    }
    const xq_sh = mlx.getShape(xq);
    const xs_sh = mlx.getShape(xs);
    if (xq_sh.len < 2 or xq_sh[xq_sh.len - 1] != k_dim) return error.TurboNaxBadShape;
    if (xs_sh.len != 2 or xs_sh[0] != kg or xs_sh[1] < 1) return error.TurboNaxBadShape;
    const rmap_sh = mlx.getShape(route.rmap);
    if (rmap_sh.len != 1 or rmap_sh[0] != total_pairs) return error.TurboNaxBadShape;

    const max_msteps: c_int = if (route.tile_bm == 16) 1 else 2;
    const key = TwoPassS1CfgKey{
        .total_pairs = total_pairs,
        .max_tiles = route.max_tiles,
        .inter = inter,
        .k_dim = k_dim,
        .max_msteps = max_msteps,
        .simt_max_cnt = simt_max_cnt,
    };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = try get2PassS1SwigluRotQKernelLocked();
        kcfg = g_2pass_s1_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const nb_inter = @divExact(inter, 256);
            const q_sh = [_]c_int{ total_pairs, inter };
            const s_sh = [_]c_int{ nb_inter, total_pairs };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 256, route.max_tiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_MSTEPS_T", max_msteps));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SIMT_MAX_CNT", simt_max_cnt));
            try g_2pass_s1_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
    }

    const ins = [_]mlx.mlx_array{ xq, w_gu_q, w_gu_m, xs, ws_gu, route.tiles, route.tile_meta, route.rmap };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, ov, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Big Swing #1A `HINT4_MOE_MODE == 32` (`hint4l_moe_2pass_s1_swiglu_rotq`):
/// Fused Direct HINT4L -> INT8 NAX Stage-1 (`BM<=32, BN=128 [64g+64u], BK=32, NSG=8`, `<= 10,496 B` SMEM) +
/// register-resident SwiGLU + SplitMix64 + FWHT256 + dynamic per-256-block INT8 quant -> `QuantI8 { q [P, inter] i8, s [inter/256, P] f32 }`.
pub fn moe2PassH4lStage1SwigluRotQ(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm1632Out,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    return moe2PassH4lStage1SwigluRotQImpl(xq, w_gu_q, w_gu_m, xs, ws_gu, route, total_pairs, inter, k_dim, h4l2PassSimtMaxCnt(), st);
}

fn moe2PassH4lStage2Det2Impl(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    route: *const RouteBm1632Out,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    simt_max_cnt: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or route.max_tiles < 1 or (route.tile_bm != 16 and route.tile_bm != 32) or
        m_rows < 1 or topk < 1 or m_rows * topk != total_pairs or
        inter < 256 or @rem(inter, 256) != 0 or k_dim < 128 or @rem(k_dim, 128) != 0 or
        @as(i64, m_rows) * @as(i64, k_dim) > 0x7FFFFFFE or
        simt_max_cnt < 0 or simt_max_cnt > 4)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn_q) != .uint8 or mlx.mlx_array_dtype(w_dn_m) != .uint64 or
        mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (shared_down_opt == null and gate_opt != null) return error.TurboNaxBadShape;
    if (shared_down_opt) |sh_arr| {
        const sh_dt = mlx.mlx_array_dtype(sh_arr);
        if (sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(sh_arr) < @as(usize, @intCast(m_rows)) * @as(usize, @intCast(k_dim))) {
            return error.TurboNaxBadShape;
        }
    }
    if (gate_opt) |gt_arr| {
        const gt_dt = mlx.mlx_array_dtype(gt_arr);
        if (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_dn_q);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != k_dim or wq_sh[2] != @divExact(inter, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg_dn = @divExact(inter, 256);
    const wm_sh = mlx.getShape(w_dn_m);
    const ws_sh = mlx.getShape(ws_dn);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != k_dim or wm_sh[2] != kg_dn) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != k_dim or ws_sh[2] != kg_dn) return error.TurboNaxBadShape;
    const aq_sh = mlx.getShape(act_q);
    const as_sh = mlx.getShape(act_s);
    if (aq_sh.len != 2 or aq_sh[0] < total_pairs or aq_sh[1] != inter) return error.TurboNaxBadShape;
    if (as_sh.len != 2 or as_sh[0] != kg_dn or as_sh[1] < total_pairs) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(route.sorted_pair) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(scores) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    // Pass `scores` directly (buildKernel enforces row-contiguity; MODE 33 indexes flat SCORES[orig_pair] without SCORES_shape).
    // Avoids 40 redundant mlx_reshape graph nodes per 40-layer round!
    const max_msteps: c_int = if (route.tile_bm == 16) 1 else 2;
    const key = TwoPassS2CfgKey{
        .m_rows = m_rows,
        .max_tiles = route.max_tiles,
        .k_dim = k_dim,
        .inter = inter,
        .topk = topk,
        .max_msteps = max_msteps,
        .simt_max_cnt = simt_max_cnt,
        .sc_dt = sc_dt,
    };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = try get2PassS2Det2KernelLocked();
        kcfg = g_2pass_s2_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            // Zero-init buffers are allocated by det2ZeroInit (no set_init_value -> hits mlxlc LaunchCached!).
            const sync_sh = [_]c_int{1};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
            const n_blocks = @divExact(k_dim, 128);
            // Grid (n_blocks * 256, max_tiles, 1): dispatches all 16 n_blocks of big tiles concurrently (16x L2 ACT_Q reuse) + smooth tail.
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, route.max_tiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_MSTEPS_T", max_msteps));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SIMT_MAX_CNT", simt_max_cnt));
            try g_2pass_s2_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
    }

    var zbuf = try det2ZeroInit(route.tile_meta, m_rows, k_dim, st);
    defer zbuf.deinit();

    const ins = [_]mlx.mlx_array{
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        route.tiles,
        route.tile_meta,
        route.sorted_pair,
        scores,
        zbuf.y_acc,
        zbuf.y_hi,
        zbuf.y_ovf,
        zbuf.y_row_ovf,
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var sync_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sync_out);
    try mlx.check(mlx.mlx_vector_array_get(&sync_out, ov, 0));

    return try finalizeHint4lDetI32WithSharedSync(
        zbuf.y_acc,
        zbuf.y_hi,
        zbuf.y_ovf,
        zbuf.y_row_ovf,
        sync_out,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        out_dt,
        st,
    );
}

/// Big Swing #1A `HINT4_MOE_MODE == 33` (`hint4l_moe_2pass_s2_det2`):
/// Fused Direct HINT4L -> INT8 NAX Stage-2 (`BM<=32, BN=128, BK=32, NSG=8`, `DIRECT_X`, `8,192 B` SMEM = 32 SGs/core) +
/// unbounded Q31.22 `DET_I32=2` scatter + `finalizeDetI32` (with optional `shared_down_opt` + `gate_opt` fusion).
pub fn moe2PassH4lStage2Det2(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    route: *const RouteBm1632Out,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moe2PassH4lStage2Det2Impl(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        route,
        scores,
        shared_down_opt,
        gate_opt,
        total_pairs,
        k_dim,
        inter,
        m_rows,
        topk,
        h4l2PassSimtMaxCnt(),
        out_dt,
        st,
    );
}

/// End-to-end Big Swing #1A Unified 2-Pass Fused Direct HINT4L -> INT8 NAX MoE with explicit `tile_bm` (`16`, `24`, or `32`):
///   - `tile_bm == 16`: `MAX_MSTEPS_T = 1` pure `BM16` NAX (low-register single-step)
///   - `tile_bm == 32`: `MAX_MSTEPS_T = 2` dynamic `BM16` (`cnt <= 16`) + `BM32` (`17..32`, 2x weight reuse)
///   - `tile_bm == 24`: D4 hybrid (`cnt <= 3` zero-barrier INT8 SIMT, `4..16` 1-step `BM16` NAX, `17..32` 2-step `BM32` NAX)
///   1. `MODE 31` (`moeRouteBm1632`): 1-TG bitmask route (`P <= 512` single-pass) + exact 2-bucket (`17..32` first, `1..16` next) tile emit
///   2. `MODE 32` (`moe2PassH4lStage1SwigluRotQ`): BM<=32 BN=128 (64g+64u) BK=32 NSG=8 <=10,496B SMEM fused Gate+Up+SwiGLU+FWHT256+INT8 quant
///   3. `MODE 33` (`moe2PassH4lStage2Det2`): BM<=32 BN=128 BK=32 NSG=8 DIRECT_X 8,192B SMEM + unbounded Q31.22 DET_I32=2 scatter + `finalizeDetI32`
///      (fuses `routed + s_down * sigmoid(sg_logit)` when both `shared_down_opt` & `gate_opt` are provided, or pre-gated `routed + s_down`).
/// 100% 0-ULP bit-for-bit deterministic (ZERO float atomics, ZERO `y1`/`act_sw`/`y2_sorted` DRAM roundtrips).
pub fn moe2PassH4lForwardWithTileBm(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    inds_u32: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    e_cnt: c_int,
    topk: c_int,
    tile_bm: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or e_cnt < 1 or e_cnt > 256) return error.TurboNaxBadShape;
    if (tile_bm != 16 and tile_bm != 24 and tile_bm != 32) return error.TurboNaxBadShape;
    const total_pairs = m_rows * topk;
    if (total_pairs < 1 or total_pairs > MOE_ROUTE_MAX_PAIRS) return error.TurboNaxBadShape;

    const route_tile_bm: c_int = if (tile_bm == 16) 16 else 32;
    const env_simt = h4l2PassSimtMaxCnt();
    const simt_max_cnt: c_int = if (tile_bm == 24) @max(@as(c_int, 3), env_simt) else env_simt;

    var rt = try moeRouteBm1632(inds_u32, total_pairs, e_cnt, topk, route_tile_bm, st);
    defer rt.deinit();

    var qa = try moe2PassH4lStage1SwigluRotQImpl(
        xq,
        w_gu_q,
        w_gu_m,
        xs,
        ws_gu,
        &rt,
        total_pairs,
        inter,
        k_dim,
        simt_max_cnt,
        st,
    );
    defer qa.deinit();

    return try moe2PassH4lStage2Det2Impl(
        qa.q,
        w_dn_q,
        w_dn_m,
        qa.s,
        ws_dn,
        &rt,
        scores,
        shared_down_opt,
        gate_opt,
        total_pairs,
        k_dim,
        inter,
        m_rows,
        topk,
        simt_max_cnt,
        out_dt,
        st,
    );
}

/// End-to-end Big Swing #1A Unified 2-Pass Fused Direct HINT4L -> INT8 NAX MoE (`MODE 31 -> 32 -> 33 -> finalizeDetI32`),
/// reading `tile_bm` from atomically cached `TNX_H4L_2PASS_TILE_BM` (`32` default, `16`, or `24` D4 dual-bucket).
pub fn moe2PassH4lForward(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    inds_u32: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    e_cnt: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moe2PassH4lForwardWithTileBm(
        xq,
        xs,
        inds_u32,
        scores,
        w_gu_q,
        w_gu_m,
        ws_gu,
        w_dn_q,
        w_dn_m,
        ws_dn,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        inter,
        e_cnt,
        topk,
        h4l2PassTileBm(),
        out_dt,
        st,
    );
}

/// Output of `MODE 31` (`EMIT_INV_PAIR=1`) / Wave 20 `MODE 38`+`39` deterministic route + `INV_PAIR [P] u32` + tile emitter.
pub const RouteBm16WithInvOut = struct {
    sorted_pair: mlx.mlx_array, // [total_pairs] uint32
    rmap: mlx.mlx_array, // [total_pairs] uint32 (sorted_pair[p] / topk)
    tiles: mlx.mlx_array, // [max_tiles, 4] uint32: (ex, p0, cnt <= tile_bm, 0)
    tile_meta: mlx.mlx_array, // [4] uint32: (num_active, num_tiles, num_big_tiles, num_sml_tiles)
    inv_pair: mlx.mlx_array, // [total_pairs] uint32: inv_pair[orig_pair] = sorted_pos
    max_tiles: c_int,
    tile_bm: c_int,
    is_split: bool = false,
    hot_min_m: c_int = 17,
    max_hot_tiles: c_int = 0,
    max_cold_tiles: c_int = 0,

    pub fn deinit(self: *RouteBm16WithInvOut) void {
        if (self.sorted_pair.ctx != null) {
            _ = mlx.mlx_array_free(self.sorted_pair);
            self.sorted_pair.ctx = null;
        }
        if (self.rmap.ctx != null) {
            _ = mlx.mlx_array_free(self.rmap);
            self.rmap.ctx = null;
        }
        if (self.tiles.ctx != null) {
            _ = mlx.mlx_array_free(self.tiles);
            self.tiles.ctx = null;
        }
        if (self.tile_meta.ctx != null) {
            _ = mlx.mlx_array_free(self.tile_meta);
            self.tile_meta.ctx = null;
        }
        if (self.inv_pair.ctx != null) {
            _ = mlx.mlx_array_free(self.inv_pair);
            self.inv_pair.ctx = null;
        }
    }
};

fn moeRouteBmInvImpl(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    tile_bm: c_int,
    hot_min_m: c_int,
    is_split: bool,
    par_route: bool,
    st: mlx.mlx_stream,
) !RouteBm16WithInvOut {
    if (total_pairs < 1 or total_pairs > MOE_ROUTE_MAX_PAIRS or e_cnt < 1 or e_cnt > 256 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    if (tile_bm != 16 and tile_bm != 32) return error.TurboNaxBadShape;
    if (hot_min_m < 1 or hot_min_m > 32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    var inds_u = mlx.mlx_array{ .ctx = null };
    defer if (inds_u.ctx != null) {
        _ = mlx.mlx_array_free(inds_u);
    };
    const inds_typed = if (ind_dt == .uint32) inds_u32 else blk_cast: {
        inds_u = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
        break :blk_cast inds_u;
    };
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_typed) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_typed, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_typed;

    const max_tiles: c_int = if (tile_bm == 32 and hot_min_m <= 17)
        @max(@as(c_int, 1), @min(e_cnt, total_pairs) + @divTrunc(total_pairs, 32))
    else
        @max(@as(c_int, 1), @min(e_cnt, total_pairs) + @divTrunc(total_pairs, 16));

    const max_hot_tiles: c_int = if (is_split)
        @min(@divTrunc(total_pairs, hot_min_m), @min(e_cnt, total_pairs) + @divTrunc(total_pairs, 32))
    else
        0;
    const max_cold_tiles: c_int = if (!is_split)
        0
    else if (hot_min_m <= 1)
        0
    else if (hot_min_m <= 17)
        @min(e_cnt, total_pairs)
    else
        @min(total_pairs, @min(e_cnt * 2, @min(e_cnt, total_pairs) + @divTrunc(total_pairs, 16)));

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);

    if (par_route and total_pairs > 512) {
        // Wave 20 2-launch Multi-TG parallel deterministic route (`MODE 38` + `MODE 39`):
        // B = ceil(P / 256) TGs in parallel, 0 serial hot-expert loops, 100% coalesced INV_PAIR.
        const num_blocks: c_int = @divTrunc(total_pairs + 255, 256);
        const key1 = RouteParPass1CfgKey{
            .total_pairs = total_pairs,
            .e_cnt = e_cnt,
            .num_blocks = num_blocks,
        };
        const key2 = RouteParPass2CfgKey{
            .total_pairs = total_pairs,
            .e_cnt = e_cnt,
            .topk = topk,
            .tile_bm = tile_bm,
            .hot_min_m = hot_min_m,
            .max_tiles = max_tiles,
            .num_blocks = num_blocks,
        };
        var kern1: mlx.mlx_fast_metal_kernel = undefined;
        var kcfg1: mlx.mlx_fast_metal_kernel_config = undefined;
        var kern2: mlx.mlx_fast_metal_kernel = undefined;
        var kcfg2: mlx.mlx_fast_metal_kernel_config = undefined;
        {
            _ = std.c.pthread_mutex_lock(&g_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_mu);
            kern1 = try getRouteParPass1KernelLocked();
            kcfg1 = g_route_par_pass1_cfgs.get(key1) orelse blk_cfg1: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
                const rank_sh = [_]c_int{total_pairs};
                const hist_sh = [_]c_int{ num_blocks, 256 };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &rank_sh, 1, .uint8));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &hist_sh, 2, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_blocks * 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
                try g_route_par_pass1_cfgs.put(std.heap.c_allocator, key1, c);
                break :blk_cfg1 c;
            };
            kern2 = try getRouteParPass2InvKernelLocked();
            kcfg2 = g_route_par_pass2_inv_cfgs.get(key2) orelse blk_cfg2: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
                const pair_sh = [_]c_int{total_pairs};
                const tile_sh = [_]c_int{ max_tiles, 4 };
                const meta_sh = [_]c_int{4};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tile_sh, 2, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &meta_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, num_blocks * 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM", tile_bm));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HOT_MIN_M", hot_min_m));
                try g_route_par_pass2_inv_cfgs.put(std.heap.c_allocator, key2, c);
                break :blk_cfg2 c;
            };
        }

        const ins1 = [_]mlx.mlx_array{inds_in};
        const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
        defer _ = mlx.mlx_vector_array_free(iv1);
        var ov1 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov1);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, kern1, iv1, kcfg1, st));

        var local_rank = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(local_rank);
        var block_hist = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(block_hist);
        try mlx.check(mlx.mlx_vector_array_get(&local_rank, ov1, 0));
        try mlx.check(mlx.mlx_vector_array_get(&block_hist, ov1, 1));

        const ins2 = [_]mlx.mlx_array{ inds_in, local_rank, block_hist };
        const iv2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
        defer _ = mlx.mlx_vector_array_free(iv2);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern2, iv2, kcfg2, st));
    } else if (par_route) {
        // Wave 20 1-launch parallel-scatter fast path for P <= 512 (`MODE 39`, `PAR_SINGLE_PASS=1`).
        const key_pf = RouteSplitInvCfgKey{
            .total_pairs = total_pairs,
            .e_cnt = e_cnt,
            .topk = topk,
            .tile_bm = tile_bm,
            .hot_min_m = hot_min_m,
            .max_tiles = max_tiles,
        };
        var kern_pf: mlx.mlx_fast_metal_kernel = undefined;
        var kcfg_pf: mlx.mlx_fast_metal_kernel_config = undefined;
        {
            _ = std.c.pthread_mutex_lock(&g_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_mu);
            kern_pf = try getRouteParFastInvKernelLocked();
            kcfg_pf = g_route_par_fast_inv_cfgs.get(key_pf) orelse blk_cfg_pf: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
                const pair_sh = [_]c_int{total_pairs};
                const tile_sh = [_]c_int{ max_tiles, 4 };
                const meta_sh = [_]c_int{4};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tile_sh, 2, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &meta_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM", tile_bm));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HOT_MIN_M", hot_min_m));
                try g_route_par_fast_inv_cfgs.put(std.heap.c_allocator, key_pf, c);
                break :blk_cfg_pf c;
            };
        }

        const ins_pf = [_]mlx.mlx_array{inds_in};
        const iv_pf = mlx.mlx_vector_array_new_data(&ins_pf, ins_pf.len);
        defer _ = mlx.mlx_vector_array_free(iv_pf);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern_pf, iv_pf, kcfg_pf, st));
    } else if (hot_min_m != 17) {
        // 1-TG `MODE 31` (`USE_HOT_MIN_M=1`) with custom HOT_MIN_M threshold.
        const key_sp = RouteSplitInvCfgKey{
            .total_pairs = total_pairs,
            .e_cnt = e_cnt,
            .topk = topk,
            .tile_bm = tile_bm,
            .hot_min_m = hot_min_m,
            .max_tiles = max_tiles,
        };
        var kern_sp: mlx.mlx_fast_metal_kernel = undefined;
        var kcfg_sp: mlx.mlx_fast_metal_kernel_config = undefined;
        {
            _ = std.c.pthread_mutex_lock(&g_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_mu);
            kern_sp = try getRouteSplitWithInvKernelLocked();
            kcfg_sp = g_route_split_inv_cfgs.get(key_sp) orelse blk_cfg_sp: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
                const pair_sh = [_]c_int{total_pairs};
                const tile_sh = [_]c_int{ max_tiles, 4 };
                const meta_sh = [_]c_int{4};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tile_sh, 2, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &meta_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM", tile_bm));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HOT_MIN_M", hot_min_m));
                try g_route_split_inv_cfgs.put(std.heap.c_allocator, key_sp, c);
                break :blk_cfg_sp c;
            };
        }

        const ins_sp = [_]mlx.mlx_array{inds_in};
        const iv_sp = mlx.mlx_vector_array_new_data(&ins_sp, ins_sp.len);
        defer _ = mlx.mlx_vector_array_free(iv_sp);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern_sp, iv_sp, kcfg_sp, st));
    } else {
        // Default 1-TG `MODE 31` (`hint4l_moe_route_bm16_inv`, HOT_MIN_M == 17).
        const key = RouteBm1632CfgKey{
            .total_pairs = total_pairs,
            .e_cnt = e_cnt,
            .topk = topk,
            .tile_bm = tile_bm,
            .max_tiles = max_tiles,
        };
        var kern: mlx.mlx_fast_metal_kernel = undefined;
        var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
        {
            _ = std.c.pthread_mutex_lock(&g_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_mu);
            kern = try getRouteBm16WithInvKernelLocked();
            kcfg = g_route_bm16_inv_cfgs.get(key) orelse blk_cfg: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
                const pair_sh = [_]c_int{total_pairs};
                const tile_sh = [_]c_int{ max_tiles, 4 };
                const meta_sh = [_]c_int{4};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tile_sh, 2, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &meta_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM", tile_bm));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
                try g_route_bm16_inv_cfgs.put(std.heap.c_allocator, key, c);
                break :blk_cfg c;
            };
        }

        const ins = [_]mlx.mlx_array{inds_in};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
    }

    var sorted_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_pair);
    var rmap = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rmap);
    var tiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tiles);
    var tile_meta = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tile_meta);
    var inv_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inv_pair);
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&rmap, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&tile_meta, ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&inv_pair, ov, 4));

    return .{
        .sorted_pair = sorted_pair,
        .rmap = rmap,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .inv_pair = inv_pair,
        .max_tiles = max_tiles,
        .tile_bm = tile_bm,
        .is_split = is_split,
        .hot_min_m = hot_min_m,
        .max_hot_tiles = max_hot_tiles,
        .max_cold_tiles = max_cold_tiles,
    };
}

/// Wave 16 `HINT4_MOE_MODE == 31` (`EMIT_INV_PAIR=1`, `hint4l_moe_route_bm16_inv`) / Wave 20 `PAR_ROUTE=1`:
/// Deterministic bitmask route plus `INV_PAIR [total_pairs] u32` (`INV_PAIR[orig_pair] = wp`)
/// so Stage-2 (`MODE 37`) can write `Y2_SORTED` with ZERO atomics and feed `moeSumTopKWithSharedInv` directly.
pub fn moeRouteBm16WithInvPair(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    tile_bm: c_int,
    st: mlx.mlx_stream,
) !RouteBm16WithInvOut {
    return moeRouteBmInvImpl(inds_u32, total_pairs, e_cnt, topk, tile_bm, 17, false, h4lRegDirParRouteEnabled(), st);
}

/// Wave 20 RegDirect route selector: respects `TNX_H4L_REGDIR_SPLIT_BM`, `TNX_H4L_REGDIR_HOT_MIN_M`,
/// `TNX_H4L_REGDIR_BM32`, and `TNX_H4L_REGDIR_PAR_ROUTE`.
pub fn moeRouteRegDirect(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    st: mlx.mlx_stream,
) !RouteBm16WithInvOut {
    const split_bm = h4lRegDirSplitBmEnabled();
    const par_route = h4lRegDirParRouteEnabled();
    if (split_bm) {
        return moeRouteBmInvImpl(inds_u32, total_pairs, e_cnt, topk, 32, h4lRegDirHotMinM(), true, par_route, st);
    }
    const tile_bm: c_int = if (h4lRegDirBm32Enabled()) 32 else 16;
    return moeRouteBmInvImpl(inds_u32, total_pairs, e_cnt, topk, tile_bm, 17, false, par_route, st);
}

fn regDirectS1Dispatch(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    grid_tiles: c_int,
    tile_bm: c_int,
    nsg: c_int,
    grid_swap: u8,
    bn_sg: c_int,
    w_pref: u8,
    bucket_mode: u8,
    inplace_in_opt: ?mlx.mlx_array,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const inter_tg: c_int = nsg * @divExact(bn_sg, 2);
    const tg_threads: c_int = nsg * 32;
    if (total_pairs < 1 or grid_tiles < 1 or (tile_bm != 16 and tile_bm != 32) or
        inter < inter_tg or @rem(inter, inter_tg) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu_q) != .uint8 or mlx.mlx_array_dtype(w_gu_m) != .uint64 or
        mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_gu_q);
    const wm_sh = mlx.getShape(w_gu_m);
    const ws_sh = mlx.getShape(ws_gu);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != 2 * inter or wq_sh[2] != @divExact(k_dim, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg = @divExact(k_dim, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != 2 * inter or wm_sh[2] != kg) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != 2 * inter or ws_sh[2] != kg) return error.TurboNaxBadShape;
    const xq_sh = mlx.getShape(xq);
    const xs_sh = mlx.getShape(xs);
    if (xq_sh.len < 2 or xq_sh[xq_sh.len - 1] != k_dim) return error.TurboNaxBadShape;
    if (xs_sh.len != 2 or xs_sh[0] != kg or xs_sh[1] < 1) return error.TurboNaxBadShape;
    const rmap_sh = mlx.getShape(route.rmap);
    if (rmap_sh.len != 1 or rmap_sh[0] != total_pairs) return error.TurboNaxBadShape;

    const inplace = (inplace_in_opt != null);
    const key = RegDirectS1CfgKey{
        .total_pairs = total_pairs,
        .max_tiles = grid_tiles,
        .inter = inter,
        .k_dim = k_dim,
        .tile_bm = tile_bm,
        .nsg = nsg,
        .grid_swap = grid_swap,
        .bn_sg = bn_sg,
        .w_pref = w_pref,
        .bucket_mode = bucket_mode,
        .inplace = inplace,
    };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = if (inplace) try getRegDirectS1InplaceKernelLocked() else try getRegDirectS1KernelLocked();
        kcfg = g_regdirect_s1_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const n_blocks = @divExact(inter, inter_tg);
            const grid_x: c_int = if (grid_swap != 0) grid_tiles * tg_threads else n_blocks * tg_threads;
            const grid_y: c_int = if (grid_swap != 0) n_blocks else grid_tiles;
            if (inplace) {
                const sync_sh = [_]c_int{1};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
            } else {
                const out_sh = [_]c_int{ total_pairs, inter };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, .bfloat16));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM_T", tile_bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_SG_T", bn_sg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "W_PREF_T", @as(c_int, w_pref)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GRID_SWAP_T", @as(c_int, grid_swap)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BUCKET_MODE_T", @as(c_int, bucket_mode)));
            try g_regdirect_s1_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
    }

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (inplace_in_opt) |act_sw_in| {
        const ins_ip = [_]mlx.mlx_array{ xq, w_gu_q, w_gu_m, xs, ws_gu, route.tiles, route.tile_meta, route.rmap, act_sw_in };
        const iv_ip = mlx.mlx_vector_array_new_data(&ins_ip, ins_ip.len);
        defer _ = mlx.mlx_vector_array_free(iv_ip);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv_ip, kcfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ xq, w_gu_q, w_gu_m, xs, ws_gu, route.tiles, route.tile_meta, route.rmap };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
    }

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, ov, 0));
    return out_arr;
}

/// Wave 17 `HINT4_MOE_MODE == 36` (`hint4l_moe_regdirect_s1_swiglu`):
/// Zero-SMEM, zero-barrier, zero-atomic register-direct `bT` INT8-NAX Stage-1 Gate+Up+SwiGLU
/// (`TILE_BM_T=16/32, BN_SG=16/32, BK=32, NSG_T=4/8, GRID_SWAP_T=0/1`) -> `ACT_SW [total_pairs, inter] bf16`.
pub fn moeRegDirectH4lStage1Swiglu(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const nsg: c_int = h4lRegDirS1Nsg();
    const grid_swap: u8 = if (h4lRegDirGridSwapEnabled()) 1 else 0;
    const bn_sg: c_int = if (h4lRegDirBn16Enabled()) 16 else 32;
    const w_pref: u8 = if (h4lRegDirWPrefEnabled()) 1 else 0;
    return regDirectS1Dispatch(
        xq,
        w_gu_q,
        w_gu_m,
        xs,
        ws_gu,
        route,
        total_pairs,
        inter,
        k_dim,
        route.max_tiles,
        route.tile_bm,
        nsg,
        grid_swap,
        bn_sg,
        w_pref,
        0,
        null,
        st,
    );
}

/// Wave 20 2-Bucket Hot `BM=32` (`BN16, NSG=8, SW=1`) / Cold `BM=16` (`NSG=4, SW=1`) Stage-1 SwiGLU:
/// When `route.is_split == false`, runs single-dispatch `moeRegDirectH4lStage1Swiglu` (`dep = null`).
/// When `route.is_split == true`, skips Hot when `max_hot_tiles == 0` and skips Cold when `max_cold_tiles == 0`;
/// otherwise runs Cold -> `act_sw` followed by disjoint in-place Hot -> `sync1` and returns `{ bindDepends(act_sw, sync1), sync1 }`.
pub fn moeRegDirectH4lStage1SwigluSplit(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    st: mlx.mlx_stream,
) !HybridStageOut {
    if (!route.is_split) {
        const y = try moeRegDirectH4lStage1Swiglu(xq, w_gu_q, w_gu_m, xs, ws_gu, route, total_pairs, inter, k_dim, st);
        return .{ .y = y, .dep = null };
    }
    // Live M2 finding: WPREF=1 regresses B=64 due to register spill, so both buckets respect `TNX_H4L_REGDIR_WPREF` (default 0).
    const w_pref: u8 = if (h4lRegDirWPrefEnabled()) 1 else 0;
    const cold_bn_sg: c_int = if (h4lRegDirBn16Enabled()) 16 else 32;
    if (route.max_hot_tiles <= 0) {
        const y_cold = try regDirectS1Dispatch(xq, w_gu_q, w_gu_m, xs, ws_gu, route, total_pairs, inter, k_dim, route.max_cold_tiles, 16, 4, 1, cold_bn_sg, w_pref, 2, null, st);
        return .{ .y = y_cold, .dep = null };
    }
    if (route.max_cold_tiles <= 0) {
        const y_hot = try regDirectS1Dispatch(xq, w_gu_q, w_gu_m, xs, ws_gu, route, total_pairs, inter, k_dim, route.max_hot_tiles, 32, 8, 1, 16, w_pref, 1, null, st);
        return .{ .y = y_hot, .dep = null };
    }
    const act_cold = try regDirectS1Dispatch(xq, w_gu_q, w_gu_m, xs, ws_gu, route, total_pairs, inter, k_dim, route.max_cold_tiles, 16, 4, 1, cold_bn_sg, w_pref, 2, null, st);
    defer _ = mlx.mlx_array_free(act_cold);
    const sync1 = try regDirectS1Dispatch(xq, w_gu_q, w_gu_m, xs, ws_gu, route, total_pairs, inter, k_dim, route.max_hot_tiles, 32, 8, 1, 16, w_pref, 1, act_cold, st);
    errdefer _ = mlx.mlx_array_free(sync1);
    const act_done = try bindDepends(act_cold, sync1);
    return .{ .y = act_done, .dep = sync1 };
}

fn regDirectS1FuseRqDispatch(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    grid_tiles: c_int,
    tile_bm: c_int,
    nsg: c_int,
    grid_swap: u8,
    bn_sg: c_int,
    w_pref: u8,
    st: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    const tg_threads: c_int = nsg * 32;
    if (total_pairs < 1 or grid_tiles < 1 or (tile_bm != 16 and tile_bm != 32) or
        (nsg != 4 and nsg != 8) or (bn_sg != 16 and bn_sg != 32) or
        inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu_q) != .uint8 or mlx.mlx_array_dtype(w_gu_m) != .uint64 or
        mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_gu_q);
    const wm_sh = mlx.getShape(w_gu_m);
    const ws_sh = mlx.getShape(ws_gu);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != 2 * inter or wq_sh[2] != @divExact(k_dim, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg = @divExact(k_dim, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != 2 * inter or wm_sh[2] != kg) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != 2 * inter or ws_sh[2] != kg) return error.TurboNaxBadShape;
    const xq_sh = mlx.getShape(xq);
    const xs_sh = mlx.getShape(xs);
    if (xq_sh.len < 2 or xq_sh[xq_sh.len - 1] != k_dim) return error.TurboNaxBadShape;
    if (xs_sh.len != 2 or xs_sh[0] != kg or xs_sh[1] < 1) return error.TurboNaxBadShape;
    const rmap_sh = mlx.getShape(route.rmap);
    if (rmap_sh.len != 1 or rmap_sh[0] != total_pairs) return error.TurboNaxBadShape;

    const key = RegDirectS1FuseRqCfgKey{
        .total_pairs = total_pairs,
        .max_tiles = grid_tiles,
        .inter = inter,
        .k_dim = k_dim,
        .tile_bm = tile_bm,
        .nsg = nsg,
        .grid_swap = grid_swap,
        .bn_sg = bn_sg,
        .w_pref = w_pref,
    };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = try getRegDirectS1FuseRqKernelLocked();
        kcfg = g_regdirect_s1_fuse_rq_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const nb_inter = @divExact(inter, 256);
            const grid_x: c_int = if (grid_swap != 0) grid_tiles * tg_threads else nb_inter * tg_threads;
            const grid_y: c_int = if (grid_swap != 0) nb_inter else grid_tiles;
            const q_sh = [_]c_int{ total_pairs, inter };
            const s_sh = [_]c_int{ nb_inter, total_pairs };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM_T", tile_bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_SG_T", bn_sg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "W_PREF_T", @as(c_int, w_pref)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GRID_SWAP_T", @as(c_int, grid_swap)));
            try g_regdirect_s1_fuse_rq_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
    }

    const ins = [_]mlx.mlx_array{ xq, w_gu_q, w_gu_m, xs, ws_gu, route.tiles, route.tile_meta, route.rmap };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, ov, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Wave 30C `HINT4_MOE_MODE == 40` (`hint4l_moe_regdirect_s1_swiglu_rq`):
/// Fused register-direct `bT` INT8-NAX Stage-1 Gate+Up+SwiGLU + 0-ULP `rotQuant256`
/// -> `QuantI8 { q: [total_pairs, inter] i8, s: [inter/256, total_pairs] f32 }` in 1 launch (zero `ACT_SW`).
pub fn moeRegDirectH4lStage1SwigluRotQuant(
    xq: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    total_pairs: c_int,
    inter: c_int,
    k_dim: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    const nsg: c_int = h4lRegDirS1Nsg();
    const grid_swap: u8 = if (h4lRegDirGridSwapEnabled() or route.is_split) 1 else 0;
    const bn_sg: c_int = if (h4lRegDirBn16Enabled() or route.is_split) 16 else 32;
    const w_pref: u8 = if (h4lRegDirWPrefEnabled()) 1 else 0;
    return regDirectS1FuseRqDispatch(
        xq,
        w_gu_q,
        w_gu_m,
        xs,
        ws_gu,
        route,
        total_pairs,
        inter,
        k_dim,
        route.max_tiles,
        route.tile_bm,
        nsg,
        grid_swap,
        bn_sg,
        w_pref,
        st,
    );
}

fn regDirectS2Dispatch(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    k_dim: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    grid_tiles: c_int,
    tile_bm: c_int,
    nsg: c_int,
    grid_swap: u8,
    bn_sg: c_int,
    w_pref: u8,
    bucket_mode: u8,
    inplace_in_opt: ?mlx.mlx_array,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const bn_tg: c_int = nsg * bn_sg;
    const tg_threads: c_int = nsg * 32;
    if (total_pairs < 1 or grid_tiles < 1 or (tile_bm != 16 and tile_bm != 32) or
        inter < 256 or @rem(inter, 256) != 0 or k_dim < bn_tg or @rem(k_dim, bn_tg) != 0)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn_q) != .uint8 or mlx.mlx_array_dtype(w_dn_m) != .uint64 or
        mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32)
    {
        return error.TurboNaxBadShape;
    }
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;

    const wq_sh = mlx.getShape(w_dn_q);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != k_dim or wq_sh[2] != @divExact(inter, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg_dn = @divExact(inter, 256);
    const wm_sh = mlx.getShape(w_dn_m);
    const ws_sh = mlx.getShape(ws_dn);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != k_dim or wm_sh[2] != kg_dn) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != k_dim or ws_sh[2] != kg_dn) return error.TurboNaxBadShape;
    const aq_sh = mlx.getShape(act_q);
    const as_sh = mlx.getShape(act_s);
    if (aq_sh.len != 2 or aq_sh[0] < total_pairs or aq_sh[1] != inter) return error.TurboNaxBadShape;
    if (as_sh.len != 2 or as_sh[0] != kg_dn or as_sh[1] < total_pairs) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(route.sorted_pair) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(scores) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    const inplace = (inplace_in_opt != null);
    const key = RegDirectS2CfgKey{
        .total_pairs = total_pairs,
        .max_tiles = grid_tiles,
        .k_dim = k_dim,
        .inter = inter,
        .tile_bm = tile_bm,
        .nsg = nsg,
        .grid_swap = grid_swap,
        .bn_sg = bn_sg,
        .w_pref = w_pref,
        .bucket_mode = bucket_mode,
        .inplace = inplace,
        .sc_dt = sc_dt,
        .out_dt = out_dt,
    };
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var kcfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        kern = if (inplace) try getRegDirectS2InplaceKernelLocked() else try getRegDirectS2KernelLocked();
        kcfg = g_regdirect_s2_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const n_blocks = @divExact(k_dim, bn_tg);
            const grid_x: c_int = if (grid_swap != 0) grid_tiles * tg_threads else n_blocks * tg_threads;
            const grid_y: c_int = if (grid_swap != 0) n_blocks else grid_tiles;
            if (inplace) {
                const sync_sh = [_]c_int{1};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
            } else {
                const out_sh = [_]c_int{ total_pairs, k_dim };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dt));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_BM_T", tile_bm));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_SG_T", bn_sg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "W_PREF_T", @as(c_int, w_pref)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GRID_SWAP_T", @as(c_int, grid_swap)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BUCKET_MODE_T", @as(c_int, bucket_mode)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try g_regdirect_s2_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
    }

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (inplace_in_opt) |y2_in| {
        const ins_ip = [_]mlx.mlx_array{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, route.tiles, route.tile_meta, route.sorted_pair, scores, y2_in };
        const iv_ip = mlx.mlx_vector_array_new_data(&ins_ip, ins_ip.len);
        defer _ = mlx.mlx_vector_array_free(iv_ip);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv_ip, kcfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, route.tiles, route.tile_meta, route.sorted_pair, scores };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
    }

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, ov, 0));
    return out_arr;
}

/// Wave 17 `HINT4_MOE_MODE == 37` (`hint4l_moe_regdirect_s2_sorted`):
/// Zero-SMEM, zero-barrier, zero-atomic register-direct `bT` INT8-NAX Stage-2 Down*SCORES
/// (`TILE_BM_T=16/32, BN_SG=16/32, BK=32, NSG_T=4/8, GRID_SWAP_T=0/1`) -> `Y2_SORTED [total_pairs, k_dim] out_dt`.
pub fn moeRegDirectH4lStage2Sorted(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    k_dim: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const nsg: c_int = h4lRegDirS2Nsg();
    const grid_swap: u8 = if (h4lRegDirGridSwapEnabled()) 1 else 0;
    const bn_sg: c_int = if (h4lRegDirBn16Enabled()) 16 else 32;
    const w_pref: u8 = if (h4lRegDirWPrefEnabled()) 1 else 0;
    return regDirectS2Dispatch(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        route,
        scores,
        total_pairs,
        k_dim,
        inter,
        out_dt,
        route.max_tiles,
        route.tile_bm,
        nsg,
        grid_swap,
        bn_sg,
        w_pref,
        0,
        null,
        st,
    );
}

/// Wave 20 2-Bucket Hot `BM=32` (`BN16, NSG=8, SW=1`) / Cold `BM=16` (`NSG=4, SW=1`) Stage-2 Down*SCORES:
/// When `route.is_split == false`, runs single-dispatch `moeRegDirectH4lStage2Sorted` (`dep = null`).
/// When `route.is_split == true`, skips Hot when `max_hot_tiles == 0` and skips Cold when `max_cold_tiles == 0`;
/// otherwise runs Cold -> `y2` followed by disjoint in-place Hot -> `sync2` and returns `{ bindDepends(y2, sync2), sync2 }`.
pub fn moeRegDirectH4lStage2SortedSplit(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    route: *const RouteBm16WithInvOut,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    k_dim: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !HybridStageOut {
    if (!route.is_split) {
        const y = try moeRegDirectH4lStage2Sorted(act_q, w_dn_q, w_dn_m, act_s, ws_dn, route, scores, total_pairs, k_dim, inter, out_dt, st);
        return .{ .y = y, .dep = null };
    }
    const w_pref: u8 = if (h4lRegDirWPrefEnabled()) 1 else 0;
    const cold_bn_sg: c_int = if (h4lRegDirBn16Enabled()) 16 else 32;
    if (route.max_hot_tiles <= 0) {
        const y_cold = try regDirectS2Dispatch(act_q, w_dn_q, w_dn_m, act_s, ws_dn, route, scores, total_pairs, k_dim, inter, out_dt, route.max_cold_tiles, 16, 4, 1, cold_bn_sg, w_pref, 2, null, st);
        return .{ .y = y_cold, .dep = null };
    }
    if (route.max_cold_tiles <= 0) {
        const y_hot = try regDirectS2Dispatch(act_q, w_dn_q, w_dn_m, act_s, ws_dn, route, scores, total_pairs, k_dim, inter, out_dt, route.max_hot_tiles, 32, 8, 1, 16, w_pref, 1, null, st);
        return .{ .y = y_hot, .dep = null };
    }
    const y2_cold = try regDirectS2Dispatch(act_q, w_dn_q, w_dn_m, act_s, ws_dn, route, scores, total_pairs, k_dim, inter, out_dt, route.max_cold_tiles, 16, 4, 1, cold_bn_sg, w_pref, 2, null, st);
    defer _ = mlx.mlx_array_free(y2_cold);
    const sync2 = try regDirectS2Dispatch(act_q, w_dn_q, w_dn_m, act_s, ws_dn, route, scores, total_pairs, k_dim, inter, out_dt, route.max_hot_tiles, 32, 8, 1, 16, w_pref, 1, y2_cold, st);
    errdefer _ = mlx.mlx_array_free(sync2);
    const y2_done = try bindDepends(y2_cold, sync2);
    return .{ .y = y2_done, .dep = sync2 };
}

/// End-to-end Wave 17/20 Zero-SMEM, Zero-Barrier, Zero-Atomic Register-Direct `bT` INT8-NAX MoE:
///   1. `moeRouteRegDirect` (`MODE 31` or Wave 20 `MODE 38`+`39` via `TNX_H4L_REGDIR_PAR_ROUTE=1`):
///      deterministic route -> `SORTED_PAIR`, `RMAP`, `TILES`, `TILE_META`, `INV_PAIR`
///   2. `MODE 36` (`moeRegDirectH4lStage1SwigluSplit`): single-bucket or Wave 20 2-bucket Hot/Cold (`TNX_H4L_REGDIR_SPLIT_BM=1`) -> `ACT_SW [P, INTER] bf16`
///      (or Wave 30C `MODE 40` via `TNX_H4L_REGDIR_S1_FUSE_RQ=1`: fuses Step 2 + Step 3 directly in SMEM -> `ACT_Q`, `ACT_S` without `ACT_SW`)
///   3. `rotQuant256` / `stripedStage1Finish` (when `s1.dep != null`): 0-ULP SplitMix64 + FWHT256 + dynamic INT8 quant -> `ACT_Q [P, INTER] i8`, `ACT_S [INTER/256, P] f32`
///   4. `MODE 37` (`moeRegDirectH4lStage2SortedSplit`): single-bucket or Wave 20 2-bucket Hot/Cold -> `Y2_SORTED [P, K]`
///   5. `moeSumTopKWithSharedInv[WithDep]` / `moeSumTopKInv[WithDep]`: deterministic `0..topk-1` reduction (+ optional `shared_down * sigmoid(gate)`) -> `OUT [M, K]`.
pub fn moeRegDirectH4lForward(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    inds_u32: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_gu_q: mlx.mlx_array,
    w_gu_m: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    e_cnt: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or e_cnt < 1 or e_cnt > 256) return error.TurboNaxBadShape;
    if (inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0) return error.TurboNaxBadShape;
    if (shared_down_opt == null and gate_opt != null) return error.TurboNaxBadShape;
    const total_pairs = m_rows * topk;
    if (total_pairs < 1 or total_pairs > MOE_ROUTE_MAX_PAIRS) return error.TurboNaxBadShape;

    var rt = try moeRouteRegDirect(inds_u32, total_pairs, e_cnt, topk, st);
    defer rt.deinit();

    var qa = if (h4lRegDirS1FuseRqEnabled() and inter >= 256 and @rem(inter, 256) == 0)
        try moeRegDirectH4lStage1SwigluRotQuant(xq, w_gu_q, w_gu_m, xs, ws_gu, &rt, total_pairs, inter, k_dim, st)
    else blk_s1_unfused: {
        var s1 = try moeRegDirectH4lStage1SwigluSplit(xq, w_gu_q, w_gu_m, xs, ws_gu, &rt, total_pairs, inter, k_dim, st);
        defer {
            if (s1.y.ctx != null) {
                _ = mlx.mlx_array_free(s1.y);
            }
            if (s1.dep) |d1| {
                _ = mlx.mlx_array_free(d1);
            }
        }
        break :blk_s1_unfused if (s1.dep) |d1| blk_rq_dep: {
            var s1_state = hint8_moe_fused.StripedStage1State{
                .act_sw = s1.y,
                .sync = d1,
                .sw_dt = .bfloat16,
            };
            // Ownership transferred to s1_state; stripedStage1Finish defers s1_state.deinit().
            s1.y.ctx = null;
            s1.dep = null;
            break :blk_rq_dep try hint8_moe_fused.stripedStage1Finish(&s1_state, total_pairs, inter, st);
        } else try hint8_moe_fused.rotQuant256(s1.y, total_pairs, inter, .bfloat16, st);
    };
    defer qa.deinit();

    const s2 = try moeRegDirectH4lStage2SortedSplit(qa.q, w_dn_q, w_dn_m, qa.s, ws_dn, &rt, scores, total_pairs, k_dim, inter, out_dt, st);
    defer {
        if (s2.y.ctx != null) {
            _ = mlx.mlx_array_free(s2.y);
        }
        if (s2.dep) |d2| {
            _ = mlx.mlx_array_free(d2);
        }
    }

    if (shared_down_opt) |sh_arr| {
        if (gate_opt) |gt_arr| {
            if (s2.dep != null) {
                return try hint8_moe_fused.moeSumTopKWithSharedInvWithDep(s2.y, rt.inv_pair, s2.dep, sh_arr, gt_arr, m_rows, k_dim, topk, out_dt, st);
            }
            return try hint8_moe_fused.moeSumTopKWithSharedInv(s2.y, rt.inv_pair, sh_arr, gt_arr, m_rows, k_dim, topk, out_dt, st);
        }
        const routed = if (s2.dep != null)
            try hint8_moe_fused.moeSumTopKInvWithDep(s2.y, rt.inv_pair, s2.dep, m_rows, k_dim, topk, out_dt, st)
        else
            try hint8_moe_fused.moeSumTopKInv(s2.y, rt.inv_pair, m_rows, k_dim, topk, out_dt, st);
        defer _ = mlx.mlx_array_free(routed);
        var merged = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(merged);
        try mlx.check(mlx.mlx_add(&merged, routed, sh_arr, st));
        return merged;
    }
    if (s2.dep != null) {
        return try hint8_moe_fused.moeSumTopKInvWithDep(s2.y, rt.inv_pair, s2.dep, m_rows, k_dim, topk, out_dt, st);
    }
    return try hint8_moe_fused.moeSumTopKInv(s2.y, rt.inv_pair, m_rows, k_dim, topk, out_dt, st);
}

/// Big Swing #1B `HINT4_MOE_MODE == 34` (`hint4l_moe_selfgrp_s1_with_shared`):
/// `M in [1, 8]`, `P = M * topk <= 64`, `0 B` SMEM (`NSG=4, ROWS_SG=2` -> 32 SGs/core).
/// Self-groups duplicate experts across all `P` routed pairs via 64-bit `simd_ballot` so each unique routed HINT4L
/// `w_gu[ex]` AND dense HINT8 B256F `w_sgu [n, k] i8` / `ws_sgu [k/256, n] f32` is read EXACTLY 1.00x.
/// Emits `Y1_ALL [P + M, n]` (`out_dt`, ready for `hint8_moe_fused.swigluRotHint8`).
pub fn moeSelfGrpS1WithShared(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array,
    ws_sgu: mlx.mlx_array,
    m_rows: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 8 or topk < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const total_pairs = m_rows * topk;
    if (total_pairs < 1 or total_pairs > 64) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .uint8 or mlx.mlx_array_dtype(ms_gu) != .uint64 or mlx.mlx_array_dtype(ws_gu) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;

    const nb_k = @divExact(k, 256);
    const x_sh = mlx.getShape(x_rot);
    if (x_sh.len < 2 or x_sh[x_sh.len - 1] != k or mlx.mlx_array_size(x_rot) < @as(usize, @intCast(m_rows)) * @as(usize, @intCast(k))) {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_gu);
    const wm_sh = mlx.getShape(ms_gu);
    const ws_sh = mlx.getShape(ws_gu);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != n or wq_sh[2] != @divExact(k, 2)) return error.TurboNaxBadShape;
    if (wm_sh.len != 3 or wm_sh[0] != wq_sh[0] or wm_sh[1] != n or wm_sh[2] != nb_k) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != wq_sh[0] or ws_sh[1] != n or ws_sh[2] != nb_k) return error.TurboNaxBadShape;
    const wsg_sh = mlx.getShape(w_sgu);
    const wss_sh = mlx.getShape(ws_sgu);
    if (wsg_sh.len != 2 or wsg_sh[0] != n or wsg_sh[1] != k) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != nb_k or wss_sh[1] != n) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;

    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds) != 1) blk_i1: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds, &[_]c_int{total_pairs}, 1, st));
        break :blk_i1 inds_1d;
    } else inds;

    const kern = try getSelfGrpS1WithSharedKernel();
    const key = SelfGrpS1CfgKey{
        .m_rows = m_rows,
        .n = n,
        .k = k,
        .topk = topk,
        .x_dt = x_dt,
        .ind_dt = ind_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_selfgrp_s1_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs + m_rows, n };
        const n_blocks = @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * 4, total_pairs + 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_selfgrp_s1_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w_gu, ms_gu, ws_gu, inds_in, w_sgu, ws_sgu };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Big Swing #1B `HINT4_MOE_MODE == 35` (`hint4l_moe_selfgrp_s2_wsum_inline_shared`):
/// `M in [1, 8]`, `P = M * topk <= 64`, `0 B` SMEM (`NSG=4, ROWS_SG=1` -> 32 SGs/core).
/// Reads dense HINT8 B256F `w_sdn [k_out, inter] i8` / `ws_sdn [inter/256, k_out] f32` 1.00x + each unique routed HINT4L
/// `w_dn[ex]` 1.00x in strictly ascending order, fusing `shared_down * sigmoid(gate_logit)` with ZERO atomics -> `OUT [M, k_out]`.
pub fn moeSelfGrpS2WsumInlineShared(
    act_rot_all: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array,
    ws_sdn: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 8 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const total_pairs = m_rows * topk;
    if (total_pairs < 1 or total_pairs > 64) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_rot_all);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ms_dn) != .uint64 or mlx.mlx_array_dtype(ws_dn) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(w_sdn) != .int8 or mlx.mlx_array_dtype(ws_sdn) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    const gt_dt = mlx.mlx_array_dtype(gate_logit);
    if (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) return error.TurboNaxBadShape;

    const nb_i = @divExact(inter, 256);
    const act_sh = mlx.getShape(act_rot_all);
    if (act_sh.len != 2 or act_sh[0] != total_pairs + m_rows or act_sh[1] != inter) return error.TurboNaxBadShape;
    const wq_sh = mlx.getShape(w_dn);
    const wm_sh = mlx.getShape(ms_dn);
    const ws_sh = mlx.getShape(ws_dn);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != k_out or wq_sh[2] != @divExact(inter, 2)) return error.TurboNaxBadShape;
    if (wm_sh.len != 3 or wm_sh[0] != wq_sh[0] or wm_sh[1] != k_out or wm_sh[2] != nb_i) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] != wq_sh[0] or ws_sh[1] != k_out or ws_sh[2] != nb_i) return error.TurboNaxBadShape;
    const wsd_sh = mlx.getShape(w_sdn);
    const wss_sh = mlx.getShape(ws_sdn);
    if (wsd_sh.len != 2 or wsd_sh[0] != k_out or wsd_sh[1] != inter) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != nb_i or wss_sh[1] != k_out) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(scores) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(gate_logit) != @as(usize, @intCast(m_rows))) return error.TurboNaxBadShape;

    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds) != 1) blk_i1: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds, &[_]c_int{total_pairs}, 1, st));
        break :blk_i1 inds_1d;
    } else inds;

    var scores_1d = mlx.mlx_array{ .ctx = null };
    defer if (scores_1d.ctx != null) {
        _ = mlx.mlx_array_free(scores_1d);
    };
    const scores_in = if (mlx.mlx_array_ndim(scores) != 1) blk_s1: {
        scores_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&scores_1d, scores, &[_]c_int{total_pairs}, 1, st));
        break :blk_s1 scores_1d;
    } else scores;

    var gate_1d = mlx.mlx_array{ .ctx = null };
    defer if (gate_1d.ctx != null) {
        _ = mlx.mlx_array_free(gate_1d);
    };
    const gate_in = if (mlx.mlx_array_ndim(gate_logit) != 1) blk_g1: {
        gate_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, st));
        break :blk_g1 gate_1d;
    } else gate_logit;

    const kern = try getSelfGrpS2WsumInlineSharedKernel();
    const key = SelfGrpS2CfgKey{
        .m_rows = m_rows,
        .k_out = k_out,
        .inter = inter,
        .topk = topk,
        .act_dt = act_dt,
        .ind_dt = ind_dt,
        .sc_dt = sc_dt,
        .gt_dt = gt_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_selfgrp_s2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_selfgrp_s2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_rot_all, w_dn, ms_dn, ws_dn, inds_in, scores_in, w_sdn, ws_sdn, gate_in };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn groupedWithReuse(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast: bool,
    req_s2_iters: c_int,
    s2_reuse_mode: u8,
    s1_reuse: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const sgs: c_int = 8;
    const s2_iters_est: c_int = if (k == 512) blk_s2i: {
        if (req_s2_iters == 4 and @rem(n, sgs * 8) == 0) break :blk_s2i 4;
        if (req_s2_iters >= 2 and @rem(n, sgs * 4) == 0) break :blk_s2i 2;
        break :blk_s2i 1;
    } else 1;
    const reuse_variant: u8 = if (s1_reuse and is_stage1 and k >= 1024 and total_pairs >= 192 and sdk.mlx_device.naxAvailable())
        3
    else if (is_stage1 and k >= 1024 and fast and group_size == 16 and mlx.mlx_array_dtype(ms) == .uint64 and h4lS1Fix57Enabled())
        11
    else if (s2_reuse_mode == 2 and !is_stage1 and k == 512 and sdk.mlx_device.naxAvailable())
        2
    else if (s2_reuse_mode == 1 and !is_stage1 and k == 512 and s2_iters_est == 2 and @rem(n, 32) == 0 and
        topk == 8 and x_dt == .bfloat16 and out_dt == .bfloat16 and scores_opt != null and sdk.mlx_device.naxAvailable())
        1
    else
        0;
    return groupedWithVariant(x_rot, w, ms, ws, grp, scores_opt, total_pairs, n, k, topk, is_stage1, group_size, out_dt, fast, req_s2_iters, reuse_variant, s);
}

fn groupedWithVariant(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast: bool,
    req_s2_iters: c_int,
    reuse_variant: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return groupedWithVariantCold(x_rot, w, ms, ws, grp, null, scores_opt, total_pairs, n, k, topk, is_stage1, group_size, out_dt, fast, req_s2_iters, reuse_variant, s);
}

fn groupedWithVariantCold(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    hot_meta_opt: ?mlx.mlx_array,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast: bool,
    req_s2_iters: c_int,
    reuse_variant: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    var flat_sc = mlx.mlx_array{ .ctx = null };
    defer if (flat_sc.ctx != null) {
        _ = mlx.mlx_array_free(flat_sc);
    };
    const scores_arr = if (scores_opt) |sc| blk_s: {
        flat_sc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat_sc, sc, &[_]c_int{total_pairs}, 1, s));
        break :blk_s flat_sc;
    } else getDummyOneArr();
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if ((reuse_variant == 5 or reuse_variant == 7 or reuse_variant >= 8) and (!fast or gm.n_lut != 16 or gm.gs != 16)) return error.TurboNaxBadShape;

    if (fast and gm.n_lut == 16 and gs == 16) {
        const sgs: c_int = 8;
        const s2_iters: c_int = if (k == 512) blk_s2i: {
            if (req_s2_iters == 4 and @rem(n, sgs * 8) == 0) break :blk_s2i 4;
            if (req_s2_iters >= 2 and @rem(n, sgs * 4) == 0) break :blk_s2i 2;
            break :blk_s2i 1;
        } else 1;
        const cnt1_mode = h4lM17Cnt1FastMode();
        const slot_supports_cnt1 = (reuse_variant <= 2) or (reuse_variant >= 8 and reuse_variant <= 16);
        const use_cnt1_fast: bool = slot_supports_cnt1 and (if (is_stage1)
            (cnt1_mode == 1 and k >= 1024)
        else
            ((cnt1_mode == 1 or cnt1_mode == 2) and k == 512));
        const kern = try getGroupedGemvFastKernel(reuse_variant, use_cnt1_fast);
        if (use_cnt1_fast and !m17_cnt1_fast_logged.swap(true, .monotonic))
            std.debug.print("[H4L_M17_CNT1_FAST] mode={d} variant={d} is_s1={any} K={d} N={d} pairs={d} s2_iters={d}\n", .{ cnt1_mode, reuse_variant, is_stage1, k, n, total_pairs, s2_iters });
        if ((reuse_variant == 1 or reuse_variant == 2) and !reuse_logged.swap(true, .monotonic))
            std.debug.print("[H4L_S2_REUSE] mode={d} grouped K=512 N={d} pairs={d} threshold={d}\n", .{ reuse_variant, n, total_pairs, if (reuse_variant == 2) @as(u32, 2) else @as(u32, 4) });
        if (reuse_variant == 3 and !s1_reuse_logged.swap(true, .monotonic))
            std.debug.print("[H4L_S1_REUSE] grouped K={d} N={d} pairs={d}\n", .{ k, n, total_pairs });
        if (reuse_variant >= 4 and reuse_variant <= 7 and !m17_reglut_logged.swap(true, .monotonic))
            std.debug.print("[H4L_M17_REGLUT] variant={d} grouped K={d} N={d} pairs={d} s2_iters={d}\n", .{ reuse_variant, k, n, total_pairs, s2_iters });
        const rows_per_sg: c_int = if (reuse_variant == 10 or reuse_variant == 14) 1 else 2 * s2_iters;
        const n_blocks = @divTrunc(n + sgs * rows_per_sg - 1, sgs * rows_per_sg);
        const key = GroupedH4CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .apply_score = scores_opt != null, .gs = gs, .n_lut = gm.n_lut, .max_u = grp.max_u, .s2_iters = s2_iters, .reuse_variant = reuse_variant, .x_dt = x_dt, .sc_dt = sc_dt, .out_dt = out_dt };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_grouped_h4_fast_cfgs.get(key) orelse blk_fcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ total_pairs, n };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, grp.max_u));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(scores_opt != null)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S2_ITERS", s2_iters));
            try g_grouped_h4_fast_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_fcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        if (reuse_variant == 15 or reuse_variant == 16) {
            const hm_arr = hot_meta_opt orelse return error.TurboNaxBadShape;
            const ins10 = [_]mlx.mlx_array{ x_rot, w, ms, ws, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr, hm_arr };
            const in_vec10 = mlx.mlx_vector_array_new_data(&ins10, ins10.len);
            defer _ = mlx.mlx_vector_array_free(in_vec10);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec10, kcfg, s));
        } else {
            const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
        }

        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
        return y;
    }

    const kern = try getGroupedGemvKernel(gm.n_lut, @max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk)));
    const key = GroupedH4CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .apply_score = scores_opt != null, .gs = gs, .n_lut = gm.n_lut, .max_u = grp.max_u, .s2_iters = 1, .x_dt = x_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_grouped_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, grp.max_u, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(scores_opt != null)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_grouped_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Grouped HINT4L (`N_LUT=16, GS=16`) Stage-1 Reg-LUT GEMV fused with SwiGLU + SplitMix64 + FWHT256,
/// emitting contiguous sorted `act_rot_sorted [total_pairs, inter]` (`out_dt`).
pub fn groupedS1SwigluRotRegLut(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    total_pairs: c_int,
    inter: c_int,
    k: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or inter < 256 or @rem(inter, 256) != 0 or k < 256 or @rem(k, 256) != 0 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .uint8 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_gu, 16, k);
    if (gm.n_lut != 16 or gm.gs != 16) return error.TurboNaxBadShape;

    const kern = try getGroupedS1SwigluRotRegLutKernel();
    const key = GroupedS1SwigluRotRegLutCfgKey{
        .total_pairs = total_pairs,
        .inter = inter,
        .k = k,
        .topk = topk,
        .max_u = grp.max_u,
        .x_dt = x_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_grouped_s1_swrot_reglut_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, inter };
        const n_halves = @divExact(inter, 256);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, n_halves, grp.max_u));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try g_grouped_s1_swrot_reglut_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w_gu, ms_gu, ws_gu, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var act_rot_sorted = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_rot_sorted);
    try mlx.check(mlx.mlx_vector_array_get(&act_rot_sorted, out_vec, 0));
    return act_rot_sorted;
}

/// Grouped HINT4L (`N_LUT=16, GS=16, K=512`) Stage-2 Reg-LUT GEMV over sorted `act_rot_sorted [M*topk, 512]`
/// with deterministic dual-bank `int32` atomic scatter + `MODE 14` finalizer -> `[m_rows, n_out]`.
pub fn groupedS2RegLutDet5(
    act_rot_sorted: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores: mlx.mlx_array,
    m_rows: c_int,
    n_out: c_int,
    k_in: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return groupedS2RegLutDet5WithShared(
        act_rot_sorted,
        w_dn,
        ms_dn,
        ws_dn,
        grp,
        scores,
        null,
        null,
        m_rows,
        n_out,
        k_in,
        topk,
        out_dt,
        s,
    );
}

/// Grouped HINT4L (`N_LUT=16, GS=16, K=512`) Stage-2 Reg-LUT GEMV over sorted `act_rot_sorted [M*topk, 512]`
/// with deterministic dual-bank `int32` atomic scatter + optional fused shared-expert sigmoid-gated residual.
pub fn groupedS2RegLutDet5WithShared(
    act_rot_sorted: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    n_out: c_int,
    k_in: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or n_out < 1 or k_in != 512 or topk < 1 or topk > 15) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_rot_sorted);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, 16, k_in);
    if (gm.n_lut != 16 or gm.gs != 16) return error.TurboNaxBadShape;
    if ((shared_down_opt != null) != (gate_opt != null)) return error.TurboNaxBadShape;
    if (shared_down_opt != null and gate_opt != null) {
        const sh_dt = mlx.mlx_array_dtype(shared_down_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
    }

    const total_pairs = m_rows * topk;
    var flat_sc = mlx.mlx_array{ .ctx = null };
    defer if (flat_sc.ctx != null) {
        _ = mlx.mlx_array_free(flat_sc);
    };
    const scores_arr = if (mlx.mlx_array_ndim(scores) == 1) scores else blk_sc: {
        flat_sc = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat_sc, scores, &[_]c_int{total_pairs}, 1, s));
        break :blk_sc flat_sc;
    };
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const kern = try getGroupedS2RegLutDet5Kernel();
    const key = GroupedS2RegLutDet5CfgKey{
        .m_rows = m_rows,
        .n = n_out,
        .k = k_in,
        .topk = topk,
        .max_u = grp.max_u,
        .act_dt = act_dt,
        .sc_dt = sc_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_grouped_s2_reglut_det5_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, n_out };
        const ovf_sh = [_]c_int{1};
        const n_blocks = @divTrunc(n_out + 63, 64);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, n_blocks, grp.max_u));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_in));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_ROWS", m_rows));
        try g_grouped_s2_reglut_det5_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_rot_sorted, w_dn, ms_dn, ws_dn, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y_acc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_acc);
    var y_hi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_hi);
    var y_ovf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ovf);
    try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y_hi, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 2));
    return try finalizeHint4lDetI32WithShared(y_acc, y_hi, y_ovf, shared_down_opt, gate_opt, m_rows, n_out, out_dt, s);
}

fn launchHint4lStage2Wsum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    inline_act_rot: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2WsumMode(act_rot, w_dn, ms_dn, ws_dn, inds, scores, shared_opt, gate_opt, m_rows, k_out, inter, topk, group_size, out_dt, inline_act_rot, h4lS2FastMode(), s);
}

fn launchHint4lStage2WsumMode(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    inline_act_rot: u8,
    fast_mode: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_rot);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    if (inline_act_rot != 0 and (gm.gs != 16 or inter != 512 or topk > 8)) return error.TurboNaxBadShape;
    const gs = gm.gs;
    const eff_fast_mode = resolveH4lS2FastMode(fast_mode, m_rows, false, inline_act_rot);

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, s));
    }

    if (eff_fast_mode != 0 and gm.n_lut == 16 and gs == 16) {
        const kern = try getStage2S2FastKernel(eff_fast_mode, with_shared, inline_act_rot);
        const sgs: c_int = if (inline_act_rot == 0) (if (fast_mode == 5 and m_rows >= 6) @as(c_int, 8) else 2) else 8;
        const fkey = Stage2H4S2FastCfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .fast_mode = eff_fast_mode, .sgs = sgs, .with_shared = with_shared, .inline_act_rot = inline_act_rot, .act_dt = act_dt, .out_dt = out_dt };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_stage2_h4_s2_fast_cfgs.get(fkey) orelse blk_fcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ m_rows, k_out };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
            if (inline_act_rot == 0) {
                const rows_sg: c_int = if (eff_fast_mode == 2) 2 else 1;
                const n_blocks = @divTrunc(k_out + sgs * rows_sg - 1, sgs * rows_sg);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, m_rows));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
            } else {
                const rows_sg: c_int = if (eff_fast_mode == 2) 2 else 1;
                const n_blocks = @divTrunc(k_out + sgs * rows_sg - 1, sgs * rows_sg);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * sgs * 32, m_rows, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, sgs * 32, 1, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try g_stage2_h4_s2_fast_cfgs.put(std.heap.c_allocator, fkey, c);
            break :blk_fcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        if (with_shared) {
            const ins = [_]mlx.mlx_array{ act_rot, w_dn, ms_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
        } else {
            const ins = [_]mlx.mlx_array{ act_rot, w_dn, ms_dn, ws_dn, inds, scores };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
        }

        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
        return out;
    }

    const rows_sg: c_int = 1;
    const kern = try getStage2GemvKernel(with_shared, inline_act_rot, gm.n_lut, m_rows);
    const key = Stage2H4CfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .rows_sg = rows_sg, .gs = gs, .n_lut = gm.n_lut, .with_shared = with_shared, .inline_act_rot = inline_act_rot, .act_dt = act_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_stage2_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = if (rows_sg == 2) @divExact(k_out, 16) else @divTrunc(k_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_stage2_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ms_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    } else {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ms_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

/// Decode multi-row (`M = 1..16`) Stage-2 gather-GEMV across `topk` experts + weighted sum -> `[m_rows, k_out]`.
pub fn moeGemvHint4lStage2WeightedSum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_rot, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, 0, s);
}

/// Decode multi-row (`M = 1..32`) HINT4 Stage-2 gather-GEMV + inline HINT8 `shared_down [k_out, inter]` + `sigmoid(gate)` add.
pub fn moeGemvHint4lStage2WeightedSumInlineShared(
    act_rot_all: mlx.mlx_array, // [M*topk + M, inter]
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_out, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_out] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2InlineSharedMode(act_rot_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 0, h4lS2FastMode(), s);
}

fn moeGemvHint4lStage2WeightedSumInlineSharedMode(
    act_rot_all: mlx.mlx_array, // [M*topk + M, inter]
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_out, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_out] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast_mode: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2InlineSharedMode(act_rot_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 0, fast_mode, s);
}

/// Decode multi-row (`M = 1..32`) HINT4 Stage-2 gather-GEMV with inline `SwiGLU + splitmix64 + FWHT256`
/// over `[M*topk + M, 2*inter]` Gate+Up output + inline HINT8 `shared_down [k_out, inter]` + `sigmoid(gate)` add.
/// Supports `N_LUT == 16`, `group_size == 16`, `inter == 512`, `topk <= 8` (and `w_dn` full `[E, ...]` or `e == 1` view).
pub fn moeGemvHint4lStage2SwigluRotInlineShared(
    y1_gu_all: mlx.mlx_array, // [M*topk + M, 2*inter]
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_out, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_out] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2InlineSharedMode(y1_gu_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 2, h4lS2FastMode(), s);
}

fn moeGemvHint4lStage2SwigluRotInlineSharedMode(
    y1_gu_all: mlx.mlx_array, // [M*topk + M, 2*inter]
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_out, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_out] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    fast_mode: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2InlineSharedMode(y1_gu_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 2, fast_mode, s);
}

fn launchHint4lStage2InlineSharedMode(
    act_or_y1_all: mlx.mlx_array, // [M*topk + M, inter] or [M*topk + M, 2*inter]
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_out, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_out] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    inline_act_rot: u8,
    fast_mode: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_or_y1_all);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    const act_sh = mlx.getShape(act_or_y1_all);
    const exp_act_cols: c_int = if (inline_act_rot == 2) 2 * inter else inter;
    if (act_sh.len != 2 or act_sh[0] != m_rows * topk + m_rows or act_sh[1] != exp_act_cols) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sdn) != .int8 or mlx.mlx_array_dtype(ws_sdn) != .float32) return error.TurboNaxBadShape;
    const wsd_sh = mlx.getShape(w_sdn);
    const wss_sh = mlx.getShape(ws_sdn);
    if (wsd_sh.len != 2 or wsd_sh[0] != k_out or wsd_sh[1] != inter) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(inter, 256) or wss_sh[1] != k_out) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    const gt_dt = mlx.mlx_array_dtype(gate_logit);
    if (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    if (inline_act_rot != 0 and (gm.gs != 16 or inter != 512 or topk > 8)) return error.TurboNaxBadShape;
    const gs = gm.gs;
    const eff_fast_mode = resolveH4lS2FastMode(fast_mode, m_rows, true, inline_act_rot);

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, s));

    if (eff_fast_mode != 0 and gm.n_lut == 16 and gs == 16) {
        const kern = try getStage2InlineSharedFastKernel(eff_fast_mode, inline_act_rot);
        const sgs: c_int = if (inline_act_rot == 0) (if ((fast_mode == 5 or fast_mode == 6) and m_rows >= 6) @as(c_int, 8) else 2) else 8;
        const fkey = Stage2H4InlineSharedFastCfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .fast_mode = eff_fast_mode, .sgs = sgs, .inline_act_rot = inline_act_rot, .act_dt = act_dt, .out_dt = out_dt };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_stage2_h4_inline_shared_fast_cfgs.get(fkey) orelse blk_fcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ m_rows, k_out };
            const sh_blocks = m_rows;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
            if (inline_act_rot == 0) {
                const rows_sg: c_int = if (eff_fast_mode == 2) 2 else 1;
                const n_blocks = @divTrunc(k_out + sgs * rows_sg - 1, sgs * rows_sg);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_blocks * sgs, sh_blocks));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, sgs, 1));
            } else {
                const rows_sg: c_int = if (eff_fast_mode == 2) 2 else 1;
                const n_blocks = @divTrunc(k_out + sgs * rows_sg - 1, sgs * rows_sg);
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * sgs * 32, sh_blocks, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, sgs * 32, 1, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
            try g_stage2_h4_inline_shared_fast_cfgs.put(std.heap.c_allocator, fkey, c);
            break :blk_fcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ act_or_y1_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
        return out;
    }

    const kern = try getStage2InlineSharedKernel(gm.n_lut, m_rows, inline_act_rot);
    const key = Stage2H4InlineSharedCfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .inline_act_rot = inline_act_rot, .act_dt = act_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_stage2_h4_inline_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 7, 8);
        const sh_blocks = @divTrunc(m_rows + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, sh_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_stage2_h4_inline_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_or_y1_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_1d };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

/// Decode multi-row (`M = 1..16`) HINT4 Stage-2 gather-GEMV across `topk` experts + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2WeightedSumShared(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_rot, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 0, s);
}

/// Decode multi-row (`M = 1..16`) HINT4XL Stage-2 gather-GEMV with inline `splitmix64 + FWHT256` over unrotated `[total_pairs, 512]` activations.
pub fn moeGemvHint4lStage2RotWsum(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, 1, s);
}

/// Decode multi-row (`M = 1..16`) HINT4XL Stage-2 gather-GEMV with inline rotation + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2RotWsumShared(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 1, s);
}

/// Decode multi-row (`M = 1..32`) HINT4 Stage-2 gather-GEMV with inline `SwiGLU + splitmix64 + FWHT256` over `[total_pairs, 1024]` Gate+Up output.
pub fn moeGemvHint4lStage2SwigluRotWsum(
    act_gate_up: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_gate_up, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, 2, s);
}

/// Decode multi-row (`M = 1..32`) HINT4 Stage-2 gather-GEMV with inline `SwiGLU + splitmix64 + FWHT256` + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2SwigluRotWsumShared(
    act_gate_up: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_gate_up, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 2, s);
}

/// W8A8 HINT4 decode gather-GEMV (`int8 x int8 -> int32` per 256-block, `M = 1..16`):
/// `xq [M, K]` int8, `xs [M, K/256]` f32, `w [E, N, K/2]` uint8, `ms` u64/u32, `ws [E, N, K/256]` f32, `inds [total_pairs]`.
pub fn moeGemvHint4lB256I8(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(xs) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const kern = try getStage1GemvI8Kernel(gm.n_lut, @max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk)));
    const key = GemvH4I8CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .gs = gs, .n_lut = gm.n_lut, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_gemv_h4_i8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_gemv_h4_i8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ xq, xs, w, ms, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

fn launchHint4lStage2WsumI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(act_s) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, s));
    }

    const kern = try getStage2GemvI8Kernel(with_shared, gm.n_lut, m_rows);
    const key = Stage2H4I8CfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .with_shared = with_shared, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_stage2_h4_i8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_stage2_h4_i8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    } else {
        const ins = [_]mlx.mlx_array{ act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

/// W8A8 HINT4 decode Stage-2 across `topk` experts + weighted sum (`int8 x int8 -> int32` per 256-block).
pub fn moeGemvHint4lStage2WeightedSumI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2WsumI8(act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, s);
}

/// W8A8 HINT4 decode Stage-2 across `topk` experts + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2WeightedSumSharedI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2WsumI8(act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, s);
}

/// Cooperative BM=64 BN=128 NAX grouped GEMM over HINT4 3D experts (`WS [E, N, K/256]`).
pub fn coopGemmHint4lB256(
    xq: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    n: c_int,
    k: c_int,
    is_mapped: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const kern = try getCoopGemmKernel(gm.n_lut);
    const key = CoopGemmH4CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .n = n, .k = k, .is_mapped = is_mapped, .gs = gs, .n_lut = gm.n_lut, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_coop_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = @divTrunc(n + 127, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_coop_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w, ms, xs, ws, tiles, tcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Fused Stage-1 cooperative NAX GEMM (`BM=64, block_inter=256`) over HINT4 3D experts + SwiGLU +
/// `splitmix64` sign + `H=256` FWHT + symmetric INT8 quantization (`F`), emitting
/// `(act_q [total_pairs, inter] int8, act_s [inter / 256, total_pairs] f32)`.
pub fn coopGemmHint4lStage1SwigluQuantB256(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k: c_int,
    is_mapped: bool,
    group_size: u32,
    s: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    if (total_pairs < 1 or max_tiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_gu, group_size, k);
    const gs = gm.gs;

    const kern = try getStage1SwigluQuantKernel(gm.n_lut);
    const key = Stage1SwqH4CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .inter = inter, .k = k, .is_mapped = is_mapped, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_swq_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        const nb_inter = @divExact(inter, 256);
        const ssh = [_]c_int{ nb_inter, total_pairs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 256, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s1_swq_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_gu, ms_gu, xs, ws_gu, tiles, tcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Fused Stage-2 cooperative NAX grouped GEMM over HINT4 3D experts + weighted atomic scatter-reduce -> `[m_rows, k_out]`.
pub fn coopGemmHint4lStage2ScatterB256(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_out: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;

    if (hint4lDetI32Enabled()) {
        const kern = try getStage2ScatterDetI32Kernel(gm.n_lut);
        const key = Stage2ScH4CfgKey{ .m_rows = m_rows, .max_tiles = max_tiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_s2_sc_h4_det_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ m_rows, k_out };
            const ovf_sh = [_]c_int{1};
            const n_blocks = @divTrunc(k_out + 127, 128);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, max_tiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
            try g_s2_sc_h4_det_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, tiles, tcount, order, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var y_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_acc);
        var y_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_hi);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&y_hi, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 2));
        return try finalizeHint4lDetI32(y_acc, y_hi, y_ovf, m_rows, k_out, out_dt, s);
    }

    const kern = try getStage2ScatterKernel(gm.n_lut);
    const key = Stage2ScH4CfgKey{ .m_rows = m_rows, .max_tiles = max_tiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_sc_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 127, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s2_sc_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, tiles, tcount, order, scores };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y_f32 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y_f32, out_vec, 0));
    if (out_dt == .float32) return y_f32;
    defer _ = mlx.mlx_array_free(y_f32);
    var y_cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cast);
    try mlx.check(mlx.mlx_astype(&y_cast, y_f32, out_dt, s));
    return y_cast;
}

/// Double-buffered inline HINT4L (`N_LUT=16, GS=16`) Stage-2 cooperative NAX GEMM (`MODE 18`) + `DET_I32=5` deterministic scatter + optional shared-expert residual.
pub fn coopGemmHint4lStage2Det5InlineB256(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return coopGemmHint4lStage2Det5InlineImpl(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        shared_down_opt,
        gate_opt,
        total_pairs,
        max_tiles,
        k_dim,
        inter,
        m_rows,
        topk,
        out_dt,
        null,
        st,
    );
}

/// Double-buffered inline HINT4L (`N_LUT=16, GS=16`) Stage-2 cooperative NAX GEMM (`MODE 18`) + `DET_I32=5` overflow table build, deferring finalization.
pub fn coopGemmHint4lStage2Det5InlineDeferredB256(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.Det5Deferred {
    var out: hint8_moe_fused.Det5Deferred = .{};
    errdefer out.deinit();
    const dummy = try coopGemmHint4lStage2Det5InlineImpl(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        null,
        null,
        total_pairs,
        max_tiles,
        k_dim,
        inter,
        m_rows,
        topk,
        .bfloat16,
        &out,
        st,
    );
    if (dummy.ctx != null) _ = mlx.mlx_array_free(dummy);
    return out;
}

fn coopGemmHint4lStage2Det5InlineImpl(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    det5_defer_out: ?*hint8_moe_fused.Det5Deferred,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or topk > 15 or
        m_rows * topk != total_pairs or k_dim < 128 or @rem(k_dim, 128) != 0 or
        inter < 256 or @rem(inter, 256) != 0 or
        @as(i64, m_rows) * @as(i64, k_dim) > 0x7FFFFFFE)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn_q) != .uint8 or mlx.mlx_array_dtype(w_dn_m) != .uint64) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if ((shared_down_opt != null) != (gate_opt != null)) return error.TurboNaxBadShape;
    if (shared_down_opt != null and gate_opt != null) {
        if (@rem(k_dim, 4) != 0) return error.TurboNaxBadShape;
        const sh_dt = mlx.mlx_array_dtype(shared_down_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
    }
    if (mlx.mlx_array_ndim(w_dn_q) < 1) return error.TurboNaxBadShape;
    const e_cnt: c_int = mlx.mlx_array_shape(w_dn_q)[0];
    if (e_cnt < 1) return error.TurboNaxBadShape;

    const pt_max: c_int = @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs));
    var pt: hint8_moe_fused.PairTilesOut = try hint8_moe_fused.buildPairTiles(tiles, tcount, pt_max, st);
    defer pt.deinit();

    const kern = try getStage2Det5InlineKernel();
    const key = Stage2Det5InlineH4CfgKey{
        .m_rows = m_rows,
        .pt_max = pt_max,
        .k_dim = k_dim,
        .inter = inter,
        .topk = topk,
        .sc_dt = sc_dt,
        .ord_dt = ord_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_det5_inline_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        try hint8_moe_fused.addDetI32Outputs(c, m_rows, k_dim, 5);
        const n_blocks = @divExact(k_dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, pt_max * 256, n_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ORD_T", ord_dt));
        try g_s2_det5_inline_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, pt.tiles, pt.count, order, scores };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    if (det5_defer_out) |d_out| {
        var y_acc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_acc);
        var ovf_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_idx);
        var ovf_val = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_val);
        var ovf_cnt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_cnt);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_val, out_vec, 2));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_cnt, out_vec, 3));
        const tbl: hint8_moe_fused.Det5Table = try hint8_moe_fused.buildDet5Table(ovf_idx, ovf_val, ovf_cnt, st);
        d_out.* = .{
            .y_acc = y_acc,
            .ht_key = tbl.ht_key,
            .ht_val = tbl.ht_val,
            .ovf_bloom = tbl.ovf_bloom,
            .ht_stat = tbl.ht_stat,
        };
        return .{ .ctx = null };
    }
    return try hint8_moe_fused.dispatchDetI32Finalize(out_vec, shared_down_opt, gate_opt, m_rows, k_dim, 5, out_dt, st);
}

pub const QuadTilesOut = struct {
    quads: mlx.mlx_array,
    count: mlx.mlx_array,
    max_quads: c_int,

    pub fn deinit(self: *QuadTilesOut) void {
        _ = mlx.mlx_array_free(self.quads);
        _ = mlx.mlx_array_free(self.count);
    }
};

/// Groups up to `max_quad` (1..4) consecutive same-expert full-64 M-tiles on-GPU for `<= 8 KB` SMEM `MODE 19`.
pub fn routeQuadTilesHint4l(
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,
    max_quad: c_int,
    max_tiles: c_int,
    s: mlx.mlx_stream,
) !QuadTilesOut {
    if (max_tiles < 1 or max_quad < 1 or max_quad > 4) return error.TurboNaxBadShape;
    const kern = try getRouteQuadTilesKernel();
    const key = RouteQuadH4CfgKey{ .max_quad = max_quad, .max_tiles = max_tiles };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_route_quad_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const qt_sh = [_]c_int{ max_tiles, 4 };
        const qc_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qt_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qc_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "QUAD_LIM", max_quad));
        try g_route_quad_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ tiles, count };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var quads = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(quads);
    var qcount = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qcount);
    try mlx.check(mlx.mlx_vector_array_get(&quads, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&qcount, out_vec, 1));
    return .{ .quads = quads, .count = qcount, .max_quads = max_tiles };
}

/// `<= 8 KB` SMEM double-buffered inline HINT4L (`N_LUT=16, GS=16`) Stage-2 cooperative NAX GEMM (`MODE 19`, `BN=64, TILE_QUAD=2|4`)
/// + `DET_I32=5` deterministic scatter + optional shared-expert residual.
pub fn coopGemmHint4lStage2Det5InlineQuadB256(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    tile_quad: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return coopGemmHint4lStage2Det5InlineQuadImpl(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        shared_down_opt,
        gate_opt,
        total_pairs,
        max_tiles,
        k_dim,
        inter,
        m_rows,
        topk,
        out_dt,
        tile_quad,
        null,
        st,
    );
}

/// `<= 8 KB` SMEM double-buffered inline HINT4L (`N_LUT=16, GS=16`) Stage-2 cooperative NAX GEMM (`MODE 19`, `BN=64, TILE_QUAD=2|4`)
/// + `DET_I32=5` overflow table build, deferring finalization.
pub fn coopGemmHint4lStage2Det5InlineQuadDeferredB256(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    tile_quad: c_int,
    st: mlx.mlx_stream,
) !hint8_moe_fused.Det5Deferred {
    var out: hint8_moe_fused.Det5Deferred = .{};
    errdefer out.deinit();
    const dummy = try coopGemmHint4lStage2Det5InlineQuadImpl(
        act_q,
        w_dn_q,
        w_dn_m,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        null,
        null,
        total_pairs,
        max_tiles,
        k_dim,
        inter,
        m_rows,
        topk,
        .bfloat16,
        tile_quad,
        &out,
        st,
    );
    if (dummy.ctx != null) _ = mlx.mlx_array_free(dummy);
    return out;
}

fn coopGemmHint4lStage2Det5InlineQuadImpl(
    act_q: mlx.mlx_array,
    w_dn_q: mlx.mlx_array,
    w_dn_m: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    tile_quad: c_int,
    det5_defer_out: ?*hint8_moe_fused.Det5Deferred,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or topk > 15 or
        m_rows * topk != total_pairs or k_dim < 64 or @rem(k_dim, 64) != 0 or
        inter < 256 or @rem(inter, 256) != 0 or
        (tile_quad != 2 and tile_quad != 4) or
        @as(i64, m_rows) * @as(i64, k_dim) > 0x7FFFFFFE)
    {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn_q) != .uint8 or mlx.mlx_array_dtype(w_dn_m) != .uint64) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if ((shared_down_opt != null) != (gate_opt != null)) return error.TurboNaxBadShape;
    if (shared_down_opt != null and gate_opt != null) {
        if (@rem(k_dim, 4) != 0) return error.TurboNaxBadShape;
        const sh_dt = mlx.mlx_array_dtype(shared_down_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
    }
    if (mlx.mlx_array_ndim(w_dn_q) < 1) return error.TurboNaxBadShape;
    const e_cnt: c_int = mlx.mlx_array_shape(w_dn_q)[0];
    if (e_cnt < 1) return error.TurboNaxBadShape;

    var qt = try routeQuadTilesHint4l(tiles, tcount, tile_quad, max_tiles, st);
    defer qt.deinit();
    const qt_max: c_int = @min(max_tiles, @divTrunc(total_pairs + 64 * tile_quad - 1, 64 * tile_quad) + @min(e_cnt, total_pairs));

    const kern = try getStage2Det5InlineQuadKernel();
    const key = Stage2Det5InlineQuadH4CfgKey{
        .m_rows = m_rows,
        .qt_max = qt_max,
        .k_dim = k_dim,
        .inter = inter,
        .topk = topk,
        .tile_quad = tile_quad,
        .sc_dt = sc_dt,
        .ord_dt = ord_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_det5_inline_quad_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        try hint8_moe_fused.addDetI32Outputs(c, m_rows, k_dim, 5);
        const n_blocks = @divExact(k_dim, 64);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, qt_max * 256, n_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_QUAD", tile_quad));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ORD_T", ord_dt));
        try g_s2_det5_inline_quad_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, qt.quads, qt.count, order, scores };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    if (det5_defer_out) |d_out| {
        var y_acc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_acc);
        var ovf_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_idx);
        var ovf_val = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_val);
        var ovf_cnt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_cnt);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_val, out_vec, 2));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_cnt, out_vec, 3));
        const tbl: hint8_moe_fused.Det5Table = try hint8_moe_fused.buildDet5Table(ovf_idx, ovf_val, ovf_cnt, st);
        d_out.* = .{
            .y_acc = y_acc,
            .ht_key = tbl.ht_key,
            .ht_val = tbl.ht_val,
            .ovf_bloom = tbl.ovf_bloom,
            .ht_stat = tbl.ht_stat,
        };
        return .{ .ctx = null };
    }
    return try hint8_moe_fused.dispatchDetI32Finalize(out_vec, shared_down_opt, gate_opt, m_rows, k_dim, 5, out_dt, st);
}

pub const PairTilesOut = struct {
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    max_ptiles: c_int,

    pub fn deinit(self: *PairTilesOut) void {
        _ = mlx.mlx_array_free(self.ptiles);
        _ = mlx.mlx_array_free(self.pcount);
    }
};

/// Pairs consecutive same-expert full-64 M-tiles on-GPU for weight-stationary paired-M (`BM=128`) NAX execution.
pub fn routePairTilesHint4l(
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    max_tiles: c_int,
    s: mlx.mlx_stream,
) !PairTilesOut {
    if (max_tiles < 1) return error.TurboNaxBadShape;
    const kern = try getRoutePairTilesKernel();
    const key = RoutePairH4CfgKey{ .max_tiles = max_tiles };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_route_pair_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const pt_sh = [_]c_int{ max_tiles, 4 };
        const pc_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pt_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pc_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try g_route_pair_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ tiles, tcount };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var ptiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ptiles);
    var pcount = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(pcount);
    try mlx.check(mlx.mlx_vector_array_get(&ptiles, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pcount, out_vec, 1));
    return .{ .ptiles = ptiles, .pcount = pcount, .max_ptiles = max_tiles };
}

/// Paired-M (`BM=128`) weight-stationary HINT4 (`N_LUT=16` & `N_LUT=256`) Stage-1 cooperative NAX GEMM + SwiGLU + H256 + F quant.
pub fn coopGemmHint4lStage1SwigluQuantPairM(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_ptiles: c_int,
    inter: c_int,
    k: c_int,
    is_mapped: bool,
    group_size: u32,
    s: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    if (total_pairs < 1 or max_ptiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_gu, group_size, k);
    const gs = gm.gs;
    if (gm.n_lut == 256 and gs != 16) return error.TurboNaxBadShape;

    const s1_mode = h4lPairS1Mode();
    const nt_s1: c_int = if (s1_mode == 0) 512 else 256;
    const kern = try getStage1SwigluQuantPairMKernel(gm.n_lut, s1_mode);
    const key = Stage1PairMH4CfgKey{ .total_pairs = total_pairs, .max_ptiles = max_ptiles, .inter = inter, .k = k, .is_mapped = is_mapped, .gs = gs, .n_lut = gm.n_lut, .s1_mode = s1_mode };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_pairm_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        const nb_inter = @divExact(inter, 256);
        const ssh = [_]c_int{ nb_inter, total_pairs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * nt_s1, max_ptiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s1, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s1_pairm_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_gu, ms_gu, xs, ws_gu, ptiles, pcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Paired-M (`BM=128`) weight-stationary HINT4 (`N_LUT=16` & `N_LUT=256`) Stage-2 cooperative NAX GEMM + weighted atomic scatter-reduce -> `[m_rows, k_out]`.
pub fn coopGemmHint4lStage2ScatterPairM(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_ptiles: c_int,
    k_out: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return coopGemmHint4lStage2ScatterPairMWithShared(
        act_q,
        w_dn,
        ms_dn,
        act_s,
        ws_dn,
        ptiles,
        pcount,
        order,
        scores,
        null,
        null,
        total_pairs,
        max_ptiles,
        k_out,
        inter,
        m_rows,
        topk,
        group_size,
        out_dt,
        s,
    );
}

/// Paired-M (`BM=128`) weight-stationary HINT4 (`N_LUT=16` & `N_LUT=256`) Stage-2 cooperative NAX GEMM + weighted scatter-reduce + optional fused shared-expert residual (`shared_down * sigmoid(gate)`).
pub fn coopGemmHint4lStage2ScatterPairMWithShared(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_ptiles: c_int,
    k_out: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_ptiles < 1 or m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const with_shared = shared_down_opt != null and gate_opt != null;
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_down_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
    }
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;
    if (gm.n_lut == 256 and gs != 16) return error.TurboNaxBadShape;

    const det_mode = hint4lDetI32Mode();
    if (det_mode == 2 or det_mode == 5) {
        const kern = try getStage2ScatterPairMDetI32Kernel(gm.n_lut, det_mode);
        const key = Stage2PairMH4CfgKey{ .m_rows = m_rows, .max_ptiles = max_ptiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .det_mode = det_mode };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_s2_pairm_h4_det_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ m_rows, k_out };
            const n_blocks = @divTrunc(k_out + 127, 128);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            if (det_mode == 5) {
                const ovf_sh = [_]c_int{262144};
                const cnt_sh = [_]c_int{1};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .int32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &cnt_sh, 1, .uint32));
            } else {
                const ovf_sh = [_]c_int{1};
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 512, max_ptiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
            try g_s2_pairm_h4_det_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, ptiles, pcount, order, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var y_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_acc);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
        if (det_mode == 5) {
            var ovf_idx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ovf_idx);
            var ovf_val = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ovf_val);
            var ovf_cnt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ovf_cnt);
            try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, out_vec, 1));
            try mlx.check(mlx.mlx_vector_array_get(&ovf_val, out_vec, 2));
            try mlx.check(mlx.mlx_vector_array_get(&ovf_cnt, out_vec, 3));
            return try finalizeHint4lDet5(y_acc, ovf_idx, ovf_val, ovf_cnt, shared_down_opt, gate_opt, m_rows, k_out, out_dt, s);
        }
        var y_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_hi);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&y_hi, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 2));
        return try finalizeHint4lDetI32WithShared(y_acc, y_hi, y_ovf, shared_down_opt, gate_opt, m_rows, k_out, out_dt, s);
    }

    const kern = try getStage2ScatterPairMKernel(gm.n_lut);
    const key = Stage2PairMH4CfgKey{ .m_rows = m_rows, .max_ptiles = max_ptiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .det_mode = 0 };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_pairm_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 127, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 512, max_ptiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s2_pairm_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, ptiles, pcount, order, scores };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y_f32 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y_f32, out_vec, 0));
    if (with_shared) {
        defer _ = mlx.mlx_array_free(y_f32);
        return try hint8_moe_fused.moeAddSharedGate(y_f32, shared_down_opt.?, gate_opt.?, m_rows, k_out, out_dt, s);
    }
    if (out_dt == .float32) return y_f32;
    defer _ = mlx.mlx_array_free(y_f32);
    var y_cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cast);
    try mlx.check(mlx.mlx_astype(&y_cast, y_f32, out_dt, s));
    return y_cast;
}

// ── Host reference + GPU parity tests (G16 & G32) ──

fn unpackHostRow(
    w_packed: []const u8,
    ms_u64: u64,
    ms_u32: u32,
    ms_u8: []const u8,
    n_lut: u32,
    g_size: u32,
    blk_idx: usize,
    out_i8: []i8,
) void {
    for (0..256) |k_in_blk| {
        const sub: usize = k_in_blk / g_size;
        const abs_k = blk_idx * 256 + k_in_blk;
        const byte = w_packed[abs_k >> 1];
        const nib: usize = if ((abs_k & 1) == 0) (byte & 0xF) else ((byte >> 4) & 0xF);
        if (n_lut == 256) {
            const m_idx: usize = @intCast(ms_u8[blk_idx * (256 / 16) + sub]);
            out_i8[abs_k] = HINT4_LUT_G16_M8[m_idx][nib];
        } else {
            const lut = if (g_size == 16) &HINT4_LUT_G16 else &HINT4_LUT_G32;
            const m_idx: usize = if (g_size == 16)
                @intCast((ms_u64 >> @as(u6, @intCast(4 * sub))) & 0xF)
            else
                @intCast((ms_u32 >> @as(u5, @intCast(4 * sub))) & 0xF);
            out_i8[abs_k] = lut[m_idx][nib];
        }
    }
}

const Hint4MoeWeights = struct {
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    q_gu: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    q_dn: mlx.mlx_array,
    host_q_gu: []i8,
    host_q_dn: []i8,
    group_size: u32,

    fn deinit(self: *Hint4MoeWeights) void {
        _ = mlx.mlx_array_free(self.w_gu);
        _ = mlx.mlx_array_free(self.ms_gu);
        _ = mlx.mlx_array_free(self.ws_gu);
        _ = mlx.mlx_array_free(self.q_gu);
        _ = mlx.mlx_array_free(self.w_dn);
        _ = mlx.mlx_array_free(self.ms_dn);
        _ = mlx.mlx_array_free(self.ws_dn);
        _ = mlx.mlx_array_free(self.q_dn);
        std.heap.c_allocator.free(self.host_q_gu);
        std.heap.c_allocator.free(self.host_q_dn);
    }
};

fn makeHint4MoeBank(n_exp: usize, n: usize, k: usize, g_size: u32, n_lut: u32, prng: *std.Random.DefaultPrng) !struct {
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    q_ref: mlx.mlx_array,
    host_q: []i8,
} {
    const alloc = std.heap.c_allocator;
    const rng = prng.random();
    const nb = @divExact(k, 256);
    const total_rows = n_exp * n;

    const w_buf = try alloc.alloc(u8, total_rows * (k / 2));
    defer alloc.free(w_buf);
    for (w_buf) |*bp| bp.* = rng.int(u8);

    const ws_buf = try alloc.alloc(f32, total_rows * nb);
    defer alloc.free(ws_buf);
    for (ws_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const host_q = try alloc.alloc(i8, total_rows * k);
    errdefer alloc.free(host_q);

    var ms_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ms_arr);
    if (n_lut == 256) {
        const n_ms = @divExact(k, 16);
        const ms8 = try alloc.alloc(u8, total_rows * n_ms);
        defer alloc.free(ms8);
        for (ms8) |*mp| mp.* = rng.int(u8);
        for (0..total_rows) |r| {
            const ms_r = ms8[r * n_ms ..][0..n_ms];
            for (0..nb) |g| {
                unpackHostRow(w_buf[r * (k / 2) ..][0 .. k / 2], 0, 0, ms_r, 256, g_size, g, host_q[r * k ..][0..k]);
            }
        }
        ms_arr = mlx.mlx_array_new_data(ms8.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(n_ms) }, 3, .uint8);
    } else if (g_size == 16) {
        const ms64 = try alloc.alloc(u64, total_rows * nb);
        defer alloc.free(ms64);
        for (0..total_rows) |r| {
            for (0..nb) |g| {
                const m = rng.int(u64);
                ms64[r * nb + g] = m;
                unpackHostRow(w_buf[r * (k / 2) ..][0 .. k / 2], m, 0, &.{}, 16, g_size, g, host_q[r * k ..][0..k]);
            }
        }
        ms_arr = mlx.mlx_array_new_data(ms64.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(nb) }, 3, .uint64);
    } else {
        const ms32 = try alloc.alloc(u32, total_rows * nb);
        defer alloc.free(ms32);
        for (0..total_rows) |r| {
            for (0..nb) |g| {
                const m = rng.int(u32);
                ms32[r * nb + g] = m;
                unpackHostRow(w_buf[r * (k / 2) ..][0 .. k / 2], 0, m, &.{}, 16, g_size, g, host_q[r * k ..][0..k]);
            }
        }
        ms_arr = mlx.mlx_array_new_data(ms32.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(nb) }, 3, .uint32);
    }

    const w_arr = mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(k / 2) }, 3, .uint8);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(nb) }, 3, .float32);
    errdefer _ = mlx.mlx_array_free(ws_arr);
    const q_arr = mlx.mlx_array_new_data(host_q.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(k) }, 3, .int8);
    return .{ .w = w_arr, .ms = ms_arr, .ws = ws_arr, .q_ref = q_arr, .host_q = host_q };
}

fn makeHint4MoeWeights(n_exp: usize, k_dim: usize, inter: usize, g_size: u32, n_lut: u32, seed: u64) !Hint4MoeWeights {
    var prng = std.Random.DefaultPrng.init(seed);
    const gu = try makeHint4MoeBank(n_exp, 2 * inter, k_dim, g_size, n_lut, &prng);
    errdefer {
        _ = mlx.mlx_array_free(gu.w);
        _ = mlx.mlx_array_free(gu.ms);
        _ = mlx.mlx_array_free(gu.ws);
        _ = mlx.mlx_array_free(gu.q_ref);
        std.heap.c_allocator.free(gu.host_q);
    }
    const dn = try makeHint4MoeBank(n_exp, k_dim, inter, g_size, n_lut, &prng);
    return .{
        .w_gu = gu.w,
        .ms_gu = gu.ms,
        .ws_gu = gu.ws,
        .q_gu = gu.q_ref,
        .host_q_gu = gu.host_q,
        .w_dn = dn.w,
        .ms_dn = dn.ms,
        .ws_dn = dn.ws,
        .q_dn = dn.q_ref,
        .host_q_dn = dn.host_q,
        .group_size = g_size,
    };
}

fn fillNormal(buf: []f32, seed: u64, bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*slot_p| {
        const val = rng.floatNorm(f32);
        slot_p.* = if (bf16) host.bf16Value(host.bf16Bits(val)) else val;
    }
}

fn fillRouting(inds_buf: []u32, scores_buf: []f32, m_rows: usize, topk: usize, n_exp: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..m_rows) |tok| {
        var sum_w: f32 = 0.0;
        for (0..topk) |t_idx| {
            var picked = (tok * 5 + t_idx * 3 + rng.uintLessThan(usize, n_exp)) % n_exp;
            while (true) {
                var dup = false;
                for (0..t_idx) |prev_t| {
                    if (inds_buf[tok * topk + prev_t] == @as(u32, @intCast(picked))) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) break;
                picked = (picked + 1) % n_exp;
            }
            inds_buf[tok * topk + t_idx] = @intCast(picked);
            const wt = 0.2 + rng.float(f32);
            scores_buf[tok * topk + t_idx] = wt;
            sum_w += wt;
        }
        for (0..topk) |t_idx| scores_buf[tok * topk + t_idx] /= sum_w;
    }
}

const BuiltTiles = struct {
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    rmap: mlx.mlx_array,
    max_tiles: c_int,

    fn deinit(self: *BuiltTiles) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.tcount);
        _ = mlx.mlx_array_free(self.order);
        _ = mlx.mlx_array_free(self.rmap);
    }
};

fn buildSortedTiles(inds_buf: []const u32, topk: usize, n_exp: usize) !BuiltTiles {
    const alloc = std.heap.c_allocator;
    const total_pairs = inds_buf.len;

    const counts = try alloc.alloc(usize, n_exp);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds_buf) |ex_id| counts[ex_id] += 1;

    const offsets = try alloc.alloc(usize, n_exp);
    defer alloc.free(offsets);
    var cur: usize = 0;
    for (0..n_exp) |ex_i| {
        offsets[ex_i] = cur;
        cur += counts[ex_i];
    }

    const order_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(order_buf);
    const rmap_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(rmap_buf);

    const fill_pos = try alloc.dupe(usize, offsets);
    defer alloc.free(fill_pos);
    for (inds_buf, 0..) |ex_id, orig_pair| {
        const dst = fill_pos[ex_id];
        fill_pos[ex_id] += 1;
        order_buf[dst] = @intCast(orig_pair);
        rmap_buf[dst] = @intCast(orig_pair / topk);
    }

    var tile_count: usize = 0;
    for (counts) |cnt| tile_count += (cnt + 63) / 64;
    const tiles_buf = try alloc.alloc(u32, tile_count * 4);
    defer alloc.free(tiles_buf);
    var ti: usize = 0;
    for (0..n_exp) |ex_i| {
        const cnt = counts[ex_i];
        var off: usize = 0;
        while (off < cnt) : (off += 64) {
            tiles_buf[ti * 4 + 0] = @intCast(offsets[ex_i] + off);
            tiles_buf[ti * 4 + 1] = @intCast(ex_i);
            tiles_buf[ti * 4 + 2] = @intCast(@min(@as(usize, 64), cnt - off));
            tiles_buf[ti * 4 + 3] = 0;
            ti += 1;
        }
    }
    const tc_val = [_]u32{@intCast(tile_count)};
    const tiles_arr = mlx.mlx_array_new_data(tiles_buf.ptr, &[_]c_int{ @intCast(tile_count), 4 }, 2, .uint32);
    errdefer _ = mlx.mlx_array_free(tiles_arr);
    const tcount_arr = mlx.mlx_array_new_data(&tc_val, &[_]c_int{1}, 1, .uint32);
    errdefer _ = mlx.mlx_array_free(tcount_arr);
    const order_arr = mlx.mlx_array_new_data(order_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    errdefer _ = mlx.mlx_array_free(order_arr);
    const rmap_arr = mlx.mlx_array_new_data(rmap_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    return .{ .tiles = tiles_arr, .tcount = tcount_arr, .order = order_arr, .rmap = rmap_arr, .max_tiles = @intCast(tile_count) };
}

fn checkMaxDiff(a: mlx.mlx_array, b: mlx.mlx_array, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !struct { max_abs: f64, rel_l2: f64 } {
    _ = s;
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    var max_abs: f64 = 0.0;
    var e2: f64 = 0.0;
    var r2: f64 = 0.0;
    for (0..n) |i| {
        const av = arrays.outAt(a, dt, i);
        const bv = arrays.outAt(b, dt, i);
        const d = @abs(av - bv);
        if (d > max_abs) max_abs = d;
        e2 += d * d;
        r2 += bv * bv;
    }
    return .{ .max_abs = max_abs, .rel_l2 = if (r2 > 0.0) @sqrt(e2 / r2) else @sqrt(e2) };
}

fn verifyI8Exact(tag: []const u8, q_gpu: mlx.mlx_array, want_q: []const i8, s: mlx.mlx_stream) !bool {
    var q_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_i32);
    try mlx.check(mlx.mlx_astype(&q_i32, q_gpu, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q_i32));
    const ptr = mlx.mlx_array_data_int32(q_i32) orelse return error.NoHostData;
    for (want_q, 0..) |want, i| {
        if (ptr[i] != @as(i32, want)) {
            std.debug.print("{s} mismatch idx={d}: got={d} want={d}\n", .{ tag, i, ptr[i], want });
            return false;
        }
    }
    return true;
}

pub fn checkUnpackV3ShufParity(s: mlx.mlx_stream) !bool {
    const cases = [_]struct { e: usize, n: usize, k: usize }{
        .{ .e = 1, .n = 128, .k = 2048 },
        .{ .e = 1, .n = 127, .k = 2048 },
        .{ .e = 1, .n = 128, .k = 512 },
        .{ .e = 1, .n = 127, .k = 512 },
        .{ .e = 1, .n = 1, .k = 512 },
        .{ .e = 3, .n = 43, .k = 512 },
    };
    var prng = std.Random.DefaultPrng.init(0x9E3779B97F4A7C15);
    var dep_val: u32 = 0xCAFEBABE;
    const dep_arr = mlx.mlx_array_new_data(&dep_val, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(dep_arr);

    for (cases) |cs| {
        const bank = try makeHint4MoeBank(cs.e, cs.n, cs.k, 16, 16, &prng);
        defer {
            _ = mlx.mlx_array_free(bank.w);
            _ = mlx.mlx_array_free(bank.ms);
            _ = mlx.mlx_array_free(bank.ws);
            _ = mlx.mlx_array_free(bank.q_ref);
            std.heap.c_allocator.free(bank.host_q);
        }

        const q_v3 = try unpackHint4lMoeToI8WithDepUnpackMode(bank.w, bank.ms, null, @intCast(cs.e), @intCast(cs.n), @intCast(cs.k), 16, 3, false, s);
        defer _ = mlx.mlx_array_free(q_v3);
        if (!(try verifyI8Exact("hint4_moe unpack_v3_ref", q_v3, bank.host_q, s))) return false;

        const q_shuf = try unpackHint4lMoeToI8Impl(bank.w, bank.ms, null, 0, @intCast(cs.e), @intCast(cs.n), @intCast(cs.k), 16, 3, false, true, s);
        defer _ = mlx.mlx_array_free(q_shuf);
        if (!(try verifyI8Exact("hint4_moe unpack_v3_shuf", q_shuf, bank.host_q, s))) return false;

        const q_shuf_dep = try unpackHint4lMoeToI8Impl(bank.w, bank.ms, dep_arr, 0, @intCast(cs.e), @intCast(cs.n), @intCast(cs.k), 16, 3, false, true, s);
        defer _ = mlx.mlx_array_free(q_shuf_dep);
        if (!(try verifyI8Exact("hint4_moe unpack_v3_shuf_dep", q_shuf_dep, bank.host_q, s))) return false;

        if (cs.e >= 2) {
            const row_elems = cs.n * cs.k;
            const q_shuf_sl = try unpackHint4lMoeToI8Impl(bank.w, bank.ms, null, @intCast(cs.n), 1, @intCast(cs.n), @intCast(cs.k), 16, 3, false, true, s);
            defer _ = mlx.mlx_array_free(q_shuf_sl);
            if (!(try verifyI8Exact("hint4_moe unpack_v3_shuf_slice", q_shuf_sl, bank.host_q[row_elems .. 2 * row_elems], s))) return false;
        }
    }
    return true;
}

fn checkUnpackParity(w: mlx.mlx_array, ms: mlx.mlx_array, host_q: []const i8, n_exp: usize, n: usize, k: usize, g_size: u32, s: mlx.mlx_stream) !bool {
    const q_gpu = try unpackHint4lMoeToI8(w, ms, @intCast(n_exp), @intCast(n), @intCast(k), g_size, s);
    defer _ = mlx.mlx_array_free(q_gpu);
    if (!(try verifyI8Exact("hint4_moe unpack", q_gpu, host_q, s))) return false;

    var dep_val: u32 = 0x12345678;
    const dep_arr = mlx.mlx_array_new_data(&dep_val, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(dep_arr);
    const q_dep = try unpackHint4lMoeToI8WithDep(w, ms, dep_arr, @intCast(n_exp), @intCast(n), @intCast(k), g_size, s);
    defer _ = mlx.mlx_array_free(q_dep);
    if (!(try verifyI8Exact("hint4_moe unpack_dep", q_dep, host_q, s))) return false;

    if (g_size == 16 and mlx.mlx_array_dtype(ms) == .uint64) {
        for ([_]bool{ false, true }) |tg_st| {
            const q_v3 = try unpackHint4lMoeToI8WithDepUnpackMode(w, ms, null, @intCast(n_exp), @intCast(n), @intCast(k), g_size, 3, tg_st, s);
            defer _ = mlx.mlx_array_free(q_v3);
            if (!(try verifyI8Exact("hint4_moe unpack_v3", q_v3, host_q, s))) return false;
        }
        const q_v3_shuf = try unpackHint4lMoeToI8Impl(w, ms, null, 0, @intCast(n_exp), @intCast(n), @intCast(k), g_size, 3, false, true, s);
        defer _ = mlx.mlx_array_free(q_v3_shuf);
        if (!(try verifyI8Exact("hint4_moe unpack_v3_shuf", q_v3_shuf, host_q, s))) return false;
        if (n_exp >= 2) {
            const e_half = n_exp / 2;
            const e_rest = n_exp - e_half;
            const q_hi = try unpackHint4lMoeSliceToI8UnpackMode(w, ms, null, @intCast(e_half), @intCast(e_rest), @intCast(n), @intCast(k), g_size, 3, false, s);
            defer _ = mlx.mlx_array_free(q_hi);
            const row_elems = e_half * n * k;
            if (!(try verifyI8Exact("hint4_moe unpack_slice", q_hi, host_q[row_elems..], s))) return false;
        }
    }
    return true;
}

fn diffOk(tag: []const u8, g_size: u32, m_rows: usize, out_dt: mlx.mlx_dtype, d: anytype, f32_lim: f64) bool {
    const pass = if (out_dt == .float32) d.max_abs <= f32_lim else d.rel_l2 <= 5e-3;
    if (!pass) {
        std.debug.print("hint4_moe g={d} {s} M={d} out={d}: max_abs={e:.3} rel_l2={e:.3} -> FAIL\n", .{
            g_size, tag, m_rows, @backingInt(out_dt), d.max_abs, d.rel_l2,
        });
    }
    return pass;
}

fn checkGroupCase(g_size: u32, n_lut: u32, m_dec: usize, m_pre: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;
    var weights = try makeHint4MoeWeights(n_exp, k_dim, inter, g_size, n_lut, seed);
    defer weights.deinit();

    // 1. Bit-exact GPU unpack parity
    if (!(try checkUnpackParity(weights.w_gu, weights.ms_gu, weights.host_q_gu, n_exp, 2 * inter, k_dim, g_size, s))) return false;
    if (!(try checkUnpackParity(weights.w_dn, weights.ms_dn, weights.host_q_dn, n_exp, k_dim, inter, g_size, s))) return false;

    // 2. Decode Stage-1 + Stage-2 weighted sum parity
    {
        const total_pairs = m_dec * topk;
        const x_buf = try alloc.alloc(f32, m_dec * k_dim);
        defer alloc.free(x_buf);
        fillNormal(x_buf, seed + 17, false);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_dec, topk, n_exp, seed + 29);

        const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_arr);
        const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, s);
        defer _ = mlx.mlx_array_free(x_rot);
        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_arr);

        const y1_got = try moeGemvHint4lB256(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_got);
        const y1_ref = try hint8_moe.moeGemvB256(x_rot, weights.q_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_ref);
        const d1 = try checkMaxDiff(y1_got, y1_ref, total_pairs * 2 * inter, out_dt, s);
        if (!diffOk("decode Stage1", g_size, m_dec, out_dt, d1, 1e-4)) return false;

        const act_rot = try hint8_moe_fused.swigluRotHint8(y1_ref, .float32, s);
        defer _ = mlx.mlx_array_free(act_rot);
        const y2_got = try moeGemvHint4lStage2WeightedSum(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_got);
        const y2_ref = try hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, weights.q_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), out_dt, s);
        defer _ = mlx.mlx_array_free(y2_ref);
        const d2 = try checkMaxDiff(y2_got, y2_ref, m_dec * k_dim, out_dt, s);
        if (!diffOk("decode Stage2 wsum", g_size, m_dec, out_dt, d2, 1e-4)) return false;

        if (m_dec >= 4) {
            var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(total_pairs), @intCast(n_exp), s);
            defer grp.deinit();
            const yg1 = try moeGroupedGemvHint4lB256(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, &grp, null, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, g_size, out_dt, s);
            defer _ = mlx.mlx_array_free(yg1);
            const dg1 = try checkMaxDiff(yg1, y1_ref, total_pairs * 2 * inter, out_dt, s);
            if (!diffOk("grouped decode Stage1", g_size, m_dec, out_dt, dg1, 1e-4)) return false;

            const yg2p = try moeGroupedGemvHint4lB256(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, &grp, scores_arr, @intCast(total_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, g_size, out_dt, s);
            defer _ = mlx.mlx_array_free(yg2p);
            const yg2 = try hint8_moe_fused.moeSumTopK(yg2p, @intCast(m_dec), @intCast(k_dim), @intCast(topk), out_dt, s);
            defer _ = mlx.mlx_array_free(yg2);
            const dg2 = try checkMaxDiff(yg2, y2_ref, m_dec * k_dim, out_dt, s);
            if (!diffOk("grouped decode Stage2", g_size, m_dec, out_dt, dg2, 1e-4)) return false;
        }
    }

    // 3. Prefill coop GEMM + Stage2 Scatter parity
    {
        const total_pairs = m_pre * topk;
        const x_buf = try alloc.alloc(f32, m_pre * k_dim);
        defer alloc.free(x_buf);
        fillNormal(x_buf, seed + 51, true);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_pre, topk, n_exp, seed + 67);

        var bt = try buildSortedTiles(inds_buf, topk, n_exp);
        defer bt.deinit();

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_pre), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

        const fmt_k = bf64.Format.hint8(k_dim).?;
        var xq_in = try root.quantizeI8(x_bf16, fmt_k, .x, s);
        defer xq_in.deinit();
        const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_pre), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores_arr);

        const y1_got = try coopGemmHint4lB256(xq_in.q, weights.w_gu, weights.ms_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(2 * inter), @intCast(k_dim), true, g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_got);
        const y1_ref = try hint8_moe.coopGemmB256(xq_in.q, weights.q_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(2 * inter), @intCast(k_dim), true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_ref);
        const d1 = try checkMaxDiff(y1_got, y1_ref, total_pairs * 2 * inter, out_dt, s);
        if (!diffOk("prefill coop Stage1", g_size, m_pre, out_dt, d1, 1e-5)) return false;

        const fmt_i = bf64.Format.hint8(inter).?;
        var q_act = try hint8_moe_fused.swigluQuantHint8(y1_ref, fmt_i, s);
        defer q_act.deinit();

        const y2_got = try coopGemmHint4lStage2ScatterB256(q_act.q, weights.w_dn, weights.ms_dn, q_act.s, weights.ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_pre), @intCast(topk), g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_got);
        const y2_ref = try hint8_moe_fused.coopGemmStage2ScatterB256(q_act.q, weights.q_dn, q_act.s, weights.ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_pre), @intCast(topk), out_dt, s);
        defer _ = mlx.mlx_array_free(y2_ref);
        const d2 = try checkMaxDiff(y2_got, y2_ref, m_pre * k_dim, out_dt, s);
        if (!diffOk("prefill Stage2 scatter", g_size, m_pre, out_dt, d2, 2e-4)) return false;

        if (out_dt == .bfloat16) {
            var qa4_fus = try coopGemmHint4lStage1SwigluQuantB256(xq_in.q, weights.w_gu, weights.ms_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, g_size, s);
            defer qa4_fus.deinit();
            var qa8_ref = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq_in.q, weights.q_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
            defer qa8_ref.deinit();
            const ds = try checkMaxDiff(qa4_fus.s, qa8_ref.s, (inter / 256) * total_pairs, .float32, s);
            var fq_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fq_f);
            var rq_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rq_f);
            try mlx.check(mlx.mlx_astype(&fq_f, qa4_fus.q, .float32, s));
            try mlx.check(mlx.mlx_astype(&rq_f, qa8_ref.q, .float32, s));
            const dq = try checkMaxDiff(fq_f, rq_f, total_pairs * inter, .float32, s);
            if (dq.max_abs > 1.0 or ds.max_abs > 1e-4) {
                std.debug.print("hint4_moe Stage1SwigluQuant parity G={d} M={d}: max_q_diff={e:.3} max_s_diff={e:.3} -> FAIL\n", .{ g_size, m_pre, dq.max_abs, ds.max_abs });
                return false;
            }
        }

        if (n_lut == 256 or n_lut == 16) {
            var pt = try routePairTilesHint4l(bt.tiles, bt.tcount, bt.max_tiles, s);
            defer pt.deinit();

            const y2_pm = try coopGemmHint4lStage2ScatterPairM(q_act.q, weights.w_dn, weights.ms_dn, q_act.s, weights.ws_dn, pt.ptiles, pt.pcount, bt.order, scores_arr, @intCast(total_pairs), pt.max_ptiles, @intCast(k_dim), @intCast(inter), @intCast(m_pre), @intCast(topk), g_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_pm);
            const d2p = try checkMaxDiff(y2_pm, y2_ref, m_pre * k_dim, out_dt, s);
            if (!diffOk("prefill Stage2 scatter PairM", g_size, m_pre, out_dt, d2p, 2e-4)) return false;

            if (out_dt == .bfloat16) {
                var qa4_pm = try coopGemmHint4lStage1SwigluQuantPairM(xq_in.q, weights.w_gu, weights.ms_gu, xq_in.s, weights.ws_gu, pt.ptiles, pt.pcount, bt.rmap, @intCast(total_pairs), pt.max_ptiles, @intCast(inter), @intCast(k_dim), true, g_size, s);
                defer qa4_pm.deinit();
                var qa8_ref2 = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq_in.q, weights.q_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
                defer qa8_ref2.deinit();
                const ds_pm = try checkMaxDiff(qa4_pm.s, qa8_ref2.s, (inter / 256) * total_pairs, .float32, s);
                var pq_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pq_f);
                var rq_f2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rq_f2);
                try mlx.check(mlx.mlx_astype(&pq_f, qa4_pm.q, .float32, s));
                try mlx.check(mlx.mlx_astype(&rq_f2, qa8_ref2.q, .float32, s));
                const dq_pm = try checkMaxDiff(pq_f, rq_f2, total_pairs * inter, .float32, s);
                if (dq_pm.max_abs > 1.0 or ds_pm.max_abs > 1e-4) {
                    std.debug.print("hint4_moe Stage1SwigluQuantPairM parity G={d} M={d}: max_q_diff={e:.3} max_s_diff={e:.3} -> FAIL\n", .{ g_size, m_pre, dq_pm.max_abs, ds_pm.max_abs });
                    return false;
                }
            }
        }
    }

    return true;
}

fn sliceRowsContig(src: mlx.mlx_array, start_row: usize, end_row: usize, cols: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sl);
    try mlx.check(mlx.mlx_slice(
        &sl,
        src,
        &[_]c_int{ @intCast(start_row), 0 },
        2,
        &[_]c_int{ @intCast(end_row), @intCast(cols) },
        2,
        &[_]c_int{ 1, 1 },
        2,
        s,
    ));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, sl, false, s));
    return out;
}

fn checkSharedDecodeCase(
    g_size: u32,
    n_lut: u32,
    m_dec: usize,
    n_exp: usize,
    k_dim: usize,
    inter: usize,
    topk: usize,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    var weights = try makeHint4MoeWeights(n_exp, k_dim, inter, g_size, n_lut, seed);
    defer weights.deinit();

    const total_pairs = m_dec * topk;
    const x_buf = try alloc.alloc(f32, m_dec * k_dim);
    defer alloc.free(x_buf);
    fillNormal(x_buf, seed + 19, false);
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_dec, topk, n_exp, seed + 31);

    var prng = std.Random.DefaultPrng.init(seed + 43);
    const rng = prng.random();
    const w_sgu_buf = try alloc.alloc(i8, (2 * inter) * k_dim);
    defer alloc.free(w_sgu_buf);
    for (w_sgu_buf) |*p| p.* = @intCast(@as(i32, rng.intRangeAtMost(i8, -120, 120)));
    const ws_sgu_buf = try alloc.alloc(f32, (k_dim / 256) * (2 * inter));
    defer alloc.free(ws_sgu_buf);
    for (ws_sgu_buf) |*p| p.* = 0.002 + 0.004 * rng.float(f32);

    const w_sdn_buf = try alloc.alloc(i8, k_dim * inter);
    defer alloc.free(w_sdn_buf);
    for (w_sdn_buf) |*p| p.* = @intCast(@as(i32, rng.intRangeAtMost(i8, -120, 120)));
    const ws_sdn_buf = try alloc.alloc(f32, (inter / 256) * k_dim);
    defer alloc.free(ws_sdn_buf);
    for (ws_sdn_buf) |*p| p.* = 0.002 + 0.004 * rng.float(f32);

    const gate_buf = try alloc.alloc(f32, m_dec);
    defer alloc.free(gate_buf);
    for (gate_buf) |*p| p.* = -1.5 + 3.0 * rng.float(f32);

    const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    const w_sgu_arr = mlx.mlx_array_new_data(w_sgu_buf.ptr, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sgu_arr);
    const ws_sgu_arr = mlx.mlx_array_new_data(ws_sgu_buf.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(2 * inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sgu_arr);
    const w_sdn_arr = mlx.mlx_array_new_data(w_sdn_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sdn_arr);
    const ws_sdn_arr = mlx.mlx_array_new_data(ws_sdn_buf.ptr, &[_]c_int{ @intCast(inter / 256), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sdn_arr);
    const gate_arr = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_dec), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(gate_arr);

    const y1_all = try moeGemvHint4lB256WithShared(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), g_size, out_dt, s);
    defer _ = mlx.mlx_array_free(y1_all);

    const y1_routed_got = try sliceRowsContig(y1_all, 0, total_pairs, 2 * inter, s);
    defer _ = mlx.mlx_array_free(y1_routed_got);
    const y1_routed_ref = try hint8_moe.moeGemvB256(x_rot, weights.q_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, out_dt, s);
    defer _ = mlx.mlx_array_free(y1_routed_ref);
    const d1r = try checkMaxDiff(y1_routed_got, y1_routed_ref, total_pairs * 2 * inter, out_dt, s);
    if (!diffOk("decode Stage1+shared routed", g_size, m_dec, out_dt, d1r, 1e-4)) return false;

    const y1_shared_got = try sliceRowsContig(y1_all, total_pairs, total_pairs + m_dec, 2 * inter, s);
    defer _ = mlx.mlx_array_free(y1_shared_got);
    const y1_shared_ref = try hint8_gemv.gemvHint8PreRotated(x_rot, w_sgu_arr, ws_sgu_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y1_shared_ref);
    const d1s = try checkMaxDiff(y1_shared_got, y1_shared_ref, m_dec * 2 * inter, out_dt, s);
    if (!diffOk("decode Stage1+shared shared", g_size, m_dec, out_dt, d1s, 1e-4)) return false;

    const act_rot_all = try hint8_moe_fused.swigluRotHint8(y1_all, .float32, s);
    defer _ = mlx.mlx_array_free(act_rot_all);
    const y2_got = try moeGemvHint4lStage2WeightedSumInlineShared(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), g_size, out_dt, s);
    defer _ = mlx.mlx_array_free(y2_got);

    const act_rot_routed = try sliceRowsContig(act_rot_all, 0, total_pairs, inter, s);
    defer _ = mlx.mlx_array_free(act_rot_routed);
    const act_rot_shared = try sliceRowsContig(act_rot_all, total_pairs, total_pairs + m_dec, inter, s);
    defer _ = mlx.mlx_array_free(act_rot_shared);

    const sh_dn_ref = try hint8_gemv.gemvHint8PreRotated(act_rot_shared, w_sdn_arr, ws_sdn_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(sh_dn_ref);
    const y2_ref = try moeGemvHint4lStage2WeightedSumShared(act_rot_routed, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, sh_dn_ref, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), g_size, out_dt, s);
    defer _ = mlx.mlx_array_free(y2_ref);

    const d2 = try checkMaxDiff(y2_got, y2_ref, m_dec * k_dim, out_dt, s);
    if (!diffOk("decode Stage2 inline shared", g_size, m_dec, out_dt, d2, 1e-4)) return false;

    return true;
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

fn sliceExpert3D(src: mlx.mlx_array, e_idx: usize, d1: usize, d2: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sl);
    try mlx.check(mlx.mlx_slice(
        &sl,
        src,
        &[_]c_int{ @intCast(e_idx), 0, 0 },
        3,
        &[_]c_int{ @intCast(e_idx + 1), @intCast(d1), @intCast(d2) },
        3,
        &[_]c_int{ 1, 1, 1 },
        3,
        s,
    ));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, sl, false, s));
    return out;
}

fn checkNlut16SwigluRotAndSingleExpert(s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 12;
    const k_dim: usize = 512;
    const inter: usize = 512;
    const topk: usize = 8;
    const e_pick: usize = 5;

    var weights = try makeHint4MoeWeights(n_exp, k_dim, inter, 16, 16, 0x6A01);
    defer weights.deinit();

    const w_gu_1 = try sliceExpert3D(weights.w_gu, e_pick, 2 * inter, k_dim / 2, s);
    defer _ = mlx.mlx_array_free(w_gu_1);
    const ms_gu_1 = try sliceExpert3D(weights.ms_gu, e_pick, 2 * inter, k_dim / 256, s);
    defer _ = mlx.mlx_array_free(ms_gu_1);
    const ws_gu_1 = try sliceExpert3D(weights.ws_gu, e_pick, 2 * inter, k_dim / 256, s);
    defer _ = mlx.mlx_array_free(ws_gu_1);

    const w_dn_1 = try sliceExpert3D(weights.w_dn, e_pick, k_dim, inter / 2, s);
    defer _ = mlx.mlx_array_free(w_dn_1);
    const ms_dn_1 = try sliceExpert3D(weights.ms_dn, e_pick, k_dim, inter / 256, s);
    defer _ = mlx.mlx_array_free(ms_dn_1);
    const ws_dn_1 = try sliceExpert3D(weights.ws_dn, e_pick, k_dim, inter / 256, s);
    defer _ = mlx.mlx_array_free(ws_dn_1);

    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
        for ([_]usize{ 1, 4, 8, 32 }) |m_dec| {
            const total_pairs = m_dec * topk;
            const x_buf = try alloc.alloc(f32, m_dec * k_dim);
            defer alloc.free(x_buf);
            fillNormal(x_buf, 0x6B00 + m_dec * 13 + @as(usize, @intCast(@backingInt(out_dt))), out_dt == .bfloat16);

            const inds_buf = try alloc.alloc(u32, total_pairs);
            defer alloc.free(inds_buf);
            const scores_buf = try alloc.alloc(f32, total_pairs);
            defer alloc.free(scores_buf);
            fillRouting(inds_buf, scores_buf, m_dec, topk, n_exp, 0x6C00 + m_dec * 17);

            const sh_buf = try alloc.alloc(f32, m_dec * k_dim);
            defer alloc.free(sh_buf);
            fillNormal(sh_buf, 0x6D00 + m_dec * 19, out_dt == .bfloat16);
            var prng = std.Random.DefaultPrng.init(0x6E00 + m_dec);
            const rng = prng.random();
            const gate_buf = try alloc.alloc(f32, m_dec);
            defer alloc.free(gate_buf);
            for (gate_buf) |*gp| gp.* = -1.5 + 3.0 * rng.float(f32);

            const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x_arr);
            const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, out_dt, s);
            defer _ = mlx.mlx_array_free(x_rot);
            const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(inds_arr);
            const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
            defer _ = mlx.mlx_array_free(scores_arr);

            const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(sh_f32);
            var shared_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(shared_arr);
            try mlx.check(mlx.mlx_astype(&shared_arr, sh_f32, out_dt, s));

            const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_dec), 1 }, 2, .float32);
            defer _ = mlx.mlx_array_free(gate_f32);
            var gate_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_arr);
            try mlx.check(mlx.mlx_astype(&gate_arr, gate_f32, out_dt, s));

            // 1. N_LUT=16 Stage-1 + inline SwiGLU+H256+Stage-2 (Shared & non-Shared) vs unfused reference
            const y1 = try moeGemvHint4lB256(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const act_rot = try hint8_moe_fused.swigluRotHint8(y1, out_dt, s);
            defer _ = mlx.mlx_array_free(act_rot);

            const y2_sw_got = try moeGemvHint4lStage2SwigluRotWsum(y1, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sw_got);
            const y2_sw_ref = try moeGemvHint4lStage2WeightedSum(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sw_ref);
            const d_sw = try checkMaxDiff(y2_sw_got, y2_sw_ref, m_dec * k_dim, out_dt, s);
            if (!diffOk("N_LUT=16 Stage2 SwigluRot", 16, m_dec, out_dt, d_sw, 1e-4)) return false;

            const y2_sh_got = try moeGemvHint4lStage2SwigluRotWsumShared(y1, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sh_got);
            const y2_sh_ref = try moeGemvHint4lStage2WeightedSumShared(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sh_ref);
            const d_sh = try checkMaxDiff(y2_sh_got, y2_sh_ref, m_dec * k_dim, out_dt, s);
            if (!diffOk("N_LUT=16 Stage2 SwigluRotShared", 16, m_dec, out_dt, d_sh, 1e-4)) return false;

            // 2. 1-expert view [1, ...] exact parity against full-bank [E, ...]
            const inds_full_buf = try alloc.alloc(u32, total_pairs);
            defer alloc.free(inds_full_buf);
            @memset(inds_full_buf, @intCast(e_pick));
            const inds_one_buf = try alloc.alloc(u32, total_pairs);
            defer alloc.free(inds_one_buf);
            @memset(inds_one_buf, 0);

            const inds_full = mlx.mlx_array_new_data(inds_full_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(inds_full);
            const inds_one = mlx.mlx_array_new_data(inds_one_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(inds_one);

            const y1_full = try moeGemvHint4lB256(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_full, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_full);
            const y1_one = try moeGemvHint4lB256(x_rot, w_gu_1, ms_gu_1, ws_gu_1, inds_one, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_one);
            const d_1e_s1 = try checkMaxDiff(y1_one, y1_full, total_pairs * 2 * inter, out_dt, s);
            if (d_1e_s1.max_abs != 0.0) {
                std.debug.print("hint4_moe 1-expert Stage1 M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_1e_s1.max_abs });
                return false;
            }

            const y2_full = try moeGemvHint4lStage2SwigluRotWsumShared(y1_full, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_full, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_full);
            const y2_one = try moeGemvHint4lStage2SwigluRotWsumShared(y1_one, w_dn_1, ms_dn_1, ws_dn_1, inds_one, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_one);
            const d_1e_s2 = try checkMaxDiff(y2_one, y2_full, m_dec * k_dim, out_dt, s);
            if (d_1e_s2.max_abs != 0.0) {
                std.debug.print("hint4_moe 1-expert Stage2 SwigluRotShared M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_1e_s2.max_abs });
                return false;
            }
        }
    }
    return true;
}

fn fastDiffOk(tag: []const u8, fm: u8, k_dim: usize, m_rows: usize, out_dt: mlx.mlx_dtype, max_abs: f64) bool {
    const lim: f64 = if (out_dt == .float32) 1e-3 else 1e-2;
    if (max_abs >= lim) {
        std.debug.print("hint4_moe fast={d} {s} K={d} M={d} out={d}: max_abs={e:.3} lim={e:.1} -> FAIL\n", .{
            fm, tag, k_dim, m_rows, @backingInt(out_dt), max_abs, lim,
        });
        return false;
    }
    return true;
}

fn checkNlut16FastDecodeParity(s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 12;
    const inter: usize = 512;
    const topk: usize = 8;
    const e_pick: usize = 5;

    for ([_]usize{ 512, 2048 }) |k_dim| {
        var weights = try makeHint4MoeWeights(n_exp, k_dim, inter, 16, 16, 0x7A01 + k_dim);
        defer weights.deinit();

        const w_gu_1 = try sliceExpert3D(weights.w_gu, e_pick, 2 * inter, k_dim / 2, s);
        defer _ = mlx.mlx_array_free(w_gu_1);
        const ms_gu_1 = try sliceExpert3D(weights.ms_gu, e_pick, 2 * inter, k_dim / 256, s);
        defer _ = mlx.mlx_array_free(ms_gu_1);
        const ws_gu_1 = try sliceExpert3D(weights.ws_gu, e_pick, 2 * inter, k_dim / 256, s);
        defer _ = mlx.mlx_array_free(ws_gu_1);

        const w_dn_1 = try sliceExpert3D(weights.w_dn, e_pick, k_dim, inter / 2, s);
        defer _ = mlx.mlx_array_free(w_dn_1);
        const ms_dn_1 = try sliceExpert3D(weights.ms_dn, e_pick, k_dim, inter / 256, s);
        defer _ = mlx.mlx_array_free(ms_dn_1);
        const ws_dn_1 = try sliceExpert3D(weights.ws_dn, e_pick, k_dim, inter / 256, s);
        defer _ = mlx.mlx_array_free(ws_dn_1);

        var sh_prng = std.Random.DefaultPrng.init(0x7F01 + k_dim);
        const sh_rng = sh_prng.random();
        const w_sgu_buf = try alloc.alloc(i8, (2 * inter) * k_dim);
        defer alloc.free(w_sgu_buf);
        for (w_sgu_buf) |*bp| bp.* = sh_rng.intRangeAtMost(i8, -120, 120);
        const ws_sgu_buf = try alloc.alloc(f32, (k_dim / 256) * (2 * inter));
        defer alloc.free(ws_sgu_buf);
        for (ws_sgu_buf) |*sp| sp.* = 0.001 + 0.002 * sh_rng.float(f32);
        const w_sdn_buf = try alloc.alloc(i8, k_dim * inter);
        defer alloc.free(w_sdn_buf);
        for (w_sdn_buf) |*bp| bp.* = sh_rng.intRangeAtMost(i8, -120, 120);
        const ws_sdn_buf = try alloc.alloc(f32, (inter / 256) * k_dim);
        defer alloc.free(ws_sdn_buf);
        for (ws_sdn_buf) |*sp| sp.* = 0.001 + 0.002 * sh_rng.float(f32);

        const w_sgu_arr = mlx.mlx_array_new_data(w_sgu_buf.ptr, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, .int8);
        defer _ = mlx.mlx_array_free(w_sgu_arr);
        const ws_sgu_arr = mlx.mlx_array_new_data(ws_sgu_buf.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(2 * inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_sgu_arr);
        const w_sdn_arr = mlx.mlx_array_new_data(w_sdn_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, .int8);
        defer _ = mlx.mlx_array_free(w_sdn_arr);
        const ws_sdn_arr = mlx.mlx_array_new_data(ws_sdn_buf.ptr, &[_]c_int{ @intCast(inter / 256), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_sdn_arr);

        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            for ([_]usize{ 1, 4, 6, 8, 32 }) |m_dec| {
                const total_pairs = m_dec * topk;
                const x_buf = try alloc.alloc(f32, m_dec * k_dim);
                defer alloc.free(x_buf);
                fillNormal(x_buf, 0x7B00 + k_dim + m_dec * 13 + @as(usize, @intCast(@backingInt(out_dt))), out_dt == .bfloat16);
                for (x_buf) |*xp| xp.* *= 0.05;

                const inds_buf = try alloc.alloc(u32, total_pairs);
                defer alloc.free(inds_buf);
                const scores_buf = try alloc.alloc(f32, total_pairs);
                defer alloc.free(scores_buf);
                fillRouting(inds_buf, scores_buf, m_dec, topk, n_exp, 0x7C00 + k_dim + m_dec * 17);

                const sh_buf = try alloc.alloc(f32, m_dec * k_dim);
                defer alloc.free(sh_buf);
                fillNormal(sh_buf, 0x7D00 + k_dim + m_dec * 19, out_dt == .bfloat16);
                for (sh_buf) |*sp| sp.* *= 0.05;
                var prng = std.Random.DefaultPrng.init(0x7E00 + k_dim + m_dec);
                const rng = prng.random();
                const gate_buf = try alloc.alloc(f32, m_dec);
                defer alloc.free(gate_buf);
                for (gate_buf) |*gp| gp.* = -1.5 + 3.0 * rng.float(f32);

                const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
                defer _ = mlx.mlx_array_free(x_arr);
                const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, out_dt, s);
                defer _ = mlx.mlx_array_free(x_rot);
                const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
                defer _ = mlx.mlx_array_free(inds_arr);
                const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
                defer _ = mlx.mlx_array_free(scores_arr);

                const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
                defer _ = mlx.mlx_array_free(sh_f32);
                var shared_arr = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(shared_arr);
                try mlx.check(mlx.mlx_astype(&shared_arr, sh_f32, out_dt, s));

                const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_dec), 1 }, 2, .float32);
                defer _ = mlx.mlx_array_free(gate_f32);
                var gate_arr = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gate_arr);
                try mlx.check(mlx.mlx_astype(&gate_arr, gate_f32, out_dt, s));

                // Reference (fast_mode = 0)
                const y1_ref = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, 0, s);
                defer _ = mlx.mlx_array_free(y1_ref);
                const act_rot = try hint8_moe_fused.swigluRotHint8(y1_ref, out_dt, s);
                defer _ = mlx.mlx_array_free(act_rot);

                const y2_r0_ref = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, 0, s);
                defer _ = mlx.mlx_array_free(y2_r0_ref);
                const y2_r0_sh_ref = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, 0, s);
                defer _ = mlx.mlx_array_free(y2_r0_sh_ref);
                const y2_r2_ref = try launchHint4lStage2WsumMode(y1_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, 0, s);
                defer _ = mlx.mlx_array_free(y2_r2_ref);
                const y2_r2_sh_ref = try launchHint4lStage2WsumMode(y1_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, 0, s);
                defer _ = mlx.mlx_array_free(y2_r2_sh_ref);

                const y1_wsh_ref = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, 0, s);
                defer _ = mlx.mlx_array_free(y1_wsh_ref);
                const act_rot_all = try hint8_moe_fused.swigluRotHint8(y1_wsh_ref, out_dt, s);
                defer _ = mlx.mlx_array_free(act_rot_all);
                const y2_insh_ref = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, s);
                defer _ = mlx.mlx_array_free(y2_insh_ref);

                const y2_swis_ref = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, s);
                defer _ = mlx.mlx_array_free(y2_swis_ref);
                const d_s2is_ref = try checkMaxDiff(y2_swis_ref, y2_insh_ref, m_dec * k_dim, out_dt, s);
                if (!fastDiffOk("S2-swrot-inline-shared", 0, k_dim, m_dec, out_dt, d_s2is_ref.max_abs)) return false;

                // 1-expert routing buffers
                const inds_full_buf = try alloc.alloc(u32, total_pairs);
                defer alloc.free(inds_full_buf);
                @memset(inds_full_buf, @intCast(e_pick));
                const inds_one_buf = try alloc.alloc(u32, total_pairs);
                defer alloc.free(inds_one_buf);
                @memset(inds_one_buf, 0);
                const inds_full = mlx.mlx_array_new_data(inds_full_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
                defer _ = mlx.mlx_array_free(inds_full);
                const inds_one = mlx.mlx_array_new_data(inds_one_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
                defer _ = mlx.mlx_array_free(inds_one);

                for ([_]u8{ 1, 2, 3, 4 }) |fm| {
                    // Verify TNX_H4L_S1_FAST=3 and TNX_H4L_S2_FAST=3 auto-scoping
                    if (fm == 3) {
                        const expected_s1_3: u8 = if (m_dec <= 2) 1 else 2;
                        const y1_s1_auto = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, 3, s);
                        defer _ = mlx.mlx_array_free(y1_s1_auto);
                        const y1_s1_exp = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, expected_s1_3, s);
                        defer _ = mlx.mlx_array_free(y1_s1_exp);
                        const d_s1_auto = try checkMaxDiff(y1_s1_auto, y1_s1_exp, total_pairs * 2 * inter, out_dt, s);
                        const d_s1_ref = try checkMaxDiff(y1_s1_auto, y1_ref, total_pairs * 2 * inter, out_dt, s);
                        if (d_s1_auto.max_abs != 0.0 or !fastDiffOk("S1-auto3", 3, k_dim, m_dec, out_dt, d_s1_ref.max_abs)) {
                            std.debug.print("hint4_moe S1 fast=3 auto-scope M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_s1_auto.max_abs });
                            return false;
                        }

                        const y1_wsh_auto = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, 3, s);
                        defer _ = mlx.mlx_array_free(y1_wsh_auto);
                        const y1_wsh_exp = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, expected_s1_3, s);
                        defer _ = mlx.mlx_array_free(y1_wsh_exp);
                        const d_s1w_auto = try checkMaxDiff(y1_wsh_auto, y1_wsh_exp, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                        const d_s1w_ref = try checkMaxDiff(y1_wsh_auto, y1_wsh_ref, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                        if (d_s1w_auto.max_abs != 0.0 or !fastDiffOk("S1-with-shared-auto3", 3, k_dim, m_dec, out_dt, d_s1w_ref.max_abs)) {
                            std.debug.print("hint4_moe S1-with-shared fast=3 auto-scope M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_s1w_auto.max_abs });
                            return false;
                        }

                        const expected_sh2_r2: u8 = if (m_dec >= 5) 2 else 1;
                        if (resolveH4lS2FastMode(3, @intCast(m_dec), true, 2) != expected_sh2_r2) return false;
                        const expected_sh2_r0: u8 = if (m_dec >= 5) 2 else 1;
                        if (resolveH4lS2FastMode(3, @intCast(m_dec), true, 0) != expected_sh2_r0) return false;
                        const expected_ns_r0: u8 = if (m_dec >= 2) 2 else 1;
                        if (resolveH4lS2FastMode(3, @intCast(m_dec), false, 0) != expected_ns_r0) return false;
                        const y2_auto = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 3, s);
                        defer _ = mlx.mlx_array_free(y2_auto);
                        const y2_exp = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, expected_sh2_r2, s);
                        defer _ = mlx.mlx_array_free(y2_exp);
                        const d_auto = try checkMaxDiff(y2_auto, y2_exp, m_dec * k_dim, out_dt, s);
                        if (d_auto.max_abs != 0.0) {
                            std.debug.print("hint4_moe fast=3 auto-scope S2-swrot-inline-shared M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_auto.max_abs });
                            return false;
                        }
                        continue;
                    }
                    // Verify TNX_H4L_S1_FAST=4/5 and TNX_H4L_S2_FAST=4/5 auto-scoping per (with_shared2, M)
                    if (fm == 4) {
                        const expected_sh1_4: u8 = if (m_dec <= 5) 1 else 0;
                        const y1_sh4 = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, 4, s);
                        defer _ = mlx.mlx_array_free(y1_sh4);
                        const y1_sh4_exp = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, expected_sh1_4, s);
                        defer _ = mlx.mlx_array_free(y1_sh4_exp);
                        const d_sh4 = try checkMaxDiff(y1_sh4, y1_sh4_exp, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                        if (d_sh4.max_abs != 0.0) {
                            std.debug.print("hint4_moe S1-with-shared fast=4 M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_sh4.max_abs });
                            return false;
                        }

                        // S1_FAST=5 and S2_FAST=5 (sgs=8 for M>=6, exact 0-diff vs f1 for M<=5)
                        const y1_5 = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, 5, s);
                        defer _ = mlx.mlx_array_free(y1_5);
                        const d_s1_5 = try checkMaxDiff(y1_5, y1_ref, total_pairs * 2 * inter, out_dt, s);
                        if (!fastDiffOk("S1-5", 5, k_dim, m_dec, out_dt, d_s1_5.max_abs)) return false;

                        const y1_sh5 = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, 5, s);
                        defer _ = mlx.mlx_array_free(y1_sh5);
                        const d_sh5 = try checkMaxDiff(y1_sh5, y1_wsh_ref, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                        if (!fastDiffOk("S1-with-shared-5", 5, k_dim, m_dec, out_dt, d_sh5.max_abs)) return false;

                        const y2_r0_5 = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, 5, s);
                        defer _ = mlx.mlx_array_free(y2_r0_5);
                        const d_r0_5 = try checkMaxDiff(y2_r0_5, y2_r0_sh_ref, m_dec * k_dim, out_dt, s);
                        if (!fastDiffOk("S2-rot0-sh-5", 5, k_dim, m_dec, out_dt, d_r0_5.max_abs)) return false;

                        const y2_is5 = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 5, s);
                        defer _ = mlx.mlx_array_free(y2_is5);
                        const d_is5 = try checkMaxDiff(y2_is5, y2_insh_ref, m_dec * k_dim, out_dt, s);
                        if (!fastDiffOk("S2-inline-shared-5", 5, k_dim, m_dec, out_dt, d_is5.max_abs)) return false;

                        const y2_is6 = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 6, s);
                        defer _ = mlx.mlx_array_free(y2_is6);
                        const d_is6 = try checkMaxDiff(y2_is6, y2_insh_ref, m_dec * k_dim, out_dt, s);
                        if (!fastDiffOk("S2-inline-shared-6", 6, k_dim, m_dec, out_dt, d_is6.max_abs)) return false;

                        const y2_ns6 = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, 6, s);
                        defer _ = mlx.mlx_array_free(y2_ns6);
                        const d_ns6 = try checkMaxDiff(y2_ns6, y2_r0_ref, m_dec * k_dim, out_dt, s);
                        if (!fastDiffOk("S2-rot0-6", 6, k_dim, m_dec, out_dt, d_ns6.max_abs)) return false;

                        const expected_sh2_6_r0: u8 = if (m_dec <= 5) 0 else 1;
                        const expected_sh2_6_r2: u8 = if (m_dec <= 1) 0 else 2;
                        const expected_ns_6: u8 = if (m_dec <= 1) 0 else if (m_dec <= 5) 2 else 0;
                        if (resolveH4lS2FastMode(6, @intCast(m_dec), true, 0) != expected_sh2_6_r0) return false;
                        if (resolveH4lS2FastMode(6, @intCast(m_dec), true, 2) != expected_sh2_6_r2) return false;
                        if (resolveH4lS2FastMode(6, @intCast(m_dec), false, 0) != expected_ns_6) return false;
                        if (resolveH4lS2FastMode(6, @intCast(m_dec), false, 2) != expected_ns_6) return false;

                        const expected_sh2_4: u8 = if (m_dec <= 5) 1 else 0;
                        const expected_ns_4: u8 = if (m_dec <= 8) 1 else 0;
                        if (resolveH4lS2FastMode(4, @intCast(m_dec), true, 2) != expected_sh2_4) return false;
                        if (resolveH4lS2FastMode(4, @intCast(m_dec), true, 0) != expected_sh2_4) return false;
                        if (resolveH4lS2FastMode(4, @intCast(m_dec), false, 0) != expected_ns_4) return false;
                        if (resolveH4lS2FastMode(4, @intCast(m_dec), false, 2) != expected_ns_4) return false;

                        const y2_sw4_auto = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 4, s);
                        defer _ = mlx.mlx_array_free(y2_sw4_auto);
                        const y2_sw4_exp = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, expected_sh2_4, s);
                        defer _ = mlx.mlx_array_free(y2_sw4_exp);
                        const d_sw4 = try checkMaxDiff(y2_sw4_auto, y2_sw4_exp, m_dec * k_dim, out_dt, s);
                        const d_sw4_ref = try checkMaxDiff(y2_sw4_auto, y2_insh_ref, m_dec * k_dim, out_dt, s);
                        if (d_sw4.max_abs != 0.0 or !fastDiffOk("S2-swrot-inline-shared-auto4", 4, k_dim, m_dec, out_dt, d_sw4_ref.max_abs)) {
                            std.debug.print("hint4_moe fast=4 auto-scope S2-swrot-inline-shared M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_sw4.max_abs });
                            return false;
                        }

                        const y2_in4_auto = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 4, s);
                        defer _ = mlx.mlx_array_free(y2_in4_auto);
                        const y2_in4_exp = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, expected_sh2_4, s);
                        defer _ = mlx.mlx_array_free(y2_in4_exp);
                        const d_in4 = try checkMaxDiff(y2_in4_auto, y2_in4_exp, m_dec * k_dim, out_dt, s);
                        const d_in4_ref = try checkMaxDiff(y2_in4_auto, y2_insh_ref, m_dec * k_dim, out_dt, s);
                        if (d_in4.max_abs != 0.0 or !fastDiffOk("S2-inline-shared-auto4", 4, k_dim, m_dec, out_dt, d_in4_ref.max_abs)) {
                            std.debug.print("hint4_moe fast=4 auto-scope S2-inline-shared M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_in4.max_abs });
                            return false;
                        }

                        const y2_ns4_auto = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, 4, s);
                        defer _ = mlx.mlx_array_free(y2_ns4_auto);
                        const y2_ns4_exp = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, expected_ns_4, s);
                        defer _ = mlx.mlx_array_free(y2_ns4_exp);
                        const d_ns4 = try checkMaxDiff(y2_ns4_auto, y2_ns4_exp, m_dec * k_dim, out_dt, s);
                        const d_ns4_ref = try checkMaxDiff(y2_ns4_auto, y2_r0_ref, m_dec * k_dim, out_dt, s);
                        if (d_ns4.max_abs != 0.0 or !fastDiffOk("S2-rot0-auto4", 4, k_dim, m_dec, out_dt, d_ns4_ref.max_abs)) {
                            std.debug.print("hint4_moe fast=4 auto-scope S2-rot0 M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ m_dec, @backingInt(out_dt), d_ns4.max_abs });
                            return false;
                        }
                        continue;
                    }
                    // Stage-1 fast
                    const y1_got = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y1_got);
                    const d_s1 = try checkMaxDiff(y1_got, y1_ref, total_pairs * 2 * inter, out_dt, s);
                    if (!fastDiffOk("S1", fm, k_dim, m_dec, out_dt, d_s1.max_abs)) return false;

                    // Stage-2 INLINE_ACT_ROT=0 (no shared & shared)
                    const y2_r0_got = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r0_got);
                    const d_r0 = try checkMaxDiff(y2_r0_got, y2_r0_ref, m_dec * k_dim, out_dt, s);
                    if (!fastDiffOk("S2-rot0", fm, k_dim, m_dec, out_dt, d_r0.max_abs)) return false;

                    const y2_r0_sh_got = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r0_sh_got);
                    const d_r0_sh = try checkMaxDiff(y2_r0_sh_got, y2_r0_sh_ref, m_dec * k_dim, out_dt, s);
                    if (!fastDiffOk("S2-rot0-sh", fm, k_dim, m_dec, out_dt, d_r0_sh.max_abs)) return false;

                    // Stage-2 INLINE_ACT_ROT=2 (no shared & shared)
                    const y2_r2_got = try launchHint4lStage2WsumMode(y1_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, null, null, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r2_got);
                    const d_r2 = try checkMaxDiff(y2_r2_got, y2_r2_ref, m_dec * k_dim, out_dt, s);
                    if (!fastDiffOk("S2-rot2", fm, k_dim, m_dec, out_dt, d_r2.max_abs)) return false;

                    const y2_r2_sh_got = try launchHint4lStage2WsumMode(y1_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r2_sh_got);
                    const d_r2_sh = try checkMaxDiff(y2_r2_sh_got, y2_r2_sh_ref, m_dec * k_dim, out_dt, s);
                    if (!fastDiffOk("S2-rot2-sh", fm, k_dim, m_dec, out_dt, d_r2_sh.max_abs)) return false;

                    // Stage-1 WithShared fast & Stage-2 InlineShared fast (live Qwen4 megafuse path)
                    const y1_wsh_got = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y1_wsh_got);
                    const d_s1w = try checkMaxDiff(y1_wsh_got, y1_wsh_ref, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                    if (!fastDiffOk("S1-with-shared", fm, k_dim, m_dec, out_dt, d_s1w.max_abs)) return false;

                    const y2_insh_got = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y2_insh_got);
                    const d_s2i = try checkMaxDiff(y2_insh_got, y2_insh_ref, m_dec * k_dim, out_dt, s);
                    if (!fastDiffOk("S2-inline-shared", fm, k_dim, m_dec, out_dt, d_s2i.max_abs)) return false;

                    const y2_swis_got = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y2_swis_got);
                    const d_s2swis = try checkMaxDiff(y2_swis_got, y2_insh_ref, m_dec * k_dim, out_dt, s);
                    if (!fastDiffOk("S2-swrot-inline-shared", fm, k_dim, m_dec, out_dt, d_s2swis.max_abs)) return false;

                    // 1-expert [1, ...] view exact 0-ULP parity vs full-bank [E, ...]
                    const y1_f = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_full, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y1_f);
                    const y1_o = try moeGemvHint4lB256Mode(x_rot, w_gu_1, ms_gu_1, ws_gu_1, inds_one, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y1_o);
                    const d_1s1 = try checkMaxDiff(y1_o, y1_f, total_pairs * 2 * inter, out_dt, s);
                    if (d_1s1.max_abs != 0.0) {
                        std.debug.print("hint4_moe fast={d} 1-expert S1 K={d} M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ fm, k_dim, m_dec, @backingInt(out_dt), d_1s1.max_abs });
                        return false;
                    }

                    const y2_r0_f = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_full, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r0_f);
                    const y2_r0_o = try launchHint4lStage2WsumMode(act_rot, w_dn_1, ms_dn_1, ws_dn_1, inds_one, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r0_o);
                    const d_1r0 = try checkMaxDiff(y2_r0_o, y2_r0_f, m_dec * k_dim, out_dt, s);
                    if (d_1r0.max_abs != 0.0) {
                        std.debug.print("hint4_moe fast={d} 1-expert S2-rot0-sh K={d} M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ fm, k_dim, m_dec, @backingInt(out_dt), d_1r0.max_abs });
                        return false;
                    }

                    const y2_r2_f = try launchHint4lStage2WsumMode(y1_f, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_full, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r2_f);
                    const y2_r2_o = try launchHint4lStage2WsumMode(y1_o, w_dn_1, ms_dn_1, ws_dn_1, inds_one, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, fm, s);
                    defer _ = mlx.mlx_array_free(y2_r2_o);
                    const d_1r2 = try checkMaxDiff(y2_r2_o, y2_r2_f, m_dec * k_dim, out_dt, s);
                    if (d_1r2.max_abs != 0.0) {
                        std.debug.print("hint4_moe fast={d} 1-expert S2-rot2-sh K={d} M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ fm, k_dim, m_dec, @backingInt(out_dt), d_1r2.max_abs });
                        return false;
                    }

                    const y1_wf = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_full, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y1_wf);
                    const y1_wo = try moeGemvHint4lB256WithSharedMode(x_rot, w_gu_1, ms_gu_1, ws_gu_1, inds_one, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y1_wo);
                    const d_1sw = try checkMaxDiff(y1_wo, y1_wf, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                    if (d_1sw.max_abs != 0.0) {
                        std.debug.print("hint4_moe fast={d} 1-expert S1-with-shared K={d} M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ fm, k_dim, m_dec, @backingInt(out_dt), d_1sw.max_abs });
                        return false;
                    }

                    const y2_if = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_full, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y2_if);
                    const y2_io = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, w_dn_1, ms_dn_1, ws_dn_1, inds_one, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y2_io);
                    const d_1si = try checkMaxDiff(y2_io, y2_if, m_dec * k_dim, out_dt, s);
                    if (d_1si.max_abs != 0.0) {
                        std.debug.print("hint4_moe fast={d} 1-expert S2-inline-shared K={d} M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ fm, k_dim, m_dec, @backingInt(out_dt), d_1si.max_abs });
                        return false;
                    }

                    const y2_swif = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wf, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_full, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y2_swif);
                    const y2_swio = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wo, w_dn_1, ms_dn_1, ws_dn_1, inds_one, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                    defer _ = mlx.mlx_array_free(y2_swio);
                    const d_1swis = try checkMaxDiff(y2_swio, y2_swif, m_dec * k_dim, out_dt, s);
                    if (d_1swis.max_abs != 0.0) {
                        std.debug.print("hint4_moe fast={d} 1-expert S2-swrot-inline-shared K={d} M={d} out={d}: max_abs={e:.3} -> FAIL\n", .{ fm, k_dim, m_dec, @backingInt(out_dt), d_1swis.max_abs });
                        return false;
                    }

                    // Bit-for-bit repeat determinism check at Qwen4 decode geometry
                    if (k_dim == 2048 and m_dec == 1 and out_dt == .bfloat16) {
                        const y1_rep = try moeGemvHint4lB256Mode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, out_dt, fm, s);
                        defer _ = mlx.mlx_array_free(y1_rep);
                        const d_rep1 = try checkMaxDiff(y1_rep, y1_got, total_pairs * 2 * inter, out_dt, s);
                        const y2_rep0 = try launchHint4lStage2WsumMode(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 0, fm, s);
                        defer _ = mlx.mlx_array_free(y2_rep0);
                        const d_rep0 = try checkMaxDiff(y2_rep0, y2_r0_sh_got, m_dec * k_dim, out_dt, s);
                        const y2_rep2 = try launchHint4lStage2WsumMode(y1_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, shared_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, 2, fm, s);
                        defer _ = mlx.mlx_array_free(y2_rep2);
                        const d_rep2 = try checkMaxDiff(y2_rep2, y2_r2_sh_got, m_dec * k_dim, out_dt, s);
                        const y1_wsh_rep = try moeGemvHint4lB256WithSharedMode(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, out_dt, fm, s);
                        defer _ = mlx.mlx_array_free(y1_wsh_rep);
                        const d_repw = try checkMaxDiff(y1_wsh_rep, y1_wsh_got, (total_pairs + m_dec) * 2 * inter, out_dt, s);
                        const y2_insh_rep = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                        defer _ = mlx.mlx_array_free(y2_insh_rep);
                        const d_repi = try checkMaxDiff(y2_insh_rep, y2_insh_got, m_dec * k_dim, out_dt, s);
                        const y2_swis_rep = try moeGemvHint4lStage2SwigluRotInlineSharedMode(y1_wsh_ref, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, out_dt, fm, s);
                        defer _ = mlx.mlx_array_free(y2_swis_rep);
                        const d_repswis = try checkMaxDiff(y2_swis_rep, y2_swis_got, m_dec * k_dim, out_dt, s);
                        if (d_rep1.max_abs != 0.0 or d_rep0.max_abs != 0.0 or d_rep2.max_abs != 0.0 or d_repw.max_abs != 0.0 or d_repi.max_abs != 0.0 or d_repswis.max_abs != 0.0) {
                            std.debug.print("hint4_moe fast={d} repeat determinism FAILED: s1={e:.3} s2r0={e:.3} s2r2={e:.3} s1sh={e:.3} s2insh={e:.3} s2swis={e:.3}\n", .{ fm, d_rep1.max_abs, d_rep0.max_abs, d_rep2.max_abs, d_repw.max_abs, d_repi.max_abs, d_repswis.max_abs });
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

fn zeroCopyOneExpertView(src: mlx.mlx_array, d1: usize, d2: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var v = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(
        &v,
        src,
        &[_]c_int{ 0, 0, 0 },
        3,
        &[_]c_int{ 1, @intCast(d1), @intCast(d2) },
        3,
        &[_]c_int{ 1, 1, 1 },
        3,
        s,
    ));
    return v;
}

fn checkUnpackParityFullU8(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    w_buf: []const u8,
    ms_buf: []const u64,
    n_exp: usize,
    n: usize,
    k: usize,
    v1: bool,
    s: mlx.mlx_stream,
) !bool {
    const q_gpu = try unpackHint4lMoeToI8WithDepMode(w, ms, null, @intCast(n_exp), @intCast(n), @intCast(k), 16, v1, s);
    defer _ = mlx.mlx_array_free(q_gpu);
    var q_u8 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_u8);
    try mlx.check(mlx.mlx_astype(&q_u8, q_gpu, .uint8, s));
    try mlx.check(mlx.mlx_array_eval(q_u8));
    const ptr = mlx.mlx_array_data_uint8(q_u8) orelse return error.NoHostData;
    const nb = k / 256;
    const total_rows = n_exp * n;
    const mid_e = n_exp / 2;
    const last_e = if (n_exp > 0) n_exp - 1 else 0;
    var row_q: [2048]i8 = undefined;
    for (0..total_rows) |r| {
        const e = r / n;
        const is_boundary_exp = (e == 0 or e == 1 or e == mid_e or e == last_e);
        if (!is_boundary_exp and (r % 64) != 0) continue;
        const w_row = w_buf[r * (k / 2) .. (r + 1) * (k / 2)];
        for (0..nb) |b| {
            unpackHostRow(w_row, ms_buf[r * nb + b], 0, &[_]u8{}, 16, 16, b, row_q[0..k]);
        }
        const got_row = ptr[r * k .. (r + 1) * k];
        if (!std.mem.eql(u8, got_row, std.mem.sliceAsBytes(row_q[0..k]))) {
            for (0..k) |kk| {
                const got_i8: i8 = @bitCast(got_row[kk]);
                if (got_i8 != row_q[kk]) {
                    std.debug.print("h4l-unpack-bench 0-ULP mismatch row={d} k={d}: got={d} want={d}\n", .{ r, kk, got_i8, row_q[kk] });
                    return false;
                }
            }
        }
    }
    return true;
}

fn runNlut16DecodeBench(s: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;

    var prng = std.Random.DefaultPrng.init(0x517cc1b727220a99);
    const w_gu_buf = try alloc.alloc(u8, n_exp * (2 * inter) * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * (2 * inter) * (k_dim / 256));
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * (2 * inter) * (k_dim / 256));
    defer alloc.free(ws_gu_buf);
    @memset(ws_gu_buf, 0.01);

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * (inter / 256));
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * (inter / 256));
    defer alloc.free(ws_dn_buf);
    @memset(ws_dn_buf, 0.01);

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 256) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 256) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_sgu_b = try alloc.alloc(i8, (2 * inter) * k_dim);
    defer alloc.free(w_sgu_b);
    prng.fill(std.mem.sliceAsBytes(w_sgu_b));
    const ws_sgu_b = try alloc.alloc(f32, (k_dim / 256) * (2 * inter));
    defer alloc.free(ws_sgu_b);
    @memset(ws_sgu_b, 0.004);
    const w_sdn_b = try alloc.alloc(i8, k_dim * inter);
    defer alloc.free(w_sdn_b);
    prng.fill(std.mem.sliceAsBytes(w_sdn_b));
    const ws_sdn_b = try alloc.alloc(f32, (inter / 256) * k_dim);
    defer alloc.free(ws_sdn_b);
    @memset(ws_sdn_b, 0.004);

    const w_sgu_a = mlx.mlx_array_new_data(w_sgu_b.ptr, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sgu_a);
    const ws_sgu_a = mlx.mlx_array_new_data(ws_sgu_b.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(2 * inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sgu_a);
    const w_sdn_a = mlx.mlx_array_new_data(w_sdn_b.ptr, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sdn_a);
    const ws_sdn_a = mlx.mlx_array_new_data(ws_sdn_b.ptr, &[_]c_int{ @intCast(inter / 256), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sdn_a);

    const banks = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn, w_sgu_a, ws_sgu_a, w_sdn_a, ws_sdn_a };
    const ev_banks = mlx.mlx_vector_array_new_data(&banks, banks.len);
    try mlx.check(mlx.mlx_eval(ev_banks));
    _ = mlx.mlx_vector_array_free(ev_banks);

    const w_gu_v = try zeroCopyOneExpertView(w_gu, 2 * inter, k_dim / 2, s);
    defer _ = mlx.mlx_array_free(w_gu_v);
    const ms_gu_v = try zeroCopyOneExpertView(ms_gu, 2 * inter, k_dim / 256, s);
    defer _ = mlx.mlx_array_free(ms_gu_v);
    const ws_gu_v = try zeroCopyOneExpertView(ws_gu, 2 * inter, k_dim / 256, s);
    defer _ = mlx.mlx_array_free(ws_gu_v);
    const w_dn_v = try zeroCopyOneExpertView(w_dn, k_dim, inter / 2, s);
    defer _ = mlx.mlx_array_free(w_dn_v);
    const ms_dn_v = try zeroCopyOneExpertView(ms_dn, k_dim, inter / 256, s);
    defer _ = mlx.mlx_array_free(ms_dn_v);
    const ws_dn_v = try zeroCopyOneExpertView(ws_dn, k_dim, inter / 256, s);
    defer _ = mlx.mlx_array_free(ws_dn_v);
    const views = [_]mlx.mlx_array{ w_gu_v, ms_gu_v, ws_gu_v, w_dn_v, ms_dn_v, ws_dn_v };
    const ev_views = mlx.mlx_vector_array_new_data(&views, views.len);
    try mlx.check(mlx.mlx_eval(ev_views));
    _ = mlx.mlx_vector_array_free(ev_views);

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    // 0-ULP parity check + 40-layer Qwen4 cold unpack timing benchmark (GS=16, N_LUT=16) for both V0 and V1
    var gu_ms_v1: f64 = 0.0;
    var dn_ms_v0: f64 = 0.0;
    for ([_]bool{ false, true }) |use_v1| {
        if (!(try checkUnpackParityFullU8(w_gu, ms_gu, w_gu_buf, ms_gu_buf, n_exp, 2 * inter, k_dim, use_v1, s))) {
            return error.ParityTestFailed;
        }
        if (!(try checkUnpackParityFullU8(w_dn, ms_dn, w_dn_buf, ms_dn_buf, n_exp, k_dim, inter, use_v1, s))) {
            return error.ParityTestFailed;
        }
        const unpack_iters: usize = 5;
        {
            const q_w = try unpackHint4lMoeToI8WithDepMode(w_gu, ms_gu, null, @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim), 16, use_v1, s);
            try mlx.check(mlx.mlx_array_eval(q_w));
            _ = mlx.mlx_array_free(q_w);
            const q_wd = try unpackHint4lMoeToI8WithDepMode(w_dn, ms_dn, null, @intCast(n_exp), @intCast(k_dim), @intCast(inter), 16, use_v1, s);
            try mlx.check(mlx.mlx_array_eval(q_wd));
            _ = mlx.mlx_array_free(q_wd);
        }
        const t_ug0 = nowMs();
        for (0..unpack_iters) |_| {
            const q_g = try unpackHint4lMoeToI8WithDepMode(w_gu, ms_gu, null, @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim), 16, use_v1, s);
            try mlx.check(mlx.mlx_array_eval(q_g));
            _ = mlx.mlx_array_free(q_g);
        }
        const gu_ms = (nowMs() - t_ug0) / @as(f64, @floatFromInt(unpack_iters));

        const t_ud0 = nowMs();
        for (0..unpack_iters) |_| {
            const q_d = try unpackHint4lMoeToI8WithDepMode(w_dn, ms_dn, null, @intCast(n_exp), @intCast(k_dim), @intCast(inter), 16, use_v1, s);
            try mlx.check(mlx.mlx_array_eval(q_d));
            _ = mlx.mlx_array_free(q_d);
        }
        const dn_ms = (nowMs() - t_ud0) / @as(f64, @floatFromInt(unpack_iters));
        if (use_v1) {
            gu_ms_v1 = gu_ms;
        } else {
            dn_ms_v0 = dn_ms;
        }

        const gu_bytes: f64 = @floatFromInt(n_exp * (2 * inter) * (k_dim / 2) + n_exp * (2 * inter) * (k_dim / 256) * @sizeOf(u64) + n_exp * (2 * inter) * k_dim);
        const dn_bytes: f64 = @floatFromInt(n_exp * k_dim * (inter / 2) + n_exp * k_dim * (inter / 256) * @sizeOf(u64) + n_exp * k_dim * inter);
        const layer_ms = gu_ms + dn_ms;
        const tot40_ms = 40.0 * layer_ms;
        const tot40_bytes = 40.0 * (gu_bytes + dn_bytes);
        const tag: []const u8 = if (use_v1) "h4l-unpack-bench-v1" else "h4l-unpack-bench";
        std.debug.print(
            "[{s}] 0-ULP=ok (GS=16, N_LUT=16) | GU[256,1024,2048]={d:.3}ms({d:.0}GB/s) DN[256,2048,512]={d:.3}ms({d:.0}GB/s) | 40L={d:.2}ms ({d:.0}GB/s)\n",
            .{ tag, gu_ms, gu_bytes / (gu_ms * 1e6), dn_ms, dn_bytes / (dn_ms * 1e6), tot40_ms, tot40_bytes / (tot40_ms * 1e6) },
        );
    }
    {
        const gu_bytes: f64 = @floatFromInt(n_exp * (2 * inter) * (k_dim / 2) + n_exp * (2 * inter) * (k_dim / 256) * @sizeOf(u64) + n_exp * (2 * inter) * k_dim);
        const dn_bytes: f64 = @floatFromInt(n_exp * k_dim * (inter / 2) + n_exp * k_dim * (inter / 256) * @sizeOf(u64) + n_exp * k_dim * inter);
        const tot40_hyb = 40.0 * (gu_ms_v1 + dn_ms_v0);
        const tot40_bytes = 40.0 * (gu_bytes + dn_bytes);
        std.debug.print(
            "[h4l-unpack-bench-hybrid] 0-ULP=ok (GU=V1, DN=V0) | GU={d:.3}ms DN={d:.3}ms | 40L={d:.2}ms ({d:.0}GB/s)\n",
            .{ gu_ms_v1, dn_ms_v0, tot40_hyb, tot40_bytes / (tot40_hyb * 1e6) },
        );
    }

    // Bytes read per expert slice: S1 = 1024*(1024 + 8*8 + 8*4) = 1,146,880 B; S2 = 2048*(256 + 2*8 + 2*4) = 573,440 B.
    const s1_bytes_per_exp: f64 = 1_146_880.0;
    const s2_bytes_per_exp: f64 = 573_440.0;

    for ([_]usize{ 1, 4, 8 }) |m_dec| {
        const total_pairs = m_dec * topk;
        const n_sets: usize = n_exp / total_pairs; // 32 (M=1), 8 (M=4), 4 (M=8) -> full 256-expert DRAM sweep

        const x_buf = try alloc.alloc(f32, m_dec * k_dim);
        defer alloc.free(x_buf);
        fillNormal(x_buf, 0x8100 + m_dec, true);
        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, s));

        const act_buf = try alloc.alloc(f32, total_pairs * inter);
        defer alloc.free(act_buf);
        fillNormal(act_buf, 0x8200 + m_dec, true);
        const act_f32 = mlx.mlx_array_new_data(act_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(act_f32);
        var act_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_bf);
        try mlx.check(mlx.mlx_astype(&act_bf, act_f32, .bfloat16, s));

        const act_all_buf = try alloc.alloc(f32, (total_pairs + m_dec) * inter);
        defer alloc.free(act_all_buf);
        fillNormal(act_all_buf, 0x8250 + m_dec, true);
        const act_all_f32 = mlx.mlx_array_new_data(act_all_buf.ptr, &[_]c_int{ @intCast(total_pairs + m_dec), @intCast(inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(act_all_f32);
        var act_all_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_all_bf);
        try mlx.check(mlx.mlx_astype(&act_all_bf, act_all_f32, .bfloat16, s));

        const gu_buf = try alloc.alloc(f32, total_pairs * (2 * inter));
        defer alloc.free(gu_buf);
        fillNormal(gu_buf, 0x8300 + m_dec, true);
        const gu_f32 = mlx.mlx_array_new_data(gu_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(2 * inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(gu_f32);
        var gu_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gu_bf);
        try mlx.check(mlx.mlx_astype(&gu_bf, gu_f32, .bfloat16, s));

        const gu_all_buf = try alloc.alloc(f32, (total_pairs + m_dec) * (2 * inter));
        defer alloc.free(gu_all_buf);
        fillNormal(gu_all_buf, 0x8350 + m_dec, true);
        for (gu_all_buf) |*gp| gp.* *= 0.05;
        const gu_all_f32 = mlx.mlx_array_new_data(gu_all_buf.ptr, &[_]c_int{ @intCast(total_pairs + m_dec), @intCast(2 * inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(gu_all_f32);
        var gu_all_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gu_all_bf);
        try mlx.check(mlx.mlx_astype(&gu_all_bf, gu_all_f32, .bfloat16, s));

        const sh_buf = try alloc.alloc(f32, m_dec * k_dim);
        defer alloc.free(sh_buf);
        fillNormal(sh_buf, 0x8400 + m_dec, true);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, s));

        const gate_buf = try alloc.alloc(f32, m_dec);
        defer alloc.free(gate_buf);
        @memset(gate_buf, 0.25);
        const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_dec), 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(gate_f32);
        var gate_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_bf);
        try mlx.check(mlx.mlx_astype(&gate_bf, gate_f32, .bfloat16, s));

        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        @memset(scores_buf, 1.0 / @as(f32, @floatFromInt(topk)));
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, s));

        const inds_sets = try alloc.alloc(mlx.mlx_array, n_sets);
        defer {
            for (inds_sets) |arr| _ = mlx.mlx_array_free(arr);
            alloc.free(inds_sets);
        }
        const idx_tmp = try alloc.alloc(u32, total_pairs);
        defer alloc.free(idx_tmp);
        for (0..n_sets) |si| {
            for (0..total_pairs) |pi| {
                idx_tmp[pi] = @intCast((si * total_pairs + pi) % n_exp);
            }
            inds_sets[si] = mlx.mlx_array_new_data(idx_tmp.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        }
        const pre_eval = [_]mlx.mlx_array{ x_bf, act_bf, act_all_bf, gu_bf, gu_all_bf, sh_bf, gate_bf, scores_bf };
        const ev_pre = mlx.mlx_vector_array_new_data(&pre_eval, pre_eval.len);
        try mlx.check(mlx.mlx_eval(ev_pre));
        _ = mlx.mlx_vector_array_free(ev_pre);
        const ev_inds = mlx.mlx_vector_array_new_data(inds_sets.ptr, inds_sets.len);
        try mlx.check(mlx.mlx_eval(ev_inds));
        _ = mlx.mlx_vector_array_free(ev_inds);

        // Parity check for fused SwigluRot+InlineShared vs 2-dispatch baseline
        {
            const rot_ref = try hint8_moe_fused.swigluRotHint8(gu_all_bf, .bfloat16, s);
            defer _ = mlx.mlx_array_free(rot_ref);
            const y2_2d_ref = try moeGemvHint4lStage2WeightedSumInlineSharedMode(rot_ref, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[0], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, 0, s);
            defer _ = mlx.mlx_array_free(y2_2d_ref);
            for ([_]u8{ 0, 1, 2, 3 }) |fm_chk| {
                const y2_f_chk = try moeGemvHint4lStage2SwigluRotInlineSharedMode(gu_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[0], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm_chk, s);
                defer _ = mlx.mlx_array_free(y2_f_chk);
                const d_chk = try checkMaxDiff(y2_f_chk, y2_2d_ref, m_dec * k_dim, .bfloat16, s);
                if (!fastDiffOk("bench-S2-swrot-inline-shared", fm_chk, k_dim, m_dec, .bfloat16, d_chk.max_abs)) {
                    return error.ParityTestFailed;
                }
            }
        }

        const outs = try alloc.alloc(mlx.mlx_array, n_sets);
        defer alloc.free(outs);
        const rot_tmps = try alloc.alloc(mlx.mlx_array, n_sets);
        defer alloc.free(rot_tmps);

        const iters: usize = 5;
        var s1_ms: [3]f64 = .{ 0, 0, 0 };
        var s1_sh_ms: [3]f64 = .{ 0, 0, 0 };
        var s2_r0_ms: [3]f64 = .{ 0, 0, 0 };
        var s2_insh_ms: [3]f64 = .{ 0, 0, 0 };
        var s2_r2_ms: [3]f64 = .{ 0, 0, 0 };
        var s2_2disp_ms: [3]f64 = .{ 0, 0, 0 };
        var s2_swis_ms: [3]f64 = .{ 0, 0, 0 };

        for ([_]u8{ 0, 1, 2 }) |fm| {
            // Stage-1
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lB256Mode(x_bf, w_gu_v, ms_gu_v, ws_gu_v, inds_sets[si], @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_s1 = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lB256Mode(x_bf, w_gu_v, ms_gu_v, ws_gu_v, inds_sets[si], @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s1_ms[fm] = (nowMs() - t_s1) / @as(f64, @floatFromInt(iters * n_sets));

            // Stage-2 INLINE_ACT_ROT=0 + Shared
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try launchHint4lStage2WsumMode(act_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, sh_bf, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, 0, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_r0 = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try launchHint4lStage2WsumMode(act_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, sh_bf, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, 0, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s2_r0_ms[fm] = (nowMs() - t_r0) / @as(f64, @floatFromInt(iters * n_sets));

            // Stage-2 INLINE_ACT_ROT=2 (SwigluRot) + Shared
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try launchHint4lStage2WsumMode(gu_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, sh_bf, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, 2, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_r2 = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try launchHint4lStage2WsumMode(gu_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, sh_bf, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, 2, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s2_r2_ms[fm] = (nowMs() - t_r2) / @as(f64, @floatFromInt(iters * n_sets));

            // Stage-1 WithShared (live megafuse path)
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lB256WithSharedMode(x_bf, w_gu_v, ms_gu_v, ws_gu_v, inds_sets[si], w_sgu_a, ws_sgu_a, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_s1sh = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lB256WithSharedMode(x_bf, w_gu_v, ms_gu_v, ws_gu_v, inds_sets[si], w_sgu_a, ws_sgu_a, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s1_sh_ms[fm] = (nowMs() - t_s1sh) / @as(f64, @floatFromInt(iters * n_sets));

            // Stage-2 InlineShared (live megafuse path)
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_s2is = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s2_insh_ms[fm] = (nowMs() - t_s2is) / @as(f64, @floatFromInt(iters * n_sets));

            // Stage-2 2-dispatch (swigluRotHint8 + Stage2WeightedSumInlineShared)
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    rot_tmps[si] = try hint8_moe_fused.swigluRotHint8(gu_all_bf, .bfloat16, s);
                    outs[si] = try moeGemvHint4lStage2WeightedSumInlineSharedMode(rot_tmps[si], w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (rot_tmps) |rt| _ = mlx.mlx_array_free(rt);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_2d = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    rot_tmps[si] = try hint8_moe_fused.swigluRotHint8(gu_all_bf, .bfloat16, s);
                    outs[si] = try moeGemvHint4lStage2WeightedSumInlineSharedMode(rot_tmps[si], w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (rot_tmps) |rt| _ = mlx.mlx_array_free(rt);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s2_2disp_ms[fm] = (nowMs() - t_2d) / @as(f64, @floatFromInt(iters * n_sets));

            // Stage-2 fused InlineActRot + InlineShared
            for (0..2) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lStage2SwigluRotInlineSharedMode(gu_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            const t_swis = nowMs();
            for (0..iters) |_| {
                for (0..n_sets) |si| {
                    outs[si] = try moeGemvHint4lStage2SwigluRotInlineSharedMode(gu_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm, s);
                }
                const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                try mlx.check(mlx.mlx_eval(ev));
                _ = mlx.mlx_vector_array_free(ev);
                for (outs) |o| _ = mlx.mlx_array_free(o);
            }
            s2_swis_ms[fm] = (nowMs() - t_swis) / @as(f64, @floatFromInt(iters * n_sets));
        }

        const b_s1 = @as(f64, @floatFromInt(total_pairs)) * s1_bytes_per_exp;
        const b_s2 = @as(f64, @floatFromInt(total_pairs)) * s2_bytes_per_exp;
        const b_s1sh = b_s1 + 2_129_920.0; // + W_SGU [1024, 2048] i8 + WS_SGU [8, 1024] f32
        const b_s2is = b_s2 + 1_064_960.0; // + W_SDN [2048, 512] i8 + WS_SDN [2, 2048] f32
        std.debug.print(
            "[h4l-nlut16-dec] M={d} (E=256 K=2048 I=512 topk=8): S1 ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s) | S2r0 ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s) | S2sw ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s)\n",
            .{
                m_dec,
                s1_ms[0], b_s1 / (s1_ms[0] * 1e6),
                s1_ms[1], b_s1 / (s1_ms[1] * 1e6),
                s1_ms[2], b_s1 / (s1_ms[2] * 1e6),
                s2_r0_ms[0], b_s2 / (s2_r0_ms[0] * 1e6),
                s2_r0_ms[1], b_s2 / (s2_r0_ms[1] * 1e6),
                s2_r0_ms[2], b_s2 / (s2_r0_ms[2] * 1e6),
                s2_r2_ms[0], b_s2 / (s2_r2_ms[0] * 1e6),
                s2_r2_ms[1], b_s2 / (s2_r2_ms[1] * 1e6),
                s2_r2_ms[2], b_s2 / (s2_r2_ms[2] * 1e6),
            },
        );
        std.debug.print(
            "[h4l-nlut16-megafuse] M={d}: S1+Sh ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s) | S2+InSh ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s)\n",
            .{
                m_dec,
                s1_sh_ms[0], b_s1sh / (s1_sh_ms[0] * 1e6),
                s1_sh_ms[1], b_s1sh / (s1_sh_ms[1] * 1e6),
                s1_sh_ms[2], b_s1sh / (s1_sh_ms[2] * 1e6),
                s2_insh_ms[0], b_s2is / (s2_insh_ms[0] * 1e6),
                s2_insh_ms[1], b_s2is / (s2_insh_ms[1] * 1e6),
                s2_insh_ms[2], b_s2is / (s2_insh_ms[2] * 1e6),
            },
        );
        std.debug.print(
            "[h4l-nlut16-megafuse-s2rot] M={d}: 2disp ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s) | fused ref={d:.4}ms({d:.0}GB/s) f1={d:.4}ms({d:.0}GB/s) f2={d:.4}ms({d:.0}GB/s)\n",
            .{
                m_dec,
                s2_2disp_ms[0], b_s2is / (s2_2disp_ms[0] * 1e6),
                s2_2disp_ms[1], b_s2is / (s2_2disp_ms[1] * 1e6),
                s2_2disp_ms[2], b_s2is / (s2_2disp_ms[2] * 1e6),
                s2_swis_ms[0], b_s2is / (s2_swis_ms[0] * 1e6),
                s2_swis_ms[1], b_s2is / (s2_swis_ms[1] * 1e6),
                s2_swis_ms[2], b_s2is / (s2_swis_ms[2] * 1e6),
            },
        );
        if (m_dec == 8) {
            var m8_s1_ms: [2]f64 = .{ 0, 0 };
            var m8_s2_ms: [2]f64 = .{ 0, 0 };
            for ([_]u8{ 4, 5 }, 0..) |fm_m8, mi| {
                for (0..2) |_| {
                    for (0..n_sets) |si| {
                        outs[si] = try moeGemvHint4lB256WithSharedMode(x_bf, w_gu_v, ms_gu_v, ws_gu_v, inds_sets[si], w_sgu_a, ws_sgu_a, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, .bfloat16, fm_m8, s);
                    }
                    const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    for (outs) |o| _ = mlx.mlx_array_free(o);
                }
                const t_a = nowMs();
                for (0..iters) |_| {
                    for (0..n_sets) |si| {
                        outs[si] = try moeGemvHint4lB256WithSharedMode(x_bf, w_gu_v, ms_gu_v, ws_gu_v, inds_sets[si], w_sgu_a, ws_sgu_a, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), 16, .bfloat16, fm_m8, s);
                    }
                    const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    for (outs) |o| _ = mlx.mlx_array_free(o);
                }
                m8_s1_ms[mi] = (nowMs() - t_a) / @as(f64, @floatFromInt(iters * n_sets));

                for (0..2) |_| {
                    for (0..n_sets) |si| {
                        outs[si] = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm_m8, s);
                    }
                    const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    for (outs) |o| _ = mlx.mlx_array_free(o);
                }
                const t_b = nowMs();
                for (0..iters) |_| {
                    for (0..n_sets) |si| {
                        outs[si] = try moeGemvHint4lStage2WeightedSumInlineSharedMode(act_all_bf, w_dn_v, ms_dn_v, ws_dn_v, inds_sets[si], scores_bf, w_sdn_a, ws_sdn_a, gate_bf, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), 16, .bfloat16, fm_m8, s);
                    }
                    const ev = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
                    try mlx.check(mlx.mlx_eval(ev));
                    _ = mlx.mlx_vector_array_free(ev);
                    for (outs) |o| _ = mlx.mlx_array_free(o);
                }
                m8_s2_ms[mi] = (nowMs() - t_b) / @as(f64, @floatFromInt(iters * n_sets));
            }
            std.debug.print(
                "[h4l-nlut16-megafuse-m8-sgs8] M=8: S1+Sh f4(ref)={d:.4}ms({d:.0}GB/s) f5(sgs8)={d:.4}ms({d:.0}GB/s) | S2+InSh f4(ref)={d:.4}ms({d:.0}GB/s) f5(sgs8)={d:.4}ms({d:.0}GB/s)\n",
                .{
                    m8_s1_ms[0], b_s1sh / (m8_s1_ms[0] * 1e6),
                    m8_s1_ms[1], b_s1sh / (m8_s1_ms[1] * 1e6),
                    m8_s2_ms[0], b_s2is / (m8_s2_ms[0] * 1e6),
                    m8_s2_ms[1], b_s2is / (m8_s2_ms[1] * 1e6),
                },
            );
        }
    }

    // M=32 Grouped HINT4L-G16 (MODE 17) parity + 8x det + microbench vs MODE 7 ref
    {
        const m_g: usize = 32;
        const g_pairs: usize = m_g * topk;
        const x_g_buf = try alloc.alloc(f32, m_g * k_dim);
        defer alloc.free(x_g_buf);
        fillNormal(x_g_buf, 0x9100, true);
        const x_g_f32 = mlx.mlx_array_new_data(x_g_buf.ptr, &[_]c_int{ @intCast(m_g), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_g_f32);
        var x_g_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_g_bf);
        try mlx.check(mlx.mlx_astype(&x_g_bf, x_g_f32, .bfloat16, s));

        const act_g_buf = try alloc.alloc(f32, g_pairs * inter);
        defer alloc.free(act_g_buf);
        fillNormal(act_g_buf, 0x9200, true);
        const act_g_f32 = mlx.mlx_array_new_data(act_g_buf.ptr, &[_]c_int{ @intCast(g_pairs), @intCast(inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(act_g_f32);
        var act_g_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_g_bf);
        try mlx.check(mlx.mlx_astype(&act_g_bf, act_g_f32, .bfloat16, s));

        const sc_g_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(sc_g_buf);
        @memset(sc_g_buf, 1.0 / @as(f32, @floatFromInt(topk)));
        const sc_g_f32 = mlx.mlx_array_new_data(sc_g_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc_g_f32);
        var sc_g_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_g_bf);
        try mlx.check(mlx.mlx_astype(&sc_g_bf, sc_g_f32, .bfloat16, s));

        const ind_g_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(ind_g_buf);
        for ([_]usize{ n_exp, 160 }) |mod_exp| {
            for (0..g_pairs) |pi| ind_g_buf[pi] = @intCast((pi * 37 + 13) % mod_exp);
            const ind_g_arr = mlx.mlx_array_new_data(ind_g_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(ind_g_arr);

            var grp32 = try hint8_moe_fused.moeGroupSmallM(ind_g_arr, @intCast(g_pairs), @intCast(n_exp), s);
            defer grp32.deinit();
            try mlx.check(mlx.mlx_array_eval(grp32.num_active));
            const n_act_ptr = mlx.mlx_array_data_uint32(grp32.num_active) orelse return error.NoHostData;
            const u_act: f64 = @floatFromInt(n_act_ptr[0]);

            const y1_ref = try moeGroupedGemvHint4lB256Mode(x_g_bf, w_gu_v, ms_gu_v, ws_gu_v, &grp32, null, @intCast(g_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, false, s);
            defer _ = mlx.mlx_array_free(y1_ref);
            const y1_fst = try moeGroupedGemvHint4lB256Mode(x_g_bf, w_gu_v, ms_gu_v, ws_gu_v, &grp32, null, @intCast(g_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, s);
            defer _ = mlx.mlx_array_free(y1_fst);
            const d_g1 = try checkMaxDiff(y1_fst, y1_ref, g_pairs * 2 * inter, .bfloat16, s);
            if (!(d_g1.max_abs <= 1e-2 or d_g1.rel_l2 <= 5e-3)) {
                std.debug.print("h4l-grp32 S1 parity fail mod_exp={d} max={e:.3} rel={e:.3}\n", .{ mod_exp, d_g1.max_abs, d_g1.rel_l2 });
                return error.ParityTestFailed;
            }

            const y2_ref = try moeGroupedGemvHint4lB256Mode(act_g_bf, w_dn_v, ms_dn_v, ws_dn_v, &grp32, sc_g_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, false, s);
            defer _ = mlx.mlx_array_free(y2_ref);
            const y2_fst = try moeGroupedGemvHint4lB256Mode(act_g_bf, w_dn_v, ms_dn_v, ws_dn_v, &grp32, sc_g_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, s);
            defer _ = mlx.mlx_array_free(y2_fst);
            const d_g2 = try checkMaxDiff(y2_fst, y2_ref, g_pairs * k_dim, .bfloat16, s);
            if (!(d_g2.max_abs <= 1e-2 or d_g2.rel_l2 <= 5e-3)) {
                std.debug.print("h4l-grp32 S2 parity fail mod_exp={d} max={e:.3} rel={e:.3}\n", .{ mod_exp, d_g2.max_abs, d_g2.rel_l2 });
                return error.ParityTestFailed;
            }

            for (0..8) |_| {
                const y1_d = try moeGroupedGemvHint4lB256Mode(x_g_bf, w_gu_v, ms_gu_v, ws_gu_v, &grp32, null, @intCast(g_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, s);
                defer _ = mlx.mlx_array_free(y1_d);
                const dd1 = try checkMaxDiff(y1_d, y1_fst, g_pairs * 2 * inter, .bfloat16, s);
                if (dd1.max_abs != 0.0) {
                    std.debug.print("h4l-grp32 det fail S1 mod_exp={d} dd1={e:.3} dg1=({e:.3},{e:.3})\n", .{ mod_exp, dd1.max_abs, d_g1.max_abs, d_g1.rel_l2 });
                    return error.ParityTestFailed;
                }
                const y2_d = try moeGroupedGemvHint4lB256Mode(act_g_bf, w_dn_v, ms_dn_v, ws_dn_v, &grp32, sc_g_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, s);
                defer _ = mlx.mlx_array_free(y2_d);
                const dd2 = try checkMaxDiff(y2_d, y2_fst, g_pairs * k_dim, .bfloat16, s);
                if (dd2.max_abs != 0.0) {
                    std.debug.print("h4l-grp32 det fail S2 mod_exp={d} dd1={e:.3} dd2={e:.3} dg2=({e:.3},{e:.3})\n", .{ mod_exp, dd1.max_abs, dd2.max_abs, d_g2.max_abs, d_g2.rel_l2 });
                    return error.ParityTestFailed;
                }
            }

            for ([_]c_int{ 2, 4 }) |s2i_chk| {
                const y2_si = try moeGroupedGemvHint4lB256ModeWithIters(act_g_bf, w_dn_v, ms_dn_v, ws_dn_v, &grp32, sc_g_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, s2i_chk, s);
                defer _ = mlx.mlx_array_free(y2_si);
                const d_si = try checkMaxDiff(y2_si, y2_ref, g_pairs * k_dim, .bfloat16, s);
                if (!(d_si.max_abs <= 1e-2 or d_si.rel_l2 <= 5e-3)) {
                    std.debug.print("h4l-grp32 S2 s2_iters={d} parity fail mod_exp={d} max={e:.3} rel={e:.3}\n", .{ s2i_chk, mod_exp, d_si.max_abs, d_si.rel_l2 });
                    return error.ParityTestFailed;
                }
                const d_si_exact = try checkMaxDiff(y2_si, y2_fst, g_pairs * k_dim, .bfloat16, s);
                if (d_si_exact.max_abs != 0.0) {
                    std.debug.print("h4l-grp32 S2 s2_iters={d} mismatch vs s2_iters=1 mod_exp={d} max={e:.3}\n", .{ s2i_chk, mod_exp, d_si_exact.max_abs });
                    return error.ParityTestFailed;
                }
            }

            const iters_g: usize = 5;
            var g_s1_ms: [2]f64 = .{ 0, 0 };
            var g_s2_ms: [2]f64 = .{ 0, 0 };
            for ([_]bool{ false, true }, 0..) |fst, fi| {
                for (0..2) |_| {
                    const o = try moeGroupedGemvHint4lB256Mode(x_g_bf, w_gu_v, ms_gu_v, ws_gu_v, &grp32, null, @intCast(g_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, fst, s);
                    try mlx.check(mlx.mlx_array_eval(o));
                    _ = mlx.mlx_array_free(o);
                }
                const t0 = nowMs();
                for (0..iters_g) |_| {
                    const o = try moeGroupedGemvHint4lB256Mode(x_g_bf, w_gu_v, ms_gu_v, ws_gu_v, &grp32, null, @intCast(g_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, fst, s);
                    try mlx.check(mlx.mlx_array_eval(o));
                    _ = mlx.mlx_array_free(o);
                }
                g_s1_ms[fi] = (nowMs() - t0) / @as(f64, @floatFromInt(iters_g));

                for (0..2) |_| {
                    const o = try moeGroupedGemvHint4lB256Mode(act_g_bf, w_dn_v, ms_dn_v, ws_dn_v, &grp32, sc_g_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, fst, s);
                    try mlx.check(mlx.mlx_array_eval(o));
                    _ = mlx.mlx_array_free(o);
                }
                const t2 = nowMs();
                for (0..iters_g) |_| {
                    const o = try moeGroupedGemvHint4lB256Mode(act_g_bf, w_dn_v, ms_dn_v, ws_dn_v, &grp32, sc_g_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, fst, s);
                    try mlx.check(mlx.mlx_array_eval(o));
                    _ = mlx.mlx_array_free(o);
                }
                g_s2_ms[fi] = (nowMs() - t2) / @as(f64, @floatFromInt(iters_g));
            }
            const b_g1 = u_act * s1_bytes_per_exp;
            const b_g2 = u_act * s2_bytes_per_exp;
            std.debug.print(
                "[h4l-grp32-bench] M=32 u_act={d:.0} (det8=0.0): S1 ref={d:.4}ms({d:.0}GB/s) fast={d:.4}ms({d:.0}GB/s) | S2 ref={d:.4}ms({d:.0}GB/s) fast={d:.4}ms({d:.0}GB/s)\n",
                .{
                    u_act,
                    g_s1_ms[0], b_g1 / (g_s1_ms[0] * 1e6),
                    g_s1_ms[1], b_g1 / (g_s1_ms[1] * 1e6),
                    g_s2_ms[0], b_g2 / (g_s2_ms[0] * 1e6),
                    g_s2_ms[1], b_g2 / (g_s2_ms[1] * 1e6),
                },
            );
        }
    }
}

/// Runs parity tests for HINT4L (`uint64` mscales) and HINT4M (`uint32` mscales)
/// against host LUT unpack + unpacked HINT8 kernels across unpack, decode GEMV, Stage2 wsum,
/// prefill cooperative NAX GEMM, and Stage2 atomic scatter-reduce.
pub fn runParityTests(s: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    var ok = true;
    const cases = [_]struct { gs: u32, n_lut: u32 }{
        .{ .gs = 16, .n_lut = 16 },
        .{ .gs = 32, .n_lut = 16 },
        .{ .gs = 16, .n_lut = 256 },
    };
    for (cases) |cs| {
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            const sb: u64 = @as(u64, cs.gs) + @as(u64, cs.n_lut) * 17;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 1, 64, 16, 512, 512, 8, out_dt, 0x4A00 + sb, s)) and ok;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 4, 32, 16, 2048, 512, 8, out_dt, 0x4B00 + sb, s)) and ok;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 8, 16, 12, 512, 512, 8, out_dt, 0x4C00 + sb, s)) and ok;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 16, 16, 16, 2048, 512, 8, out_dt, 0x4D00 + sb, s)) and ok;
            for ([_]usize{ 1, 3, 4, 8 }) |m_sh| {
                ok = (try checkSharedDecodeCase(cs.gs, cs.n_lut, m_sh, 12, 512, 512, 8, out_dt, 0x5A00 + sb + m_sh * 31, s)) and ok;
            }
            if (cs.n_lut == 256) {
                ok = (try checkGroupCase(cs.gs, cs.n_lut, 1, 180, 8, 512, 512, 8, out_dt, 0x4E00 + sb, s)) and ok;
            }
        }
    }
    ok = (try checkUnpackV3ShufParity(s)) and ok;
    ok = (try checkNlut16SwigluRotAndSingleExpert(s)) and ok;
    ok = (try checkNlut16FastDecodeParity(s)) and ok;
    try runWave5bMoeS2Parity(s);
    try runWave5dMoeParity(s);
    try runNlut16DecodeBench(s);
    if (std.c.getenv("QWEN4_ROOFLINE")) |rf| {
        if (rf[0] == '1') {
            try runPairMRooflineBench(s);
        }
    }
    std.debug.print("gpu-nax hint4_moe: unpack, decode GEMV, Stage2 wsum, prefill coop NAX & scatter parity (G16, G32 & G16-M8) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}
fn runPairMRooflineBench(s: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const m_seq: usize = 8192;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const inter: usize = 512;
    const k_dim: usize = 2048;
    const total_pairs = m_seq * topk;

    var prng = std.Random.DefaultPrng.init(0x517cc1b727220a95);
    const w_gu_buf = try alloc.alloc(u8, n_exp * (2 * inter) * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u8, n_exp * (2 * inter) * (k_dim / 16));
    defer alloc.free(ms_gu_buf);
    prng.fill(ms_gu_buf);
    const ws_gu_buf = try alloc.alloc(f32, n_exp * (2 * inter) * (k_dim / 256));
    defer alloc.free(ws_gu_buf);
    @memset(ws_gu_buf, 0.01);

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 16));
    defer alloc.free(ms_dn_buf);
    prng.fill(ms_dn_buf);
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * (inter / 256));
    defer alloc.free(ws_dn_buf);
    @memset(ws_dn_buf, 0.01);

    const xq_buf = try alloc.alloc(i8, m_seq * k_dim);
    defer alloc.free(xq_buf);
    prng.fill(std.mem.sliceAsBytes(xq_buf));
    const xs_buf = try alloc.alloc(f32, (k_dim / 256) * m_seq);
    defer alloc.free(xs_buf);
    @memset(xs_buf, 0.02);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_seq, topk, n_exp, 0x8192);
    var bt = try buildSortedTiles(inds_buf, topk, n_exp);
    defer bt.deinit();

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 16) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 16) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const xq = mlx.mlx_array_new_data(xq_buf.ptr, &[_]c_int{ @intCast(m_seq), @intCast(k_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(xq);
    const xs = mlx.mlx_array_new_data(xs_buf.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(m_seq) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_seq), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    const eval_inputs = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn, xq, xs, scores_arr, bt.tiles, bt.tcount, bt.order, bt.rmap };
    const ev_in = mlx.mlx_vector_array_new_data(&eval_inputs, eval_inputs.len);
    try mlx.check(mlx.mlx_eval(ev_in));
    _ = mlx.mlx_vector_array_free(ev_in);

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const iters: usize = 5;
    for (0..2) |_| {
        const q_gu_u = try unpackHint4lMoeToI8(w_gu, ms_gu, @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim), 16, s);
        var qa_u = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq, q_gu_u, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
        _ = mlx.mlx_array_free(q_gu_u);
        const q_dn_u = try unpackHint4lMoeToI8(w_dn, ms_dn, @intCast(n_exp), @intCast(k_dim), @intCast(inter), 16, s);
        const y_u = try hint8_moe_fused.coopGemmStage2ScatterB256(qa_u.q, q_dn_u, qa_u.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), .bfloat16, s);
        _ = mlx.mlx_array_free(q_dn_u);
        qa_u.deinit();
        try mlx.check(mlx.mlx_array_eval(y_u));
        _ = mlx.mlx_array_free(y_u);
    }
    const t0 = nowMs();
    for (0..iters) |_| {
        const q_gu_u = try unpackHint4lMoeToI8(w_gu, ms_gu, @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim), 16, s);
        var qa_u = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq, q_gu_u, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
        _ = mlx.mlx_array_free(q_gu_u);
        const q_dn_u = try unpackHint4lMoeToI8(w_dn, ms_dn, @intCast(n_exp), @intCast(k_dim), @intCast(inter), 16, s);
        const y_u = try hint8_moe_fused.coopGemmStage2ScatterB256(qa_u.q, q_dn_u, qa_u.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), .bfloat16, s);
        _ = mlx.mlx_array_free(q_dn_u);
        qa_u.deinit();
        try mlx.check(mlx.mlx_array_eval(y_u));
        _ = mlx.mlx_array_free(y_u);
    }
    const unpack_h8_ms = (nowMs() - t0) / @as(f64, @floatFromInt(iters));

    for (0..2) |_| {
        var qa_1 = try coopGemmHint4lStage1SwigluQuantB256(xq, w_gu, ms_gu, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_1 = try coopGemmHint4lStage2ScatterB256(qa_1.q, w_dn, ms_dn, qa_1.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_1));
        _ = mlx.mlx_array_free(y_1);
        qa_1.deinit();
    }
    const t1 = nowMs();
    for (0..iters) |_| {
        var qa_1 = try coopGemmHint4lStage1SwigluQuantB256(xq, w_gu, ms_gu, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_1 = try coopGemmHint4lStage2ScatterB256(qa_1.q, w_dn, ms_dn, qa_1.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_1));
        _ = mlx.mlx_array_free(y_1);
        qa_1.deinit();
    }
    const inline_1m_ms = (nowMs() - t1) / @as(f64, @floatFromInt(iters));

    for (0..2) |_| {
        var pt = try routePairTilesHint4l(bt.tiles, bt.tcount, bt.max_tiles, s);
        var qa_2 = try coopGemmHint4lStage1SwigluQuantPairM(xq, w_gu, ms_gu, xs, ws_gu, pt.ptiles, pt.pcount, bt.rmap, @intCast(total_pairs), pt.max_ptiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_2 = try coopGemmHint4lStage2ScatterPairM(qa_2.q, w_dn, ms_dn, qa_2.s, ws_dn, pt.ptiles, pt.pcount, bt.order, scores_arr, @intCast(total_pairs), pt.max_ptiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_2));
        _ = mlx.mlx_array_free(y_2);
        qa_2.deinit();
        pt.deinit();
    }
    const t2 = nowMs();
    for (0..iters) |_| {
        var pt = try routePairTilesHint4l(bt.tiles, bt.tcount, bt.max_tiles, s);
        var qa_2 = try coopGemmHint4lStage1SwigluQuantPairM(xq, w_gu, ms_gu, xs, ws_gu, pt.ptiles, pt.pcount, bt.rmap, @intCast(total_pairs), pt.max_ptiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_2 = try coopGemmHint4lStage2ScatterPairM(qa_2.q, w_dn, ms_dn, qa_2.s, ws_dn, pt.ptiles, pt.pcount, bt.order, scores_arr, @intCast(total_pairs), pt.max_ptiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_2));
        _ = mlx.mlx_array_free(y_2);
        qa_2.deinit();
        pt.deinit();
    }
    const inline_2m_ms = (nowMs() - t2) / @as(f64, @floatFromInt(iters));

    std.debug.print("[moe-pairm-bench] S=8192: unpack+H8={d:.3}ms inline_1m={d:.3}ms inline_2m={d:.3}ms\n", .{
        unpack_h8_ms, inline_1m_ms, inline_2m_ms,
    });
}

fn verifyArraysBitExactU8(tag: []const u8, got_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, elems: usize, st: mlx.mlx_stream) !bool {
    var got_u8 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_u8);
    var ref_u8 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_u8);
    try mlx.check(mlx.mlx_astype(&got_u8, got_arr, .uint8, st));
    try mlx.check(mlx.mlx_astype(&ref_u8, ref_arr, .uint8, st));
    const ev = [_]mlx.mlx_array{ got_u8, ref_u8 };
    const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
    defer _ = mlx.mlx_vector_array_free(ev_v);
    try mlx.check(mlx.mlx_eval(ev_v));
    const pg = mlx.mlx_array_data_uint8(got_u8) orelse return error.NoHostData;
    const pr = mlx.mlx_array_data_uint8(ref_u8) orelse return error.NoHostData;
    for (0..elems) |idx| {
        if (pg[idx] != pr[idx]) {
            std.debug.print("{s}: 0-ULP mismatch idx={d} got=0x{x:0>2} ref=0x{x:0>2}\n", .{ tag, idx, pg[idx], pr[idx] });
            return false;
        }
    }
    return true;
}

fn verifyArraysBitExactBf16(tag: []const u8, got_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, elems: usize) !bool {
    const ev = [_]mlx.mlx_array{ got_arr, ref_arr };
    const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
    defer _ = mlx.mlx_vector_array_free(ev_v);
    try mlx.check(mlx.mlx_eval(ev_v));
    const pg = mlx.mlx_array_data_bfloat16(got_arr) orelse return error.NoHostData;
    const pr = mlx.mlx_array_data_bfloat16(ref_arr) orelse return error.NoHostData;
    var mm: usize = 0;
    for (0..elems) |idx| {
        if (pg[idx] != pr[idx]) {
            if (mm == 0) {
                std.debug.print("{s}: 0-ULP mismatch first idx={d} got=0x{x:0>4} ref=0x{x:0>4}\n", .{ tag, idx, pg[idx], pr[idx] });
            }
            mm += 1;
        }
    }
    if (mm != 0) {
        std.debug.print("{s}: total mismatches={d}\n", .{ tag, mm });
        return false;
    }
    return true;
}

/// Verifies Wave 5B Track 1 (`TNX_H4L_UNPACK_V4=1,2`) and Track 2 Design 2A (`HINT4_MOE_MODE == 18`)
/// 0-ULP bit-identical parity against `V3_TG_STAGE` and `unpackHint4lMoeToI8 + coopGemmStage2ScatterB256BmWithShared` (`DET_I32=5`),
/// plus 4x repeat 0-ULP determinism.
pub fn runWave5bMoeS2Parity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const SavedEnv = struct {
        name: [*:0]const u8,
        prev: ?[]u8,

        fn save(name: [*:0]const u8) !@This() {
            const prev: ?[]u8 = if (std.c.getenv(name)) |v| blk: {
                const sp = std.mem.span(v);
                const buf = try std.heap.c_allocator.alloc(u8, sp.len + 1);
                @memcpy(buf[0..sp.len], sp);
                buf[sp.len] = 0;
                break :blk buf;
            } else null;
            return .{ .name = name, .prev = prev };
        }

        fn restore(self: @This()) void {
            if (self.prev) |p| {
                _ = c_env.setenv(self.name, @ptrCast(p.ptr), 1);
                std.heap.c_allocator.free(p);
            } else {
                _ = c_env.unsetenv(self.name);
            }
        }
    };

    const env_names = [_][*:0]const u8{
        "TNX_H4L_UNPACK_V4",
        "TNX_H4L_UNPACK_V3",
        "TNX_H4L_UNPACK_V",
        "TNX_H4L_UNPACK_V3_TG_STAGE",
        "TNX_H4L_UNPACK_V3_SHUF",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_DET5_ROWCHECK",
        "TNX_MOE_S2_DET5_NO_OVF_ZERO",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    var saved_n: usize = 0;
    defer for (saved[0..saved_n]) |sv| sv.restore();
    for (env_names) |nm| {
        saved[saved_n] = try SavedEnv.save(nm);
        saved_n += 1;
    }

    var ok = true;

    // 1. Track 1: TNX_H4L_UNPACK_V4=1 and 2 vs V3_TG_STAGE (full + slice)
    {
        _ = c_env.unsetenv("TNX_H4L_UNPACK_V3");
        _ = c_env.unsetenv("TNX_H4L_UNPACK_V");
        _ = c_env.unsetenv("TNX_H4L_UNPACK_V3_TG_STAGE");
        _ = c_env.unsetenv("TNX_H4L_UNPACK_V3_SHUF");
        var prng = std.Random.DefaultPrng.init(0x5B01A11CE);
        var dep_val: u32 = 0x5B5B1234;
        const dep_arr = mlx.mlx_array_new_data(&dep_val, &[_]c_int{1}, 1, .uint32);
        defer _ = mlx.mlx_array_free(dep_arr);

        const unpack_cases = [_]struct { e: usize, n: usize, k: usize }{
            .{ .e = 16, .n = 1024, .k = 512 },
            .{ .e = 3, .n = 43, .k = 512 },
        };
        for (unpack_cases) |uc| {
            const bank = try makeHint4MoeBank(uc.e, uc.n, uc.k, 16, 16, &prng);
            defer {
                _ = mlx.mlx_array_free(bank.w);
                _ = mlx.mlx_array_free(bank.ms);
                _ = mlx.mlx_array_free(bank.ws);
                _ = mlx.mlx_array_free(bank.q_ref);
                alloc.free(bank.host_q);
            }

            const q_ref_v3 = try unpackHint4lMoeToI8WithDepUnpackMode(bank.w, bank.ms, null, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, 3, true, st);
            defer _ = mlx.mlx_array_free(q_ref_v3);
            const e_off = uc.e / 2;
            const e_cnt = uc.e - e_off;
            const q_ref_sl = try unpackHint4lMoeSliceToI8UnpackMode(bank.w, bank.ms, null, @intCast(e_off), @intCast(e_cnt), @intCast(uc.n), @intCast(uc.k), 16, 3, true, st);
            defer _ = mlx.mlx_array_free(q_ref_sl);

            for ([_][*:0]const u8{ "1", "2", "3" }) |v4_val| {
                _ = c_env.setenv("TNX_H4L_UNPACK_V4", v4_val, 1);

                const q_full = try unpackHint4lMoeToI8(bank.w, bank.ms, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, st);
                defer _ = mlx.mlx_array_free(q_full);
                if (!(try verifyArraysBitExactU8("wave5b unpack_v4 full", q_full, q_ref_v3, uc.e * uc.n * uc.k, st))) ok = false;

                const q_dep = try unpackHint4lMoeToI8WithDep(bank.w, bank.ms, dep_arr, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, st);
                defer _ = mlx.mlx_array_free(q_dep);
                if (!(try verifyArraysBitExactU8("wave5b unpack_v4 dep", q_dep, q_ref_v3, uc.e * uc.n * uc.k, st))) ok = false;

                const q_sl = try unpackHint4lMoeSliceToI8(bank.w, bank.ms, dep_arr, @intCast(e_off), @intCast(e_cnt), @intCast(uc.n), @intCast(uc.k), 16, st);
                defer _ = mlx.mlx_array_free(q_sl);
                if (!(try verifyArraysBitExactU8("wave5b unpack_v4 slice", q_sl, q_ref_sl, e_cnt * uc.n * uc.k, st))) ok = false;
            }
        }
    }

    // 2. Track 2 Design 2A: MODE 18 vs unpackHint4lMoeToI8 + coopGemmStage2ScatterB256BmWithShared (DET_I32=5)
    {
        _ = c_env.setenv("TNX_H4L_UNPACK_V4", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_DET_I32", "5", 1);
        _ = c_env.setenv("TNX_MOE_S2_FAST", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_DIRECT", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_SORTED", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
        _ = c_env.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_BM", "64", 1);
        _ = c_env.setenv("TNX_MOE_S2_BN", "128", 1);
        _ = c_env.setenv("TNX_MOE_S2_NSG", "8", 1);
        _ = c_env.setenv("TNX_MOE_S2_OT_ROWS", "24", 1);
        _ = c_env.setenv("TNX_MOE_S2_OT_F16", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_TILEX", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_PAIR", "2", 1);
        _ = c_env.setenv("TNX_MOE_S2_NREP", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_DET5_ROWCHECK", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "0", 1);

        const s2_cases = [_]struct { m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, act_scale: f32, seed: u64 }{
            .{ .m_rows = 77, .n_exp = 8, .k_dim = 512, .inter = 512, .topk = 8, .act_scale = 0.02, .seed = 0x5B2001 },
            .{ .m_rows = 69, .n_exp = 9, .k_dim = 512, .inter = 768, .topk = 8, .act_scale = 1.25, .seed = 0x5B2002 },
        };

        for (s2_cases) |sc| {
            const total_pairs = sc.m_rows * sc.topk;
            const kg = @divExact(sc.inter, 256);
            var weights = try makeHint4MoeWeights(sc.n_exp, sc.k_dim, sc.inter, 16, 16, sc.seed);
            defer weights.deinit();

            var prng = std.Random.DefaultPrng.init(sc.seed + 7);
            const act_q_buf = try alloc.alloc(i8, total_pairs * sc.inter);
            defer alloc.free(act_q_buf);
            prng.fill(std.mem.sliceAsBytes(act_q_buf));

            const act_s_buf = try alloc.alloc(f32, kg * total_pairs);
            defer alloc.free(act_s_buf);
            for (act_s_buf, 0..) |*sp, idx| {
                sp.* = sc.act_scale * (0.5 + @as(f32, @floatFromInt(@mod(idx, 17))) / 16.0);
            }

            const sh_buf = try alloc.alloc(f32, sc.m_rows * sc.k_dim);
            defer alloc.free(sh_buf);
            fillNormal(sh_buf, sc.seed + 11, true);
            const gate_buf = try alloc.alloc(f32, sc.m_rows);
            defer alloc.free(gate_buf);
            fillNormal(gate_buf, sc.seed + 13, true);

            const inds_buf = try alloc.alloc(u32, total_pairs);
            defer alloc.free(inds_buf);
            const scores_buf = try alloc.alloc(f32, total_pairs);
            defer alloc.free(scores_buf);
            fillRouting(inds_buf, scores_buf, sc.m_rows, sc.topk, sc.n_exp, sc.seed + 19);

            var bt = try buildSortedTiles(inds_buf, sc.topk, sc.n_exp);
            defer bt.deinit();

            const act_q = mlx.mlx_array_new_data(act_q_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(sc.inter) }, 2, .int8);
            defer _ = mlx.mlx_array_free(act_q);
            const act_s = mlx.mlx_array_new_data(act_s_buf.ptr, &[_]c_int{ @intCast(kg), @intCast(total_pairs) }, 2, .float32);
            defer _ = mlx.mlx_array_free(act_s);

            const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(sc.m_rows), @intCast(sc.k_dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(sh_f32);
            var sh_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sh_bf16);
            try mlx.check(mlx.mlx_astype(&sh_bf16, sh_f32, .bfloat16, st));

            const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{@intCast(sc.m_rows)}, 1, .float32);
            defer _ = mlx.mlx_array_free(gate_f32);
            var gate_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_bf16);
            try mlx.check(mlx.mlx_astype(&gate_bf16, gate_f32, .bfloat16, st));

            const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(sc.m_rows), @intCast(sc.topk) }, 2, .float32);
            defer _ = mlx.mlx_array_free(scores_f32);
            var scores_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores_bf16);
            try mlx.check(mlx.mlx_astype(&scores_bf16, scores_f32, .bfloat16, st));

            const w_dn_i8 = try unpackHint4lMoeToI8(weights.w_dn, weights.ms_dn, @intCast(sc.n_exp), @intCast(sc.k_dim), @intCast(sc.inter), 16, st);
            defer _ = mlx.mlx_array_free(w_dn_i8);

            // 2a: without shared_fuse
            const y_ref = try hint8_moe_fused.coopGemmStage2ScatterB256Bm(
                act_q,
                w_dn_i8,
                act_s,
                weights.ws_dn,
                bt.tiles,
                bt.tcount,
                bt.order,
                scores_bf16,
                @intCast(total_pairs),
                bt.max_tiles,
                @intCast(sc.k_dim),
                @intCast(sc.inter),
                @intCast(sc.m_rows),
                @intCast(sc.topk),
                .bfloat16,
                64,
                st,
            );
            defer _ = mlx.mlx_array_free(y_ref);

            const y_got = try coopGemmHint4lStage2Det5InlineB256(
                act_q,
                weights.w_dn,
                weights.ms_dn,
                act_s,
                weights.ws_dn,
                bt.tiles,
                bt.tcount,
                bt.order,
                scores_bf16,
                null,
                null,
                @intCast(total_pairs),
                bt.max_tiles,
                @intCast(sc.k_dim),
                @intCast(sc.inter),
                @intCast(sc.m_rows),
                @intCast(sc.topk),
                .bfloat16,
                st,
            );
            defer _ = mlx.mlx_array_free(y_got);
            if (!(try verifyArraysBitExactBf16("wave5b s2_inline no_shared", y_got, y_ref, sc.m_rows * sc.k_dim))) ok = false;

            // 2b: with shared_fuse
            const y_ref_sh = try hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(
                act_q,
                w_dn_i8,
                act_s,
                weights.ws_dn,
                bt.tiles,
                bt.tcount,
                bt.order,
                scores_bf16,
                sh_bf16,
                gate_bf16,
                @intCast(total_pairs),
                bt.max_tiles,
                @intCast(sc.k_dim),
                @intCast(sc.inter),
                @intCast(sc.m_rows),
                @intCast(sc.topk),
                .bfloat16,
                64,
                st,
            );
            defer _ = mlx.mlx_array_free(y_ref_sh);

            const y_got_sh = try coopGemmHint4lStage2Det5InlineB256(
                act_q,
                weights.w_dn,
                weights.ms_dn,
                act_s,
                weights.ws_dn,
                bt.tiles,
                bt.tcount,
                bt.order,
                scores_bf16,
                sh_bf16,
                gate_bf16,
                @intCast(total_pairs),
                bt.max_tiles,
                @intCast(sc.k_dim),
                @intCast(sc.inter),
                @intCast(sc.m_rows),
                @intCast(sc.topk),
                .bfloat16,
                st,
            );
            defer _ = mlx.mlx_array_free(y_got_sh);
            if (!(try verifyArraysBitExactBf16("wave5b s2_inline shared", y_got_sh, y_ref_sh, sc.m_rows * sc.k_dim))) ok = false;

            // 2c: Deferred + finalizeDetI32Det5Prepared
            var def_out = try coopGemmHint4lStage2Det5InlineDeferredB256(
                act_q,
                weights.w_dn,
                weights.ms_dn,
                act_s,
                weights.ws_dn,
                bt.tiles,
                bt.tcount,
                bt.order,
                scores_bf16,
                @intCast(total_pairs),
                bt.max_tiles,
                @intCast(sc.k_dim),
                @intCast(sc.inter),
                @intCast(sc.m_rows),
                @intCast(sc.topk),
                st,
            );
            defer def_out.deinit();
            const y_def = try hint8_moe_fused.finalizeDetI32Det5Prepared(
                def_out.y_acc,
                def_out.ht_key,
                def_out.ht_val,
                def_out.ovf_bloom,
                def_out.ht_stat,
                sh_bf16,
                gate_bf16,
                @intCast(sc.m_rows),
                @intCast(sc.k_dim),
                .bfloat16,
                st,
            );
            defer _ = mlx.mlx_array_free(y_def);
            if (!(try verifyArraysBitExactBf16("wave5b s2_inline deferred", y_def, y_ref_sh, sc.m_rows * sc.k_dim))) ok = false;

            // 2d: 4x repeat 0-ULP determinism
            for (0..4) |_| {
                const y_rep = try coopGemmHint4lStage2Det5InlineB256(
                    act_q,
                    weights.w_dn,
                    weights.ms_dn,
                    act_s,
                    weights.ws_dn,
                    bt.tiles,
                    bt.tcount,
                    bt.order,
                    scores_bf16,
                    sh_bf16,
                    gate_bf16,
                    @intCast(total_pairs),
                    bt.max_tiles,
                    @intCast(sc.k_dim),
                    @intCast(sc.inter),
                    @intCast(sc.m_rows),
                    @intCast(sc.topk),
                    .bfloat16,
                    st,
                );
                defer _ = mlx.mlx_array_free(y_rep);
                if (!(try verifyArraysBitExactBf16("wave5b s2_inline repeat", y_rep, y_got_sh, sc.m_rows * sc.k_dim))) ok = false;
            }
        }
    }

    if (!ok) return error.ParityTestFailed;
}
/// Verifies Wave 5D `HINT4_MOE_MODE == 17` (`p >= 8` Stage-1 + `S2_ITERS=1,2,4` Stage-2 vs `MODE 7`)
/// and `routeQuadTilesHint4l` + `HINT4_MOE_MODE == 19` (`<= 8 KB` SMEM `TILE_QUAD=2,4` vs `MODE 2` `DET_I32=5`)
/// including `0`-ULP bit-exactness and 4x repeat determinism.
pub fn runWave5dMoeParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const SavedEnv5d = struct {
        name: [*:0]const u8,
        prev: ?[]u8,

        fn save(name: [*:0]const u8) !@This() {
            const prev: ?[]u8 = if (std.c.getenv(name)) |v| blk: {
                const sp = std.mem.span(v);
                const buf = try std.heap.c_allocator.alloc(u8, sp.len + 1);
                @memcpy(buf[0..sp.len], sp);
                buf[sp.len] = 0;
                break :blk buf;
            } else null;
            return .{ .name = name, .prev = prev };
        }

        fn restore(self: @This()) void {
            if (self.prev) |p| {
                _ = c_env.setenv(self.name, @ptrCast(p.ptr), 1);
                std.heap.c_allocator.free(p);
            } else {
                _ = c_env.unsetenv(self.name);
            }
        }
    };

    const env_names = [_][*:0]const u8{
        "TNX_H4L_UNPACK_V4",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_DET5_ROWCHECK",
        "TNX_MOE_S2_DET5_NO_OVF_ZERO",
    };
    var saved: [env_names.len]SavedEnv5d = undefined;
    var saved_n: usize = 0;
    defer for (saved[0..saved_n]) |sv| sv.restore();
    for (env_names) |nm| {
        saved[saved_n] = try SavedEnv5d.save(nm);
        saved_n += 1;
    }

    var ok = true;

    // 1. MODE 17 hot-expert p >= 8 (8, 12, 13, 17, 24) Stage-1 (NB>=4) & Stage-2 (NB==2, S2_ITERS=1,2,4) vs MODE 7
    {
        const m_g: usize = 24;
        const n_exp: usize = 12;
        const topk: usize = 8;
        const g_pairs = m_g * topk;
        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        // Assign unique experts per token while giving expert 0..4 counts 24, 17, 13, 12, 8 (testing p+=8, p+=4, p+=1).
        for (0..m_g) |tok| {
            var pos: usize = 0;
            inds_buf[tok * topk + pos] = 0; // 24 pairs
            pos += 1;
            if (tok < 17) {
                inds_buf[tok * topk + pos] = 1; // 17 pairs
                pos += 1;
            }
            if (tok < 13) {
                inds_buf[tok * topk + pos] = 2; // 13 pairs
                pos += 1;
            }
            if (tok < 12) {
                inds_buf[tok * topk + pos] = 3; // 12 pairs
                pos += 1;
            }
            if (tok < 8) {
                inds_buf[tok * topk + pos] = 4; // 8 pairs
                pos += 1;
            }
            var nxt_e: usize = 5;
            while (pos < topk) : (pos += 1) {
                inds_buf[tok * topk + pos] = @intCast(nxt_e);
                nxt_e += 1;
            }
            for (0..topk) |ti| {
                scores_buf[tok * topk + ti] = 0.05 + 0.02 * @as(f32, @floatFromInt(ti));
            }
        }
        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp.deinit();

        const m17_shapes = [_]struct { k_s1: usize, n_s1: usize, k_s2: usize, n_s2: usize, seed: u64 }{
            .{ .k_s1 = 2048, .n_s1 = 1024, .k_s2 = 512, .n_s2 = 256, .seed = 0x5D1001 },
            .{ .k_s1 = 1280, .n_s1 = 131, .k_s2 = 512, .n_s2 = 255, .seed = 0x5D1002 },
        };
        for (m17_shapes) |ms| {
            var prng = std.Random.DefaultPrng.init(ms.seed);
            const rng = prng.random();
            const w1_bank = try makeHint4MoeBank(n_exp, ms.n_s1, ms.k_s1, 16, 16, &prng);
            defer {
                _ = mlx.mlx_array_free(w1_bank.w);
                _ = mlx.mlx_array_free(w1_bank.ms);
                _ = mlx.mlx_array_free(w1_bank.ws);
                _ = mlx.mlx_array_free(w1_bank.q_ref);
                alloc.free(w1_bank.host_q);
            }
            const w2_bank = try makeHint4MoeBank(n_exp, ms.n_s2, ms.k_s2, 16, 16, &prng);
            defer {
                _ = mlx.mlx_array_free(w2_bank.w);
                _ = mlx.mlx_array_free(w2_bank.ms);
                _ = mlx.mlx_array_free(w2_bank.ws);
                _ = mlx.mlx_array_free(w2_bank.q_ref);
                alloc.free(w2_bank.host_q);
            }

            const x1_buf = try alloc.alloc(f32, m_g * ms.k_s1);
            defer alloc.free(x1_buf);
            for (x1_buf) |*xp| xp.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
            const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_g), @intCast(ms.k_s1) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x1_f32);
            var x1_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1_bf);
            try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

            const x2_buf = try alloc.alloc(f32, g_pairs * ms.k_s2);
            defer alloc.free(x2_buf);
            for (x2_buf) |*xp| xp.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
            const x2_f32 = mlx.mlx_array_new_data(x2_buf.ptr, &[_]c_int{ @intCast(g_pairs), @intCast(ms.k_s2) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x2_f32);
            var x2_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_bf);
            try mlx.check(mlx.mlx_astype(&x2_bf, x2_f32, .bfloat16, st));

            // Stage-1 float32 max_diff <= 1e-4 vs MODE 7 + bfloat16 4x repeat 0-ULP
            const y1_ref_f32 = try moeGroupedGemvHint4lB256Mode(x1_f32, w1_bank.w, w1_bank.ms, w1_bank.ws, &grp, null, @intCast(g_pairs), @intCast(ms.n_s1), @intCast(ms.k_s1), @intCast(topk), true, 16, .float32, false, st);
            defer _ = mlx.mlx_array_free(y1_ref_f32);
            const y1_fst_f32 = try moeGroupedGemvHint4lB256Mode(x1_f32, w1_bank.w, w1_bank.ms, w1_bank.ws, &grp, null, @intCast(g_pairs), @intCast(ms.n_s1), @intCast(ms.k_s1), @intCast(topk), true, 16, .float32, true, st);
            defer _ = mlx.mlx_array_free(y1_fst_f32);
            const d1_f32 = try checkMaxDiff(y1_fst_f32, y1_ref_f32, g_pairs * ms.n_s1, .float32, st);
            if (d1_f32.max_abs > 1e-4) {
                std.debug.print("wave5d m17 p>=8 S1 f32 parity fail K={d} N={d} max={e:.3}\n", .{ ms.k_s1, ms.n_s1, d1_f32.max_abs });
                ok = false;
            }
            const y1_fst_bf = try moeGroupedGemvHint4lB256Mode(x1_bf, w1_bank.w, w1_bank.ms, w1_bank.ws, &grp, null, @intCast(g_pairs), @intCast(ms.n_s1), @intCast(ms.k_s1), @intCast(topk), true, 16, .bfloat16, true, st);
            defer _ = mlx.mlx_array_free(y1_fst_bf);
            for (0..4) |_| {
                const y1_rep = try moeGroupedGemvHint4lB256Mode(x1_bf, w1_bank.w, w1_bank.ms, w1_bank.ws, &grp, null, @intCast(g_pairs), @intCast(ms.n_s1), @intCast(ms.k_s1), @intCast(topk), true, 16, .bfloat16, true, st);
                defer _ = mlx.mlx_array_free(y1_rep);
                if (!(try verifyArraysBitExactBf16("wave5d m17 p>=8 S1 repeat", y1_rep, y1_fst_bf, g_pairs * ms.n_s1))) ok = false;
            }

            // Stage-2 S2_ITERS=1,2,4 float32 max_diff <= 1e-4 vs MODE 7 + 0-ULP exact vs S2_ITERS=1
            const y2_ref_f32 = try moeGroupedGemvHint4lB256Mode(x2_f32, w2_bank.w, w2_bank.ms, w2_bank.ws, &grp, scores_f32, @intCast(g_pairs), @intCast(ms.n_s2), @intCast(ms.k_s2), @intCast(topk), false, 16, .float32, false, st);
            defer _ = mlx.mlx_array_free(y2_ref_f32);
            const y2_i1_f32 = try moeGroupedGemvHint4lB256ModeWithIters(x2_f32, w2_bank.w, w2_bank.ms, w2_bank.ws, &grp, scores_f32, @intCast(g_pairs), @intCast(ms.n_s2), @intCast(ms.k_s2), @intCast(topk), false, 16, .float32, true, 1, st);
            defer _ = mlx.mlx_array_free(y2_i1_f32);
            const y2_i1_bf = try moeGroupedGemvHint4lB256ModeWithIters(x2_bf, w2_bank.w, w2_bank.ms, w2_bank.ws, &grp, scores_bf, @intCast(g_pairs), @intCast(ms.n_s2), @intCast(ms.k_s2), @intCast(topk), false, 16, .bfloat16, true, 1, st);
            defer _ = mlx.mlx_array_free(y2_i1_bf);

            for ([_]c_int{ 1, 2, 4 }) |s2i| {
                const y2_si_f32 = try moeGroupedGemvHint4lB256ModeWithIters(x2_f32, w2_bank.w, w2_bank.ms, w2_bank.ws, &grp, scores_f32, @intCast(g_pairs), @intCast(ms.n_s2), @intCast(ms.k_s2), @intCast(topk), false, 16, .float32, true, s2i, st);
                defer _ = mlx.mlx_array_free(y2_si_f32);
                const d2_ref = try checkMaxDiff(y2_si_f32, y2_ref_f32, g_pairs * ms.n_s2, .float32, st);
                if (d2_ref.max_abs > 1e-4) {
                    std.debug.print("wave5d m17 p>=8 S2 iters={d} f32 parity fail N={d} max={e:.3}\n", .{ s2i, ms.n_s2, d2_ref.max_abs });
                    ok = false;
                }
                const d2_i1 = try checkMaxDiff(y2_si_f32, y2_i1_f32, g_pairs * ms.n_s2, .float32, st);
                if (d2_i1.max_abs != 0.0) {
                    std.debug.print("wave5d m17 p>=8 S2 iters={d} f32 mismatch vs iters=1 N={d} max={e:.3}\n", .{ s2i, ms.n_s2, d2_i1.max_abs });
                    ok = false;
                }
                const y2_si_bf = try moeGroupedGemvHint4lB256ModeWithIters(x2_bf, w2_bank.w, w2_bank.ms, w2_bank.ws, &grp, scores_bf, @intCast(g_pairs), @intCast(ms.n_s2), @intCast(ms.k_s2), @intCast(topk), false, 16, .bfloat16, true, s2i, st);
                defer _ = mlx.mlx_array_free(y2_si_bf);
                if (!(try verifyArraysBitExactBf16("wave5d m17 p>=8 S2 bf16 vs iters=1", y2_si_bf, y2_i1_bf, g_pairs * ms.n_s2))) ok = false;
            }
        }
    }

    // 2. routeQuadTilesHint4l + MODE 19 (<= 8 KB SMEM, TILE_QUAD=2,4) vs MODE 2 DET_I32=5
    {
        _ = c_env.setenv("TNX_H4L_UNPACK_V4", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_DET_I32", "5", 1);
        _ = c_env.setenv("TNX_MOE_S2_FAST", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_DIRECT", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_SORTED", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
        _ = c_env.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_BM", "64", 1);
        _ = c_env.setenv("TNX_MOE_S2_BN", "128", 1);
        _ = c_env.setenv("TNX_MOE_S2_NSG", "8", 1);
        _ = c_env.setenv("TNX_MOE_S2_OT_ROWS", "24", 1);
        _ = c_env.setenv("TNX_MOE_S2_OT_F16", "0", 1);
        _ = c_env.setenv("TNX_MOE_S2_TILEX", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_PAIR", "2", 1);
        _ = c_env.setenv("TNX_MOE_S2_NREP", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_DET5_ROWCHECK", "1", 1);
        _ = c_env.setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "0", 1);

        const s2_quad_cases = [_]struct { m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, act_scale: f32, seed: u64 }{
            .{ .m_rows = 77, .n_exp = 8, .k_dim = 512, .inter = 512, .topk = 8, .act_scale = 0.02, .seed = 0x5D2001 },
            .{ .m_rows = 69, .n_exp = 9, .k_dim = 512, .inter = 768, .topk = 8, .act_scale = 1.25, .seed = 0x5D2002 },
            .{ .m_rows = 128, .n_exp = 3, .k_dim = 2048, .inter = 512, .topk = 8, .act_scale = 1.25, .seed = 0x5D2003 },
        };

        for (s2_quad_cases) |sc| {
            const total_pairs = sc.m_rows * sc.topk;
            const kg = @divExact(sc.inter, 256);
            var weights = try makeHint4MoeWeights(sc.n_exp, sc.k_dim, sc.inter, 16, 16, sc.seed);
            defer weights.deinit();

            var prng = std.Random.DefaultPrng.init(sc.seed + 7);
            const act_q_buf = try alloc.alloc(i8, total_pairs * sc.inter);
            defer alloc.free(act_q_buf);
            prng.fill(std.mem.sliceAsBytes(act_q_buf));

            const act_s_buf = try alloc.alloc(f32, kg * total_pairs);
            defer alloc.free(act_s_buf);
            for (act_s_buf, 0..) |*sp, idx| {
                sp.* = sc.act_scale * (0.5 + @as(f32, @floatFromInt(@mod(idx, 17))) / 16.0);
            }

            const sh_buf = try alloc.alloc(f32, sc.m_rows * sc.k_dim);
            defer alloc.free(sh_buf);
            fillNormal(sh_buf, sc.seed + 11, true);
            const gate_buf = try alloc.alloc(f32, sc.m_rows);
            defer alloc.free(gate_buf);
            fillNormal(gate_buf, sc.seed + 13, true);

            const inds_buf = try alloc.alloc(u32, total_pairs);
            defer alloc.free(inds_buf);
            const scores_buf = try alloc.alloc(f32, total_pairs);
            defer alloc.free(scores_buf);
            const eff_topk = @min(sc.topk, sc.n_exp);
            if (eff_topk == sc.topk) {
                fillRouting(inds_buf, scores_buf, sc.m_rows, sc.topk, sc.n_exp, sc.seed + 19);
            } else {
                for (0..sc.m_rows) |tok| {
                    var sum_w: f32 = 0.0;
                    for (0..sc.topk) |ti| {
                        inds_buf[tok * sc.topk + ti] = @intCast((tok + ti) % sc.n_exp);
                        const wt: f32 = 0.2 + 0.1 * @as(f32, @floatFromInt(ti));
                        scores_buf[tok * sc.topk + ti] = wt;
                        sum_w += wt;
                    }
                    for (0..sc.topk) |ti| scores_buf[tok * sc.topk + ti] /= sum_w;
                }
            }

            var bt = try buildSortedTiles(inds_buf, sc.topk, sc.n_exp);
            defer bt.deinit();

            const act_q = mlx.mlx_array_new_data(act_q_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(sc.inter) }, 2, .int8);
            defer _ = mlx.mlx_array_free(act_q);
            const act_s = mlx.mlx_array_new_data(act_s_buf.ptr, &[_]c_int{ @intCast(kg), @intCast(total_pairs) }, 2, .float32);
            defer _ = mlx.mlx_array_free(act_s);

            const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(sc.m_rows), @intCast(sc.k_dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(sh_f32);
            var sh_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sh_bf16);
            try mlx.check(mlx.mlx_astype(&sh_bf16, sh_f32, .bfloat16, st));

            const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{@intCast(sc.m_rows)}, 1, .float32);
            defer _ = mlx.mlx_array_free(gate_f32);
            var gate_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_bf16);
            try mlx.check(mlx.mlx_astype(&gate_bf16, gate_f32, .bfloat16, st));

            const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(sc.m_rows), @intCast(sc.topk) }, 2, .float32);
            defer _ = mlx.mlx_array_free(scores_f32);
            var scores_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores_bf16);
            try mlx.check(mlx.mlx_astype(&scores_bf16, scores_f32, .bfloat16, st));

            const w_dn_i8 = try unpackHint4lMoeToI8(weights.w_dn, weights.ms_dn, @intCast(sc.n_exp), @intCast(sc.k_dim), @intCast(sc.inter), 16, st);
            defer _ = mlx.mlx_array_free(w_dn_i8);

            const y_ref = try hint8_moe_fused.coopGemmStage2ScatterB256Bm(
                act_q, w_dn_i8, act_s, weights.ws_dn, bt.tiles, bt.tcount, bt.order, scores_bf16,
                @intCast(total_pairs), bt.max_tiles, @intCast(sc.k_dim), @intCast(sc.inter),
                @intCast(sc.m_rows), @intCast(sc.topk), .bfloat16, 64, st,
            );
            defer _ = mlx.mlx_array_free(y_ref);

            const y_ref_sh = try hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(
                act_q, w_dn_i8, act_s, weights.ws_dn, bt.tiles, bt.tcount, bt.order, scores_bf16,
                sh_bf16, gate_bf16, @intCast(total_pairs), bt.max_tiles, @intCast(sc.k_dim), @intCast(sc.inter),
                @intCast(sc.m_rows), @intCast(sc.topk), .bfloat16, 64, st,
            );
            defer _ = mlx.mlx_array_free(y_ref_sh);

            for ([_]c_int{ 2, 4 }) |tq| {
                // Verify routeQuadTilesHint4l covers every pair exactly once
                var qt = try routeQuadTilesHint4l(bt.tiles, bt.tcount, tq, bt.max_tiles, st);
                defer qt.deinit();
                const qt_ev = [_]mlx.mlx_array{ qt.quads, qt.count };
                const qt_ev_v = mlx.mlx_vector_array_new_data(&qt_ev, qt_ev.len);
                defer _ = mlx.mlx_vector_array_free(qt_ev_v);
                try mlx.check(mlx.mlx_eval(qt_ev_v));
                const qcnt_p = mlx.mlx_array_data_uint32(qt.count) orelse return error.NoHostData;
                const q_p = mlx.mlx_array_data_uint32(qt.quads) orelse return error.NoHostData;
                var sum_tr: usize = 0;
                for (0..qcnt_p[0]) |qi| {
                    const ptr = q_p[qi * 4 + 2];
                    for (0..@intCast(tq)) |slot| {
                        sum_tr += (ptr >> @intCast(slot * 8)) & 0xFF;
                    }
                }
                if (sum_tr != total_pairs) {
                    std.debug.print("wave5d routeQuadTilesHint4l(tq={d}) row sum mismatch got={d} want={d}\n", .{ tq, sum_tr, total_pairs });
                    ok = false;
                }

                // 2a: without shared
                const y_q = try coopGemmHint4lStage2Det5InlineQuadB256(
                    act_q, weights.w_dn, weights.ms_dn, act_s, weights.ws_dn,
                    bt.tiles, bt.tcount, bt.order, scores_bf16, null, null,
                    @intCast(total_pairs), bt.max_tiles, @intCast(sc.k_dim), @intCast(sc.inter),
                    @intCast(sc.m_rows), @intCast(sc.topk), .bfloat16, tq, st,
                );
                defer _ = mlx.mlx_array_free(y_q);
                if (!(try verifyArraysBitExactBf16("wave5d m19 quad no_shared", y_q, y_ref, sc.m_rows * sc.k_dim))) ok = false;

                // 2b: with shared
                const y_q_sh = try coopGemmHint4lStage2Det5InlineQuadB256(
                    act_q, weights.w_dn, weights.ms_dn, act_s, weights.ws_dn,
                    bt.tiles, bt.tcount, bt.order, scores_bf16, sh_bf16, gate_bf16,
                    @intCast(total_pairs), bt.max_tiles, @intCast(sc.k_dim), @intCast(sc.inter),
                    @intCast(sc.m_rows), @intCast(sc.topk), .bfloat16, tq, st,
                );
                defer _ = mlx.mlx_array_free(y_q_sh);
                if (!(try verifyArraysBitExactBf16("wave5d m19 quad shared", y_q_sh, y_ref_sh, sc.m_rows * sc.k_dim))) ok = false;

                // 2c: deferred
                var def_q = try coopGemmHint4lStage2Det5InlineQuadDeferredB256(
                    act_q, weights.w_dn, weights.ms_dn, act_s, weights.ws_dn,
                    bt.tiles, bt.tcount, bt.order, scores_bf16,
                    @intCast(total_pairs), bt.max_tiles, @intCast(sc.k_dim), @intCast(sc.inter),
                    @intCast(sc.m_rows), @intCast(sc.topk), tq, st,
                );
                defer def_q.deinit();
                const y_q_def = try hint8_moe_fused.finalizeDetI32Det5Prepared(
                    def_q.y_acc, def_q.ht_key, def_q.ht_val, def_q.ovf_bloom, def_q.ht_stat,
                    sh_bf16, gate_bf16, @intCast(sc.m_rows), @intCast(sc.k_dim), .bfloat16, st,
                );
                defer _ = mlx.mlx_array_free(y_q_def);
                if (!(try verifyArraysBitExactBf16("wave5d m19 quad deferred", y_q_def, y_ref_sh, sc.m_rows * sc.k_dim))) ok = false;

                // 2d: 4x repeat 0-ULP determinism
                for (0..4) |_| {
                    const y_rep = try coopGemmHint4lStage2Det5InlineQuadB256(
                        act_q, weights.w_dn, weights.ms_dn, act_s, weights.ws_dn,
                        bt.tiles, bt.tcount, bt.order, scores_bf16, sh_bf16, gate_bf16,
                        @intCast(total_pairs), bt.max_tiles, @intCast(sc.k_dim), @intCast(sc.inter),
                        @intCast(sc.m_rows), @intCast(sc.topk), .bfloat16, tq, st,
                    );
                    defer _ = mlx.mlx_array_free(y_rep);
                    if (!(try verifyArraysBitExactBf16("wave5d m19 quad repeat", y_rep, y_q_sh, sc.m_rows * sc.k_dim))) ok = false;
                }
            }
        }
    }

    // 3. Wave 5E / 5L-2: TNX_H4L_UNPACK_V4=3,4,5 (8192 chunks16/TG) vs TNX_H4L_UNPACK_V4=2 0-ULP parity (full + dep + slice)
    {
        var prng_u = std.Random.DefaultPrng.init(0x5E040301);
        var dep_val_u: u32 = 0x5E5E1234;
        const dep_arr_u = mlx.mlx_array_new_data(&dep_val_u, &[_]c_int{1}, 1, .uint32);
        defer _ = mlx.mlx_array_free(dep_arr_u);

        const unpack_cases_u = [_]struct { e: usize, n: usize, k: usize }{
            .{ .e = 16, .n = 1024, .k = 512 },
            .{ .e = 3, .n = 43, .k = 512 },
            .{ .e = 8, .n = 512, .k = 2048 },
        };
        for (unpack_cases_u) |uc| {
            const bank = try makeHint4MoeBank(uc.e, uc.n, uc.k, 16, 16, &prng_u);
            defer {
                _ = mlx.mlx_array_free(bank.w);
                _ = mlx.mlx_array_free(bank.ms);
                _ = mlx.mlx_array_free(bank.ws);
                _ = mlx.mlx_array_free(bank.q_ref);
                alloc.free(bank.host_q);
            }
            const e_off = uc.e / 2;
            const e_cnt = uc.e - e_off;

            _ = c_env.setenv("TNX_H4L_UNPACK_V4", "2", 1);
            const q_ref2 = try unpackHint4lMoeToI8(bank.w, bank.ms, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, st);
            defer _ = mlx.mlx_array_free(q_ref2);
            const q_ref2_sl = try unpackHint4lMoeSliceToI8(bank.w, bank.ms, dep_arr_u, @intCast(e_off), @intCast(e_cnt), @intCast(uc.n), @intCast(uc.k), 16, st);
            defer _ = mlx.mlx_array_free(q_ref2_sl);

            for ([_][:0]const u8{ "3", "4", "5", "6", "7", "8", "9", "10", "11", "12" }) |v4_s| {
                _ = c_env.setenv("TNX_H4L_UNPACK_V4", v4_s.ptr, 1);
                var lbl_buf: [64]u8 = undefined;

                const q_v4_full = try unpackHint4lMoeToI8(bank.w, bank.ms, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, st);
                defer _ = mlx.mlx_array_free(q_v4_full);
                const lbl_full = try std.fmt.bufPrint(&lbl_buf, "wave5e unpack_v4={s} full", .{v4_s});
                if (!(try verifyArraysBitExactU8(lbl_full, q_v4_full, q_ref2, uc.e * uc.n * uc.k, st))) ok = false;

                const q_v4_dep = try unpackHint4lMoeToI8WithDep(bank.w, bank.ms, dep_arr_u, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, st);
                defer _ = mlx.mlx_array_free(q_v4_dep);
                const lbl_dep = try std.fmt.bufPrint(&lbl_buf, "wave5e unpack_v4={s} dep", .{v4_s});
                if (!(try verifyArraysBitExactU8(lbl_dep, q_v4_dep, q_ref2, uc.e * uc.n * uc.k, st))) ok = false;

                const q_v4_sl = try unpackHint4lMoeSliceToI8(bank.w, bank.ms, dep_arr_u, @intCast(e_off), @intCast(e_cnt), @intCast(uc.n), @intCast(uc.k), 16, st);
                defer _ = mlx.mlx_array_free(q_v4_sl);
                const lbl_sl = try std.fmt.bufPrint(&lbl_buf, "wave5e unpack_v4={s} slice", .{v4_s});
                if (!(try verifyArraysBitExactU8(lbl_sl, q_v4_sl, q_ref2_sl, e_cnt * uc.n * uc.k, st))) ok = false;
            }
        }
    }

    // 4. Wave 5F: moeGroupSmallM + moeGroupedGemvHint4lB256 at M=44 (total_pairs=352) and M=64 (total_pairs=512)
    {
        const n_exp: usize = 32;
        const topk: usize = 8;
        const k_s1: usize = 2048;
        const n_s1: usize = 1024;
        const k_s2: usize = 512;
        const n_s2: usize = 256;

        var prng_g = std.Random.DefaultPrng.init(0x5F446401);
        const rng_g = prng_g.random();
        const w1_g = try makeHint4MoeBank(n_exp, n_s1, k_s1, 16, 16, &prng_g);
        defer {
            _ = mlx.mlx_array_free(w1_g.w);
            _ = mlx.mlx_array_free(w1_g.ms);
            _ = mlx.mlx_array_free(w1_g.ws);
            _ = mlx.mlx_array_free(w1_g.q_ref);
            alloc.free(w1_g.host_q);
        }
        const w2_g = try makeHint4MoeBank(n_exp, n_s2, k_s2, 16, 16, &prng_g);
        defer {
            _ = mlx.mlx_array_free(w2_g.w);
            _ = mlx.mlx_array_free(w2_g.ms);
            _ = mlx.mlx_array_free(w2_g.ws);
            _ = mlx.mlx_array_free(w2_g.q_ref);
            alloc.free(w2_g.host_q);
        }

        for ([_]usize{ 8, 16, 44, 64 }) |m_g| {
            const g_pairs = m_g * topk;
            const inds_buf = try alloc.alloc(u32, g_pairs);
            defer alloc.free(inds_buf);
            const scores_buf = try alloc.alloc(f32, g_pairs);
            defer alloc.free(scores_buf);
            for (0..m_g) |tok| {
                for (0..topk) |ti| {
                    inds_buf[tok * topk + ti] = @intCast((tok * 5 + ti * 3) % n_exp);
                    scores_buf[tok * topk + ti] = 0.05 + 0.02 * @as(f32, @floatFromInt(ti));
                }
            }
            const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(inds_arr);
            const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
            defer _ = mlx.mlx_array_free(scores_f32);
            var scores_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores_bf);
            try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

            var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
            defer grp.deinit();

            const x1_buf = try alloc.alloc(f32, m_g * k_s1);
            defer alloc.free(x1_buf);
            for (x1_buf) |*xp| xp.* = 0.02 * (rng_g.float(f32) * 2.0 - 1.0);
            const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_g), @intCast(k_s1) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x1_f32);
            var x1_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1_bf);
            try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

            const x2_buf = try alloc.alloc(f32, g_pairs * k_s2);
            defer alloc.free(x2_buf);
            for (x2_buf) |*xp| xp.* = 0.02 * (rng_g.float(f32) * 2.0 - 1.0);
            const x2_f32 = mlx.mlx_array_new_data(x2_buf.ptr, &[_]c_int{ @intCast(g_pairs), @intCast(k_s2) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x2_f32);
            var x2_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_bf);
            try mlx.check(mlx.mlx_astype(&x2_bf, x2_f32, .bfloat16, st));

            const y1_ref = try moeGemvHint4lB256Mode(x1_bf, w1_g.w, w1_g.ms, w1_g.ws, inds_arr, @intCast(g_pairs), @intCast(n_s1), @intCast(k_s1), @intCast(topk), true, 16, .bfloat16, 0, st);
            defer _ = mlx.mlx_array_free(y1_ref);
            const y1_grp = try moeGroupedGemvHint4lB256Mode(x1_bf, w1_g.w, w1_g.ms, w1_g.ws, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_s1), @intCast(topk), true, 16, .bfloat16, true, st);
            defer _ = mlx.mlx_array_free(y1_grp);
            const d1_g = try checkMaxDiff(y1_grp, y1_ref, g_pairs * n_s1, .bfloat16, st);
            if (d1_g.max_abs > 1e-2) {
                std.debug.print("wave5f m={d} S1 parity fail max={e:.3}\n", .{ m_g, d1_g.max_abs });
                ok = false;
            }
            for (0..4) |_| {
                const y1_rep = try moeGroupedGemvHint4lB256Mode(x1_bf, w1_g.w, w1_g.ms, w1_g.ws, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_s1), @intCast(topk), true, 16, .bfloat16, true, st);
                defer _ = mlx.mlx_array_free(y1_rep);
                if (!(try verifyArraysBitExactBf16("wave5f S1 repeat", y1_rep, y1_grp, g_pairs * n_s1))) ok = false;
            }

            const y2_grp = try moeGroupedGemvHint4lB256ModeWithIters(x2_bf, w2_g.w, w2_g.ms, w2_g.ws, &grp, scores_bf, @intCast(g_pairs), @intCast(n_s2), @intCast(k_s2), @intCast(topk), false, 16, .bfloat16, true, 2, st);
            defer _ = mlx.mlx_array_free(y2_grp);
            const y2_sc_ref = try moeGemvHint4lStage2WeightedSum(x2_bf, w2_g.w, w2_g.ms, w2_g.ws, inds_arr, scores_bf, @intCast(m_g), @intCast(n_s2), @intCast(k_s2), @intCast(topk), 16, .bfloat16, st);
            defer _ = mlx.mlx_array_free(y2_sc_ref);
            const y2_sc_grp = try hint8_moe_fused.moeSumTopK(y2_grp, @intCast(m_g), @intCast(n_s2), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(y2_sc_grp);
            const d2_g = try checkMaxDiff(y2_sc_grp, y2_sc_ref, m_g * n_s2, .bfloat16, st);
            if (d2_g.max_abs > 1e-2) {
                std.debug.print("wave5f m={d} S2 parity fail max={e:.3}\n", .{ m_g, d2_g.max_abs });
                ok = false;
            }
            for (0..4) |_| {
                const y2_rep = try moeGroupedGemvHint4lB256ModeWithIters(x2_bf, w2_g.w, w2_g.ms, w2_g.ws, &grp, scores_bf, @intCast(g_pairs), @intCast(n_s2), @intCast(k_s2), @intCast(topk), false, 16, .bfloat16, true, 2, st);
                defer _ = mlx.mlx_array_free(y2_rep);
                if (!(try verifyArraysBitExactBf16("wave5f S2 repeat", y2_rep, y2_grp, g_pairs * n_s2))) ok = false;
            }
        }
    }

    if (!ok) return error.ParityTestFailed;
}
/// Verifies HINT4L unpack, all G16/LUT16 V4 variants, and focused GEMV address-space cases.
pub fn runBugfixUnpackParity(s: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    var prng = std.Random.DefaultPrng.init(0x2C41_0001);
    // Cover both constant-address-space tiny MS banks and larger device banks with partial threadgroups.
    const cases = [_]struct { e: usize, n: usize, k: usize, gs: u32 = 16, lut: u32 = 16 }{
        .{ .e = 3, .n = 1, .k = 512 },
        .{ .e = 3, .n = 1, .k = 512, .gs = 32 },
        .{ .e = 3, .n = 17, .k = 512, .gs = 32 },
        .{ .e = 1, .n = 1, .k = 512, .lut = 256 },
        .{ .e = 3, .n = 17, .k = 512 },
        .{ .e = 1, .n = 49, .k = 512 },
        .{ .e = 1, .n = 113, .k = 512 },
    };
    var ok = true;
    for (cases) |uc| {
        const bank = try makeHint4MoeBank(uc.e, uc.n, uc.k, uc.gs, uc.lut, &prng);
        defer {
            _ = mlx.mlx_array_free(bank.w);
            _ = mlx.mlx_array_free(bank.ms);
            _ = mlx.mlx_array_free(bank.ws);
            _ = mlx.mlx_array_free(bank.q_ref);
            alloc.free(bank.host_q);
        }
        const elems = uc.e * uc.n * uc.k;
        const q_v3_tg = try unpackHint4lMoeToI8WithDepUnpackMode(bank.w, bank.ms, null, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), uc.gs, 3, true, s);
        defer _ = mlx.mlx_array_free(q_v3_tg);
        if (!(try verifyArraysBitExactU8("bugfix unpack V3_TG_STAGE", q_v3_tg, bank.q_ref, elems, s))) ok = false;

        const q_def = try unpackHint4lMoeToI8WithDepUnpackMode(bank.w, bank.ms, null, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), uc.gs, 0, false, s);
        defer _ = mlx.mlx_array_free(q_def);
        if (!(try verifyArraysBitExactU8("bugfix unpack default", q_def, bank.q_ref, elems, s))) ok = false;

        if (uc.gs == 16 and uc.lut == 16) {
            for (1..9) |variant| {
                var tag_buf: [128]u8 = undefined;
                const tag = try std.fmt.bufPrint(&tag_buf, "bugfix unpack V4={d} E={d} N={d} K={d}", .{ variant, uc.e, uc.n, uc.k });
                // E=3,N=1,K=512 has six MS words. Even its unused fast branch must compile.
                const q_v4 = unpackHint4lMoeToI8WithDepV4(bank.w, bank.ms, null, @intCast(uc.e), @intCast(uc.n), @intCast(uc.k), 16, @intCast(variant), s) catch |err| {
                    std.debug.print("{s}: {s}\n", .{ tag, @errorName(err) });
                    return err;
                };
                defer _ = mlx.mlx_array_free(q_v4);
                const matches = verifyArraysBitExactU8(tag, q_v4, bank.q_ref, elems, s) catch |err| {
                    std.debug.print("{s}: {s}\n", .{ tag, @errorName(err) });
                    return err;
                };
                if (!matches) ok = false;
            }
        }
    }
    if (!ok) return error.ParityTestFailed;
    try runBugfixLut256GemvParity(s);
    try runBugfixTinyGemvParity(s);
}

/// Direct uint8-MS GEMV coverage without the broader MoE parity/benchmark sweep.
pub fn runBugfixLut256GemvParity(s: mlx.mlx_stream) !void {
    try runBugfixGemvHostParity(4, 3, 3, 32, 512, 16, 256, s);
}

/// Four MS elements reach MODE2 as constant uint64 (G16) or constant uint32 (G32).
pub fn runBugfixTinyGemvParity(s: mlx.mlx_stream) !void {
    try runBugfixGemvHostParity(4, 1, 1, 4, 256, 16, 16, s);
    try runBugfixGemvHostParity(4, 1, 1, 4, 256, 32, 16, s);
}

fn runBugfixGemvHostParity(
    comptime m_rows: usize,
    comptime n_exp: usize,
    comptime topk: usize,
    comptime n_out: usize,
    comptime k_dim: usize,
    comptime group_size: u32,
    comptime n_lut: u32,
    s: mlx.mlx_stream,
) !void {
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const nb = k_dim / 256;
    const total_pairs = m_rows * topk;
    var prng = std.Random.DefaultPrng.init(0x2C41_0256);
    const bank = try makeHint4MoeBank(n_exp, n_out, k_dim, group_size, n_lut, &prng);
    defer {
        _ = mlx.mlx_array_free(bank.w);
        _ = mlx.mlx_array_free(bank.ms);
        _ = mlx.mlx_array_free(bank.ws);
        _ = mlx.mlx_array_free(bank.q_ref);
        std.heap.c_allocator.free(bank.host_q);
    }
    const expected_ms_dt: mlx.mlx_dtype = if (n_lut == 256) .uint8 else if (group_size == 16) .uint64 else .uint32;
    try std.testing.expectEqual(expected_ms_dt, mlx.mlx_array_dtype(bank.ms));
    try mlx.check(mlx.mlx_array_eval(bank.ws));
    const ws_host = mlx.mlx_array_data_float32(bank.ws) orelse return error.NoHostData;

    var x_host: [m_rows * k_dim]f32 = undefined;
    for (0..m_rows) |row| {
        for (0..k_dim) |col| {
            // Small exact integers with a nonzero mean expose a wrong zero-point correction.
            const xv: i32 = @as(i32, @intCast((col * 13 + row * 7) % 9)) - 3;
            x_host[row * k_dim + col] = @floatFromInt(xv);
        }
    }
    var inds_host: [total_pairs]u32 = undefined;
    for (0..total_pairs) |pair| {
        inds_host[pair] = @intCast((pair % topk + pair / topk) % n_exp);
    }
    const x_arr = mlx.mlx_array_new_data(&x_host, &[_]c_int{ m_rows, k_dim }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const inds_arr = mlx.mlx_array_new_data(&inds_host, &[_]c_int{total_pairs}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);

    var expected: [total_pairs * n_out]f64 = undefined;
    var tolerances: [total_pairs * n_out]f64 = undefined;
    var has_nonzero = false;
    for (0..total_pairs) |pair| {
        const expert: usize = @intCast(inds_host[pair]);
        const row = pair / topk;
        for (0..n_out) |col| {
            var ref_sum: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..nb) |block| {
                const scale: f64 = ws_host[(expert * n_out + col) * nb + block];
                var block_dot: f64 = 0.0;
                for (0..256) |kk| {
                    const k_idx = block * 256 + kk;
                    // host_q already holds signed LUT values: zero point is 0, not 128.
                    const qv: f64 = @floatFromInt(bank.host_q[(expert * n_out + col) * k_dim + k_idx]);
                    const product = @as(f64, x_host[row * k_dim + k_idx]) * qv;
                    block_dot += product;
                    abs_sum += @abs(product * scale);
                }
                ref_sum += block_dot * scale;
            }
            const idx = pair * n_out + col;
            expected[idx] = ref_sum;
            // Allow float32 scale/reduction rounding, including cancellation near zero.
            tolerances[idx] = 1.0e-5 + 2.0e-6 * abs_sum;
            has_nonzero = has_nonzero or @abs(ref_sum) > tolerances[idx];
        }
    }
    try std.testing.expect(has_nonzero);

    var first_bits: [total_pairs * n_out]u32 = undefined;
    for (0..3) |repeat| {
        // Force the general MODE2 path independently of the served preset's fast-GEMV switch.
        const y = moeGemvHint4lB256Mode(x_arr, bank.w, bank.ms, bank.ws, inds_arr, total_pairs, n_out, k_dim, topk, true, group_size, .float32, 0, s) catch |err| {
            std.debug.print("HINT4L GEMV LUT={d} G={d} E={d} N={d} K={d}: {s}\n", .{ n_lut, group_size, n_exp, n_out, k_dim, @errorName(err) });
            return err;
        };
        defer _ = mlx.mlx_array_free(y);
        // Evaluate and release each output before creating the next, forcing separate dispatches.
        mlx.check(mlx.mlx_array_eval(y)) catch |err| {
            std.debug.print("HINT4L GEMV LUT={d} G={d} E={d} N={d} K={d}: {s}\n", .{ n_lut, group_size, n_exp, n_out, k_dim, @errorName(err) });
            return err;
        };
        const got = mlx.mlx_array_data_float32(y) orelse return error.NoHostData;
        for (0..expected.len) |idx| {
            if (!std.math.isFinite(got[idx]) or @abs(@as(f64, got[idx]) - expected[idx]) > tolerances[idx]) {
                std.debug.print("HINT4L GEMV LUT={d} G={d} CPU oracle repeat={d} idx={d}: got={d} expected={d} tolerance={d}\n", .{ n_lut, group_size, repeat, idx, got[idx], expected[idx], tolerances[idx] });
                return error.ParityTestFailed;
            }
            const bits: u32 = @bitCast(got[idx]);
            if (repeat == 0) {
                first_bits[idx] = bits;
            } else if (bits != first_bits[idx]) {
                std.debug.print("HINT4L GEMV LUT={d} G={d} repeat={d} idx={d}: got=0x{x} first=0x{x}\n", .{ n_lut, group_size, repeat, idx, bits, first_bits[idx] });
                return error.ParityTestFailed;
            }
        }
    }
    std.debug.print("gpu-nax HINT4L: LUT={d} G={d} E={d} N={d} K={d} GEMV CPU oracle and exact repeats -> ok\n", .{ n_lut, group_size, n_exp, n_out, k_dim });
}

/// Compare both sides of the four-row crossover using actual S2 dimensions.
pub fn checkReuseS2(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.NaxRequired;
    const alloc = std.heap.c_allocator;
    var ok = true;
    for (0..3) |distribution| {
        const n_exp: usize = 32;
        const topk: usize = 8;
        const k_s2: usize = 512;
        const n_s2: usize = 2048;

        var prng_g = std.Random.DefaultPrng.init(0x5F446401 + distribution);
        const rng_g = prng_g.random();
        const w2_g = try makeHint4MoeBank(n_exp, n_s2, k_s2, 16, 16, &prng_g);
        defer {
            _ = mlx.mlx_array_free(w2_g.w);
            _ = mlx.mlx_array_free(w2_g.ms);
            _ = mlx.mlx_array_free(w2_g.ws);
            _ = mlx.mlx_array_free(w2_g.q_ref);
            alloc.free(w2_g.host_q);
        }

        for ([_]usize{ 8, 16, 32, 48, 62, 64 }) |m_g| {
            const g_pairs = m_g * topk;
            const inds_buf = try alloc.alloc(u32, g_pairs);
            defer alloc.free(inds_buf);
            const scores_buf = try alloc.alloc(f32, g_pairs);
            defer alloc.free(scores_buf);
            for (0..m_g) |tok| {
                for (0..topk) |ti| {
                    inds_buf[tok * topk + ti] = @intCast(if (ti < 2) ti else 2 + (tok * 5 + ti) % (n_exp - 2));
                    scores_buf[tok * topk + ti] = 0.05 + 0.02 * @as(f32, @floatFromInt(ti));
                }
            }
            const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(inds_arr);
            const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
            defer _ = mlx.mlx_array_free(scores_f32);
            var scores_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores_bf);
            try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

            var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
            defer grp.deinit();

            const x2_buf = try alloc.alloc(f32, g_pairs * k_s2);
            defer alloc.free(x2_buf);
            for (x2_buf) |*xp| xp.* = 0.02 * (rng_g.float(f32) * 2.0 - 1.0);
            // Stress both accumulation paths. The first stress distribution
            // stays within one exponent. The second forces cancellation and
            // mixes zeroes with small values on alternating 32-wide blocks.
            if (distribution == 1) {
                for (x2_buf) |*xp| xp.* += if (xp.* < 0) @as(f32, -0.03125) else @as(f32, 0.03125);
            } else if (distribution == 2) {
                for (x2_buf, 0..) |*xp, i| {
                    if (i % 64 == 0) xp.* *= 0.000001;
                    if (i % 13 == 1) xp.* = 0.0;
                    if (i % 32 == 5) xp.* *= 64.0;
                }
            }
            const x2_f32 = mlx.mlx_array_new_data(x2_buf.ptr, &[_]c_int{ @intCast(g_pairs), @intCast(k_s2) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x2_f32);
            var x2_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2_bf);
            try mlx.check(mlx.mlx_astype(&x2_bf, x2_f32, .bfloat16, st));

            const y2_grp = try groupedWithReuse(x2_bf, w2_g.w, w2_g.ms, w2_g.ws, &grp, scores_bf, @intCast(g_pairs), @intCast(n_s2), @intCast(k_s2), @intCast(topk), false, 16, .bfloat16, true, 2, 0, false, st);
            defer _ = mlx.mlx_array_free(y2_grp);
            for (0..2) |_| {
                const candidate = try groupedWithReuse(x2_bf, w2_g.w, w2_g.ms, w2_g.ws, &grp, scores_bf, @intCast(g_pairs), @intCast(n_s2), @intCast(k_s2), @intCast(topk), false, 16, .bfloat16, true, 2, 1, false, st);
                defer _ = mlx.mlx_array_free(candidate);
                const exact = try verifyArraysBitExactBf16("S2 reuse", candidate, y2_grp, g_pairs * n_s2);
                std.debug.print("REUSE_S2 M={d} exact={} pairs={d} distribution={d}\n", .{ m_g, exact, g_pairs, distribution });
                ok = ok and exact;
            }
        }
    }
    if (!ok) return error.ParityTestFailed;
}
/// Wave 3 HINT4L grouped MoE reuse parity (0-ULP repeat determinism + parity vs baseline)
/// and 40x warm GPU microbenchmark at Qwen4-35B-A3B shapes (E=256, top_k=8, K=2048, I=512, M=48,64,80).
pub fn runWave3MoeReuseParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    // 1. Concentrated edge-case parity (E=16, M=24 -> exercises cnt=1..9+ AND odd N tails).
    {
        var prng_e = std.Random.DefaultPrng.init(0x3177_0001);
        const rng_e = prng_e.random();
        const e_small: usize = 16;
        const m_small: usize = 24;
        const pairs_small: usize = m_small * topk;
        const odd_n1: usize = 259;
        const odd_n2: usize = 515;

        const w1_s = try makeHint4MoeBank(e_small, odd_n1, k_dim, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w1_s.w);
            _ = mlx.mlx_array_free(w1_s.ms);
            _ = mlx.mlx_array_free(w1_s.ws);
            _ = mlx.mlx_array_free(w1_s.q_ref);
            alloc.free(w1_s.host_q);
        }
        const w2_s = try makeHint4MoeBank(e_small, odd_n2, inter, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w2_s.w);
            _ = mlx.mlx_array_free(w2_s.ms);
            _ = mlx.mlx_array_free(w2_s.ws);
            _ = mlx.mlx_array_free(w2_s.q_ref);
            alloc.free(w2_s.host_q);
        }

        const inds_e = try alloc.alloc(u32, pairs_small);
        defer alloc.free(inds_e);
        const sc_e = try alloc.alloc(f32, pairs_small);
        defer alloc.free(sc_e);
        // Deliberately cover expert multiplicities 1, 2, 3, 4, 5, 6, 7, 8, 9+.
        var idx_e: usize = 0;
        const target_cnts = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 25, 33, 38 };
        for (target_cnts, 0..) |cnt_e, ex_i| {
            for (0..cnt_e) |_| {
                inds_e[idx_e] = @intCast(ex_i);
                sc_e[idx_e] = 0.05 + 0.01 * @as(f32, @floatFromInt(idx_e % 11));
                idx_e += 1;
            }
        }
        const inds_e_arr = mlx.mlx_array_new_data(inds_e.ptr, &[_]c_int{@intCast(pairs_small)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_e_arr);
        const sc_e_f32 = mlx.mlx_array_new_data(sc_e.ptr, &[_]c_int{@intCast(pairs_small)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc_e_f32);
        var sc_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_e_bf);
        try mlx.check(mlx.mlx_astype(&sc_e_bf, sc_e_f32, .bfloat16, st));

        var grp_e = try hint8_moe_fused.moeGroupSmallM(inds_e_arr, @intCast(pairs_small), @intCast(e_small), st);
        defer grp_e.deinit();

        const x1_e_buf = try alloc.alloc(f32, m_small * k_dim);
        defer alloc.free(x1_e_buf);
        for (x1_e_buf) |*v| v.* = 0.03 * (rng_e.float(f32) * 2.0 - 1.0);
        const x1_e_f32 = mlx.mlx_array_new_data(x1_e_buf.ptr, &[_]c_int{ @intCast(m_small), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_e_f32);
        var x1_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_e_bf);
        try mlx.check(mlx.mlx_astype(&x1_e_bf, x1_e_f32, .bfloat16, st));

        const x2_e_buf = try alloc.alloc(f32, pairs_small * inter);
        defer alloc.free(x2_e_buf);
        for (x2_e_buf) |*v| v.* = 0.03 * (rng_e.float(f32) * 2.0 - 1.0);
        const x2_e_f32 = mlx.mlx_array_new_data(x2_e_buf.ptr, &[_]c_int{ @intCast(pairs_small), @intCast(inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x2_e_f32);
        var x2_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2_e_bf);
        try mlx.check(mlx.mlx_astype(&x2_e_bf, x2_e_f32, .bfloat16, st));

        const y1_e_base = try groupedWithReuse(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, null, @intCast(pairs_small), @intCast(odd_n1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_e_base);
        const y1_e_r = try groupedWithReuse(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, null, @intCast(pairs_small), @intCast(odd_n1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
        defer _ = mlx.mlx_array_free(y1_e_r);
        const d1_e = try checkMaxDiff(y1_e_r, y1_e_base, pairs_small * odd_n1, .bfloat16, st);
        if (d1_e.max_abs > 1e-2) {
            std.debug.print("wave3 edge S1_REUSE parity fail max_abs={e:.3} rel_l2={e:.3}\n", .{ d1_e.max_abs, d1_e.rel_l2 });
            ok = false;
        }
        for (0..4) |_| {
            const y1_e_rep = try groupedWithReuse(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, null, @intCast(pairs_small), @intCast(odd_n1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            defer _ = mlx.mlx_array_free(y1_e_rep);
            if (!(try verifyArraysBitExactBf16("wave3 edge S1_REUSE repeat", y1_e_rep, y1_e_r, pairs_small * odd_n1))) ok = false;
        }

        const y2_e_base = try groupedWithReuse(x2_e_bf, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 0, false, st);
        defer _ = mlx.mlx_array_free(y2_e_base);
        const y2_e_r2 = try groupedWithReuse(x2_e_bf, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_e_r2);
        if (!(try verifyArraysBitExactBf16("wave3 edge S2_REUSE=2 vs base", y2_e_r2, y2_e_base, pairs_small * odd_n2))) ok = false;
        for (0..4) |_| {
            const y2_e_rep = try groupedWithReuse(x2_e_bf, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            defer _ = mlx.mlx_array_free(y2_e_rep);
            if (!(try verifyArraysBitExactBf16("wave3 edge S2_REUSE=2 repeat", y2_e_rep, y2_e_r2, pairs_small * odd_n2))) ok = false;
        }
        std.debug.print("[wave3-edge] E=16 cnt=1..38 oddN S1_max_abs={e:.3} S2_r2_exact=ok\n", .{d1_e.max_abs});
    }

    // 2. Realistic Qwen4-35B-A3B shapes: E=256, top_k=8, K=2048, I=512 (S1: N=1024 K=2048, S2: N=2048 K=512).
    var prng = std.Random.DefaultPrng.init(0x517cc1b727220a95);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    try mlx.check(mlx.mlx_eval(w_ev_v));
    _ = mlx.mlx_vector_array_free(w_ev_v);

    for ([_]usize{ 48, 64, 80 }) |m_cur| {
        const g_pairs = m_cur * topk;
        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_cur, topk, n_exp, 0x3300 + m_cur);

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp.deinit();

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const x2_buf = try alloc.alloc(f32, g_pairs * inter);
        defer alloc.free(x2_buf);
        for (x2_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x2_f32 = mlx.mlx_array_new_data(x2_buf.ptr, &[_]c_int{ @intCast(g_pairs), @intCast(inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x2_f32);
        var x2_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2_bf);
        try mlx.check(mlx.mlx_astype(&x2_bf, x2_f32, .bfloat16, st));

        const in_ev = [_]mlx.mlx_array{ x1_bf, x2_bf, scores_bf, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        try mlx.check(mlx.mlx_eval(in_ev_v));
        _ = mlx.mlx_vector_array_free(in_ev_v);

        // Parity & 0-ULP repeat determinism for S1_REUSE=1.
        const y1_base = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_base);
        const y1_reuse = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
        defer _ = mlx.mlx_array_free(y1_reuse);
        const d1 = try checkMaxDiff(y1_reuse, y1_base, g_pairs * n_s1, .bfloat16, st);
        if (d1.max_abs > 1e-2) {
            std.debug.print("[wave3-parity] M={d} S1_REUSE=1 FAIL max_abs={e:.3} rel_l2={e:.3}\n", .{ m_cur, d1.max_abs, d1.rel_l2 });
            ok = false;
        }
        for (0..4) |_| {
            const y1_rep = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            defer _ = mlx.mlx_array_free(y1_rep);
            if (!(try verifyArraysBitExactBf16("wave3 S1_REUSE=1 repeat", y1_rep, y1_reuse, g_pairs * n_s1))) ok = false;
        }

        // Parity & 0-ULP repeat determinism for S2_REUSE=2 (vs S2_base=0 and S2_reuse1=1).
        const y2_base0 = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 0, false, st);
        defer _ = mlx.mlx_array_free(y2_base0);
        const y2_r1 = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 1, false, st);
        defer _ = mlx.mlx_array_free(y2_r1);
        const y2_r2 = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_r2);
        if (!(try verifyArraysBitExactBf16("wave3 S2_REUSE=2 vs base0", y2_r2, y2_base0, g_pairs * k_dim))) ok = false;
        if (!(try verifyArraysBitExactBf16("wave3 S2_REUSE=2 vs reuse1", y2_r2, y2_r1, g_pairs * k_dim))) ok = false;
        for (0..4) |_| {
            const y2_rep = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            defer _ = mlx.mlx_array_free(y2_rep);
            if (!(try verifyArraysBitExactBf16("wave3 S2_REUSE=2 repeat", y2_rep, y2_r2, g_pairs * k_dim))) ok = false;
        }

        // 40x warm GPU microbench.
        const warmup_iters: usize = 5;
        const bench_iters: usize = 40;

        for (0..warmup_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const t_s1_b0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_base_ms = (nowMs() - t_s1_b0) / @as(f64, @floatFromInt(bench_iters));

        for (0..warmup_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const t_s1_r0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_reuse_ms = (nowMs() - t_s1_r0) / @as(f64, @floatFromInt(bench_iters));

        for (0..warmup_iters) |_| {
            const o = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 1, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const t_s2_r1 = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 1, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_r1_ms = (nowMs() - t_s2_r1) / @as(f64, @floatFromInt(bench_iters));

        for (0..warmup_iters) |_| {
            const o = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const t_s2_r2 = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x2_bf, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_r2_ms = (nowMs() - t_s2_r2) / @as(f64, @floatFromInt(bench_iters));

        const base_40l = (s1_base_ms + s2_r1_ms) * 40.0;
        const opt_40l = (s1_reuse_ms + s2_r2_ms) * 40.0;
        std.debug.print(
            "[wave3-moe-reuse] M={d} pairs={d} | S1 base={d:.4}ms reuse={d:.4}ms (40L: {d:.2} -> {d:.2}ms, max_abs={e:.2}) | S2 r1={d:.4}ms r2={d:.4}ms (40L: {d:.2} -> {d:.2}ms, 0-ULP) | 40L total: {d:.2} -> {d:.2}ms (delta={d:.2}ms)\n",
            .{
                m_cur, g_pairs,
                s1_base_ms, s1_reuse_ms, s1_base_ms * 40.0, s1_reuse_ms * 40.0, d1.max_abs,
                s2_r1_ms, s2_r2_ms, s2_r1_ms * 40.0, s2_r2_ms * 40.0,
                base_40l, opt_40l, opt_40l - base_40l,
            },
        );
    }

    if (!ok) return error.ParityTestFailed;
}
/// Wave 5 HINT4L grouped Reg-LUT V2 MoE parity (S1 fused SwiGLU+H256+sorted & S2 deterministic int32 scatter,
/// 4x 0-ULP repeat determinism, cos > 0.9999, max_abs < 1e-2) and 40x warm GPU microbenchmark at Qwen4-35B-A3B
/// dims (E=256, topk=8, K=2048, I=512, M=48, 64, 80).
pub fn runWave5MoeGrpV2Parity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const Stats = struct { max_abs: f64, cos: f64 };
    const cmpFlat = struct {
        fn run(a: mlx.mlx_array, b: mlx.mlx_array, n: usize, dt: mlx.mlx_dtype) !Stats {
            try mlx.check(mlx.mlx_array_eval(a));
            try mlx.check(mlx.mlx_array_eval(b));
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..n) |i| {
                const av = arrays.outAt(a, dt, i);
                const bv = arrays.outAt(b, dt, i);
                const d = @abs(av - bv);
                if (d > max_abs) max_abs = d;
                dot_ab += av * bv;
                na += av * av;
                nb_v += bv * bv;
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    const cmpSortedRows = struct {
        fn run(sorted_a: mlx.mlx_array, ref_b: mlx.mlx_array, sp_arr: mlx.mlx_array, total_p: usize, cols: usize, dt: mlx.mlx_dtype) !Stats {
            try mlx.check(mlx.mlx_array_eval(sorted_a));
            try mlx.check(mlx.mlx_array_eval(ref_b));
            try mlx.check(mlx.mlx_array_eval(sp_arr));
            const sp_ptr = mlx.mlx_array_data_uint32(sp_arr) orelse return error.NoHostData;
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..total_p) |p_idx| {
                const orig_p: usize = @intCast(sp_ptr[p_idx]);
                const row_a = p_idx * cols;
                const row_b = orig_p * cols;
                for (0..cols) |c_idx| {
                    const av = arrays.outAt(sorted_a, dt, row_a + c_idx);
                    const bv = arrays.outAt(ref_b, dt, row_b + c_idx);
                    const d = @abs(av - bv);
                    if (d > max_abs) max_abs = d;
                    dot_ab += av * bv;
                    na += av * av;
                    nb_v += bv * bv;
                }
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    // 1. Edge-case parity: E=16, M=24 (cnt=1..38 -> multi-chunk p_cnt > 8), partial-TG N_S2=516 (516%64=4), with & without shared.
    {
        var prng_e = std.Random.DefaultPrng.init(0x55A7_0001);
        const rng_e = prng_e.random();
        const e_small: usize = 16;
        const m_small: usize = 24;
        const pairs_small: usize = m_small * topk;
        const odd_n2: usize = 516;

        const w1_s = try makeHint4MoeBank(e_small, n_s1, k_dim, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w1_s.w);
            _ = mlx.mlx_array_free(w1_s.ms);
            _ = mlx.mlx_array_free(w1_s.ws);
            _ = mlx.mlx_array_free(w1_s.q_ref);
            alloc.free(w1_s.host_q);
        }
        const w2_s = try makeHint4MoeBank(e_small, odd_n2, inter, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w2_s.w);
            _ = mlx.mlx_array_free(w2_s.ms);
            _ = mlx.mlx_array_free(w2_s.ws);
            _ = mlx.mlx_array_free(w2_s.q_ref);
            alloc.free(w2_s.host_q);
        }

        const inds_e = try alloc.alloc(u32, pairs_small);
        defer alloc.free(inds_e);
        const sc_e = try alloc.alloc(f32, pairs_small);
        defer alloc.free(sc_e);
        var idx_e: usize = 0;
        const target_cnts = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 25, 33, 38 };
        for (target_cnts, 0..) |cnt_e, ex_i| {
            for (0..cnt_e) |_| {
                inds_e[idx_e] = @intCast(ex_i);
                sc_e[idx_e] = 0.05 + 0.01 * @as(f32, @floatFromInt(idx_e % 11));
                idx_e += 1;
            }
        }
        const inds_e_arr = mlx.mlx_array_new_data(inds_e.ptr, &[_]c_int{@intCast(pairs_small)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_e_arr);
        const sc_e_f32 = mlx.mlx_array_new_data(sc_e.ptr, &[_]c_int{@intCast(pairs_small)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc_e_f32);
        var sc_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_e_bf);
        try mlx.check(mlx.mlx_astype(&sc_e_bf, sc_e_f32, .bfloat16, st));

        var grp_e = try hint8_moe_fused.moeGroupSmallM(inds_e_arr, @intCast(pairs_small), @intCast(e_small), st);
        defer grp_e.deinit();

        const x1_e_buf = try alloc.alloc(f32, m_small * k_dim);
        defer alloc.free(x1_e_buf);
        for (x1_e_buf) |*v| v.* = 0.03 * (rng_e.float(f32) * 2.0 - 1.0);
        const x1_e_f32 = mlx.mlx_array_new_data(x1_e_buf.ptr, &[_]c_int{ @intCast(m_small), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_e_f32);
        var x1_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_e_bf);
        try mlx.check(mlx.mlx_astype(&x1_e_bf, x1_e_f32, .bfloat16, st));

        const sh_e_buf = try alloc.alloc(f32, m_small * odd_n2);
        defer alloc.free(sh_e_buf);
        for (sh_e_buf) |*v| v.* = 0.05 * (rng_e.float(f32) * 2.0 - 1.0);
        const sh_e_f32 = mlx.mlx_array_new_data(sh_e_buf.ptr, &[_]c_int{ @intCast(m_small), @intCast(odd_n2) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_e_f32);
        var sh_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_e_bf);
        try mlx.check(mlx.mlx_astype(&sh_e_bf, sh_e_f32, .bfloat16, st));

        const gt_e_buf = try alloc.alloc(f32, m_small);
        defer alloc.free(gt_e_buf);
        for (gt_e_buf) |*v| v.* = rng_e.float(f32) * 2.0 - 1.0;
        const gt_e_f32 = mlx.mlx_array_new_data(gt_e_buf.ptr, &[_]c_int{@intCast(m_small)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_e_f32);
        var gt_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_e_bf);
        try mlx.check(mlx.mlx_astype(&gt_e_bf, gt_e_f32, .bfloat16, st));

        const y1_ref = try groupedWithReuse(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, null, @intCast(pairs_small), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);

        const act_v2 = try groupedS1SwigluRotRegLut(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, @intCast(pairs_small), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_v2);
        const s1_edge = try cmpSortedRows(act_v2, act_ref, grp_e.sorted_pair, pairs_small, inter, .bfloat16);
        if (s1_edge.max_abs > 1e-2 or s1_edge.cos < 0.9999) {
            std.debug.print("[wave5-edge] S1 FAIL max_abs={e:.3} cos={d:.6}\n", .{ s1_edge.max_abs, s1_edge.cos });
            ok = false;
        }
        for (0..4) |_| {
            const act_rep = try groupedS1SwigluRotRegLut(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, @intCast(pairs_small), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(act_rep);
            if (!(try verifyArraysBitExactBf16("wave5 edge S1 repeat", act_rep, act_v2, pairs_small * inter))) ok = false;
        }

        const y2_p_ref = try groupedWithReuse(act_ref, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y2_p_ref);
        const out_ref = try hint8_moe_fused.moeSumTopKWithShared(y2_p_ref, sh_e_bf, gt_e_bf, @intCast(m_small), @intCast(odd_n2), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref);
        const out_v2 = try groupedS2RegLutDet5WithShared(act_v2, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, sh_e_bf, gt_e_bf, @intCast(m_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_v2);
        const s2_edge = try cmpFlat(out_v2, out_ref, m_small * odd_n2, .bfloat16);
        if (s2_edge.max_abs > 1e-2 or s2_edge.cos < 0.9999) {
            std.debug.print("[wave5-edge] S2+shared FAIL max_abs={e:.3} cos={d:.6}\n", .{ s2_edge.max_abs, s2_edge.cos });
            ok = false;
        }
        for (0..4) |_| {
            const out_rep = try groupedS2RegLutDet5WithShared(act_v2, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, sh_e_bf, gt_e_bf, @intCast(m_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(out_rep);
            if (!(try verifyArraysBitExactBf16("wave5 edge S2 repeat", out_rep, out_v2, m_small * odd_n2))) ok = false;
        }
        std.debug.print("[wave5-edge] E=16 cnt=1..38 tailN=516 S1(max={e:.2},cos={d:.6}) S2+sh(max={e:.2},cos={d:.6}) 4x-0ULP=ok\n", .{
            s1_edge.max_abs, s1_edge.cos, s2_edge.max_abs, s2_edge.cos,
        });
    }

    // 2. Qwen4-35B-A3B full dims: E=256, topk=8, K=2048, I=512, M=48, 64, 80.
    var prng = std.Random.DefaultPrng.init(0x55A7_BEEF_1234_5678);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    try mlx.check(mlx.mlx_eval(w_ev_v));
    _ = mlx.mlx_vector_array_free(w_ev_v);

    for ([_]usize{ 48, 64, 80 }) |m_cur| {
        const g_pairs = m_cur * topk;
        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_cur, topk, n_exp, 0x5500 + m_cur);

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp.deinit();

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const sh_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(sh_buf);
        for (sh_buf) |*v| v.* = 0.03 * (rng.float(f32) * 2.0 - 1.0);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

        const gt_buf = try alloc.alloc(f32, m_cur);
        defer alloc.free(gt_buf);
        for (gt_buf) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(m_cur)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        var gt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_bf);
        try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));

        const in_ev = [_]mlx.mlx_array{ x1_bf, sh_bf, gt_bf, scores_bf, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        try mlx.check(mlx.mlx_eval(in_ev_v));
        _ = mlx.mlx_vector_array_free(in_ev_v);

        const n_act_ptr = mlx.mlx_array_data_uint32(grp.num_active) orelse return error.NoHostData;
        const n_act: usize = @intCast(n_act_ptr[0]);

        // (a) Stage 1 parity & 4x 0-ULP repeat
        const y1_ref = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);

        const act_v2 = try groupedS1SwigluRotRegLut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_v2);
        const st1 = try cmpSortedRows(act_v2, act_ref, grp.sorted_pair, g_pairs, inter, .bfloat16);
        if (st1.max_abs > 1e-2 or st1.cos < 0.9999) {
            std.debug.print("[wave5-parity] M={d} S1 FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st1.max_abs, st1.cos });
            ok = false;
        }
        for (0..4) |_| {
            const act_rep = try groupedS1SwigluRotRegLut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(act_rep);
            if (!(try verifyArraysBitExactBf16("wave5 S1 repeat", act_rep, act_v2, g_pairs * inter))) ok = false;
        }

        // (b) Stage 2 parity (plain & with_shared) & 4x 0-ULP repeat
        const y2_p_ref = try groupedWithReuse(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_p_ref);
        const out_plain_ref = try hint8_moe_fused.moeSumTopK(y2_p_ref, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_plain_ref);
        const out_plain_v2 = try groupedS2RegLutDet5(act_v2, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_plain_v2);
        const st2 = try cmpFlat(out_plain_v2, out_plain_ref, m_cur * k_dim, .bfloat16);
        if (st2.max_abs > 1e-2 or st2.cos < 0.9999) {
            std.debug.print("[wave5-parity] M={d} S2 plain FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st2.max_abs, st2.cos });
            ok = false;
        }
        for (0..4) |_| {
            const rep2 = try groupedS2RegLutDet5(act_v2, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep2);
            if (!(try verifyArraysBitExactBf16("wave5 S2 plain repeat", rep2, out_plain_v2, m_cur * k_dim))) ok = false;
        }

        const out_sh_ref = try hint8_moe_fused.moeSumTopKWithShared(y2_p_ref, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_sh_ref);
        const out_sh_v2 = try groupedS2RegLutDet5WithShared(act_v2, w_dn, ms_dn, ws_dn, &grp, scores_bf, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_sh_v2);
        const st2_sh = try cmpFlat(out_sh_v2, out_sh_ref, m_cur * k_dim, .bfloat16);
        if (st2_sh.max_abs > 1e-2 or st2_sh.cos < 0.9999) {
            std.debug.print("[wave5-parity] M={d} S2+shared FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st2_sh.max_abs, st2_sh.cos });
            ok = false;
        }
        for (0..4) |_| {
            const rep2s = try groupedS2RegLutDet5WithShared(act_v2, w_dn, ms_dn, ws_dn, &grp, scores_bf, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep2s);
            if (!(try verifyArraysBitExactBf16("wave5 S2+shared repeat", rep2s, out_sh_v2, m_cur * k_dim))) ok = false;
        }

        // (c) 40x warm GPU microbench: old (S1+swq+S2+sum_shared) vs v2 (S1_reglut_swrot + S2_reglut_det5_shared).
        const warmup_iters: usize = 5;
        const bench_iters: usize = 40;

        for (0..warmup_iters) |_| {
            const y1_w = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
            const y2_w = try groupedWithReuse(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            const o_w = try hint8_moe_fused.moeSumTopKWithShared(y2_w, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_w));
            _ = mlx.mlx_array_free(y1_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
            _ = mlx.mlx_array_free(o_w);
        }
        const t_old0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
            const y2_b = try groupedWithReuse(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            const o_b = try hint8_moe_fused.moeSumTopKWithShared(y2_b, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_b));
            _ = mlx.mlx_array_free(y1_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
            _ = mlx.mlx_array_free(o_b);
        }
        const old_1l_ms = (nowMs() - t_old0) / @as(f64, @floatFromInt(bench_iters));

        for (0..warmup_iters) |_| {
            const a_w = try groupedS1SwigluRotRegLut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const o_w = try groupedS2RegLutDet5WithShared(a_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_w));
            _ = mlx.mlx_array_free(a_w);
            _ = mlx.mlx_array_free(o_w);
        }
        const t_v2_0 = nowMs();
        for (0..bench_iters) |_| {
            const a_b = try groupedS1SwigluRotRegLut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const o_b = try groupedS2RegLutDet5WithShared(a_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_b));
            _ = mlx.mlx_array_free(a_b);
            _ = mlx.mlx_array_free(o_b);
        }
        const v2_1l_ms = (nowMs() - t_v2_0) / @as(f64, @floatFromInt(bench_iters));

        // Individual V2 stage timings for telemetry
        const t_v2_s1_0 = nowMs();
        for (0..bench_iters) |_| {
            const a_b = try groupedS1SwigluRotRegLut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(a_b));
            _ = mlx.mlx_array_free(a_b);
        }
        const v2_s1_ms = (nowMs() - t_v2_s1_0) / @as(f64, @floatFromInt(bench_iters));

        const t_v2_s2_0 = nowMs();
        for (0..bench_iters) |_| {
            const o_b = try groupedS2RegLutDet5WithShared(act_v2, w_dn, ms_dn, ws_dn, &grp, scores_bf, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_b));
            _ = mlx.mlx_array_free(o_b);
        }
        const v2_s2_ms = (nowMs() - t_v2_s2_0) / @as(f64, @floatFromInt(bench_iters));

        // Active expert weight bytes per layer: S1 = n_act * 1024 * (1024 + 64 + 32), S2 = n_act * 2048 * (256 + 16 + 8)
        const s1_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(n_s1)) * @as(f64, @floatFromInt((k_dim / 2) + nb_s1 * 8 + nb_s1 * 4));
        const s2_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(k_dim)) * @as(f64, @floatFromInt((inter / 2) + nb_s2 * 8 + nb_s2 * 4));
        const tot_w_bytes: f64 = s1_w_bytes + s2_w_bytes;
        const old_40l = old_1l_ms * 40.0;
        const v2_40l = v2_1l_ms * 40.0;
        const s1_gbps = (s1_w_bytes / 1e9) / (v2_s1_ms / 1e3);
        const s2_gbps = (s2_w_bytes / 1e9) / (v2_s2_ms / 1e3);
        const tot_gbps = (tot_w_bytes / 1e9) / (v2_1l_ms / 1e3);

        std.debug.print(
            "[wave5-moe-grp-v2] M={d} pairs={d} act={d} | S1(max={e:.2},cos={d:.6}) S2(max={e:.2},cos={d:.6}) S2+sh(max={e:.2},cos={d:.6}) 4x-0ULP=ok | 40L: old={d:.2}ms -> v2={d:.2}ms (delta={d:.2}ms, {d:.1} GB/s) | v2_S1={d:.2}ms ({d:.1} GB/s) v2_S2_det5={d:.2}ms ({d:.1} GB/s)\n",
            .{
                m_cur, g_pairs, n_act,
                st1.max_abs, st1.cos, st2.max_abs, st2.cos, st2_sh.max_abs, st2_sh.cos,
                old_40l, v2_40l, v2_40l - old_40l, tot_gbps,
                v2_s1_ms * 40.0, s1_gbps, v2_s2_ms * 40.0, s2_gbps,
            },
        );
    }

    try runWave6MoeM17RegLutParity(st);
    if (!ok) return error.ParityTestFailed;
}
/// Wave 6 MODE 17 Reg-LUT parity (`H4_S1_REUSE=2` sorted/unsorted + `H4_S2_REUSE=3` sorted-X/unsorted,
/// 4x 0-ULP repeat exact, cos > 0.9999, max_abs < 1e-3) and 40L warm GPU microbenchmark vs existing MODE 17
/// on edge cases (`E=16`, `cnt=1..38`, `N=516` and odd `N=515`) and Qwen4-35B-A3B dims (`M=48, 64, 80`).
pub fn runWave6MoeM17RegLutParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const Stats = struct { max_abs: f64, cos: f64 };
    const cmpFlat = struct {
        fn run(a: mlx.mlx_array, b: mlx.mlx_array, n: usize, dt: mlx.mlx_dtype) !Stats {
            try mlx.check(mlx.mlx_array_eval(a));
            try mlx.check(mlx.mlx_array_eval(b));
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..n) |i| {
                const av = arrays.outAt(a, dt, i);
                const bv = arrays.outAt(b, dt, i);
                const d = @abs(av - bv);
                if (d > max_abs) max_abs = d;
                dot_ab += av * bv;
                na += av * av;
                nb_v += bv * bv;
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    const cmpSortedRows = struct {
        fn run(sorted_a: mlx.mlx_array, ref_b: mlx.mlx_array, sp_arr: mlx.mlx_array, total_p: usize, cols: usize, dt: mlx.mlx_dtype) !Stats {
            try mlx.check(mlx.mlx_array_eval(sorted_a));
            try mlx.check(mlx.mlx_array_eval(ref_b));
            try mlx.check(mlx.mlx_array_eval(sp_arr));
            const sp_ptr = mlx.mlx_array_data_uint32(sp_arr) orelse return error.NoHostData;
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..total_p) |p_idx| {
                const orig_p: usize = @intCast(sp_ptr[p_idx]);
                const row_a = p_idx * cols;
                const row_b = orig_p * cols;
                for (0..cols) |c_idx| {
                    const av = arrays.outAt(sorted_a, dt, row_a + c_idx);
                    const bv = arrays.outAt(ref_b, dt, row_b + c_idx);
                    const d = @abs(av - bv);
                    if (d > max_abs) max_abs = d;
                    dot_ab += av * bv;
                    na += av * av;
                    nb_v += bv * bv;
                }
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    // 1. Edge-case parity: E=16, M=24 (cnt=1..38), tail N_S2=516 (even) and odd N_S2=515 (scalar fallback).
    {
        var prng_e = std.Random.DefaultPrng.init(0x66A7_0001);
        const rng_e = prng_e.random();
        const e_small: usize = 16;
        const m_small: usize = 24;
        const pairs_small: usize = m_small * topk;
        const even_n2: usize = 516;
        const odd_n2: usize = 515;

        const w1_s = try makeHint4MoeBank(e_small, n_s1, k_dim, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w1_s.w);
            _ = mlx.mlx_array_free(w1_s.ms);
            _ = mlx.mlx_array_free(w1_s.ws);
            _ = mlx.mlx_array_free(w1_s.q_ref);
            alloc.free(w1_s.host_q);
        }
        const w2_s = try makeHint4MoeBank(e_small, even_n2, inter, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w2_s.w);
            _ = mlx.mlx_array_free(w2_s.ms);
            _ = mlx.mlx_array_free(w2_s.ws);
            _ = mlx.mlx_array_free(w2_s.q_ref);
            alloc.free(w2_s.host_q);
        }
        const w2_odd = try makeHint4MoeBank(e_small, odd_n2, inter, 16, 16, &prng_e);
        defer {
            _ = mlx.mlx_array_free(w2_odd.w);
            _ = mlx.mlx_array_free(w2_odd.ms);
            _ = mlx.mlx_array_free(w2_odd.ws);
            _ = mlx.mlx_array_free(w2_odd.q_ref);
            alloc.free(w2_odd.host_q);
        }

        const inds_e = try alloc.alloc(u32, pairs_small);
        defer alloc.free(inds_e);
        const sc_e = try alloc.alloc(f32, pairs_small);
        defer alloc.free(sc_e);
        var idx_e: usize = 0;
        const target_cnts = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 25, 33, 38 };
        for (target_cnts, 0..) |cnt_e, ex_i| {
            for (0..cnt_e) |_| {
                inds_e[idx_e] = @intCast(ex_i);
                sc_e[idx_e] = 0.05 + 0.01 * @as(f32, @floatFromInt(idx_e % 11));
                idx_e += 1;
            }
        }
        const inds_e_arr = mlx.mlx_array_new_data(inds_e.ptr, &[_]c_int{@intCast(pairs_small)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_e_arr);
        const sc_e_f32 = mlx.mlx_array_new_data(sc_e.ptr, &[_]c_int{@intCast(pairs_small)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc_e_f32);
        var sc_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_e_bf);
        try mlx.check(mlx.mlx_astype(&sc_e_bf, sc_e_f32, .bfloat16, st));

        var grp_e = try hint8_moe_fused.moeGroupSmallM(inds_e_arr, @intCast(pairs_small), @intCast(e_small), st);
        defer grp_e.deinit();

        const x1_e_buf = try alloc.alloc(f32, m_small * k_dim);
        defer alloc.free(x1_e_buf);
        for (x1_e_buf) |*v| v.* = 0.02 * (rng_e.float(f32) * 2.0 - 1.0);
        const x1_e_f32 = mlx.mlx_array_new_data(x1_e_buf.ptr, &[_]c_int{ @intCast(m_small), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_e_f32);
        var x1_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_e_bf);
        try mlx.check(mlx.mlx_astype(&x1_e_bf, x1_e_f32, .bfloat16, st));

        const sh_e_buf = try alloc.alloc(f32, m_small * even_n2);
        defer alloc.free(sh_e_buf);
        for (sh_e_buf) |*v| v.* = 0.03 * (rng_e.float(f32) * 2.0 - 1.0);
        const sh_e_f32 = mlx.mlx_array_new_data(sh_e_buf.ptr, &[_]c_int{ @intCast(m_small), @intCast(even_n2) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_e_f32);
        var sh_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_e_bf);
        try mlx.check(mlx.mlx_astype(&sh_e_bf, sh_e_f32, .bfloat16, st));

        const gt_e_buf = try alloc.alloc(f32, m_small);
        defer alloc.free(gt_e_buf);
        for (gt_e_buf) |*v| v.* = rng_e.float(f32) * 2.0 - 1.0;
        const gt_e_f32 = mlx.mlx_array_new_data(gt_e_buf.ptr, &[_]c_int{@intCast(m_small)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_e_f32);
        var gt_e_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_e_bf);
        try mlx.check(mlx.mlx_astype(&gt_e_bf, gt_e_f32, .bfloat16, st));

        const y1_ref_f32 = try groupedWithReuse(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, null, @intCast(pairs_small), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .float32, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_ref_f32);
        const y1_rl_f32 = try moeGroupedGemvM17RegLutS1Sorted(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, @intCast(pairs_small), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .float32, st);
        defer _ = mlx.mlx_array_free(y1_rl_f32);
        const s1_e_f32 = try cmpSortedRows(y1_rl_f32, y1_ref_f32, grp_e.sorted_pair, pairs_small, n_s1, .float32);
        if (s1_e_f32.max_abs > 1e-4 or s1_e_f32.cos < 0.99999) {
            std.debug.print("[wave6-edge] S1(f32) FAIL max_abs={e:.3} cos={d:.6}\n", .{ s1_e_f32.max_abs, s1_e_f32.cos });
            ok = false;
        }

        const y1_ref = try groupedWithReuse(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, null, @intCast(pairs_small), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);
        const y2_ref_f32 = try groupedWithReuse(act_ref, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(even_n2), @intCast(inter), @intCast(topk), false, 16, .float32, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_ref_f32);
        const y2_ref = try groupedWithReuse(act_ref, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(even_n2), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_ref);
        const out_ref = try hint8_moe_fused.moeSumTopKWithShared(y2_ref, sh_e_bf, gt_e_bf, @intCast(m_small), @intCast(even_n2), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref);

        const y1_rl = try moeGroupedGemvM17RegLutS1Sorted(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, @intCast(pairs_small), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y1_rl);
        const act_rl = try hint8_moe_fused.swigluRotHint8(y1_rl, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_rl);
        const y2_rl_f32 = try moeGroupedGemvM17RegLutS2SortedX(act_rl, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(even_n2), @intCast(inter), @intCast(topk), .float32, st);
        defer _ = mlx.mlx_array_free(y2_rl_f32);
        const s2_e_f32 = try cmpFlat(y2_rl_f32, y2_ref_f32, pairs_small * even_n2, .float32);
        if (s2_e_f32.max_abs > 1e-4 or s2_e_f32.cos < 0.99999) {
            std.debug.print("[wave6-edge] S2(f32) FAIL max_abs={e:.3} cos={d:.6}\n", .{ s2_e_f32.max_abs, s2_e_f32.cos });
            ok = false;
        }
        const y2_rl = try moeGroupedGemvM17RegLutS2SortedX(act_rl, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(even_n2), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_rl);
        const out_rl = try hint8_moe_fused.moeSumTopKWithShared(y2_rl, sh_e_bf, gt_e_bf, @intCast(m_small), @intCast(even_n2), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_rl);

        const out_edge = try cmpFlat(out_rl, out_ref, m_small * even_n2, .bfloat16);
        if (out_edge.max_abs > 1e-3 or out_edge.cos < 0.9999) {
            std.debug.print("[wave6-edge] full(N=516) FAIL max_abs={e:.3} cos={d:.6}\n", .{ out_edge.max_abs, out_edge.cos });
            ok = false;
        }
        for (0..4) |_| {
            const y1_rep = try moeGroupedGemvM17RegLutS1Sorted(x1_e_bf, w1_s.w, w1_s.ms, w1_s.ws, &grp_e, @intCast(pairs_small), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(y1_rep);
            if (!(try verifyArraysBitExactBf16("wave6 edge S1 repeat", y1_rep, y1_rl, pairs_small * n_s1))) ok = false;
            const y2_rep = try moeGroupedGemvM17RegLutS2SortedX(act_rl, w2_s.w, w2_s.ms, w2_s.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(even_n2), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(y2_rep);
            if (!(try verifyArraysBitExactBf16("wave6 edge S2 repeat", y2_rep, y2_rl, pairs_small * even_n2))) ok = false;
        }

        // Odd N=515 scalar store fallback check
        const y2_odd_ref = try groupedWithReuse(act_ref, w2_odd.w, w2_odd.ms, w2_odd.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 1, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_odd_ref);
        const y2_odd_rl = try moeGroupedGemvM17RegLutS2SortedX(act_rl, w2_odd.w, w2_odd.ms, w2_odd.ws, &grp_e, sc_e_bf, @intCast(pairs_small), @intCast(odd_n2), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_odd_rl);
        const odd_edge = try cmpFlat(y2_odd_rl, y2_odd_ref, pairs_small * odd_n2, .bfloat16);
        if (odd_edge.max_abs > 1e-3 or odd_edge.cos < 0.9999) {
            std.debug.print("[wave6-edge] S2(odd N=515) FAIL max_abs={e:.3} cos={d:.6}\n", .{ odd_edge.max_abs, odd_edge.cos });
            ok = false;
        }
        std.debug.print("[wave6-edge] E=16 cnt=1..38 S1_f32(max={e:.2},cos={d:.6}) S2_f32(max={e:.2},cos={d:.6}) full516(max={e:.2},cos={d:.6}) odd515(max={e:.2},cos={d:.6}) 4x-0ULP=ok\n", .{
            s1_e_f32.max_abs, s1_e_f32.cos, s2_e_f32.max_abs, s2_e_f32.cos, out_edge.max_abs, out_edge.cos, odd_edge.max_abs, odd_edge.cos,
        });
    }

    // 2. Full Qwen4-35B-A3B dims: E=256, topk=8, K=2048, I=512, M=48, 64, 80.
    var prng = std.Random.DefaultPrng.init(0x66A7_BEEF_1234_5678);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    try mlx.check(mlx.mlx_eval(w_ev_v));
    _ = mlx.mlx_vector_array_free(w_ev_v);

    for ([_]usize{ 48, 64, 80 }) |m_cur| {
        const g_pairs = m_cur * topk;
        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_cur, topk, n_exp, 0x6600 + m_cur);

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp.deinit();

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const sh_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(sh_buf);
        for (sh_buf) |*v| v.* = 0.03 * (rng.float(f32) * 2.0 - 1.0);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

        const gt_buf = try alloc.alloc(f32, m_cur);
        defer alloc.free(gt_buf);
        for (gt_buf) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(m_cur)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        var gt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_bf);
        try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));

        const in_ev = [_]mlx.mlx_array{ x1_bf, sh_bf, gt_bf, scores_bf, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        try mlx.check(mlx.mlx_eval(in_ev_v));
        _ = mlx.mlx_vector_array_free(in_ev_v);

        const n_act_ptr = mlx.mlx_array_data_uint32(grp.num_active) orelse return error.NoHostData;
        const n_act: usize = @intCast(n_act_ptr[0]);

        // Reference MODE 17 ("old")
        const y1_ref_f32 = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .float32, true, 1, 0, true, st);
        defer _ = mlx.mlx_array_free(y1_ref_f32);
        const y1_rl_f32 = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .float32, st);
        defer _ = mlx.mlx_array_free(y1_rl_f32);
        const st1_f32 = try cmpSortedRows(y1_rl_f32, y1_ref_f32, grp.sorted_pair, g_pairs, n_s1, .float32);
        if (st1_f32.max_abs > 1e-4 or st1_f32.cos < 0.99999) {
            std.debug.print("[wave6-parity] M={d} S1(f32) FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st1_f32.max_abs, st1_f32.cos });
            ok = false;
        }

        const y1_ref = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);
        const y2_ref_f32 = try groupedWithReuse(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .float32, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_ref_f32);
        const y2_ref = try groupedWithReuse(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_ref);
        const out_ref = try hint8_moe_fused.moeSumTopKWithShared(y2_ref, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref);

        // Candidate m17_reglut (sorted S1 -> swigluRotHint8 -> sorted-X S2[it=2 & it=4] -> sumTopKWithShared)
        const y1_rl = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y1_rl);
        const act_rl = try hint8_moe_fused.swigluRotHint8(y1_rl, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_rl);
        const y2_rl_f32 = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .float32, true, 2, 5, st);
        defer _ = mlx.mlx_array_free(y2_rl_f32);
        const st2_f32 = try cmpFlat(y2_rl_f32, y2_ref_f32, g_pairs * k_dim, .float32);
        if (st2_f32.max_abs > 1e-4 or st2_f32.cos < 0.99999) {
            std.debug.print("[wave6-parity] M={d} S2(f32,it=2) FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st2_f32.max_abs, st2_f32.cos });
            ok = false;
        }
        const y2_rl4_f32 = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .float32, true, 4, 5, st);
        defer _ = mlx.mlx_array_free(y2_rl4_f32);
        const st2_4_f32 = try cmpFlat(y2_rl4_f32, y2_ref_f32, g_pairs * k_dim, .float32);
        if (st2_4_f32.max_abs > 1e-4 or st2_4_f32.cos < 0.99999) {
            std.debug.print("[wave6-parity] M={d} S2(f32,it=4) FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st2_4_f32.max_abs, st2_4_f32.cos });
            ok = false;
        }
        const y2_rl = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 5, st);
        defer _ = mlx.mlx_array_free(y2_rl);
        const y2_rl4 = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 4, 5, st);
        defer _ = mlx.mlx_array_free(y2_rl4);
        if (!(try verifyArraysBitExactBf16("wave7 S2 it=4 vs it=2", y2_rl4, y2_rl, g_pairs * k_dim))) ok = false;
        const out_rl = try hint8_moe_fused.moeSumTopKWithShared(y2_rl, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_rl);

        const st2 = try cmpFlat(y2_rl, y2_ref, g_pairs * k_dim, .bfloat16);
        if (st2.max_abs > 1e-3 or st2.cos < 0.9999) {
            std.debug.print("[wave6-parity] M={d} S2 FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st2.max_abs, st2.cos });
            ok = false;
        }
        const st_out = try cmpFlat(out_rl, out_ref, m_cur * k_dim, .bfloat16);
        if (st_out.max_abs > 1e-3 or st_out.cos < 0.9999) {
            std.debug.print("[wave6-parity] M={d} full+shared FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st_out.max_abs, st_out.cos });
            ok = false;
        }
        // Unsorted variants 6 & 4 parity check
        const y1_u = try groupedWithVariant(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .float32, true, 1, 6, st);
        defer _ = mlx.mlx_array_free(y1_u);
        const st1_u = try cmpFlat(y1_u, y1_ref_f32, g_pairs * n_s1, .float32);
        if (st1_u.max_abs > 1e-4 or st1_u.cos < 0.99999) {
            std.debug.print("[wave6-parity] M={d} S1_unsorted FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st1_u.max_abs, st1_u.cos });
            ok = false;
        }
        const y2_u = try groupedWithVariant(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 4, st);
        defer _ = mlx.mlx_array_free(y2_u);
        const st2_u = try cmpFlat(y2_u, y2_ref, g_pairs * k_dim, .bfloat16);
        if (st2_u.max_abs > 1e-3 or st2_u.cos < 0.9999) {
            std.debug.print("[wave6-parity] M={d} S2_unsorted FAIL max_abs={e:.3} cos={d:.6}\n", .{ m_cur, st2_u.max_abs, st2_u.cos });
            ok = false;
        }
        // 4x 0-ULP repeat determinism
        for (0..4) |_| {
            const r1 = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r1);
            if (!(try verifyArraysBitExactBf16("wave6 S1 repeat", r1, y1_rl, g_pairs * n_s1))) ok = false;
            const r2 = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 5, st);
            defer _ = mlx.mlx_array_free(r2);
            if (!(try verifyArraysBitExactBf16("wave6 S2(it=2) repeat", r2, y2_rl, g_pairs * k_dim))) ok = false;
            const r2_4 = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 4, 5, st);
            defer _ = mlx.mlx_array_free(r2_4);
            if (!(try verifyArraysBitExactBf16("wave6 S2(it=4) repeat", r2_4, y2_rl4, g_pairs * k_dim))) ok = false;
            const ro = try hint8_moe_fused.moeSumTopKWithShared(r2, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(ro);
            if (!(try verifyArraysBitExactBf16("wave6 full repeat", ro, out_rl, m_cur * k_dim))) ok = false;
        }

        // 40L warm GPU microbenchmarks: full old vs m17_reglut(it=2) vs m17_reglut(it=4) + individual S1 and S2(it=2,4)
        const warmup_iters: usize = 5;
        const bench_iters: usize = 40;

        for (0..warmup_iters) |_| {
            const y1_w = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
            const y2_w = try groupedWithReuse(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            const o_w = try hint8_moe_fused.moeSumTopKWithShared(y2_w, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_w));
            _ = mlx.mlx_array_free(y1_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
            _ = mlx.mlx_array_free(o_w);
        }
        const t_old0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
            const y2_b = try groupedWithReuse(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            const o_b = try hint8_moe_fused.moeSumTopKWithShared(y2_b, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_b));
            _ = mlx.mlx_array_free(y1_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
            _ = mlx.mlx_array_free(o_b);
        }
        const old_1l_ms = (nowMs() - t_old0) / @as(f64, @floatFromInt(bench_iters));

        for (0..warmup_iters) |_| {
            const y1_w = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
            const y2_w = try groupedWithVariant(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 5, st);
            const o_w = try hint8_moe_fused.moeSumTopKWithShared(y2_w, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_w));
            _ = mlx.mlx_array_free(y1_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
            _ = mlx.mlx_array_free(o_w);
        }
        const t_rl0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
            const y2_b = try groupedWithVariant(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 5, st);
            const o_b = try hint8_moe_fused.moeSumTopKWithShared(y2_b, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_b));
            _ = mlx.mlx_array_free(y1_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
            _ = mlx.mlx_array_free(o_b);
        }
        const rl_1l_ms = (nowMs() - t_rl0) / @as(f64, @floatFromInt(bench_iters));

        for (0..warmup_iters) |_| {
            const y1_w = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
            const y2_w = try groupedWithVariant(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 4, 5, st);
            const o_w = try hint8_moe_fused.moeSumTopKWithShared(y2_w, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_w));
            _ = mlx.mlx_array_free(y1_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
            _ = mlx.mlx_array_free(o_w);
        }
        const t_rl4_0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
            const y2_b = try groupedWithVariant(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 4, 5, st);
            const o_b = try hint8_moe_fused.moeSumTopKWithShared(y2_b, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o_b));
            _ = mlx.mlx_array_free(y1_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
            _ = mlx.mlx_array_free(o_b);
        }
        const rl4_1l_ms = (nowMs() - t_rl4_0) / @as(f64, @floatFromInt(bench_iters));

        // Individual stage timings: S1_old vs S1_rl, S2_old vs S2_rl(it=2) vs S2_rl(it=4)
        const t_s1_old0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, true, st);
            try mlx.check(mlx.mlx_array_eval(y1_b));
            _ = mlx.mlx_array_free(y1_b);
        }
        const s1_old_1l = (nowMs() - t_s1_old0) / @as(f64, @floatFromInt(bench_iters));

        const t_s1_rl0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try moeGroupedGemvM17RegLutS1Sorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(y1_b));
            _ = mlx.mlx_array_free(y1_b);
        }
        const s1_rl_1l = (nowMs() - t_s1_rl0) / @as(f64, @floatFromInt(bench_iters));

        const t_s2_old0 = nowMs();
        for (0..bench_iters) |_| {
            const y2_b = try groupedWithReuse(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            try mlx.check(mlx.mlx_array_eval(y2_b));
            _ = mlx.mlx_array_free(y2_b);
        }
        const s2_old_1l = (nowMs() - t_s2_old0) / @as(f64, @floatFromInt(bench_iters));

        const t_s2_rl0 = nowMs();
        for (0..bench_iters) |_| {
            const y2_b = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 5, st);
            try mlx.check(mlx.mlx_array_eval(y2_b));
            _ = mlx.mlx_array_free(y2_b);
        }
        const s2_rl_1l = (nowMs() - t_s2_rl0) / @as(f64, @floatFromInt(bench_iters));

        const t_s2_rl4_0 = nowMs();
        for (0..bench_iters) |_| {
            const y2_b = try groupedWithVariant(act_rl, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 4, 5, st);
            try mlx.check(mlx.mlx_array_eval(y2_b));
            _ = mlx.mlx_array_free(y2_b);
        }
        const s2_rl4_1l = (nowMs() - t_s2_rl4_0) / @as(f64, @floatFromInt(bench_iters));

        const s1_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(n_s1)) * @as(f64, @floatFromInt((k_dim / 2) + nb_s1 * 8 + nb_s1 * 4));
        const s2_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(k_dim)) * @as(f64, @floatFromInt((inter / 2) + nb_s2 * 8 + nb_s2 * 4));
        const tot_w_bytes: f64 = s1_w_bytes + s2_w_bytes;
        const old_40l = old_1l_ms * 40.0;
        const rl_40l = rl_1l_ms * 40.0;
        const rl4_40l = rl4_1l_ms * 40.0;
        const old_gbps = (tot_w_bytes / 1e9) / (old_1l_ms / 1e3);
        const rl_gbps = (tot_w_bytes / 1e9) / (rl_1l_ms / 1e3);
        const rl4_gbps = (tot_w_bytes / 1e9) / (rl4_1l_ms / 1e3);
        const s1_old_gbps = (s1_w_bytes / 1e9) / (s1_old_1l / 1e3);
        const s1_rl_gbps = (s1_w_bytes / 1e9) / (s1_rl_1l / 1e3);
        const s2_old_gbps = (s2_w_bytes / 1e9) / (s2_old_1l / 1e3);
        const s2_rl_gbps = (s2_w_bytes / 1e9) / (s2_rl_1l / 1e3);
        const s2_rl4_gbps = (s2_w_bytes / 1e9) / (s2_rl4_1l / 1e3);

        std.debug.print(
            "[wave6-m17-reglut] M={d} pairs={d} act={d} | S1_f32(max={e:.2},cos={d:.6}) S2_f32(max={e:.2},cos={d:.6}) full(max={e:.2},cos={d:.6}) 4x-0ULP=ok | 40L: old={d:.2}ms ({d:.1} GB/s) -> it2={d:.2}ms ({d:.1} GB/s, d={d:.2}ms) / it4={d:.2}ms ({d:.1} GB/s, d={d:.2}ms) | S1: {d:.2}ms ({d:.1} GB/s) -> {d:.2}ms ({d:.1} GB/s) | S2: {d:.2}ms ({d:.1} GB/s) -> it2={d:.2}ms ({d:.1} GB/s) / it4={d:.2}ms ({d:.1} GB/s)\n",
            .{
                m_cur, g_pairs, n_act,
                st1_f32.max_abs, st1_f32.cos, st2_f32.max_abs, st2_f32.cos, st_out.max_abs, st_out.cos,
                old_40l, old_gbps, rl_40l, rl_gbps, rl_40l - old_40l, rl4_40l, rl4_gbps, rl4_40l - old_40l,
                s1_old_1l * 40.0, s1_old_gbps, s1_rl_1l * 40.0, s1_rl_gbps,
                s2_old_1l * 40.0, s2_old_gbps, s2_rl_1l * 40.0, s2_rl_gbps, s2_rl4_1l * 40.0, s2_rl4_gbps,
            },
        );
    }

    if (!ok) return error.ParityTestFailed;
}
/// Wave 8A Constant-LUT MODE 17 salvage parity and 40L warm GPU benchmark on BOTH uniform and Zipf-skewed (`cnt=1..25`)
/// routing at Qwen4-35B-A3B dims (`M=64, E=256, topk=8, K=2048, I=512`):
///   1. 0-ULP bit-exact parity of `moeGroupedGemvM17S2Coalesced` & `moeGroupedGemvM17S2SortedInOut` vs baseline `H4_S2_REUSE=2`
///   2. `cos >= 0.9999` + 4x 0-ULP repeat exactness of `moeGroupedGemvM17S1SwigluSorted` -> `rotateHint8` vs baseline `S1` -> `swigluRotHint8`
///   3. 40L warm timing: `baseline (S1+swigluRot+S2)` vs `coalesced-S2-only` vs `S1-SwiGLU+rot+S2-coalesced` (uniform & Zipf)
pub fn runWave8AConstLutSalvageParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const m_cur: usize = 64;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const g_pairs: usize = m_cur * topk;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const Stats = struct { max_abs: f64, cos: f64 };
    const cmpSortedRows = struct {
        fn run(sorted_a: mlx.mlx_array, ref_b: mlx.mlx_array, sp_arr: mlx.mlx_array, total_p: usize, cols: usize, dt: mlx.mlx_dtype) !Stats {
            const ev = [_]mlx.mlx_array{ sorted_a, ref_b, sp_arr };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            const sp_ptr = mlx.mlx_array_data_uint32(sp_arr) orelse return error.NoHostData;
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..total_p) |p_idx| {
                const orig_p: usize = @intCast(sp_ptr[p_idx]);
                const row_a = p_idx * cols;
                const row_b = orig_p * cols;
                for (0..cols) |c_idx| {
                    const av = arrays.outAt(sorted_a, dt, row_a + c_idx);
                    const bv = arrays.outAt(ref_b, dt, row_b + c_idx);
                    const d = @abs(av - bv);
                    if (d > max_abs) max_abs = d;
                    dot_ab += av * bv;
                    na += av * av;
                    nb_v += bv * bv;
                }
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    const verifySortedBitExactBf16 = struct {
        fn run(tag: []const u8, sorted_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, sp_arr: mlx.mlx_array, total_p: usize, cols: usize) !bool {
            const ev = [_]mlx.mlx_array{ sorted_arr, ref_arr, sp_arr };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            const pg = mlx.mlx_array_data_bfloat16(sorted_arr) orelse return error.NoHostData;
            const pr = mlx.mlx_array_data_bfloat16(ref_arr) orelse return error.NoHostData;
            const sp_ptr = mlx.mlx_array_data_uint32(sp_arr) orelse return error.NoHostData;
            var mm: usize = 0;
            for (0..total_p) |p_idx| {
                const orig_p: usize = @intCast(sp_ptr[p_idx]);
                const row_g = p_idx * cols;
                const row_r = orig_p * cols;
                for (0..cols) |c_idx| {
                    if (pg[row_g + c_idx] != pr[row_r + c_idx]) {
                        if (mm == 0) {
                            std.debug.print("{s}: 0-ULP mismatch p={d} orig_p={d} c={d} got=0x{x:0>4} ref=0x{x:0>4}\n", .{
                                tag, p_idx, orig_p, c_idx, pg[row_g + c_idx], pr[row_r + c_idx],
                            });
                        }
                        mm += 1;
                    }
                }
            }
            if (mm != 0) {
                std.debug.print("{s}: total mismatches={d}\n", .{ tag, mm });
                return false;
            }
            return true;
        }
    }.run;

    var prng = std.Random.DefaultPrng.init(0x8A01_C057_1070_5A17);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
    defer alloc.free(x1_buf);
    for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
    const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x1_f32);
    var x1_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1_bf);
    try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn, x1_bf };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    defer _ = mlx.mlx_vector_array_free(w_ev_v);
    try mlx.check(mlx.mlx_eval(w_ev_v));

    const ModeSpec = struct { name: []const u8, zipf: bool };
    const modes = [_]ModeSpec{
        .{ .name = "uniform", .zipf = false },
        .{ .name = "zipf", .zipf = true },
    };

    for (modes) |mode| {
        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);

        if (!mode.zipf) {
            fillRouting(inds_buf, scores_buf, m_cur, topk, n_exp, 0x8A01_0064);
        } else {
            // Zipf-skewed routing across 153 active experts (cnt = 1..25, exact sum = 512, distinct experts per token).
            const hot_cnts = [_]usize{ 25, 21, 18, 16, 14, 13, 12, 11, 10, 10, 9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 6, 6 };
            var flat_ex: [g_pairs]u32 = undefined;
            var pos: usize = 0;
            var ex_ord: usize = 0;
            for (hot_cnts) |cnt| {
                const ex_id: u32 = @intCast((ex_ord * 73 + 17) % n_exp);
                ex_ord += 1;
                for (0..cnt) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
            const tiers = [_][2]usize{ .{ 8, 5 }, .{ 12, 4 }, .{ 18, 3 }, .{ 40, 2 }, .{ 53, 1 } };
            for (tiers) |tier| {
                for (0..tier[0]) |_| {
                    const ex_id: u32 = @intCast((ex_ord * 73 + 17) % n_exp);
                    ex_ord += 1;
                    for (0..tier[1]) |_| {
                        flat_ex[pos] = ex_id;
                        pos += 1;
                    }
                }
            }
            std.debug.assert(pos == g_pairs);
            for (0..g_pairs) |idx| {
                const tok = idx % m_cur;
                const slot = idx / m_cur;
                inds_buf[tok * topk + slot] = flat_ex[idx];
            }
            for (0..m_cur) |tok| {
                var ssum: f32 = 0.0;
                for (0..topk) |slot| {
                    const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                    scores_buf[tok * topk + slot] = sv;
                    ssum += sv;
                }
                for (0..topk) |slot| {
                    scores_buf[tok * topk + slot] /= ssum;
                }
            }
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp.deinit();

        const in_ev = [_]mlx.mlx_array{ scores_bf, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        defer _ = mlx.mlx_vector_array_free(in_ev_v);
        try mlx.check(mlx.mlx_eval(in_ev_v));

        const n_act_ptr = mlx.mlx_array_data_uint32(grp.num_active) orelse return error.NoHostData;
        const n_act: usize = @intCast(n_act_ptr[0]);

        // Baseline: Constant-LUT MODE 17 S1 (H4_S1_REUSE=0) -> swigluRotHint8 -> S2 (H4_S2_REUSE=2, S2_ITERS=2)
        const y1_ref = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);
        const y2_ref = try groupedWithReuse(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
        defer _ = mlx.mlx_array_free(y2_ref);

        // (1) Coalesced S2 (H4_S2_OUT_SORTED=1, H4_S2_SORTED_X=0): 0-ULP bit-exact vs baseline S2 reindexed by sorted_pair
        const y2_coal = try moeGroupedGemvM17S2Coalesced(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_coal);
        if (!(try verifySortedBitExactBf16("wave8a S2Coalesced vs baseline", y2_coal, y2_ref, grp.sorted_pair, g_pairs, k_dim))) ok = false;

        // Also verify S2SortedInOut (H4_S2_OUT_SORTED=1, H4_S2_SORTED_X=1) is 0-ULP bit-exact vs S2Coalesced on identical sorted input
        var act_ref_sorted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_ref_sorted);
        try mlx.check(mlx.mlx_take_axis(&act_ref_sorted, act_ref, grp.sorted_pair, 0, st));
        const y2_sio_ref = try moeGroupedGemvM17S2SortedInOut(act_ref_sorted, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_sio_ref);
        if (!(try verifyArraysBitExactBf16("wave8a S2SortedInOut vs S2Coalesced", y2_sio_ref, y2_coal, g_pairs * k_dim))) ok = false;

        // (2) S1 SwiGLU sorted -> rotateHint8 -> S2SortedInOut: cos >= 0.9999 + 4x 0-ULP repeat exactness
        const act_sw = try moeGroupedGemvM17S1SwigluSorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_sw);
        const act_rot_s = try hint8_gemv.rotateHint8(act_sw, 256, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_rot_s);
        const y2_full = try moeGroupedGemvM17S2SortedInOut(act_rot_s, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_full);

        const st_act = try cmpSortedRows(act_rot_s, act_ref, grp.sorted_pair, g_pairs, inter, .bfloat16);
        if (st_act.cos < 0.9999 or st_act.max_abs > 1e-2) {
            std.debug.print("[wave8a-parity] {s} S1-SwiGLU+rot FAIL max_abs={e:.3} cos={d:.6}\n", .{ mode.name, st_act.max_abs, st_act.cos });
            ok = false;
        }
        const st_y2 = try cmpSortedRows(y2_full, y2_ref, grp.sorted_pair, g_pairs, k_dim, .bfloat16);
        if (st_y2.cos < 0.9999 or st_y2.max_abs > 1e-2) {
            std.debug.print("[wave8a-parity] {s} full-pipe FAIL max_abs={e:.3} cos={d:.6}\n", .{ mode.name, st_y2.max_abs, st_y2.cos });
            ok = false;
        }

        // 4x 0-ULP repeat determinism checks
        for (0..4) |_| {
            const rep_sw = try moeGroupedGemvM17S1SwigluSorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_sw);
            if (!(try verifyArraysBitExactBf16("wave8a S1SwigluSorted repeat", rep_sw, act_sw, g_pairs * inter))) ok = false;

            const rep_rot = try hint8_gemv.rotateHint8(rep_sw, 256, .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_rot);
            if (!(try verifyArraysBitExactBf16("wave8a rotateHint8 repeat", rep_rot, act_rot_s, g_pairs * inter))) ok = false;

            const rep_c2 = try moeGroupedGemvM17S2Coalesced(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_c2);
            if (!(try verifyArraysBitExactBf16("wave8a S2Coalesced repeat", rep_c2, y2_coal, g_pairs * k_dim))) ok = false;

            const rep_sio = try moeGroupedGemvM17S2SortedInOut(rep_rot, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_sio);
            if (!(try verifyArraysBitExactBf16("wave8a S2SortedInOut repeat", rep_sio, y2_full, g_pairs * k_dim))) ok = false;
        }

        // (3) 40L warm timing comparison: baseline vs coalesced-S2-only vs S1-SwiGLU+rot+S2-coalesced (+ per-stage breakdown)
        const warmup_iters: usize = 5;
        const bench_iters: usize = 40;

        // Arm 0: baseline (S1 + swigluRotHint8 + S2)
        for (0..warmup_iters) |_| {
            const y1_w = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
            const y2_w = try groupedWithReuse(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            try mlx.check(mlx.mlx_array_eval(y2_w));
            _ = mlx.mlx_array_free(y1_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
        }
        const t_base0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
            const y2_b = try groupedWithReuse(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            try mlx.check(mlx.mlx_array_eval(y2_b));
            _ = mlx.mlx_array_free(y1_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
        }
        const base_1l_ms = (nowMs() - t_base0) / @as(f64, @floatFromInt(bench_iters));

        // Arm 1: coalesced-S2-only (S1 + swigluRotHint8 + S2Coalesced)
        for (0..warmup_iters) |_| {
            const y1_w = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
            const y2_w = try moeGroupedGemvM17S2Coalesced(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(y2_w));
            _ = mlx.mlx_array_free(y1_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
        }
        const t_coal0 = nowMs();
        for (0..bench_iters) |_| {
            const y1_b = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
            const y2_b = try moeGroupedGemvM17S2Coalesced(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(y2_b));
            _ = mlx.mlx_array_free(y1_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
        }
        const coal_1l_ms = (nowMs() - t_coal0) / @as(f64, @floatFromInt(bench_iters));

        // Arm 2: S1-SwiGLU+rot+S2-coalesced (S1SwigluSorted + rotateHint8 + S2SortedInOut)
        for (0..warmup_iters) |_| {
            const sw_w = try moeGroupedGemvM17S1SwigluSorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const ar_w = try hint8_gemv.rotateHint8(sw_w, 256, .bfloat16, st);
            const y2_w = try moeGroupedGemvM17S2SortedInOut(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(y2_w));
            _ = mlx.mlx_array_free(sw_w);
            _ = mlx.mlx_array_free(ar_w);
            _ = mlx.mlx_array_free(y2_w);
        }
        const t_full0 = nowMs();
        for (0..bench_iters) |_| {
            const sw_b = try moeGroupedGemvM17S1SwigluSorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            const ar_b = try hint8_gemv.rotateHint8(sw_b, 256, .bfloat16, st);
            const y2_b = try moeGroupedGemvM17S2SortedInOut(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(y2_b));
            _ = mlx.mlx_array_free(sw_b);
            _ = mlx.mlx_array_free(ar_b);
            _ = mlx.mlx_array_free(y2_b);
        }
        const full_1l_ms = (nowMs() - t_full0) / @as(f64, @floatFromInt(bench_iters));

        // Individual stage 40L warm timings
        const t_s1b0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_base_1l = (nowMs() - t_s1b0) / @as(f64, @floatFromInt(bench_iters));

        const t_s1sw0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try moeGroupedGemvM17S1SwigluSorted(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_sw_1l = (nowMs() - t_s1sw0) / @as(f64, @floatFromInt(bench_iters));

        const t_swr0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const swrot_1l = (nowMs() - t_swr0) / @as(f64, @floatFromInt(bench_iters));

        const t_rot0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try hint8_gemv.rotateHint8(act_sw, 256, .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const rot_1l = (nowMs() - t_rot0) / @as(f64, @floatFromInt(bench_iters));

        const t_s2b0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, 16, .bfloat16, true, 2, 2, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_base_1l = (nowMs() - t_s2b0) / @as(f64, @floatFromInt(bench_iters));

        const t_s2c0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try moeGroupedGemvM17S2Coalesced(act_ref, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_coal_1l = (nowMs() - t_s2c0) / @as(f64, @floatFromInt(bench_iters));

        const t_s2s0 = nowMs();
        for (0..bench_iters) |_| {
            const o = try moeGroupedGemvM17S2SortedInOut(act_rot_s, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_sio_1l = (nowMs() - t_s2s0) / @as(f64, @floatFromInt(bench_iters));

        const s1_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(n_s1)) * @as(f64, @floatFromInt((k_dim / 2) + nb_s1 * 8 + nb_s1 * 4));
        const s2_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(k_dim)) * @as(f64, @floatFromInt((inter / 2) + nb_s2 * 8 + nb_s2 * 4));
        const tot_w_bytes: f64 = s1_w_bytes + s2_w_bytes;
        const base_40l = base_1l_ms * 40.0;
        const coal_40l = coal_1l_ms * 40.0;
        const full_40l = full_1l_ms * 40.0;

        std.debug.print(
            "[wave8a-constlut] {s} M={d} pairs={d} act={d} | S2_coal=0ULP S2_sio=0ULP S1_sw+rot(max={e:.2},cos={d:.6}) full(max={e:.2},cos={d:.6}) 4x-0ULP={s} | 40L: base={d:.2}ms ({d:.1} GB/s) -> coalS2={d:.2}ms ({d:.1} GB/s, d={d:.2}ms) -> swS1+rot+sioS2={d:.2}ms ({d:.1} GB/s, d={d:.2}ms)\n",
            .{
                mode.name, m_cur, g_pairs, n_act,
                st_act.max_abs, st_act.cos, st_y2.max_abs, st_y2.cos,
                @as([]const u8, if (ok) "ok" else "FAIL"),
                base_40l, (tot_w_bytes / 1e9) / (base_1l_ms / 1e3),
                coal_40l, (tot_w_bytes / 1e9) / (coal_1l_ms / 1e3), coal_40l - base_40l,
                full_40l, (tot_w_bytes / 1e9) / (full_1l_ms / 1e3), full_40l - base_40l,
            },
        );
        std.debug.print(
            "[wave8a-stages] {s} 40L: S1 {d:.2}ms ({d:.1} GB/s) -> S1_sw {d:.2}ms ({d:.1} GB/s) | swRot {d:.2}ms -> rot {d:.2}ms | S2 {d:.2}ms ({d:.1} GB/s) -> S2_coal {d:.2}ms ({d:.1} GB/s) -> S2_sio {d:.2}ms ({d:.1} GB/s)\n",
            .{
                mode.name,
                s1_base_1l * 40.0, (s1_w_bytes / 1e9) / (s1_base_1l / 1e3),
                s1_sw_1l * 40.0, (s1_w_bytes / 1e9) / (s1_sw_1l / 1e3),
                swrot_1l * 40.0, rot_1l * 40.0,
                s2_base_1l * 40.0, (s2_w_bytes / 1e9) / (s2_base_1l / 1e3),
                s2_coal_1l * 40.0, (s2_w_bytes / 1e9) / (s2_coal_1l / 1e3),
                s2_sio_1l * 40.0, (s2_w_bytes / 1e9) / (s2_sio_1l / 1e3),
            },
        );
    }

    if (!ok) return error.ParityTestFailed;
}
/// Wave-10C parity, 0-ULP determinism, and 40-layer Zipf GPU microbench at `M = 64, 128, 256` for:
///   1. `TNX_H4L_S1_FIX57=1` (1-pass `cnt=5..7` Stage-1 fix) -> 0-ULP bit-exact vs baseline S1.
///   2. `S1_OUT_SORTED -> swigluRotHint8 -> S2_SORTED_IN_OUT -> moeSumTopKInv` (`MLX_SERVE_QWEN4_MOE_S12_SORTED=1`)
///      with and without `FIX57=1` -> 0-ULP bit-exact vs baseline S1+S2+moeSumTopK, plus 4x repeat 0-ULP check.
pub fn runWave10MoeFix57SortedParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer setH4lS1Fix57Override(null);

    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const verifySortedBitExactBf16 = struct {
        fn run(tag: []const u8, sorted_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, sp_arr: mlx.mlx_array, total_p: usize, cols: usize) !bool {
            const ev = [_]mlx.mlx_array{ sorted_arr, ref_arr, sp_arr };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            const pg = mlx.mlx_array_data_bfloat16(sorted_arr) orelse return error.NoHostData;
            const pr = mlx.mlx_array_data_bfloat16(ref_arr) orelse return error.NoHostData;
            const sp_ptr = mlx.mlx_array_data_uint32(sp_arr) orelse return error.NoHostData;
            var mm: usize = 0;
            for (0..total_p) |p_idx| {
                const orig_p: usize = @intCast(sp_ptr[p_idx]);
                const row_g = p_idx * cols;
                const row_r = orig_p * cols;
                for (0..cols) |c_idx| {
                    if (pg[row_g + c_idx] != pr[row_r + c_idx]) {
                        if (mm == 0) {
                            std.debug.print("{s}: 0-ULP mismatch p={d} orig_p={d} c={d} got=0x{x:0>4} ref=0x{x:0>4}\n", .{
                                tag, p_idx, orig_p, c_idx, pg[row_g + c_idx], pr[row_r + c_idx],
                            });
                        }
                        mm += 1;
                    }
                }
            }
            if (mm != 0) {
                std.debug.print("{s}: total mismatches={d}\n", .{ tag, mm });
                return false;
            }
            return true;
        }
    }.run;

    var prng = std.Random.DefaultPrng.init(0x10C0_F157_5087_1234);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    defer _ = mlx.mlx_vector_array_free(w_ev_v);
    try mlx.check(mlx.mlx_eval(w_ev_v));

    const MCase = struct { m_cur: usize, target_act: usize };
    const cases = [_]MCase{
        .{ .m_cur = 64, .target_act = 153 },
        .{ .m_cur = 128, .target_act = 192 },
        .{ .m_cur = 256, .target_act = 224 },
    };

    for (cases) |mc| {
        const m_cur = mc.m_cur;
        const g_pairs = m_cur * topk;

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        // Deterministic Zipf expert counts summing to g_pairs, with every cnt <= m_cur (distinct experts per token)
        // and rich coverage of cnt % 8 in {5, 6, 7}.
        const counts = try alloc.alloc(usize, mc.target_act);
        defer alloc.free(counts);
        var w_sum: f64 = 0.0;
        for (0..mc.target_act) |i| {
            w_sum += 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 0.85);
        }
        var cur_sum: usize = 0;
        for (0..mc.target_act) |i| {
            const wi = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 0.85);
            const raw_c: usize = @intFromFloat(@round(@as(f64, @floatFromInt(g_pairs)) * wi / w_sum));
            const c_clamped = @max(@as(usize, 1), @min(m_cur, raw_c));
            counts[i] = c_clamped;
            cur_sum += c_clamped;
        }
        while (cur_sum < g_pairs) {
            for (0..mc.target_act) |i| {
                if (cur_sum >= g_pairs) break;
                if (counts[i] < m_cur) {
                    counts[i] += 1;
                    cur_sum += 1;
                }
            }
        }
        while (cur_sum > g_pairs) {
            var rev: usize = mc.target_act;
            while (rev > 0 and cur_sum > g_pairs) {
                rev -= 1;
                if (counts[rev] > 1) {
                    counts[rev] -= 1;
                    cur_sum -= 1;
                }
            }
        }
        var n_fix57_exp: usize = 0;
        for (counts) |cnt| {
            const rem8 = cnt & 7;
            if (rem8 >= 5) n_fix57_exp += 1;
        }

        const flat_ex = try alloc.alloc(u32, g_pairs);
        defer alloc.free(flat_ex);
        var pos: usize = 0;
        for (counts, 0..) |cnt, ex_ord| {
            const ex_id: u32 = @intCast((ex_ord * 73 + 17) % n_exp);
            for (0..cnt) |_| {
                flat_ex[pos] = ex_id;
                pos += 1;
            }
        }
        std.debug.assert(pos == g_pairs);

        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        for (0..g_pairs) |idx| {
            const tok = idx % m_cur;
            const slot = idx / m_cur;
            inds_buf[tok * topk + slot] = flat_ex[idx];
        }
        for (0..m_cur) |tok| {
            var ssum: f32 = 0.0;
            for (0..topk) |slot| {
                const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                scores_buf[tok * topk + slot] = sv;
                ssum += sv;
            }
            for (0..topk) |slot| {
                scores_buf[tok * topk + slot] /= ssum;
            }
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp = try moeGroupSmallM2048WithInv(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp.deinit();

        const in_ev = [_]mlx.mlx_array{ x1_bf, scores_bf, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, grp.inv_pair };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        defer _ = mlx.mlx_vector_array_free(in_ev_v);
        try mlx.check(mlx.mlx_eval(in_ev_v));

        const n_act_ptr = mlx.mlx_array_data_uint32(grp.num_active) orelse return error.NoHostData;
        const n_act: usize = @intCast(n_act_ptr[0]);

        // Reference: Baseline S1 (FIX57=0, unsorted) -> swigluRotHint8 -> S2Coalesced -> moeSumTopKInv
        setH4lS1Fix57Override(false);
        const y1_base = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_base);
        const act_base = try hint8_moe_fused.swigluRotHint8(y1_base, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_base);
        const y2_base_s = try moeGroupedGemvM17S2Coalesced(act_base, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_base_s);
        const out_base = try hint8_moe_fused.moeSumTopKInv(y2_base_s, grp.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_base);

        // (1) FIX57=1 S1 unsorted vs baseline S1: 0-ULP bit-exact!
        setH4lS1Fix57Override(true);
        const y1_fix57 = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
        defer _ = mlx.mlx_array_free(y1_fix57);
        if (!(try verifyArraysBitExactBf16("wave10c S1 FIX57 vs base", y1_fix57, y1_base, g_pairs * n_s1))) ok = false;

        // (2) S1SortedOut (FIX57=0) vs baseline S1: 0-ULP bit-exact per sorted_pair!
        setH4lS1Fix57Override(false);
        const y1_s0 = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y1_s0);
        if (!(try verifySortedBitExactBf16("wave10c S1SortedOut(FIX57=0) vs base", y1_s0, y1_base, grp.sorted_pair, g_pairs, n_s1))) ok = false;

        // (3) S1SortedOut (FIX57=1) -> swigluRotHint8 -> S2SortedInOut -> moeSumTopKInv: 0-ULP bit-exact end-to-end!
        setH4lS1Fix57Override(true);
        const y1_s1 = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y1_s1);
        if (!(try verifyArraysBitExactBf16("wave10c S1SortedOut FIX57=1 vs FIX57=0", y1_s1, y1_s0, g_pairs * n_s1))) ok = false;
        const act_s1 = try hint8_moe_fused.swigluRotHint8(y1_s1, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_s1);
        const y2_s1 = try moeGroupedGemvM17S2SortedInOut(act_s1, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_s1);
        if (!(try verifyArraysBitExactBf16("wave10c S2SortedInOut vs S2Coalesced", y2_s1, y2_base_s, g_pairs * k_dim))) ok = false;
        const out_s1 = try hint8_moe_fused.moeSumTopKInv(y2_s1, grp.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_s1);
        if (!(try verifyArraysBitExactBf16("wave10c full S12_SORTED+FIX57 vs base", out_s1, out_base, m_cur * k_dim))) ok = false;

        // 4x 0-ULP repeat determinism check
        for (0..4) |_| {
            const rep_y1 = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_y1);
            const rep_act = try hint8_moe_fused.swigluRotHint8(rep_y1, .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_act);
            const rep_y2 = try moeGroupedGemvM17S2SortedInOut(rep_act, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_y2);
            const rep_out = try hint8_moe_fused.moeSumTopKInv(rep_y2, grp.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(rep_out);
            if (!(try verifyArraysBitExactBf16("wave10c repeat", rep_out, out_s1, m_cur * k_dim))) ok = false;
        }

        // 40-layer warm Zipf benchmark:
        //   Arm 0: base (S1 unsorted FIX57=0 + swigluRot + S2Coalesced + sumInv)
        //   Arm 1: fix57 (S1 unsorted FIX57=1 + swigluRot + S2Coalesced + sumInv)
        //   Arm 2: s12_sorted (S1SortedOut FIX57=0 + swigluRot + S2SortedInOut + sumInv)
        //   Arm 3: s12_sorted+fix57 (S1SortedOut FIX57=1 + swigluRot + S2SortedInOut + sumInv)
        const warmup_iters: usize = 5;
        const bench_iters: usize = 40;
        var arm_ms: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
        for (0..4) |arm| {
            const use_fix57 = (arm == 1 or arm == 3);
            const use_s12 = (arm == 2 or arm == 3);
            setH4lS1Fix57Override(use_fix57);
            for (0..warmup_iters) |_| {
                const y1_w = if (use_s12)
                    try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st)
                else
                    try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
                const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
                const y2_w = if (use_s12)
                    try moeGroupedGemvM17S2SortedInOut(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st)
                else
                    try moeGroupedGemvM17S2Coalesced(ar_w, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                const o_w = try hint8_moe_fused.moeSumTopKInv(y2_w, grp.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                try mlx.check(mlx.mlx_array_eval(o_w));
                _ = mlx.mlx_array_free(y1_w);
                _ = mlx.mlx_array_free(ar_w);
                _ = mlx.mlx_array_free(y2_w);
                _ = mlx.mlx_array_free(o_w);
            }
            const t0 = nowMs();
            for (0..bench_iters) |_| {
                const y1_b = if (use_s12)
                    try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st)
                else
                    try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
                const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
                const y2_b = if (use_s12)
                    try moeGroupedGemvM17S2SortedInOut(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st)
                else
                    try moeGroupedGemvM17S2Coalesced(ar_b, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                const o_b = try hint8_moe_fused.moeSumTopKInv(y2_b, grp.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                try mlx.check(mlx.mlx_array_eval(o_b));
                _ = mlx.mlx_array_free(y1_b);
                _ = mlx.mlx_array_free(ar_b);
                _ = mlx.mlx_array_free(y2_b);
                _ = mlx.mlx_array_free(o_b);
            }
            arm_ms[arm] = (nowMs() - t0) / @as(f64, @floatFromInt(bench_iters));
        }

        // Per-stage S1/S2 40L warm timings
        setH4lS1Fix57Override(false);
        const t_s1b = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_base_40l = nowMs() - t_s1b;

        setH4lS1Fix57Override(true);
        const t_s1f = nowMs();
        for (0..bench_iters) |_| {
            const o = try groupedWithReuse(x1_bf, w_gu, ms_gu, ws_gu, &grp, null, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), true, 16, .bfloat16, true, 1, 0, false, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_fix57_40l = nowMs() - t_s1f;

        const t_s1sf = nowMs();
        for (0..bench_iters) |_| {
            const o = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s1_sorted_fix57_40l = nowMs() - t_s1sf;

        const t_s2c = nowMs();
        for (0..bench_iters) |_| {
            const o = try moeGroupedGemvM17S2Coalesced(act_base, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_coal_40l = nowMs() - t_s2c;

        const t_s2s = nowMs();
        for (0..bench_iters) |_| {
            const o = try moeGroupedGemvM17S2SortedInOut(act_s1, w_dn, ms_dn, ws_dn, &grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(o);
        }
        const s2_sio_40l = nowMs() - t_s2s;

        const s1_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(n_s1)) * @as(f64, @floatFromInt((k_dim / 2) + nb_s1 * 8 + nb_s1 * 4));
        const s2_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(k_dim)) * @as(f64, @floatFromInt((inter / 2) + nb_s2 * 8 + nb_s2 * 4));
        const tot_w_bytes: f64 = s1_w_bytes + s2_w_bytes;

        std.debug.print(
            "[wave10c-moe] zipf M={d:3} pairs={d:4} act={d:3} fix57_exp={d:2} | 0-ULP={s} | 40L: base={d:.2}ms ({d:.1}GB/s) fix57={d:.2}ms (d={d:.2}ms) s12={d:.2}ms (d={d:.2}ms) s12+fix57={d:.2}ms (d={d:.2}ms, {d:.1}GB/s)\n",
            .{
                m_cur, g_pairs, n_act, n_fix57_exp,
                @as([]const u8, if (ok) "ok" else "FAIL"),
                arm_ms[0] * 40.0, (tot_w_bytes / 1e9) / (arm_ms[0] / 1e3),
                arm_ms[1] * 40.0, (arm_ms[1] - arm_ms[0]) * 40.0,
                arm_ms[2] * 40.0, (arm_ms[2] - arm_ms[0]) * 40.0,
                arm_ms[3] * 40.0, (arm_ms[3] - arm_ms[0]) * 40.0,
                (tot_w_bytes / 1e9) / (arm_ms[3] / 1e3),
            },
        );
        std.debug.print(
            "  [wave10c-stages M={d:3}] 40L: S1_base={d:.2}ms -> S1_fix57={d:.2}ms -> S1_sorted+fix57={d:.2}ms | S2_coal={d:.2}ms -> S2_sio={d:.2}ms\n",
            .{ m_cur, s1_base_40l, s1_fix57_40l, s1_sorted_fix57_40l, s2_coal_40l, s2_sio_40l },
        );
    }

    if (!ok) return error.ParityTestFailed;
}
/// Wave-11 Zero-Matrix-Materialization Weight-Stationary BF16 NAX Hybrid Hot/Cold Zipf MoE
/// parity, edge-case coverage, 4x 0-ULP repeat determinism, and 40-layer pipelined async GPU benchmark (`M = 64, 128, 256, 512`).
pub fn runWave11HybridMoeParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer setH4lS1Fix57Override(null);
    setH4lS1Fix57Override(false);

    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const CmpStats = struct { max_abs: f64, cos: f64 };
    const cmpBf16 = struct {
        fn run(got_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, n_elems: usize) !CmpStats {
            const ev = [_]mlx.mlx_array{ got_arr, ref_arr };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..n_elems) |idx| {
                const av = arrays.outAt(got_arr, .bfloat16, idx);
                const bv = arrays.outAt(ref_arr, .bfloat16, idx);
                if (!std.math.isFinite(av) or !std.math.isFinite(bv)) {
                    return .{ .max_abs = std.math.inf(f64), .cos = 0.0 };
                }
                const d = @abs(av - bv);
                if (d > max_abs) max_abs = d;
                dot_ab += av * bv;
                na += av * av;
                nb_v += bv * bv;
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    var prng = std.Random.DefaultPrng.init(0x1100_BF16_407C_01D5);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    defer _ = mlx.mlx_vector_array_free(w_ev_v);
    try mlx.check(mlx.mlx_eval(w_ev_v));

    // --- Part A: Edge-case parity tests (all-cold, all-hot, multi-tile, P0-2 tail cnt%16!=0 at EOF under T_HOT=1 & hybrid, + cross-encoder stress) ---
    const EdgeSpec = struct {
        name: []const u8,
        m_cur: usize,
        kind: u8, // 0=all-cold, 1=all-hot(16), 2=multi-tile(80), 3=cnt1(128x1), 4=cnt9(16x9), 5=cnt12(8x12), 6=multi73(8x73)
        t_hot: c_int,
        exp_num_hot: u32,
        exp_num_htiles: u32,
        require_exact: bool,
        stress_xenc: bool,
    };
    const edges = [_]EdgeSpec{
        .{ .name = "all-cold(num_hot=0)", .m_cur = 64, .kind = 0, .t_hot = 8, .exp_num_hot = 0, .exp_num_htiles = 0, .require_exact = true, .stress_xenc = false },
        .{ .name = "all-hot(num_hot=num_act)", .m_cur = 64, .kind = 1, .t_hot = 8, .exp_num_hot = 32, .exp_num_htiles = 32, .require_exact = false, .stress_xenc = false },
        .{ .name = "multi-tile(cnt=80>64)", .m_cur = 96, .kind = 2, .t_hot = 8, .exp_num_hot = 17, .exp_num_htiles = 18, .require_exact = false, .stress_xenc = false },
        .{ .name = "pure-hot-tail1(cnt=1,T=1)", .m_cur = 16, .kind = 3, .t_hot = 1, .exp_num_hot = 128, .exp_num_htiles = 128, .require_exact = false, .stress_xenc = false },
        .{ .name = "all-hot-tail9(cnt=9,T=9)", .m_cur = 18, .kind = 4, .t_hot = 9, .exp_num_hot = 16, .exp_num_htiles = 16, .require_exact = false, .stress_xenc = false },
        .{ .name = "all-hot-tail12(cnt=12,T=8)", .m_cur = 12, .kind = 5, .t_hot = 8, .exp_num_hot = 8, .exp_num_htiles = 8, .require_exact = false, .stress_xenc = false },
        .{ .name = "multi73-pure(64+9,T=1)", .m_cur = 73, .kind = 6, .t_hot = 1, .exp_num_hot = 8, .exp_num_htiles = 16, .require_exact = false, .stress_xenc = true },
        .{ .name = "multi73-hyb(64+9,T=8)", .m_cur = 73, .kind = 6, .t_hot = 8, .exp_num_hot = 8, .exp_num_htiles = 16, .require_exact = false, .stress_xenc = true },
    };

    const dev_xenc = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev_xenc);
    const st_xenc = mlx.mlx_stream_new_device(dev_xenc);
    defer _ = mlx.mlx_stream_free(st_xenc);

    for (edges) |ec| {
        var edge_ok = true;
        const m_cur = ec.m_cur;
        const g_pairs = m_cur * topk;

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const sh_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(sh_buf);
        for (sh_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

        const gt_buf = try alloc.alloc(f32, m_cur);
        defer alloc.free(gt_buf);
        for (gt_buf) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(m_cur)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        var gt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_bf);
        try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));

        const flat_ex = try alloc.alloc(u32, g_pairs);
        defer alloc.free(flat_ex);
        var pos: usize = 0;
        if (ec.kind == 0) {
            for (0..128) |ex_ord| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 7) % n_exp);
                for (0..4) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        } else if (ec.kind == 1) {
            for (0..32) |ex_ord| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 7) % n_exp);
                for (0..16) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        } else if (ec.kind == 2) {
            var ex_ord: usize = 0;
            {
                const ex_id: u32 = @intCast((ex_ord * 73 + 11) % n_exp);
                ex_ord += 1;
                for (0..80) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
            for (0..16) |_| {
                const ex_id: u32 = @intCast((ex_ord * 73 + 11) % n_exp);
                ex_ord += 1;
                for (0..16) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
            for (0..108) |_| {
                const ex_id: u32 = @intCast((ex_ord * 73 + 11) % n_exp);
                ex_ord += 1;
                for (0..4) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        } else if (ec.kind == 3) {
            for (0..128) |ex_ord| {
                flat_ex[pos] = @intCast((ex_ord * 53 + 7) % n_exp);
                pos += 1;
            }
        } else if (ec.kind == 4) {
            for (0..16) |ex_ord| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 7) % n_exp);
                for (0..9) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        } else if (ec.kind == 5) {
            for (0..8) |ex_ord| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 7) % n_exp);
                for (0..12) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        } else {
            for (0..8) |ex_ord| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 7) % n_exp);
                for (0..73) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        }
        std.debug.assert(pos == g_pairs);

        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        for (0..g_pairs) |idx| {
            const tok = idx % m_cur;
            const slot = idx / m_cur;
            inds_buf[tok * topk + slot] = flat_ex[idx];
        }
        for (0..m_cur) |tok| {
            var ssum: f32 = 0.0;
            for (0..topk) |slot| {
                const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                scores_buf[tok * topk + slot] = sv;
                ssum += sv;
            }
            for (0..topk) |slot| scores_buf[tok * topk + slot] /= ssum;
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var hgrp = try moeGroupSmallMHybrid(inds_arr, @intCast(g_pairs), @intCast(n_exp), ec.t_hot, st);
        defer hgrp.deinit();

        const ev_g = [_]mlx.mlx_array{ x1_bf, sh_bf, gt_bf, scores_bf, hgrp.grp.active_exp, hgrp.grp.exp_off, hgrp.grp.num_active, hgrp.grp.sorted_pair, hgrp.grp.inv_pair, hgrp.hot_tiles, hgrp.hot_meta };
        const ev_gv = mlx.mlx_vector_array_new_data(&ev_g, ev_g.len);
        defer _ = mlx.mlx_vector_array_free(ev_gv);
        try mlx.check(mlx.mlx_eval(ev_gv));

        const hm_ptr = mlx.mlx_array_data_uint32(hgrp.hot_meta) orelse return error.NoHostData;
        if (hm_ptr[0] != ec.exp_num_hot or hm_ptr[1] != ec.exp_num_htiles) {
            std.debug.print("[wave11-edge] {s} FAIL hot_meta=({d},{d}) expected=({d},{d})\n", .{
                ec.name, hm_ptr[0], hm_ptr[1], ec.exp_num_hot, ec.exp_num_htiles,
            });
            edge_ok = false;
        }
        if (ec.kind == 2 or ec.kind == 6) {
            const exp_rem: u32 = if (ec.kind == 2) 16 else 9;
            const ht_ptr = mlx.mlx_array_data_uint32(hgrp.hot_tiles) orelse return error.NoHostData;
            if (ht_ptr[0] != ht_ptr[4] or ht_ptr[1] != 0 or ht_ptr[2] != 64 or ht_ptr[5] != 64 or ht_ptr[6] != exp_rem) {
                std.debug.print("[wave11-edge] {s} multi-tile desc FAIL t0=({d},{d},{d}) t1=({d},{d},{d})\n", .{
                    ec.name, ht_ptr[0], ht_ptr[1], ht_ptr[2], ht_ptr[4], ht_ptr[5], ht_ptr[6],
                });
                edge_ok = false;
            }
        }

        // Reference S12_SORTED (MODE 17 FIX57=0)
        const y1_ref = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &hgrp.grp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);
        const y2_ref = try moeGroupedGemvM17S2SortedInOut(act_ref, w_dn, ms_dn, ws_dn, &hgrp.grp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_ref);
        const out_ref = try hint8_moe_fused.moeSumTopKInv(y2_ref, hgrp.grp.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref);
        const out_sh_ref = try hint8_moe_fused.moeSumTopKWithSharedInv(y2_ref, hgrp.grp.inv_pair, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_sh_ref);

        // Candidate Wave 11 Hybrid/Pure-Hot (standalone + end-to-end with DEP barriers)
        const s1_hyb = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(s1_hyb.y);
        defer if (s1_hyb.dep) |d| {
            _ = mlx.mlx_array_free(d);
        };
        const act_hyb = try hint8_moe_fused.swigluRotHint8WithDep(s1_hyb.y, s1_hyb.dep, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_hyb);
        const s2_hyb = try moeHybridHotColdStage2(act_hyb, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(s2_hyb.y);
        defer if (s2_hyb.dep) |d| {
            _ = mlx.mlx_array_free(d);
        };
        const out_hyb = try hint8_moe_fused.moeSumTopKInvWithDep(s2_hyb.y, hgrp.grp.inv_pair, s2_hyb.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_hyb);
        const out_sh_hyb = try hint8_moe_fused.moeSumTopKWithSharedInvWithDep(s2_hyb.y, hgrp.grp.inv_pair, s2_hyb.dep, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_sh_hyb);

        if ((ec.t_hot == 1) != (s1_hyb.dep == null) or (ec.t_hot == 1) != (s2_hyb.dep == null)) {
            std.debug.print("[wave11-edge] {s} FAIL dep presence mismatch for T_HOT={d}\n", .{ ec.name, ec.t_hot });
            edge_ok = false;
        }

        if (ec.require_exact) {
            if (!(try verifyArraysBitExactBf16("wave11 all-cold y1", s1_hyb.y, y1_ref, g_pairs * n_s1))) edge_ok = false;
            if (!(try verifyArraysBitExactBf16("wave11 all-cold y2", s2_hyb.y, y2_ref, g_pairs * k_dim))) edge_ok = false;
            if (!(try verifyArraysBitExactBf16("wave11 all-cold out", out_hyb, out_ref, m_cur * k_dim))) edge_ok = false;
            if (!(try verifyArraysBitExactBf16("wave11 all-cold out_sh", out_sh_hyb, out_sh_ref, m_cur * k_dim))) edge_ok = false;
        }
        const st1 = try cmpBf16(s1_hyb.y, y1_ref, g_pairs * n_s1);
        const st2 = try cmpBf16(s2_hyb.y, y2_ref, g_pairs * k_dim);
        const sto = try cmpBf16(out_hyb, out_ref, m_cur * k_dim);
        const stsh = try cmpBf16(out_sh_hyb, out_sh_ref, m_cur * k_dim);
        if (st1.cos < 0.99995 or st1.max_abs > 3e-2 or st2.cos < 0.99995 or st2.max_abs > 3e-2 or sto.cos < 0.99995 or sto.max_abs > 3e-2 or stsh.cos < 0.99995 or stsh.max_abs > 3e-2) {
            std.debug.print("[wave11-edge] {s} FAIL s1(cos={d:.6},max={e:.2}) s2(cos={d:.6},max={e:.2}) out(cos={d:.6},max={e:.2}) sh(cos={d:.6},max={e:.2})\n", .{
                ec.name, st1.cos, st1.max_abs, st2.cos, st2.max_abs, sto.cos, sto.max_abs, stsh.cos, stsh.max_abs,
            });
            edge_ok = false;
        }

        // 4x 0-ULP repeat determinism
        for (0..4) |_| {
            const r_s1 = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_s1.y);
            defer if (r_s1.dep) |d| {
                _ = mlx.mlx_array_free(d);
            };
            const r_act = try hint8_moe_fused.swigluRotHint8WithDep(r_s1.y, r_s1.dep, .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_act);
            const r_s2 = try moeHybridHotColdStage2(r_act, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_s2.y);
            defer if (r_s2.dep) |d| {
                _ = mlx.mlx_array_free(d);
            };
            const r_out = try hint8_moe_fused.moeSumTopKInvWithDep(r_s2.y, hgrp.grp.inv_pair, r_s2.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_out);
            const r_out_sh = try hint8_moe_fused.moeSumTopKWithSharedInvWithDep(r_s2.y, hgrp.grp.inv_pair, r_s2.dep, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_out_sh);
            if (!(try verifyArraysBitExactBf16("wave11 edge repeat", r_out, out_hyb, m_cur * k_dim))) edge_ok = false;
            if (!(try verifyArraysBitExactBf16("wave11 edge sh repeat", r_out_sh, out_sh_hyb, m_cur * k_dim))) edge_ok = false;
        }

        // Cross-encoder / concurrent-stream fence stress pass: force S1(st) -> swiglu(st_xenc) -> S2(st) -> sumTopK(st_xenc) across 16 pipelined launches!
        if (ec.stress_xenc) {
            const n_xenc: usize = 16;
            var xe_outs: [n_xenc]mlx.mlx_array = @splat(.{ .ctx = null });
            var xe_sh_outs: [n_xenc]mlx.mlx_array = @splat(.{ .ctx = null });
            defer {
                for (0..n_xenc) |xi| {
                    if (xe_outs[xi].ctx != null) _ = mlx.mlx_array_free(xe_outs[xi]);
                    if (xe_sh_outs[xi].ctx != null) _ = mlx.mlx_array_free(xe_sh_outs[xi]);
                }
            }
            for (0..n_xenc) |xi| {
                const x_s1 = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                defer _ = mlx.mlx_array_free(x_s1.y);
                defer if (x_s1.dep) |d| {
                    _ = mlx.mlx_array_free(d);
                };
                const x_act = try hint8_moe_fused.swigluRotHint8WithDep(x_s1.y, x_s1.dep, .bfloat16, st_xenc);
                defer _ = mlx.mlx_array_free(x_act);
                const x_s2 = try moeHybridHotColdStage2(x_act, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                defer _ = mlx.mlx_array_free(x_s2.y);
                defer if (x_s2.dep) |d| {
                    _ = mlx.mlx_array_free(d);
                };
                xe_outs[xi] = try hint8_moe_fused.moeSumTopKInvWithDep(x_s2.y, hgrp.grp.inv_pair, x_s2.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st_xenc);
                xe_sh_outs[xi] = try hint8_moe_fused.moeSumTopKWithSharedInvWithDep(x_s2.y, hgrp.grp.inv_pair, x_s2.dep, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st_xenc);
            }
            var xe_all: [n_xenc * 2]mlx.mlx_array = undefined;
            for (0..n_xenc) |xi| {
                xe_all[xi * 2] = xe_outs[xi];
                xe_all[xi * 2 + 1] = xe_sh_outs[xi];
            }
            const xev = mlx.mlx_vector_array_new_data(&xe_all, xe_all.len);
            defer _ = mlx.mlx_vector_array_free(xev);
            try mlx.check(mlx.mlx_eval(xev));
            for (0..n_xenc) |xi| {
                if (!(try verifyArraysBitExactBf16("wave11 xenc stress", xe_outs[xi], out_hyb, m_cur * k_dim))) edge_ok = false;
                if (!(try verifyArraysBitExactBf16("wave11 xenc sh stress", xe_sh_outs[xi], out_sh_hyb, m_cur * k_dim))) edge_ok = false;
            }
        }

        if (!edge_ok) ok = false;
        std.debug.print("[wave11-edge] {s}: hot=({d},{d}) s1(cos={d:.6},max={e:.2}) s2(cos={d:.6},max={e:.2}) out(cos={d:.6},max={e:.2}) 4x-0ULP={s}\n", .{
            ec.name, hm_ptr[0], hm_ptr[1], st1.cos, st1.max_abs, st2.cos, st2.max_abs, sto.cos, sto.max_abs,
            @as([]const u8, if (edge_ok) "ok" else "FAIL"),
        });
    }

    // --- Part B: Zipf M in {64, 128, 256, 512} parity + 4x 0-ULP + 40L pipelined async GPU bench ---
    const MCase = struct { m_cur: usize, target_act: usize };
    const cases = [_]MCase{
        .{ .m_cur = 64, .target_act = 153 },
        .{ .m_cur = 128, .target_act = 192 },
        .{ .m_cur = 256, .target_act = 224 },
        .{ .m_cur = 512, .target_act = 248 },
    };
    const t_hots = [_]c_int{ 1, 4, 8, 9, 12, 16 };

    for (cases) |mc| {
        const m_cur = mc.m_cur;
        const g_pairs = m_cur * topk;

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const counts = try alloc.alloc(usize, mc.target_act);
        defer alloc.free(counts);
        var w_sum: f64 = 0.0;
        for (0..mc.target_act) |i| {
            w_sum += 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 0.85);
        }
        var cur_sum: usize = 0;
        for (0..mc.target_act) |i| {
            const wi = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 0.85);
            const raw_c: usize = @intFromFloat(@round(@as(f64, @floatFromInt(g_pairs)) * wi / w_sum));
            const c_clamped = @max(@as(usize, 1), @min(m_cur, raw_c));
            counts[i] = c_clamped;
            cur_sum += c_clamped;
        }
        while (cur_sum < g_pairs) {
            for (0..mc.target_act) |i| {
                if (cur_sum >= g_pairs) break;
                if (counts[i] < m_cur) {
                    counts[i] += 1;
                    cur_sum += 1;
                }
            }
        }
        while (cur_sum > g_pairs) {
            var rev: usize = mc.target_act;
            while (rev > 0 and cur_sum > g_pairs) {
                rev -= 1;
                if (counts[rev] > 1) {
                    counts[rev] -= 1;
                    cur_sum -= 1;
                }
            }
        }

        const flat_ex = try alloc.alloc(u32, g_pairs);
        defer alloc.free(flat_ex);
        var pos: usize = 0;
        for (counts, 0..) |cnt, ex_ord| {
            const ex_id: u32 = @intCast((ex_ord * 73 + 17) % n_exp);
            for (0..cnt) |_| {
                flat_ex[pos] = ex_id;
                pos += 1;
            }
        }
        std.debug.assert(pos == g_pairs);

        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        for (0..g_pairs) |idx| {
            const tok = idx % m_cur;
            const slot = idx / m_cur;
            inds_buf[tok * topk + slot] = flat_ex[idx];
        }
        for (0..m_cur) |tok| {
            var ssum: f32 = 0.0;
            for (0..topk) |slot| {
                const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                scores_buf[tok * topk + slot] = sv;
                ssum += sv;
            }
            for (0..topk) |slot| scores_buf[tok * topk + slot] /= ssum;
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp_ref = try moeGroupSmallM2048WithInv(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp_ref.deinit();

        const in_ev = [_]mlx.mlx_array{ x1_bf, scores_bf, grp_ref.active_exp, grp_ref.exp_off, grp_ref.num_active, grp_ref.sorted_pair, grp_ref.inv_pair };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        defer _ = mlx.mlx_vector_array_free(in_ev_v);
        try mlx.check(mlx.mlx_eval(in_ev_v));

        const n_act_ptr = mlx.mlx_array_data_uint32(grp_ref.num_active) orelse return error.NoHostData;
        const n_act: usize = @intCast(n_act_ptr[0]);

        // Reference S12_SORTED (FIX57=0)
        const y1_ref = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp_ref, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y1_ref);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);
        const y2_ref = try moeGroupedGemvM17S2SortedInOut(act_ref, w_dn, ms_dn, ws_dn, &grp_ref, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_ref);
        const out_ref = try hint8_moe_fused.moeSumTopKInv(y2_ref, grp_ref.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref);
        try mlx.check(mlx.mlx_array_eval(out_ref));

        // 40-layer pipelined async benchmark: S12_SORTED baseline
        const n_layers: usize = 40;
        const warmup_reps: usize = 2;
        const bench_reps: usize = 3;
        var pipe_outs: [n_layers]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (&pipe_outs) |*po| {
            if (po.ctx != null) {
                _ = mlx.mlx_array_free(po.*);
                po.* = .{ .ctx = null };
            }
        };

        var base_40l_ms: f64 = 0.0;
        var base_s1_40l_ms: f64 = 0.0;
        var base_s2_40l_ms: f64 = 0.0;
        {
            for (0..warmup_reps) |_| {
                for (0..n_layers) |li| {
                    const y1_b = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp_ref, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y1_b);
                    const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_b);
                    const y2_b = try moeGroupedGemvM17S2SortedInOut(ar_b, w_dn, ms_dn, ws_dn, &grp_ref, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y2_b);
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInv(y2_b, grp_ref.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const t0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    const y1_b = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp_ref, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y1_b);
                    const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_b);
                    const y2_b = try moeGroupedGemvM17S2SortedInOut(ar_b, w_dn, ms_dn, ws_dn, &grp_ref, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y2_b);
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInv(y2_b, grp_ref.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            base_40l_ms = (nowMs() - t0) / @as(f64, @floatFromInt(bench_reps));

            const ts1 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    pipe_outs[li] = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp_ref, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            base_s1_40l_ms = (nowMs() - ts1) / @as(f64, @floatFromInt(bench_reps));

            const ts2 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    pipe_outs[li] = try moeGroupedGemvM17S2SortedInOut(act_ref, w_dn, ms_dn, ws_dn, &grp_ref, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            base_s2_40l_ms = (nowMs() - ts2) / @as(f64, @floatFromInt(bench_reps));
        }

        const s1_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(n_s1)) * @as(f64, @floatFromInt((k_dim / 2) + nb_s1 * 8 + nb_s1 * 4));
        const s2_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(k_dim)) * @as(f64, @floatFromInt((inter / 2) + nb_s2 * 8 + nb_s2 * 4));
        const tot_w_bytes: f64 = s1_w_bytes + s2_w_bytes;

        std.debug.print(
            "[wave11-zipf] M={d:3} pairs={d:4} act={d:3} | BASE S12_SORTED 40L={d:.2}ms (S1={d:.2}ms S2={d:.2}ms, {d:.1} GB/s)\n",
            .{ m_cur, g_pairs, n_act, base_40l_ms, base_s1_40l_ms, base_s2_40l_ms, (tot_w_bytes * 40.0 / 1e9) / (base_40l_ms / 1e3) },
        );

        for (t_hots) |th| {
            var th_ok = true;
            var hgrp = try moeGroupSmallMHybrid(inds_arr, @intCast(g_pairs), @intCast(n_exp), th, st);
            defer hgrp.deinit();
            const h_ev = [_]mlx.mlx_array{ hgrp.grp.active_exp, hgrp.grp.exp_off, hgrp.grp.num_active, hgrp.grp.sorted_pair, hgrp.grp.inv_pair, hgrp.hot_tiles, hgrp.hot_meta };
            const h_ev_v = mlx.mlx_vector_array_new_data(&h_ev, h_ev.len);
            defer _ = mlx.mlx_vector_array_free(h_ev_v);
            try mlx.check(mlx.mlx_eval(h_ev_v));

            const hm_ptr = mlx.mlx_array_data_uint32(hgrp.hot_meta) orelse return error.NoHostData;
            const eo_ptr = mlx.mlx_array_data_uint32(hgrp.grp.exp_off) orelse return error.NoHostData;
            const n_hot = hm_ptr[0];
            const n_htiles = hm_ptr[1];
            const hot_pairs: u32 = eo_ptr[n_hot];
            const hot_pct: f64 = 100.0 * @as(f64, @floatFromInt(hot_pairs)) / @as(f64, @floatFromInt(g_pairs));

            // Parity check vs S12_SORTED
            const s1_h = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(s1_h.y);
            defer if (s1_h.dep) |d| {
                _ = mlx.mlx_array_free(d);
            };
            const act_h = try hint8_moe_fused.swigluRotHint8WithDep(s1_h.y, s1_h.dep, .bfloat16, st);
            defer _ = mlx.mlx_array_free(act_h);
            const s2_h = try moeHybridHotColdStage2(act_h, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(s2_h.y);
            defer if (s2_h.dep) |d| {
                _ = mlx.mlx_array_free(d);
            };
            const out_h = try hint8_moe_fused.moeSumTopKInvWithDep(s2_h.y, hgrp.grp.inv_pair, s2_h.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(out_h);

            // Compare un-permuted final MoE output `out_h` vs `out_ref` (grp_ref sorts by exp_id for <=1024 pairs while hgrp sorts by count desc).
            const sto = try cmpBf16(out_h, out_ref, m_cur * k_dim);
            if (sto.cos < 0.99995 or sto.max_abs > 3e-2) {
                std.debug.print("  [wave11-zipf FAIL] M={d} T_HOT={d} out(cos={d:.6},max={e:.2})\n", .{
                    m_cur, th, sto.cos, sto.max_abs,
                });
                th_ok = false;
            }

            // 4x 0-ULP repeat determinism
            for (0..4) |_| {
                const r_s1 = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                defer _ = mlx.mlx_array_free(r_s1.y);
                defer if (r_s1.dep) |d| {
                    _ = mlx.mlx_array_free(d);
                };
                const r_act = try hint8_moe_fused.swigluRotHint8WithDep(r_s1.y, r_s1.dep, .bfloat16, st);
                defer _ = mlx.mlx_array_free(r_act);
                const r_s2 = try moeHybridHotColdStage2(r_act, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                defer _ = mlx.mlx_array_free(r_s2.y);
                defer if (r_s2.dep) |d| {
                    _ = mlx.mlx_array_free(d);
                };
                const r_out = try hint8_moe_fused.moeSumTopKInvWithDep(r_s2.y, hgrp.grp.inv_pair, r_s2.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                defer _ = mlx.mlx_array_free(r_out);
                if (!(try verifyArraysBitExactBf16("wave11 zipf repeat", r_out, out_h, m_cur * k_dim))) th_ok = false;
            }

            // 40-layer pipelined async GPU timing
            for (0..warmup_reps) |_| {
                for (0..n_layers) |li| {
                    const s1_w = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s1_w.y);
                    defer if (s1_w.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    const ar_w = try hint8_moe_fused.swigluRotHint8WithDep(s1_w.y, s1_w.dep, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_w);
                    const s2_w = try moeHybridHotColdStage2(ar_w, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s2_w.y);
                    defer if (s2_w.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInvWithDep(s2_w.y, hgrp.grp.inv_pair, s2_w.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const t_h0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    const s1_b = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s1_b.y);
                    defer if (s1_b.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    const ar_b = try hint8_moe_fused.swigluRotHint8WithDep(s1_b.y, s1_b.dep, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_b);
                    const s2_b = try moeHybridHotColdStage2(ar_b, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s2_b.y);
                    defer if (s2_b.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInvWithDep(s2_b.y, hgrp.grp.inv_pair, s2_b.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const hyb_40l_ms = (nowMs() - t_h0) / @as(f64, @floatFromInt(bench_reps));

            const ts1_h = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    const s1_o = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    if (s1_o.dep) |d| _ = mlx.mlx_array_free(d);
                    pipe_outs[li] = s1_o.y;
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const hyb_s1_40l_ms = (nowMs() - ts1_h) / @as(f64, @floatFromInt(bench_reps));

            const ts2_h = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    const s2_o = try moeHybridHotColdStage2(act_h, w_dn, ms_dn, ws_dn, &hgrp, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    if (s2_o.dep) |d| _ = mlx.mlx_array_free(d);
                    pipe_outs[li] = s2_o.y;
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const hyb_s2_40l_ms = (nowMs() - ts2_h) / @as(f64, @floatFromInt(bench_reps));

            if (!th_ok) ok = false;
            std.debug.print(
                "  T_HOT={d:2} hot_exp={d:3} htiles={d:3} ({d:4.1}% pairs) | cos={d:.6} max={e:.2} 4x-0ULP={s} | 40L={d:.2}ms (d={d:.2}ms, {d:.2}x, {d:.1} GB/s) | S1={d:.2}ms (d={d:.2}ms) S2={d:.2}ms (d={d:.2}ms)\n",
                .{
                    th, n_hot, n_htiles, hot_pct,
                    sto.cos, sto.max_abs,
                    @as([]const u8, if (th_ok) "ok" else "FAIL"),
                    hyb_40l_ms, hyb_40l_ms - base_40l_ms, base_40l_ms / @max(hyb_40l_ms, 1e-6),
                    (tot_w_bytes * 40.0 / 1e9) / (hyb_40l_ms / 1e3),
                    hyb_s1_40l_ms, hyb_s1_40l_ms - base_s1_40l_ms,
                    hyb_s2_40l_ms, hyb_s2_40l_ms - base_s2_40l_ms,
                },
            );
        }
    }

    if (!ok) return error.ParityTestFailed;
}

/// Wave 12A NAX V2 MoE (`MODE 26` bitmask route + `MODE 27` fused Gate+Up+SwiGLU + `rotHint8Only` + `MODE 28` Down):
/// edge-case parity (`cnt = 1, 9, 12, 31, 32, 33, 73`, `M = 17, 64, 128, 256`), 4x 0-ULP repeat determinism,
/// and 40-layer pipelined async GPU microbench comparing `MODE 17 S12_SORTED` vs `Wave 11 MODE 24/25 (T_HOT=1)` vs `Wave 12A NAX V2`.
pub fn runWave12NaxV2MoeParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    defer setH4lS1Fix57Override(null);
    setH4lS1Fix57Override(false);

    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    var ok = true;

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const CmpStats = struct { max_abs: f64, cos: f64 };
    const cmpBf16 = struct {
        fn run(got_arr: mlx.mlx_array, ref_arr: mlx.mlx_array, n_elems: usize) !CmpStats {
            const ev = [_]mlx.mlx_array{ got_arr, ref_arr };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            var max_abs: f64 = 0.0;
            var dot_ab: f64 = 0.0;
            var na: f64 = 0.0;
            var nb_v: f64 = 0.0;
            for (0..n_elems) |idx| {
                const av = arrays.outAt(got_arr, .bfloat16, idx);
                const bv = arrays.outAt(ref_arr, .bfloat16, idx);
                if (!std.math.isFinite(av) or !std.math.isFinite(bv)) {
                    return .{ .max_abs = std.math.inf(f64), .cos = 0.0 };
                }
                const d = @abs(av - bv);
                if (d > max_abs) max_abs = d;
                dot_ab += av * bv;
                na += av * av;
                nb_v += bv * bv;
            }
            const denom = @sqrt(na) * @sqrt(nb_v);
            return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot_ab / denom else 1.0 };
        }
    }.run;

    const verifyRoute = struct {
        fn check(
            label: []const u8,
            inds_host: []const u32,
            rt: *const RouteNaxV2Out,
            exp_act: ?u32,
            exp_tiles: ?u32,
        ) !bool {
            const g_pairs = inds_host.len;
            const ev = [_]mlx.mlx_array{ rt.sorted_pair, rt.inv_pair, rt.tiles, rt.tile_meta };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));

            const sp = mlx.mlx_array_data_uint32(rt.sorted_pair) orelse return error.NoHostData;
            const ip = mlx.mlx_array_data_uint32(rt.inv_pair) orelse return error.NoHostData;
            const tl = mlx.mlx_array_data_uint32(rt.tiles) orelse return error.NoHostData;
            const tm = mlx.mlx_array_data_uint32(rt.tile_meta) orelse return error.NoHostData;

            const n_act = tm[0];
            const n_tiles = tm[1];
            if (exp_act) |ea| if (n_act != ea) {
                std.debug.print("[wave12-route] {s} FAIL num_active={d} expected={d}\n", .{ label, n_act, ea });
                return false;
            };
            if (exp_tiles) |et| if (n_tiles != et) {
                std.debug.print("[wave12-route] {s} FAIL num_tiles={d} expected={d}\n", .{ label, n_tiles, et });
                return false;
            };
            if (n_tiles == 0 or n_tiles > @as(u32, @intCast(rt.max_tiles))) {
                std.debug.print("[wave12-route] {s} FAIL n_tiles={d} max={d}\n", .{ label, n_tiles, rt.max_tiles });
                return false;
            }

            var sum_cnt: usize = 0;
            var prev_ex: i32 = -1;
            var prev_p: u32 = 0;
            var uniq_ex: u32 = 0;
            for (0..@intCast(n_tiles)) |ti| {
                const ex = tl[ti * 4 + 0];
                const p0 = tl[ti * 4 + 1];
                const cnt = tl[ti * 4 + 2];
                if (ex >= 256 or cnt == 0 or cnt > 32 or p0 != sum_cnt or p0 + cnt > g_pairs) {
                    std.debug.print("[wave12-route] {s} FAIL bad tile[{d}]=({d},{d},{d})\n", .{ label, ti, ex, p0, cnt });
                    return false;
                }
                const is_new_ex = (@as(i32, @intCast(ex)) != prev_ex);
                if (is_new_ex) {
                    if (@as(i32, @intCast(ex)) < prev_ex) {
                        std.debug.print("[wave12-route] {s} FAIL non-monotonic expert order\n", .{label});
                        return false;
                    }
                    uniq_ex += 1;
                    prev_ex = @intCast(ex);
                    prev_p = 0;
                }
                for (0..@intCast(cnt)) |r| {
                    const wp = p0 + @as(u32, @intCast(r));
                    const orig_p = sp[wp];
                    if (orig_p >= g_pairs or inds_host[orig_p] != ex or ip[orig_p] != wp) {
                        std.debug.print("[wave12-route] {s} FAIL bijection at wp={d} orig_p={d}\n", .{ label, wp, orig_p });
                        return false;
                    }
                    if ((r > 0 or !is_new_ex) and orig_p <= prev_p) {
                        std.debug.print("[wave12-route] {s} FAIL non-ascending pair within expert\n", .{label});
                        return false;
                    }
                    prev_p = orig_p;
                }
                sum_cnt += cnt;
            }
            if (sum_cnt != g_pairs or uniq_ex != n_act) {
                std.debug.print("[wave12-route] {s} FAIL sum_cnt={d}/{d} uniq_ex={d}/{d}\n", .{ label, sum_cnt, g_pairs, uniq_ex, n_act });
                return false;
            }
            return true;
        }
    }.check;

    var prng = std.Random.DefaultPrng.init(0x12A0_BF16_407C_01D5);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    defer _ = mlx.mlx_vector_array_free(w_ev_v);
    try mlx.check(mlx.mlx_eval(w_ev_v));

    // --- Part A: Edge-case parity tests (cnt = 1, 9, 12, 31, 32, 33, 73 and M = 17) ---
    const EdgeSpec = struct {
        name: []const u8,
        m_cur: usize,
        n_groups: usize,
        cnt_each: usize, // 0 => mixed Zipf for M=17
        exp_act: ?u32,
        exp_tiles: ?u32,
    };
    const edges = [_]EdgeSpec{
        .{ .name = "cnt=1(128x1)", .m_cur = 16, .n_groups = 128, .cnt_each = 1, .exp_act = 128, .exp_tiles = 128 },
        .{ .name = "cnt=9(16x9)", .m_cur = 18, .n_groups = 16, .cnt_each = 9, .exp_act = 16, .exp_tiles = 16 },
        .{ .name = "cnt=12(8x12)", .m_cur = 12, .n_groups = 8, .cnt_each = 12, .exp_act = 8, .exp_tiles = 8 },
        .{ .name = "cnt=31(8x31)", .m_cur = 31, .n_groups = 8, .cnt_each = 31, .exp_act = 8, .exp_tiles = 8 },
        .{ .name = "cnt=32(8x32)", .m_cur = 32, .n_groups = 8, .cnt_each = 32, .exp_act = 8, .exp_tiles = 8 },
        .{ .name = "cnt=33(8x33=32+1)", .m_cur = 33, .n_groups = 8, .cnt_each = 33, .exp_act = 8, .exp_tiles = 16 },
        .{ .name = "cnt=73(8x73=32+32+9)", .m_cur = 73, .n_groups = 8, .cnt_each = 73, .exp_act = 8, .exp_tiles = 24 },
        .{ .name = "M=17(mixed)", .m_cur = 17, .n_groups = 0, .cnt_each = 0, .exp_act = null, .exp_tiles = null },
    };

    for (edges) |ec| {
        var edge_ok = true;
        const m_cur = ec.m_cur;
        const g_pairs = m_cur * topk;

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const sh_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(sh_buf);
        for (sh_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

        const gt_buf = try alloc.alloc(f32, m_cur);
        defer alloc.free(gt_buf);
        for (gt_buf) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(m_cur)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        var gt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_bf);
        try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));

        const flat_ex = try alloc.alloc(u32, g_pairs);
        defer alloc.free(flat_ex);
        var pos: usize = 0;
        if (ec.cnt_each > 0) {
            for (0..ec.n_groups) |ex_ord| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 7) % n_exp);
                for (0..ec.cnt_each) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
        } else {
            // M=17, g_pairs=136: mix counts 17, 17, 9, 5, and 1s
            const mix_cnts = [_]usize{ 17, 17, 9, 5, 4, 4, 3, 3, 2, 2 };
            var ex_ord: usize = 0;
            for (mix_cnts) |mc_v| {
                const ex_id: u32 = @intCast((ex_ord * 53 + 11) % n_exp);
                ex_ord += 1;
                for (0..mc_v) |_| {
                    flat_ex[pos] = ex_id;
                    pos += 1;
                }
            }
            while (pos < g_pairs) {
                flat_ex[pos] = @intCast((ex_ord * 53 + 11) % n_exp);
                ex_ord += 1;
                pos += 1;
            }
        }
        std.debug.assert(pos == g_pairs);

        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        for (0..g_pairs) |idx| {
            const tok = idx % m_cur;
            const slot = idx / m_cur;
            inds_buf[tok * topk + slot] = flat_ex[idx];
        }
        for (0..m_cur) |tok| {
            var ssum: f32 = 0.0;
            for (0..topk) |slot| {
                const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                scores_buf[tok * topk + slot] = sv;
                ssum += sv;
            }
            for (0..topk) |slot| scores_buf[tok * topk + slot] /= ssum;
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp_ref = try moeGroupSmallM2048WithInv(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp_ref.deinit();
        var rt = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer rt.deinit();

        if (!(try verifyRoute(ec.name, inds_buf, &rt, ec.exp_act, ec.exp_tiles))) edge_ok = false;

        // Reference MODE 17 (FP32 intermediate y1 for exact SwiGLU comparison + BF16 S12_SORTED)
        const y1_ref_f32 = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp_ref, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .float32, st);
        defer _ = mlx.mlx_array_free(y1_ref_f32);
        const act_ref_f32 = try hint8_moe_fused.swigluRotHint8(y1_ref_f32, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref_f32);
        const y2_ref_f32 = try moeGroupedGemvM17S2SortedInOut(act_ref_f32, w_dn, ms_dn, ws_dn, &grp_ref, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_ref_f32);
        const out_ref_f32 = try hint8_moe_fused.moeSumTopKInv(y2_ref_f32, grp_ref.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref_f32);
        const out_sh_ref_f32 = try hint8_moe_fused.moeSumTopKWithSharedInv(y2_ref_f32, grp_ref.inv_pair, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_sh_ref_f32);

        // Candidate Wave 12A NAX V2
        const act_sw = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &rt, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_sw);
        const act_rot = try hint8_moe_fused.rotHint8Only(act_sw, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_rot);
        const y2_v2 = try moeNaxV2Stage2(act_rot, w_dn, ms_dn, ws_dn, &rt, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_v2);
        const out_v2 = try hint8_moe_fused.moeSumTopKInv(y2_v2, rt.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_v2);
        const out_sh_v2 = try hint8_moe_fused.moeSumTopKWithSharedInv(y2_v2, rt.inv_pair, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_sh_v2);

        const sto = try cmpBf16(out_v2, out_ref_f32, m_cur * k_dim);
        const stsh = try cmpBf16(out_sh_v2, out_sh_ref_f32, m_cur * k_dim);
        if (sto.cos < 0.99999 or sto.max_abs > 3e-2 or stsh.cos < 0.99999 or stsh.max_abs > 3e-2) {
            std.debug.print("[wave12-edge] {s} FAIL out(cos={d:.6},max={e:.2}) sh(cos={d:.6},max={e:.2})\n", .{
                ec.name, sto.cos, sto.max_abs, stsh.cos, stsh.max_abs,
            });
            edge_ok = false;
        }

        // 4x 0-ULP repeat determinism (including route!)
        for (0..4) |_| {
            var r_rt = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
            defer r_rt.deinit();
            const r_sw = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &r_rt, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_sw);
            const r_rot = try hint8_moe_fused.rotHint8Only(r_sw, .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_rot);
            const r_y2 = try moeNaxV2Stage2(r_rot, w_dn, ms_dn, ws_dn, &r_rt, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_y2);
            const r_out = try hint8_moe_fused.moeSumTopKInv(r_y2, r_rt.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_out);
            const r_sh = try hint8_moe_fused.moeSumTopKWithSharedInv(r_y2, r_rt.inv_pair, sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_sh);
            if (!(try verifyArraysBitExactBf16("wave12 edge repeat", r_out, out_v2, m_cur * k_dim))) edge_ok = false;
            if (!(try verifyArraysBitExactBf16("wave12 edge sh repeat", r_sh, out_sh_v2, m_cur * k_dim))) edge_ok = false;
        }

        if (!edge_ok) ok = false;
        std.debug.print("[wave12-edge] {s}: out(cos={d:.6},max={e:.2}) sh(cos={d:.6},max={e:.2}) 4x-0ULP={s}\n", .{
            ec.name, sto.cos, sto.max_abs, stsh.cos, stsh.max_abs,
            @as([]const u8, if (edge_ok) "ok" else "FAIL"),
        });
    }

    // --- Part B: Zipf M in {64, 128, 256, 512} parity + 4x 0-ULP + 40L pipelined async GPU bench ---
    const MCase = struct { m_cur: usize, target_act: usize };
    const cases = [_]MCase{
        .{ .m_cur = 64, .target_act = 153 },
        .{ .m_cur = 128, .target_act = 192 },
        .{ .m_cur = 256, .target_act = 224 },
        .{ .m_cur = 512, .target_act = 248 },
    };

    const n_layers: usize = 40;
    const warmup_reps: usize = 2;
    const bench_reps: usize = 3;
    var pipe_outs: [n_layers]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&pipe_outs) |*po| {
        if (po.ctx != null) {
            _ = mlx.mlx_array_free(po.*);
            po.* = .{ .ctx = null };
        }
    };

    for (cases) |mc| {
        var m_ok = true;
        const m_cur = mc.m_cur;
        const g_pairs = m_cur * topk;

        const x1_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x1_buf);
        for (x1_buf) |*v| v.* = 0.02 * (rng.float(f32) * 2.0 - 1.0);
        const x1_f32 = mlx.mlx_array_new_data(x1_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_bf);
        try mlx.check(mlx.mlx_astype(&x1_bf, x1_f32, .bfloat16, st));

        const counts = try alloc.alloc(usize, mc.target_act);
        defer alloc.free(counts);
        var w_sum: f64 = 0.0;
        for (0..mc.target_act) |i| {
            w_sum += 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 0.85);
        }
        var cur_sum: usize = 0;
        for (0..mc.target_act) |i| {
            const wi = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), 0.85);
            const raw_c: usize = @intFromFloat(@round(@as(f64, @floatFromInt(g_pairs)) * wi / w_sum));
            const c_clamped = @max(@as(usize, 1), @min(m_cur, raw_c));
            counts[i] = c_clamped;
            cur_sum += c_clamped;
        }
        while (cur_sum < g_pairs) {
            for (0..mc.target_act) |i| {
                if (cur_sum >= g_pairs) break;
                if (counts[i] < m_cur) {
                    counts[i] += 1;
                    cur_sum += 1;
                }
            }
        }
        while (cur_sum > g_pairs) {
            var rev: usize = mc.target_act;
            while (rev > 0 and cur_sum > g_pairs) {
                rev -= 1;
                if (counts[rev] > 1) {
                    counts[rev] -= 1;
                    cur_sum -= 1;
                }
            }
        }

        const flat_ex = try alloc.alloc(u32, g_pairs);
        defer alloc.free(flat_ex);
        var pos: usize = 0;
        for (counts, 0..) |cnt_v, ex_ord| {
            const ex_id: u32 = @intCast((ex_ord * 73 + 17) % n_exp);
            for (0..cnt_v) |_| {
                flat_ex[pos] = ex_id;
                pos += 1;
            }
        }
        std.debug.assert(pos == g_pairs);

        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        for (0..g_pairs) |idx| {
            const tok = idx % m_cur;
            const slot = idx / m_cur;
            inds_buf[tok * topk + slot] = flat_ex[idx];
        }
        for (0..m_cur) |tok| {
            var ssum: f32 = 0.0;
            for (0..topk) |slot| {
                const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                scores_buf[tok * topk + slot] = sv;
                ssum += sv;
            }
            for (0..topk) |slot| scores_buf[tok * topk + slot] /= ssum;
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        var grp_ref = try moeGroupSmallM2048WithInv(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer grp_ref.deinit();
        var hgrp_w11 = try moeGroupSmallMHybrid(inds_arr, @intCast(g_pairs), @intCast(n_exp), 1, st);
        defer hgrp_w11.deinit();
        var rt_v2 = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
        defer rt_v2.deinit();

        const pre_ev = [_]mlx.mlx_array{ x1_bf, scores_bf, grp_ref.active_exp, grp_ref.exp_off, grp_ref.num_active, grp_ref.sorted_pair, grp_ref.inv_pair, hgrp_w11.hot_tiles, hgrp_w11.hot_meta };
        const pre_ev_v = mlx.mlx_vector_array_new_data(&pre_ev, pre_ev.len);
        defer _ = mlx.mlx_vector_array_free(pre_ev_v);
        try mlx.check(mlx.mlx_eval(pre_ev_v));

        if (!(try verifyRoute("zipf", inds_buf, &rt_v2, null, null))) m_ok = false;

        const tm_ptr = mlx.mlx_array_data_uint32(rt_v2.tile_meta) orelse return error.NoHostData;
        const n_act: usize = @intCast(tm_ptr[0]);
        const n_tiles_v2: usize = @intCast(tm_ptr[1]);

        // Reference MODE 17 (FP32 intermediate y1 for exact SwiGLU check)
        const y1_ref_f32 = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &grp_ref, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .float32, st);
        defer _ = mlx.mlx_array_free(y1_ref_f32);
        const act_ref = try hint8_moe_fused.swigluRotHint8(y1_ref_f32, .bfloat16, st);
        defer _ = mlx.mlx_array_free(act_ref);
        const y2_ref = try moeGroupedGemvM17S2SortedInOut(act_ref, w_dn, ms_dn, ws_dn, &grp_ref, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_ref);
        const out_ref = try hint8_moe_fused.moeSumTopKInv(y2_ref, grp_ref.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_ref);

        // Candidate Wave 12A NAX V2 parity + 4x 0-ULP repeat
        const sw_v2 = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &rt_v2, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(sw_v2);
        const rot_v2 = try hint8_moe_fused.rotHint8Only(sw_v2, .bfloat16, st);
        defer _ = mlx.mlx_array_free(rot_v2);
        const y2_v2 = try moeNaxV2Stage2(rot_v2, w_dn, ms_dn, ws_dn, &rt_v2, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
        defer _ = mlx.mlx_array_free(y2_v2);
        const out_v2 = try hint8_moe_fused.moeSumTopKInv(y2_v2, rt_v2.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
        defer _ = mlx.mlx_array_free(out_v2);

        const sto = try cmpBf16(out_v2, out_ref, m_cur * k_dim);
        if (sto.cos < 0.99999 or sto.max_abs > 3e-2) {
            std.debug.print("[wave12-zipf FAIL] M={d} out(cos={d:.6},max={e:.2})\n", .{ m_cur, sto.cos, sto.max_abs });
            m_ok = false;
        }
        for (0..4) |_| {
            var r_rt = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
            defer r_rt.deinit();
            const r_sw = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &r_rt, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_sw);
            const r_rot = try hint8_moe_fused.rotHint8Only(r_sw, .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_rot);
            const r_y2 = try moeNaxV2Stage2(r_rot, w_dn, ms_dn, ws_dn, &r_rt, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_y2);
            const r_out = try hint8_moe_fused.moeSumTopKInv(r_y2, r_rt.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
            defer _ = mlx.mlx_array_free(r_out);
            if (!(try verifyArraysBitExactBf16("wave12 zipf repeat", r_out, out_v2, m_cur * k_dim))) m_ok = false;
        }

        // 1) 40L pipelined bench: MODE 17 S12_SORTED (including MODE 23 route)
        var m17_40l_ms: f64 = 0.0;
        {
            for (0..warmup_reps) |_| {
                for (0..n_layers) |li| {
                    var g_w = try moeGroupSmallM2048WithInv(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
                    defer g_w.deinit();
                    const y1_w = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &g_w, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y1_w);
                    const ar_w = try hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_w);
                    const y2_w = try moeGroupedGemvM17S2SortedInOut(ar_w, w_dn, ms_dn, ws_dn, &g_w, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y2_w);
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInv(y2_w, g_w.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const t0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    var g_b = try moeGroupSmallM2048WithInv(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
                    defer g_b.deinit();
                    const y1_b = try moeGroupedGemvM17S1SortedOut(x1_bf, w_gu, ms_gu, ws_gu, &g_b, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y1_b);
                    const ar_b = try hint8_moe_fused.swigluRotHint8(y1_b, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_b);
                    const y2_b = try moeGroupedGemvM17S2SortedInOut(ar_b, w_dn, ms_dn, ws_dn, &g_b, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(y2_b);
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInv(y2_b, g_b.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            m17_40l_ms = (nowMs() - t0) / @as(f64, @floatFromInt(bench_reps));
        }

        // 2) 40L pipelined bench: Wave 11 MODE 24/25 (T_HOT=1, including MODE 23 route)
        var w11_40l_ms: f64 = 0.0;
        var w11_rt_ms: f64 = 0.0;
        var w11_s1_ms: f64 = 0.0;
        var w11_s2_ms: f64 = 0.0;
        {
            for (0..warmup_reps) |_| {
                for (0..n_layers) |li| {
                    var hg_w = try moeGroupSmallMHybrid(inds_arr, @intCast(g_pairs), @intCast(n_exp), 1, st);
                    defer hg_w.deinit();
                    const s1_w = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hg_w, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s1_w.y);
                    defer if (s1_w.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    const ar_w = try hint8_moe_fused.swigluRotHint8WithDep(s1_w.y, s1_w.dep, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_w);
                    const s2_w = try moeHybridHotColdStage2(ar_w, w_dn, ms_dn, ws_dn, &hg_w, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s2_w.y);
                    defer if (s2_w.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInvWithDep(s2_w.y, hg_w.grp.inv_pair, s2_w.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const t0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    var hg_b = try moeGroupSmallMHybrid(inds_arr, @intCast(g_pairs), @intCast(n_exp), 1, st);
                    defer hg_b.deinit();
                    const s1_b = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hg_b, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s1_b.y);
                    defer if (s1_b.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    const ar_b = try hint8_moe_fused.swigluRotHint8WithDep(s1_b.y, s1_b.dep, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_b);
                    const s2_b = try moeHybridHotColdStage2(ar_b, w_dn, ms_dn, ws_dn, &hg_b, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s2_b.y);
                    defer if (s2_b.dep) |d| {
                        _ = mlx.mlx_array_free(d);
                    };
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInvWithDep(s2_b.y, hg_b.grp.inv_pair, s2_b.dep, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            w11_40l_ms = (nowMs() - t0) / @as(f64, @floatFromInt(bench_reps));

            const tr0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    var hg_r = try moeGroupSmallMHybrid(inds_arr, @intCast(g_pairs), @intCast(n_exp), 1, st);
                    pipe_outs[li] = hg_r.hot_meta;
                    hg_r.hot_meta.ctx = null;
                    hg_r.deinit();
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            w11_rt_ms = (nowMs() - tr0) / @as(f64, @floatFromInt(bench_reps));

            const ts1 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    const s1_o = try moeHybridHotColdStage1(x1_bf, w_gu, ms_gu, ws_gu, &hgrp_w11, @intCast(g_pairs), @intCast(n_s1), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    if (s1_o.dep) |d| _ = mlx.mlx_array_free(d);
                    pipe_outs[li] = s1_o.y;
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            w11_s1_ms = (nowMs() - ts1) / @as(f64, @floatFromInt(bench_reps));

            const ts2 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    const s2_o = try moeHybridHotColdStage2(act_ref, w_dn, ms_dn, ws_dn, &hgrp_w11, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), .bfloat16, st);
                    if (s2_o.dep) |d| _ = mlx.mlx_array_free(d);
                    pipe_outs[li] = s2_o.y;
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            w11_s2_ms = (nowMs() - ts2) / @as(f64, @floatFromInt(bench_reps));
        }

        // 3) 40L pipelined bench: Wave 12A NAX V2 (MODE 26 + MODE 27 + rotHint8Only + MODE 28 + sumTopKInv)
        var v2_40l_ms: f64 = 0.0;
        var v2_rt_ms: f64 = 0.0;
        var v2_s1_ms: f64 = 0.0;
        var v2_rot_ms: f64 = 0.0;
        var v2_s2_ms: f64 = 0.0;
        {
            for (0..warmup_reps) |_| {
                for (0..n_layers) |li| {
                    var r_w = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
                    defer r_w.deinit();
                    const sw_w = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &r_w, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(sw_w);
                    const ar_w = try hint8_moe_fused.rotHint8Only(sw_w, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_w);
                    const s2_w = try moeNaxV2Stage2(ar_w, w_dn, ms_dn, ws_dn, &r_w, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s2_w);
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInv(s2_w, r_w.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            const t0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    var r_b = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
                    defer r_b.deinit();
                    const sw_b = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &r_b, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(sw_b);
                    const ar_b = try hint8_moe_fused.rotHint8Only(sw_b, .bfloat16, st);
                    defer _ = mlx.mlx_array_free(ar_b);
                    const s2_b = try moeNaxV2Stage2(ar_b, w_dn, ms_dn, ws_dn, &r_b, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
                    defer _ = mlx.mlx_array_free(s2_b);
                    pipe_outs[li] = try hint8_moe_fused.moeSumTopKInv(s2_b, r_b.inv_pair, @intCast(m_cur), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            v2_40l_ms = (nowMs() - t0) / @as(f64, @floatFromInt(bench_reps));

            const tr0 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    var r_r = try moeRouteNaxV2(inds_arr, @intCast(g_pairs), @intCast(n_exp), st);
                    pipe_outs[li] = r_r.tile_meta;
                    r_r.tile_meta.ctx = null;
                    r_r.deinit();
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            v2_rt_ms = (nowMs() - tr0) / @as(f64, @floatFromInt(bench_reps));

            const ts1 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    pipe_outs[li] = try moeNaxV2Stage1Swiglu(x1_bf, w_gu, ms_gu, ws_gu, &rt_v2, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), @intCast(topk), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            v2_s1_ms = (nowMs() - ts1) / @as(f64, @floatFromInt(bench_reps));

            const trot = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    pipe_outs[li] = try hint8_moe_fused.rotHint8Only(sw_v2, .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            v2_rot_ms = (nowMs() - trot) / @as(f64, @floatFromInt(bench_reps));

            const ts2 = nowMs();
            for (0..bench_reps) |_| {
                for (0..n_layers) |li| {
                    pipe_outs[li] = try moeNaxV2Stage2(rot_v2, w_dn, ms_dn, ws_dn, &rt_v2, scores_bf, @intCast(g_pairs), @intCast(k_dim), @intCast(inter), .bfloat16, st);
                }
                const pv = mlx.mlx_vector_array_new_data(&pipe_outs, n_layers);
                defer _ = mlx.mlx_vector_array_free(pv);
                try mlx.check(mlx.mlx_eval(pv));
                for (0..n_layers) |li| {
                    _ = mlx.mlx_array_free(pipe_outs[li]);
                    pipe_outs[li] = .{ .ctx = null };
                }
            }
            v2_s2_ms = (nowMs() - ts2) / @as(f64, @floatFromInt(bench_reps));
        }

        const s1_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(n_s1)) * @as(f64, @floatFromInt((k_dim / 2) + nb_s1 * 8 + nb_s1 * 4));
        const s2_w_bytes: f64 = @as(f64, @floatFromInt(n_act)) * @as(f64, @floatFromInt(k_dim)) * @as(f64, @floatFromInt((inter / 2) + nb_s2 * 8 + nb_s2 * 4));
        const tot_w_bytes: f64 = s1_w_bytes + s2_w_bytes;

        if (!m_ok) ok = false;
        std.debug.print(
            "[wave12-zipf] M={d:3} pairs={d:4} act={d:3} tiles32={d:3} | cos={d:.6} max={e:.2} 4x-0ULP={s}\n" ++
                "  M17 S12_SORTED    : 40L={d:.2}ms ({d:.1} GB/s)\n" ++
                "  W11 MODE24/25 T=1 : 40L={d:.2}ms ({d:.2}x vs M17, {d:.1} GB/s) | rt={d:.2}ms S1={d:.2}ms S2={d:.2}ms\n" ++
                "  W12A NAX_V2 M26-28: 40L={d:.2}ms ({d:.2}x vs M17, {d:.2}x vs W11, {d:.1} GB/s) | rt={d:.2}ms S1sw={d:.2}ms rot={d:.2}ms S2={d:.2}ms\n",
            .{
                m_cur, g_pairs, n_act, n_tiles_v2, sto.cos, sto.max_abs, @as([]const u8, if (m_ok) "ok" else "FAIL"),
                m17_40l_ms, (tot_w_bytes * 40.0 / 1e9) / (m17_40l_ms / 1e3),
                w11_40l_ms, m17_40l_ms / @max(w11_40l_ms, 1e-6), (tot_w_bytes * 40.0 / 1e9) / (w11_40l_ms / 1e3), w11_rt_ms, w11_s1_ms, w11_s2_ms,
                v2_40l_ms, m17_40l_ms / @max(v2_40l_ms, 1e-6), w11_40l_ms / @max(v2_40l_ms, 1e-6), (tot_w_bytes * 40.0 / 1e9) / (v2_40l_ms / 1e3), v2_rt_ms, v2_s1_ms, v2_rot_ms, v2_s2_ms,
            },
        );
    }

    // --- Part C: Boundary verification at MOE_ROUTE_MAX_PAIRS (8192 accepted, 8193 refused) ---
    {
        const max_p: usize = @intCast(MOE_ROUTE_MAX_PAIRS);
        const inds_max = try alloc.alloc(u32, max_p);
        defer alloc.free(inds_max);
        for (inds_max, 0..) |*dst, idx| dst.* = @intCast((idx * 37 + 11) % n_exp);
        const arr_max = mlx.mlx_array_new_data(inds_max.ptr, &[_]c_int{@intCast(max_p)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(arr_max);
        var rt_max = try moeRouteNaxV2(arr_max, @intCast(max_p), @intCast(n_exp), st);
        defer rt_max.deinit();
        if (!(try verifyRoute("boundary_8192", inds_max, &rt_max, null, null))) ok = false;

        const inds_over = try alloc.alloc(u32, max_p + 1);
        defer alloc.free(inds_over);
        @memset(inds_over, 0);
        const arr_over = mlx.mlx_array_new_data(inds_over.ptr, &[_]c_int{@intCast(max_p + 1)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(arr_over);
        if (moeRouteNaxV2(arr_over, @intCast(max_p + 1), @intCast(n_exp), st)) |*rt_bad| {
            var tmp = rt_bad.*;
            tmp.deinit();
            std.debug.print("[wave12-boundary] FAIL: expected TurboNaxBadShape for total_pairs={d}\n", .{max_p + 1});
            ok = false;
        } else |err| {
            if (err != error.TurboNaxBadShape) {
                std.debug.print("[wave12-boundary] FAIL: expected TurboNaxBadShape, got {s}\n", .{@errorName(err)});
                ok = false;
            }
        }
    }

    if (!ok) return error.ParityTestFailed;
}

/// Wave 30C `HINT4_MOE_MODE == 40` (`TNX_H4L_REGDIR_S1_FUSE_RQ=1`) GPU parity & determinism entry point (`src/tests.zig` / `gpu_tests.zig`).
pub fn suiteRegDirectS1FuseRqParity() !void {
    return runRegDirectS1FuseRqParity(mlx.gpuStream());
}

/// Verifies `TNX_H4L_REGDIR_S1_FUSE_RQ=1` (`MODE 40`) vs `=0` (`MODE 36` + `MODE 26`) at `M = 256` and `M = 320`
/// (`E=256, topk=8, INTER=512, K=2048`) with Zipf-skewed routing across `BM=16/32`, `BN_SG=16/32`, `NSG=4/8`,
/// `GRID_SWAP=0/1`, `WPREF=0/1`, and `SPLIT_BM=1`/`PAR_ROUTE=1`:
///   - 0-ULP bit-exact `ACT_Q` (`int8`), `ACT_S` (`float32`), and full `moeRegDirectH4lForward` `OUT` (with and without shared+gate)
///   - 0-ULP repeat determinism across repeated runs.
pub fn runRegDirectS1FuseRqParity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const SavedEnv = struct {
        name: [*:0]const u8,
        prev: ?[]u8,

        fn save(name: [*:0]const u8) !@This() {
            const prev: ?[]u8 = if (std.c.getenv(name)) |v| blk_ev: {
                const sp = std.mem.span(v);
                const buf = try std.heap.c_allocator.alloc(u8, sp.len + 1);
                @memcpy(buf[0..sp.len], sp);
                buf[sp.len] = 0;
                break :blk_ev buf;
            } else null;
            return .{ .name = name, .prev = prev };
        }

        fn restore(self: @This()) void {
            if (self.prev) |p| {
                _ = c_env.setenv(self.name, @ptrCast(p.ptr), 1);
                std.heap.c_allocator.free(p);
            } else {
                _ = c_env.unsetenv(self.name);
            }
        }
    };

    const env_names = [_][*:0]const u8{
        "TNX_H4L_REGDIR_BM32",
        "TNX_H4L_REGDIR_S1_NSG",
        "TNX_H4L_REGDIR_S2_NSG",
        "TNX_H4L_REGDIR_GRID_SWAP",
        "TNX_H4L_REGDIR_BN16",
        "TNX_H4L_REGDIR_WPREF",
        "TNX_H4L_REGDIR_SPLIT_BM",
        "TNX_H4L_REGDIR_HOT_MIN_M",
        "TNX_H4L_REGDIR_PAR_ROUTE",
        "TNX_H4L_REGDIR_S1_FUSE_RQ",
    };
    var saved_envs: [env_names.len]SavedEnv = undefined;
    var n_saved: usize = 0;
    defer {
        for (saved_envs[0..n_saved]) |se| se.restore();
        reloadHint4lMoeEnv();
    }
    for (env_names, 0..) |nm, ei| {
        saved_envs[ei] = try SavedEnv.save(nm);
        n_saved = ei + 1;
    }

    const verifyFuseRqI8Exact = struct {
        fn check(tag: []const u8, got_a: mlx.mlx_array, ref_a: mlx.mlx_array, n_elems: usize, stream: mlx.mlx_stream) !bool {
            var got_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_i32);
            var ref_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_i32);
            try mlx.check(mlx.mlx_astype(&got_i32, got_a, .int32, stream));
            try mlx.check(mlx.mlx_astype(&ref_i32, ref_a, .int32, stream));
            const ev = [_]mlx.mlx_array{ got_i32, ref_i32 };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            const pg = mlx.mlx_array_data_int32(got_i32) orelse return error.NoHostData;
            const pr = mlx.mlx_array_data_int32(ref_i32) orelse return error.NoHostData;
            var mm: usize = 0;
            for (0..n_elems) |idx| {
                if (pg[idx] != pr[idx]) {
                    if (mm == 0) {
                        std.debug.print("{s}: ACT_Q 0-ULP mismatch first idx={d} got={d} ref={d}\n", .{ tag, idx, pg[idx], pr[idx] });
                    }
                    mm += 1;
                }
            }
            if (mm != 0) {
                std.debug.print("{s}: ACT_Q total mismatches={d}\n", .{ tag, mm });
                return false;
            }
            return true;
        }
    }.check;

    const verifyFuseRqF32Exact = struct {
        fn check(tag: []const u8, got_a: mlx.mlx_array, ref_a: mlx.mlx_array, n_elems: usize) !bool {
            const ev = [_]mlx.mlx_array{ got_a, ref_a };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            const pg = mlx.mlx_array_data_float32(got_a) orelse return error.NoHostData;
            const pr = mlx.mlx_array_data_float32(ref_a) orelse return error.NoHostData;
            var mm: usize = 0;
            for (0..n_elems) |idx| {
                const bg: u32 = @bitCast(pg[idx]);
                const br: u32 = @bitCast(pr[idx]);
                if (bg != br) {
                    if (mm == 0) {
                        std.debug.print("{s}: ACT_S 0-ULP mismatch first idx={d} got={e:.6}(0x{x:0>8}) ref={e:.6}(0x{x:0>8})\n", .{
                            tag, idx, pg[idx], bg, pr[idx], br,
                        });
                    }
                    mm += 1;
                }
            }
            if (mm != 0) {
                std.debug.print("{s}: ACT_S total mismatches={d}\n", .{ tag, mm });
                return false;
            }
            return true;
        }
    }.check;

    const n_exp: usize = 256;
    const topk: usize = 8;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const n_s1: usize = 2 * inter;
    const nb_s1: usize = k_dim / 256;
    const nb_s2: usize = inter / 256;
    const fmt_k = bf64.Format.hint8(k_dim).?;

    var prng = std.Random.DefaultPrng.init(0x30C0_F05E_8192_40A5);
    const rng = prng.random();

    const w_gu_buf = try alloc.alloc(u8, n_exp * n_s1 * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u64, n_exp * n_s1 * nb_s1);
    defer alloc.free(ms_gu_buf);
    prng.fill(std.mem.sliceAsBytes(ms_gu_buf));
    const ws_gu_buf = try alloc.alloc(f32, n_exp * n_s1 * nb_s1);
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u64, n_exp * k_dim * nb_s2);
    defer alloc.free(ms_dn_buf);
    prng.fill(std.mem.sliceAsBytes(ms_dn_buf));
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * nb_s2);
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n_s1), @intCast(nb_s1) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(nb_s2) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const w_ev = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn };
    const w_ev_v = mlx.mlx_vector_array_new_data(&w_ev, w_ev.len);
    defer _ = mlx.mlx_vector_array_free(w_ev_v);
    try mlx.check(mlx.mlx_eval(w_ev_v));

    const CfgArm = struct {
        label: []const u8,
        bm32: [*:0]const u8,
        s1_nsg: [*:0]const u8,
        bn16: [*:0]const u8,
        grid_swap: [*:0]const u8,
        wpref: [*:0]const u8,
        split_bm: [*:0]const u8,
        par_route: [*:0]const u8,
    };
    const cfg_arms = [_]CfgArm{
        .{ .label = "bm16_bn32_nsg8", .bm32 = "0", .s1_nsg = "8", .bn16 = "0", .grid_swap = "0", .wpref = "0", .split_bm = "0", .par_route = "0" },
        .{ .label = "bm16_bn16_nsg4_sw1", .bm32 = "0", .s1_nsg = "4", .bn16 = "1", .grid_swap = "1", .wpref = "0", .split_bm = "0", .par_route = "0" },
        .{ .label = "bm32_bn16_nsg8_sw1", .bm32 = "1", .s1_nsg = "8", .bn16 = "1", .grid_swap = "1", .wpref = "0", .split_bm = "0", .par_route = "0" },
        .{ .label = "split_bm_par_route", .bm32 = "0", .s1_nsg = "8", .bn16 = "0", .grid_swap = "1", .wpref = "0", .split_bm = "1", .par_route = "1" },
        .{ .label = "bm32_bn32_nsg8_wpref1", .bm32 = "1", .s1_nsg = "8", .bn16 = "0", .grid_swap = "0", .wpref = "1", .split_bm = "0", .par_route = "0" },
        .{ .label = "bm32_bn16_nsg4_wpref1", .bm32 = "1", .s1_nsg = "4", .bn16 = "1", .grid_swap = "0", .wpref = "1", .split_bm = "0", .par_route = "0" },
    };

    const m_cases = [_]usize{ 256, 320 };
    var all_ok = true;

    for (m_cases) |m_cur| {
        const g_pairs = m_cur * topk;
        const target_act: usize = 224;

        const x_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(x_buf);
        for (x_buf) |*xv| xv.* = 0.04 * (rng.float(f32) * 2.0 - 1.0);
        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, st));
        var xq_in = try root.quantizeI8(x_bf, fmt_k, .x, st);
        defer xq_in.deinit();

        const sh_buf = try alloc.alloc(f32, m_cur * k_dim);
        defer alloc.free(sh_buf);
        for (sh_buf) |*sv| sv.* = 0.03 * (rng.float(f32) * 2.0 - 1.0);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_cur), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

        const gt_buf = try alloc.alloc(f32, m_cur);
        defer alloc.free(gt_buf);
        for (gt_buf) |*gv| gv.* = rng.float(f32) * 2.0 - 1.0;
        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(m_cur)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        var gt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_bf);
        try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));

        // Zipf-skewed routing so both cold (cnt <= 16) and hot (17 <= cnt <= 32) tiles are covered.
        const counts = try alloc.alloc(usize, target_act);
        defer alloc.free(counts);
        var w_sum: f64 = 0.0;
        for (0..target_act) |ci| {
            w_sum += 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(ci + 1)), 0.85);
        }
        var cur_sum: usize = 0;
        for (0..target_act) |ci| {
            const wi = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(ci + 1)), 0.85);
            const raw_c: usize = @intFromFloat(@round(@as(f64, @floatFromInt(g_pairs)) * wi / w_sum));
            const c_clamped = @max(@as(usize, 1), @min(m_cur, raw_c));
            counts[ci] = c_clamped;
            cur_sum += c_clamped;
        }
        while (cur_sum < g_pairs) {
            for (0..target_act) |ci| {
                if (cur_sum >= g_pairs) break;
                if (counts[ci] < m_cur) {
                    counts[ci] += 1;
                    cur_sum += 1;
                }
            }
        }
        while (cur_sum > g_pairs) {
            var rev: usize = target_act;
            while (rev > 0 and cur_sum > g_pairs) {
                rev -= 1;
                if (counts[rev] > 1) {
                    counts[rev] -= 1;
                    cur_sum -= 1;
                }
            }
        }
        const flat_ex = try alloc.alloc(u32, g_pairs);
        defer alloc.free(flat_ex);
        var fpos: usize = 0;
        for (counts, 0..) |cnt_v, ex_ord| {
            const ex_id: u32 = @intCast((ex_ord * 73 + 17) % n_exp);
            for (0..cnt_v) |_| {
                flat_ex[fpos] = ex_id;
                fpos += 1;
            }
        }
        std.debug.assert(fpos == g_pairs);

        const inds_buf = try alloc.alloc(u32, g_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, g_pairs);
        defer alloc.free(scores_buf);
        for (0..g_pairs) |p_idx| {
            const tok = p_idx % m_cur;
            const slot = p_idx / m_cur;
            inds_buf[tok * topk + slot] = flat_ex[p_idx];
        }
        for (0..m_cur) |tok| {
            var ssum: f32 = 0.0;
            for (0..topk) |slot| {
                const sv: f32 = 0.2 + 0.8 * rng.float(f32);
                scores_buf[tok * topk + slot] = sv;
                ssum += sv;
            }
            for (0..topk) |slot| scores_buf[tok * topk + slot] /= ssum;
        }

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(g_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, st));

        const in_ev = [_]mlx.mlx_array{ xq_in.q, xq_in.s, sh_bf, gt_bf, inds_arr, scores_bf };
        const in_ev_v = mlx.mlx_vector_array_new_data(&in_ev, in_ev.len);
        defer _ = mlx.mlx_vector_array_free(in_ev_v);
        try mlx.check(mlx.mlx_eval(in_ev_v));

        for (cfg_arms) |arm| {
            _ = c_env.setenv("TNX_H4L_REGDIR_BM32", arm.bm32, 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_S1_NSG", arm.s1_nsg, 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_S2_NSG", "8", 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_BN16", arm.bn16, 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_GRID_SWAP", arm.grid_swap, 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_WPREF", arm.wpref, 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_SPLIT_BM", arm.split_bm, 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_HOT_MIN_M", "17", 1);
            _ = c_env.setenv("TNX_H4L_REGDIR_PAR_ROUTE", arm.par_route, 1);

            // 1) Direct Stage-1 + rotQuant256 0-ULP parity on ACT_Q and ACT_S + repeat determinism.
            _ = c_env.setenv("TNX_H4L_REGDIR_S1_FUSE_RQ", "0", 1);
            reloadHint4lMoeEnv();

            var rt_chk = try moeRouteRegDirect(inds_arr, @intCast(g_pairs), @intCast(n_exp), @intCast(topk), st);
            defer rt_chk.deinit();

            var s1_ref = try moeRegDirectH4lStage1SwigluSplit(xq_in.q, w_gu, ms_gu, xq_in.s, ws_gu, &rt_chk, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), st);
            defer {
                if (s1_ref.y.ctx != null) _ = mlx.mlx_array_free(s1_ref.y);
                if (s1_ref.dep) |d1| _ = mlx.mlx_array_free(d1);
            }
            var qa_ref = if (s1_ref.dep) |d1| blk_r: {
                var s1_st = hint8_moe_fused.StripedStage1State{ .act_sw = s1_ref.y, .sync = d1, .sw_dt = .bfloat16 };
                s1_ref.y.ctx = null;
                s1_ref.dep = null;
                break :blk_r try hint8_moe_fused.stripedStage1Finish(&s1_st, @intCast(g_pairs), @intCast(inter), st);
            } else try hint8_moe_fused.rotQuant256(s1_ref.y, @intCast(g_pairs), @intCast(inter), .bfloat16, st);
            defer qa_ref.deinit();

            var qa_fus = try moeRegDirectH4lStage1SwigluRotQuant(xq_in.q, w_gu, ms_gu, xq_in.s, ws_gu, &rt_chk, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), st);
            defer qa_fus.deinit();
            var qa_rep = try moeRegDirectH4lStage1SwigluRotQuant(xq_in.q, w_gu, ms_gu, xq_in.s, ws_gu, &rt_chk, @intCast(g_pairs), @intCast(inter), @intCast(k_dim), st);
            defer qa_rep.deinit();

            var arm_ok = true;
            if (!(try verifyFuseRqI8Exact(arm.label, qa_fus.q, qa_ref.q, g_pairs * inter, st))) arm_ok = false;
            if (!(try verifyFuseRqF32Exact(arm.label, qa_fus.s, qa_ref.s, nb_s2 * g_pairs))) arm_ok = false;
            if (!(try verifyFuseRqI8Exact(arm.label, qa_rep.q, qa_fus.q, g_pairs * inter, st))) arm_ok = false;
            if (!(try verifyFuseRqF32Exact(arm.label, qa_rep.s, qa_fus.s, nb_s2 * g_pairs))) arm_ok = false;

            // 2) End-to-end moeRegDirectH4lForward 0-ULP parity (FUSE_RQ=1 vs FUSE_RQ=0) + repeat determinism.
            const out_ref = try moeRegDirectH4lForward(
                xq_in.q, xq_in.s, inds_arr, scores_bf, w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn,
                null, null, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(n_exp), @intCast(topk), .bfloat16, st,
            );
            defer _ = mlx.mlx_array_free(out_ref);
            const out_sh_ref = try moeRegDirectH4lForward(
                xq_in.q, xq_in.s, inds_arr, scores_bf, w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn,
                sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(n_exp), @intCast(topk), .bfloat16, st,
            );
            defer _ = mlx.mlx_array_free(out_sh_ref);

            _ = c_env.setenv("TNX_H4L_REGDIR_S1_FUSE_RQ", "1", 1);
            reloadHint4lMoeEnv();

            const out_fus = try moeRegDirectH4lForward(
                xq_in.q, xq_in.s, inds_arr, scores_bf, w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn,
                null, null, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(n_exp), @intCast(topk), .bfloat16, st,
            );
            defer _ = mlx.mlx_array_free(out_fus);
            const out_sh_fus = try moeRegDirectH4lForward(
                xq_in.q, xq_in.s, inds_arr, scores_bf, w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn,
                sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(n_exp), @intCast(topk), .bfloat16, st,
            );
            defer _ = mlx.mlx_array_free(out_sh_fus);
            const out_sh_rep = try moeRegDirectH4lForward(
                xq_in.q, xq_in.s, inds_arr, scores_bf, w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn,
                sh_bf, gt_bf, @intCast(m_cur), @intCast(k_dim), @intCast(inter), @intCast(n_exp), @intCast(topk), .bfloat16, st,
            );
            defer _ = mlx.mlx_array_free(out_sh_rep);

            if (!(try verifyArraysBitExactBf16(arm.label, out_fus, out_ref, m_cur * k_dim))) arm_ok = false;
            if (!(try verifyArraysBitExactBf16(arm.label, out_sh_fus, out_sh_ref, m_cur * k_dim))) arm_ok = false;
            if (!(try verifyArraysBitExactBf16(arm.label, out_sh_rep, out_sh_fus, m_cur * k_dim))) arm_ok = false;

            if (!arm_ok) all_ok = false;
            std.debug.print("[wave30c-regdir-fuse-rq] M={d} cfg={s}: ACT_Q/ACT_S/OUT 0-ULP + repeat = {s}\n", .{
                m_cur, arm.label, @as([]const u8, if (arm_ok) "OK" else "FAIL"),
            });
        }
    }

    if (!all_ok) return error.ParityTestFailed;
}
