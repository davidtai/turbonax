// turbonax_qwen4_gdn_chunk: Exact Chunkwise WY-Representation GDN Prefill (BT=64, DK=128, DV=128) on BF16 NAX.
//   WY_KERNEL == 1: tnx_gdn_wy_prep_fused      (1 TG per (chunk, hk), shared Q/K, NAX 32x32 Step 3, <=16KB SMEM; outputs w, u, a, g_cum)
//   WY_KERNEL == 2: tnx_gdn_wy_state_out_fused (serial chunk scan + fused Y output via V_new_dec^T @ K, <=16KB SMEM)
//   WY_KERNEL == 3: tnx_gdn_wy_par_pass2a      (G=8 segment-parallel Pass 2a: s=0 -> h_b1, s=1..7 -> b_seg & m_seg, <=16KB SMEM)
//   WY_KERNEL == 4: tnx_gdn_wy_par_pass2b      (G=8 segment-parallel Pass 2b: 7-step [64,128]@[128,128] scan -> h_bounds + state_out, <=16KB SMEM)
//   WY_KERNEL == 5: tnx_gdn_wy_par_pass2c      (G=8 segment-parallel Pass 2c: s=0..7 -> final y directly, <=16KB SMEM)

#ifndef PREWORK
#define PREWORK 0
#endif

#ifndef WY_PREP_NAX
#define WY_PREP_NAX 1
#endif

#ifndef FUSE_NGQ
#define FUSE_NGQ 0
#endif
#ifndef FUSE_NGQ_V2
#define FUSE_NGQ_V2 0
#endif
#ifndef WY_FAST
#define WY_FAST 0
#endif
#ifndef WY_V3
#define WY_V3 0
#endif
#ifndef WY_V4
#define WY_V4 0
#endif
#ifndef WY_V5
#define WY_V5 0
#endif
#ifndef WY_V6
#define WY_V6 0
#endif
#ifndef WY_V6_VCONV4
#define WY_V6_VCONV4 0
#endif
#ifndef WY_H_SPLIT2
#define WY_H_SPLIT2 0
#endif
#ifndef WY_P1_SMEM_QK
#define WY_P1_SMEM_QK 0
#endif
#ifndef WY_P2_REG_U
#define WY_P2_REG_U 0
#endif
#ifndef NGQ_NSG
#define NGQ_NSG 16
#endif
#ifndef TREE_2B
#define TREE_2B 0
#endif
#ifndef PAR_G2
#define PAR_G2 0
#endif

#if WY_KERNEL == 1

// Grid: (HK * 256, n_chunks, B), TG: (256, 1, 1).
// 1 TG per (chunk, hk) processes all GQA = HV / HK heads sharing Q and K (no k_dec output).
const int hk = int(threadgroup_position_in_grid.x);
const int c = int(threadgroup_position_in_grid.y);
const int b = int(threadgroup_position_in_grid.z);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

#if PREWORK
const int S = qkv_shape[1];
constexpr int C_DIM = 2 * HK * 128 + HV * 128;
const float qk_eps = as_type<float>(uint(EPS_BITS));
const InT q_sc = q_scale;
const InT k_sc = k_scale;
#else
const int S = k_shape[1];
#endif
const int n_chunks = (S + 63) / 64;
const int S_qk = n_chunks * 64;
constexpr int GQA = HV / HK;
constexpr int F_STR = 32;

union PrepSmem {
  struct {
    bfloat k64[64 * 64]; // 8,192 B (used when WY_P1_SMEM_QK || (!PREWORK && InT != bfloat))
    bfloat q64[64 * 64]; // 8,192 B
  } qk;                  // 16,384 B
  struct {
    bfloat t_bf[64 * 64];  // 8,192 B (T_w)
    bfloat rhs64[64 * 64]; // 8,192 B (T_u for !PREWORK bf16; rhs64 for PREWORK / !bf16)
  } mat;                   // 16,384 B
  struct {
    union {
      float f_blk[2][32 * F_STR]; // 8,192 B: diagonal 32x32 blocks T00, T11
      struct {
        bfloat t_bf[64 * 64];        // 8,192 B (aliases f_blk[0..1])
      } s3_t;
    } top;                           // 8,192 B
    bfloat scratch32[32 * 32];       // 2,048 B: L10_bf (stays in place for Step 3!)
    bfloat scratch32_b[32 * 32];     // 2,048 B: T11 @ L10 in Step 3
    struct {
      float g_cum_s[64];             // 256 B
      float beta_s[64];              // 256 B
      float exp_pos_s[64];           // 256 B
      float exp_neg_s[64];           // 256 B
      float exp_lb_s[64];            // 256 B
      int ok_flag;                   // 4 B
    } meta[2];                       // 2 * 1,284 B = 2,568 B
  } wy;                              // 14,856 B <= 16,384 B
};
static_assert(sizeof(PrepSmem) <= 16384, "PrepSmem must stay <= 16 KB");

threadgroup PrepSmem smem __attribute__((aligned(16)));

// Phase 1: Read K and Q ONCE for this (chunk, hk), compute c_kkt = K@K^T and c_qkt = Q@K^T.
#if PREWORK
constexpr int QK_ROW_STRIDE = (QK_CHUNK != 0) ? 128 : (HK * 128);
const size_t qk_base = (QK_CHUNK != 0)
    ? (((size_t(b) * size_t(HK) + size_t(hk)) * size_t(n_chunks) + size_t(c)) * 64u * 128u)
    : ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
#else
const size_t qk_base = (size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u;
#endif
#if !PREWORK
constexpr auto qk64_desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk64_desc, execution_simdgroups<8>> op_qk64;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK64(smem.qk.k64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ64(smem.qk.q64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
auto c_kkt64 = op_qk64.template get_destination_cooperative_tensor<decltype(tK64), decltype(tK64), float>();
auto c_qkt64 = op_qk64.template get_destination_cooperative_tensor<decltype(tQ64), decltype(tK64), float>();

uint4 k_reg[4]; // Only populated when !PREWORK && InT != bfloat
#endif
#if PREWORK
auto load_qkv_row = [&](int local_r, size_t ch) -> vec<InT, 4> {
  const int gr = c * 64 + local_r;
  if (gr < 0) {
    if constexpr (HAS_CONV_INIT == 0) {
      return vec<InT, 4>(InT(0));
    } else {
      const size_t off = (size_t(b) * 3u + size_t(gr + 3)) * size_t(C_DIM) + ch;
      return *(const device vec<InT, 4>*)(conv_state + off);
    }
  }
  if (gr >= S) {
    return vec<InT, 4>(InT(0));
  }
  const size_t off = (size_t(b) * size_t(S) + size_t(gr)) * size_t(QKV_STRIDE) + size_t(QKV_OFF) + ch;
  if constexpr ((QKV_OFF % 4) == 0 && (QKV_STRIDE % 4) == 0) {
    return *(const device vec<InT, 4>*)(qkv + off);
  } else {
    const device InT* p = qkv + off;
    return vec<InT, 4>(p[0], p[1], p[2], p[3]);
  }
};
auto load_qkv_row2 = [&](int local_r, size_t ch) -> vec<InT, 2> {
  const int gr = c * 64 + local_r;
  if (gr < 0) {
    if constexpr (HAS_CONV_INIT == 0) {
      return vec<InT, 2>(InT(0));
    } else {
      const size_t off = (size_t(b) * 3u + size_t(gr + 3)) * size_t(C_DIM) + ch;
      return *(const device vec<InT, 2>*)(conv_state + off);
    }
  }
  if (gr >= S) {
    return vec<InT, 2>(InT(0));
  }
  const size_t off = (size_t(b) * size_t(S) + size_t(gr)) * size_t(QKV_STRIDE) + size_t(QKV_OFF) + ch;
  if constexpr ((QKV_OFF % 2) == 0 && (QKV_STRIDE % 2) == 0) {
    return *(const device vec<InT, 2>*)(qkv + off);
  } else {
    const device InT* p = qkv + off;
    return vec<InT, 2>(p[0], p[1]);
  }
};
auto eval_conv_silu4 = [&](vec<InT, 4> t0, vec<InT, 4> t1, vec<InT, 4> t2, vec<InT, 4> t3, const thread vec<InT, 4> cw[4]) -> vec<InT, 4> {
  vec<InT, 4> act;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const float acc = metal::fma(float(t0[i]), float(cw[i][0]),
                      metal::fma(float(t1[i]), float(cw[i][1]),
                      metal::fma(float(t2[i]), float(cw[i][2]), float(t3[i]) * float(cw[i][3]))));
#if WY_V5 || WY_V6
    const float cv_f = float(InT(acc));
    const float em = metal::fast::exp(-metal::abs(cv_f));
    const float sy = metal::fast::divide(em, 1.0f + em);
    const float sg_v = (cv_f < 0.0f) ? sy : (1.0f - sy);
    act[i] = InT(cv_f * sg_v);
#else
    const InT cv = InT(acc);
    const InT sy = InT(1) / (InT(1) + metal::exp(metal::abs(cv)));
    const InT sg_v = cv < InT(0) ? sy : InT(1) - sy;
    act[i] = cv * sg_v;
#endif
  }
  return act;
};
auto eval_conv_silu2 = [&](vec<InT, 2> t0, vec<InT, 2> t1, vec<InT, 2> t2, vec<InT, 2> t3, vec<InT, 4> cw0, vec<InT, 4> cw1) -> vec<InT, 2> {
  vec<InT, 2> act;
  const float acc0 = metal::fma(float(t0[0]), float(cw0[0]),
                     metal::fma(float(t1[0]), float(cw0[1]),
                     metal::fma(float(t2[0]), float(cw0[2]), float(t3[0]) * float(cw0[3]))));
#if WY_V5 || WY_V6
  {
    const float cv0_f = float(InT(acc0));
    const float em0 = metal::fast::exp(-metal::abs(cv0_f));
    const float sy0 = metal::fast::divide(em0, 1.0f + em0);
    const float sg0 = (cv0_f < 0.0f) ? sy0 : (1.0f - sy0);
    act[0] = InT(cv0_f * sg0);
  }
#else
  const InT cv0 = InT(acc0);
  const InT sy0 = InT(1) / (InT(1) + metal::exp(metal::abs(cv0)));
  const InT sg0 = cv0 < InT(0) ? sy0 : InT(1) - sy0;
  act[0] = cv0 * sg0;
#endif
  const float acc1 = metal::fma(float(t0[1]), float(cw1[0]),
                     metal::fma(float(t1[1]), float(cw1[1]),
                     metal::fma(float(t2[1]), float(cw1[2]), float(t3[1]) * float(cw1[3]))));
#if WY_V5 || WY_V6
  {
    const float cv1_f = float(InT(acc1));
    const float em1 = metal::fast::exp(-metal::abs(cv1_f));
    const float sy1 = metal::fast::divide(em1, 1.0f + em1);
    const float sg1 = (cv1_f < 0.0f) ? sy1 : (1.0f - sy1);
    act[1] = InT(cv1_f * sg1);
  }
#else
  const InT cv1 = InT(acc1);
  const InT sy1 = InT(1) / (InT(1) + metal::exp(metal::abs(cv1)));
  const InT sg1 = cv1 < InT(0) ? sy1 : InT(1) - sy1;
  act[1] = cv1 * sg1;
#endif
  return act;
};
#if WY_P1_SMEM_QK
vec<bfloat, 4> k_hi_reg[8];
vec<bfloat, 4> q_hi_reg[8];
#endif
#pragma clang loop unroll(disable)
for (int qk_pass = 0; qk_pass < 2; ++qk_pass) {
#if WY_P1_SMEM_QK
  const bool is_k = (qk_pass == 0);
  const size_t ch_base = is_k ? (size_t(HK + hk) * 128u) : (size_t(hk) * 128u);
  const InT scale_val = is_k ? k_sc : q_sc;
  device bfloat* out_ptr = is_k ? k_out : q_out;
#else
  const size_t ch_base = (qk_pass == 0) ? (size_t(hk) * 128u) : (size_t(HK + hk) * 128u);
  const InT scale_val = (qk_pass == 0) ? q_sc : k_sc;
  device bfloat* out_ptr = (qk_pass == 0) ? q_out : k_out;
#endif
  const size_t ch = ch_base + size_t(lane) * 4u;
  vec<InT, 4> cw[4];
  {
    const device InT* wp = conv_w + ch * 4u;
    if constexpr (sizeof(InT) == 2) {
      const uint4 w0 = *(const device uint4*)(wp);
      const uint4 w1 = *(const device uint4*)(wp + 8u);
      cw[0] = as_type<vec<InT, 4>>(w0.xy);
      cw[1] = as_type<vec<InT, 4>>(w0.zw);
      cw[2] = as_type<vec<InT, 4>>(w1.xy);
      cw[3] = as_type<vec<InT, 4>>(w1.zw);
    } else {
      for (int i = 0; i < 4; ++i) cw[i] = *(const device vec<InT, 4>*)(wp + size_t(i) * 4u);
    }
  }
  const int r_sg = int(sg) * 8;
  vec<InT, 4> t0 = load_qkv_row(r_sg - 3, ch);
  vec<InT, 4> t1 = load_qkv_row(r_sg - 2, ch);
  vec<InT, 4> t2 = load_qkv_row(r_sg - 1, ch);
#pragma clang loop unroll_count(2)
  for (int rr = 0; rr < 8; ++rr) {
    const int lr = r_sg + rr;
    const int gr = c * 64 + lr;
#if WY_P1_SMEM_QK
    vec<bfloat, 4> out_v = vec<bfloat, 4>(bfloat(0.0f));
    if (gr < S) {
      const vec<InT, 4> t3 = load_qkv_row(lr, ch);
      if (gr >= S - 3) {
        *(device vec<InT, 4>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch) = t3;
      }
      const vec<InT, 4> act = eval_conv_silu4(t0, t1, t2, t3, cw);
      float sumsq = metal::fma(float(act[0]), float(act[0]),
                    metal::fma(float(act[1]), float(act[1]),
                    metal::fma(float(act[2]), float(act[2]), float(act[3]) * float(act[3]))));
      sumsq = simd_sum(sumsq);
#if WY_V5 || WY_V6
      const float inv = metal::rsqrt(sumsq * 0.0078125f + qk_eps);
#else
      const float inv = metal::precise::rsqrt(sumsq / 128.0f + qk_eps);
#endif
      out_v = vec<bfloat, 4>(
          bfloat(scale_val * InT(float(act[0]) * inv)),
          bfloat(scale_val * InT(float(act[1]) * inv)),
          bfloat(scale_val * InT(float(act[2]) * inv)),
          bfloat(scale_val * InT(float(act[3]) * inv)));
      t0 = t1; t1 = t2; t2 = t3;
    }
    *(device vec<bfloat, 4>*)(out_ptr + qk_base + size_t(lr) * size_t(QK_ROW_STRIDE) + size_t(lane) * 4u) = out_v;
    if (lane < 16u) {
      threadgroup bfloat* smem_qk_dst = is_k ? smem.qk.k64 : smem.qk.q64;
      *(threadgroup vec<bfloat, 4>*)(smem_qk_dst + size_t(lr) * 64u + size_t(lane) * 4u) = out_v;
    } else {
      if (is_k) {
        k_hi_reg[rr] = out_v;
      } else {
        q_hi_reg[rr] = out_v;
      }
    }
#else
    if (gr < S) {
      const vec<InT, 4> t3 = load_qkv_row(lr, ch);
      if (gr >= S - 3) {
        *(device vec<InT, 4>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch) = t3;
      }
      const vec<InT, 4> act = eval_conv_silu4(t0, t1, t2, t3, cw);
      float sumsq = metal::fma(float(act[0]), float(act[0]),
                    metal::fma(float(act[1]), float(act[1]),
                    metal::fma(float(act[2]), float(act[2]), float(act[3]) * float(act[3]))));
      sumsq = simd_sum(sumsq);
#if WY_V5 || WY_V6
      const float inv = metal::rsqrt(sumsq * 0.0078125f + qk_eps);
#else
      const float inv = metal::precise::rsqrt(sumsq / 128.0f + qk_eps);
#endif
      const vec<bfloat, 4> out_v = vec<bfloat, 4>(
          bfloat(scale_val * InT(float(act[0]) * inv)),
          bfloat(scale_val * InT(float(act[1]) * inv)),
          bfloat(scale_val * InT(float(act[2]) * inv)),
          bfloat(scale_val * InT(float(act[3]) * inv)));
      *(device vec<bfloat, 4>*)(out_ptr + qk_base + size_t(lr) * size_t(QK_ROW_STRIDE) + size_t(lane) * 4u) = out_v;
      t0 = t1; t1 = t2; t2 = t3;
    } else {
      *(device vec<bfloat, 4>*)(out_ptr + qk_base + size_t(lr) * size_t(QK_ROW_STRIDE) + size_t(lane) * 4u) = vec<bfloat, 4>(bfloat(0.0f));
    }
#endif
  }
}
#if WY_P1_SMEM_QK
threadgroup_barrier(mem_flags::mem_threadgroup);
#else
threadgroup_barrier(mem_flags::mem_device);
#endif
#endif

#if PREWORK && WY_P1_SMEM_QK
constexpr auto qk64_mul_desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto qk64_acc_desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk64_mul_desc, execution_simdgroups<8>> op_qk64;
matmul2d<qk64_acc_desc, execution_simdgroups<8>> op_qk64_acc;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK64(smem.qk.k64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ64(smem.qk.q64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
auto c_kkt = op_qk64.template get_destination_cooperative_tensor<decltype(tK64), decltype(tK64), float>();
auto c_qkt = op_qk64.template get_destination_cooperative_tensor<decltype(tQ64), decltype(tK64), float>();
op_qk64.run(tK64, tK64, c_kkt);
op_qk64.run(tQ64, tK64, c_qkt);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane >= 16u) {
  const int r_sg = int(sg) * 8;
  const size_t col4 = size_t(lane - 16u) * 4u;
#pragma clang loop unroll(full)
  for (int rr = 0; rr < 8; ++rr) {
    const size_t off = size_t(r_sg + rr) * 64u + col4;
    *(threadgroup vec<bfloat, 4>*)(smem.qk.k64 + off) = k_hi_reg[rr];
    *(threadgroup vec<bfloat, 4>*)(smem.qk.q64 + off) = q_hi_reg[rr];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
op_qk64_acc.run(tK64, tK64, c_kkt);
op_qk64_acc.run(tQ64, tK64, c_qkt);
threadgroup_barrier(mem_flags::mem_threadgroup);
#else
constexpr auto qk128_desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<qk128_desc, execution_simdgroups<8>> op_qk128;
#if PREWORK
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_in128((device bfloat*)k_out + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ_in128((device bfloat*)q_out + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
auto c_kkt = op_qk128.template get_destination_cooperative_tensor<decltype(tK_in128), decltype(tK_in128), float>();
auto c_qkt = op_qk128.template get_destination_cooperative_tensor<decltype(tQ_in128), decltype(tK_in128), float>();
op_qk128.run(tK_in128, tK_in128, c_kkt);
op_qk128.run(tQ_in128, tK_in128, c_qkt);
#else
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_in128((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, HK * 128}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ_in128((device bfloat*)q + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, HK * 128}));
auto c_kkt = op_qk128.template get_destination_cooperative_tensor<decltype(tK_in128), decltype(tK_in128), float>();
auto c_qkt = op_qk128.template get_destination_cooperative_tensor<decltype(tQ_in128), decltype(tK_in128), float>();

if constexpr (metal::is_same_v<InT, bfloat>) {
  op_qk128.run(tK_in128, tK_in128, c_kkt);
  op_qk128.run(tQ_in128, tK_in128, c_qkt);
} else {
  TNX_FOR_HELD_V(c_kkt64, i) c_kkt64[i] = 0.0f;
  TNX_FOR_HELD_V(c_qkt64, i) c_qkt64[i] = 0.0f;
#pragma clang loop unroll(full)
  for (int h = 0; h < 2; ++h) {
    const int d0 = h * 64;
    if constexpr (sizeof(InT) == 2) {
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) {
        const int v_idx = tid + e * 256;
        const int r = v_idx / 8;
        const int d8 = d0 + (v_idx % 8) * 8;
        const size_t off = qk_base + size_t(r) * size_t(HK) * 128u + size_t(d8);
        const uint4 ku = *(const device uint4*)(k + off);
        const vec<InT, 4> k0_in = as_type<vec<InT, 4>>(ku.xy);
        const vec<InT, 4> k1_in = as_type<vec<InT, 4>>(ku.zw);
        const vec<bfloat, 4> k0_bf = vec<bfloat, 4>(bfloat(k0_in[0]), bfloat(k0_in[1]), bfloat(k0_in[2]), bfloat(k0_in[3]));
        const vec<bfloat, 4> k1_bf = vec<bfloat, 4>(bfloat(k1_in[0]), bfloat(k1_in[1]), bfloat(k1_in[2]), bfloat(k1_in[3]));
        const uint4 k_packed = uint4(as_type<uint2>(k0_bf), as_type<uint2>(k1_bf));
        k_reg[h * 2 + e] = k_packed;
        *(threadgroup uint4*)(smem.qk.k64 + size_t(v_idx) * 8u) = k_packed;

        const uint4 qu = *(const device uint4*)(q + off);
        const vec<InT, 4> q0_in = as_type<vec<InT, 4>>(qu.xy);
        const vec<InT, 4> q1_in = as_type<vec<InT, 4>>(qu.zw);
        const vec<bfloat, 4> q0_bf = vec<bfloat, 4>(bfloat(q0_in[0]), bfloat(q0_in[1]), bfloat(q0_in[2]), bfloat(q0_in[3]));
        const vec<bfloat, 4> q1_bf = vec<bfloat, 4>(bfloat(q1_in[0]), bfloat(q1_in[1]), bfloat(q1_in[2]), bfloat(q1_in[3]));
        *(threadgroup uint4*)(smem.qk.q64 + size_t(v_idx) * 8u) = uint4(as_type<uint2>(q0_bf), as_type<uint2>(q1_bf));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
#pragma clang loop unroll(full)
      for (int e = 0; e < 4; ++e) {
        const int v_idx = tid + e * 256;
        const int r = v_idx / 16;
        const int d4 = d0 + (v_idx % 16) * 4;
        const size_t off = qk_base + size_t(r) * size_t(HK) * 128u + size_t(d4);
        const vec<InT, 4> kv = *(const device vec<InT, 4>*)(k + off);
        *(threadgroup vec<bfloat, 4>*)(smem.qk.k64 + size_t(v_idx) * 4u) = vec<bfloat, 4>(bfloat(kv[0]), bfloat(kv[1]), bfloat(kv[2]), bfloat(kv[3]));
        const vec<InT, 4> qv = *(const device vec<InT, 4>*)(q + off);
        *(threadgroup vec<bfloat, 4>*)(smem.qk.q64 + size_t(v_idx) * 4u) = vec<bfloat, 4>(bfloat(qv[0]), bfloat(qv[1]), bfloat(qv[2]), bfloat(qv[3]));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      k_reg[h * 2 + 0] = *(const threadgroup uint4*)(smem.qk.k64 + size_t(tid) * 8u);
      k_reg[h * 2 + 1] = *(const threadgroup uint4*)(smem.qk.k64 + size_t(tid + 256) * 8u);
    }
    op_qk64.run(tK64, tK64, c_kkt64);
    op_qk64.run(tQ64, tK64, c_qkt64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif
#endif

// Phase 2A helper: compute g_cum, beta, and factored exp tables in 1 simdgroup.
auto compute_2a = [&](int hv_h, int m_slot, bool write_g_cum) {
#if PREWORK
  const int r0 = c * 64 + int(lane);
  const int r1 = r0 + 32;
  const float ea = metal::precise::exp(float(A_log[hv_h]));
  const float dtb = float(dt_bias[hv_h]);
  float lg0 = 0.0f, lg1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  if (r0 < S) {
    const size_t row0 = size_t(b) * size_t(S) + size_t(r0);
    const size_t a_idx0 = row0 * size_t(A_STRIDE) + size_t(A_OFF) + size_t(hv_h);
    const size_t b_idx0 = row0 * size_t(B_STRIDE) + size_t(B_OFF) + size_t(hv_h);
#if WY_H_SPLIT2 != 0
    const float apd0 = float(a_in[a_idx0]) + dtb;
#else
    const float apd0 = float(InT(float(a_in[a_idx0]) + dtb));
#endif
#if (WY_V5 || WY_V6) && (WY_H_SPLIT2 == 0)
    const float sp0 = (apd0 > 20.0f) ? apd0 : ((apd0 < -20.0f) ? metal::fast::exp(apd0) : metal::fast::log(1.0f + metal::fast::exp(apd0)));
    lg0 = -(ea * sp0);
    const float bv0_f = float(b_in[b_idx0]);
    const float em0 = metal::fast::exp(-metal::abs(bv0_f));
    const float sy0 = metal::fast::divide(em0, 1.0f + em0);
    b0 = (bv0_f < 0.0f) ? sy0 : (1.0f - sy0);
#else
    const float sp0 = (apd0 > 20.0f) ? apd0 : ((apd0 < -20.0f) ? metal::precise::exp(apd0) : metal::log(1.0f + metal::precise::exp(apd0)));
    lg0 = -(ea * sp0);
#if WY_H_SPLIT2 != 0
    const float bv0_f = float(b_in[b_idx0]);
    const float em0 = metal::exp(-metal::abs(bv0_f));
    const float sy0 = em0 / (1.0f + em0);
    b0 = (bv0_f < 0.0f) ? sy0 : (1.0f - sy0);
#else
    const InT bv0 = b_in[b_idx0];
    const InT by0 = InT(1) / (InT(1) + metal::exp(metal::abs(bv0)));
    b0 = float(bv0 < InT(0) ? by0 : InT(1) - by0);
#endif
#endif
  }
  if (r1 < S) {
    const size_t row1 = size_t(b) * size_t(S) + size_t(r1);
    const size_t a_idx1 = row1 * size_t(A_STRIDE) + size_t(A_OFF) + size_t(hv_h);
    const size_t b_idx1 = row1 * size_t(B_STRIDE) + size_t(B_OFF) + size_t(hv_h);
#if WY_H_SPLIT2 != 0
    const float apd1 = float(a_in[a_idx1]) + dtb;
#else
    const float apd1 = float(InT(float(a_in[a_idx1]) + dtb));
#endif
#if (WY_V5 || WY_V6) && (WY_H_SPLIT2 == 0)
    const float sp1 = (apd1 > 20.0f) ? apd1 : ((apd1 < -20.0f) ? metal::fast::exp(apd1) : metal::fast::log(1.0f + metal::fast::exp(apd1)));
    lg1 = -(ea * sp1);
    const float bv1_f = float(b_in[b_idx1]);
    const float em1 = metal::fast::exp(-metal::abs(bv1_f));
    const float sy1 = metal::fast::divide(em1, 1.0f + em1);
    b1 = (bv1_f < 0.0f) ? sy1 : (1.0f - sy1);
#else
    const float sp1 = (apd1 > 20.0f) ? apd1 : ((apd1 < -20.0f) ? metal::precise::exp(apd1) : metal::log(1.0f + metal::precise::exp(apd1)));
    lg1 = -(ea * sp1);
#if WY_H_SPLIT2 != 0
    const float bv1_f = float(b_in[b_idx1]);
    const float em1 = metal::exp(-metal::abs(bv1_f));
    const float sy1 = em1 / (1.0f + em1);
    b1 = (bv1_f < 0.0f) ? sy1 : (1.0f - sy1);
#else
    const InT bv1 = b_in[b_idx1];
    const InT by1 = InT(1) / (InT(1) + metal::exp(metal::abs(bv1)));
    b1 = float(bv1 < InT(0) ? by1 : InT(1) - by1);
#endif
#endif
  }
#else
  const size_t gb0 = ((size_t(b) * size_t(S) + size_t(c) * 64u + size_t(lane)) * size_t(HV) + size_t(hv_h));
  const size_t gb1 = gb0 + 32u * size_t(HV);
#if (WY_V5 || WY_V6) && (WY_H_SPLIT2 == 0)
  const float lg0 = metal::fast::log(metal::max(float(g[gb0]), 1e-20f));
  const float lg1 = metal::fast::log(metal::max(float(g[gb1]), 1e-20f));
#else
  const float lg0 = metal::log(metal::max(float(g[gb0]), 1e-20f));
  const float lg1 = metal::log(metal::max(float(g[gb1]), 1e-20f));
#endif
  const float b0 = float(beta[gb0]);
  const float b1 = float(beta[gb1]);
#endif
  const float p0 = simd_prefix_inclusive_sum(lg0);
  const float tot0 = simd_broadcast(p0, ushort(31));
  const float p1 = tot0 + simd_prefix_inclusive_sum(lg1);
  if (write_g_cum) {
    const size_t gc_base = (((size_t(b) * size_t(HV) + size_t(hv_h)) * size_t(n_chunks) + size_t(c)) * 64u);
    g_cum[gc_base + size_t(lane)] = p0;
    g_cum[gc_base + size_t(32u + lane)] = p1;
  }
  smem.wy.meta[m_slot].g_cum_s[lane] = p0;
  smem.wy.meta[m_slot].g_cum_s[32u + lane] = p1;
  smem.wy.meta[m_slot].beta_s[lane] = b0;
  smem.wy.meta[m_slot].beta_s[32u + lane] = b1;
  const float mn = metal::min(simd_min(p0), simd_min(p1));
  const float mx = metal::max(simd_max(p0), simd_max(p1));
  const bool ok = (mn > -75.0f && mx < 75.0f);
#if (WY_V5 || WY_V6) && (WY_H_SPLIT2 == 0)
  constexpr float LOG2E_2A = 1.4426950408889634f;
  const float p0_l2 = p0 * LOG2E_2A;
  const float p1_l2 = p1 * LOG2E_2A;
  const float ep0 = ok ? metal::fast::exp2(p0_l2) : 1.0f;
  const float ep1 = ok ? metal::fast::exp2(p1_l2) : 1.0f;
  const float en0 = ok ? metal::fast::exp2(-p0_l2) : 1.0f;
  const float en1 = ok ? metal::fast::exp2(-p1_l2) : 1.0f;
  smem.wy.meta[m_slot].exp_pos_s[lane] = ep0;
  smem.wy.meta[m_slot].exp_pos_s[32u + lane] = ep1;
  smem.wy.meta[m_slot].exp_neg_s[lane] = en0;
  smem.wy.meta[m_slot].exp_neg_s[32u + lane] = en1;
  smem.wy.meta[m_slot].exp_lb_s[lane] = b0 * (ok ? ep0 : metal::fast::exp2(p0_l2));
  smem.wy.meta[m_slot].exp_lb_s[32u + lane] = b1 * (ok ? ep1 : metal::fast::exp2(p1_l2));
#else
  const float ep0 = ok ? metal::exp(p0) : 1.0f;
  const float ep1 = ok ? metal::exp(p1) : 1.0f;
  const float en0 = ok ? metal::exp(-p0) : 1.0f;
  const float en1 = ok ? metal::exp(-p1) : 1.0f;
  smem.wy.meta[m_slot].exp_pos_s[lane] = ep0;
  smem.wy.meta[m_slot].exp_pos_s[32u + lane] = ep1;
  smem.wy.meta[m_slot].exp_neg_s[lane] = en0;
  smem.wy.meta[m_slot].exp_neg_s[32u + lane] = en1;
  smem.wy.meta[m_slot].exp_lb_s[lane] = b0 * (ok ? ep0 : metal::exp(p0));
  smem.wy.meta[m_slot].exp_lb_s[32u + lane] = b1 * (ok ? ep1 : metal::exp(p1));
#endif
  if (lane == 0u) smem.wy.meta[m_slot].ok_flag = ok ? 1 : 0;
};

if (int(sg) < min(GQA, 2)) {
  compute_2a(hk * GQA + int(sg), int(sg), true);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Store A = tril((Q @ K^T) * exp(gamma[row] - gamma[col])) for all GQA heads right away, freeing c_qkt.
#if !PREWORK
if constexpr (metal::is_same_v<InT, bfloat>) {
#endif
  bool over_qk = false;
  const ulong hm_qk = tnx_held_mask<16>(c_qkt, over_qk);
  for (int gqa_i = 0; gqa_i < GQA; ++gqa_i) {
    const int hv = hk * GQA + gqa_i;
    const size_t a_base = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u) * 64u;
    const int m_idx = (gqa_i < 2) ? gqa_i : 0;
    if (gqa_i >= 2) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) compute_2a(hv, 0, true);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool use_factored = (smem.wy.meta[m_idx].ok_flag != 0);
#if PREWORK && WY_P1_SMEM_QK
    auto d_a = op_qk64_acc.template get_destination_cooperative_tensor<decltype(tQ64), decltype(tK64), bfloat>();
#else
    auto d_a = op_qk128.template get_destination_cooperative_tensor<decltype(tQ_in128), decltype(tK_in128), bfloat>();
#endif
    if (!over_qk && hm_qk == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(16, c_qkt, i, row, col) {
        if (row >= col) {
          const float dec = use_factored
              ? (smem.wy.meta[m_idx].exp_pos_s[row] * smem.wy.meta[m_idx].exp_neg_s[col])
              : metal::exp(smem.wy.meta[m_idx].g_cum_s[row] - smem.wy.meta[m_idx].g_cum_s[col]);
          d_a[i] = bfloat(c_qkt[i] * dec);
        } else {
          d_a[i] = bfloat(0.0f);
        }
      }
    } else {
      TNX_FOR_HELD(c_qkt, i, row, col) {
        if (row >= col) {
          const float dec = use_factored
              ? (smem.wy.meta[m_idx].exp_pos_s[row] * smem.wy.meta[m_idx].exp_neg_s[col])
              : metal::exp(smem.wy.meta[m_idx].g_cum_s[row] - smem.wy.meta[m_idx].g_cum_s[col]);
          d_a[i] = bfloat(c_qkt[i] * dec);
        } else {
          d_a[i] = bfloat(0.0f);
        }
      }
    }
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outA(a + a_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    d_a.store(outA);
  }
#if !PREWORK
} else {
  for (int gqa_i = 0; gqa_i < GQA; ++gqa_i) {
    const int hv = hk * GQA + gqa_i;
    const size_t a_base = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u) * 64u;
    const int m_idx = (gqa_i < 2) ? gqa_i : 0;
    if (gqa_i >= 2) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) compute_2a(hv, 0, true);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool use_factored = (smem.wy.meta[m_idx].ok_flag != 0);
    auto d_a = op_qk64.template get_destination_cooperative_tensor<decltype(tQ64), decltype(tK64), bfloat>();
    TNX_FOR_HELD(c_qkt64, i, row, col) {
      if (row >= col) {
        const float dec = use_factored
            ? (smem.wy.meta[m_idx].exp_pos_s[row] * smem.wy.meta[m_idx].exp_neg_s[col])
            : metal::exp(smem.wy.meta[m_idx].g_cum_s[row] - smem.wy.meta[m_idx].g_cum_s[col]);
        d_a[i] = bfloat(c_qkt64[i] * dec);
      } else {
        d_a[i] = bfloat(0.0f);
      }
    }
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outA(a + a_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    d_a.store(outA);
  }
}
#endif

// Preserve meta[1] in registers across gqa_i == 0 (since Phase 2D rhs64 overwrites bytes 8,192..16,383).
float m1_gc = 0.0f, m1_bt = 0.0f, m1_en = 0.0f, m1_elb = 0.0f;
int m1_ok = 1;
if constexpr (GQA >= 2) {
  if (tid < 64) {
    m1_gc = smem.wy.meta[1].g_cum_s[tid];
    m1_bt = smem.wy.meta[1].beta_s[tid];
    m1_en = smem.wy.meta[1].exp_neg_s[tid];
    m1_elb = smem.wy.meta[1].exp_lb_s[tid];
    m1_ok = smem.wy.meta[1].ok_flag;
  }
}

// Phase 2B..2D: Loop over GQA heads sharing (c, hk), always using meta[0].
for (int gqa_i = 0; gqa_i < GQA; ++gqa_i) {
  const int hv = hk * GQA + gqa_i;
  const size_t ch_base = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u) * 128u;
  if (gqa_i == 1) {
    if (tid < 64) {
      smem.wy.meta[0].g_cum_s[tid] = m1_gc;
      smem.wy.meta[0].beta_s[tid] = m1_bt;
      smem.wy.meta[0].exp_neg_s[tid] = m1_en;
      smem.wy.meta[0].exp_lb_s[tid] = m1_elb;
      if (tid == 0) smem.wy.meta[0].ok_flag = m1_ok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (gqa_i >= 2 || (GQA > 2 && gqa_i == 0)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) compute_2a(hv, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const bool use_factored = (smem.wy.meta[0].ok_flag != 0);

  // Cache beta for this thread's rows BEFORE Step 3/Phase 2D overwrites meta[0].
  const int r0_t = tid / 8;
  const int r1_t = 32 + r0_t;
#if PREWORK
  const int r_v0 = (tid / 16) * 4;
  const int d_v4 = (tid % 16) * 4;
#if WY_PREP_NAX == 0
  float bt_v[4];
#pragma clang loop unroll(full)
  for (int rr = 0; rr < 4; ++rr) bt_v[rr] = smem.wy.meta[0].beta_s[r_v0 + rr];
#if (WY_V4 != 0) || (WY_V6 != 0)
  float bt_v8[8];
#pragma clang loop unroll(full)
  for (int rr = 0; rr < 8; ++rr) bt_v8[rr] = smem.wy.meta[0].beta_s[int(sg) * 8 + rr];
#endif
#endif
#else
  const float beta0 = smem.wy.meta[0].beta_s[r0_t];
  const float beta1 = smem.wy.meta[0].beta_s[r1_t];
  const float exp_g0 = smem.wy.meta[0].exp_lb_s[r0_t];
  const float exp_g1 = smem.wy.meta[0].exp_lb_s[r1_t];
  float beta_f4[4];
  if constexpr (sizeof(InT) == 4) {
#pragma clang loop unroll(full)
    for (int e = 0; e < 4; ++e) {
      beta_f4[e] = smem.wy.meta[0].beta_s[(uint(tid) / 16u) + uint(e) * 16u];
    }
  }
#endif

  // 2B: Populate f_blk[0..1] (float 32x32 diag blocks) and scratch32 (bfloat 32x32 L10 block).
#if !PREWORK
  if constexpr (metal::is_same_v<InT, bfloat>) {
#endif
    bool over_qk = false;
    const ulong hm_qk = tnx_held_mask<16>(c_kkt, over_qk);
    if (!over_qk && hm_qk == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(16, c_kkt, i, row, col) {
        float val = 0.0f;
        if (row > col) {
          val = c_kkt[i] * (use_factored
              ? (smem.wy.meta[0].exp_lb_s[row] * smem.wy.meta[0].exp_neg_s[col])
              : (smem.wy.meta[0].beta_s[row] * metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])));
        }
        if (row < 32 && col < 32) {
          smem.wy.top.f_blk[0][row * F_STR + col] = val;
        } else if (row >= 32 && col >= 32) {
          smem.wy.top.f_blk[1][(row - 32) * F_STR + (col - 32)] = val;
        } else if (row >= 32 && col < 32) {
          smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
        }
      }
    } else {
      TNX_FOR_HELD(c_kkt, i, row, col) {
        float val = 0.0f;
        if (row > col) {
          val = c_kkt[i] * (use_factored
              ? (smem.wy.meta[0].exp_lb_s[row] * smem.wy.meta[0].exp_neg_s[col])
              : (smem.wy.meta[0].beta_s[row] * metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])));
        }
        if (row < 32 && col < 32) {
          smem.wy.top.f_blk[0][row * F_STR + col] = val;
        } else if (row >= 32 && col >= 32) {
          smem.wy.top.f_blk[1][(row - 32) * F_STR + (col - 32)] = val;
        } else if (row >= 32 && col < 32) {
          smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
        }
      }
    }
#if !PREWORK
  } else {
    TNX_FOR_HELD(c_kkt64, i, row, col) {
      float val = 0.0f;
      if (row > col) {
        val = c_kkt64[i] * (use_factored
            ? (smem.wy.meta[0].exp_lb_s[row] * smem.wy.meta[0].exp_neg_s[col])
            : (smem.wy.meta[0].beta_s[row] * metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])));
      }
      if (row < 32 && col < 32) {
        smem.wy.top.f_blk[0][row * F_STR + col] = val;
      } else if (row >= 32 && col >= 32) {
        smem.wy.top.f_blk[1][(row - 32) * F_STR + (col - 32)] = val;
      } else if (row >= 32 && col < 32) {
        smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
      }
    }
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 1A: Simdgroup-register 4x4 -> 8x8 inversion across all 8 simdgroups (0 internal TG barriers!).
  {
    const int pair = int(sg) / 4;
    const int b8 = (int(sg) % 4) * 8;
    threadgroup float* blk = smem.wy.top.f_blk[pair];
    const bool hi = (lane >= 16u);
    const uint l16 = lane & 15u;
    const int r4 = int(l16 >> 2);
    const int c4 = int(l16 & 3u);
    const int base4 = b8 + (hi ? 4 : 0);
    const float l_diag = (r4 > c4) ? blk[(base4 + r4) * F_STR + (base4 + c4)] : 0.0f;
    const float l_off = (!hi) ? blk[(b8 + 4 + r4) * F_STR + (b8 + c4)] : 0.0f;
    const uint hbase = hi ? 16u : 0u;
    const float l10 = simd_shuffle(l_diag, hbase + 4u);
    const float l20 = simd_shuffle(l_diag, hbase + 8u);
    const float l21 = simd_shuffle(l_diag, hbase + 9u);
    const float l30 = simd_shuffle(l_diag, hbase + 12u);
    const float l31 = simd_shuffle(l_diag, hbase + 13u);
    const float l32 = simd_shuffle(l_diag, hbase + 14u);
    const float t10 = -l10;
    const float t21 = -l21;
    const float t32 = -l32;
    const float t20 = metal::fma(l21, l10, -l20);
    const float t31 = metal::fma(l32, l21, -l31);
    const float t30 = metal::fma(-l32, t20, metal::fma(-l31, t10, -l30));
    float t_self = (r4 == c4) ? 1.0f : 0.0f;
    if (r4 == 1 && c4 == 0) t_self = t10;
    else if (r4 == 2 && c4 == 0) t_self = t20;
    else if (r4 == 2 && c4 == 1) t_self = t21;
    else if (r4 == 3 && c4 == 0) t_self = t30;
    else if (r4 == 3 && c4 == 1) t_self = t31;
    else if (r4 == 3 && c4 == 2) t_self = t32;

    float s_val = 0.0f;
#pragma clang loop unroll(full)
    for (int kk = 0; kk < 4; ++kk) {
      const float tk = simd_shuffle(t_self, uint(16 + r4 * 4 + kk));
      const float lk = simd_shuffle(l_off, uint(kk * 4 + c4));
      if (kk <= r4) s_val = metal::fma(tk, lk, s_val);
    }
    float t_off = 0.0f;
#pragma clang loop unroll(full)
    for (int kk = 0; kk < 4; ++kk) {
      const float sk = simd_shuffle(s_val, uint(r4 * 4 + kk));
      const float tk = simd_shuffle(t_self, uint(kk * 4 + c4));
      if (kk >= c4) t_off = metal::fma(sk, tk, t_off);
    }
    if (!hi) {
      blk[(b8 + 4 + r4) * F_STR + (b8 + c4)] = -t_off;
    }
    if (r4 >= c4) {
      blk[(base4 + r4) * F_STR + (base4 + c4)] = t_self;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 1B: Merge 8x8 -> 16x16 across all 256 threads (2 barriers).
  {
    const int pair = tid / 128;
    const int lid = tid % 128;
    const int sub = (lid / 64) * 16;
    const int r = (lid % 64) / 8;
    const int cc = lid % 8;
    threadgroup float* blk = smem.wy.top.f_blk[pair];
    float s = 0.0f;
    for (int kk = 0; kk <= r; ++kk) {
      s = metal::fma(blk[(sub + 8 + r) * F_STR + (sub + 8 + kk)], blk[(sub + 8 + kk) * F_STR + (sub + cc)], s);
    }
    blk[(sub + r) * F_STR + (sub + 8 + cc)] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (int kk = cc; kk < 8; ++kk) {
      s = metal::fma(blk[(sub + r) * F_STR + (sub + 8 + kk)], blk[(sub + kk) * F_STR + (sub + cc)], s);
    }
    blk[(sub + 8 + r) * F_STR + (sub + cc)] = -s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 2: Merge (0,1) inside f_blk[0] and (2,3) inside f_blk[1] using all 256 threads + unused [0..15][16..31] (2 barriers),
  // or under WY_STEP2_NAX!=0 convert T00/T11/L10 directly to bf16 into t_bf/scratch32_b and run 16x16x16 NAX across sg 0,1.
  if constexpr (WY_STEP2_NAX != 0) {
    const int r_s2 = tid / 8;
    const int c4_s2 = (tid % 8) * 4;
    const bool upper_zero = ((r_s2 & ~3) < c4_s2);
    const float4 f0 = upper_zero ? float4(0.0f) : *(const threadgroup float4*)(smem.wy.top.f_blk[0] + r_s2 * F_STR + c4_s2);
    const float4 f1 = upper_zero ? float4(0.0f) : *(const threadgroup float4*)(smem.wy.top.f_blk[1] + r_s2 * F_STR + c4_s2);
    const vec<bfloat, 4> bv0 = vec<bfloat, 4>(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
    const vec<bfloat, 4> bv1 = vec<bfloat, 4>(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s2 * 64 + 32 + c4_s2) = vec<bfloat, 4>(bfloat(0.0f));
    if (r_s2 < 16) {
      if (c4_s2 < 16) {
        *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s2 * 64 + c4_s2) = bv0;
        *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + (32 + r_s2) * 64 + 32 + c4_s2) = bv1;
      } else {
        *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s2 * 64 + c4_s2) = vec<bfloat, 4>(bfloat(0.0f));
        *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + (32 + r_s2) * 64 + 32 + c4_s2) = vec<bfloat, 4>(bfloat(0.0f));
      }
    } else {
      if (c4_s2 >= 16) {
        *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s2 * 64 + c4_s2) = bv0;
        *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + (32 + r_s2) * 64 + 32 + c4_s2) = bv1;
      } else {
        *(threadgroup vec<bfloat, 4>*)(smem.wy.scratch32_b + (r_s2 - 16) * 16 + c4_s2) = bv0;
        *(threadgroup vec<bfloat, 4>*)(smem.wy.scratch32_b + 256 + (r_s2 - 16) * 16 + c4_s2) = bv1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u || sg == 1u) {
      const int pair = int(sg);
      const int blk_off = pair * (32 * 64 + 32);
      constexpr auto m16_desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
      matmul2d<m16_desc, execution_simdgroup> op16;
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT_lo(
          smem.wy.top.s3_t.t_bf + blk_off, dextents<int32_t, 2>(16, 16), array<int32_t, 2>({1, 64}));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT_hi(
          smem.wy.top.s3_t.t_bf + blk_off + 16 * 64 + 16, dextents<int32_t, 2>(16, 16), array<int32_t, 2>({1, 64}));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT_10(
          smem.wy.top.s3_t.t_bf + blk_off + 16 * 64, dextents<int32_t, 2>(16, 16), array<int32_t, 2>({1, 64}));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tL_10(
          smem.wy.scratch32_b + pair * 256, dextents<int32_t, 2>(16, 16), array<int32_t, 2>({1, 16}));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tS_16(
          smem.wy.scratch32_b + 512 + pair * 256, dextents<int32_t, 2>(16, 16), array<int32_t, 2>({1, 16}));

      auto c_s = op16.template get_destination_cooperative_tensor<decltype(tT_hi), decltype(tL_10), float>();
      op16.run(tT_hi, tL_10, c_s);
      auto d_s = op16.template get_destination_cooperative_tensor<decltype(tT_hi), decltype(tL_10), bfloat>();
      TNX_FOR_HELD_V(c_s, i) d_s[i] = bfloat(c_s[i]);
      d_s.store(tS_16);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      auto c_t = op16.template get_destination_cooperative_tensor<decltype(tS_16), decltype(tT_lo), float>();
      op16.run(tS_16, tT_lo, c_t);
      auto d_t = op16.template get_destination_cooperative_tensor<decltype(tS_16), decltype(tT_lo), bfloat>();
      TNX_FOR_HELD_V(c_t, i) d_t[i] = bfloat(-c_t[i]);
      d_t.store(tT_10);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const int pair = tid / 128;
    const int lid = tid % 128;
    threadgroup float* blk = smem.wy.top.f_blk[pair];
#pragma clang loop unroll(full)
    for (int e = 0; e < 2; ++e) {
      const int idx = lid + e * 128;
      const int r = idx / 16;
      const int cc = idx % 16;
      float s = 0.0f;
      for (int kk = 0; kk <= r; ++kk) {
        s = metal::fma(blk[(16 + r) * F_STR + (16 + kk)], blk[(16 + kk) * F_STR + cc], s);
      }
      blk[r * F_STR + (16 + cc)] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (int e = 0; e < 2; ++e) {
      const int idx = lid + e * 128;
      const int r = idx / 16;
      const int cc = idx % 16;
      float s = 0.0f;
      for (int kk = cc; kk < 16; ++kk) {
        s = metal::fma(blk[r * F_STR + (16 + kk)], blk[kk * F_STR + cc], s);
      }
      blk[(16 + r) * F_STR + cc] = -s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 3: Pack T00, T11 into t_bf (L10_bf is already in scratch32!), compute T10 = -(T11 @ L10) @ T00 via NAX matmul2d(32, 32, 32),
  // and write column-scaled T_w directly to smem.mat.t_bf (eliminating extra reload barriers!).
  const int r_s3 = tid / 8;
  const int c4_s3 = (tid % 8) * 4;
  vec<bfloat, 4> b0_s3, b1_s3;
  if constexpr (WY_STEP2_NAX != 0) {
    b0_s3 = *(const threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s3 * 64 + c4_s3);
    b1_s3 = *(const threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + (32 + r_s3) * 64 + 32 + c4_s3);
  } else {
    const bool upper_zero = ((r_s3 & ~3) < c4_s3);
    const float4 f0 = upper_zero ? float4(0.0f) : *(const threadgroup float4*)(smem.wy.top.f_blk[0] + r_s3 * F_STR + c4_s3);
    const float4 f1 = upper_zero ? float4(0.0f) : *(const threadgroup float4*)(smem.wy.top.f_blk[1] + r_s3 * F_STR + c4_s3);
    b0_s3 = vec<bfloat, 4>(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
    b1_s3 = vec<bfloat, 4>(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s3 * 64 + c4_s3) = b0_s3;
    *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + r_s3 * 64 + 32 + c4_s3) = vec<bfloat, 4>(bfloat(0.0f));
    *(threadgroup vec<bfloat, 4>*)(smem.wy.top.s3_t.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_s3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr auto m32_desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<m32_desc, execution_simdgroups<8>> op32;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT00(smem.wy.top.s3_t.t_bf, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT11(smem.wy.top.s3_t.t_bf + 32 * 64 + 32, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT10(smem.wy.top.s3_t.t_bf + 32 * 64, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tS32(smem.wy.scratch32, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 32}));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tS32b(smem.wy.scratch32_b, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 32}));

  auto c_b = op32.template get_destination_cooperative_tensor<decltype(tT11), decltype(tS32), float>();
  op32.run(tT11, tS32, c_b);
  auto d_b = op32.template get_destination_cooperative_tensor<decltype(tT11), decltype(tS32), bfloat>();
  bool over_b = false;
  const ulong hm_b = tnx_held_mask<8>(c_b, over_b);
  if (!over_b && hm_b == TNX_FULL_MASK(8)) {
#pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) d_b[i] = bfloat(c_b[i]);
  } else {
    TNX_FOR_HELD_V(c_b, i) d_b[i] = bfloat(c_b[i]);
  }
  d_b.store(tS32b);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto c_t10 = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), float>();
  op32.run(tS32b, tT00, c_t10);

  // Phase 2D:
  // When (PREWORK || InT == bfloat) && WY_PREP_NAX:
  //   Scale T columns directly in registers from b0_s3, b1_s3, and c_t10 while meta[0] is intact.
  if constexpr ((PREWORK || metal::is_same_v<InT, bfloat>) && (WY_PREP_NAX != 0)) {
    auto d_t10_w = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), bfloat>();
    auto d_t10_u = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), bfloat>();
    if (!over_b && hm_b == TNX_FULL_MASK(8)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(8, c_t10, i, row, col) {
        (void)row;
        const float tv = -c_t10[i];
        d_t10_w[i] = bfloat(tv * smem.wy.meta[0].exp_lb_s[col]);
        d_t10_u[i] = bfloat(tv * smem.wy.meta[0].beta_s[col]);
      }
    } else {
      TNX_FOR_HELD(c_t10, i, row, col) {
        (void)row;
        const float tv = -c_t10[i];
        d_t10_w[i] = bfloat(tv * smem.wy.meta[0].exp_lb_s[col]);
        d_t10_u[i] = bfloat(tv * smem.wy.meta[0].beta_s[col]);
      }
    }
    const vec<float, 4> eg0_v = vec<float, 4>(
        smem.wy.meta[0].exp_lb_s[c4_s3 + 0], smem.wy.meta[0].exp_lb_s[c4_s3 + 1],
        smem.wy.meta[0].exp_lb_s[c4_s3 + 2], smem.wy.meta[0].exp_lb_s[c4_s3 + 3]);
    const vec<float, 4> eg1_v = vec<float, 4>(
        smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 0], smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 1],
        smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 2], smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 3]);
    const vec<bfloat, 4> b0_w = vec<bfloat, 4>(vec<float, 4>(b0_s3) * eg0_v);
    const vec<bfloat, 4> b1_w = vec<bfloat, 4>(vec<float, 4>(b1_s3) * eg1_v);
    const vec<float, 4> bt0_v = vec<float, 4>(
        smem.wy.meta[0].beta_s[c4_s3 + 0], smem.wy.meta[0].beta_s[c4_s3 + 1],
        smem.wy.meta[0].beta_s[c4_s3 + 2], smem.wy.meta[0].beta_s[c4_s3 + 3]);
    const vec<float, 4> bt1_v = vec<float, 4>(
        smem.wy.meta[0].beta_s[32 + c4_s3 + 0], smem.wy.meta[0].beta_s[32 + c4_s3 + 1],
        smem.wy.meta[0].beta_s[32 + c4_s3 + 2], smem.wy.meta[0].beta_s[32 + c4_s3 + 3]);
    const vec<bfloat, 4> b0_u = vec<bfloat, 4>(vec<float, 4>(b0_s3) * bt0_v);
    const vec<bfloat, 4> b1_u = vec<bfloat, 4>(vec<float, 4>(b1_s3) * bt1_v);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto wy128_desc = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<wy128_desc, execution_simdgroups<8>> op_wy128;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tTw(smem.mat.t_bf, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

#if !PREWORK && WY_FAST
    // Stage T_u in smem.mat.rhs64 simultaneously with T_w in smem.mat.t_bf (eliminates 2 barriers/head + overlaps W & U).
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_w;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_w;
    d_t10_w.store(tT10);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tTu10(smem.mat.rhs64 + 32 * 64, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
    *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + r_s3 * 64 + c4_s3) = b0_u;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + r_s3 * 64 + 32 + c4_s3) = vec<bfloat, 4>(bfloat(0.0f));
    *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + (32 + r_s3) * 64 + 32 + c4_s3) = b1_u;
    d_t10_u.store(tTu10);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tTu(smem.mat.rhs64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_in((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, HK * 128}));
    const size_t v_base = (size_t(b) * size_t(S) + size_t(c) * 64u) * size_t(HV) * 128u + size_t(hv) * 128u;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV_in((device bfloat*)v + v_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, HV * 128}));
#if WY_V3
    {
      auto c_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), float>();
      op_wy128.run(tTw, tK_in, c_w);
      auto d_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), bfloat>();
      bool over_w = false;
      const ulong hm_w = tnx_held_mask<32>(c_w, over_w);
      if (!over_w && hm_w == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_w[i] = bfloat(c_w[i]);
      } else {
        TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(w + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_w.store(outW);
    }
    {
      auto c_u = op_wy128.template get_destination_cooperative_tensor<decltype(tTu), decltype(tV_in), float>();
      op_wy128.run(tTu, tV_in, c_u);
      auto d_u = op_wy128.template get_destination_cooperative_tensor<decltype(tTu), decltype(tV_in), bfloat>();
      bool over_u = false;
      const ulong hm_u = tnx_held_mask<32>(c_u, over_u);
      if (!over_u && hm_u == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
    }
#else
    auto c_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), float>();
    auto c_u = op_wy128.template get_destination_cooperative_tensor<decltype(tTu), decltype(tV_in), float>();
    op_wy128.run(tTw, tK_in, c_w);
    op_wy128.run(tTu, tV_in, c_u);

    {
      auto d_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), bfloat>();
      bool over_w = false;
      const ulong hm_w = tnx_held_mask<32>(c_w, over_w);
      if (!over_w && hm_w == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_w[i] = bfloat(c_w[i]);
      } else {
        TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(w + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_w.store(outW);
    }
    {
      auto d_u = op_wy128.template get_destination_cooperative_tensor<decltype(tTu), decltype(tV_in), bfloat>();
      bool over_u = false;
      const ulong hm_u = tnx_held_mask<32>(c_u, over_u);
      if (!over_u && hm_u == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
    }
#endif
    if (gqa_i + 1 < GQA) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#else
#if PREWORK && WY_V3 && !WY_V4
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_w;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_w;
    d_t10_w.store(tT10);

    // Compute all 128 V channels in one 32-lane coalesced pass: lanes 0..15 -> rhs64 (h=0), lanes 16..31 -> regs (h=1).
    vec<bfloat, 4> v_h1[8];
    const int r_vsg = int(sg) * 8;
    {
      const size_t ch_v = size_t(2 * HK * 128 + hv * 128) + size_t(lane) * 4u;
      vec<InT, 4> cw[4];
      {
        const device InT* wp = conv_w + ch_v * 4u;
        if constexpr (sizeof(InT) == 2) {
          const uint4 w0 = *(const device uint4*)(wp);
          const uint4 w1 = *(const device uint4*)(wp + 8u);
          cw[0] = as_type<vec<InT, 4>>(w0.xy);
          cw[1] = as_type<vec<InT, 4>>(w0.zw);
          cw[2] = as_type<vec<InT, 4>>(w1.xy);
          cw[3] = as_type<vec<InT, 4>>(w1.zw);
        } else {
          for (int i = 0; i < 4; ++i) cw[i] = *(const device vec<InT, 4>*)(wp + size_t(i) * 4u);
        }
      }
      vec<InT, 4> t0 = load_qkv_row(r_vsg - 3, ch_v);
      vec<InT, 4> t1 = load_qkv_row(r_vsg - 2, ch_v);
      vec<InT, 4> t2 = load_qkv_row(r_vsg - 1, ch_v);
#pragma clang loop unroll_count(2)
      for (int rr = 0; rr < 8; ++rr) {
        const int lr = r_vsg + rr;
        const int gr = c * 64 + lr;
        vec<bfloat, 4> v_act = vec<bfloat, 4>(bfloat(0.0f));
        if (gr < S) {
          const vec<InT, 4> t3 = load_qkv_row(lr, ch_v);
          if (gr >= S - 3) {
            *(device vec<InT, 4>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
          }
          v_act = vec<bfloat, 4>(eval_conv_silu4(t0, t1, t2, t3, cw));
          t0 = t1; t1 = t2; t2 = t3;
        }
        if (lane < 16u) {
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(lane) * 4u) = v_act;
        } else {
          v_h1[rr] = v_act;
        }
      }
    }
#if PREWORK && WY_P1_SMEM_QK
    if (gqa_i == 0) {
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    // W = T_w @ K_dev ([64, 64] @ [64, 128])
    {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_in((device bfloat*)k_out + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
      auto c_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), float>();
      op_wy128.run(tTw, tK_in, c_w);
      auto d_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), bfloat>();
      bool over_w = false;
      const ulong hm_w = tnx_held_mask<32>(c_w, over_w);
      if (!over_w && hm_w == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_w[i] = bfloat(c_w[i]);
      } else {
        TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(w + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_w.store(outW);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_u;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_u;
    d_t10_u.store(tT10);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto wy64_desc = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<wy64_desc, execution_simdgroups<8>> op_wy64;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT(smem.mat.t_bf, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tR64(smem.mat.rhs64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    auto c_wy_probe = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
    bool over_wy = false;
    const ulong hm_wy = tnx_held_mask<16>(c_wy_probe, over_wy);

    {
      auto c_u0 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u0);
      auto d_u0 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u0[i] = bfloat(c_u0[i]);
      } else {
        TNX_FOR_HELD_V(c_u0, i) d_u0[i] = bfloat(c_u0[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU0(u + ch_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u0.store(outU0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane >= 16u) {
#pragma clang loop unroll(full)
      for (int rr = 0; rr < 8; ++rr) {
        *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(r_vsg + rr) * 64u + size_t(lane - 16u) * 4u) = v_h1[rr];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto c_u1 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u1);
      auto d_u1 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u1[i] = bfloat(c_u1[i]);
      } else {
        TNX_FOR_HELD_V(c_u1, i) d_u1[i] = bfloat(c_u1[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU1(u + ch_base + 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u1.store(outU1);
    }
    if (gqa_i + 1 < GQA) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_w;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_w;
    d_t10_w.store(tT10);
#if PREWORK && WY_P1_SMEM_QK
    if (gqa_i == 0) {
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    // W = T_w @ K_dev ([64, 64] @ [64, 128])
    {
#if PREWORK
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_in((device bfloat*)k_out + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
#else
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_in((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, HK * 128}));
#endif
      auto c_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), float>();
      op_wy128.run(tTw, tK_in, c_w);
      auto d_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), bfloat>();
      bool over_w = false;
      const ulong hm_w = tnx_held_mask<32>(c_w, over_w);
      if (!over_w && hm_w == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_w[i] = bfloat(c_w[i]);
      } else {
        TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(w + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_w.store(outW);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
#if !PREWORK
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_u;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_u;
    d_t10_u.store(tT10);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // U = T_u @ V_dev ([64, 64] @ [64, 128]) directly via op_wy128 (0 rhs64 staging, 1 barrier).
    {
      const size_t v_base = (size_t(b) * size_t(S) + size_t(c) * 64u) * size_t(HV) * 128u + size_t(hv) * 128u;
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV_in((device bfloat*)v + v_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, HV * 128}));
      auto c_u = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tV_in), float>();
      op_wy128.run(tTw, tV_in, c_u);
      auto d_u = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tV_in), bfloat>();
      bool over_u = false;
      const ulong hm_u = tnx_held_mask<32>(c_u, over_u);
      if (!over_u && hm_u == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
      if (gqa_i + 1 < GQA) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#else
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_u;
    *(threadgroup vec<bfloat, 4>*)(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_u;
    d_t10_u.store(tT10);

    constexpr auto wy64_desc = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<wy64_desc, execution_simdgroups<8>> op_wy64;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT(smem.mat.t_bf, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tR64(smem.mat.rhs64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    auto c_wy_probe = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
    bool over_wy = false;
    const ulong hm_wy = tnx_held_mask<16>(c_wy_probe, over_wy);

#if (WY_V6 != 0) && (WY_V6_VCONV4 != 0)
    // Compute all 128 V channels in one 32-lane coalesced pass: lanes 0..15 -> rhs64 (h=0), lanes 16..31 -> regs (h=1).
    vec<bfloat, 4> v_h1[8];
    const int r_vsg = int(sg) * 8;
    {
      const size_t ch_v = size_t(2 * HK * 128 + hv * 128) + size_t(lane) * 4u;
      vec<InT, 4> cw[4];
      {
        const device InT* wp = conv_w + ch_v * 4u;
        if constexpr (sizeof(InT) == 2) {
          const uint4 w0 = *(const device uint4*)(wp);
          const uint4 w1 = *(const device uint4*)(wp + 8u);
          cw[0] = as_type<vec<InT, 4>>(w0.xy);
          cw[1] = as_type<vec<InT, 4>>(w0.zw);
          cw[2] = as_type<vec<InT, 4>>(w1.xy);
          cw[3] = as_type<vec<InT, 4>>(w1.zw);
        } else {
          for (int i = 0; i < 4; ++i) cw[i] = *(const device vec<InT, 4>*)(wp + size_t(i) * 4u);
        }
      }
      vec<InT, 4> t0 = load_qkv_row(r_vsg - 3, ch_v);
      vec<InT, 4> t1 = load_qkv_row(r_vsg - 2, ch_v);
      vec<InT, 4> t2 = load_qkv_row(r_vsg - 1, ch_v);
#pragma clang loop unroll_count(2)
      for (int rr = 0; rr < 8; ++rr) {
        const int lr = r_vsg + rr;
        const int gr = c * 64 + lr;
        vec<bfloat, 4> v_act = vec<bfloat, 4>(bfloat(0.0f));
        if (gr < S) {
          const vec<InT, 4> t3 = load_qkv_row(lr, ch_v);
          if (gr >= S - 3) {
            *(device vec<InT, 4>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
          }
          v_act = vec<bfloat, 4>(eval_conv_silu4(t0, t1, t2, t3, cw));
          t0 = t1; t1 = t2; t2 = t3;
        }
        if (lane < 16u) {
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(lane) * 4u) = v_act;
        } else {
          v_h1[rr] = v_act;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto c_u0 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u0);
      auto d_u0 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u0[i] = bfloat(c_u0[i]);
      } else {
        TNX_FOR_HELD_V(c_u0, i) d_u0[i] = bfloat(c_u0[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU0(u + ch_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u0.store(outU0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane >= 16u) {
#pragma clang loop unroll(full)
      for (int rr = 0; rr < 8; ++rr) {
        *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(r_vsg + rr) * 64u + size_t(lane - 16u) * 4u) = v_h1[rr];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto c_u1 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u1);
      auto d_u1 = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u1[i] = bfloat(c_u1[i]);
      } else {
        TNX_FOR_HELD_V(c_u1, i) d_u1[i] = bfloat(c_u1[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU1(u + ch_base + 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u1.store(outU1);
    }
    if (gqa_i + 1 < GQA) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif (WY_V4 != 0) || (WY_V6 != 0)
#pragma clang loop unroll(disable)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
      const int r_vsg = int(sg) * 8;
      const int d_v2 = int(lane) * 2;
      const size_t ch_v = size_t(2 * HK * 128 + hv * 128 + d0 + d_v2);
      vec<InT, 4> cw0, cw1;
      {
        const device InT* wp = conv_w + ch_v * 4u;
        if constexpr (sizeof(InT) == 2) {
          const uint4 wu = *(const device uint4*)(wp);
          cw0 = as_type<vec<InT, 4>>(wu.xy);
          cw1 = as_type<vec<InT, 4>>(wu.zw);
        } else {
          cw0 = *(const device vec<InT, 4>*)(wp);
          cw1 = *(const device vec<InT, 4>*)(wp + 4u);
        }
      }
      vec<InT, 2> t0 = load_qkv_row2(r_vsg - 3, ch_v);
      vec<InT, 2> t1 = load_qkv_row2(r_vsg - 2, ch_v);
      vec<InT, 2> t2 = load_qkv_row2(r_vsg - 1, ch_v);
#pragma clang loop unroll_count(2)
      for (int rr = 0; rr < 8; ++rr) {
        const int lr = r_vsg + rr;
        const int gr = c * 64 + lr;
        if (gr < S) {
          const vec<InT, 2> t3 = load_qkv_row2(lr, ch_v);
          if (gr >= S - 3) {
            *(device vec<InT, 2>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
          }
          const vec<InT, 2> act = eval_conv_silu2(t0, t1, t2, t3, cw0, cw1);
          *(threadgroup vec<bfloat, 2>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v2)) = vec<bfloat, 2>(act);
          t0 = t1; t1 = t2; t2 = t3;
        } else {
          *(threadgroup vec<bfloat, 2>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v2)) = vec<bfloat, 2>(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto c_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u);
      auto d_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
      if (h == 0 || gqa_i + 1 < GQA) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#else
#pragma clang loop unroll(disable)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
      const size_t ch_v = size_t(2 * HK * 128 + hv * 128 + d0 + d_v4);
      vec<InT, 4> cw[4];
      {
        const device InT* wp = conv_w + ch_v * 4u;
        if constexpr (sizeof(InT) == 2) {
          const uint4 w0 = *(const device uint4*)(wp);
          const uint4 w1 = *(const device uint4*)(wp + 8u);
          cw[0] = as_type<vec<InT, 4>>(w0.xy);
          cw[1] = as_type<vec<InT, 4>>(w0.zw);
          cw[2] = as_type<vec<InT, 4>>(w1.xy);
          cw[3] = as_type<vec<InT, 4>>(w1.zw);
        } else {
          for (int i = 0; i < 4; ++i) cw[i] = *(const device vec<InT, 4>*)(wp + size_t(i) * 4u);
        }
      }
      vec<InT, 4> t0 = load_qkv_row(r_v0 - 3, ch_v);
      vec<InT, 4> t1 = load_qkv_row(r_v0 - 2, ch_v);
      vec<InT, 4> t2 = load_qkv_row(r_v0 - 1, ch_v);
#pragma clang loop unroll_count(2)
      for (int rr = 0; rr < 4; ++rr) {
        const int lr = r_v0 + rr;
        const int gr = c * 64 + lr;
        if (gr < S) {
          const vec<InT, 4> t3 = load_qkv_row(lr, ch_v);
          if (gr >= S - 3) {
            *(device vec<InT, 4>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
          }
          const vec<InT, 4> act = eval_conv_silu4(t0, t1, t2, t3, cw);
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v4)) = vec<bfloat, 4>(act);
          t0 = t1; t1 = t2; t2 = t3;
        } else {
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v4)) = vec<bfloat, 4>(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto c_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u);
      auto d_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
      if (h == 0 || gqa_i + 1 < GQA) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
#endif
#endif
#if PREWORK && (WY_PREP_NAX != 0)
  }
#else
  } else {
    // Fallback when !WY_PREP_NAX or (!PREWORK && InT != bfloat): compute W and U in two [64, 64] halves via rhs64.
    auto d_t10 = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), bfloat>();
    if (!over_b && hm_b == TNX_FULL_MASK(8)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < 8; ++i) d_t10[i] = bfloat(-c_t10[i]);
    } else {
      TNX_FOR_HELD_V(c_t10, i) d_t10[i] = bfloat(-c_t10[i]);
    }
    d_t10.store(tT10);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto wy64_desc = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<wy64_desc, execution_simdgroups<8>> op_wy64;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT(smem.mat.t_bf, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tR64(smem.mat.rhs64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    auto c_wy_probe = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
    bool over_wy = false;
    const ulong hm_wy = tnx_held_mask<16>(c_wy_probe, over_wy);

#if PREWORK
    const float exp_g0 = smem.wy.meta[0].exp_lb_s[r_s3];
    const float exp_g1 = smem.wy.meta[0].exp_lb_s[32 + r_s3];
#if WY_P1_SMEM_QK
    if (gqa_i == 0) {
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) {
        const int v_idx = tid + e * 256;
        const int r = v_idx / 8;
        const int d8 = d0 + (v_idx % 8) * 8;
        const uint4 ku = *(const device uint4*)(k_out + qk_base + size_t(r) * size_t(QK_ROW_STRIDE) + size_t(d8));
        const vec<bfloat, 4> k0 = as_type<vec<bfloat, 4>>(ku.xy);
        const vec<bfloat, 4> k1 = as_type<vec<bfloat, 4>>(ku.zw);
        const float eg = (e == 0) ? exp_g0 : exp_g1;
        const vec<bfloat, 4> w0 = vec<bfloat, 4>(vec<float, 4>(k0) * eg);
        const vec<bfloat, 4> w1 = vec<bfloat, 4>(vec<float, 4>(k1) * eg);
        *(threadgroup uint4*)(smem.mat.rhs64 + size_t(v_idx) * 8u) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto c_w = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_w);
      auto d_w = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_w[i] = bfloat(c_w[i]);
      } else {
        TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(w + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_w.store(outW);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if (WY_V4 != 0) || (WY_V6 != 0)
#pragma clang loop unroll(disable)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
      const int r_vsg = int(sg) * 8;
      const int d_v2 = int(lane) * 2;
      const size_t ch_v = size_t(2 * HK * 128 + hv * 128 + d0 + d_v2);
      vec<InT, 4> cw0, cw1;
      {
        const device InT* wp = conv_w + ch_v * 4u;
        if constexpr (sizeof(InT) == 2) {
          const uint4 wu = *(const device uint4*)(wp);
          cw0 = as_type<vec<InT, 4>>(wu.xy);
          cw1 = as_type<vec<InT, 4>>(wu.zw);
        } else {
          cw0 = *(const device vec<InT, 4>*)(wp);
          cw1 = *(const device vec<InT, 4>*)(wp + 4u);
        }
      }
      vec<InT, 2> t0 = load_qkv_row2(r_vsg - 3, ch_v);
      vec<InT, 2> t1 = load_qkv_row2(r_vsg - 2, ch_v);
      vec<InT, 2> t2 = load_qkv_row2(r_vsg - 1, ch_v);
#pragma clang loop unroll_count(2)
      for (int rr = 0; rr < 8; ++rr) {
        const int lr = r_vsg + rr;
        const int gr = c * 64 + lr;
        if (gr < S) {
          const vec<InT, 2> t3 = load_qkv_row2(lr, ch_v);
          if (gr >= S - 3) {
            *(device vec<InT, 2>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
          }
          const vec<InT, 2> act = eval_conv_silu2(t0, t1, t2, t3, cw0, cw1);
          const float bt = bt_v8[rr];
          *(threadgroup vec<bfloat, 2>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v2)) = vec<bfloat, 2>(
              bfloat(float(act[0]) * bt), bfloat(float(act[1]) * bt));
          t0 = t1; t1 = t2; t2 = t3;
        } else {
          *(threadgroup vec<bfloat, 2>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v2)) = vec<bfloat, 2>(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto c_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u);
      auto d_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
      if (h == 0 || gqa_i + 1 < GQA) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#else
#pragma clang loop unroll(disable)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
      const size_t ch_v = size_t(2 * HK * 128 + hv * 128 + d0 + d_v4);
      vec<InT, 4> cw[4];
      {
        const device InT* wp = conv_w + ch_v * 4u;
        if constexpr (sizeof(InT) == 2) {
          const uint4 w0 = *(const device uint4*)(wp);
          const uint4 w1 = *(const device uint4*)(wp + 8u);
          cw[0] = as_type<vec<InT, 4>>(w0.xy);
          cw[1] = as_type<vec<InT, 4>>(w0.zw);
          cw[2] = as_type<vec<InT, 4>>(w1.xy);
          cw[3] = as_type<vec<InT, 4>>(w1.zw);
        } else {
          for (int i = 0; i < 4; ++i) cw[i] = *(const device vec<InT, 4>*)(wp + size_t(i) * 4u);
        }
      }
      vec<InT, 4> t0 = load_qkv_row(r_v0 - 3, ch_v);
      vec<InT, 4> t1 = load_qkv_row(r_v0 - 2, ch_v);
      vec<InT, 4> t2 = load_qkv_row(r_v0 - 1, ch_v);
#pragma clang loop unroll_count(2)
      for (int rr = 0; rr < 4; ++rr) {
        const int lr = r_v0 + rr;
        const int gr = c * 64 + lr;
        if (gr < S) {
          const vec<InT, 4> t3 = load_qkv_row(lr, ch_v);
          if (gr >= S - 3) {
            *(device vec<InT, 4>*)(conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
          }
          const vec<InT, 4> act = eval_conv_silu4(t0, t1, t2, t3, cw);
          const float bt = bt_v[rr];
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v4)) = vec<bfloat, 4>(
              bfloat(float(act[0]) * bt), bfloat(float(act[1]) * bt), bfloat(float(act[2]) * bt), bfloat(float(act[3]) * bt));
          t0 = t1; t1 = t2; t2 = t3;
        } else {
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v4)) = vec<bfloat, 4>(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto c_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u);
      auto d_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
      if (h == 0 || gqa_i + 1 < GQA) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
#else
#pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
      if constexpr (metal::is_same_v<InT, bfloat>) {
#pragma clang loop unroll(full)
        for (int e = 0; e < 2; ++e) {
          const int v_idx = tid + e * 256;
          const int r = v_idx / 8;
          const int d8 = d0 + (v_idx % 8) * 8;
          const uint4 ku = *(const device uint4*)(k + qk_base + size_t(r) * size_t(HK) * 128u + size_t(d8));
          const vec<bfloat, 4> k0 = as_type<vec<bfloat, 4>>(ku.xy);
          const vec<bfloat, 4> k1 = as_type<vec<bfloat, 4>>(ku.zw);
          const float eg = (e == 0) ? exp_g0 : exp_g1;
          const vec<bfloat, 4> w0 = vec<bfloat, 4>(vec<float, 4>(k0) * eg);
          const vec<bfloat, 4> w1 = vec<bfloat, 4>(vec<float, 4>(k1) * eg);
          *(threadgroup uint4*)(smem.mat.rhs64 + size_t(v_idx) * 8u) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
        }
      } else {
        {
          const uint4 ku = k_reg[h * 2 + 0];
          const vec<bfloat, 4> k0 = as_type<vec<bfloat, 4>>(ku.xy);
          const vec<bfloat, 4> k1 = as_type<vec<bfloat, 4>>(ku.zw);
          const vec<bfloat, 4> w0 = vec<bfloat, 4>(vec<float, 4>(k0) * exp_g0);
          const vec<bfloat, 4> w1 = vec<bfloat, 4>(vec<float, 4>(k1) * exp_g0);
          *(threadgroup uint4*)(smem.mat.rhs64 + size_t(tid) * 8u) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
        }
        {
          const uint4 ku = k_reg[h * 2 + 1];
          const vec<bfloat, 4> k0 = as_type<vec<bfloat, 4>>(ku.xy);
          const vec<bfloat, 4> k1 = as_type<vec<bfloat, 4>>(ku.zw);
          const vec<bfloat, 4> w0 = vec<bfloat, 4>(vec<float, 4>(k0) * exp_g1);
          const vec<bfloat, 4> w1 = vec<bfloat, 4>(vec<float, 4>(k1) * exp_g1);
          *(threadgroup uint4*)(smem.mat.rhs64 + size_t(tid + 256) * 8u) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto c_w = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_w);
      auto d_w = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_w[i] = bfloat(c_w[i]);
      } else {
        TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(w + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_w.store(outW);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t v_base = (size_t(b) * size_t(S) + size_t(c) * 64u) * size_t(HV) * 128u + size_t(hv) * 128u;
#pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const int d0 = h * 64;
      if constexpr (sizeof(InT) == 2) {
#pragma clang loop unroll(full)
        for (int e = 0; e < 2; ++e) {
          const int v_idx = tid + e * 256;
          const int r = v_idx / 8;
          const int d8 = d0 + (v_idx % 8) * 8;
          const uint4 vu = *(const device uint4*)(v + v_base + size_t(r) * size_t(HV) * 128u + size_t(d8));
          const vec<InT, 4> v0 = as_type<vec<InT, 4>>(vu.xy);
          const vec<InT, 4> v1 = as_type<vec<InT, 4>>(vu.zw);
          const float bt = (e == 0) ? beta0 : beta1;
          const vec<bfloat, 4> bv0 = vec<bfloat, 4>(vec<float, 4>(v0) * bt);
          const vec<bfloat, 4> bv1 = vec<bfloat, 4>(vec<float, 4>(v1) * bt);
          *(threadgroup uint4*)(smem.mat.rhs64 + size_t(v_idx) * 8u) = uint4(as_type<uint2>(bv0), as_type<uint2>(bv1));
        }
      } else {
#pragma clang loop unroll(full)
        for (int e = 0; e < 4; ++e) {
          const int v_idx = tid + e * 256;
          const int r = v_idx / 16;
          const int d4 = d0 + (v_idx % 16) * 4;
          const vec<InT, 4> vv = *(const device vec<InT, 4>*)(v + v_base + size_t(r) * size_t(HV) * 128u + size_t(d4));
          const float bt = beta_f4[e];
          *(threadgroup vec<bfloat, 4>*)(smem.mat.rhs64 + size_t(v_idx) * 4u) = vec<bfloat, 4>(
              bfloat(float(vv[0]) * bt),
              bfloat(float(vv[1]) * bt),
              bfloat(float(vv[2]) * bt),
              bfloat(float(vv[3]) * bt));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto c_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
      op_wy64.run(tT, tR64, c_u);
      auto d_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
      if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) d_u[i] = bfloat(c_u[i]);
      } else {
        TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
      }
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(u + ch_base + size_t(h) * 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
      d_u.store(outU);
      if (h == 0 || gqa_i + 1 < GQA) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
  }
#endif
#endif
}

#elif WY_KERNEL == 2 || WY_KERNEL == 5

#if FUSE_NGQ

#if FUSE_NGQ_V2

#ifndef TNX_FWHT256
#define TNX_FWHT256(v_, off_, lane_)                                                        \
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
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)
#endif

// FUSE_NGQ_V2: 16 KB SMEM (2x occupancy), zero smem.b.qh spill (multiply_accumulate av128),
// zero norm_w/sgn/y_cur/sum_sq_cur register bloat across NAX loop, coalesced uint2 z_buf/y/xq.
constexpr int N_BLK = HV / 2;
constexpr int NSG = NGQ_NSG;
constexpr int TG_THREADS = NSG * 32;
constexpr int ROWS_PER_SG = 64 / NSG;
static_assert((HV % 2) == 0 && HV >= 2, "HV must be even");
static_assert(NSG == 8 || NSG == 16 || NSG == 32, "NGQ_NSG must be 8, 16, or 32");

const int gx = int(threadgroup_position_in_grid.x);
const int b = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n_chunks = g_cum_shape[2];
const int S_qk = n_chunks * 64;
const int S_out = (S_OUT_T > 0) ? int(s_out_p) : S_qk;
constexpr int QK_ROW_STRIDE = (QK_CHUNK != 0) ? 128 : (HK * 128);

#if WY_KERNEL == 5
const int seg = gx / N_BLK;
const int blk = gx % N_BLK;
const int base_L = n_chunks / SEG_G;
const int rem_L = n_chunks % SEG_G;
const int start_c = seg * base_L + metal::min(seg, rem_L);
const int end_c = start_c + base_L + ((seg < rem_L) ? 1 : 0);
#else
const int blk = gx;
const int start_c = 0;
const int end_c = n_chunks;
#endif

const int h0 = blk * 2;
const int h1 = blk * 2 + 1;
const int hk0 = h0 / (HV / HK);
const int hk1 = h1 / (HV / HK);
const float eps = as_type<float>(uint(EPS_BITS));

struct FuseNgqV2Smem {
  bfloat buf[128 * 64]; // 16,384 B: tH64 [128, 64] / tVN_tg [64, 128] / tY_tg [64, 128]
};
static_assert(sizeof(FuseNgqV2Smem) == 16384, "FuseNgqV2Smem must stay <= 16 KB");
threadgroup FuseNgqV2Smem smem __attribute__((aligned(16)));

constexpr auto upd_desc = matmul2d_descriptor(128, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<upd_desc, execution_simdgroups<NSG>> op_upd;
constexpr auto wh_m_desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<wh_m_desc, execution_simdgroups<NSG>> op_wh_m;
constexpr auto wh_a_desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<wh_a_desc, execution_simdgroups<NSG>> op_wh_a;
constexpr auto av128_desc = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<av128_desc, execution_simdgroups<NSG>> op_av128;

tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tH64(smem.buf, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, 64}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVN_tg(smem.buf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy((device bfloat*)k, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));

auto c_H0 = op_upd.template get_destination_cooperative_tensor<decltype(tVN_tg), decltype(tK_dummy), float>();
auto c_H1 = op_upd.template get_destination_cooperative_tensor<decltype(tVN_tg), decltype(tK_dummy), float>();
constexpr int H_CAP = (128 * 128) / TG_THREADS;
constexpr int WH_CAP = (64 * 128) / TG_THREADS;
bool over_h = false, over_wh = false, over_av = false;
ulong hm_h = 0, hm_wh = 0, hm_av = 0;
{
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW_p((device bfloat*)w, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA_p((device bfloat*)a, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
  auto c_wh_p = op_wh_m.template get_destination_cooperative_tensor<decltype(tW_p), decltype(tH64), float>();
  auto c_av_p = op_av128.template get_destination_cooperative_tensor<decltype(tA_p), decltype(tVN_tg), float>();
  hm_h = tnx_held_mask<H_CAP>(c_H0, over_h);
  hm_wh = tnx_held_mask<WH_CAP>(c_wh_p, over_wh);
  hm_av = tnx_held_mask<WH_CAP>(c_av_p, over_av);
}
const bool full_h = !over_h && (hm_h == TNX_FULL_MASK(H_CAP));
const bool full_wh = !over_wh && (hm_wh == TNX_FULL_MASK(WH_CAP));
const bool full_av = !over_av && (hm_av == TNX_FULL_MASK(WH_CAP));
if (over_h || over_wh || over_av) {
  for (int c = start_c; c < end_c; ++c) {
    for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
      const int tok = c * 64 + int(sg) * ROWS_PER_SG + rr;
      if (tok < S_out && lane == 0u) xs[size_t(blk) * size_t(S_out) + size_t(tok)] = TNX_NAN;
    }
  }
  return;
}

auto load_h = [&](int hv, thread auto& c_Ht) {
  const size_t st_base = (size_t(b) * size_t(HV) + size_t(hv)) * 128u * 128u;
#if WY_KERNEL == 5
  if (seg == 0) {
    if constexpr (HAS_SSM_INIT == 0) {
      TNX_FOR_HELD_V(c_Ht, i) c_Ht[i] = 0.0f;
    } else {
      TNX_FOR_HELD(c_Ht, i, row, col) {
        c_Ht[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
      }
    }
  } else if (seg == 1) {
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_b1[st_base + size_t(row) * 128u + size_t(col)]);
    }
#if !PAR_G2
#if TREE_2B
  } else if (seg <= 8) {
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 7u + size_t(seg - 2)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  } else if ((seg & 7) == 0) {
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 6u + size_t((seg >> 3) - 2)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(hb_blk[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  } else {
    const int grp_sub = ((seg >> 3) - 1) * 7 + ((seg & 7) - 1);
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 49u + size_t(grp_sub)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(hb_sub[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#else
  } else {
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 2) + size_t(seg - 2)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#endif
#else
  }
#endif
#else
  if constexpr (HAS_SSM_INIT == 0) {
    TNX_FOR_HELD_V(c_Ht, i) c_Ht[i] = 0.0f;
  } else {
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#endif
};

load_h(h0, c_H0);
load_h(h1, c_H1);

for (int c = start_c; c < end_c; ++c) {
#if WY_KERNEL == 5
#if PAR_G2
  const bool do_upd = (seg == (SEG_G - 1)) || (c + 1 < end_c);
#else
  const bool do_upd = (c + 1 < end_c);
#endif
#else
  const bool do_upd = true;
#endif
  vec<bfloat, 4> p0[ROWS_PER_SG];

  for (int hp = 0; hp < 2; ++hp) {
    const int hv = (hp == 0) ? h0 : h1;
    const int hk = (hp == 0) ? hk0 : hk1;
    const size_t wuk_off = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u * 128u;
    const size_t a_off = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u * 64u;
    const size_t gc_off = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u;
    const size_t qk_base = (QK_CHUNK != 0)
        ? (((size_t(b) * size_t(HK) + size_t(hk)) * size_t(n_chunks) + size_t(c)) * 64u * 128u)
        : ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
    const float gamma_last = do_upd ? g_cum[gc_off + 63u] : 0.0f;
    const float decay_last = do_upd ? metal::exp(gamma_last) : 1.0f;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW0((device bfloat*)w + wuk_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW1((device bfloat*)w + wuk_off + 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ0((device bfloat*)q + qk_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ1((device bfloat*)q + qk_base + 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

    if (hp == 0) {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H0, i, row, col) {
          if (col < 64) smem.buf[row * 64 + col] = bfloat(c_H0[i]);
        }
      } else {
        TNX_FOR_HELD(c_H0, i, row, col) {
          if (col < 64) smem.buf[row * 64 + col] = bfloat(c_H0[i]);
        }
      }
    } else {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H1, i, row, col) {
          if (col < 64) smem.buf[row * 64 + col] = bfloat(c_H1[i]);
        }
      } else {
        TNX_FOR_HELD(c_H1, i, row, col) {
          if (col < 64) smem.buf[row * 64 + col] = bfloat(c_H1[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto c_wh = op_wh_m.template get_destination_cooperative_tensor<decltype(tW0), decltype(tH64), float>();
    auto c_qh = op_wh_m.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tH64), float>();
    op_wh_m.run(tW0, tH64, c_wh);
    op_wh_m.run(tQ0, tH64, c_qh);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (hp == 0) {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H0, i, row, col) {
          if (col >= 64) smem.buf[row * 64 + (col - 64)] = bfloat(c_H0[i]);
        }
      } else {
        TNX_FOR_HELD(c_H0, i, row, col) {
          if (col >= 64) smem.buf[row * 64 + (col - 64)] = bfloat(c_H0[i]);
        }
      }
    } else {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H1, i, row, col) {
          if (col >= 64) smem.buf[row * 64 + (col - 64)] = bfloat(c_H1[i]);
        }
      } else {
        TNX_FOR_HELD(c_H1, i, row, col) {
          if (col >= 64) smem.buf[row * 64 + (col - 64)] = bfloat(c_H1[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_wh_a.run(tW1, tH64, c_wh);
    op_wh_a.run(tQ1, tH64, c_qh);

    auto d_vn = op_wh_a.template get_destination_cooperative_tensor<decltype(tW1), decltype(tH64), bfloat>();
    if (full_wh) {
      int prev_r = -1;
      float prev_eg = 1.0f;
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          prev_eg = metal::exp(g_cum[gc_off + size_t(row)]);
        }
        d_vn[i] = bfloat(float(u[wuk_off + size_t(row) * 128u + size_t(col)]) - c_wh[i]);
        c_qh[i] *= prev_eg;
      }
    } else {
      int prev_r = -1;
      float prev_eg = 1.0f;
      TNX_FOR_HELD(c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          prev_eg = metal::exp(g_cum[gc_off + size_t(row)]);
        }
        d_vn[i] = bfloat(float(u[wuk_off + size_t(row) * 128u + size_t(col)]) - c_wh[i]);
        c_qh[i] *= prev_eg;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    d_vn.store(tVN_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto c_av = op_av128.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
    if (full_av) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(WH_CAP); ++i) c_av[i] = c_qh[i];
    } else {
      TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
    }
    op_av128.run(tA, tVN_tg, c_av);

    if (do_upd) {
      if (hp == 0) {
        if (full_h) {
#pragma clang loop unroll(full)
          for (short i = 0; i < short(H_CAP); ++i) c_H0[i] *= decay_last;
        } else {
          TNX_FOR_HELD_V(c_H0, i) c_H0[i] *= decay_last;
        }
      } else {
        if (full_h) {
#pragma clang loop unroll(full)
          for (short i = 0; i < short(H_CAP); ++i) c_H1[i] *= decay_last;
        } else {
          TNX_FOR_HELD_V(c_H1, i) c_H1[i] *= decay_last;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
      for (int e = 0; e < (1024 / TG_THREADS); ++e) {
        const int v_idx = tid + e * TG_THREADS;
        const int r = v_idx / 16;
        const float dec = metal::exp(gamma_last - g_cum[gc_off + size_t(r)]);
        const uint4 vu = *(const threadgroup uint4*)(smem.buf + size_t(v_idx) * 8u);
        const vec<bfloat, 4> v0 = as_type<vec<bfloat, 4>>(vu.xy);
        const vec<bfloat, 4> v1 = as_type<vec<bfloat, 4>>(vu.zw);
        const vec<bfloat, 4> vd0 = vec<bfloat, 4>(vec<float, 4>(v0) * dec);
        const vec<bfloat, 4> vd1 = vec<bfloat, 4>(vec<float, 4>(v1) * dec);
        *(threadgroup uint4*)(smem.buf + size_t(v_idx) * 8u) = uint4(as_type<uint2>(vd0), as_type<uint2>(vd1));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
      if (hp == 0) {
        op_upd.run(tVN_tg, tK, c_H0);
      } else {
        op_upd.run(tVN_tg, tK, c_H1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto d_y = op_av128.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), bfloat>();
      if (full_av) {
#pragma clang loop unroll(full)
        for (short i = 0; i < short(WH_CAP); ++i) d_y[i] = bfloat(c_av[i]);
      } else {
        TNX_FOR_HELD_V(c_av, i) d_y[i] = bfloat(c_av[i]);
      }
      d_y.store(tVN_tg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue outside main NAX live range: vectorized y/z_buf/norm_w, single 32-lane H256, coalesced uint2 xq store.
    {
      const size_t d4 = size_t(lane) * 4u;
      vec<NT, 4> nw_raw;
      if constexpr (sizeof(NT) == 2) {
        nw_raw = as_type<vec<NT, 4>>(*(const device uint2*)(norm_w + d4));
      } else {
        nw_raw = *(const device vec<NT, 4>*)(norm_w + d4);
      }
      auto load_z4 = [&](int tok) -> vec<ZT, 4> {
        const size_t z_row = (size_t(b) * size_t(S_out) + size_t(tok)) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(hv) * 128u;
        if constexpr (sizeof(ZT) == 2 && (Z_OFF % 4) == 0 && (Z_STRIDE % 4) == 0) {
          return as_type<vec<ZT, 4>>(*(const device uint2*)(z_buf + z_row + d4));
        } else {
          const device ZT* zp = z_buf + z_row + d4;
          return vec<ZT, 4>(zp[0], zp[1], zp[2], zp[3]);
        }
      };

      const int tok0 = c * 64 + int(sg) * ROWS_PER_SG;
      vec<ZT, 4> z_cur = (tok0 < S_out) ? load_z4(tok0) : vec<ZT, 4>(ZT(0));
      if (hp == 0) {
#pragma clang loop unroll(full)
        for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
          const int r = int(sg) * ROWS_PER_SG + rr;
          if (tok0 + rr < S_out) {
            const vec<bfloat, 4> y_raw = as_type<vec<bfloat, 4>>(*(const threadgroup uint2*)(smem.buf + size_t(r) * 128u + d4));
            vec<ZT, 4> z_nxt;
            if (rr + 1 < ROWS_PER_SG && (tok0 + rr + 1) < S_out) z_nxt = load_z4(tok0 + rr + 1);
            float ssq = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ssq = metal::fma(float(y_raw[i]), float(y_raw[i]), ssq);
            const float inv_rms = metal::rsqrt(simd_sum(ssq) / 128.0f + eps);
            vec<bfloat, 4> pv;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              const float n_val = float(bfloat(float(y_raw[i]) * inv_rms)) * float(nw_raw[i]);
              const float g_val = 1.0f / (1.0f + metal::exp(-float(z_cur[i])));
              pv[i] = bfloat(n_val * g_val);
            }
            p0[rr] = pv;
            z_cur = z_nxt;
          }
        }
      } else {
        const uint src_even = (lane & 15u) * 2u;
        const uint src_odd = src_even + 1u;
        const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
        const uint smask = tnx_sign_mask8(k_blk);
#pragma clang loop unroll(full)
        for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
          const int r = int(sg) * ROWS_PER_SG + rr;
          const int tok = tok0 + rr;
          if (tok < S_out) {
            const vec<bfloat, 4> y_raw = as_type<vec<bfloat, 4>>(*(const threadgroup uint2*)(smem.buf + size_t(r) * 128u + d4));
            float ssq = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ssq = metal::fma(float(y_raw[i]), float(y_raw[i]), ssq);
            const float inv_rms = metal::rsqrt(simd_sum(ssq) / 128.0f + eps);
            vec<bfloat, 4> p1;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              const float n_val = float(bfloat(float(y_raw[i]) * inv_rms)) * float(nw_raw[i]);
              const float g_val = 1.0f / (1.0f + metal::exp(-float(z_cur[i])));
              p1[i] = bfloat(n_val * g_val);
            }
            vec<ZT, 4> z_nxt;
            if (rr + 1 < ROWS_PER_SG && (tok + 1) < S_out) z_nxt = load_z4(tok + 1);

            const uint2 p0_u = as_type<uint2>(p0[rr]);
            const uint2 p1_u = as_type<uint2>(p1);
            const uint2 e0 = simd_shuffle(p0_u, src_even);
            const uint2 o0 = simd_shuffle(p0_u, src_odd);
            const uint2 e1 = simd_shuffle(p1_u, src_even);
            const uint2 o1 = simd_shuffle(p1_u, src_odd);
            const vec<bfloat, 4> v_lo = as_type<vec<bfloat, 4>>((lane < 16u) ? e0 : e1);
            const vec<bfloat, 4> v_hi = as_type<vec<bfloat, 4>>((lane < 16u) ? o0 : o1);
            float v[8];
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              const float f_lo = float(v_lo[i]);
              const float f_hi = float(v_hi[i]);
              v[i] = (((smask >> uint(i)) & 1u) != 0u) ? -f_lo : f_lo;
              v[4 + i] = (((smask >> uint(4 + i)) & 1u) != 0u) ? -f_hi : f_hi;
            }
            TNX_FWHT256(v, 0, lane);

            float amax = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) amax = metal::max(amax, metal::abs(v[i]));
            amax = simd_max(amax);
            const float sv = metal::max(precise::divide(amax, 127.0f), 1e-20f);
            const float inv = precise::divide(1.0f, sv);
            char4 q0, q1;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              q0[i] = char(clamp(rint(v[i] * inv), -127.0f, 127.0f));
              q1[i] = char(clamp(rint(v[4 + i] * inv), -127.0f, 127.0f));
            }
            const size_t out_off = (size_t(b) * size_t(S_out) + size_t(tok)) * size_t(HV * 128) + k_blk;
            *(device uint2*)(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
            if (lane == 0u) xs[size_t(blk) * size_t(S_out) + size_t(tok)] = sv;
            z_cur = z_nxt;
          }
        }
      }
    }

    if (hp == 0 || c + 1 < end_c) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#if WY_KERNEL == 2 || (WY_KERNEL == 5 && PAR_G2)
auto store_h = [&](int hv, thread auto& c_Ht) {
  const size_t st_base = (size_t(b) * size_t(HV) + size_t(hv)) * 128u * 128u;
  TNX_FOR_HELD(c_Ht, i, row, col) {
    state_out[st_base + size_t(row) * 128u + size_t(col)] = StT(c_Ht[i]);
  }
};
#if WY_KERNEL == 5
if (seg == (SEG_G - 1)) {
  store_h(h0, c_H0);
  store_h(h1, c_H1);
}
#else
store_h(h0, c_H0);
store_h(h1, c_H1);
#endif
#endif

#else // !FUSE_NGQ_V2

// Fused State Scan / Par2c + Per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 + H256 FWHT + B256 INT8 Quant.
// Processes one head-pair blk = 0 .. (HV/2 - 1) (h0 = 2*blk, h1 = 2*blk + 1) per TG, eliminating y [S, 4096] DRAM roundtrip.
//   WY_KERNEL == 2: Grid ((HV / 2) * TG_THREADS, B, 1), TG (TG_THREADS, 1, 1); outputs xq, xs, state_out.
//   WY_KERNEL == 5: Grid (SEG_G * (HV / 2) * TG_THREADS, B, 1), TG (TG_THREADS, 1, 1); outputs xq, xs.
constexpr int N_BLK = HV / 2;
constexpr int NSG = NGQ_NSG;
constexpr int TG_THREADS = NSG * 32;
constexpr int ROWS_PER_SG = 64 / NSG;
static_assert((HV % 2) == 0 && HV >= 2, "HV must be even");
static_assert(NSG == 8 || NSG == 16 || NSG == 32, "NGQ_NSG must be 8, 16, or 32");

const int gx = int(threadgroup_position_in_grid.x);
const int b = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n_chunks = g_cum_shape[2];
const int S_qk = n_chunks * 64;
const int S_out = (S_OUT_T > 0) ? int(s_out_p) : S_qk;
constexpr int QK_ROW_STRIDE = (QK_CHUNK != 0) ? 128 : (HK * 128);

#if WY_KERNEL == 5
const int seg = gx / N_BLK;
const int blk = gx % N_BLK;
const int base_L = n_chunks / SEG_G;
const int rem_L = n_chunks % SEG_G;
const int start_c = seg * base_L + metal::min(seg, rem_L);
const int end_c = start_c + base_L + ((seg < rem_L) ? 1 : 0);
#else
const int blk = gx;
const int start_c = 0;
const int end_c = n_chunks;
#endif

const int h0 = blk * 2;
const int h1 = blk * 2 + 1;
const int hk0 = h0 / (HV / HK);
const int hk1 = h1 / (HV / HK);
const float eps = as_type<float>(uint(EPS_BITS));

struct FuseNgqSmem {
  bfloat buf_a[128 * 64]; // 16,384 B: tH64 [128, 64] / tVN_tg [64, 128]
  union {
    bfloat bf[64 * 128];  // 16,384 B: u / tg_y [64, 128]
    float qh[64 * 64];    // 16,384 B: tg_qh_half [64, 64]
  } b;
};
static_assert(sizeof(FuseNgqSmem) == 32768, "FuseNgqSmem must fit 32 KB");
threadgroup FuseNgqSmem smem __attribute__((aligned(16)));

constexpr auto upd_desc = matmul2d_descriptor(128, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<upd_desc, execution_simdgroups<NSG>> op_upd;
constexpr auto wh_m_desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<wh_m_desc, execution_simdgroups<NSG>> op_wh_m;
constexpr auto wh_a_desc = matmul2d_descriptor(64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<wh_a_desc, execution_simdgroups<NSG>> op_wh_a;
constexpr auto av128_desc = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply);
matmul2d<av128_desc, execution_simdgroups<NSG>> op_av128;

tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tH64(smem.buf_a, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, 64}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVN_tg(smem.buf_a, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy((device bfloat*)k, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));

auto c_H0 = op_upd.template get_destination_cooperative_tensor<decltype(tVN_tg), decltype(tK_dummy), float>();
auto c_H1 = op_upd.template get_destination_cooperative_tensor<decltype(tVN_tg), decltype(tK_dummy), float>();
constexpr int H_CAP = (128 * 128) / TG_THREADS;
constexpr int WH_CAP = (64 * 128) / TG_THREADS;
bool over_h = false, over_wh = false, over_av = false;
ulong hm_h = 0, hm_wh = 0, hm_av = 0;
{
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW_p((device bfloat*)w, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA_p((device bfloat*)a, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
  auto c_wh_p = op_wh_m.template get_destination_cooperative_tensor<decltype(tW_p), decltype(tH64), float>();
  auto c_av_p = op_av128.template get_destination_cooperative_tensor<decltype(tA_p), decltype(tVN_tg), float>();
  hm_h = tnx_held_mask<H_CAP>(c_H0, over_h);
  hm_wh = tnx_held_mask<WH_CAP>(c_wh_p, over_wh);
  hm_av = tnx_held_mask<WH_CAP>(c_av_p, over_av);
}
const bool full_h = !over_h && (hm_h == TNX_FULL_MASK(H_CAP));
const bool full_wh = !over_wh && (hm_wh == TNX_FULL_MASK(WH_CAP));
const bool full_av = !over_av && (hm_av == TNX_FULL_MASK(WH_CAP));
if (over_h || over_wh || over_av) {
  for (int c = start_c; c < end_c; ++c) {
    for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
      const int tok = c * 64 + int(sg) * ROWS_PER_SG + rr;
      if (tok < S_out && lane == 0u) xs[size_t(blk) * size_t(S_out) + size_t(tok)] = TNX_NAN;
    }
  }
  return;
}

auto load_h = [&](int hv, thread auto& c_Ht) {
  const size_t st_base = (size_t(b) * size_t(HV) + size_t(hv)) * 128u * 128u;
#ifndef SEG_T_DEFINED
// SegT is passed as a Metal kernel template dtype arg ("SegT": bfloat, half, or float).
#endif
#if WY_KERNEL == 5
  if (seg == 0) {
    if constexpr (HAS_SSM_INIT == 0) {
      TNX_FOR_HELD_V(c_Ht, i) c_Ht[i] = 0.0f;
    } else {
      TNX_FOR_HELD(c_Ht, i, row, col) {
        c_Ht[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
      }
    }
  } else if (seg == 1) {
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_b1[st_base + size_t(row) * 128u + size_t(col)]);
    }
#if !PAR_G2
#if TREE_2B
  } else if (seg <= 8) {
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 7u + size_t(seg - 2)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  } else if ((seg & 7) == 0) {
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 6u + size_t((seg >> 3) - 2)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(hb_blk[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  } else {
    const int grp_sub = ((seg >> 3) - 1) * 7 + ((seg & 7) - 1);
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 49u + size_t(grp_sub)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(hb_sub[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#else
  } else {
    const size_t hb_base = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 2) + size_t(seg - 2)) * 128u * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#endif
#else
  }
#endif
#else
  if constexpr (HAS_SSM_INIT == 0) {
    TNX_FOR_HELD_V(c_Ht, i) c_Ht[i] = 0.0f;
  } else {
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#endif
};

load_h(h0, c_H0);
load_h(h1, c_H1);

float nw[4];
float sgn0[4], sgn1[4];
#pragma clang loop unroll(full)
for (int q_dv = 0; q_dv < 4; ++q_dv) {
  const size_t d = size_t(q_dv) * 32u + size_t(lane);
  nw[q_dv] = float(norm_w[d]);
  sgn0[q_dv] = tnx_splitmix_sign(size_t(h0) * 128u + d);
  sgn1[q_dv] = tnx_splitmix_sign(size_t(h1) * 128u + d);
}

for (int c = start_c; c < end_c; ++c) {
#if WY_KERNEL == 5
#if PAR_G2
  const bool do_upd = (seg == (SEG_G - 1)) || (c + 1 < end_c);
#else
  const bool do_upd = (c + 1 < end_c);
#endif
#else
  const bool do_upd = true;
#endif

  bfloat p0[ROWS_PER_SG][4];
  bfloat y_cur[ROWS_PER_SG][4];
  float sum_sq_cur[ROWS_PER_SG];

  for (int hp = 0; hp < 2; ++hp) {
    const int hv = (hp == 0) ? h0 : h1;
    const int hk = (hp == 0) ? hk0 : hk1;
    const size_t wuk_off = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u * 128u;
    const size_t a_off = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u * 64u;
    const size_t gc_off = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u;
    const size_t qk_base = (QK_CHUNK != 0)
        ? (((size_t(b) * size_t(HK) + size_t(hk)) * size_t(n_chunks) + size_t(c)) * 64u * 128u)
        : ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
    const float gamma_last = g_cum[gc_off + 63u];
    const float decay_last = metal::exp(gamma_last);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW0((device bfloat*)w + wuk_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW1((device bfloat*)w + wuk_off + 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ0((device bfloat*)q + qk_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ1((device bfloat*)q + qk_base + 64u, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

    if (hp == 0) {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H0, i, row, col) {
          if (col < 64) smem.buf_a[row * 64 + col] = bfloat(c_H0[i]);
        }
      } else {
        TNX_FOR_HELD(c_H0, i, row, col) {
          if (col < 64) smem.buf_a[row * 64 + col] = bfloat(c_H0[i]);
        }
      }
    } else {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H1, i, row, col) {
          if (col < 64) smem.buf_a[row * 64 + col] = bfloat(c_H1[i]);
        }
      } else {
        TNX_FOR_HELD(c_H1, i, row, col) {
          if (col < 64) smem.buf_a[row * 64 + col] = bfloat(c_H1[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto c_wh = op_wh_m.template get_destination_cooperative_tensor<decltype(tW0), decltype(tH64), float>();
    auto c_qh = op_wh_m.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tH64), float>();
    op_wh_m.run(tW0, tH64, c_wh);
    op_wh_m.run(tQ0, tH64, c_qh);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (hp == 0) {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H0, i, row, col) {
          if (col >= 64) smem.buf_a[row * 64 + (col - 64)] = bfloat(c_H0[i]);
        }
      } else {
        TNX_FOR_HELD(c_H0, i, row, col) {
          if (col >= 64) smem.buf_a[row * 64 + (col - 64)] = bfloat(c_H0[i]);
        }
      }
    } else {
      if (full_h) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(H_CAP, c_H1, i, row, col) {
          if (col >= 64) smem.buf_a[row * 64 + (col - 64)] = bfloat(c_H1[i]);
        }
      } else {
        TNX_FOR_HELD(c_H1, i, row, col) {
          if (col >= 64) smem.buf_a[row * 64 + (col - 64)] = bfloat(c_H1[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_wh_a.run(tW1, tH64, c_wh);
    op_wh_a.run(tQ1, tH64, c_qh);

    auto d_vn = op_wh_a.template get_destination_cooperative_tensor<decltype(tW1), decltype(tH64), bfloat>();
    if (full_wh) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        d_vn[i] = bfloat(float(u[wuk_off + size_t(row) * 128u + size_t(col)]) - c_wh[i]);
      }
      int prev_r = -1;
      float prev_eg = 1.0f;
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
        (void)col;
        if (row != prev_r) {
          prev_r = row;
          prev_eg = metal::exp(g_cum[gc_off + size_t(row)]);
        }
        c_qh[i] *= prev_eg;
      }
    } else {
      TNX_FOR_HELD(c_wh, i, row, col) {
        d_vn[i] = bfloat(float(u[wuk_off + size_t(row) * 128u + size_t(col)]) - c_wh[i]);
      }
      int prev_r = -1;
      float prev_eg = 1.0f;
      TNX_FOR_HELD(c_qh, i, row, col) {
        (void)col;
        if (row != prev_r) {
          prev_r = row;
          prev_eg = metal::exp(g_cum[gc_off + size_t(row)]);
        }
        c_qh[i] *= prev_eg;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    d_vn.store(tVN_tg);
    if (full_wh) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
        if (col < 64) smem.b.qh[row * 64 + col] = c_qh[i];
      }
    } else {
      TNX_FOR_HELD(c_qh, i, row, col) {
        if (col < 64) smem.b.qh[row * 64 + col] = c_qh[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto c_av = op_av128.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
    op_av128.run(tA, tVN_tg, c_av);
    if (full_av) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_av, i, row, col) {
        if (col < 64) c_av[i] += smem.b.qh[row * 64 + col];
      }
    } else {
      TNX_FOR_HELD(c_av, i, row, col) {
        if (col < 64) c_av[i] += smem.b.qh[row * 64 + col];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (full_wh) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
        if (col >= 64) smem.b.qh[row * 64 + (col - 64)] = c_qh[i];
      }
    } else {
      TNX_FOR_HELD(c_qh, i, row, col) {
        if (col >= 64) smem.b.qh[row * 64 + (col - 64)] = c_qh[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (full_av) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_av, i, row, col) {
        if (col >= 64) c_av[i] += smem.b.qh[row * 64 + (col - 64)];
      }
    } else {
      TNX_FOR_HELD(c_av, i, row, col) {
        if (col >= 64) c_av[i] += smem.b.qh[row * 64 + (col - 64)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (full_av) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_av, i, row, col) {
        smem.b.bf[row * 128 + col] = bfloat(c_av[i]);
      }
    } else {
      TNX_FOR_HELD(c_av, i, row, col) {
        smem.b.bf[row * 128 + col] = bfloat(c_av[i]);
      }
    }
    if (do_upd) {
#pragma clang loop unroll(full)
      for (int e = 0; e < (1024 / TG_THREADS); ++e) {
        const int v_idx = tid + e * TG_THREADS;
        const int r = v_idx / 16;
        const float dec = metal::exp(gamma_last - g_cum[gc_off + size_t(r)]);
        const uint4 vu = *(const threadgroup uint4*)(smem.buf_a + size_t(v_idx) * 8u);
        const vec<bfloat, 4> v0 = as_type<vec<bfloat, 4>>(vu.xy);
        const vec<bfloat, 4> v1 = as_type<vec<bfloat, 4>>(vu.zw);
        const vec<bfloat, 4> vd0 = vec<bfloat, 4>(vec<float, 4>(v0) * dec);
        const vec<bfloat, 4> vd1 = vec<bfloat, 4>(vec<float, 4>(v1) * dec);
        *(threadgroup uint4*)(smem.buf_a + size_t(v_idx) * 8u) = uint4(as_type<uint2>(vd0), as_type<uint2>(vd1));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
      const int r = int(sg) * ROWS_PER_SG + rr;
      float ssq = 0.0f;
#pragma clang loop unroll(full)
      for (int q_dv = 0; q_dv < 4; ++q_dv) {
        const bfloat yv = smem.b.bf[r * 128 + q_dv * 32 + int(lane)];
        y_cur[rr][q_dv] = yv;
        ssq = metal::fma(float(yv), float(yv), ssq);
      }
      sum_sq_cur[rr] = ssq;
    }

    if (do_upd) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
      if (hp == 0) {
        if (full_h) {
#pragma clang loop unroll(full)
          for (short i = 0; i < short(H_CAP); ++i) c_H0[i] *= decay_last;
        } else {
          TNX_FOR_HELD_V(c_H0, i) c_H0[i] *= decay_last;
        }
        op_upd.run(tVN_tg, tK, c_H0);
      } else {
        if (full_h) {
#pragma clang loop unroll(full)
          for (short i = 0; i < short(H_CAP); ++i) c_H1[i] *= decay_last;
        } else {
          TNX_FOR_HELD_V(c_H1, i) c_H1[i] *= decay_last;
        }
        op_upd.run(tVN_tg, tK, c_H1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (hp == 0) {
#pragma clang loop unroll(full)
      for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
        const int tok = c * 64 + int(sg) * ROWS_PER_SG + rr;
        if (tok < S_out) {
          const float inv_rms = metal::rsqrt(simd_sum(sum_sq_cur[rr]) / 128.0f + eps);
          const size_t z_row = (size_t(b) * size_t(S_out) + size_t(tok)) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(h0) * 128u;
#pragma clang loop unroll(full)
          for (int q_dv = 0; q_dv < 4; ++q_dv) {
            const size_t d = size_t(q_dv) * 32u + size_t(lane);
            const float z_val = float(z_buf[z_row + d]);
            const float n_val = float(bfloat(float(y_cur[rr][q_dv]) * inv_rms)) * nw[q_dv];
            const float g_val = 1.0f / (1.0f + metal::exp(-z_val));
            p0[rr][q_dv] = bfloat(n_val * g_val);
          }
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
    const int tok = c * 64 + int(sg) * ROWS_PER_SG + rr;
    if (tok < S_out) {
      const float inv_rms = metal::rsqrt(simd_sum(sum_sq_cur[rr]) / 128.0f + eps);
      const size_t z_row = (size_t(b) * size_t(S_out) + size_t(tok)) * size_t(Z_STRIDE) + size_t(Z_OFF) + size_t(h1) * 128u;
      float f0[4], f1[4];
#pragma clang loop unroll(full)
      for (int q_dv = 0; q_dv < 4; ++q_dv) {
        const size_t d = size_t(q_dv) * 32u + size_t(lane);
        const float z_val = float(z_buf[z_row + d]);
        const float n_val = float(bfloat(float(y_cur[rr][q_dv]) * inv_rms)) * nw[q_dv];
        const float g_val = 1.0f / (1.0f + metal::exp(-z_val));
        f0[q_dv] = float(p0[rr][q_dv]) * sgn0[q_dv];
        f1[q_dv] = float(bfloat(n_val * g_val)) * sgn1[q_dv];
      }

#pragma clang loop unroll(full)
      for (ushort lb = 1; lb <= 16; lb <<= 1) {
#pragma clang loop unroll(full)
        for (int q_dv = 0; q_dv < 4; ++q_dv) {
          const float o0 = simd_shuffle_xor(f0[q_dv], lb);
          f0[q_dv] = ((lane & lb) != 0u) ? (o0 - f0[q_dv]) : (f0[q_dv] + o0);
          const float o1 = simd_shuffle_xor(f1[q_dv], lb);
          f1[q_dv] = ((lane & lb) != 0u) ? (o1 - f1[q_dv]) : (f1[q_dv] + o1);
        }
      }
#pragma clang loop unroll(full)
      for (int step = 0; step < 2; ++step) {
        const int i0 = step * 2;
        const int i1 = step * 2 + 1;
        const float a0 = f0[i0], b0 = f0[i1];
        f0[i0] = a0 + b0; f0[i1] = a0 - b0;
        const float a1 = f1[i0], b1 = f1[i1];
        f1[i0] = a1 + b1; f1[i1] = a1 - b1;
      }
#pragma clang loop unroll(full)
      for (int step = 0; step < 2; ++step) {
        const float a0 = f0[step], b0 = f0[step + 2];
        f0[step] = a0 + b0; f0[step + 2] = a0 - b0;
        const float a1 = f1[step], b1 = f1[step + 2];
        f1[step] = a1 + b1; f1[step + 2] = a1 - b1;
      }

      const float inv_s256 = as_type<float>(0x3D800000u);
      float w0[4], w1[4];
      float amax = 0.0f;
#pragma clang loop unroll(full)
      for (int q_dv = 0; q_dv < 4; ++q_dv) {
        w0[q_dv] = (f0[q_dv] + f1[q_dv]) * inv_s256;
        w1[q_dv] = (f0[q_dv] - f1[q_dv]) * inv_s256;
        amax = metal::max(amax, metal::max(metal::abs(w0[q_dv]), metal::abs(w1[q_dv])));
      }
      amax = simd_max(amax);
      const float sv = metal::max(precise::divide(amax, 127.0f), 1e-20f);
      const float inv = precise::divide(1.0f, sv);
      const size_t row_off = (size_t(b) * size_t(S_out) + size_t(tok)) * size_t(HV * 128);
#pragma clang loop unroll(full)
      for (int q_dv = 0; q_dv < 4; ++q_dv) {
        const size_t d = size_t(q_dv) * 32u + size_t(lane);
        xq[row_off + size_t(h0) * 128u + d] = char(clamp(rint(w0[q_dv] * inv), -127.0f, 127.0f));
        xq[row_off + size_t(h1) * 128u + d] = char(clamp(rint(w1[q_dv] * inv), -127.0f, 127.0f));
      }
      if (lane == 0u) xs[size_t(blk) * size_t(S_out) + size_t(tok)] = sv;
    }
  }
}

#if WY_KERNEL == 2 || (WY_KERNEL == 5 && PAR_G2)
auto store_h = [&](int hv, thread auto& c_Ht) {
  const size_t st_base = (size_t(b) * size_t(HV) + size_t(hv)) * 128u * 128u;
  TNX_FOR_HELD(c_Ht, i, row, col) {
    state_out[st_base + size_t(row) * 128u + size_t(col)] = StT(c_Ht[i]);
  }
};
#if WY_KERNEL == 5
if (seg == (SEG_G - 1)) {
  store_h(h0, c_H0);
  store_h(h1, c_H1);
}
#else
store_h(h0, c_H0);
store_h(h1, c_H1);
#endif
#endif
#endif // FUSE_NGQ_V2

#else // !FUSE_NGQ

#ifndef WY_GQA_PAIR
#define WY_GQA_PAIR 0
#endif
#ifndef WY_DV8_SMEM
#define WY_DV8_SMEM 0
#endif

// WY_KERNEL == 2: Serial fused state scan + Y output (DV_SPLIT in {2, 4, 8}).
//   Grid: (DV_SPLIT * HV * TG_THREADS, B, 1) (or HK * DV_SPLIT * TG_THREADS when WY_GQA_PAIR != 0)
// WY_KERNEL == 5: Parallel Pass 2c (SEG_G in {4, 8, 16, 32, 64}, DV_SPLIT in {2, 4, 8}).
//   Grid: (SEG_G * HV * DV_SPLIT * TG_THREADS, B, 1) (or SEG_G * HK * DV_SPLIT * TG_THREADS when WY_GQA_PAIR != 0);
//   segment 0 reads state_in, seg 1 reads h_b1, seg >= 2 read h_bounds[seg-2].
constexpr int DV_ROWS = 128 / DV_SPLIT;
constexpr int NSG = (DV_SPLIT == 2) ? 8 : ((DV_SPLIT == 4 && SERIAL_NSG == 8) ? 8 : 4);
constexpr int TG_THREADS = NSG * 32;
constexpr bool NON_ALIAS_SMEM = (WY_FAST != 0) || (DV_SPLIT == 8);
static_assert(DV_SPLIT == 2 || DV_SPLIT == 4 || DV_SPLIT == 8, "DV_SPLIT must be 2, 4, or 8");
static_assert(NSG == 4 || NSG == 8, "SERIAL_NSG must be 4 or 8");
// The WY_V3/WY_V6 scan writes tg_vn_dec while tg_h is still read; only the WY_FAST layout keeps the two apart (the aliased
// layout below overlaps them at DV_SPLIT 2). Every V3/V6 launcher sets WY_FAST, so V3/V6 without it is not a kernel.
static_assert(!((WY_V3 || WY_V6) && !WY_FAST), "WY_V3/WY_V6 needs WY_FAST: the aliased layout overlaps tg_vn_dec and tg_h");
#if WY_GQA_PAIR
static_assert(WY_FAST != 0, "WY_GQA_PAIR requires WY_FAST");
static_assert(WY_V6 != 0, "WY_GQA_PAIR requires WY_V6");
static_assert(DV_SPLIT == 8 && DV_ROWS == 16, "WY_GQA_PAIR requires DV_SPLIT == 8");
static_assert(NSG == 4 && TG_THREADS == 128, "WY_GQA_PAIR requires NSG == 4");
static_assert((HV % HK) == 0 && (HV / HK) == 2, "WY_GQA_PAIR requires GQA == 2 (HV / HK == 2)");
#endif
#if WY_DV8_SMEM
static_assert(DV_SPLIT == 8, "WY_DV8_SMEM requires DV_SPLIT == 8");
static_assert(!WY_GQA_PAIR && !WY_V4, "WY_DV8_SMEM is for !WY_GQA_PAIR && !WY_V4");
#endif
#if WY_P2_REG_U
static_assert(DV_SPLIT == 8, "WY_P2_REG_U requires DV_SPLIT == 8");
static_assert(!WY_GQA_PAIR && !WY_V4, "WY_P2_REG_U is for !WY_GQA_PAIR && !WY_V4");
static_assert(!WY_DV8_SMEM, "WY_P2_REG_U replaces WY_DV8_SMEM");
#endif

const int gx = int(threadgroup_position_in_grid.x);
const int b = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n_chunks = g_cum_shape[2];
const int S_qk = n_chunks * 64;
const int S_out = (S_OUT_T > 0) ? int(s_out_p) : S_qk;
constexpr int QK_ROW_STRIDE = (QK_CHUNK != 0) ? 128 : (HK * 128);

#if WY_GQA_PAIR
#if WY_KERNEL == 5
const int seg = gx / (HK * DV_SPLIT); // 0..(SEG_G-1)
const int rem = gx % (HK * DV_SPLIT);
const int hk = rem / DV_SPLIT;
const int dv_blk = rem % DV_SPLIT;
const int base_L = n_chunks / SEG_G;
const int rem_L = n_chunks % SEG_G;
const int start_c = seg * base_L + metal::min(seg, rem_L);
const int end_c = start_c + base_L + ((seg < rem_L) ? 1 : 0);
#else
const int hk = gx / DV_SPLIT;
const int dv_blk = gx % DV_SPLIT;
const int start_c = 0;
const int end_c = n_chunks;
#endif

const int dv0 = dv_blk * DV_ROWS;
const int h0 = hk * 2;
const int h1 = hk * 2 + 1;
const size_t wuk_head0 = (size_t(b) * size_t(HV) + size_t(h0)) * size_t(n_chunks) * 64u * 128u;
const size_t wuk_head1 = wuk_head0 + size_t(n_chunks) * 64u * 128u;
const size_t a_head0 = (size_t(b) * size_t(HV) + size_t(h0)) * size_t(n_chunks) * 64u * 64u;
const size_t a_head1 = a_head0 + size_t(n_chunks) * 64u * 64u;
const size_t gc_head0 = (size_t(b) * size_t(HV) + size_t(h0)) * size_t(n_chunks) * 64u;
const size_t gc_head1 = gc_head0 + size_t(n_chunks) * 64u;
#else
#if WY_KERNEL == 5
const int seg = gx / (HV * DV_SPLIT); // 0..(SEG_G-1)
const int rem = gx % (HV * DV_SPLIT);
const int hv = rem / DV_SPLIT;
const int dv_blk = rem % DV_SPLIT;
const int base_L = n_chunks / SEG_G;
const int rem_L = n_chunks % SEG_G;
const int start_c = seg * base_L + metal::min(seg, rem_L);
const int end_c = start_c + base_L + ((seg < rem_L) ? 1 : 0);
#else
const int hv = gx / DV_SPLIT;
const int dv_blk = gx % DV_SPLIT;
const int start_c = 0;
const int end_c = n_chunks;
#endif

const int dv0 = dv_blk * DV_ROWS;
const int hk = hv / (HV / HK);

const size_t st_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 128u + size_t(dv0)) * 128u;
const size_t wuk_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * 64u * 128u;
const size_t a_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * 64u * 64u;
const size_t gc_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * 64u;
#endif

#if WY_FAST
constexpr bool USE_V4_SMEM = (WY_GQA_PAIR != 0) || (WY_V4 && (DV_SPLIT >= 4));
struct StateOutSmem {
#if WY_DV8_SMEM
  bfloat tg_h[DV_ROWS * 128];   // 4,096 B (DV8)
  bfloat tg_vn[64 * DV_ROWS];   // 2,048 B (DV8)
  union {
    bfloat tg_vn_dec[64 * DV_ROWS]; // 2,048 B (DV8)
    bfloat tg_u[64 * DV_ROWS];      // 2,048 B (DV8)
  } u_dec;
#elif WY_GQA_PAIR
  bfloat tg_h[DV_ROWS * 128];   // 4,096 B (DV8)
  bfloat tg_vn[64 * DV_ROWS];   // 2,048 B (DV8)
  bfloat tg_vn_dec[64 * DV_ROWS]; // 2,048 B (DV8)
  bfloat tg_u[64 * DV_ROWS];    // 2,048 B (DV8)
  float exp_g[64];              //   256 B
  float exp_dec[64];            //   256 B
#elif WY_V4
  union {
    struct {
      bfloat tg_h[DV_ROWS * 128];   // 16,384 B (DV2) | 8,192 B (DV4) | 4,096 B (DV8)
      bfloat tg_vn[64 * DV_ROWS];   //  8,192 B (DV2) | 4,096 B (DV4) | 2,048 B (DV8)
      bfloat tg_vn_dec[64 * DV_ROWS]; // 8,192 B (DV2) | 4,096 B (DV4) | 2,048 B (DV8)
    } base;
    struct {
      bfloat pad_base[USE_V4_SMEM ? (DV_ROWS * 128 + 64 * DV_ROWS + 64 * DV_ROWS) : 1];
      bfloat tg_u[USE_V4_SMEM ? (64 * DV_ROWS) : 1]; // 2,048 B (DV8) | 4,096 B (DV4)
      float exp_g[USE_V4_SMEM ? 64 : 1];             //   256 B
      float exp_dec[USE_V4_SMEM ? 64 : 1];           //   256 B
    } v4;
  } u_v4;
#else
  bfloat tg_h[DV_ROWS * 128];   // 16,384 B (DV2) | 8,192 B (DV4) | 4,096 B (DV8)
  bfloat tg_vn[64 * DV_ROWS];   //  8,192 B (DV2) | 4,096 B (DV4) | 2,048 B (DV8)
  bfloat tg_vn_dec[64 * DV_ROWS]; // 8,192 B (DV2) | 4,096 B (DV4) | 2,048 B (DV8)
#endif
};
static_assert(sizeof(StateOutSmem) <= 32768, "StateOutSmem(WY_FAST) must stay <= 32 KB");
static_assert(DV_SPLIT != 8 || sizeof(StateOutSmem) <= 16384, "StateOutSmem(DV8) must stay <= 16 KB");
#if WY_DV8_SMEM || WY_P2_REG_U
static_assert(sizeof(StateOutSmem) <= 8192, "StateOutSmem must fit 8KB for 4 TGs/core 1-wave occupancy");
#endif
threadgroup StateOutSmem smem __attribute__((aligned(16)));

constexpr auto upd_desc = matmul2d_descriptor(DV_ROWS, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<upd_desc, execution_simdgroups<NSG>> op_upd;
constexpr auto wh_desc = matmul2d_descriptor(64, DV_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<wh_desc, execution_simdgroups<NSG>> op_wh;
#if (WY_H_SPLIT2 == 1 || WY_H_SPLIT2 == 2)
constexpr auto wh_acc_desc = matmul2d_descriptor(64, DV_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<wh_acc_desc, execution_simdgroups<NSG>> op_wh_acc;
#endif
constexpr auto av_desc = matmul2d_descriptor(64, DV_ROWS, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<av_desc, execution_simdgroups<NSG>> op_av;

#if WY_V4
threadgroup bfloat* const p_tg_h = smem.u_v4.base.tg_h;
threadgroup bfloat* const p_tg_vn = smem.u_v4.base.tg_vn;
threadgroup bfloat* const p_tg_vn_dec = smem.u_v4.base.tg_vn_dec;
#else
threadgroup bfloat* const p_tg_h = smem.tg_h;
threadgroup bfloat* const p_tg_vn = smem.tg_vn;
#if WY_DV8_SMEM
threadgroup bfloat* const p_tg_vn_dec = smem.u_dec.tg_vn_dec;
threadgroup bfloat* const p_tg_u = smem.u_dec.tg_u;
#else
threadgroup bfloat* const p_tg_vn_dec = smem.tg_vn_dec;
#endif
#endif
#else
struct StateOutSmem {
  union {
    bfloat tg_h[DV_ROWS * 128];   // 16,384 B (DV2) | 8,192 B (DV4) | 4,096 B (DV8)
    bfloat vn_dec[64 * DV_ROWS];  //  8,192 B (DV2) | 4,096 B (DV4) | 2,048 B (DV8)
  } a;
  union {
    struct {
      float exp_g[64];            // 256 B
      float exp_dec[64];          // 256 B
      float decay_last;           // 4 B
    } pre;
    bfloat tg_vn[64 * DV_ROWS];   //  8,192 B (DV2) | 4,096 B (DV4) | 2,048 B (DV8)
  } b;
  // Separate storage when DV_SPLIT != 2 (NON_ALIAS_SMEM) so tg_h/tg_vn/tg_vn_dec/meta
  // never alias and only 2 barriers/chunk are needed; collapses to 16 B when DV_SPLIT == 2.
  struct {
    bfloat tg_vn_dec[NON_ALIAS_SMEM ? (64 * DV_ROWS) : 1]; // 4,096 B (DV4) | 2,048 B (DV8)
    float exp_g[NON_ALIAS_SMEM ? 64 : 1];                  //   256 B
    float exp_dec[NON_ALIAS_SMEM ? 64 : 1];                //   256 B
    float decay_last;                                      //     4 B
  } extra;
};
static_assert(sizeof(StateOutSmem) <= 25600, "StateOutSmem must stay <= 25 KB");
threadgroup StateOutSmem smem __attribute__((aligned(16)));

constexpr auto upd_desc = matmul2d_descriptor(DV_ROWS, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<upd_desc, execution_simdgroups<NSG>> op_upd;
constexpr auto wh_desc = matmul2d_descriptor(64, DV_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<wh_desc, execution_simdgroups<NSG>> op_wh;
#if (WY_H_SPLIT2 == 1 || WY_H_SPLIT2 == 2)
constexpr auto wh_acc_desc = matmul2d_descriptor(64, DV_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<wh_acc_desc, execution_simdgroups<NSG>> op_wh_acc;
#endif
constexpr auto av_desc = matmul2d_descriptor(64, DV_ROWS, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<av_desc, execution_simdgroups<NSG>> op_av;

threadgroup bfloat* const p_tg_h = smem.a.tg_h;
threadgroup float* const p_exp_g = NON_ALIAS_SMEM ? smem.extra.exp_g : smem.b.pre.exp_g;
threadgroup float* const p_exp_dec = NON_ALIAS_SMEM ? smem.extra.exp_dec : smem.b.pre.exp_dec;
threadgroup float& r_decay_last = NON_ALIAS_SMEM ? smem.extra.decay_last : smem.b.pre.decay_last;
threadgroup bfloat* const p_tg_vn = smem.b.tg_vn;
threadgroup bfloat* const p_tg_vn_dec = NON_ALIAS_SMEM ? smem.extra.tg_vn_dec : smem.a.vn_dec;
#endif

tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tH_tg(p_tg_h, dextents<int32_t, 2>(128, DV_ROWS), array<int32_t, 2>({1, 128}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVN_tg(p_tg_vn, dextents<int32_t, 2>(DV_ROWS, 64), array<int32_t, 2>({1, DV_ROWS}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVNdec_tg(p_tg_vn_dec, dextents<int32_t, 2>(DV_ROWS, 64), array<int32_t, 2>({1, DV_ROWS}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy((device bfloat*)k, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW_dummy((device bfloat*)w, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA_dummy((device bfloat*)a, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

#if WY_GQA_PAIR
auto c_H0 = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
auto c_H1 = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
constexpr int H_CAP = (DV_ROWS * 128) / TG_THREADS;
constexpr int WH_CAP = (64 * DV_ROWS) / TG_THREADS;
bool over_h = false, over_wh = false, over_av = false;
ulong hm_h = 0, hm_wh = 0, hm_av = 0;
{
  auto c_wh_probe = op_wh.template get_destination_cooperative_tensor<decltype(tW_dummy), decltype(tH_tg), float>();
  auto c_av_probe = op_av.template get_destination_cooperative_tensor<decltype(tA_dummy), decltype(tVN_tg), float>();
  hm_h = tnx_held_mask<H_CAP>(c_H0, over_h);
  hm_wh = tnx_held_mask<WH_CAP>(c_wh_probe, over_wh);
  hm_av = tnx_held_mask<WH_CAP>(c_av_probe, over_av);
}
auto load_h = [&](int hv_idx, thread auto& c_Ht) {
  const size_t st_base = ((size_t(b) * size_t(HV) + size_t(hv_idx)) * 128u + size_t(dv0)) * 128u;
#if WY_KERNEL == 5
  if (seg == 0) {
    if constexpr (HAS_SSM_INIT == 0) {
      TNX_FOR_HELD_V(c_Ht, i) c_Ht[i] = 0.0f;
    } else {
      TNX_FOR_HELD(c_Ht, i, row, col) {
        c_Ht[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
      }
    }
  } else if (seg == 1) {
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_b1[st_base + size_t(row) * 128u + size_t(col)]);
    }
#if !PAR_G2
#if TREE_2B
  } else if (seg <= 8) {
    const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv_idx)) * 7u + size_t(seg - 2)) * 128u + size_t(dv0)) * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  } else if ((seg & 7) == 0) {
    const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv_idx)) * 6u + size_t((seg >> 3) - 2)) * 128u + size_t(dv0)) * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(hb_blk[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  } else {
    const int grp_sub = ((seg >> 3) - 1) * 7 + ((seg & 7) - 1);
    const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv_idx)) * 49u + size_t(grp_sub)) * 128u + size_t(dv0)) * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(hb_sub[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#else
  } else {
    const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv_idx)) * size_t(SEG_G - 2) + size_t(seg - 2)) * 128u + size_t(dv0)) * 128u;
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#endif
#else
  }
#endif
#else
  if constexpr (HAS_SSM_INIT == 0) {
    TNX_FOR_HELD_V(c_Ht, i) c_Ht[i] = 0.0f;
  } else {
    TNX_FOR_HELD(c_Ht, i, row, col) {
      c_Ht[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
    }
  }
#endif
};
load_h(h0, c_H0);
load_h(h1, c_H1);
#else
auto c_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
constexpr int H_CAP = (DV_ROWS * 128) / TG_THREADS;
constexpr int WH_CAP = (64 * DV_ROWS) / TG_THREADS;
bool over_h = false, over_wh = false, over_av = false;
ulong hm_h = 0, hm_wh = 0, hm_av = 0;
{
  auto c_wh_probe = op_wh.template get_destination_cooperative_tensor<decltype(tW_dummy), decltype(tH_tg), float>();
  auto c_av_probe = op_av.template get_destination_cooperative_tensor<decltype(tA_dummy), decltype(tVN_tg), float>();
  hm_h = tnx_held_mask<H_CAP>(c_H, over_h);
  hm_wh = tnx_held_mask<WH_CAP>(c_wh_probe, over_wh);
  hm_av = tnx_held_mask<WH_CAP>(c_av_probe, over_av);
}
#if WY_KERNEL == 5
if (seg == 0) {
  if constexpr (HAS_SSM_INIT == 0) {
    TNX_FOR_HELD_V(c_H, i) c_H[i] = 0.0f;
  } else {
    TNX_FOR_HELD(c_H, i, row, col) {
      c_H[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
    }
  }
} else if (seg == 1) {
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(h_b1[st_base + size_t(row) * 128u + size_t(col)]);
  }
#if !PAR_G2
#if TREE_2B
} else if (seg <= 8) {
  const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv)) * 7u + size_t(seg - 2)) * 128u + size_t(dv0)) * 128u;
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
  }
} else if ((seg & 7) == 0) {
  const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv)) * 6u + size_t((seg >> 3) - 2)) * 128u + size_t(dv0)) * 128u;
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(hb_blk[hb_base + size_t(row) * 128u + size_t(col)]);
  }
} else {
  const int grp_sub = ((seg >> 3) - 1) * 7 + ((seg & 7) - 1);
  const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv)) * 49u + size_t(grp_sub)) * 128u + size_t(dv0)) * 128u;
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(hb_sub[hb_base + size_t(row) * 128u + size_t(col)]);
  }
}
#else
} else {
  const size_t hb_base = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 2) + size_t(seg - 2)) * 128u + size_t(dv0)) * 128u;
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(h_bounds[hb_base + size_t(row) * 128u + size_t(col)]);
  }
}
#endif
#else
}
#endif
#else
if constexpr (HAS_SSM_INIT == 0) {
  TNX_FOR_HELD_V(c_H, i) c_H[i] = 0.0f;
} else {
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
  }
}
#endif
#endif

auto store_y = [&](int chunk_idx, size_t yb, thread auto& c_av_ref) {
  if (chunk_idx * 64 + 64 <= S_out) {
    auto d_y = op_av.template get_destination_cooperative_tensor<decltype(tA_dummy), decltype(tVN_tg), OutT>();
    if (!over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(WH_CAP); ++i) d_y[i] = OutT(c_av_ref[i]);
    } else {
      TNX_FOR_HELD_V(c_av_ref, i) d_y[i] = OutT(c_av_ref[i]);
    }
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> outY((device OutT*)y + yb, dextents<int32_t, 2>(DV_ROWS, 64), array<int32_t, 2>({1, HV * 128}));
    d_y.store(outY);
  } else {
    const int valid_rows = S_out - chunk_idx * 64;
    if (!over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_av_ref, i, row, col) {
        if (row < valid_rows) y[yb + size_t(row) * size_t(HV) * 128u + size_t(col)] = OutT(c_av_ref[i]);
      }
    } else {
      TNX_FOR_HELD(c_av_ref, i, row, col) {
        if (row < valid_rows) y[yb + size_t(row) * size_t(HV) * 128u + size_t(col)] = OutT(c_av_ref[i]);
      }
    }
  }
};

#if WY_GQA_PAIR
const int u_r = tid / 2;
const int u_c8 = (tid % 2) * 8;
uint4 u_pref = uint4(0u);
float gc_pref = 0.0f;
float gc_last_pref = 0.0f;
if (start_c < end_c) {
  u_pref = *(const device uint4*)(u + wuk_head0 + size_t(start_c) * 64u * 128u + size_t(u_r) * 128u + size_t(dv0 + u_c8));
  if (tid < 64) {
    gc_pref = g_cum[gc_head0 + size_t(start_c) * 64u + size_t(tid)];
    gc_last_pref = g_cum[gc_head0 + size_t(start_c) * 64u + 63u];
  }
}

for (int c = start_c; c < end_c; ++c) {
#if WY_KERNEL == 5
#if PAR_G2
  const bool need_upd = (seg == (SEG_G - 1)) || (c + 1 < end_c);
#else
  const bool need_upd = (c + 1 < end_c);
#endif
#else
  constexpr bool need_upd = true;
#endif
  const size_t qk_base = (QK_CHUNK != 0)
      ? (((size_t(b) * size_t(HK) + size_t(hk)) * size_t(n_chunks) + size_t(c)) * 64u * 128u)
      : ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));

  auto run_head = [&](
      int hv_idx,
      size_t wuk_head_hv,
      size_t a_head_hv,
      thread auto& c_H_ref,
      bool do_pref,
      size_t pref_wuk_head,
      size_t pref_gc_head,
      int pref_c) {
    const size_t wuk_off = wuk_head_hv + size_t(c) * 64u * 128u;
    const size_t a_off = a_head_hv + size_t(c) * 64u * 64u;
    const size_t y_base = (size_t(b) * size_t(S_out) + size_t(c) * 64u) * size_t(HV) * 128u + size_t(hv_idx) * 128u + size_t(dv0);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)w + wuk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

    {
      auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
      if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < short(H_CAP); ++i) d_H[i] = bfloat(c_H_ref[i]);
      } else {
        TNX_FOR_HELD_V(c_H_ref, i) d_H[i] = bfloat(c_H_ref[i]);
      }
      d_H.store(tH_tg);
    }
    *(threadgroup uint4*)(smem.tg_u + size_t(u_r) * 16u + size_t(u_c8)) = u_pref;
    if (tid < 64) {
      constexpr float LOG2E_V6 = 1.4426950408889634f;
      const float gc_l2 = gc_pref * LOG2E_V6;
      const float gc_last_l2 = simd_broadcast(gc_last_pref * LOG2E_V6, ushort(0));
      smem.exp_g[tid] = metal::fast::exp2(gc_l2);
      smem.exp_dec[tid] = need_upd ? metal::fast::exp2(gc_last_l2 - gc_l2) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float decay_last = need_upd ? smem.exp_g[63] : 1.0f;

    {
      auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
      op_wh.run(tW, tH_tg, c_wh);
      auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
      auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
      if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
        int prev_r = -1;
        float prev_dec = 1.0f;
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
          if (row != prev_r) {
            prev_r = row;
            prev_dec = smem.exp_dec[row];
          }
          const float vn_val = float(smem.tg_u[row * DV_ROWS + col]) - c_wh[i];
          d_vn[i] = bfloat(vn_val);
          if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        }
      } else {
        int prev_r = -1;
        float prev_dec = 1.0f;
        TNX_FOR_HELD(c_wh, i, row, col) {
          if (row != prev_r) {
            prev_r = row;
            prev_dec = smem.exp_dec[row];
          }
          const float vn_val = float(smem.tg_u[row * DV_ROWS + col]) - c_wh[i];
          d_vn[i] = bfloat(vn_val);
          if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        }
      }
      d_vn.store(tVN_tg);
      if (need_upd) d_vn_dec.store(tVNdec_tg);
    }

    auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
    {
      auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
      op_wh.run(tQ, tH_tg, c_qh);
      if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP) && !over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
        int prev_r = -1;
        float prev_eg = 1.0f;
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
          (void)col;
          if (row != prev_r) {
            prev_r = row;
            prev_eg = smem.exp_g[row];
          }
          c_av[i] = c_qh[i] * prev_eg;
        }
      } else {
        TNX_FOR_HELD(c_qh, i, row, col) {
          (void)col;
          c_qh[i] *= smem.exp_g[row];
        }
        TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
      }
    }

    if (do_pref) {
      u_pref = *(const device uint4*)(u + pref_wuk_head + size_t(pref_c) * 64u * 128u + size_t(u_r) * 128u + size_t(dv0 + u_c8));
      if (tid < 64) {
        gc_pref = g_cum[pref_gc_head + size_t(pref_c) * 64u + size_t(tid)];
        gc_last_pref = g_cum[pref_gc_head + size_t(pref_c) * 64u + 63u];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_av.run(tA, tVN_tg, c_av);

#if WY_KERNEL == 5
    if (need_upd) {
#endif
      if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < short(H_CAP); ++i) c_H_ref[i] *= decay_last;
      } else {
        TNX_FOR_HELD_V(c_H_ref, i) c_H_ref[i] *= decay_last;
      }
      op_upd.run(tVNdec_tg, tK, c_H_ref);
#if WY_KERNEL == 5
    }
#endif

    store_y(c, y_base, c_av);
  };

  run_head(h0, wuk_head0, a_head0, c_H0, true, wuk_head1, gc_head1, c);
  run_head(h1, wuk_head1, a_head1, c_H1, (c + 1 < end_c), wuk_head0, gc_head0, c + 1);
}

#if WY_KERNEL == 2 || (WY_KERNEL == 5 && PAR_G2)
auto store_h = [&](int hv_idx, thread auto& c_Ht) {
  const size_t st_base = ((size_t(b) * size_t(HV) + size_t(hv_idx)) * 128u + size_t(dv0)) * 128u;
  TNX_FOR_HELD(c_Ht, i, row, col) {
    state_out[st_base + size_t(row) * 128u + size_t(col)] = StT(c_Ht[i]);
  }
};
#if WY_KERNEL == 5
if (seg == (SEG_G - 1)) {
  store_h(h0, c_H0);
  store_h(h1, c_H1);
}
#else
store_h(h0, c_H0);
store_h(h1, c_H1);
#endif
#endif

#else // !WY_GQA_PAIR
#if WY_DV8_SMEM && (WY_V3 || WY_V6) && !WY_V4
const int u_r = tid / 2;
const int u_c8 = (tid % 2) * 8;
uint4 u_pref = uint4(0u);
if (start_c < end_c) {
  u_pref = *(const device uint4*)(u + wuk_head + size_t(start_c) * 64u * 128u + size_t(u_r) * 128u + size_t(dv0 + u_c8));
}
#elif WY_P2_REG_U && (WY_V3 || WY_V6) && !WY_V4
bfloat u_reg[WH_CAP];
auto load_u_reg = [&](int ch_idx) {
  auto c_wh_probe_u = op_wh.template get_destination_cooperative_tensor<decltype(tW_dummy), decltype(tH_tg), float>();
  const size_t u_off = wuk_head + size_t(ch_idx) * 64u * 128u;
  if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(WH_CAP, c_wh_probe_u, i, row, col) {
      u_reg[i] = u[u_off + size_t(row) * 128u + size_t(dv0 + col)];
    }
  } else if (!over_wh) {
    TNX_FOR_HELD_IN(hm_wh, WH_CAP, c_wh_probe_u, i, row, col) {
      u_reg[i] = u[u_off + size_t(row) * 128u + size_t(dv0 + col)];
    }
  }
};
if (start_c < end_c) {
  load_u_reg(start_c);
}
#endif

for (int c = start_c; c < end_c; ++c) {
#if WY_KERNEL == 5
#if PAR_G2
  const bool need_upd = (seg == (SEG_G - 1)) || (c + 1 < end_c);
#else
  const bool need_upd = (c + 1 < end_c);
#endif
#else
  constexpr bool need_upd = true;
#endif
  const size_t wuk_off = wuk_head + size_t(c) * 64u * 128u;
  const size_t a_off = a_head + size_t(c) * 64u * 64u;
  const size_t gc_off = gc_head + size_t(c) * 64u;
  const size_t qk_base = (QK_CHUNK != 0)
      ? (((size_t(b) * size_t(HK) + size_t(hk)) * size_t(n_chunks) + size_t(c)) * 64u * 128u)
      : ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
  const size_t y_base = (size_t(b) * size_t(S_out) + size_t(c) * 64u) * size_t(HV) * 128u + size_t(hv) * 128u + size_t(dv0);

#if (WY_V3 || WY_V6) && !WY_V4
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)w + wuk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

  {
    auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) d_H[i] = bfloat(c_H[i]);
    } else {
      TNX_FOR_HELD_V(c_H, i) d_H[i] = bfloat(c_H[i]);
    }
    d_H.store(tH_tg);
  }
#if WY_DV8_SMEM
  *(threadgroup uint4*)(p_tg_u + size_t(u_r) * 16u + size_t(u_c8)) = u_pref;
#endif
  const float gc0 = g_cum[gc_off + size_t(lane)];
  const float gc1 = g_cum[gc_off + 32u + size_t(lane)];
  const float gc_last = simd_broadcast(gc1, ushort(31));
#if WY_V6 && (WY_H_SPLIT2 == 0)
  constexpr float LOG2E_V6 = 1.4426950408889634f;
  const float gc0_l2 = gc0 * LOG2E_V6;
  const float gc1_l2 = gc1 * LOG2E_V6;
  const float gc_last_l2 = gc_last * LOG2E_V6;
  const float eg0 = metal::fast::exp2(gc0_l2);
  const float eg1 = metal::fast::exp2(gc1_l2);
  const float ed0 = need_upd ? metal::fast::exp2(gc_last_l2 - gc0_l2) : 1.0f;
  const float ed1 = need_upd ? metal::fast::exp2(gc_last_l2 - gc1_l2) : 1.0f;
#else
  const float eg0 = metal::exp(gc0);
  const float eg1 = metal::exp(gc1);
  const float ed0 = need_upd ? metal::exp(gc_last - gc0) : 1.0f;
  const float ed1 = need_upd ? metal::exp(gc_last - gc1) : 1.0f;
#endif
  const float decay_last = need_upd ? simd_broadcast(eg1, ushort(31)) : 1.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
#if WY_H_SPLIT2 >= 2
  auto d_vn_dec_lo = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
#endif
  auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
  {
    auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
    auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
    op_wh.run(tW, tH_tg, c_wh);
    op_wh.run(tQ, tH_tg, c_qh);
#if (WY_H_SPLIT2 == 1 || WY_H_SPLIT2 == 2)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto d_H_lo = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
      if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < short(H_CAP); ++i) d_H_lo[i] = bfloat(c_H[i] - float(bfloat(c_H[i])));
      } else {
        TNX_FOR_HELD_V(c_H, i) d_H_lo[i] = bfloat(c_H[i] - float(bfloat(c_H[i])));
      }
      d_H_lo.store(tH_tg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_wh_acc.run(tW, tH_tg, c_wh);
    op_wh_acc.run(tQ, tH_tg, c_qh);
#endif
    auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
    if (metal::simd_all(!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP))) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        const float ed_lo = simd_shuffle(ed0, ushort(row & 31));
        const float ed_hi = simd_shuffle(ed1, ushort(row & 31));
        const float dec = (row < 32) ? ed_lo : ed_hi;
#if WY_DV8_SMEM
        const float u_val = float(p_tg_u[row * DV_ROWS + col]);
#elif WY_P2_REG_U
        const float u_val = float(u_reg[i]);
#else
        const float u_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]);
#endif
        const float vn_val = u_val - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) {
          const float vn_dec_val = vn_val * dec;
          const bfloat vnd_hi = bfloat(vn_dec_val);
          d_vn_dec[i] = vnd_hi;
#if WY_H_SPLIT2 >= 2
          d_vn_dec_lo[i] = bfloat(vn_dec_val - float(vnd_hi));
#endif
        }
      }
    } else {
      TNX_FOR_HELD(c_wh, i, row, col) {
#if WY_V6 && (WY_H_SPLIT2 == 0)
        const float dec = need_upd ? metal::fast::exp2((gc_last - g_cum[gc_off + size_t(row)]) * 1.4426950408889634f) : 1.0f;
#else
        const float dec = need_upd ? metal::exp(gc_last - g_cum[gc_off + size_t(row)]) : 1.0f;
#endif
#if WY_DV8_SMEM
        const float u_val = float(p_tg_u[row * DV_ROWS + col]);
#elif WY_P2_REG_U
        const float u_val = !over_wh ? float(u_reg[i]) : float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]);
#else
        const float u_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]);
#endif
        const float vn_val = u_val - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) {
          const float vn_dec_val = vn_val * dec;
          const bfloat vnd_hi = bfloat(vn_dec_val);
          d_vn_dec[i] = vnd_hi;
#if WY_H_SPLIT2 >= 2
          d_vn_dec_lo[i] = bfloat(vn_dec_val - float(vnd_hi));
#endif
        }
      }
    }
    d_vn.store(tVN_tg);
#if !WY_DV8_SMEM
    if (need_upd) d_vn_dec.store(tVNdec_tg);
#endif
    if (metal::simd_all(!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP) && !over_av && hm_av == TNX_FULL_MASK(WH_CAP))) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
        (void)col;
        const float eg_lo = simd_shuffle(eg0, ushort(row & 31));
        const float eg_hi = simd_shuffle(eg1, ushort(row & 31));
        const float eg = (row < 32) ? eg_lo : eg_hi;
        c_av[i] = c_qh[i] * eg;
      }
    } else {
      TNX_FOR_HELD(c_qh, i, row, col) {
        (void)col;
#if WY_V6 && (WY_H_SPLIT2 == 0)
        c_qh[i] *= metal::fast::exp2(g_cum[gc_off + size_t(row)] * 1.4426950408889634f);
#else
        c_qh[i] *= metal::exp(g_cum[gc_off + size_t(row)]);
#endif
      }
      TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#if WY_DV8_SMEM
  // p_tg_u reads finished before the barrier above; safe to overwrite the union with tVNdec_tg.
  if (need_upd) {
    d_vn_dec.store(tVNdec_tg);
  }
  if (c + 1 < end_c) {
    const int nc = c + 1;
    u_pref = *(const device uint4*)(u + wuk_head + size_t(nc) * 64u * 128u + size_t(u_r) * 128u + size_t(dv0 + u_c8));
  }
#elif WY_P2_REG_U
  if (c + 1 < end_c) {
    load_u_reg(c + 1);
  }
#endif

  op_av.run(tA, tVN_tg, c_av);

#if WY_KERNEL == 5
  if (need_upd) {
#endif
#if WY_DV8_SMEM
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
    } else {
      TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
    }
    op_upd.run(tVNdec_tg, tK, c_H);
#if WY_H_SPLIT2 >= 2
    threadgroup_barrier(mem_flags::mem_threadgroup);
    d_vn_dec_lo.store(tVNdec_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_upd.run(tVNdec_tg, tK, c_H);
#endif
#if WY_KERNEL == 5
  }
#endif

  store_y(c, y_base, c_av);
#if WY_DV8_SMEM
  if (c + 1 < end_c) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif

#elif WY_FAST
#if WY_V4
  static_assert(!WY_V5, "WY_V4 and WY_V5 are mutually exclusive");
  if constexpr (DV_SPLIT >= 4) {
    constexpr int U_VECS_PER_ROW = DV_ROWS / 8;
    constexpr int U_VECS_TOT = 64 * U_VECS_PER_ROW;
#pragma clang loop unroll(full)
    for (int v_idx = tid; v_idx < U_VECS_TOT; v_idx += TG_THREADS) {
      const int u_r = v_idx / U_VECS_PER_ROW;
      const int u_c8 = (v_idx % U_VECS_PER_ROW) * 8;
      *(threadgroup uint4*)(smem.u_v4.v4.tg_u + size_t(u_r) * size_t(DV_ROWS) + size_t(u_c8)) =
          *(const device uint4*)(u + wuk_off + size_t(u_r) * 128u + size_t(dv0 + u_c8));
    }
    if (tid < 64) {
      const float gc = g_cum[gc_off + size_t(tid)];
      smem.u_v4.v4.exp_g[tid] = metal::exp(gc);
      if (need_upd) {
        const float gc_last_v4 = g_cum[gc_off + 63u];
        smem.u_v4.v4.exp_dec[tid] = metal::exp(gc_last_v4 - gc);
      }
    }
  }
#endif
#if WY_V5
  constexpr float LOG2E = 1.4426950408889634f;
  const float gc_last_l2 = need_upd ? (g_cum[gc_off + 63u] * LOG2E) : 0.0f;
  const float decay_last = need_upd ? metal::fast::exp2(gc_last_l2) : 1.0f;
#else
  float gc_last = 0.0f;
  float decay_last = 1.0f;
  if constexpr (!USE_V4_SMEM) {
    gc_last = need_upd ? g_cum[gc_off + 63u] : 0.0f;
    decay_last = need_upd ? metal::exp(gc_last) : 1.0f;
  }
#endif

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)w + wuk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

  {
    auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) d_H[i] = bfloat(c_H[i]);
    } else {
      TNX_FOR_HELD_V(c_H, i) d_H[i] = bfloat(c_H[i]);
    }
    d_H.store(tH_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#if WY_V4
  if constexpr (DV_SPLIT >= 4) {
    decay_last = need_upd ? smem.u_v4.v4.exp_g[63] : 1.0f;
  }
#endif

#if WY_V5
  auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
  {
    auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
    auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
    op_wh.run(tW, tH_tg, c_wh);
    op_wh.run(tQ, tH_tg, c_qh);

    auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
    auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
    const device bfloat* u_chunk = u + wuk_off + size_t(dv0);
    const device float* gc_chunk = g_cum + gc_off;
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP) && !over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
      int prev_r = -1;
      float prev_eg = 1.0f;
      float prev_dec = 1.0f;
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          const float gc_l2 = gc_chunk[size_t(row)] * LOG2E;
          prev_eg = metal::fast::exp2(gc_l2);
          prev_dec = need_upd ? metal::fast::exp2(gc_last_l2 - gc_l2) : 1.0f;
        }
        const float vn_val = float(u_chunk[size_t(row) * 128u + size_t(col)]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        c_av[i] = c_qh[i] * prev_eg;
      }
    } else {
      int prev_r = -1;
      float prev_eg = 1.0f;
      float prev_dec = 1.0f;
      TNX_FOR_HELD(c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          const float gc_l2 = gc_chunk[size_t(row)] * LOG2E;
          prev_eg = metal::fast::exp2(gc_l2);
          prev_dec = need_upd ? metal::fast::exp2(gc_last_l2 - gc_l2) : 1.0f;
        }
        const float vn_val = float(u_chunk[size_t(row) * 128u + size_t(col)]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        c_qh[i] *= prev_eg;
      }
      TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
    }
    d_vn.store(tVN_tg);
    if (need_upd) d_vn_dec.store(tVNdec_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#else
  auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
  auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
  op_wh.run(tW, tH_tg, c_wh);
  op_wh.run(tQ, tH_tg, c_qh);

  auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
  auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
#if WY_V4
  if constexpr (DV_SPLIT >= 4) {
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
      int prev_r = -1;
      float prev_eg = 1.0f;
      float prev_dec = 1.0f;
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          prev_eg = smem.u_v4.v4.exp_g[row];
          prev_dec = need_upd ? smem.u_v4.v4.exp_dec[row] : 1.0f;
        }
        const float vn_val = float(smem.u_v4.v4.tg_u[row * DV_ROWS + col]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        c_qh[i] *= prev_eg;
      }
    } else {
      int prev_r = -1;
      float prev_eg = 1.0f;
      float prev_dec = 1.0f;
      TNX_FOR_HELD(c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          prev_eg = smem.u_v4.v4.exp_g[row];
          prev_dec = need_upd ? smem.u_v4.v4.exp_dec[row] : 1.0f;
        }
        const float vn_val = float(smem.u_v4.v4.tg_u[row * DV_ROWS + col]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        c_qh[i] *= prev_eg;
      }
    }
  } else
#endif
  {
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
      int prev_r = -1;
      float prev_eg = 1.0f;
      float prev_dec = 1.0f;
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          const float gc = g_cum[gc_off + size_t(row)];
          prev_eg = metal::exp(gc);
          prev_dec = need_upd ? metal::exp(gc_last - gc) : 1.0f;
        }
        const float vn_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        c_qh[i] *= prev_eg;
      }
    } else {
      int prev_r = -1;
      float prev_eg = 1.0f;
      float prev_dec = 1.0f;
      TNX_FOR_HELD(c_wh, i, row, col) {
        if (row != prev_r) {
          prev_r = row;
          const float gc = g_cum[gc_off + size_t(row)];
          prev_eg = metal::exp(gc);
          prev_dec = need_upd ? metal::exp(gc_last - gc) : 1.0f;
        }
        const float vn_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * prev_dec);
        c_qh[i] *= prev_eg;
      }
    }
  }
  d_vn.store(tVN_tg);
  if (need_upd) d_vn_dec.store(tVNdec_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
  if (!over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
    for (short i = 0; i < short(WH_CAP); ++i) c_av[i] = c_qh[i];
  } else {
    TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
  }
#endif
  op_av.run(tA, tVN_tg, c_av);

#if WY_KERNEL == 5
  if (need_upd) {
#endif
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
    } else {
      TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
    }
    op_upd.run(tVNdec_tg, tK, c_H);
#if WY_KERNEL == 5
  }
#endif

  store_y(c, y_base, c_av);
#else
  if (sg < 2u) {
    const uint t64 = sg * 32u + lane;
    const float gc = g_cum[gc_off + size_t(t64)];
    const float eg = metal::exp(gc);
    p_exp_g[t64] = eg;
    if (need_upd) {
      const float gc_last = g_cum[gc_off + 63u];
      p_exp_dec[t64] = metal::exp(gc_last - gc);
      if (t64 == 63u) r_decay_last = eg;
    }
  }

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)w + wuk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

  {
    auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) d_H[i] = bfloat(c_H[i]);
    } else {
      TNX_FOR_HELD_V(c_H, i) d_H[i] = bfloat(c_H[i]);
    }
    d_H.store(tH_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay_last = need_upd ? r_decay_last : 1.0f;
  auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
  auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
  {
    auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
    op_wh.run(tW, tH_tg, c_wh);
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        const float vn_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * p_exp_dec[row]);
      }
    } else {
      TNX_FOR_HELD(c_wh, i, row, col) {
        const float vn_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) - c_wh[i];
        d_vn[i] = bfloat(vn_val);
        if (need_upd) d_vn_dec[i] = bfloat(vn_val * p_exp_dec[row]);
      }
    }
  }
  auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
  op_wh.run(tQ, tH_tg, c_qh);
  if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
      (void)col;
      c_qh[i] *= p_exp_g[row];
    }
  } else {
    TNX_FOR_HELD(c_qh, i, row, col) {
      (void)col;
      c_qh[i] *= p_exp_g[row];
    }
  }
  if constexpr (!NON_ALIAS_SMEM) {
    // DV_SPLIT == 2: p_tg_vn aliases p_exp_g/p_exp_dec and p_tg_vn_dec aliases p_tg_h.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  d_vn.store(tVN_tg);
  if (need_upd) d_vn_dec.store(tVNdec_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  {
    auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
    if (!over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(WH_CAP); ++i) c_av[i] = c_qh[i];
    } else {
      TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
    }
    op_av.run(tA, tVN_tg, c_av);
    store_y(c, y_base, c_av);
  }

#if WY_KERNEL == 5
  if (need_upd) {
#endif
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
    } else {
      TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
    }
    op_upd.run(tVNdec_tg, tK, c_H);
#if WY_KERNEL == 5
  }
#endif

  if constexpr (!NON_ALIAS_SMEM) {
    if (c + 1 < end_c) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#endif
}

#if WY_KERNEL == 2 || (WY_KERNEL == 5 && PAR_G2)
#if WY_KERNEL == 5
if (seg == (SEG_G - 1)) {
#endif
  TNX_FOR_HELD(c_H, i, row, col) {
    state_out[st_base + size_t(row) * 128u + size_t(col)] = StT(c_H[i]);
  }
#if WY_KERNEL == 5
}
#endif
#endif
#endif // WY_GQA_PAIR

#endif // FUSE_NGQ

#elif WY_KERNEL == 3

// Pass 2a (SEG_G in {8, 16, 32}, DV_SPLIT in {2, 4, 8, 16}):
//   DV_SPLIT == 8 uses Stacked [B; M] (12.5 KB SMEM <= 16 KB): s=0 runs DV_SPLIT=4 (32 rows) -> h_b1;
//   seg=1..SEG_G-1 stacks H_B (rows 0..15) + H_M (rows 16..31) into [32, 128] sharing W, K, g_cum, barriers.
//   DV_SPLIT == 16 uses Stacked [B; M] at DV_SPLIT=4 (24.8 KB SMEM): s=0 runs DV_SPLIT=2 (64 rows) -> h_b1;
//   seg=1..SEG_G-1 stacks H_B (rows 0..31) + H_M (rows 32..63) into [64, 128], halving grid & W/K reads.
constexpr bool STACKED_BM8 = (DV_SPLIT == 8);
constexpr bool STACKED_BM4 = (DV_SPLIT == 16);
constexpr bool STACKED_BM = (STACKED_BM8 || STACKED_BM4);
constexpr int STACK_HALF = STACKED_BM4 ? 32 : 16;
constexpr int P2A_ROWS = STACKED_BM4 ? 64 : (STACKED_BM8 ? 32 : (128 / DV_SPLIT));
constexpr int NSG = (DV_SPLIT == 2 || STACKED_BM4) ? 8 : 4;
constexpr int TG_THREADS = NSG * 32;
constexpr int U_VECS_PER_ROW = P2A_ROWS / 8;
constexpr int U_VECS_TOT = 64 * U_VECS_PER_ROW;
constexpr int U_ITERS = U_VECS_TOT / TG_THREADS;
static_assert(DV_SPLIT == 2 || DV_SPLIT == 4 || DV_SPLIT == 8 || DV_SPLIT == 16, "Pass 2a expects DV_SPLIT 2, 4, 8, or 16");

const int gx = int(threadgroup_position_in_grid.x);
#if PAR_G2
const bool is_s0 = true;
const bool is_m = false;
const int seg = 0;
int hv = 0;
int dv_blk = 0;
int dv0 = 0;
if constexpr (STACKED_BM) {
  constexpr int S0_SPLIT = STACKED_BM4 ? 2 : 4;
  hv = gx / S0_SPLIT;
  dv_blk = gx % S0_SPLIT;
  dv0 = dv_blk * P2A_ROWS;
} else {
  hv = gx / DV_SPLIT;
  dv_blk = gx % DV_SPLIT;
  dv0 = dv_blk * P2A_ROWS;
}
#else
bool is_s0 = false;
bool is_m = false;
int seg = 0;
int hv = 0;
int dv_blk = 0;
int dv0 = 0;
if constexpr (STACKED_BM) {
  constexpr int S0_SPLIT = STACKED_BM4 ? 2 : 4;
  constexpr int BM_SPLIT = STACKED_BM4 ? 4 : 8;
  const int s0_tgs = HV * S0_SPLIT;
  is_s0 = (gx < s0_tgs);
  if (is_s0) {
    hv = gx / S0_SPLIT;
    dv_blk = gx % S0_SPLIT;
    dv0 = dv_blk * P2A_ROWS;
  } else {
    const int g_tail = gx - s0_tgs;
    const int per_seg = HV * BM_SPLIT;
    seg = 1 + g_tail / per_seg;
    const int r_seg = g_tail % per_seg;
    hv = r_seg / BM_SPLIT;
    dv_blk = r_seg % BM_SPLIT;
    dv0 = dv_blk * STACK_HALF;
  }
} else {
  const int hv_dv = HV * DV_SPLIT;
  is_s0 = (gx < hv_dv);
  if (is_s0) {
    hv = gx / DV_SPLIT;
    dv_blk = gx % DV_SPLIT;
  } else {
    const int g_tail = gx - hv_dv;
    const int per_seg = HV * 2 * DV_SPLIT;
    seg = 1 + g_tail / per_seg;
    const int r_seg = g_tail % per_seg;
    hv = r_seg / (2 * DV_SPLIT);
    const int r_hv = r_seg % (2 * DV_SPLIT);
    is_m = (r_hv >= DV_SPLIT);
    dv_blk = r_hv % DV_SPLIT;
  }
  dv0 = dv_blk * P2A_ROWS;
}
#endif
const int b = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const int n_chunks = g_cum_shape[2];
const int base_L = n_chunks / SEG_G;
const int rem_L = n_chunks % SEG_G;
const int S = n_chunks * 64;
const int hk = hv / (HV / HK);

const int start_c = seg * base_L + metal::min(seg, rem_L);
const int end_c = start_c + base_L + ((seg < rem_L) ? 1 : 0);

struct Pass2aSmem {
  bfloat tg_h[P2A_ROWS * 128];  // 16,384 B (DV2/STACKED_BM4) | 8,192 B (DV4/STACKED_BM8)
  bfloat tg_buf[64 * P2A_ROWS]; // 8,192 B (DV2/STACKED_BM4) | 4,096 B (DV4/STACKED_BM8)
  float exp_dec[64];            // 256 B
  float decay_last;             // 4 B
};
static_assert(sizeof(Pass2aSmem) <= 25000, "Pass2aSmem must stay <= 25 KB");
threadgroup Pass2aSmem smem __attribute__((aligned(16)));

constexpr auto upd_desc = matmul2d_descriptor(P2A_ROWS, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<upd_desc, execution_simdgroups<NSG>> op_upd;
constexpr auto wh_desc = matmul2d_descriptor(64, P2A_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<wh_desc, execution_simdgroups<NSG>> op_wh;

tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tH_tg(smem.tg_h, dextents<int32_t, 2>(128, P2A_ROWS), array<int32_t, 2>({1, 128}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVNdec_tg(smem.tg_buf, dextents<int32_t, 2>(P2A_ROWS, 64), array<int32_t, 2>({1, P2A_ROWS}));
constexpr int QK_ROW_STRIDE = (QK_CHUNK != 0) ? 128 : (HK * 128);
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy((device bfloat*)k, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW_dummy((device bfloat*)w, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));

auto c_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
constexpr int H_CAP = (P2A_ROWS * 128) / TG_THREADS;
constexpr int WH_CAP = (64 * P2A_ROWS) / TG_THREADS;
bool over_h = false, over_wh = false;
ulong hm_h = 0, hm_wh = 0;
{
  auto c_wh_probe = op_wh.template get_destination_cooperative_tensor<decltype(tW_dummy), decltype(tH_tg), float>();
  hm_h = tnx_held_mask<H_CAP>(c_H, over_h);
  hm_wh = tnx_held_mask<WH_CAP>(c_wh_probe, over_wh);
}

const size_t st_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 128u + size_t(dv0)) * 128u;
const size_t wuk_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * 64u * 128u;
const size_t gc_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * 64u;

if (is_s0) {
  if constexpr (HAS_SSM_INIT == 0) {
    TNX_FOR_HELD_V(c_H, i) c_H[i] = 0.0f;
  } else {
    TNX_FOR_HELD(c_H, i, row, col) {
      c_H[i] = float(state_in[st_base + size_t(row) * 128u + size_t(col)]);
    }
  }
} else if constexpr (STACKED_BM) {
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = (row >= STACK_HALF && (dv0 + (row - STACK_HALF)) == col) ? 1.0f : 0.0f;
  }
} else if (!is_m) {
  TNX_FOR_HELD_V(c_H, i) c_H[i] = 0.0f;
} else {
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = ((dv0 + row) == col) ? 1.0f : 0.0f;
  }
}

for (int c = start_c; c < end_c; ++c) {
  const size_t wuk_off = wuk_head + size_t(c) * 64u * 128u;
  const size_t gc_off = gc_head + size_t(c) * 64u;
  const size_t qk_base = (QK_CHUNK != 0)
      ? (((size_t(b) * size_t(HK) + size_t(hk)) * size_t(n_chunks) + size_t(c)) * 64u * 128u)
      : ((size_t(b) * size_t(S) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);

  if (sg < 2u) {
    const uint t64 = sg * 32u + lane;
#if WY_V5 || WY_V6
    constexpr float LOG2E_P2A = 1.4426950408889634f;
    const float gc_l2 = g_cum[gc_off + size_t(t64)] * LOG2E_P2A;
    const float gc_last_l2 = g_cum[gc_off + 63u] * LOG2E_P2A;
    smem.exp_dec[t64] = metal::fast::exp2(gc_last_l2 - gc_l2);
    if (t64 == 63u) smem.decay_last = metal::fast::exp2(gc_last_l2);
#else
    const float gc = g_cum[gc_off + size_t(t64)];
    const float gc_last = g_cum[gc_off + 63u];
    smem.exp_dec[t64] = metal::exp(gc_last - gc);
    if (t64 == 63u) smem.decay_last = metal::exp(gc_last);
#endif
  }

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, QK_ROW_STRIDE}));

  if (!is_s0 && c == start_c) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float decay_last = smem.decay_last;
    if constexpr (STACKED_BM) {
      constexpr int H_VECS = STACK_HALF / 8; // 2 for BM8, 4 for BM4
      const int ur = tid / H_VECS;
      const int uc = (tid % H_VECS) * 8;
      const float dec = smem.exp_dec[ur];
      {
        const uint4 uu = *(const device uint4*)(u + wuk_off + size_t(ur) * 128u + size_t(dv0 + uc));
        const vec<bfloat, 4> u0 = as_type<vec<bfloat, 4>>(uu.xy);
        const vec<bfloat, 4> u1 = as_type<vec<bfloat, 4>>(uu.zw);
        const vec<bfloat, 4> vd0 = vec<bfloat, 4>(vec<float, 4>(u0) * dec);
        const vec<bfloat, 4> vd1 = vec<bfloat, 4>(vec<float, 4>(u1) * dec);
        *(threadgroup uint4*)(smem.tg_buf + ur * P2A_ROWS + uc) = uint4(as_type<uint2>(vd0), as_type<uint2>(vd1));
      }
      {
        const uint4 wu = *(const device uint4*)(w + wuk_off + size_t(ur) * 128u + size_t(dv0 + uc));
        const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wu.xy);
        const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wu.zw);
        const vec<bfloat, 4> vd0 = vec<bfloat, 4>(vec<float, 4>(w0) * (-dec));
        const vec<bfloat, 4> vd1 = vec<bfloat, 4>(vec<float, 4>(w1) * (-dec));
        *(threadgroup uint4*)(smem.tg_buf + ur * P2A_ROWS + STACK_HALF + uc) = uint4(as_type<uint2>(vd0), as_type<uint2>(vd1));
      }
      if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
        for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
      } else {
        TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
      }
    } else {
      const device bfloat* src_ptr = is_m ? (w + wuk_off) : (u + wuk_off);
      const float sgn = is_m ? -1.0f : 1.0f;
#pragma clang loop unroll(full)
      for (int e = 0; e < U_ITERS; ++e) {
        const int v_idx = tid + e * TG_THREADS;
        const int ur = v_idx / U_VECS_PER_ROW;
        const int uc = (v_idx % U_VECS_PER_ROW) * 8;
        const float dec = sgn * smem.exp_dec[ur];
        const uint4 uu = *(const device uint4*)(src_ptr + size_t(ur) * 128u + size_t(dv0 + uc));
        const vec<bfloat, 4> u0 = as_type<vec<bfloat, 4>>(uu.xy);
        const vec<bfloat, 4> u1 = as_type<vec<bfloat, 4>>(uu.zw);
        const vec<bfloat, 4> vd0 = vec<bfloat, 4>(vec<float, 4>(u0) * dec);
        const vec<bfloat, 4> vd1 = vec<bfloat, 4>(vec<float, 4>(u1) * dec);
        *(threadgroup uint4*)(smem.tg_buf + ur * P2A_ROWS + uc) = uint4(as_type<uint2>(vd0), as_type<uint2>(vd1));
      }
      if (is_m) {
        if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
          for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
        } else {
          TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_upd.run(tVNdec_tg, tK, c_H);
    continue;
  }

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW((device bfloat*)w + wuk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));

  {
    auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) d_H[i] = bfloat(c_H[i]);
    } else {
      TNX_FOR_HELD_V(c_H, i) d_H[i] = bfloat(c_H[i]);
    }
    d_H.store(tH_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay_last = smem.decay_last;
  auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
  op_wh.run(tW, tH_tg, c_wh);

  auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
  if constexpr (STACKED_BM) {
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        const float u_val = (is_s0 || col < STACK_HALF) ? float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) : 0.0f;
        d_vn_dec[i] = bfloat((u_val - c_wh[i]) * smem.exp_dec[row]);
      }
    } else {
      TNX_FOR_HELD(c_wh, i, row, col) {
        const float u_val = (is_s0 || col < STACK_HALF) ? float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) : 0.0f;
        d_vn_dec[i] = bfloat((u_val - c_wh[i]) * smem.exp_dec[row]);
      }
    }
  } else if (!is_m) {
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        const float vn_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) - c_wh[i];
        d_vn_dec[i] = bfloat(vn_val * smem.exp_dec[row]);
      }
    } else {
      TNX_FOR_HELD(c_wh, i, row, col) {
        const float vn_val = float(u[wuk_off + size_t(row) * 128u + size_t(dv0 + col)]) - c_wh[i];
        d_vn_dec[i] = bfloat(vn_val * smem.exp_dec[row]);
      }
    }
  } else {
    if (!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
        (void)col;
        d_vn_dec[i] = bfloat((-c_wh[i]) * smem.exp_dec[row]);
      }
    } else {
      TNX_FOR_HELD(c_wh, i, row, col) {
        (void)col;
        d_vn_dec[i] = bfloat((-c_wh[i]) * smem.exp_dec[row]);
      }
    }
  }
  d_vn_dec.store(tVNdec_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
    for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
  } else {
    TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
  }
  op_upd.run(tVNdec_tg, tK, c_H);
}

#if PAR_G2
{
  auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), SegT>();
  if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
    for (short i = 0; i < short(H_CAP); ++i) d_H[i] = SegT(c_H[i]);
  } else {
    TNX_FOR_HELD_V(c_H, i) d_H[i] = SegT(c_H[i]);
  }
  tensor<device SegT, dextents<int32_t, 2>, tensor_inline> outH(h_b1 + st_base, dextents<int32_t, 2>(128, P2A_ROWS), array<int32_t, 2>({1, 128}));
  d_H.store(outH);
}
#else
if (STACKED_BM && !is_s0) {
  const size_t seg_off = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 1) + size_t(seg - 1)) * 128u + size_t(dv0)) * 128u;
  if constexpr (sizeof(SegT) == 2) {
    auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), SegT>();
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(H_CAP); ++i) d_H[i] = SegT(c_H[i]);
    } else {
      TNX_FOR_HELD_V(c_H, i) d_H[i] = SegT(c_H[i]);
    }
    tensor<threadgroup SegT, dextents<int32_t, 2>, tensor_inline> tH_seg_tg((threadgroup SegT*)smem.tg_h, dextents<int32_t, 2>(128, P2A_ROWS), array<int32_t, 2>({1, 128}));
    d_H.store(tH_seg_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr int OUT_VECS = (STACK_HALF * 128) / 8;
    constexpr int OUT_ITERS = OUT_VECS / TG_THREADS;
#pragma clang loop unroll(full)
    for (int e = 0; e < OUT_ITERS; ++e) {
      const int v_idx = tid + e * TG_THREADS;
      const int r = v_idx / 16;
      const int c8 = (v_idx % 16) * 8;
      const size_t out_off = seg_off + size_t(r) * 128u + size_t(c8);
      *(device uint4*)(b_seg + out_off) = *(const threadgroup uint4*)((const threadgroup SegT*)smem.tg_h + size_t(r) * 128u + size_t(c8));
      *(device uint4*)(m_seg + out_off) = *(const threadgroup uint4*)((const threadgroup SegT*)smem.tg_h + size_t(STACK_HALF + r) * 128u + size_t(c8));
    }
  } else {
    // 4-byte SegT (float) would overrun smem.tg_h (sized for 2-byte bfloat); write c_H directly to b_seg/m_seg.
    if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(H_CAP, c_H, i, row, col) {
        if (row < STACK_HALF) {
          b_seg[seg_off + size_t(row) * 128u + size_t(col)] = SegT(c_H[i]);
        } else {
          m_seg[seg_off + size_t(row - STACK_HALF) * 128u + size_t(col)] = SegT(c_H[i]);
        }
      }
    } else {
      TNX_FOR_HELD(c_H, i, row, col) {
        if (row < STACK_HALF) {
          b_seg[seg_off + size_t(row) * 128u + size_t(col)] = SegT(c_H[i]);
        } else {
          m_seg[seg_off + size_t(row - STACK_HALF) * 128u + size_t(col)] = SegT(c_H[i]);
        }
      }
    }
  }
} else {
  const size_t dst_off = is_s0
                             ? st_base
                             : (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 1) + size_t(seg - 1)) * 128u + size_t(dv0)) * 128u;
  device SegT* dst = is_s0 ? h_b1 : (is_m ? m_seg : b_seg);

  auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), SegT>();
  if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
    for (short i = 0; i < short(H_CAP); ++i) d_H[i] = SegT(c_H[i]);
  } else {
    TNX_FOR_HELD_V(c_H, i) d_H[i] = SegT(c_H[i]);
  }
  tensor<device SegT, dextents<int32_t, 2>, tensor_inline> outH(dst + dst_off, dextents<int32_t, 2>(128, P2A_ROWS), array<int32_t, 2>({1, 128}));
  d_H.store(outH);
}
#endif

#elif WY_KERNEL == 4 || WY_KERNEL == 6 || WY_KERNEL == 7 || WY_KERNEL == 8

// Pass 2b (flat WY_KERNEL == 4; or 2-level P=8 tree scan for G=64: WY_KERNEL 6, 7, 8):
static_assert(DV_SPLIT == 4 || DV_SPLIT == 8, "Pass 2b expects DV_SPLIT 4 or 8");
constexpr int DV_ROWS = 128 / DV_SPLIT;
constexpr int NSG = (DV_SPLIT == 4) ? 8 : 4;
constexpr int HM_CAP = (DV_ROWS * 128) / (NSG * 32);
const int gx = int(threadgroup_position_in_grid.x);
const int hd_str = HV * DV_SPLIT;
const int blk = gx / hd_str;
const int rem_g = gx % hd_str;
const int hv = rem_g / DV_SPLIT;
const int dv_blk = rem_g % DV_SPLIT;
const int dv0 = dv_blk * DV_ROWS;
const int b = int(threadgroup_position_in_grid.y);

threadgroup SegT tg_h[DV_ROWS * 128] __attribute__((aligned(16)));

constexpr auto hm_desc = matmul2d_descriptor(DV_ROWS, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<hm_desc, execution_simdgroups<NSG>> op_hm;

tensor<threadgroup SegT, dextents<int32_t, 2>, tensor_inline> tH_tg(tg_h, dextents<int32_t, 2>(128, DV_ROWS), array<int32_t, 2>({1, 128}));
#if WY_KERNEL == 7
tensor<device SegT, dextents<int32_t, 2>, tensor_inline> tM_dummy((device SegT*)m_grp, dextents<int32_t, 2>(128, 128), array<int32_t, 2>({1, 128}));
#else
tensor<device SegT, dextents<int32_t, 2>, tensor_inline> tM_dummy((device SegT*)m_seg, dextents<int32_t, 2>(128, 128), array<int32_t, 2>({1, 128}));
#endif

auto c_H = op_hm.template get_destination_cooperative_tensor<decltype(tH_tg), decltype(tM_dummy), float>();
bool over_hm = false;
const ulong hm_hm = tnx_held_mask<HM_CAP>(c_H, over_hm);
const bool full_hm = !over_hm && (hm_hm == TNX_FULL_MASK(HM_CAP));

const size_t st_base = ((size_t(b) * size_t(HV) + size_t(hv)) * 128u + size_t(dv0)) * 128u;
const size_t dv_off = size_t(dv0) * 128u;

auto store_hm_out = [&](device SegT* dst, size_t off) {
  auto d_hb = op_hm.template get_destination_cooperative_tensor<decltype(tH_tg), decltype(tM_dummy), SegT>();
  if (full_hm) {
#pragma clang loop unroll(full)
    for (short i = 0; i < short(HM_CAP); ++i) d_hb[i] = SegT(c_H[i]);
  } else {
    TNX_FOR_HELD_V(c_H, i) d_hb[i] = SegT(c_H[i]);
  }
  tensor<device SegT, dextents<int32_t, 2>, tensor_inline> outHB(dst + off, dextents<int32_t, 2>(128, DV_ROWS), array<int32_t, 2>({1, 128}));
  d_hb.store(outHB);
};

auto step_hm = [&](const device SegT* b_ptr, const device SegT* m_ptr, size_t bm_off, bool add_b) {
  auto d_H = op_hm.template get_destination_cooperative_tensor<decltype(tH_tg), decltype(tM_dummy), SegT>();
  if (full_hm) {
#pragma clang loop unroll(full)
    for (short i = 0; i < short(HM_CAP); ++i) d_H[i] = SegT(c_H[i]);
  } else {
    TNX_FOR_HELD_V(c_H, i) d_H[i] = SegT(c_H[i]);
  }
  d_H.store(tH_tg);
  if (add_b) {
    if (full_hm) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(HM_CAP, c_H, i, row, col) {
        c_H[i] = float(b_ptr[bm_off + dv_off + size_t(row) * 128u + size_t(col)]);
      }
    } else {
      TNX_FOR_HELD(c_H, i, row, col) {
        c_H[i] = float(b_ptr[bm_off + dv_off + size_t(row) * 128u + size_t(col)]);
      }
    }
  } else {
    if (full_hm) {
#pragma clang loop unroll(full)
      for (short i = 0; i < short(HM_CAP); ++i) c_H[i] = 0.0f;
    } else {
      TNX_FOR_HELD_V(c_H, i) c_H[i] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tensor<device SegT, dextents<int32_t, 2>, tensor_inline> tM((device SegT*)m_ptr + bm_off, dextents<int32_t, 2>(128, 128), array<int32_t, 2>({1, 128}));
  op_hm.run(tH_tg, tM, c_H);
  threadgroup_barrier(mem_flags::mem_threadgroup);
};

#if WY_KERNEL == 4
const size_t head_bm_base = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 1) * 128u * 128u;
const size_t head_hb_base = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(SEG_G - 2) * 128u * 128u;
TNX_FOR_HELD(c_H, i, row, col) {
  c_H[i] = float(h_b1[st_base + size_t(row) * 128u + size_t(col)]);
}
for (int idx = 0; idx < (SEG_G - 1); ++idx) {
  step_hm(b_seg, m_seg, head_bm_base + size_t(idx) * 128u * 128u, true);
  if (idx < (SEG_G - 2)) {
    store_hm_out(h_bounds, head_hb_base + size_t(idx) * 128u * 128u + dv_off);
  }
}
TNX_FOR_HELD(c_H, i, row, col) {
  state_out[st_base + size_t(row) * 128u + size_t(col)] = StT(c_H[i]);
}
#elif WY_KERNEL == 6
// Grid: (15 * HV * DV_SPLIT * TG_THREADS, B, 1).
// blk == 0: h_b1 -> hb_0[0..6] (H_2..H_8). blk = 1..14: p = 1..7 compose 8 segs -> b_grp/m_grp[p-1].
const size_t head_bm_base = (size_t(b) * size_t(HV) + size_t(hv)) * 63u * 128u * 128u;
const size_t head_7_base = (size_t(b) * size_t(HV) + size_t(hv)) * 7u * 128u * 128u;
if (blk == 0) {
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(h_b1[st_base + size_t(row) * 128u + size_t(col)]);
  }
  for (int s = 0; s < 7; ++s) {
    step_hm(b_seg, m_seg, head_bm_base + size_t(s) * 128u * 128u, true);
    store_hm_out(hb_0, head_7_base + size_t(s) * 128u * 128u + dv_off);
  }
} else {
  const int p = 1 + (blk - 1) / 2;
  const bool is_m = ((blk - 1) & 1) != 0;
  const int base_idx = 8 * p - 1;
  const device SegT* init_src = is_m ? m_seg : b_seg;
  const size_t init_off = head_bm_base + size_t(base_idx) * 128u * 128u + dv_off;
  TNX_FOR_HELD(c_H, i, row, col) {
    c_H[i] = float(init_src[init_off + size_t(row) * 128u + size_t(col)]);
  }
  for (int s = 1; s < 8; ++s) {
    step_hm(b_seg, m_seg, head_bm_base + size_t(base_idx + s) * 128u * 128u, !is_m);
  }
  store_hm_out(is_m ? m_grp : b_grp, head_7_base + size_t(p - 1) * 128u * 128u + dv_off);
}
#elif WY_KERNEL == 7
// Grid: (HV * DV_SPLIT * TG_THREADS, B, 1).
// hb_0[6] (H_8) -> hb_blk[0..5] (H_16..H_56) + state_out (H_64).
const size_t head_7_base = (size_t(b) * size_t(HV) + size_t(hv)) * 7u * 128u * 128u;
const size_t head_6_base = (size_t(b) * size_t(HV) + size_t(hv)) * 6u * 128u * 128u;
const size_t h8_off = head_7_base + 6u * 128u * 128u + dv_off;
TNX_FOR_HELD(c_H, i, row, col) {
  c_H[i] = float(hb_0[h8_off + size_t(row) * 128u + size_t(col)]);
}
for (int p = 0; p < 7; ++p) {
  step_hm(b_grp, m_grp, head_7_base + size_t(p) * 128u * 128u, true);
  if (p < 6) {
    store_hm_out(hb_blk, head_6_base + size_t(p) * 128u * 128u + dv_off);
  }
}
TNX_FOR_HELD(c_H, i, row, col) {
  state_out[st_base + size_t(row) * 128u + size_t(col)] = StT(c_H[i]);
}
#elif WY_KERNEL == 8
// Grid: (7 * HV * DV_SPLIT * TG_THREADS, B, 1).
// p = 1..7: H_{8*p} -> hb_sub[(p-1)*7 + 0..6] (H_{8*p+1}..H_{8*p+7}).
const int p = 1 + blk;
const size_t head_bm_base = (size_t(b) * size_t(HV) + size_t(hv)) * 63u * 128u * 128u;
const size_t head_7_base = (size_t(b) * size_t(HV) + size_t(hv)) * 7u * 128u * 128u;
const size_t head_6_base = (size_t(b) * size_t(HV) + size_t(hv)) * 6u * 128u * 128u;
const size_t head_49_base = (size_t(b) * size_t(HV) + size_t(hv)) * 49u * 128u * 128u;
const device SegT* h_start = (p == 1) ? hb_0 : hb_blk;
const size_t start_off = ((p == 1) ? (head_7_base + 6u * 128u * 128u) : (head_6_base + size_t(p - 2) * 128u * 128u)) + dv_off;
TNX_FOR_HELD(c_H, i, row, col) {
  c_H[i] = float(h_start[start_off + size_t(row) * 128u + size_t(col)]);
}
const int base_idx = 8 * p - 1;
for (int s = 0; s < 7; ++s) {
  step_hm(b_seg, m_seg, head_bm_base + size_t(base_idx + s) * 128u * 128u, true);
  store_hm_out(hb_sub, head_49_base + size_t((p - 1) * 7 + s) * 128u * 128u + dv_off);
}
#endif

#endif
