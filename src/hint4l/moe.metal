// HINT4L (L4G16-H256-B256F & L4G32-H256-B256F) 3D MoE Metal kernels in TurboNAX:
//   HINT4_MOE_MODE == 1: hint4l_moe_unpack_i8              (decode packed U8 + mscales -> exact INT8 [E, N, K])
//   HINT4_MOE_MODE == 2: hint4l_moe_gemv                   (decode gather-GEMV M=1..16, Stage-1 or Stage-2)
//   HINT4_MOE_MODE == 3: hint4l_moe_gemv_stage2_wsum       (decode Stage-2 across topk + weighted sum -> [M, K_OUT])
//   HINT4_MOE_MODE == 4: hint4l_moe_coop_b256_gemm         (prefill BM=64 BN=128 cooperative NAX grouped GEMM)
//   HINT4_MOE_MODE == 5: hint4l_moe_coop_stage2_scatter_b256 (prefill BM=64 BN=128 NAX Stage-2 + weighted scatter)
//   HINT4_MOE_MODE == 6: hint4l_moe_coop_stage1_swiglu_quant_b256 (prefill BM=64, 256-col NAX Stage-1 + SwiGLU + H256 + F quant)
//   HINT4_MOE_MODE == 7: hint4l_moe_grouped_gemv_b256               (decode expert-grouped M=4..16 Stage-1 or Stage-2)
//   HINT4_MOE_MODE == 8: hint4l_moe_gemv_i8                         (W8A8 decode gather-GEMV M=1..16, Stage-1 or Stage-2)
//   HINT4_MOE_MODE == 9: hint4l_moe_gemv_stage2_wsum_i8             (W8A8 decode Stage-2 across topk + weighted sum [+ shared gate])
//   HINT4_MOE_MODE == 10: hint4l_moe_gemv_stage1_swiglu             (decode fused Gate+Up+SwiGLU+H256)
//   HINT4_MOE_MODE == 11: hint4l_moe_coop_stage1_swiglu_quant_pairm_m8 (prefill BM=128 paired-M NAX Stage-1 + SwiGLU + H256 + F quant)
//   HINT4_MOE_MODE == 12: hint4l_moe_coop_stage2_scatter_pairm_m8      (prefill BM=128 paired-M NAX Stage-2 + weighted scatter)
//   HINT4_MOE_MODE == 13: hint4l_moe_route_pair_tiles                  (pair consecutive same-expert M=64 tiles -> PTILES, PCOUNT)

#ifndef HINT4_N_LUT
#define HINT4_N_LUT 16
#endif

#ifndef HINT4_M8_LUT_MODE
#define HINT4_M8_LUT_MODE 0
#endif

#if HINT4_M8_LUT_MODE == 0
#define M8_DECLARE_LUT_NOBARRIER(tid_) \
  threadgroup int8_t lut_m8[4096] __attribute__((aligned(16))); \
  ((threadgroup uint4*)lut_m8)[(tid_)] = ((const constant uint4*)HINT4_LUT_G16_M8)[(tid_)]
#define M8_DECLARE_LUT(tid_) \
  M8_DECLARE_LUT_NOBARRIER(tid_); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define M8_DECODE_F32_16(pw_, m_, w0_, w1_, w2_, w3_) \
  decode_hint4_g16_m8_tg_f32_16((pw_), (m_), lut_m8, (w0_), (w1_), (w2_), (w3_))
#define M8_DECODE_I8_16(pw_, m_, wc0_, wc1_, wc2_, wc3_) \
  decode_hint4_g16_m8_tg_i8_16((pw_), (m_), lut_m8, (wc0_), (wc1_), (wc2_), (wc3_))
#elif HINT4_M8_LUT_MODE == 1
#define M8_DECLARE_LUT_NOBARRIER(tid_) do { } while (0)
#define M8_DECLARE_LUT(tid_) do { } while (0)
#define M8_DECODE_F32_16(pw_, m_, w0_, w1_, w2_, w3_) \
  decode_hint4_g16_m8_f32_16((pw_), (m_), (w0_), (w1_), (w2_), (w3_))
#define M8_DECODE_I8_16(pw_, m_, wc0_, wc1_, wc2_, wc3_) \
  decode_hint4_g16_m8_i8_16((pw_), (m_), (wc0_), (wc1_), (wc2_), (wc3_))
#elif HINT4_M8_LUT_MODE == 2
#define M8_DECLARE_LUT_NOBARRIER(tid_) do { } while (0)
#define M8_DECLARE_LUT(tid_) do { } while (0)
#define M8_DECODE_F32_16(pw_, m_, w0_, w1_, w2_, w3_) \
  decode_hint4_g16_m8_cu64_f32_16((pw_), (m_), (const constant ulong2*)HINT4_LUT_G16_M8, (w0_), (w1_), (w2_), (w3_))
#define M8_DECODE_I8_16(pw_, m_, wc0_, wc1_, wc2_, wc3_) \
  decode_hint4_g16_m8_cu64_i8_16((pw_), (m_), (const constant ulong2*)HINT4_LUT_G16_M8, (wc0_), (wc1_), (wc2_), (wc3_))
#elif HINT4_M8_LUT_MODE == 3
#define M8_DECLARE_LUT_NOBARRIER(tid_) \
  threadgroup ulong2 lut_m8[256] __attribute__((aligned(16))); \
  lut_m8[(tid_)] = ((const constant ulong2*)HINT4_LUT_G16_M8)[(tid_)]
#define M8_DECLARE_LUT(tid_) \
  M8_DECLARE_LUT_NOBARRIER(tid_); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define M8_DECODE_F32_16(pw_, m_, w0_, w1_, w2_, w3_) \
  decode_hint4_g16_m8_tgu64_f32_16((pw_), (m_), lut_m8, (w0_), (w1_), (w2_), (w3_))
#define M8_DECODE_I8_16(pw_, m_, wc0_, wc1_, wc2_, wc3_) \
  decode_hint4_g16_m8_tgu64_i8_16((pw_), (m_), lut_m8, (wc0_), (wc1_), (wc2_), (wc3_))
#endif

#if HINT4_MOE_MODE == 3 || HINT4_MOE_MODE == 6 || HINT4_MOE_MODE == 11
#ifndef TNX_SPLITMIX_SIGN
#define TNX_SPLITMIX_SIGN(k_idx_, out_sgn_)              \
  do {                                                   \
    ulong z_ = ulong(k_idx_) + 0x9E3779B97F4A7C15ul;     \
    z_ = (z_ ^ (z_ >> 30)) * 0xBF58476D1CE4E5B9ul;       \
    z_ = (z_ ^ (z_ >> 27)) * 0x94D049BB133111EBul;       \
    z_ = z_ ^ (z_ >> 31);                                \
    (out_sgn_) = (z_ & 1ul) == 0ul ? 1.0f : -1.0f;       \
  } while (0)
#endif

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

#if HINT4_MOE_MODE == 1

static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

constexpr uint CHUNKS64_PER_THREAD = 4u;
const uint tid = thread_position_in_threadgroup.x;
#if HINT4_N_LUT == 256
threadgroup ulong2 lut_tg[256] __attribute__((aligned(16)));
init_lut_m8_u64(HINT4_LUT_G16_M8, lut_tg, tid, 256u);
threadgroup_barrier(mem_flags::mem_threadgroup);
#else
threadgroup int8_t lut_i8[256];
lut_i8[tid] = (GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

const size_t chunks_per_row = size_t(K) / 32u;
const size_t total_chunks32 = size_t(TOTAL_ROWS) * chunks_per_row;
const size_t base32 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS64_PER_THREAD * 2u) + size_t(tid) * 2u;
const size_t nb = size_t(K) / 256u;

for (uint u = 0u; u < CHUNKS64_PER_THREAD; ++u) {
  const size_t idx32 = base32 + size_t(u) * 512u;
  if (idx32 >= total_chunks32) break;

  if (idx32 + 1u < total_chunks32) {
    uint4 wr0, wr1, wr2, wr3;
#if HINT4_N_LUT == 256
    static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
    const device uint4* wp = (const device uint4*)(W + idx32 * 16u);
    const uint4 pw0 = wp[0];
    const uint4 pw1 = wp[1];
    const uint m_four = ((const device uint*)MS)[idx32 >> 1];
    decode_hint4_g16_m8_tgu64_32(pw0, ushort(m_four & 0xFFFFu), lut_tg, wr0, wr1);
    decode_hint4_g16_m8_tgu64_32(pw1, ushort(m_four >> 16), lut_tg, wr2, wr3);
    device uint4* dst = (device uint4*)(Q + idx32 * 32u);
#else
    const size_t row = idx32 / chunks_per_row;
    const size_t blk32 = idx32 % chunks_per_row;
    const device uint4* wp = (const device uint4*)(W + row * size_t(K / 2) + blk32 * 16u);
    const uint4 pw0 = wp[0];
    const uint4 pw1 = wp[1];
    const size_t g = blk32 >> 3;
    const uint chunk0 = uint(blk32 & 7u);
    const uint chunk1 = chunk0 | 1u;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS)[row * nb + g];
      decode_hint4_g16_tg_32_from_u64(pw0, m64, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g16_tg_32_from_u64(pw1, m64, chunk1, lut_i8, wr2, wr3);
    } else {
      const uint m32 = ((const device uint*)MS)[row * nb + g];
      decode_hint4_g32_tg_32_from_u32(pw0, m32, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g32_tg_32_from_u32(pw1, m32, chunk1, lut_i8, wr2, wr3);
    }
    device uint4* dst = (device uint4*)(Q + row * size_t(K) + blk32 * 32u);
#endif
    dst[0] = wr0;
    dst[1] = wr1;
    dst[2] = wr2;
    dst[3] = wr3;
  } else {
    uint4 wr0, wr1;
#if HINT4_N_LUT == 256
    static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
    const uint4 pw = *(const device uint4*)(W + idx32 * 16u);
    const ushort m_pair = ((const device ushort*)MS)[idx32];
    decode_hint4_g16_m8_tgu64_32(pw, m_pair, lut_tg, wr0, wr1);
    device uint4* dst = (device uint4*)(Q + idx32 * 32u);
#else
    const size_t row = idx32 / chunks_per_row;
    const size_t blk32 = idx32 % chunks_per_row;
    const uint4 pw = *(const device uint4*)(W + row * size_t(K / 2) + blk32 * 16u);
    const size_t g = blk32 >> 3;
    const uint chunk32 = uint(blk32 & 7u);
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS)[row * nb + g];
      decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_i8, wr0, wr1);
    } else {
      const uint m32 = ((const device uint*)MS)[row * nb + g];
      decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_i8, wr0, wr1);
    }
    device uint4* dst = (device uint4*)(Q + row * size_t(K) + blk32 * 32u);
#endif
    dst[0] = wr0;
    dst[1] = wr1;
  }
}

#elif HINT4_MOE_MODE == 2

#ifndef WITH_SHARED_S1
#define WITH_SHARED_S1 0
#endif

static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");
static_assert(WITH_SHARED_S1 == 0 || (ROWS_SG == 1 && BATCH_TOPK == 0), "WITH_SHARED_S1 requires ROWS_SG=1 and BATCH_TOPK=0");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT_NOBARRIER(tid);
threadgroup XT x_tg[(BATCH_TOPK != 0) ? K : 1] __attribute__((aligned(16)));
if constexpr (BATCH_TOPK != 0) {
  const uint tok_bt = threadgroup_position_in_grid.y;
  const device XT* x_tok = X_ROT + size_t(tok_bt) * size_t(K);
  for (int kk = int(tid) * 4; kk < K; kk += 256 * 4) {
    *(threadgroup vec<XT, 4>*)(x_tg + kk) = *(const device vec<XT, 4>*)(x_tok + kk);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#if HINT4_M8_LUT_MODE == 0 || HINT4_M8_LUT_MODE == 3
else {
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif
#else
threadgroup float lut_tg[256];
lut_tg[tid] = float((GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid]);
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;

#if HINT4_N_LUT == 256
static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
if constexpr (ROWS_SG == 2) {
  const int n0 = int(threadgroup_position_in_grid.x) * 16 + int(sgid) * 2;
  if (n0 >= N) return;
  const uint pair = threadgroup_position_in_grid.y;
  const uint ex = uint(INDS[pair]);
  const uint x_row = (IS_STAGE1 != 0) ? (pair / uint(K_TOP)) : pair;
  const device uchar* w_row0 = W + (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K / 2);
  const device uchar* w_row1 = w_row0 + size_t(K / 2);
  const size_t ms_off0 = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(nb);
  const size_t ms_off1 = ms_off0 + size_t(nb);
  const size_t ms_off_u8_0 = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K / 16);
  const size_t ms_off_u8_1 = ms_off_u8_0 + size_t(K / 16);
  const device float* ws_row0 = WS + ms_off0;
  const device float* ws_row1 = WS + ms_off1;
  const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0 = uint(g) * 256u + sub * 16u;
    const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));

    const uint2 pw0 = *(const device uint2*)(w_row0 + (k0 >> 1));
    const uchar m_idx0 = ((const device uchar*)MS)[ms_off_u8_0 + size_t(g) * 16u + sub];
    const float ws0 = ws_row0[g];
    const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
    const uchar m_idx1 = ((const device uchar*)MS)[ms_off_u8_1 + size_t(g) * 16u + sub];
    const float ws1 = ws_row1[g];

    float4 w0, w1, w2, w3;
    M8_DECODE_F32_16(pw0, m_idx0, w0, w1, w2, w3);
    const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    acc0 = metal::fma(d0, ws0, acc0);
    M8_DECODE_F32_16(pw1, m_idx1, w0, w1, w2, w3);
    const float d1 = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    acc1 = metal::fma(d1, ws1, acc1);
  }
  const float total0 = simd_sum(acc0);
  const float total1 = simd_sum(acc1);
  if (lane == 0u) {
    const size_t y_base = size_t(pair) * size_t(N) + size_t(n0);
    Y[y_base] = T(total0);
    Y[y_base + 1u] = T(total1);
  }
  return;
}
if constexpr (BATCH_TOPK != 0) {
  const int n_bt = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
  if (n_bt >= N) return;
  const uint tok_bt = threadgroup_position_in_grid.y;
  for (int t = 0; t < K_TOP; ++t) {
    const uint pair = tok_bt * uint(K_TOP) + uint(t);
    const uint ex = uint(INDS[pair]);
    const device uchar* w_row = W + (size_t(ex) * size_t(N) + size_t(n_bt)) * size_t(K / 2);
    const size_t ms_off = (size_t(ex) * size_t(N) + size_t(n_bt)) * size_t(nb);
    const size_t ms_off_u8 = (size_t(ex) * size_t(N) + size_t(n_bt)) * size_t(K / 16);
    const device float* ws_row = WS + ms_off;
    float acc = 0.0f;
    for (int g = int(half_sg); g < nb; g += 2) {
      const uint k0 = uint(g) * 256u + sub * 16u;
      const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
      const uchar m_idx = ((const device uchar*)MS)[ms_off_u8 + size_t(g) * 16u + sub];
      float4 w0, w1, w2, w3;
      M8_DECODE_F32_16(pw, m_idx, w0, w1, w2, w3);
      const float4 x0 = float4(*(const threadgroup vec<XT, 4>*)(x_tg + k0));
      const float4 x1 = float4(*(const threadgroup vec<XT, 4>*)(x_tg + k0 + 4u));
      const float4 x2 = float4(*(const threadgroup vec<XT, 4>*)(x_tg + k0 + 8u));
      const float4 x3 = float4(*(const threadgroup vec<XT, 4>*)(x_tg + k0 + 12u));
      const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
      acc = metal::fma(dot_val, ws_row[g], acc);
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
      Y[size_t(pair) * size_t(N) + size_t(n_bt)] = T(total);
    }
  }
  return;
}
#endif

const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint pair = threadgroup_position_in_grid.y;
#if WITH_SHARED_S1 != 0
if (pair >= uint(TOTAL_PAIRS)) {
  const uint tok0 = (pair - uint(TOTAL_PAIRS)) * 4u;
  const int bm = min(4, M_TOK - int(tok0));
  const device int8_t* w_srow = W_SGU + size_t(n) * size_t(K);
  float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0 = uint(g) * 256u + sub * 16u;
    const uint4 wq = *(const device uint4*)(w_srow + k0);
    const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y), c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const float ws_s = WS_SGU[size_t(g) * size_t(N) + size_t(n)];
    #pragma clang loop unroll(full)
    for (int b = 0; b < 4; ++b) {
      if (b < bm) {
        const device XT* x_ptr = X_ROT + size_t(tok0 + uint(b)) * size_t(K) + k0;
        const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr));
        const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + 4u));
        const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + 8u));
        const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + 12u));
        const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
        s_acc[b] = metal::fma(dot_val, ws_s, s_acc[b]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int b = 0; b < 4; ++b) {
    if (b < bm) {
      const float s_tot = simd_sum(s_acc[b]);
      if (lane == 0u) {
        Y[(size_t(TOTAL_PAIRS) + size_t(tok0 + uint(b))) * size_t(N) + size_t(n)] = T(s_tot);
      }
    }
  }
  return;
}
#endif
const uint ex = uint(INDS[pair]);
const uint x_row = (IS_STAGE1 != 0) ? (pair / uint(K_TOP)) : pair;

const device uchar* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 2);
const size_t ms_off = (size_t(ex) * size_t(N) + size_t(n)) * size_t(nb);
const device float* ws_row = WS + ms_off;
const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);

float acc = 0.0f;
#if HINT4_N_LUT == 256
const size_t ms_off_u8 = (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 16);
const int n_pairs256 = K / 512;
int step = 0;
for (; step + 1 < n_pairs256; step += 2) {
  const uint g_a = uint(step) * 2u + half_sg;
  const uint g_b = uint(step + 1) * 2u + half_sg;
  const uint k0_a = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint k0_b = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
  const uint2 pw_a = *(const device uint2*)(w_row + (k0_a >> 1));
  const uint2 pw_b = *(const device uint2*)(w_row + (k0_b >> 1));
  const uchar ma = ((const device uchar*)MS)[ms_off_u8 + size_t(g_a) * 16u + sub];
  const uchar mb = ((const device uchar*)MS)[ms_off_u8 + size_t(g_b) * 16u + sub];
  const float ws_a = ws_row[g_a];
  const float ws_b = ws_row[g_b];
  float4 w0, w1, w2, w3;
  M8_DECODE_F32_16(pw_a, ma, w0, w1, w2, w3);
  const float dot_a =
      metal::dot(w0, float4(*(const device vec<XT, 4>*)(x_ptr + k0_a))) +
      metal::dot(w1, float4(*(const device vec<XT, 4>*)(x_ptr + k0_a + 4u))) +
      metal::dot(w2, float4(*(const device vec<XT, 4>*)(x_ptr + k0_a + 8u))) +
      metal::dot(w3, float4(*(const device vec<XT, 4>*)(x_ptr + k0_a + 12u)));
  acc = metal::fma(dot_a, ws_a, acc);
  M8_DECODE_F32_16(pw_b, mb, w0, w1, w2, w3);
  const float dot_b =
      metal::dot(w0, float4(*(const device vec<XT, 4>*)(x_ptr + k0_b))) +
      metal::dot(w1, float4(*(const device vec<XT, 4>*)(x_ptr + k0_b + 4u))) +
      metal::dot(w2, float4(*(const device vec<XT, 4>*)(x_ptr + k0_b + 8u))) +
      metal::dot(w3, float4(*(const device vec<XT, 4>*)(x_ptr + k0_b + 12u)));
  acc = metal::fma(dot_b, ws_b, acc);
}
for (; step < n_pairs256; ++step) {
  const uint g = uint(step) * 2u + half_sg;
  const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  const uchar m_idx = ((const device uchar*)MS)[ms_off_u8 + size_t(g) * 16u + sub];
  float4 w0, w1, w2, w3;
  M8_DECODE_F32_16(pw, m_idx, w0, w1, w2, w3);
  const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
  const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
  const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
  const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));
  const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
  acc = metal::fma(dot_val, ws_row[g], acc);
}
if ((nb & 1) != 0 && half_sg == 0u) {
  const uint g = uint(n_pairs256 * 2);
  const uint k0 = g * 256u + lane * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  const uchar m_idx = ((const device uchar*)MS)[ms_off_u8 + size_t(g) * 16u + lane];
  float4 w0, w1, w2, w3;
  M8_DECODE_F32_16(pw, m_idx, w0, w1, w2, w3);
  const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
  const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
  const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
  const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));
  const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
  acc = metal::fma(dot_val, ws_row[g], acc);
}
#else
const int n_pairs256 = K / 512;
int step = 0;
for (; step + 1 < n_pairs256; step += 2) {
  const uint g_a = uint(step) * 2u + half_sg;
  const uint g_b = uint(step + 1) * 2u + half_sg;
  const uint k0_a = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint k0_b = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
  const uint2 pw_a = *(const device uint2*)(w_row + (k0_a >> 1));
  const uint2 pw_b = *(const device uint2*)(w_row + (k0_b >> 1));
  const float ws_a = ws_row[g_a];
  const float ws_b = ws_row[g_b];
  float4 wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
  if constexpr (GROUP_SIZE == 16) {
    const ulong ma64 = ((const device ulong*)MS)[ms_off + g_a];
    const ulong mb64 = ((const device ulong*)MS)[ms_off + g_b];
    decode_hint4_g16_tg_f32_16(pw_a, ma64, sub, lut_tg, wa0, wa1, wa2, wa3);
    decode_hint4_g16_tg_f32_16(pw_b, mb64, sub, lut_tg, wb0, wb1, wb2, wb3);
  } else {
    const uint ma32 = ((const device uint*)MS)[ms_off + g_a];
    const uint mb32 = ((const device uint*)MS)[ms_off + g_b];
    decode_hint4_g32_tg_f32_16(pw_a, ma32, sub, lut_tg, wa0, wa1, wa2, wa3);
    decode_hint4_g32_tg_f32_16(pw_b, mb32, sub, lut_tg, wb0, wb1, wb2, wb3);
  }
  const float4 xa0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_a));
  const float4 xa1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_a + 4u));
  const float4 xa2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_a + 8u));
  const float4 xa3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_a + 12u));
  const float4 xb0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_b));
  const float4 xb1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_b + 4u));
  const float4 xb2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_b + 8u));
  const float4 xb3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0_b + 12u));
  const float dot_a = metal::dot(wa0, xa0) + metal::dot(wa1, xa1) + metal::dot(wa2, xa2) + metal::dot(wa3, xa3);
  const float dot_b = metal::dot(wb0, xb0) + metal::dot(wb1, xb1) + metal::dot(wb2, xb2) + metal::dot(wb3, xb3);
  acc = metal::fma(dot_b, ws_b, metal::fma(dot_a, ws_a, acc));
}
for (; step < n_pairs256; ++step) {
  const uint g = uint(step) * 2u + half_sg;
  const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  float4 w0, w1, w2, w3;
  if constexpr (GROUP_SIZE == 16) {
    const ulong m64 = ((const device ulong*)MS)[ms_off + g];
    decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
  } else {
    const uint m32 = ((const device uint*)MS)[ms_off + g];
    decode_hint4_g32_tg_f32_16(pw, m32, sub, lut_tg, w0, w1, w2, w3);
  }
  const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
  const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
  const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
  const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));
  const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
  acc = metal::fma(dot_val, ws_row[g], acc);
}
if ((nb & 1) != 0 && half_sg == 0u) {
  const uint g = uint(n_pairs256 * 2);
  const uint k0 = g * 256u + lane * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  float4 w0, w1, w2, w3;
  if constexpr (GROUP_SIZE == 16) {
    const ulong m64 = ((const device ulong*)MS)[ms_off + g];
    decode_hint4_g16_tg_f32_16(pw, m64, lane, lut_tg, w0, w1, w2, w3);
  } else {
    const uint m32 = ((const device uint*)MS)[ms_off + g];
    decode_hint4_g32_tg_f32_16(pw, m32, lane, lut_tg, w0, w1, w2, w3);
  }
  const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
  const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
  const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
  const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));
  const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
  acc = metal::fma(dot_val, ws_row[g], acc);
}
#endif
const float total = simd_sum(acc);
if (lane == 0u) {
  Y[size_t(pair) * size_t(N) + size_t(n)] = T(total);
}

#elif HINT4_MOE_MODE == 3

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif
#ifndef INLINE_ACT_ROT
#define INLINE_ACT_ROT 0
#endif

static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");
static_assert(INLINE_ACT_ROT == 0 || (HINT4_N_LUT == 256 && INTER == 512 && TOPK <= 8), "INLINE_ACT_ROT requires M8, INTER=512, TOPK<=8");
static_assert(WITH_SHARED != 2 || (ROWS_SG == 1 && INLINE_ACT_ROT == 0), "WITH_SHARED==2 requires ROWS_SG=1 and INLINE_ACT_ROT=0");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT(tid);
#else
threadgroup float lut_tg[256];
lut_tg[tid] = float((GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid]);
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

#if WITH_SHARED == 2
const int sh_blk = int(threadgroup_position_in_grid.y);
const int tok0 = sh_blk * 4;
const int bm = min(4, M_TOK - tok0);
threadgroup uint ex_tg_s[4 * 16];
threadgroup float sc_tg_s[4 * 16];
if (TOPK <= 16 && int(tid) < bm * TOPK) {
  const int b_i = int(tid) / TOPK;
  const int t_i = int(tid) % TOPK;
  ex_tg_s[tid] = uint(INDS[(tok0 + b_i) * TOPK + t_i]);
  sc_tg_s[tid] = float(SCORES[(tok0 + b_i) * TOPK + t_i]);
}
if constexpr (TOPK <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);
#else
const int tok = int(threadgroup_position_in_grid.y);
threadgroup uint ex_tg[16];
threadgroup float sc_tg[16];
if (TOPK <= 16 && tid < uint(TOPK)) {
  ex_tg[tid] = uint(INDS[tok * TOPK + int(tid)]);
  sc_tg[tid] = float(SCORES[tok * TOPK + int(tid)]);
}
#if INLINE_ACT_ROT == 0
if constexpr (TOPK <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#endif
#if INLINE_ACT_ROT != 0
#define H4_ACT_SPACE threadgroup
threadgroup AT act_rot_tg[TOPK * 512] __attribute__((aligned(16)));
if (int(sgid) < TOPK) {
  const int pair_r = tok * TOPK + int(sgid);
  threadgroup AT* act_out = act_rot_tg + size_t(sgid) * 512u;
#if INLINE_ACT_ROT == 2
  const device AT* g_in = ACT_ROT + size_t(pair_r) * 1024u;
  const device AT* u_in = g_in + 512u;
#pragma clang loop unroll(full)
  for (int g_b = 0; g_b < 2; ++g_b) {
    const uint k0_r = uint(g_b) * 256u + lane * 8u;
    const vec<AT, 4> g0 = *(const device vec<AT, 4>*)(g_in + k0_r);
    const vec<AT, 4> g1 = *(const device vec<AT, 4>*)(g_in + k0_r + 4u);
    const vec<AT, 4> u0 = *(const device vec<AT, 4>*)(u_in + k0_r);
    const vec<AT, 4> u1 = *(const device vec<AT, 4>*)(u_in + k0_r + 4u);
    float rv[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float gv0 = float(g0[r]);
      const float gv1 = float(g1[r]);
      const float sw0 = (gv0 / (1.0f + metal::exp(-gv0))) * float(u0[r]);
      const float sw1 = (gv1 / (1.0f + metal::exp(-gv1))) * float(u1[r]);
      float s0, s1;
      TNX_SPLITMIX_SIGN(k0_r + uint(r), s0);
      TNX_SPLITMIX_SIGN(k0_r + 4u + uint(r), s1);
      rv[r] = sw0 * s0;
      rv[4 + r] = sw1 * s1;
    }
    TNX_FWHT256(rv, 0, lane);
    *(threadgroup vec<AT, 4>*)(act_out + k0_r) = vec<AT, 4>(AT(rv[0]), AT(rv[1]), AT(rv[2]), AT(rv[3]));
    *(threadgroup vec<AT, 4>*)(act_out + k0_r + 4u) = vec<AT, 4>(AT(rv[4]), AT(rv[5]), AT(rv[6]), AT(rv[7]));
  }
#else
  const device AT* act_in = ACT_ROT + size_t(pair_r) * 512u;
#pragma clang loop unroll(full)
  for (int g_b = 0; g_b < 2; ++g_b) {
    const uint k0_r = uint(g_b) * 256u + lane * 8u;
    const vec<AT, 4> a0 = *(const device vec<AT, 4>*)(act_in + k0_r);
    const vec<AT, 4> a1 = *(const device vec<AT, 4>*)(act_in + k0_r + 4u);
    float rv[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float s0, s1;
      TNX_SPLITMIX_SIGN(k0_r + uint(r), s0);
      TNX_SPLITMIX_SIGN(k0_r + 4u + uint(r), s1);
      rv[r] = float(a0[r]) * s0;
      rv[4 + r] = float(a1[r]) * s1;
    }
    TNX_FWHT256(rv, 0, lane);
    *(threadgroup vec<AT, 4>*)(act_out + k0_r) = vec<AT, 4>(AT(rv[0]), AT(rv[1]), AT(rv[2]), AT(rv[3]));
    *(threadgroup vec<AT, 4>*)(act_out + k0_r + 4u) = vec<AT, 4>(AT(rv[4]), AT(rv[5]), AT(rv[6]), AT(rv[7]));
  }
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#else
#define H4_ACT_SPACE device
#endif
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = INTER / 256;

#if HINT4_N_LUT == 256 && WITH_SHARED != 2
static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
if constexpr (ROWS_SG == 2) {
  const int n0 = int(threadgroup_position_in_grid.x) * 16 + int(sgid) * 2;
  if (n0 >= K_OUT) return;
  const int n1 = n0 + 1;

  float tok_acc0 = 0.0f;
  float tok_acc1 = 0.0f;
  for (int t = 0; t < TOPK; ++t) {
    const int pair = tok * TOPK + t;
    const uint ex = uint(INDS[pair]);
    const float w_score = float(SCORES[pair]);
    const size_t ms_off0 = (size_t(ex) * size_t(K_OUT) + size_t(n0)) * size_t(nb);
    const size_t ms_off1 = ms_off0 + size_t(nb);
    const device uchar* w_row0 = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n0)) * size_t(INTER / 2);
    const device uchar* w_row1 = w_row0 + size_t(INTER / 2);
    const device float* ws_row0 = WS_DN + ms_off0;
    const device float* ws_row1 = WS_DN + ms_off1;
    const size_t ms_off_u8_0 = (size_t(ex) * size_t(K_OUT) + size_t(n0)) * size_t(INTER / 16);
    const size_t ms_off_u8_1 = ms_off_u8_0 + size_t(INTER / 16);
#if INLINE_ACT_ROT != 0
    const threadgroup AT* x_ptr = act_rot_tg + size_t(t) * 512u;
#else
    const device AT* x_ptr = ACT_ROT + size_t(pair) * size_t(INTER);
#endif

    float expert_acc0 = 0.0f;
    float expert_acc1 = 0.0f;
    for (int g = int(half_sg); g < nb; g += 2) {
      const uint k0 = uint(g) * 256u + sub * 16u;
      const float4 x0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0));
      const float4 x1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 4u));
      const float4 x2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 8u));
      const float4 x3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 12u));

      const uint2 pw0 = *(const device uint2*)(w_row0 + (k0 >> 1));
      const uchar m_idx0 = ((const device uchar*)MS_DN)[ms_off_u8_0 + size_t(g) * 16u + sub];
      const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
      const uchar m_idx1 = ((const device uchar*)MS_DN)[ms_off_u8_1 + size_t(g) * 16u + sub];
      float4 w0, w1, w2, w3;
      M8_DECODE_F32_16(pw0, m_idx0, w0, w1, w2, w3);
      const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
      expert_acc0 = metal::fma(d0, ws_row0[g], expert_acc0);
      M8_DECODE_F32_16(pw1, m_idx1, w0, w1, w2, w3);
      const float d1 = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
      expert_acc1 = metal::fma(d1, ws_row1[g], expert_acc1);
    }
    tok_acc0 = metal::fma(expert_acc0, w_score, tok_acc0);
    tok_acc1 = metal::fma(expert_acc1, w_score, tok_acc1);
  }
  const float total0 = simd_sum(tok_acc0);
  const float total1 = simd_sum(tok_acc1);
  if (lane == 0u) {
#if WITH_SHARED == 1
    const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
    const size_t base_out = size_t(tok) * size_t(K_OUT) + size_t(n0);
    OUT[base_out] = T(metal::fma(float(SHARED[base_out]), sg, total0));
    OUT[base_out + 1u] = T(metal::fma(float(SHARED[base_out + 1u]), sg, total1));
#else
    const size_t base_out = size_t(tok) * size_t(K_OUT) + size_t(n0);
    OUT[base_out] = T(total0);
    OUT[base_out + 1u] = T(total1);
#endif
  }
  return;
}
#endif

const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= K_OUT) return;

#if WITH_SHARED == 2
float sh_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
{
  float sh_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const device int8_t* ws_dn_row = W_SDN + size_t(n) * size_t(INTER);
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0_s = uint(g) * 256u + sub * 16u;
    const uint4 wqs = *(const device uint4*)(ws_dn_row + k0_s);
    const char4 c0 = as_type<char4>(wqs.x), c1 = as_type<char4>(wqs.y), c2 = as_type<char4>(wqs.z), c3 = as_type<char4>(wqs.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const float ws_s = WS_SDN[size_t(g) * size_t(K_OUT) + size_t(n)];
    #pragma clang loop unroll(full)
    for (int b = 0; b < 4; ++b) {
      if (b < bm) {
        const int s_row = M_TOK * TOPK + tok0 + b;
        const device AT* sx_ptr = ACT_ROT + size_t(s_row) * size_t(INTER) + k0_s;
        const float4 x0 = float4(*(const device vec<AT, 4>*)(sx_ptr));
        const float4 x1 = float4(*(const device vec<AT, 4>*)(sx_ptr + 4u));
        const float4 x2 = float4(*(const device vec<AT, 4>*)(sx_ptr + 8u));
        const float4 x3 = float4(*(const device vec<AT, 4>*)(sx_ptr + 12u));
        const float dot_s = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
        sh_acc[b] = metal::fma(dot_s, ws_s, sh_acc[b]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int b = 0; b < 4; ++b) {
    if (b < bm) sh_tot[b] = simd_sum(sh_acc[b]);
  }
}
for (int b_tok = 0; b_tok < 4; ++b_tok) {
  if (b_tok >= bm) break;
  const int tok = tok0 + b_tok;
  const threadgroup uint* ex_tg = ex_tg_s + b_tok * TOPK;
  const threadgroup float* sc_tg = sc_tg_s + b_tok * TOPK;
#endif
float tok_acc = 0.0f;
#if HINT4_N_LUT == 256
if constexpr (INTER == 512 && (TOPK % 2) == 0 && TOPK > 0) {
  static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
  const uint k0 = half_sg * 256u + sub * 16u;

  uint ex_cur_a = (TOPK <= 16) ? ex_tg[0] : uint(INDS[tok * TOPK]);
  uint ex_cur_b = (TOPK <= 16) ? ex_tg[1] : uint(INDS[tok * TOPK + 1]);
  float w_score_cur_a = (TOPK <= 16) ? sc_tg[0] : float(SCORES[tok * TOPK]);
  float w_score_cur_b = (TOPK <= 16) ? sc_tg[1] : float(SCORES[tok * TOPK + 1]);
  const size_t ms_off_cur_a = (size_t(ex_cur_a) * size_t(K_OUT) + size_t(n)) * 2u;
  const size_t ms_off_cur_b = (size_t(ex_cur_b) * size_t(K_OUT) + size_t(n)) * 2u;
  const device uchar* w_row_cur_a = W_DN + (size_t(ex_cur_a) * size_t(K_OUT) + size_t(n)) * 256u;
  const device uchar* w_row_cur_b = W_DN + (size_t(ex_cur_b) * size_t(K_OUT) + size_t(n)) * 256u;
  const size_t ms_off_u8_cur_a = (size_t(ex_cur_a) * size_t(K_OUT) + size_t(n)) * 32u;
  const size_t ms_off_u8_cur_b = (size_t(ex_cur_b) * size_t(K_OUT) + size_t(n)) * 32u;

  uint2 pw_cur_a = *(const device uint2*)(w_row_cur_a + (k0 >> 1));
  uint2 pw_cur_b = *(const device uint2*)(w_row_cur_b + (k0 >> 1));
  uchar ma_cur = ((const device uchar*)MS_DN)[ms_off_u8_cur_a + size_t(half_sg) * 16u + sub];
  uchar mb_cur = ((const device uchar*)MS_DN)[ms_off_u8_cur_b + size_t(half_sg) * 16u + sub];
  float wsa_cur = WS_DN[ms_off_cur_a + half_sg];
  float wsb_cur = WS_DN[ms_off_cur_b + half_sg];

  for (int t = 0; t < TOPK; t += 2) {
    uint2 pw_nxt_a = uint2(0), pw_nxt_b = uint2(0);
    uchar ma_nxt = 0, mb_nxt = 0;
    float wsa_nxt = 0.0f, wsb_nxt = 0.0f;
    float w_score_nxt_a = 0.0f, w_score_nxt_b = 0.0f;
    if (t + 2 < TOPK) {
      const uint ex_nxt_a = (TOPK <= 16) ? ex_tg[t + 2] : uint(INDS[tok * TOPK + t + 2]);
      const uint ex_nxt_b = (TOPK <= 16) ? ex_tg[t + 3] : uint(INDS[tok * TOPK + t + 3]);
      w_score_nxt_a = (TOPK <= 16) ? sc_tg[t + 2] : float(SCORES[tok * TOPK + t + 2]);
      w_score_nxt_b = (TOPK <= 16) ? sc_tg[t + 3] : float(SCORES[tok * TOPK + t + 3]);
      const size_t ms_off_nxt_a = (size_t(ex_nxt_a) * size_t(K_OUT) + size_t(n)) * 2u;
      const size_t ms_off_nxt_b = (size_t(ex_nxt_b) * size_t(K_OUT) + size_t(n)) * 2u;
      const device uchar* w_row_nxt_a = W_DN + (size_t(ex_nxt_a) * size_t(K_OUT) + size_t(n)) * 256u;
      const device uchar* w_row_nxt_b = W_DN + (size_t(ex_nxt_b) * size_t(K_OUT) + size_t(n)) * 256u;
      const size_t ms_off_u8_nxt_a = (size_t(ex_nxt_a) * size_t(K_OUT) + size_t(n)) * 32u;
      const size_t ms_off_u8_nxt_b = (size_t(ex_nxt_b) * size_t(K_OUT) + size_t(n)) * 32u;
      pw_nxt_a = *(const device uint2*)(w_row_nxt_a + (k0 >> 1));
      pw_nxt_b = *(const device uint2*)(w_row_nxt_b + (k0 >> 1));
      ma_nxt = ((const device uchar*)MS_DN)[ms_off_u8_nxt_a + size_t(half_sg) * 16u + sub];
      mb_nxt = ((const device uchar*)MS_DN)[ms_off_u8_nxt_b + size_t(half_sg) * 16u + sub];
      wsa_nxt = WS_DN[ms_off_nxt_a + half_sg];
      wsb_nxt = WS_DN[ms_off_nxt_b + half_sg];
    }

    const int pair_a = tok * TOPK + t;
    const int pair_b = pair_a + 1;
#if INLINE_ACT_ROT != 0
    const threadgroup AT* xp_a = act_rot_tg + size_t(t) * 512u + k0;
    const threadgroup AT* xp_b = act_rot_tg + size_t(t + 1) * 512u + k0;
#else
    const device AT* xp_a = ACT_ROT + size_t(pair_a) * 512u + k0;
    const device AT* xp_b = ACT_ROT + size_t(pair_b) * 512u + k0;
#endif
    float4 w0, w1, w2, w3;
    M8_DECODE_F32_16(pw_cur_a, ma_cur, w0, w1, w2, w3);
    const float da =
        metal::dot(w0, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_a))) +
        metal::dot(w1, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_a + 4u))) +
        metal::dot(w2, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_a + 8u))) +
        metal::dot(w3, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_a + 12u)));
    tok_acc = metal::fma(da * wsa_cur, w_score_cur_a, tok_acc);
    M8_DECODE_F32_16(pw_cur_b, mb_cur, w0, w1, w2, w3);
    const float db =
        metal::dot(w0, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_b))) +
        metal::dot(w1, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_b + 4u))) +
        metal::dot(w2, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_b + 8u))) +
        metal::dot(w3, float4(*(const H4_ACT_SPACE vec<AT, 4>*)(xp_b + 12u)));
    tok_acc = metal::fma(db * wsb_cur, w_score_cur_b, tok_acc);

    pw_cur_a = pw_nxt_a;
    pw_cur_b = pw_nxt_b;
    ma_cur = ma_nxt;
    mb_cur = mb_nxt;
    wsa_cur = wsa_nxt;
    wsb_cur = wsb_nxt;
    w_score_cur_a = w_score_nxt_a;
    w_score_cur_b = w_score_nxt_b;
  }
} else
#endif
for (int t = 0; t < TOPK; ++t) {
  const int pair = tok * TOPK + t;
  const uint ex = uint(INDS[pair]);
  const float w_score = float(SCORES[pair]);
  const size_t ms_off = (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(nb);
  const device uchar* w_row = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER / 2);
  const device float* ws_row = WS_DN + ms_off;

  float expert_acc = 0.0f;
#if HINT4_N_LUT == 256
  static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
#if INLINE_ACT_ROT != 0
  const threadgroup AT* x_ptr = act_rot_tg + size_t(t) * 512u;
#else
  const device AT* x_ptr = ACT_ROT + size_t(pair) * size_t(INTER);
#endif
  const size_t ms_off_u8 = (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER / 16);
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0 = uint(g) * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    const uchar m_idx = ((const device uchar*)MS_DN)[ms_off_u8 + size_t(g) * 16u + sub];
    float4 w0, w1, w2, w3;
    M8_DECODE_F32_16(pw, m_idx, w0, w1, w2, w3);
    const float4 x0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 12u));
    const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
  }
#else
  const device AT* x_ptr = ACT_ROT + size_t(pair) * size_t(INTER);
  const int n_pairs256 = INTER / 512;
  int step = 0;
  for (; step + 1 < n_pairs256; step += 2) {
    const uint g_a = uint(step) * 2u + half_sg;
    const uint g_b = uint(step + 1) * 2u + half_sg;
    const uint k0_a = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint k0_b = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
    const uint2 pw_a = *(const device uint2*)(w_row + (k0_a >> 1));
    const uint2 pw_b = *(const device uint2*)(w_row + (k0_b >> 1));
    const float ws_a = ws_row[g_a];
    const float ws_b = ws_row[g_b];
    float4 wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong ma64 = ((const device ulong*)MS_DN)[ms_off + g_a];
      const ulong mb64 = ((const device ulong*)MS_DN)[ms_off + g_b];
      decode_hint4_g16_tg_f32_16(pw_a, ma64, sub, lut_tg, wa0, wa1, wa2, wa3);
      decode_hint4_g16_tg_f32_16(pw_b, mb64, sub, lut_tg, wb0, wb1, wb2, wb3);
    } else {
      const uint ma32 = ((const device uint*)MS_DN)[ms_off + g_a];
      const uint mb32 = ((const device uint*)MS_DN)[ms_off + g_b];
      decode_hint4_g32_tg_f32_16(pw_a, ma32, sub, lut_tg, wa0, wa1, wa2, wa3);
      decode_hint4_g32_tg_f32_16(pw_b, mb32, sub, lut_tg, wb0, wb1, wb2, wb3);
    }
    const float4 xa0 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_a));
    const float4 xa1 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_a + 4u));
    const float4 xa2 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_a + 8u));
    const float4 xa3 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_a + 12u));
    const float4 xb0 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_b));
    const float4 xb1 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_b + 4u));
    const float4 xb2 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_b + 8u));
    const float4 xb3 = float4(*(const device vec<AT, 4>*)(x_ptr + k0_b + 12u));
    const float dot_a = metal::dot(wa0, xa0) + metal::dot(wa1, xa1) + metal::dot(wa2, xa2) + metal::dot(wa3, xa3);
    const float dot_b = metal::dot(wb0, xb0) + metal::dot(wb1, xb1) + metal::dot(wb2, xb2) + metal::dot(wb3, xb3);
    expert_acc = metal::fma(dot_b, ws_b, metal::fma(dot_a, ws_a, expert_acc));
  }
  for (; step < n_pairs256; ++step) {
    const uint g = uint(step) * 2u + half_sg;
    const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    float4 w0, w1, w2, w3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS_DN)[ms_off + g];
      decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = ((const device uint*)MS_DN)[ms_off + g];
      decode_hint4_g32_tg_f32_16(pw, m32, sub, lut_tg, w0, w1, w2, w3);
    }
    const float4 x0 = float4(*(const device vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 12u));
    const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs256 * 2);
    const uint k0 = g * 256u + lane * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    float4 w0, w1, w2, w3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS_DN)[ms_off + g];
      decode_hint4_g16_tg_f32_16(pw, m64, lane, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = ((const device uint*)MS_DN)[ms_off + g];
      decode_hint4_g32_tg_f32_16(pw, m32, lane, lut_tg, w0, w1, w2, w3);
    }
    const float4 x0 = float4(*(const device vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 12u));
    const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
  }
#endif
  tok_acc = metal::fma(expert_acc, w_score, tok_acc);
}

const float total = simd_sum(tok_acc);
#if WITH_SHARED == 2
  if (lane == 0u) {
    const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
    OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(metal::fma(float(T(sh_tot[b_tok])), sg, total));
  }
}
#else
if (lane == 0u) {
#if WITH_SHARED != 0
  const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(metal::fma(float(SHARED[size_t(tok) * size_t(K_OUT) + size_t(n)]), sg, total));
#else
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(total);
#endif
}
#endif
#undef H4_ACT_SPACE

#elif HINT4_MOE_MODE == 4 || HINT4_MOE_MODE == 5

using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 128, NSG = 8, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT, OTP = BN + 4;
constexpr int AK = 128, NSL = K / AK;
static_assert(K >= FG && (K % FG) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

#if HINT4_MOE_MODE == 5
constexpr bool DIRECT_X = true;
constexpr bool PRELOAD_ALL_SC = (KG <= 8);
#else
constexpr bool DIRECT_X = (MAP == 0);
constexpr bool PRELOAD_ALL_SC = false;
#endif
constexpr int C_A = DIRECT_X ? 0 : (BM * AK);
constexpr int C_W = BN * AK;
constexpr int C_SC = PRELOAD_ALL_SC ? ((BM + BN) * KG * 4) : ((BM + BN) * 4);
constexpr int OT_BYTES = 32 * OTP * 4;
#if HINT4_MOE_MODE == 5
constexpr int EP_META = BM * 8;
constexpr int EP_BYTES = OT_BYTES + EP_META;
#else
constexpr int EP_BYTES = OT_BYTES;
#endif
constexpr int COMP_BYTES = C_A + C_W + C_SC;
constexpr int SMEM = COMP_BYTES > EP_BYTES ? COMP_BYTES : EP_BYTES;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT(tid);
#else
threadgroup int8_t lut_i8[256];
lut_i8[tid] = (GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
const uint tile = threadgroup_position_in_grid.y;
if (tile >= TCOUNT[0]) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
if (n0 >= N || tile_rows <= 0) return;

const int n_live = min(BN, N - n0);

float acc[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;
bool hover = false;

threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
threadgroup int8_t* wbuf = (threadgroup int8_t*)(smem + C_A);
threadgroup float* xs_t = (threadgroup float*)(wbuf + C_W);
threadgroup float* ws_t = xs_t + (PRELOAD_ALL_SC ? (BM * KG) : BM);

constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
using a_tg_tensor = tensor<threadgroup int8_t, extents<int, AK, BM>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, AK, BN>, tensor_inline>;
w_tensor sW(wbuf, extents<int, AK, BN>(), array<int, 2>({1, AK}));

const size_t xs_rows = size_t(XS_shape[1]);
const uint r_w = tid >> 1;
const uint h_w = tid & 1u;
const int r_w_live = min(int(r_w), n_live - 1);
const device uchar* wsrc = W + (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(K / 2) + h_w * 32u;
const size_t ms_row_off = (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(KG);
const size_t ms_u32_off = ((size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(K / 16)) >> 2;
threadgroup uint4* wdst = (threadgroup uint4*)(wbuf + r_w * uint(AK) + h_w * 64u);

if constexpr (DIRECT_X) {
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
      (device int8_t*)XQ + size_t(row_start) * size_t(K),
      dextents<int32_t, 2>(K, tile_rows),
      array<int32_t, 2>({1, K}));
  auto cT = op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK, BM>(0, 0)), w_tensor, int>();
  const ulong hm = tnx_held_mask<CAP>(cT, hover);
  const bool hfull = (hm == TNX_FULL_MASK(CAP));

  if constexpr (PRELOAD_ALL_SC) {
    for (uint i = tid; i < uint(BM * KG); i += NT) {
      const int g_i = int(i) / BM;
      const int xr_raw = int(i) % BM;
      const int xr = max(0, min(xr_raw, tile_rows - 1));
      xs_t[xr_raw * KG + g_i] = XS[size_t(g_i) * xs_rows + size_t(row_start + xr)];
    }
    for (uint i = tid; i < uint(BN * KG); i += NT) {
      const int col_local = int(i) / KG;
      const int g_i = int(i) % KG;
      ws_t[i] = (col_local < n_live)
          ? WS[(size_t(ex) * size_t(N) + size_t(n0 + col_local)) * size_t(KG) + size_t(g_i)]
          : 0.0f;
    }
  }

  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 1;
    const device uint4* wp = (const device uint4*)(wsrc + size_t(sl * 64));
    const uint4 pw0 = wp[0];
    const uint4 pw1 = wp[1];
    uint4 wr0, wr1, wr2, wr3;
#if HINT4_N_LUT == 256
    static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
    const uint m_four = ((const device uint*)MS)[ms_u32_off + size_t(sl) * 2u + size_t(h_w)];
    decode_hint4_g16_m8_tg_32(pw0, ushort(m_four & 0xFFFFu), lut_m8, wr0, wr1);
    decode_hint4_g16_m8_tg_32(pw1, ushort(m_four >> 16), lut_m8, wr2, wr3);
#else
    const uint sl_in_256 = uint(sl & 1);
    const uint chunk0 = (sl_in_256 << 2) | (h_w << 1);
    const uint chunk1 = chunk0 | 1u;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS)[ms_row_off + size_t(g)];
      decode_hint4_g16_tg_32_from_u64(pw0, m64, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g16_tg_32_from_u64(pw1, m64, chunk1, lut_i8, wr2, wr3);
    } else {
      const uint m32 = ((const device uint*)MS)[ms_row_off + size_t(g)];
      decode_hint4_g32_tg_32_from_u32(pw0, m32, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g32_tg_32_from_u32(pw1, m32, chunk1, lut_i8, wr2, wr3);
    }
#endif
    wdst[0] = wr0;
    wdst[1] = wr1;
    wdst[2] = wr2;
    wdst[3] = wr3;

    if constexpr (!PRELOAD_ALL_SC) {
      if ((sl & 1) == 0) {
        if (tid < uint(BM)) {
          const int xr = max(0, min(int(tid), tile_rows - 1));
          xs_t[tid] = XS[size_t(g) * xs_rows + size_t(row_start + xr)];
        }
        if (tid < uint(BN)) {
          ws_t[tid] = (int(tid) < n_live)
              ? WS[(size_t(ex) * size_t(N) + size_t(n0 + int(tid))) * size_t(KG) + size_t(g)]
              : 0.0f;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sA = tX.template slice<AK, BM>(sl * AK, 0);
    if ((sl & 1) == 0) {
      op_m.run(sA, sW, cT);
    } else {
      op_a.run(sA, sW, cT);
      if constexpr (PRELOAD_ALL_SC) {
        if (hfull) {
#pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1]) * KG + g] * ws_t[int(ids[0]) * KG + g], acc[i]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN_V(hm, CAP, i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1]) * KG + g] * ws_t[int(ids[0]) * KG + g], acc[i]);
          }
        }
      } else {
        if (hfull) {
#pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc[i]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN_V(hm, CAP, i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc[i]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#if HINT4_MOE_MODE == 4
  if (hover) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) acc[i] = TNX_NAN;
  }
  threadgroup float* ot = (threadgroup float*)smem;
  for (int h = 0; h < BM / 32; ++h) {
    if (32 * h >= tile_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - 32 * h;
        if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - 32 * h;
        if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int lr = int(tid) / 8;
    const int c0 = 16 * (int(tid) % 8);
    const int row = 32 * h + lr;
    if (tid < 256u && row < tile_rows) {
      device T* dst = Y + size_t(row_start + row) * size_t(N) + n0 + c0;
#pragma clang loop unroll(full)
      for (short q = 0; q < 4; ++q) {
        if (c0 + 4 * q + 4 <= n_live) {
          vec<T, 4> out_v;
#pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) out_v[c] = T(ot[lr * OTP + c0 + 4 * q + c]);
          *(device vec<T, 4>*)(dst + 4 * q) = out_v;
        } else {
          for (short c = 0; c < 4; ++c) {
            if (c0 + 4 * q + c < n_live) dst[4 * q + c] = T(ot[lr * OTP + c0 + 4 * q + c]);
          }
        }
      }
    }
  }
#else // HINT4_MOE_MODE == 5
  threadgroup float* ot = (threadgroup float*)smem;
  threadgroup int* tok_t = (threadgroup int*)(smem + OT_BYTES);
  threadgroup float* wt_t = (threadgroup float*)(smem + OT_BYTES + BM * 4);
  if (int(tid) < tile_rows) {
    const int orig_pair = int(ORDER[row_start + int(tid)]);
    tok_t[tid] = orig_pair / TOPK;
    wt_t[tid] = float(SCORES[orig_pair]);
  }

  const int m_rows = int(ORDER_shape[0]) / TOPK;
  for (int h = 0; h < BM / 32; ++h) {
    if (32 * h >= tile_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - 32 * h;
        if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - 32 * h;
        if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_base = int(sgid) * 4;
    for (int r_sub = 0; r_sub < 4; ++r_sub) {
      const int lr = row_base + r_sub;
      const int row = 32 * h + lr;
      if (row >= tile_rows) break;
      const int tok = tok_t[row];
      const float w_row = wt_t[row];
      if (tok >= 0 && tok < m_rows) {
        const size_t y_base = size_t(tok) * size_t(N) + size_t(n0);
#pragma clang loop unroll(full)
        for (int chunk = 0; chunk < 4; ++chunk) {
          const int col_local = chunk * 32 + int(lane);
          if (col_local < n_live) {
#if defined(HINT4_DET_I32_MODE) && HINT4_DET_I32_MODE == 2
            if (!hover) {
              const size_t y_idx = y_base + size_t(col_local);
              const float fv = ot[lr * OTP + col_local] * w_row;
              if (metal::abs(fv) < 32.0f) {
                atomic_fetch_add_explicit(&Y[y_idx], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
              } else {
                const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
                const int hi = int(metal::trunc(fc * 0.03125f));
                const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
                atomic_fetch_add_explicit(&Y[y_idx], lo, memory_order_relaxed);
                atomic_fetch_add_explicit(&Y_HI[y_idx], hi, memory_order_relaxed);
                atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);
              }
            }
#else
            const float val = hover ? TNX_NAN : (ot[lr * OTP + col_local] * w_row);
            atomic_fetch_add_explicit(&Y[y_base + size_t(col_local)], val, memory_order_relaxed);
#endif
          }
        }
      }
    }
  }
#endif
} else {
#if HINT4_MOE_MODE == 4
  a_tg_tensor sA(abuf, extents<int, AK, BM>(), array<int, 2>({1, AK}));
  auto cT = op_m.template get_destination_cooperative_tensor<a_tg_tensor, w_tensor, int>();
  const ulong hm = tnx_held_mask<CAP>(cT, hover);
  const bool hfull = (hm == TNX_FULL_MASK(CAP));

  const int ar = max(0, min(int(tid) / 4, tile_rows - 1));
  const size_t a_row = size_t(RMAP[row_start + ar]);
  const device uint4* asrc = (const device uint4*)(XQ + a_row * size_t(K) + (tid % 4u) * 32u);
  threadgroup uint4* adst = (threadgroup uint4*)(abuf + (tid / 4u) * AK + (tid % 4u) * 32u);

  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 1;
    adst[0] = asrc[(sl * AK) / 16];
    adst[1] = asrc[(sl * AK) / 16 + 1];

    const device uint4* wp = (const device uint4*)(wsrc + size_t(sl * 64));
    const uint4 pw0 = wp[0];
    const uint4 pw1 = wp[1];
    uint4 wr0, wr1, wr2, wr3;
#if HINT4_N_LUT == 256
    static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
    const uint m_four = ((const device uint*)MS)[ms_u32_off + size_t(sl) * 2u + size_t(h_w)];
    decode_hint4_g16_m8_tg_32(pw0, ushort(m_four & 0xFFFFu), lut_m8, wr0, wr1);
    decode_hint4_g16_m8_tg_32(pw1, ushort(m_four >> 16), lut_m8, wr2, wr3);
#else
    const uint sl_in_256 = uint(sl & 1);
    const uint chunk0 = (sl_in_256 << 2) | (h_w << 1);
    const uint chunk1 = chunk0 | 1u;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS)[ms_row_off + size_t(g)];
      decode_hint4_g16_tg_32_from_u64(pw0, m64, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g16_tg_32_from_u64(pw1, m64, chunk1, lut_i8, wr2, wr3);
    } else {
      const uint m32 = ((const device uint*)MS)[ms_row_off + size_t(g)];
      decode_hint4_g32_tg_32_from_u32(pw0, m32, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g32_tg_32_from_u32(pw1, m32, chunk1, lut_i8, wr2, wr3);
    }
#endif
    wdst[0] = wr0;
    wdst[1] = wr1;
    wdst[2] = wr2;
    wdst[3] = wr3;

    if ((sl & 1) == 0) {
      if (tid < uint(BM)) {
        const int xr = max(0, min(int(tid), tile_rows - 1));
        xs_t[tid] = XS[size_t(g) * xs_rows + size_t(RMAP[row_start + xr])];
      }
      if (tid < uint(BN)) {
        ws_t[tid] = (int(tid) < n_live)
            ? WS[(size_t(ex) * size_t(N) + size_t(n0 + int(tid))) * size_t(KG) + size_t(g)]
            : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sl & 1) == 0) {
      op_m.run(sA, sW, cT);
    } else {
      op_a.run(sA, sW, cT);
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (hover) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) acc[i] = TNX_NAN;
  }
  threadgroup float* ot = (threadgroup float*)smem;
  for (int h = 0; h < BM / 32; ++h) {
    if (32 * h >= tile_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - 32 * h;
        if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - 32 * h;
        if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int lr = int(tid) / 8;
    const int c0 = 16 * (int(tid) % 8);
    const int row = 32 * h + lr;
    if (tid < 256u && row < tile_rows) {
      device T* dst = Y + size_t(row_start + row) * size_t(N) + n0 + c0;
#pragma clang loop unroll(full)
      for (short q = 0; q < 4; ++q) {
        if (c0 + 4 * q + 4 <= n_live) {
          vec<T, 4> out_v;
#pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) out_v[c] = T(ot[lr * OTP + c0 + 4 * q + c]);
          *(device vec<T, 4>*)(dst + 4 * q) = out_v;
        } else {
          for (short c = 0; c < 4; ++c) {
            if (c0 + 4 * q + c < n_live) dst[4 * q + c] = T(ot[lr * OTP + c0 + 4 * q + c]);
          }
        }
      }
    }
  }
#endif
}

#elif HINT4_MOE_MODE == 6

using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 128, NSG = 8, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int AK = 128, NSL = K / AK;
constexpr float FLOOR_S = 1e-20f;
static_assert(K >= FG && (K % FG) == 0 && INTER >= FG && (INTER % FG) == 0, "invalid Stage-1 shapes");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

constexpr int C_A = BM * AK;                  // 8,192 B int8 A tile
constexpr int C_W = BN * AK;                  // 16,384 B int8 unpacked W tile
constexpr int C_SC = (BM + BN) * 4;           // 768 B xs, ws scales
constexpr int COMP_BYTES = C_A + C_W + C_SC;  // 25,344 B
constexpr int OT_BYTES = 8 * 256 * 4;         // 8,192 B epilogue staging (unioned over smem)
constexpr int SMEM = COMP_BYTES > OT_BYTES ? COMP_BYTES : OT_BYTES;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT(tid);
#endif
const uint tile = threadgroup_position_in_grid.y;
if (tile >= TCOUNT[0]) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int g_inter = int(threadgroup_position_in_grid.x);
const int n_base = g_inter * 256;
if (n_base >= INTER || tile_rows <= 0) return;

threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
threadgroup int8_t* wbuf = abuf + C_A;
threadgroup float* xs_t = (threadgroup float*)(wbuf + C_W);
threadgroup float* ws_t = xs_t + BM;

constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
using a_tensor = tensor<threadgroup int8_t, extents<int, AK, BM>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, AK, BN>, tensor_inline>;
a_tensor sA(abuf, extents<int, AK, BM>(), array<int, 2>({1, AK}));
w_tensor sW(wbuf, extents<int, AK, BN>(), array<int, 2>({1, AK}));

auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

const size_t xs_rows = size_t(XS_shape[1]);
const int ar = max(0, min(int(tid) / 4, tile_rows - 1));
const size_t a_row = (MAP != 0) ? size_t(RMAP[row_start + ar]) : size_t(row_start + ar);
const device uint4* asrc = (const device uint4*)(XQ + a_row * size_t(K) + (tid % 4u) * 32u);
threadgroup uint4* adst = (threadgroup uint4*)(abuf + (tid / 4u) * AK + (tid % 4u) * 32u);

const uint r_w = tid >> 1;
const uint h_w = tid & 1u;
threadgroup uint4* wdst = (threadgroup uint4*)(wbuf + r_w * uint(AK) + h_w * 64u);

float sw0[CAP];
float acc_g[CAP];
float acc_u[CAP];

#pragma clang loop unroll(full)
for (int half_idx = 0; half_idx < 2; ++half_idx) {
  const int n_gate = n_base + half_idx * BN;
  const int n_up = INTER + n_gate;
  const device uchar* wsrc_g = W_GU + (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(r_w))) * size_t(K / 2) + h_w * 32u;
  const device uchar* wsrc_u = wsrc_g + size_t(INTER) * size_t(K / 2);
  const size_t ms_g_off = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(r_w))) * size_t(KG);
  const size_t ms_u_off = ms_g_off + size_t(INTER) * size_t(KG);
  const size_t ms_g_u32_off = ((size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(r_w))) * size_t(K / 16)) >> 2;
  const size_t ms_u_u32_off = ms_g_u32_off + ((size_t(INTER) * size_t(K / 16)) >> 2);

#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }

  // Pass 1: Gate
  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 1;
    adst[0] = asrc[(sl * AK) / 16];
    adst[1] = asrc[(sl * AK) / 16 + 1];

    const device uint4* wp = (const device uint4*)(wsrc_g + size_t(sl * 64));
    const uint4 pw0 = wp[0];
    const uint4 pw1 = wp[1];
    uint4 wr0, wr1, wr2, wr3;
#if HINT4_N_LUT == 256
    static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
    const uint m_four = ((const device uint*)MS_GU)[ms_g_u32_off + size_t(sl) * 2u + size_t(h_w)];
    decode_hint4_g16_m8_tg_32(pw0, ushort(m_four & 0xFFFFu), lut_m8, wr0, wr1);
    decode_hint4_g16_m8_tg_32(pw1, ushort(m_four >> 16), lut_m8, wr2, wr3);
#else
    const uint sl_in_256 = uint(sl & 1);
    const uint chunk0 = (sl_in_256 << 2) | (h_w << 1);
    const uint chunk1 = chunk0 | 1u;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS_GU)[ms_g_off + size_t(g)];
      decode_hint4_g16_32_from_u64(pw0, m64, chunk0, wr0, wr1);
      decode_hint4_g16_32_from_u64(pw1, m64, chunk1, wr2, wr3);
    } else {
      const uint m32 = ((const device uint*)MS_GU)[ms_g_off + size_t(g)];
      decode_hint4_g32_32_from_u32(pw0, m32, chunk0, wr0, wr1);
      decode_hint4_g32_32_from_u32(pw1, m32, chunk1, wr2, wr3);
    }
#endif
    wdst[0] = wr0;
    wdst[1] = wr1;
    wdst[2] = wr2;
    wdst[3] = wr3;

    if ((sl & 1) == 0) {
      if (tid < uint(BM)) {
        const int xr = max(0, min(int(tid), tile_rows - 1));
        const size_t x_row = (MAP != 0) ? size_t(RMAP[row_start + xr]) : size_t(row_start + xr);
        xs_t[tid] = XS[size_t(g) * xs_rows + x_row];
      }
      if (tid < uint(BN)) {
        ws_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(tid))) * size_t(KG) + size_t(g)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sl & 1) == 0) {
      op_m.run(sA, sW, cT);
    } else {
      op_a.run(sA, sW, cT);
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_g[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_g[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Pass 2: Up
  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 1;
    adst[0] = asrc[(sl * AK) / 16];
    adst[1] = asrc[(sl * AK) / 16 + 1];

    const device uint4* wp = (const device uint4*)(wsrc_u + size_t(sl * 64));
    const uint4 pw0 = wp[0];
    const uint4 pw1 = wp[1];
    uint4 wr0, wr1, wr2, wr3;
#if HINT4_N_LUT == 256
    const uint m_four = ((const device uint*)MS_GU)[ms_u_u32_off + size_t(sl) * 2u + size_t(h_w)];
    decode_hint4_g16_m8_tg_32(pw0, ushort(m_four & 0xFFFFu), lut_m8, wr0, wr1);
    decode_hint4_g16_m8_tg_32(pw1, ushort(m_four >> 16), lut_m8, wr2, wr3);
#else
    const uint sl_in_256 = uint(sl & 1);
    const uint chunk0 = (sl_in_256 << 2) | (h_w << 1);
    const uint chunk1 = chunk0 | 1u;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS_GU)[ms_u_off + size_t(g)];
      decode_hint4_g16_32_from_u64(pw0, m64, chunk0, wr0, wr1);
      decode_hint4_g16_32_from_u64(pw1, m64, chunk1, wr2, wr3);
    } else {
      const uint m32 = ((const device uint*)MS_GU)[ms_u_off + size_t(g)];
      decode_hint4_g32_32_from_u32(pw0, m32, chunk0, wr0, wr1);
      decode_hint4_g32_32_from_u32(pw1, m32, chunk1, wr2, wr3);
    }
#endif
    wdst[0] = wr0;
    wdst[1] = wr1;
    wdst[2] = wr2;
    wdst[3] = wr3;

    if ((sl & 1) == 0) {
      if (tid < uint(BM)) {
        const int xr = max(0, min(int(tid), tile_rows - 1));
        const size_t x_row = (MAP != 0) ? size_t(RMAP[row_start + xr]) : size_t(row_start + xr);
        xs_t[tid] = XS[size_t(g) * xs_rows + x_row];
      }
      if (tid < uint(BN)) {
        ws_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_up + int(tid))) * size_t(KG) + size_t(g)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sl & 1) == 0) {
      op_m.run(sA, sW, cT);
    } else {
      op_a.run(sA, sW, cT);
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_u[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_u[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (half_idx == 0) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const float g_val = acc_g[i];
      sw0[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
    }
  } else {
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const float g_val = acc_g[i];
      acc_g[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
    }
  }
}

threadgroup float* ot = (threadgroup float*)smem;
const size_t total_pairs = (MAP != 0) ? size_t(RMAP_shape[0]) : size_t(XQ_shape[0]);
for (int h = 0; h < BM / 8; ++h) {
  if (8 * h >= tile_rows) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hfull) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - 8 * h;
      if (r >= 0 && r < 8) {
        ot[r * 256 + int(ids[0])] = sw0[i];
        ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - 8 * h;
      if (r >= 0 && r < 8) {
        ot[r * 256 + int(ids[0])] = sw0[i];
        ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row = 8 * h + int(sgid);
  if (row < tile_rows) {
    const int k0 = n_base + int(lane) * 8;
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      float sgn;
      TNX_SPLITMIX_SIGN(k0 + r, sgn);
      v[r] = ot[int(sgid) * 256 + int(lane) * 8 + r] * sgn;
    }
    TNX_FWHT256(v, 0, lane);

    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
    const float a = simd_max(t);
    const float sv = hover ? TNX_NAN : max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);

    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    const int out_row = row_start + row;
    *(device uint2*)(ACT_Q + size_t(out_row) * size_t(INTER) + size_t(k0)) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) {
      ACT_S[size_t(g_inter) * total_pairs + size_t(out_row)] = sv;
    }
  }
}

#elif HINT4_MOE_MODE == 7

// Expert-grouped small-M HINT4L GEMV: Grid (((N + 7) / 8) * 256, MAX_U, 1), TG (256, 1, 1).
// Stages lut_tg[256] once and decodes 4-bit weights ONCE per up to 4 routed pairs targeting ACTIVE_EXP[u].
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT(tid);
#else
threadgroup float lut_tg[256];
lut_tg[tid] = float((GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid]);
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

const uint u = threadgroup_position_in_grid.y;
if (u >= NUM_ACTIVE[0]) return;

const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint ex = ACTIVE_EXP[u];
const uint p_lo = EXP_OFF[u];
const uint p_hi = EXP_OFF[u + 1u];

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;
const int n_pairs = K / 512;

const device uchar* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 2);
const size_t ms_off = (size_t(ex) * size_t(N) + size_t(n)) * size_t(nb);
#if HINT4_N_LUT == 256
const size_t ms_off_u8 = (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 16);
#endif
const device float* ws_row = WS + ms_off;

for (uint p0 = p_lo; p0 < p_hi; p0 += 4u) {
  const uint chunk = metal::min(4u, p_hi - p0);
  const uint id0 = SORTED_PAIR[p0];
  const uint id1 = (chunk > 1u) ? SORTED_PAIR[p0 + 1u] : id0;
  const uint id2 = (chunk > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
  const uint id3 = (chunk > 3u) ? SORTED_PAIR[p0 + 3u] : id0;

  const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
  const uint r1 = (IS_STAGE1 != 0) ? (id1 / uint(K_TOP)) : id1;
  const uint r2 = (IS_STAGE1 != 0) ? (id2 / uint(K_TOP)) : id2;
  const uint r3 = (IS_STAGE1 != 0) ? (id3 / uint(K_TOP)) : id3;

  const device XT* xp0 = X_ROT + size_t(r0) * size_t(K);
  const device XT* xp1 = X_ROT + size_t(r1) * size_t(K);
  const device XT* xp2 = X_ROT + size_t(r2) * size_t(K);
  const device XT* xp3 = X_ROT + size_t(r3) * size_t(K);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

#if HINT4_N_LUT == 256
  static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
  if (n_pairs > 0) {
    const uint k_init = half_sg * 256u + sub * 16u;
    uint2 pw_cur = *(const device uint2*)(w_row + (k_init >> 1));
    float ws_cur = ws_row[half_sg];
    uchar m_cur = ((const device uchar*)MS)[ms_off_u8 + size_t(half_sg) * 16u + sub];
    for (int step = 0; step < n_pairs; ++step) {
      uint2 pw_nxt = uint2(0);
      float ws_nxt = 0.0f;
      uchar m_nxt = 0u;
      if (step + 1 < n_pairs) {
        const uint g_nxt = uint(step + 1) * 2u + half_sg;
        const uint k_nxt = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
        pw_nxt = *(const device uint2*)(w_row + (k_nxt >> 1));
        ws_nxt = ws_row[g_nxt];
        m_nxt = ((const device uchar*)MS)[ms_off_u8 + size_t(g_nxt) * 16u + sub];
      }
      const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
      float4 w0, w1, w2, w3;
      M8_DECODE_F32_16(pw_cur, m_cur, w0, w1, w2, w3);
      const float d0 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp0 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 12u)));
      acc0 = metal::fma(d0, ws_cur, acc0);
      if (chunk == 4u) {
        const float d1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
        const float d2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
        const float d3 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp3 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 12u)));
        acc1 = metal::fma(d1, ws_cur, acc1);
        acc2 = metal::fma(d2, ws_cur, acc2);
        acc3 = metal::fma(d3, ws_cur, acc3);
      } else {
        if (chunk > 1u) {
          const float d1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                           metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                           metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                           metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
          acc1 = metal::fma(d1, ws_cur, acc1);
        }
        if (chunk > 2u) {
          const float d2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                           metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                           metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                           metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
          acc2 = metal::fma(d2, ws_cur, acc2);
        }
      }
      pw_cur = pw_nxt;
      ws_cur = ws_nxt;
      m_cur = m_nxt;
    }
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs * 2);
    const uint k0 = g * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    const float wsv = ws_row[g];
    const uchar m_idx = ((const device uchar*)MS)[ms_off_u8 + size_t(g) * 16u + sub];
    float4 w0, w1, w2, w3;
    M8_DECODE_F32_16(pw, m_idx, w0, w1, w2, w3);
    const float d0 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp0 + k0))) +
                     metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 4u))) +
                     metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 8u))) +
                     metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 12u)));
    acc0 = metal::fma(d0, wsv, acc0);
    if (chunk > 1u) {
      const float d1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
      acc1 = metal::fma(d1, wsv, acc1);
    }
    if (chunk > 2u) {
      const float d2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
      acc2 = metal::fma(d2, wsv, acc2);
    }
    if (chunk > 3u) {
      const float d3 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp3 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 12u)));
      acc3 = metal::fma(d3, wsv, acc3);
    }
  }
#else
  for (int step = 0; step < n_pairs; ++step) {
    const uint g = uint(step) * 2u + half_sg;
    const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    const float wsv = ws_row[g];
    float4 w0, w1, w2, w3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS)[ms_off + g];
      decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = ((const device uint*)MS)[ms_off + g];
      decode_hint4_g32_tg_f32_16(pw, m32, sub, lut_tg, w0, w1, w2, w3);
    }

    const float d0 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp0 + k0))) +
                     metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 4u))) +
                     metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 8u))) +
                     metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 12u)));
    acc0 = metal::fma(d0, wsv, acc0);
    if (chunk == 4u) {
      const float d1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
      const float d2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
      const float d3 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp3 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 12u)));
      acc1 = metal::fma(d1, wsv, acc1);
      acc2 = metal::fma(d2, wsv, acc2);
      acc3 = metal::fma(d3, wsv, acc3);
    } else {
      if (chunk > 1u) {
        const float d1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
        acc1 = metal::fma(d1, wsv, acc1);
      }
      if (chunk > 2u) {
        const float d2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
        acc2 = metal::fma(d2, wsv, acc2);
      }
    }
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs * 2);
    const uint k0 = g * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    const float wsv = ws_row[g];
    float4 w0, w1, w2, w3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS)[ms_off + g];
      decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = ((const device uint*)MS)[ms_off + g];
      decode_hint4_g32_tg_f32_16(pw, m32, sub, lut_tg, w0, w1, w2, w3);
    }
    const float d0 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp0 + k0))) +
                     metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 4u))) +
                     metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 8u))) +
                     metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 12u)));
    acc0 = metal::fma(d0, wsv, acc0);
    if (chunk > 1u) {
      const float d1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
      acc1 = metal::fma(d1, wsv, acc1);
    }
    if (chunk > 2u) {
      const float d2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
      acc2 = metal::fma(d2, wsv, acc2);
    }
    if (chunk > 3u) {
      const float d3 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp3 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 12u)));
      acc3 = metal::fma(d3, wsv, acc3);
    }
  }
#endif

  const float s0 = simd_sum(acc0);
  const float s1 = (chunk > 1u) ? simd_sum(acc1) : 0.0f;
  const float s2 = (chunk > 2u) ? simd_sum(acc2) : 0.0f;
  const float s3 = (chunk > 3u) ? simd_sum(acc3) : 0.0f;
  if (lane == 0u) {
    if (APPLY_SCORE != 0) {
      Y[size_t(id0) * size_t(N) + size_t(n)] = T(s0 * float(SCORES[id0]));
      if (chunk > 1u) Y[size_t(id1) * size_t(N) + size_t(n)] = T(s1 * float(SCORES[id1]));
      if (chunk > 2u) Y[size_t(id2) * size_t(N) + size_t(n)] = T(s2 * float(SCORES[id2]));
      if (chunk > 3u) Y[size_t(id3) * size_t(N) + size_t(n)] = T(s3 * float(SCORES[id3]));
    } else {
      Y[size_t(id0) * size_t(N) + size_t(n)] = T(s0);
      if (chunk > 1u) Y[size_t(id1) * size_t(N) + size_t(n)] = T(s1);
      if (chunk > 2u) Y[size_t(id2) * size_t(N) + size_t(n)] = T(s2);
      if (chunk > 3u) Y[size_t(id3) * size_t(N) + size_t(n)] = T(s3);
    }
  }
}

#elif HINT4_MOE_MODE == 8

// W8A8 HINT4L decode gather-GEMV (int8 x int8 -> int32 per 256-block):
// XQ [M, K] int8, XS [M, K/256] f32, W [E, N, K/2] uint8, MS [E, N, K/256] u64/u32, WS [E, N, K/256] f32, INDS [total_pairs] -> Y [total_pairs, N].
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT(tid);
#else
threadgroup int8_t lut_i8[256];
lut_i8[tid] = (GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint pair = threadgroup_position_in_grid.y;
#if WITH_SHARED_S1 != 0
if (pair >= uint(TOTAL_PAIRS)) {
  const uint tok = pair - uint(TOTAL_PAIRS);
  const device int8_t* w_srow = W_SGU + size_t(n) * size_t(K);
  const device XT* x_ptr = X_ROT + size_t(tok) * size_t(K);
  float s_acc = 0.0f;
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0 = uint(g) * 256u + sub * 16u;
    const uint4 wq = *(const device uint4*)(w_srow + k0);
    const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y), c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));
    const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    s_acc = metal::fma(dot_val, WS_SGU[size_t(g) * size_t(N) + size_t(n)], s_acc);
  }
  const float s_tot = simd_sum(s_acc);
  if (lane == 0u) {
    Y[size_t(pair) * size_t(N) + size_t(n)] = T(s_tot);
  }
  return;
}
#endif
const uint ex = uint(INDS[pair]);
const uint x_row = (IS_STAGE1 != 0) ? (pair / uint(K_TOP)) : pair;

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;

const device uchar* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 2);
const size_t ms_off = (size_t(ex) * size_t(N) + size_t(n)) * size_t(nb);
const device int8_t* x_ptr = XQ + size_t(x_row) * size_t(K);
const size_t xs_base = size_t(x_row) * size_t(nb);

float acc = 0.0f;
#if HINT4_N_LUT == 256
const size_t ms_off_u8 = (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 16);
const int n_pairs256 = K / 512;
int step = 0;
for (; step + 1 < n_pairs256; step += 2) {
  const uint g_a = uint(step) * 2u + half_sg;
  const uint g_b = uint(step + 1) * 2u + half_sg;
  const uint k0_a = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint k0_b = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
  const uint2 pw_a = *(const device uint2*)(w_row + (k0_a >> 1));
  const uint2 pw_b = *(const device uint2*)(w_row + (k0_b >> 1));
  const uchar ma = ((const device uchar*)MS)[ms_off_u8 + size_t(g_a) * 16u + sub];
  const uchar mb = ((const device uchar*)MS)[ms_off_u8 + size_t(g_b) * 16u + sub];
  const uint4 xqa = *(const device uint4*)(x_ptr + k0_a);
  const uint4 xqb = *(const device uint4*)(x_ptr + k0_b);
  const float sa = (sub == 0u) ? (XS[xs_base + g_a] * WS[ms_off + g_a]) : 0.0f;
  const float sb = (sub == 0u) ? (XS[xs_base + g_b] * WS[ms_off + g_b]) : 0.0f;
  char4 wca0, wca1, wca2, wca3, wcb0, wcb1, wcb2, wcb3;
  M8_DECODE_I8_16(pw_a, ma, wca0, wca1, wca2, wca3);
  M8_DECODE_I8_16(pw_b, mb, wcb0, wcb1, wcb2, wcb3);
  const char4 xca0 = as_type<char4>(xqa.x), xca1 = as_type<char4>(xqa.y), xca2 = as_type<char4>(xqa.z), xca3 = as_type<char4>(xqa.w);
  const char4 xcb0 = as_type<char4>(xqb.x), xcb1 = as_type<char4>(xqb.y), xcb2 = as_type<char4>(xqb.z), xcb3 = as_type<char4>(xqb.w);
  int32_t da =
      int32_t(wca0.x) * int32_t(xca0.x) + int32_t(wca0.y) * int32_t(xca0.y) + int32_t(wca0.z) * int32_t(xca0.z) + int32_t(wca0.w) * int32_t(xca0.w) +
      int32_t(wca1.x) * int32_t(xca1.x) + int32_t(wca1.y) * int32_t(xca1.y) + int32_t(wca1.z) * int32_t(xca1.z) + int32_t(wca1.w) * int32_t(xca1.w) +
      int32_t(wca2.x) * int32_t(xca2.x) + int32_t(wca2.y) * int32_t(xca2.y) + int32_t(wca2.z) * int32_t(xca2.z) + int32_t(wca2.w) * int32_t(xca2.w) +
      int32_t(wca3.x) * int32_t(xca3.x) + int32_t(wca3.y) * int32_t(xca3.y) + int32_t(wca3.z) * int32_t(xca3.z) + int32_t(wca3.w) * int32_t(xca3.w);
  int32_t db =
      int32_t(wcb0.x) * int32_t(xcb0.x) + int32_t(wcb0.y) * int32_t(xcb0.y) + int32_t(wcb0.z) * int32_t(xcb0.z) + int32_t(wcb0.w) * int32_t(xcb0.w) +
      int32_t(wcb1.x) * int32_t(xcb1.x) + int32_t(wcb1.y) * int32_t(xcb1.y) + int32_t(wcb1.z) * int32_t(xcb1.z) + int32_t(wcb1.w) * int32_t(xcb1.w) +
      int32_t(wcb2.x) * int32_t(xcb2.x) + int32_t(wcb2.y) * int32_t(xcb2.y) + int32_t(wcb2.z) * int32_t(xcb2.z) + int32_t(wcb2.w) * int32_t(xcb2.w) +
      int32_t(wcb3.x) * int32_t(xcb3.x) + int32_t(wcb3.y) * int32_t(xcb3.y) + int32_t(wcb3.z) * int32_t(xcb3.z) + int32_t(wcb3.w) * int32_t(xcb3.w);
  da += simd_shuffle_xor(da, ushort(1));
  da += simd_shuffle_xor(da, ushort(2));
  da += simd_shuffle_xor(da, ushort(4));
  da += simd_shuffle_xor(da, ushort(8));
  db += simd_shuffle_xor(db, ushort(1));
  db += simd_shuffle_xor(db, ushort(2));
  db += simd_shuffle_xor(db, ushort(4));
  db += simd_shuffle_xor(db, ushort(8));
  if (sub == 0u) {
    acc = metal::fma(float(db), sb, metal::fma(float(da), sa, acc));
  }
}
for (; step < n_pairs256; ++step) {
  const uint g = uint(step) * 2u + half_sg;
  const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  const uchar m_idx = ((const device uchar*)MS)[ms_off_u8 + size_t(g) * 16u + sub];
  char4 wc0, wc1, wc2, wc3;
  M8_DECODE_I8_16(pw, m_idx, wc0, wc1, wc2, wc3);
  const uint4 xq = *(const device uint4*)(x_ptr + k0);
  const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
  int32_t d =
      int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
      int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
      int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
      int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
  d += simd_shuffle_xor(d, ushort(1));
  d += simd_shuffle_xor(d, ushort(2));
  d += simd_shuffle_xor(d, ushort(4));
  d += simd_shuffle_xor(d, ushort(8));
  if (sub == 0u) {
    acc = metal::fma(float(d), XS[xs_base + g] * WS[ms_off + g], acc);
  }
}
if ((nb & 1) != 0 && half_sg == 0u) {
  const uint g = uint(n_pairs256 * 2);
  const uint k0 = g * 256u + sub * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  const uchar m_idx = ((const device uchar*)MS)[ms_off_u8 + size_t(g) * 16u + sub];
  char4 wc0, wc1, wc2, wc3;
  M8_DECODE_I8_16(pw, m_idx, wc0, wc1, wc2, wc3);
  const uint4 xq = *(const device uint4*)(x_ptr + k0);
  const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
  int32_t d =
      int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
      int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
      int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
      int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
  d += simd_shuffle_xor(d, ushort(1));
  d += simd_shuffle_xor(d, ushort(2));
  d += simd_shuffle_xor(d, ushort(4));
  d += simd_shuffle_xor(d, ushort(8));
  if (sub == 0u) {
    acc = metal::fma(float(d), XS[xs_base + g] * WS[ms_off + g], acc);
  }
}
#else
const int n_pairs = K / 512;
for (int step = 0; step < n_pairs; ++step) {
  const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint g = uint(step) * 2u + half_sg;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  char4 wc0, wc1, wc2, wc3;
  if constexpr (GROUP_SIZE == 16) {
    const ulong m64 = ((const device ulong*)MS)[ms_off + g];
    decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
  } else {
    const uint m32 = ((const device uint*)MS)[ms_off + g];
    decode_hint4_g32_tg_i8_16(pw, m32, sub, lut_i8, wc0, wc1, wc2, wc3);
  }
  const uint4 xq = *(const device uint4*)(x_ptr + k0);
  const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
  int32_t d =
      int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
      int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
      int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
      int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
  d += simd_shuffle_xor(d, ushort(1));
  d += simd_shuffle_xor(d, ushort(2));
  d += simd_shuffle_xor(d, ushort(4));
  d += simd_shuffle_xor(d, ushort(8));
  if (sub == 0u) {
    acc = metal::fma(float(d), XS[xs_base + g] * WS[ms_off + g], acc);
  }
}
if ((nb & 1) != 0 && half_sg == 0u) {
  const uint g = uint(n_pairs * 2);
  const uint k0 = g * 256u + sub * 16u;
  const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
  char4 wc0, wc1, wc2, wc3;
  if constexpr (GROUP_SIZE == 16) {
    const ulong m64 = ((const device ulong*)MS)[ms_off + g];
    decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
  } else {
    const uint m32 = ((const device uint*)MS)[ms_off + g];
    decode_hint4_g32_tg_i8_16(pw, m32, sub, lut_i8, wc0, wc1, wc2, wc3);
  }
  const uint4 xq = *(const device uint4*)(x_ptr + k0);
  const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
  int32_t d =
      int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
      int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
      int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
      int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
  d += simd_shuffle_xor(d, ushort(1));
  d += simd_shuffle_xor(d, ushort(2));
  d += simd_shuffle_xor(d, ushort(4));
  d += simd_shuffle_xor(d, ushort(8));
  if (sub == 0u) {
    acc = metal::fma(float(d), XS[xs_base + g] * WS[ms_off + g], acc);
  }
}
#endif
const float total = acc + simd_shuffle_xor(acc, ushort(16));
if (lane == 0u) {
  Y[size_t(pair) * size_t(N) + size_t(n)] = T(total);
}

#elif HINT4_MOE_MODE == 9

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

// W8A8 HINT4L decode Stage-2 across topk experts + weighted sum (+ optional shared sigmoid-gated add):
// ACT_Q [total_pairs, INTER] int8, ACT_S [INTER/256, total_pairs] f32,
// W_DN [E, K_OUT, INTER/2] uint8, MS_DN [E, K_OUT, INTER/256] u64/u32, WS_DN [E, K_OUT, INTER/256] f32
// -> OUT [M, K_OUT].
static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
#if HINT4_N_LUT == 256
M8_DECLARE_LUT(tid);
#else
threadgroup int8_t lut_i8[256];
lut_i8[tid] = (GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

const int tok = int(threadgroup_position_in_grid.y);
threadgroup uint ex_tg[16];
threadgroup float sc_tg[16];
if (TOPK <= 16 && tid < uint(TOPK)) {
  ex_tg[tid] = uint(INDS[tok * TOPK + int(tid)]);
  sc_tg[tid] = float(SCORES[tok * TOPK + int(tid)]);
}
#if INLINE_ACT_ROT == 0
if constexpr (TOPK <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = INTER / 256;

const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= K_OUT) return;
const int total_pairs = ACT_S_shape[1];

float tok_acc = 0.0f;
#if HINT4_N_LUT == 256
if constexpr (INTER == 512 && (TOPK % 2) == 0) {
  const uint k0 = half_sg * 256u + sub * 16u;
  for (int t = 0; t < TOPK; t += 2) {
    const int pair_a = tok * TOPK + t;
    const int pair_b = pair_a + 1;
    const uint ex_a = uint(INDS[pair_a]);
    const uint ex_b = uint(INDS[pair_b]);
    const float w_score_a = float(SCORES[pair_a]);
    const float w_score_b = float(SCORES[pair_b]);
    const size_t ms_off_a = (size_t(ex_a) * size_t(K_OUT) + size_t(n)) * 2u;
    const size_t ms_off_b = (size_t(ex_b) * size_t(K_OUT) + size_t(n)) * 2u;
    const device uchar* w_row_a = W_DN + (size_t(ex_a) * size_t(K_OUT) + size_t(n)) * 256u;
    const device uchar* w_row_b = W_DN + (size_t(ex_b) * size_t(K_OUT) + size_t(n)) * 256u;
    const size_t ms_off_u8_a = (size_t(ex_a) * size_t(K_OUT) + size_t(n)) * 32u;
    const size_t ms_off_u8_b = (size_t(ex_b) * size_t(K_OUT) + size_t(n)) * 32u;
    const uint2 pw_a = *(const device uint2*)(w_row_a + (k0 >> 1));
    const uint2 pw_b = *(const device uint2*)(w_row_b + (k0 >> 1));
    const uchar ma = ((const device uchar*)MS_DN)[ms_off_u8_a + size_t(half_sg) * 16u + sub];
    const uchar mb = ((const device uchar*)MS_DN)[ms_off_u8_b + size_t(half_sg) * 16u + sub];
    const uint4 xqa = *(const device uint4*)(ACT_Q + size_t(pair_a) * 512u + k0);
    const uint4 xqb = *(const device uint4*)(ACT_Q + size_t(pair_b) * 512u + k0);
    const float sa = (sub == 0u) ? (float(ACT_S[size_t(half_sg) * size_t(total_pairs) + size_t(pair_a)]) * WS_DN[ms_off_a + half_sg]) : 0.0f;
    const float sb = (sub == 0u) ? (float(ACT_S[size_t(half_sg) * size_t(total_pairs) + size_t(pair_b)]) * WS_DN[ms_off_b + half_sg]) : 0.0f;
    char4 wca0, wca1, wca2, wca3, wcb0, wcb1, wcb2, wcb3;
    M8_DECODE_I8_16(pw_a, ma, wca0, wca1, wca2, wca3);
    M8_DECODE_I8_16(pw_b, mb, wcb0, wcb1, wcb2, wcb3);
    const char4 xca0 = as_type<char4>(xqa.x), xca1 = as_type<char4>(xqa.y), xca2 = as_type<char4>(xqa.z), xca3 = as_type<char4>(xqa.w);
    const char4 xcb0 = as_type<char4>(xqb.x), xcb1 = as_type<char4>(xqb.y), xcb2 = as_type<char4>(xqb.z), xcb3 = as_type<char4>(xqb.w);
    int32_t da =
        int32_t(wca0.x) * int32_t(xca0.x) + int32_t(wca0.y) * int32_t(xca0.y) + int32_t(wca0.z) * int32_t(xca0.z) + int32_t(wca0.w) * int32_t(xca0.w) +
        int32_t(wca1.x) * int32_t(xca1.x) + int32_t(wca1.y) * int32_t(xca1.y) + int32_t(wca1.z) * int32_t(xca1.z) + int32_t(wca1.w) * int32_t(xca1.w) +
        int32_t(wca2.x) * int32_t(xca2.x) + int32_t(wca2.y) * int32_t(xca2.y) + int32_t(wca2.z) * int32_t(xca2.z) + int32_t(wca2.w) * int32_t(xca2.w) +
        int32_t(wca3.x) * int32_t(xca3.x) + int32_t(wca3.y) * int32_t(xca3.y) + int32_t(wca3.z) * int32_t(xca3.z) + int32_t(wca3.w) * int32_t(xca3.w);
    int32_t db =
        int32_t(wcb0.x) * int32_t(xcb0.x) + int32_t(wcb0.y) * int32_t(xcb0.y) + int32_t(wcb0.z) * int32_t(xcb0.z) + int32_t(wcb0.w) * int32_t(xcb0.w) +
        int32_t(wcb1.x) * int32_t(xcb1.x) + int32_t(wcb1.y) * int32_t(xcb1.y) + int32_t(wcb1.z) * int32_t(xcb1.z) + int32_t(wcb1.w) * int32_t(xcb1.w) +
        int32_t(wcb2.x) * int32_t(xcb2.x) + int32_t(wcb2.y) * int32_t(xcb2.y) + int32_t(wcb2.z) * int32_t(xcb2.z) + int32_t(wcb2.w) * int32_t(xcb2.w) +
        int32_t(wcb3.x) * int32_t(xcb3.x) + int32_t(wcb3.y) * int32_t(xcb3.y) + int32_t(wcb3.z) * int32_t(xcb3.z) + int32_t(wcb3.w) * int32_t(xcb3.w);
    da += simd_shuffle_xor(da, ushort(1));
    da += simd_shuffle_xor(da, ushort(2));
    da += simd_shuffle_xor(da, ushort(4));
    da += simd_shuffle_xor(da, ushort(8));
    db += simd_shuffle_xor(db, ushort(1));
    db += simd_shuffle_xor(db, ushort(2));
    db += simd_shuffle_xor(db, ushort(4));
    db += simd_shuffle_xor(db, ushort(8));
    if (sub == 0u) {
      tok_acc = metal::fma(float(da) * sa, w_score_a, metal::fma(float(db) * sb, w_score_b, tok_acc));
    }
  }
  tok_acc += simd_shuffle_xor(tok_acc, ushort(16));
} else
#endif
for (int t = 0; t < TOPK; ++t) {
  const int pair = tok * TOPK + t;
  const uint ex = uint(INDS[pair]);
  const float w_score = float(SCORES[pair]);
  const size_t ms_off = (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(nb);
  const device uchar* w_row = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER / 2);
  const device int8_t* x_ptr = ACT_Q + size_t(pair) * size_t(INTER);

  float expert_acc = 0.0f;
#if HINT4_N_LUT == 256
  const size_t ms_off_u8 = (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER / 16);
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0 = uint(g) * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    const uchar m_idx = ((const device uchar*)MS_DN)[ms_off_u8 + size_t(g) * 16u + sub];
    char4 wc0, wc1, wc2, wc3;
    M8_DECODE_I8_16(pw, m_idx, wc0, wc1, wc2, wc3);
    const uint4 xq = *(const device uint4*)(x_ptr + k0);
    const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
    int32_t d =
        int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
        int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
        int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
        int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(2));
    d += simd_shuffle_xor(d, ushort(4));
    d += simd_shuffle_xor(d, ushort(8));
    if (sub == 0u) {
      const float as_v = float(ACT_S[size_t(g) * size_t(total_pairs) + size_t(pair)]);
      expert_acc = metal::fma(float(d), as_v * WS_DN[ms_off + g], expert_acc);
    }
  }
#else
  const int n_pairs256 = INTER / 512;
  for (int step = 0; step < n_pairs256; ++step) {
    const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint g = uint(step) * 2u + half_sg;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    char4 wc0, wc1, wc2, wc3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS_DN)[ms_off + g];
      decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
    } else {
      const uint m32 = ((const device uint*)MS_DN)[ms_off + g];
      decode_hint4_g32_tg_i8_16(pw, m32, sub, lut_i8, wc0, wc1, wc2, wc3);
    }
    const uint4 xq = *(const device uint4*)(x_ptr + k0);
    const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
    int32_t d =
        int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
        int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
        int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
        int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(2));
    d += simd_shuffle_xor(d, ushort(4));
    d += simd_shuffle_xor(d, ushort(8));
    if (sub == 0u) {
      const float as_v = float(ACT_S[size_t(g) * size_t(total_pairs) + size_t(pair)]);
      expert_acc = metal::fma(float(d), as_v * WS_DN[ms_off + g], expert_acc);
    }
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs256 * 2);
    const uint k0 = g * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    char4 wc0, wc1, wc2, wc3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ((const device ulong*)MS_DN)[ms_off + g];
      decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
    } else {
      const uint m32 = ((const device uint*)MS_DN)[ms_off + g];
      decode_hint4_g32_tg_i8_16(pw, m32, sub, lut_i8, wc0, wc1, wc2, wc3);
    }
    const uint4 xq = *(const device uint4*)(x_ptr + k0);
    const char4 xc0 = as_type<char4>(xq.x), xc1 = as_type<char4>(xq.y), xc2 = as_type<char4>(xq.z), xc3 = as_type<char4>(xq.w);
    int32_t d =
        int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
        int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
        int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
        int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(2));
    d += simd_shuffle_xor(d, ushort(4));
    d += simd_shuffle_xor(d, ushort(8));
    if (sub == 0u) {
      const float as_v = float(ACT_S[size_t(g) * size_t(total_pairs) + size_t(pair)]);
      expert_acc = metal::fma(float(d), as_v * WS_DN[ms_off + g], expert_acc);
    }
  }
#endif
  const float expert_total = expert_acc + simd_shuffle_xor(expert_acc, ushort(16));
  tok_acc = metal::fma(expert_total, w_score, tok_acc);
}

if (lane == 0u) {
#if WITH_SHARED != 0
  const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  tok_acc = metal::fma(float(SHARED[size_t(tok) * size_t(K_OUT) + size_t(n)]), sg, tok_acc);
#endif
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(tok_acc);
}

#elif HINT4_MOE_MODE == 10

// Fused HINT4L-M8 Stage-1 Gate+Up GEMV + SwiGLU -> [TOTAL_PAIRS, INTER] T.
// Grid: (((INTER + 7) / 8) * 256, total_pairs, 1), TG: (256, 1, 1).
static_assert(HINT4_N_LUT == 256 && GROUP_SIZE == 16, "HINT4_MOE_MODE == 10 requires HINT4_N_LUT=256 and GROUP_SIZE=16");
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
M8_DECLARE_LUT(tid);

const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= INTER) return;

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;
const uint pair = threadgroup_position_in_grid.y;
const uint ex = uint(INDS[pair]);
const uint x_row = pair / uint(K_TOP);

const size_t row_g = size_t(ex) * size_t(2 * INTER) + size_t(n);
const size_t row_u = row_g + size_t(INTER);
const device uchar* w_row_g = W + row_g * size_t(K / 2);
const device uchar* w_row_u = W + row_u * size_t(K / 2);
const size_t ms_off_g = row_g * size_t(nb);
const size_t ms_off_u = row_u * size_t(nb);
const size_t ms_off_u8_g = row_g * size_t(K / 16);
const size_t ms_off_u8_u = row_u * size_t(K / 16);
const device float* ws_row_g = WS + ms_off_g;
const device float* ws_row_u = WS + ms_off_u;
const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);

float acc_g = 0.0f;
float acc_u = 0.0f;
for (int g = int(half_sg); g < nb; g += 2) {
  const uint k0 = uint(g) * 256u + sub * 16u;
  const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));
  const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));
  const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));
  const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));

  const uint2 pw_g = *(const device uint2*)(w_row_g + (k0 >> 1));
  const uchar mg = ((const device uchar*)MS)[ms_off_u8_g + size_t(g) * 16u + sub];
  const float wsg = ws_row_g[g];
  const uint2 pw_u = *(const device uint2*)(w_row_u + (k0 >> 1));
  const uchar mu = ((const device uchar*)MS)[ms_off_u8_u + size_t(g) * 16u + sub];
  const float wsu = ws_row_u[g];

  float4 w0, w1, w2, w3;
  M8_DECODE_F32_16(pw_g, mg, w0, w1, w2, w3);
  const float dg = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
  acc_g = metal::fma(dg, wsg, acc_g);
  M8_DECODE_F32_16(pw_u, mu, w0, w1, w2, w3);
  const float du = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
  acc_u = metal::fma(du, wsu, acc_u);
}

const float g_tot = simd_sum(acc_g);
const float u_tot = simd_sum(acc_u);
if (lane == 0u) {
  const float gv = float(T(g_tot));
  const float uv = float(T(u_tot));
  Y[size_t(pair) * size_t(INTER) + size_t(n)] = T((gv / (1.0f + metal::exp(-gv))) * uv);
}

#elif HINT4_MOE_MODE == 11

using namespace mpp::tensor_ops;
constexpr int BM = 128, BN = 128, NSG = 16, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int AK = 64, NSL = K / AK;
constexpr float FLOOR_S = 1e-20f;
static_assert(K >= FG && (K % FG) == 0 && INTER >= FG && (INTER % FG) == 0, "invalid Stage-1 PairM shapes");
static_assert(HINT4_N_LUT == 256 && GROUP_SIZE == 16, "Stage-1 PairM requires HINT4_N_LUT=256 and GROUP_SIZE=16");

constexpr int C_A = BM * AK;                  // 8,192 B int8 A tile
constexpr int C_W = BN * AK;                  // 8,192 B int8 unpacked W tile
constexpr int C_SC = (BM + BN) * 4;           // 1,024 B xs, ws scales
constexpr int COMP_BYTES = C_A + C_W + C_SC;  // 17,408 B
constexpr int OT_BYTES = 16 * 256 * 4;        // 16,384 B epilogue staging
constexpr int SMEM = COMP_BYTES > OT_BYTES ? COMP_BYTES : OT_BYTES;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
threadgroup int8_t lut_m8[4096] __attribute__((aligned(16)));
if (tid < 256u) {
  ((threadgroup uint4*)lut_m8)[tid] = ((const constant uint4*)HINT4_LUT_G16_M8)[tid];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint ptile = threadgroup_position_in_grid.y;
if (ptile >= PCOUNT[0]) return;

const uint4 pt = ((const device uint4*)PTILES)[ptile];
const int row_start0 = int(pt.x);
const uint ex = pt.y;
const int row_start1 = int(pt.z);
const int cnt0 = int(pt.w & 0xFFFFu);
const int cnt1 = int(pt.w >> 16);
const bool has_p1 = (pt.z != 0xFFFFFFFFu && cnt1 > 0);
const int active_rows = has_p1 ? (64 + cnt1) : cnt0;
const int g_inter = int(threadgroup_position_in_grid.x);
const int n_base = g_inter * 256;
if (n_base >= INTER || cnt0 <= 0) return;

threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
threadgroup int8_t* wbuf = abuf + C_A;
threadgroup float* xs_t = (threadgroup float*)(wbuf + C_W);
threadgroup float* ws_t = xs_t + BM;

constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
using a_tensor = tensor<threadgroup int8_t, extents<int, AK, BM>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, AK, BN>, tensor_inline>;
a_tensor sA(abuf, extents<int, AK, BM>(), array<int, 2>({1, AK}));
w_tensor sW(wbuf, extents<int, AK, BN>(), array<int, 2>({1, AK}));

auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

const size_t xs_rows = size_t(XS_shape[1]);
const uint ra = tid >> 2;
const uint ca = tid & 3u;
const int s_row_a = (ra < 64u)
    ? (row_start0 + min(int(ra), cnt0 - 1))
    : (has_p1 ? (row_start1 + min(int(ra) - 64, cnt1 - 1)) : row_start0);
const size_t a_row = (MAP != 0) ? size_t(RMAP[s_row_a]) : size_t(s_row_a);
const device uint4* asrc = (const device uint4*)(XQ + a_row * size_t(K) + size_t(ca) * 16u);
threadgroup uint4* adst = (threadgroup uint4*)(abuf + ra * uint(AK) + ca * 16u);

const uint rw = tid >> 1;
const uint hw = tid & 1u;
threadgroup uint4* wdst = (threadgroup uint4*)(wbuf + rw * uint(AK) + hw * 32u);

float sw0[CAP];
float acc_g[CAP];
float acc_u[CAP];

#pragma clang loop unroll(full)
for (int half_idx = 0; half_idx < 2; ++half_idx) {
  const int n_gate = n_base + half_idx * BN;
  const int n_up = INTER + n_gate;
  const device uchar* wsrc_g = W_GU + (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(K / 2) + size_t(hw) * 16u;
  const device uchar* wsrc_u = wsrc_g + size_t(INTER) * size_t(K / 2);
  const size_t ms_g_u16_off = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(K / 32);
  const size_t ms_u_u16_off = ms_g_u16_off + size_t(INTER) * size_t(K / 32);

#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }

  // Pass 1: Gate
  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 2;
    adst[0] = asrc[sl * 4];

    if (tid < 256u) {
      const uint4 pw = *(const device uint4*)(wsrc_g + size_t(sl * 32));
      const ushort m_pair = ((const device ushort*)MS_GU)[ms_g_u16_off + size_t(sl) * 2u + size_t(hw)];
      uint4 wr0, wr1;
      decode_hint4_g16_m8_tg_32(pw, m_pair, lut_m8, wr0, wr1);
      wdst[0] = wr0;
      wdst[1] = wr1;
    }

    if ((sl & 3) == 0) {
      if (tid < uint(BM)) {
        const int s_row_s = (tid < 64u)
            ? (row_start0 + min(int(tid), cnt0 - 1))
            : (has_p1 ? (row_start1 + min(int(tid) - 64, cnt1 - 1)) : row_start0);
        const size_t x_row_s = (MAP != 0) ? size_t(RMAP[s_row_s]) : size_t(s_row_s);
        xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
      }
      if (tid < uint(BN)) {
        ws_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(tid))) * size_t(KG) + size_t(g)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sl & 3) == 0) {
      op_m.run(sA, sW, cT);
    } else {
      op_a.run(sA, sW, cT);
      if ((sl & 3) == 3) {
        if (hfull) {
#pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_g[i]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN_V(hm, CAP, i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_g[i]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Pass 2: Up
  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 2;
    adst[0] = asrc[sl * 4];

    if (tid < 256u) {
      const uint4 pw = *(const device uint4*)(wsrc_u + size_t(sl * 32));
      const ushort m_pair = ((const device ushort*)MS_GU)[ms_u_u16_off + size_t(sl) * 2u + size_t(hw)];
      uint4 wr0, wr1;
      decode_hint4_g16_m8_tg_32(pw, m_pair, lut_m8, wr0, wr1);
      wdst[0] = wr0;
      wdst[1] = wr1;
    }

    if ((sl & 3) == 0) {
      if (tid < uint(BM)) {
        const int s_row_s = (tid < 64u)
            ? (row_start0 + min(int(tid), cnt0 - 1))
            : (has_p1 ? (row_start1 + min(int(tid) - 64, cnt1 - 1)) : row_start0);
        const size_t x_row_s = (MAP != 0) ? size_t(RMAP[s_row_s]) : size_t(s_row_s);
        xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
      }
      if (tid < uint(BN)) {
        ws_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_up + int(tid))) * size_t(KG) + size_t(g)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sl & 3) == 0) {
      op_m.run(sA, sW, cT);
    } else {
      op_a.run(sA, sW, cT);
      if ((sl & 3) == 3) {
        if (hfull) {
#pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_u[i]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN_V(hm, CAP, i) {
            const auto ids = cT.get_multidimensional_index(i);
            acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc_u[i]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (half_idx == 0) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const float g_val = acc_g[i];
      sw0[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
    }
  } else {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const float g_val = acc_g[i];
      acc_g[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
    }
  }
}

threadgroup float* ot = (threadgroup float*)smem;
const size_t total_pairs = (MAP != 0) ? size_t(RMAP_shape[0]) : size_t(XQ_shape[0]);
for (int h = 0; h < BM / 16; ++h) {
  if (16 * h >= active_rows) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hfull) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - 16 * h;
      if (r >= 0 && r < 16) {
        ot[r * 256 + int(ids[0])] = sw0[i];
        ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - 16 * h;
      if (r >= 0 && r < 16) {
        ot[r * 256 + int(ids[0])] = sw0[i];
        ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row = 16 * h + int(sgid);
  const bool row_live = (row < 64) ? (row < cnt0) : (has_p1 && (row - 64) < cnt1);
  if (row_live) {
    const int k0 = n_base + int(lane) * 8;
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      float sgn;
      TNX_SPLITMIX_SIGN(k0 + r, sgn);
      v[r] = ot[int(sgid) * 256 + int(lane) * 8 + r] * sgn;
    }
    TNX_FWHT256(v, 0, lane);

    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
    const float a = simd_max(t);
    const float sv = hover ? TNX_NAN : max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);

    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    const int out_row = (row < 64) ? (row_start0 + row) : (row_start1 + (row - 64));
    *(device uint2*)(ACT_Q + size_t(out_row) * size_t(INTER) + size_t(k0)) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) {
      ACT_S[size_t(g_inter) * total_pairs + size_t(out_row)] = sv;
    }
  }
}

#elif HINT4_MOE_MODE == 12

using namespace mpp::tensor_ops;
constexpr int BM = 128, BN = 128, NSG = 16, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT, OTP = BN + 4;
constexpr int AK = 128, NSL = K / AK;
static_assert(K >= FG && (K % FG) == 0, "K must be a multiple of 256");
static_assert(HINT4_N_LUT == 256 && GROUP_SIZE == 16, "Stage-2 PairM requires HINT4_N_LUT=256 and GROUP_SIZE=16");

constexpr bool PRELOAD_ALL_SC = (KG <= 8);
constexpr int C_W = BN * AK;
constexpr int C_SC = PRELOAD_ALL_SC ? ((BM + BN) * KG * 4) : ((BM + BN) * 4);
constexpr int OT_BYTES = 32 * OTP * 4;
constexpr int EP_META = BM * 8;
constexpr int EP_BYTES = OT_BYTES + EP_META;
constexpr int COMP_BYTES = C_W + C_SC;
constexpr int SMEM = COMP_BYTES > EP_BYTES ? COMP_BYTES : EP_BYTES;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
threadgroup int8_t lut_m8[4096] __attribute__((aligned(16)));
if (tid < 256u) {
  ((threadgroup uint4*)lut_m8)[tid] = ((const constant uint4*)HINT4_LUT_G16_M8)[tid];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint ptile = threadgroup_position_in_grid.y;
if (ptile >= PCOUNT[0]) return;

const uint4 pt = ((const device uint4*)PTILES)[ptile];
const int row_start = int(pt.x);
const uint ex = pt.y;
const int cnt0 = int(pt.w & 0xFFFFu);
const int cnt1 = int(pt.w >> 16);
const bool has_p1 = (pt.z != 0xFFFFFFFFu && cnt1 > 0);
const int total_rows = has_p1 ? (cnt0 + cnt1) : cnt0;
const int n0 = int(threadgroup_position_in_grid.x) * BN;
if (n0 >= N || total_rows <= 0) return;

const int n_live = min(BN, N - n0);

float acc[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;
bool hover = false;

threadgroup int8_t* wbuf = (threadgroup int8_t*)smem;
threadgroup float* xs_t = (threadgroup float*)(wbuf + C_W);
threadgroup float* ws_t = xs_t + (PRELOAD_ALL_SC ? (BM * KG) : BM);

constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
using w_tensor = tensor<threadgroup int8_t, extents<int, AK, BN>, tensor_inline>;
w_tensor sW(wbuf, extents<int, AK, BN>(), array<int, 2>({1, AK}));

const size_t xs_rows = size_t(XS_shape[1]);
const uint r_w = tid >> 2;
const uint q_w = tid & 3u;
const int r_w_live = min(int(r_w), n_live - 1);
const device uchar* wsrc = W + (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(K / 2) + size_t(q_w) * 16u;
const size_t ms_u16_off = (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(K / 32);
threadgroup uint4* wdst = (threadgroup uint4*)(wbuf + r_w * uint(AK) + q_w * 32u);

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
    (device int8_t*)XQ + size_t(row_start) * size_t(K),
    dextents<int32_t, 2>(K, total_rows),
    array<int32_t, 2>({1, K}));
auto cT = op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK, BM>(0, 0)), w_tensor, int>();
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

if constexpr (PRELOAD_ALL_SC) {
  for (uint i = tid; i < uint(BM * KG); i += NT) {
    const int g_i = int(i) / BM;
    const int xr_raw = int(i) % BM;
    const int xr = max(0, min(xr_raw, total_rows - 1));
    xs_t[xr_raw * KG + g_i] = XS[size_t(g_i) * xs_rows + size_t(row_start + xr)];
  }
  for (uint i = tid; i < uint(BN * KG); i += NT) {
    const int col_local = int(i) / KG;
    const int g_i = int(i) % KG;
    ws_t[i] = (col_local < n_live)
        ? WS[(size_t(ex) * size_t(N) + size_t(n0 + col_local)) * size_t(KG) + size_t(g_i)]
        : 0.0f;
  }
}

for (int sl = 0; sl < NSL; ++sl) {
  const int g = sl >> 1;
  const uint4 pw = *(const device uint4*)(wsrc + size_t(sl * 64));
  const ushort m_pair = ((const device ushort*)MS)[ms_u16_off + size_t(sl) * 4u + size_t(q_w)];
  uint4 wr0, wr1;
  decode_hint4_g16_m8_tg_32(pw, m_pair, lut_m8, wr0, wr1);
  wdst[0] = wr0;
  wdst[1] = wr1;

  if constexpr (!PRELOAD_ALL_SC) {
    if ((sl & 1) == 0) {
      if (tid < uint(BM)) {
        const int xr = max(0, min(int(tid), total_rows - 1));
        xs_t[tid] = XS[size_t(g) * xs_rows + size_t(row_start + xr)];
      }
      if (tid < uint(BN)) {
        ws_t[tid] = (int(tid) < n_live)
            ? WS[(size_t(ex) * size_t(N) + size_t(n0 + int(tid))) * size_t(KG) + size_t(g)]
            : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto sA = tX.template slice<AK, BM>(sl * AK, 0);
  if ((sl & 1) == 0) {
    op_m.run(sA, sW, cT);
  } else {
    op_a.run(sA, sW, cT);
    if constexpr (PRELOAD_ALL_SC) {
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1]) * KG + g] * ws_t[int(ids[0]) * KG + g], acc[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1]) * KG + g] * ws_t[int(ids[0]) * KG + g], acc[i]);
        }
      }
    } else {
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) {
          const auto ids = cT.get_multidimensional_index(i);
          acc[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_t[int(ids[0])], acc[i]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* ot = (threadgroup float*)smem;
threadgroup int* tok_t = (threadgroup int*)(smem + OT_BYTES);
threadgroup float* wt_t = (threadgroup float*)(smem + OT_BYTES + BM * 4);
if (int(tid) < total_rows) {
  const int orig_pair = int(ORDER[row_start + int(tid)]);
  tok_t[tid] = orig_pair / TOPK;
  wt_t[tid] = float(SCORES[orig_pair]);
}

const int m_rows = int(ORDER_shape[0]) / TOPK;
for (int h = 0; h < BM / 32; ++h) {
  if (32 * h >= total_rows) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hfull) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - 32 * h;
      if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - 32 * h;
      if (r >= 0 && r < 32) ot[r * OTP + int(ids[0])] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row_base = int(sgid) * 2;
  for (int r_sub = 0; r_sub < 2; ++r_sub) {
    const int lr = row_base + r_sub;
    const int row = 32 * h + lr;
    if (row >= total_rows) break;
    const int tok = tok_t[row];
    const float w_row = wt_t[row];
    if (tok >= 0 && tok < m_rows) {
      const size_t y_base = size_t(tok) * size_t(N) + size_t(n0);
#pragma clang loop unroll(full)
      for (int chunk = 0; chunk < 4; ++chunk) {
        const int col_local = chunk * 32 + int(lane);
        if (col_local < n_live) {
#if defined(HINT4_DET_I32_MODE) && HINT4_DET_I32_MODE == 2
          if (!hover) {
            const size_t y_idx = y_base + size_t(col_local);
            const float fv = ot[lr * OTP + col_local] * w_row;
            if (metal::abs(fv) < 32.0f) {
              atomic_fetch_add_explicit(&Y[y_idx], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            } else {
              const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
              const int hi = int(metal::trunc(fc * 0.03125f));
              const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
              atomic_fetch_add_explicit(&Y[y_idx], lo, memory_order_relaxed);
              atomic_fetch_add_explicit(&Y_HI[y_idx], hi, memory_order_relaxed);
              atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);
            }
          }
#else
          const float val = hover ? TNX_NAN : (ot[lr * OTP + col_local] * w_row);
          atomic_fetch_add_explicit(&Y[y_base + size_t(col_local)], val, memory_order_relaxed);
#endif
        }
      }
    }
  }
}

#elif HINT4_MOE_MODE == 13

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const uint n_tiles = TCOUNT[0];
const device uint4* tiles = (const device uint4*)TILES;
device uint4* ptiles = (device uint4*)PTILES;

threadgroup uint sg_max[8];
threadgroup uint sg_sum[8];
threadgroup uint tg_carry;
if (tid == 0u) tg_carry = 0u;
threadgroup_barrier(mem_flags::mem_threadgroup);

uint out_base = 0u;
for (uint base = 0u; base < n_tiles; base += 256u) {
  const uint idx = base + tid;
  const bool valid = (idx < n_tiles);
  const uint4 td = valid ? tiles[idx] : uint4(0u);
  const uint4 td_prev = (valid && idx > 0u) ? tiles[idx - 1u] : uint4(0u);
  const bool cont = valid && (idx > 0u) && (td.y == td_prev.y) && (td_prev.z == 64u) && (td.x == td_prev.x + 64u);
  uint rs = 0u;
  if (valid) {
    rs = cont ? ((tid == 0u) ? tg_carry : 0u) : idx;
  }

  for (ushort off = 1u; off < 32u; off <<= 1) {
    const uint other = simd_shuffle_up(rs, off);
    if (lane >= off) rs = max(rs, other);
  }
  if (lane == 31u) sg_max[sgid] = rs;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_carry_max = 0u;
  for (uint s = 0u; s < sgid; ++s) sg_carry_max = max(sg_carry_max, sg_max[s]);
  rs = max(rs, sg_carry_max);
  if (tid == 255u) tg_carry = rs;

  const bool is_emit = valid && (((idx - rs) & 1u) == 0u);
  uint psum = is_emit ? 1u : 0u;
  for (ushort off = 1u; off < 32u; off <<= 1) {
    const uint other = simd_shuffle_up(psum, off);
    if (lane >= off) psum += other;
  }
  if (lane == 31u) sg_sum[sgid] = psum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_off = 0u;
  for (uint s = 0u; s < sgid; ++s) sg_off += sg_sum[s];
  uint chunk_total = 0u;
  for (uint s = 0u; s < 8u; ++s) chunk_total += sg_sum[s];

  if (is_emit) {
    const uint my_out = out_base + sg_off + psum - 1u;
    uint row_start1 = 0xFFFFFFFFu;
    uint cnt1 = 0u;
    if (idx + 1u < n_tiles) {
      const uint4 td_nxt = tiles[idx + 1u];
      if (td_nxt.y == td.y && td.z == 64u && td_nxt.x == td.x + 64u) {
        row_start1 = td_nxt.x;
        cnt1 = td_nxt.z;
      }
    }
    ptiles[my_out] = uint4(td.x, td.y, row_start1, (cnt1 << 16) | (td.z & 0xFFFFu));
  }
  out_base += chunk_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) PCOUNT[0] = out_base;

#elif HINT4_MOE_MODE == 14

const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(M_ROWS)) return;
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t off = size_t(row) * size_t(K_OUT) + size_t(c_idx) * size_t(VEC_W);
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const bool has_hi = (Y_OVF[0] != 0u);
if constexpr (VEC_W == 8) {
  const int4 a0 = *(const device int4*)(Y_ACC + off);
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  float4 f0 = float4(a0) * INV_Q22;
  float4 f1 = float4(a1) * INV_Q22;
  if (has_hi) {
    const int4 h0 = *(const device int4*)(Y_HI + off);
    const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
    f0 = metal::fma(float4(h0), float4(32.0f), f0);
    f1 = metal::fma(float4(h1), float4(32.0f), f1);
  }
  if constexpr (sizeof(OUT_T) == 2) {
    *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
  } else {
    *(device float4*)(Y + off) = f0;
    *(device float4*)(Y + off + 4u) = f1;
  }
} else if constexpr (VEC_W == 4) {
  const int4 a0 = *(const device int4*)(Y_ACC + off);
  float4 f0 = float4(a0) * INV_Q22;
  if (has_hi) {
    const int4 h0 = *(const device int4*)(Y_HI + off);
    f0 = metal::fma(float4(h0), float4(32.0f), f0);
  }
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
} else {
  float f0 = float(Y_ACC[off]) * INV_Q22;
  if (has_hi) f0 = metal::fma(float(Y_HI[off]), 32.0f, f0);
  Y[off] = OUT_T(f0);
}

#endif
#if HINT4_MOE_MODE == 3 || HINT4_MOE_MODE == 6 || HINT4_MOE_MODE == 11
#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#endif
