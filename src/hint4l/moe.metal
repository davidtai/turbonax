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
//   HINT4_MOE_MODE == 14: hint4l_moe_det_i32_fin_dual                  (deterministic dual-bank int32 scatter finalizer)
//   HINT4_MOE_MODE == 15: hint4l_moe_gemv_s1_fast                      (register-only zero-TG-mem N_LUT=16 GS=16 Stage-1 decode GEMV)
//   HINT4_MOE_MODE == 16: hint4l_moe_gemv_s2_fast                      (high-occupancy N_LUT=16 GS=16 Stage-2 Wsum / SwigluRotWsum [+Shared])
//   HINT4_MOE_MODE == 17: hint4l_moe_grouped_gemv_s2_fast              (high-occupancy N_LUT=16 GS=16 grouped Stage-2 decode)
//   HINT4_MOE_MODE == 18: hint4l_moe_stage2_det5_inline_b256           (double-buffered inline N_LUT=16 GS=16 Stage-2 + DET_I32=5)
//   HINT4_MOE_MODE == 19: hint4l_moe_stage2_det5_inline_quad_b256      (<=8KB SMEM inline N_LUT=16 GS=16 Stage-2 quad-M + DET_I32=5)
//   HINT4_MOE_MODE == 20: hint4l_moe_route_quad_tiles                  (group up to QUAD_LIM consecutive same-expert M=64 tiles -> QUADS, QCOUNT)
//   HINT4_MOE_MODE == 21: hint4l_moe_grouped_s1_swiglu_rot_reglut      (grouped N_LUT=16 GS=16 Stage-1 Reg-LUT + fused SwiGLU + SplitMix64 + FWHT256 -> sorted act_rot)
//   HINT4_MOE_MODE == 22: hint4l_moe_grouped_s2_reglut_det5            (grouped N_LUT=16 GS=16 Stage-2 Reg-LUT + SMEM act staging + deterministic int32 scatter)
//   HINT4_MOE_MODE == 23: hint4l_moe_group_small_m_2048                (deterministic bitmask expert grouping for total_pairs <= 8192, 16KB SMEM + optional INV_PAIR & HOT_TILES/HOT_META)
//   HINT4_MOE_MODE == 24: hint4l_moe_hot_s1_ws_bf16                    (weight-stationary K-outer/M-inner BF16 NAX W4A16 Hot Stage-1, 16KB SMEM, 1 WS fold/FG=256 -> Y_IN+SYNC or Y_OUT)
//   HINT4_MOE_MODE == 25: hint4l_moe_hot_s2_ws_bf16                    (weight-stationary K-outer/M-inner BF16 NAX W4A16 DIRECT_X Hot Stage-2, 16KB SMEM, 1 WS fold/FG=256 -> Y_IN+SYNC or Y_OUT)
//   HINT4_MOE_MODE == 26: hint4l_moe_route_nax_v2                      (3..11-barrier deterministic bitmask route + BM=32 tile emitter for total_pairs <= 2048, E <= 256)
//   HINT4_MOE_MODE == 27: hint4l_moe_nax_v2_s1_swiglu                  (BM=32 BN=64 [32g+32u] BK=64 NSG=2 DIRECT_X double-buffered W XOR-swizzled 16KB SMEM simdgroup_barrier-only fused Gate+Up+SwiGLU -> [total_pairs, INTER])
//   HINT4_MOE_MODE == 28: hint4l_moe_nax_v2_s2                         (BM=32 BN=64 BK=64 NSG=2 DIRECT_X double-buffered W XOR-swizzled 16KB SMEM simdgroup_barrier-only Down + SCORES -> [total_pairs, N])
//   HINT4_MOE_MODE == 29: hint4l_moe_inline_i8_nax_s1_swiglu           (Wave 14A-1 weight-stationary inline INT8 NAX Stage-1 + SwiGLU: BM=64 BN=64 BK=64 NSG=8, 16KB SMEM, const-cache HINT4_LUT_G16, 1 scale-fold/FG=256, TILE_PAIR=1/2)
//   HINT4_MOE_MODE == 30: hint4l_moe_inline_i8_nax_s2_det2             (Wave 14A-1 weight-stationary inline INT8 NAX Stage-2 + unbounded DET_I32=2 scatter: BM=64 BN=64/128 BK=64 NSG=8, 8KB/16KB SMEM, const-cache HINT4_LUT_G16, 1 scale-fold/FG=256, TILE_PAIR=1/2)
//   HINT4_MOE_MODE == 31: hint4l_moe_route_bm16_32                     (Big Swing #1A 1-TG 16KB SMEM bitmask route [P<=512 fast] + exact 2-bucket big(HOT_MIN_M..32)/small(1..16) TILE_BM=16/32 emitter, P<=8192, E<=256)
//   HINT4_MOE_MODE == 32: hint4l_moe_2pass_s1_swiglu_rotq              (Big Swing #1A fused 2-pass direct HINT4L->INT8 NAX Stage-1 + SwiGLU + FWHT256 + dynamic INT8 quant + opt D4 SIMT<=4: BM<=32 BN=128 BK=32 NSG=8, <=10,496B SMEM)
//   HINT4_MOE_MODE == 33: hint4l_moe_2pass_s2_det2                     (Big Swing #1A fused 2-pass direct HINT4L->INT8 NAX Stage-2 DIRECT_X + unbounded DET_I32=2 scatter + opt D4 SIMT<=4: BM<=32 BN=128 BK=32 NSG=8, 8,192B SMEM)
//   HINT4_MOE_MODE == 34: hint4l_moe_selfgrp_s1_with_shared            (Big Swing #1B M=1..8 P<=64 0B SMEM self-grouped HINT4L Stage-1 + 1.00x HINT8 shared Gate+Up -> Y1_ALL[P+M, 2*INTER])
//   HINT4_MOE_MODE == 35: hint4l_moe_selfgrp_s2_wsum_inline_shared     (Big Swing #1B M=1..8 P<=64 0B SMEM self-grouped HINT4L Stage-2 wsum + 1.00x HINT8 inline shared down*sigmoid(gate) -> OUT[M, K_OUT])
//   HINT4_MOE_MODE == 36: hint4l_moe_regdirect_s1_swiglu               (Wave 19B/20 0B SMEM, 0-barrier, 0-atomic register-direct bT INT8-NAX Stage-1 Gate+Up+SwiGLU: BM=16/32 BN_SG_T=16/32 BK=32 NSG=4/8 GRID_SWAP=0/1 W_PREF_T=0/1 BUCKET_MODE_T=0/1/2 INPLACE_OUT=0/1 -> ACT_SW[P, INTER] bf16)
//   HINT4_MOE_MODE == 37: hint4l_moe_regdirect_s2_sorted               (Wave 19B/20 0B SMEM, 0-barrier, 0-atomic register-direct bT INT8-NAX Stage-2 Down*SCORES: BM=16/32 BN_SG_T=16/32 BK=32 NSG=4/8 GRID_SWAP=0/1 W_PREF_T=0/1 BUCKET_MODE_T=0/1/2 INPLACE_OUT=0/1 -> Y2_SORTED[P, N_OUT])
//   HINT4_MOE_MODE == 38: hint4l_moe_route_par_pass1                   (Wave 20 Multi-TG parallel route pass 1: B=ceil(P/256) TGs, 8KB SG-private bitmask -> LOCAL_RANK[P] u8 + BLOCK_HIST[B, 256] u32)
//   HINT4_MOE_MODE == 39: hint4l_moe_route_par_pass2                   (Wave 20 Multi-TG parallel route pass 2 [P>512] / 1-launch parallel scatter [P<=512]: 0-serial-loop coalesced INV_PAIR + exact 2-bucket HOT_MIN_M emitter)
//   HINT4_MOE_MODE == 40: hint4l_moe_regdirect_s1_swiglu_rq            (Wave 30C Fused Register-Direct bT INT8-NAX Stage-1 Gate+Up+SwiGLU + 0-ULP rotQuant256: BM=16/32 BN_SG_T=16/32 BK=32 NSG=4/8 GRID_SWAP=0/1 W_PREF_T=0/1, 8KB/16KB XOR-swizzled SMEM, 1 barrier, 0 atomics -> ACT_Q[P, INTER] i8 + ACT_S[INTER/256, P] f32)

// Preserve the input address space and packed element width (uint64, uint32, or uint8).
#define HINT4_MS_BYTE(MS_, IDX_) uchar(((MS_)[size_t(IDX_) / sizeof((MS_)[0])] >> ((uint(IDX_) % uint(sizeof((MS_)[0]))) * 8u)) & 0xFFull)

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

#if HINT4_MOE_MODE == 3 || HINT4_MOE_MODE == 6 || HINT4_MOE_MODE == 11 || HINT4_MOE_MODE == 16 || HINT4_MOE_MODE == 21 || HINT4_MOE_MODE == 32 || HINT4_MOE_MODE == 40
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

#if HINT4_MOE_MODE == 3 || HINT4_MOE_MODE == 16
#define H4_INLINE_ACT_ROT_512(src_ptr_, dst_tg_ptr_, lane_, inline_mode_)                     \
  do {                                                                                        \
    const device AT* src_p_ = (src_ptr_);                                                     \
    threadgroup AT* out_p_ = (dst_tg_ptr_);                                                   \
    if ((inline_mode_) == 2) {                                                                \
      const device AT* g_in_ = src_p_;                                                        \
      const device AT* u_in_ = src_p_ + 512u;                                                 \
      _Pragma("clang loop unroll(full)")                                                      \
      for (int g_b_ = 0; g_b_ < 2; ++g_b_) {                                                  \
        const uint k0_r_ = uint(g_b_) * 256u + (lane_) * 8u;                                  \
        vec<AT, 4> g0_, g1_, u0_, u1_;                                                        \
        if constexpr (sizeof(AT) == 2) {                                                      \
          const uint4 gv_ = *(const device uint4*)(g_in_ + k0_r_);                            \
          const uint4 uv_ = *(const device uint4*)(u_in_ + k0_r_);                            \
          g0_ = as_type<vec<AT, 4>>(gv_.xy);                                                  \
          g1_ = as_type<vec<AT, 4>>(gv_.zw);                                                  \
          u0_ = as_type<vec<AT, 4>>(uv_.xy);                                                  \
          u1_ = as_type<vec<AT, 4>>(uv_.zw);                                                  \
        } else {                                                                              \
          g0_ = *(const device vec<AT, 4>*)(g_in_ + k0_r_);                                   \
          g1_ = *(const device vec<AT, 4>*)(g_in_ + k0_r_ + 4u);                              \
          u0_ = *(const device vec<AT, 4>*)(u_in_ + k0_r_);                                   \
          u1_ = *(const device vec<AT, 4>*)(u_in_ + k0_r_ + 4u);                              \
        }                                                                                     \
        float rv_[8];                                                                         \
        _Pragma("clang loop unroll(full)")                                                    \
        for (int r_ = 0; r_ < 4; ++r_) {                                                      \
          const float gv0_ = float(g0_[r_]);                                                  \
          const float gv1_ = float(g1_[r_]);                                                  \
          const float sw0_ = (gv0_ / (1.0f + metal::exp(-gv0_))) * float(u0_[r_]);            \
          const float sw1_ = (gv1_ / (1.0f + metal::exp(-gv1_))) * float(u1_[r_]);            \
          float s0_, s1_;                                                                     \
          TNX_SPLITMIX_SIGN(k0_r_ + uint(r_), s0_);                                           \
          TNX_SPLITMIX_SIGN(k0_r_ + 4u + uint(r_), s1_);                                      \
          rv_[r_] = sw0_ * s0_;                                                               \
          rv_[4 + r_] = sw1_ * s1_;                                                           \
        }                                                                                     \
        TNX_FWHT256(rv_, 0, (lane_));                                                         \
        if constexpr (sizeof(AT) == 2) {                                                      \
          const vec<AT, 4> o0_ = vec<AT, 4>(AT(rv_[0]), AT(rv_[1]), AT(rv_[2]), AT(rv_[3]));  \
          const vec<AT, 4> o1_ = vec<AT, 4>(AT(rv_[4]), AT(rv_[5]), AT(rv_[6]), AT(rv_[7]));  \
          *(threadgroup uint4*)(out_p_ + k0_r_) = uint4(as_type<uint2>(o0_), as_type<uint2>(o1_)); \
        } else {                                                                              \
          *(threadgroup vec<AT, 4>*)(out_p_ + k0_r_) = vec<AT, 4>(AT(rv_[0]), AT(rv_[1]), AT(rv_[2]), AT(rv_[3])); \
          *(threadgroup vec<AT, 4>*)(out_p_ + k0_r_ + 4u) = vec<AT, 4>(AT(rv_[4]), AT(rv_[5]), AT(rv_[6]), AT(rv_[7])); \
        }                                                                                     \
      }                                                                                       \
    } else {                                                                                  \
      _Pragma("clang loop unroll(full)")                                                      \
      for (int g_b_ = 0; g_b_ < 2; ++g_b_) {                                                  \
        const uint k0_r_ = uint(g_b_) * 256u + (lane_) * 8u;                                  \
        vec<AT, 4> a0_, a1_;                                                                  \
        if constexpr (sizeof(AT) == 2) {                                                      \
          const uint4 av_ = *(const device uint4*)(src_p_ + k0_r_);                           \
          a0_ = as_type<vec<AT, 4>>(av_.xy);                                                  \
          a1_ = as_type<vec<AT, 4>>(av_.zw);                                                  \
        } else {                                                                              \
          a0_ = *(const device vec<AT, 4>*)(src_p_ + k0_r_);                                  \
          a1_ = *(const device vec<AT, 4>*)(src_p_ + k0_r_ + 4u);                             \
        }                                                                                     \
        float rv_[8];                                                                         \
        _Pragma("clang loop unroll(full)")                                                    \
        for (int r_ = 0; r_ < 4; ++r_) {                                                      \
          float s0_, s1_;                                                                     \
          TNX_SPLITMIX_SIGN(k0_r_ + uint(r_), s0_);                                           \
          TNX_SPLITMIX_SIGN(k0_r_ + 4u + uint(r_), s1_);                                      \
          rv_[r_] = float(a0_[r_]) * s0_;                                                     \
          rv_[4 + r_] = float(a1_[r_]) * s1_;                                                 \
        }                                                                                     \
        TNX_FWHT256(rv_, 0, (lane_));                                                         \
        if constexpr (sizeof(AT) == 2) {                                                      \
          const vec<AT, 4> o0_ = vec<AT, 4>(AT(rv_[0]), AT(rv_[1]), AT(rv_[2]), AT(rv_[3]));  \
          const vec<AT, 4> o1_ = vec<AT, 4>(AT(rv_[4]), AT(rv_[5]), AT(rv_[6]), AT(rv_[7]));  \
          *(threadgroup uint4*)(out_p_ + k0_r_) = uint4(as_type<uint2>(o0_), as_type<uint2>(o1_)); \
        } else {                                                                              \
          *(threadgroup vec<AT, 4>*)(out_p_ + k0_r_) = vec<AT, 4>(AT(rv_[0]), AT(rv_[1]), AT(rv_[2]), AT(rv_[3])); \
          *(threadgroup vec<AT, 4>*)(out_p_ + k0_r_ + 4u) = vec<AT, 4>(AT(rv_[4]), AT(rv_[5]), AT(rv_[6]), AT(rv_[7])); \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
  } while (0)
#endif

#if HINT4_MOE_MODE == 1 || HINT4_MOE_MODE == 17 || HINT4_MOE_MODE == 18 || HINT4_MOE_MODE == 19 || HINT4_MOE_MODE == 21 || HINT4_MOE_MODE == 22
#define H4_LUT_BYTE_REG(nib_, r_neg_, r_pos_) \
  uint((((((nib_) & 8u) != 0u) ? (r_pos_) : (r_neg_)) >> (((nib_) & 7u) << 3)) & 0xFFul)
#define H4_DECODE_U2_REG_LUT(pw_, m4_, lut_neg_, lut_pos_, out_u4_)                         \
  do {                                                                                      \
    const uint neg_lo_ = simd_shuffle((lut_neg_), ushort((m4_) * 2u));                      \
    const uint neg_hi_ = simd_shuffle((lut_neg_), ushort((m4_) * 2u + 1u));                 \
    const uint pos_lo_ = simd_shuffle((lut_pos_), ushort((m4_) * 2u));                      \
    const uint pos_hi_ = simd_shuffle((lut_pos_), ushort((m4_) * 2u + 1u));                 \
    const ulong r_neg_ = ulong(neg_lo_) | (ulong(neg_hi_) << 32);                           \
    const ulong r_pos_ = ulong(pos_lo_) | (ulong(pos_hi_) << 32);                           \
    const uint a_ = (pw_).x;                                                                \
    const uint b_ = (pw_).y;                                                                \
    const uint p0_ = H4_LUT_BYTE_REG(a_ & 0xFu, r_neg_, r_pos_)                             \
                   | (H4_LUT_BYTE_REG((a_ >> 4) & 0xFu, r_neg_, r_pos_) << 8)               \
                   | (H4_LUT_BYTE_REG((a_ >> 8) & 0xFu, r_neg_, r_pos_) << 16)              \
                   | (H4_LUT_BYTE_REG((a_ >> 12) & 0xFu, r_neg_, r_pos_) << 24);            \
    const uint p1_ = H4_LUT_BYTE_REG((a_ >> 16) & 0xFu, r_neg_, r_pos_)                     \
                   | (H4_LUT_BYTE_REG((a_ >> 20) & 0xFu, r_neg_, r_pos_) << 8)              \
                   | (H4_LUT_BYTE_REG((a_ >> 24) & 0xFu, r_neg_, r_pos_) << 16)             \
                   | (H4_LUT_BYTE_REG(a_ >> 28, r_neg_, r_pos_) << 24);                     \
    const uint p2_ = H4_LUT_BYTE_REG(b_ & 0xFu, r_neg_, r_pos_)                             \
                   | (H4_LUT_BYTE_REG((b_ >> 4) & 0xFu, r_neg_, r_pos_) << 8)               \
                   | (H4_LUT_BYTE_REG((b_ >> 8) & 0xFu, r_neg_, r_pos_) << 16)              \
                   | (H4_LUT_BYTE_REG((b_ >> 12) & 0xFu, r_neg_, r_pos_) << 24);            \
    const uint p3_ = H4_LUT_BYTE_REG((b_ >> 16) & 0xFu, r_neg_, r_pos_)                     \
                   | (H4_LUT_BYTE_REG((b_ >> 20) & 0xFu, r_neg_, r_pos_) << 8)              \
                   | (H4_LUT_BYTE_REG((b_ >> 24) & 0xFu, r_neg_, r_pos_) << 16)             \
                   | (H4_LUT_BYTE_REG(b_ >> 28, r_neg_, r_pos_) << 24);                     \
    (out_u4_) = uint4(p0_, p1_, p2_, p3_);                                                  \
  } while (0)
#endif
#if HINT4_MOE_MODE == 17
#define H4_DECODE_U2_REG_LUT_SYM_H4(pw_, m4_, lut_pos_, h0_, h1_, h2_, h3_)                 \
  do {                                                                                      \
    const uint pos_lo_ = simd_shuffle((lut_pos_), ushort((m4_) * 2u));                      \
    const uint pos_hi_ = simd_shuffle((lut_pos_), ushort((m4_) * 2u + 1u));                 \
    h4_decode16_sym32_h4((pw_), pos_lo_, pos_hi_, (h0_), (h1_), (h2_), (h3_));              \
  } while (0)
#endif
#if HINT4_MOE_MODE == 24 || HINT4_MOE_MODE == 25 || HINT4_MOE_MODE == 27 || HINT4_MOE_MODE == 28
#define H4_DECODE8_BF16_U4(row_, w32_, out_u4_)                                             \
  do {                                                                                      \
    const uint w_ = (w32_);                                                                 \
    const metal::vec<bfloat, 4> lo_(                                                        \
        (row_)[(w_ >>  0) & 0xFu], (row_)[(w_ >>  4) & 0xFu],                               \
        (row_)[(w_ >>  8) & 0xFu], (row_)[(w_ >> 12) & 0xFu]);                              \
    const metal::vec<bfloat, 4> hi_(                                                        \
        (row_)[(w_ >> 16) & 0xFu], (row_)[(w_ >> 20) & 0xFu],                               \
        (row_)[(w_ >> 24) & 0xFu], (row_)[(w_ >> 28) & 0xFu]);                              \
    (out_u4_) = uint4(as_type<uint2>(lo_), as_type<uint2>(hi_));                            \
  } while (0)
#endif
#if HINT4_MOE_MODE == 27 || HINT4_MOE_MODE == 28
#define H4_DECODE64_BF16_SWZ(pw0_, pw1_, m64_, hk_, row_dst_, swz_)                         \
  do {                                                                                      \
    const uint m16_ = uint(((m64_) >> (uint(hk_) * 16u)) & 0xFFFFul);                       \
    constant bfloat* r0_ = HINT4_LUT_G16_BF16 + (((m16_ >>  0) & 0xFu) << 4);               \
    constant bfloat* r1_ = HINT4_LUT_G16_BF16 + (((m16_ >>  4) & 0xFu) << 4);               \
    constant bfloat* r2_ = HINT4_LUT_G16_BF16 + (((m16_ >>  8) & 0xFu) << 4);               \
    constant bfloat* r3_ = HINT4_LUT_G16_BF16 + (((m16_ >> 12) & 0xFu) << 4);               \
    uint4 dw_;                                                                              \
    H4_DECODE8_BF16_U4(r0_, (pw0_).x, dw_); (row_dst_)[0u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r0_, (pw0_).y, dw_); (row_dst_)[1u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r1_, (pw0_).z, dw_); (row_dst_)[2u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r1_, (pw0_).w, dw_); (row_dst_)[3u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r2_, (pw1_).x, dw_); (row_dst_)[4u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r2_, (pw1_).y, dw_); (row_dst_)[5u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r3_, (pw1_).z, dw_); (row_dst_)[6u ^ (swz_)] = dw_;                  \
    H4_DECODE8_BF16_U4(r3_, (pw1_).w, dw_); (row_dst_)[7u ^ (swz_)] = dw_;                  \
  } while (0)
#endif
#if HINT4_MOE_MODE == 36 || HINT4_MOE_MODE == 37 || HINT4_MOE_MODE == 40
// 4-shuffle (XOR 8 + XOR 1) transpose of 4 coalesced uint4 loads (64 B = 128 4-bit weights = 4 BK=32 slices)
// across the 4 lanes sharing the same fm (fn_idx = 0..3 -> fn = 0, 4, 8, 12).
// Output OUT_U4_[s] packs (k_lo: fn..fn+3) in bits 0..15 and (k_hi: 16+fn..16+fn+3) in bits 16..31 for slice s in 0..3.
#define H4_REGDIR_TRANSPOSE4(PW_, B3_, B0_, OUT_U4_)                                              \
  do {                                                                                            \
    const uint ex_lo_ = simd_shuffle_xor((B3_) ? (PW_).x : (PW_).y, ushort(8));                   \
    const uint ex_hi_ = simd_shuffle_xor((B3_) ? (PW_).z : (PW_).w, ushort(8));                   \
    const uint p01_lo_ = (B3_) ? ex_lo_ : (PW_).x;                                                \
    const uint p01_hi_ = (B3_) ? ex_hi_ : (PW_).z;                                                \
    const uint p23_lo_ = (B3_) ? (PW_).y : ex_lo_;                                                \
    const uint p23_hi_ = (B3_) ? (PW_).w : ex_hi_;                                                \
    const uint own01_ = (B0_) ? ((p01_lo_ >> 16) | (p01_hi_ & 0xFFFF0000u))                       \
                              : ((p01_lo_ & 0xFFFFu) | (p01_hi_ << 16));                          \
    const uint snd01_ = (B0_) ? ((p01_lo_ & 0xFFFFu) | (p01_hi_ << 16))                           \
                              : ((p01_lo_ >> 16) | (p01_hi_ & 0xFFFF0000u));                      \
    const uint rcv01_ = simd_shuffle_xor(snd01_, ushort(1));                                      \
    const uint own23_ = (B0_) ? ((p23_lo_ >> 16) | (p23_hi_ & 0xFFFF0000u))                       \
                              : ((p23_lo_ & 0xFFFFu) | (p23_hi_ << 16));                          \
    const uint snd23_ = (B0_) ? ((p23_lo_ & 0xFFFFu) | (p23_hi_ << 16))                           \
                              : ((p23_lo_ >> 16) | (p23_hi_ & 0xFFFF0000u));                      \
    const uint rcv23_ = simd_shuffle_xor(snd23_, ushort(1));                                      \
    (OUT_U4_) = uint4((B0_) ? rcv01_ : own01_, (B0_) ? own01_ : rcv01_,                           \
                      (B0_) ? rcv23_ : own23_, (B0_) ? own23_ : rcv23_);                          \
  } while (0)

#define H4_REGDIR_STORE4(CT_, OFF_, U32_)                                                         \
  do {                                                                                            \
    const char4 c4_ = as_type<char4>(U32_);                                                       \
    (CT_)[(OFF_) + 0] = c4_[0];                                                                   \
    (CT_)[(OFF_) + 1] = c4_[1];                                                                   \
    (CT_)[(OFF_) + 2] = c4_[2];                                                                   \
    (CT_)[(OFF_) + 3] = c4_[3];                                                                   \
  } while (0)

#define H4_REGDIR_DECODE_ROW_U32_S(BT_, R_, HI_OFF_, M32_, S_, LH_)                               \
  do {                                                                                            \
    const uint mb_ = ((M32_) >> (8u * uint(S_))) & 0xFFu;                                         \
    const uint m4_lo_ = (mb_ & 0xFu) << 8;                                                        \
    const uint m4_hi_ = (mb_ & 0xF0u) << 4;                                                       \
    const uint lh_ = (LH_);                                                                       \
    const uint b_lo_ = h4_decode4_pair(m4_lo_, lh_);                                              \
    const uint b_hi_ = h4_decode4_pair(m4_hi_, lh_ >> 16);                                        \
    H4_REGDIR_STORE4(BT_, 0 + (R_) * 4, b_lo_);                                                   \
    H4_REGDIR_STORE4(BT_, (HI_OFF_) + (R_) * 4, b_hi_);                                           \
  } while (0)

#define H4_REGDIR_DECODE_ROW_U32(BT_, R_, M32_, S_, LH_)                                          \
  H4_REGDIR_DECODE_ROW_U32_S(BT_, R_, 16, M32_, S_, LH_)
#endif

#if HINT4_MOE_MODE == 1

#ifndef WITH_DEP
#define WITH_DEP 0
#endif

static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");

const uint tid = thread_position_in_threadgroup.x;
#if HINT4_N_LUT == 256
static_assert(GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
constexpr uint CHUNKS16_PER_THREAD = 8u;
threadgroup uchar lut_u8[4096] __attribute__((aligned(16)));
((threadgroup uint4*)lut_u8)[tid] = ((const constant uint4*)HINT4_LUT_G16_M8)[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);
#define H4_LOAD_M_IDX(ms_ptr_, i16_, out_m_)                                                 \
  do {                                                                                       \
    (out_m_) = uint(((const device uchar*)(ms_ptr_))[(i16_)]);                               \
  } while (0)
#define H4_DECODE_PACK16(pw_, m_idx_, out_u4_)                                               \
  do {                                                                                       \
    const threadgroup uchar* r_ = lut_u8 + ((m_idx_) << 4);                                  \
    const uint a_ = (pw_).x;                                                                 \
    const uint b_ = (pw_).y;                                                                 \
    const uint p0_ = uint(r_[a_ & 0xFu]) | (uint(r_[(a_ >> 4) & 0xFu]) << 8)                 \
                   | (uint(r_[(a_ >> 8) & 0xFu]) << 16) | (uint(r_[(a_ >> 12) & 0xFu]) << 24); \
    const uint p1_ = uint(r_[(a_ >> 16) & 0xFu]) | (uint(r_[(a_ >> 20) & 0xFu]) << 8)        \
                   | (uint(r_[(a_ >> 24) & 0xFu]) << 16) | (uint(r_[a_ >> 28]) << 24);       \
    const uint p2_ = uint(r_[b_ & 0xFu]) | (uint(r_[(b_ >> 4) & 0xFu]) << 8)                 \
                   | (uint(r_[(b_ >> 8) & 0xFu]) << 16) | (uint(r_[(b_ >> 12) & 0xFu]) << 24); \
    const uint p3_ = uint(r_[(b_ >> 16) & 0xFu]) | (uint(r_[(b_ >> 20) & 0xFu]) << 8)        \
                   | (uint(r_[(b_ >> 24) & 0xFu]) << 16) | (uint(r_[b_ >> 28]) << 24);       \
    (out_u4_) = uint4(p0_, p1_, p2_, p3_);                                                   \
  } while (0)

const size_t total_chunks16 = size_t(TOTAL_ROWS) * (size_t(K) / 16u);
const size_t w_off16 = size_t(ROW_OFF) * (size_t(K) / 16u);
const size_t base16 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);

if (base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u < total_chunks16) {
  uint2 pw_cur = ((const device uint2*)W)[w_off16 + base16];
  uint m_cur;
  H4_LOAD_M_IDX(MS, w_off16 + base16, m_cur);
#pragma clang loop unroll(full)
  for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    const size_t idx16 = base16 + size_t(u) * 256u;
    uint2 pw_nxt = uint2(0u);
    uint m_nxt = 0u;
    if (u + 1u < CHUNKS16_PER_THREAD) {
      const size_t nxt16 = idx16 + 256u;
      pw_nxt = ((const device uint2*)W)[w_off16 + nxt16];
      H4_LOAD_M_IDX(MS, w_off16 + nxt16, m_nxt);
    }
    uint4 wr;
    H4_DECODE_PACK16(pw_cur, m_cur, wr);
    ((device uint4*)Q)[idx16] = wr;
    pw_cur = pw_nxt;
    m_cur = m_nxt;
  }
} else {
  for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    const size_t idx16 = base16 + size_t(u) * 256u;
    if (idx16 >= total_chunks16) break;
    const uint2 pw = ((const device uint2*)W)[w_off16 + idx16];
    uint m_idx;
    H4_LOAD_M_IDX(MS, w_off16 + idx16, m_idx);
    uint4 wr;
    H4_DECODE_PACK16(pw, m_idx, wr);
    ((device uint4*)Q)[idx16] = wr;
  }
}

#undef H4_LOAD_M_IDX
#undef H4_DECODE_PACK16

#else

#if defined(UNPACK_V4) && (UNPACK_V4 >= 1 && UNPACK_V4 <= 8)
static_assert(GROUP_SIZE == 16, "UNPACK_V4 requires GROUP_SIZE=16");
const uint lane = tid & 31u;
const size_t total_chunks16 = size_t(TOTAL_ROWS) * (size_t(K) / 16u);
const size_t w_off16 = size_t(ROW_OFF) * (size_t(K) / 16u);

#if UNPACK_V4 == 1 || UNPACK_V4 == 5 || UNPACK_V4 == 6 || UNPACK_V4 == 8
const uint lut_neg_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + (lane & 1u)];
const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];
#define H4_DECODE_V4_PACK16(pw_, m4_, out_u4_) \
  H4_DECODE_U2_REG_LUT((pw_), (m4_), lut_neg_lane, lut_pos_lane, (out_u4_))
#else
threadgroup ushort lut_u16[4096] __attribute__((aligned(16)));
{
  const uint lo_nib = tid & 0xFu;
  const uint hi_nib = tid >> 4;
#pragma clang loop unroll(full)
  for (uint m = 0u; m < 16u; ++m) {
    const uint base_m = m << 4;
    const uchar v0 = uchar(HINT4_LUT_G16[base_m | lo_nib]);
    const uchar v1 = uchar(HINT4_LUT_G16[base_m | hi_nib]);
    lut_u16[(m << 8) | tid] = ushort(v0) | (ushort(v1) << 8);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#define H4_DECODE_V4_PACK16(pw_, m4_, out_u4_)                                         \
  do {                                                                                 \
    const threadgroup ushort* t_ = lut_u16 + ((m4_) << 8);                             \
    const uint a_ = (pw_).x;                                                           \
    const uint b_ = (pw_).y;                                                           \
    const uint p0_ = uint(t_[a_ & 0xFFu]) | (uint(t_[(a_ >> 8) & 0xFFu]) << 16);      \
    const uint p1_ = uint(t_[(a_ >> 16) & 0xFFu]) | (uint(t_[a_ >> 24]) << 16);        \
    const uint p2_ = uint(t_[b_ & 0xFFu]) | (uint(t_[(b_ >> 8) & 0xFFu]) << 16);      \
    const uint p3_ = uint(t_[(b_ >> 16) & 0xFFu]) | (uint(t_[b_ >> 24]) << 16);        \
    (out_u4_) = uint4(p0_, p1_, p2_, p3_);                                             \
  } while (0)
#endif

#if UNPACK_V4 == 4 || UNPACK_V4 == 5 || UNPACK_V4 == 7 || UNPACK_V4 == 8
constexpr uint CHUNKS32_PER_THREAD = 16u;
const size_t total_pairs32 = total_chunks16 >> 1;
const size_t w_off_pair32 = w_off16 >> 1;
const size_t base_p32 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS32_PER_THREAD) + size_t(tid);
const size_t sg_base_p32 = base_p32 - size_t(lane);
const bool fast_full = (sg_base_p32 + size_t(CHUNKS32_PER_THREAD - 1u) * 256u + 31u) < total_pairs32;

if (fast_full) {
  uint4 pw_cur = ((const device uint4*)W)[w_off_pair32 + base_p32];
  uchar mb_cur = HINT4_MS_BYTE(MS, w_off_pair32 + base_p32);
#pragma clang loop unroll_count(4)
  for (uint u = 0u; u < CHUNKS32_PER_THREAD; ++u) {
    const size_t p32 = base_p32 + size_t(u) * 256u;
    uint4 pw_nxt = uint4(0u);
    uchar mb_nxt = 0u;
    if (u + 1u < CHUNKS32_PER_THREAD) {
      const size_t nxt_p32 = p32 + 256u;
      pw_nxt = ((const device uint4*)W)[w_off_pair32 + nxt_p32];
      mb_nxt = HINT4_MS_BYTE(MS, w_off_pair32 + nxt_p32);
    }
    const uint m4_0 = uint(mb_cur & 0xFu);
    const uint m4_1 = uint(mb_cur >> 4);
    uint4 wr0, wr1;
    H4_DECODE_V4_PACK16(pw_cur.xy, m4_0, wr0);
    H4_DECODE_V4_PACK16(pw_cur.zw, m4_1, wr1);
#if UNPACK_V4 == 7 || UNPACK_V4 == 8
    const ushort src_lo = ushort(lane >> 1);
    const ushort src_hi = ushort(16u + (lane >> 1));
    const bool pick_w1 = ((lane & 1u) != 0u);
    const uint4 q0_lo = uint4(simd_shuffle(wr0.x, src_lo), simd_shuffle(wr0.y, src_lo), simd_shuffle(wr0.z, src_lo), simd_shuffle(wr0.w, src_lo));
    const uint4 q1_lo = uint4(simd_shuffle(wr1.x, src_lo), simd_shuffle(wr1.y, src_lo), simd_shuffle(wr1.z, src_lo), simd_shuffle(wr1.w, src_lo));
    const uint4 q0_hi = uint4(simd_shuffle(wr0.x, src_hi), simd_shuffle(wr0.y, src_hi), simd_shuffle(wr0.z, src_hi), simd_shuffle(wr0.w, src_hi));
    const uint4 q1_hi = uint4(simd_shuffle(wr1.x, src_hi), simd_shuffle(wr1.y, src_hi), simd_shuffle(wr1.z, src_hi), simd_shuffle(wr1.w, src_hi));
    const size_t sg_q0 = (sg_base_p32 + size_t(u) * 256u) * 2u;
    ((device uint4*)Q)[sg_q0 + size_t(lane)] = pick_w1 ? q1_lo : q0_lo;
    ((device uint4*)Q)[sg_q0 + 32u + size_t(lane)] = pick_w1 ? q1_hi : q0_hi;
#else
    ((device uint4*)Q)[p32 * 2u] = wr0;
    ((device uint4*)Q)[p32 * 2u + 1u] = wr1;
#endif
    pw_cur = pw_nxt;
    mb_cur = mb_nxt;
  }
} else {
  // Keep all simdgroup lanes active (no early break) so UNPACK_V4=5/8 simd_shuffle remains uniform.
  for (uint u = 0u; u < CHUNKS32_PER_THREAD; ++u) {
    const size_t p32 = base_p32 + size_t(u) * 256u;
    const bool valid = (p32 < total_pairs32);
    const size_t g_p32 = w_off_pair32 + p32;
    const uint4 pw = valid ? ((const device uint4*)W)[g_p32] : uint4(0u);
    const uchar mb = valid ? HINT4_MS_BYTE(MS, g_p32) : 0u;
    const uint m4_0 = uint(mb & 0xFu);
    const uint m4_1 = uint(mb >> 4);
    uint4 wr0, wr1;
    H4_DECODE_V4_PACK16(pw.xy, m4_0, wr0);
    H4_DECODE_V4_PACK16(pw.zw, m4_1, wr1);
    if (valid) {
      ((device uint4*)Q)[p32 * 2u] = wr0;
      ((device uint4*)Q)[p32 * 2u + 1u] = wr1;
    }
  }
}
#else
#if UNPACK_V4 == 3 || UNPACK_V4 == 6
constexpr uint CHUNKS16_PER_THREAD = 32u;
#else
constexpr uint CHUNKS16_PER_THREAD = 8u;
#endif
const size_t base16 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);
const size_t sg_base16 = base16 - size_t(lane);
const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;

if (fast_full) {
  const ushort sg_half = ushort(lane >> 4);
  const uint m_sh = (lane & 15u) << 2;
  uint2 pw_cur = ((const device uint2*)W)[w_off16 + base16];
  const size_t m_word0 = (w_off16 + sg_base16) >> 4;
  uint2 mu_cur = (lane < 2u) ? as_type<uint2>(MS[m_word0 + lane]) : uint2(0u);
#if UNPACK_V4 == 3 || UNPACK_V4 == 6
#pragma clang loop unroll_count(4)
#else
#pragma clang loop unroll(full)
#endif
  for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    const size_t idx16 = base16 + size_t(u) * 256u;
    uint2 pw_nxt = uint2(0u);
    uint2 mu_nxt = uint2(0u);
    if (u + 1u < CHUNKS16_PER_THREAD) {
      const size_t nxt16 = idx16 + 256u;
      pw_nxt = ((const device uint2*)W)[w_off16 + nxt16];
      const size_t m_word_nxt = (w_off16 + sg_base16 + size_t(u + 1u) * 256u) >> 4;
      mu_nxt = (lane < 2u) ? as_type<uint2>(MS[m_word_nxt + lane]) : uint2(0u);
    }
    const uint2 mu_bcast = simd_shuffle(mu_cur, sg_half);
    const ulong m64 = as_type<ulong>(mu_bcast);
    const uint m4 = uint((m64 >> m_sh) & 0xFul);
    uint4 wr;
    H4_DECODE_V4_PACK16(pw_cur, m4, wr);
    ((device uint4*)Q)[idx16] = wr;
    pw_cur = pw_nxt;
    mu_cur = mu_nxt;
  }
} else {
  for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    const size_t idx16 = base16 + size_t(u) * 256u;
    const bool valid = (idx16 < total_chunks16);
    const size_t g_idx16 = w_off16 + idx16;
    const uint2 pw = valid ? ((const device uint2*)W)[g_idx16] : uint2(0u);
    const ulong m64 = valid ? MS[g_idx16 >> 4] : 0ul;
    const uint m4 = uint((m64 >> ((g_idx16 & 15u) << 2)) & 0xFul);
    uint4 wr;
    H4_DECODE_V4_PACK16(pw, m4, wr);
    if (valid) ((device uint4*)Q)[idx16] = wr;
  }
}
#endif
#undef H4_DECODE_V4_PACK16

#elif defined(UNPACK_V3) && (UNPACK_V3 == 1)
static_assert(GROUP_SIZE == 16, "UNPACK_V3 requires GROUP_SIZE=16");
threadgroup ushort lut_u16[4096] __attribute__((aligned(16)));
{
  const uint lo_nib = tid & 0xFu;
  const uint hi_nib = tid >> 4;
#pragma clang loop unroll(full)
  for (uint m = 0u; m < 16u; ++m) {
    const uint base_m = m << 4;
    const uchar v0 = uchar(HINT4_LUT_G16[base_m | lo_nib]);
    const uchar v1 = uchar(HINT4_LUT_G16[base_m | hi_nib]);
    lut_u16[(m << 8) | tid] = ushort(v0) | (ushort(v1) << 8);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#if defined(UNPACK_V3_SHUF) && (UNPACK_V3_SHUF == 1)
const uint lane = tid & 31u;
#elif defined(UNPACK_V3_TG_STAGE) && (UNPACK_V3_TG_STAGE == 1)
threadgroup uint4 q_tg[512] __attribute__((aligned(16)));
const uint sgid = tid >> 5;
const uint lane = tid & 31u;
const uint sg_tg = sgid * 64u;
#endif

#define H4_DECODE_PACK16_U16(pw_, m_idx_, out_u4_)                                         \
  do {                                                                                     \
    const threadgroup ushort* t_ = lut_u16 + ((m_idx_) << 8);                              \
    const uint a_ = (pw_).x;                                                               \
    const uint b_ = (pw_).y;                                                               \
    const uint p0_ = uint(t_[a_ & 0xFFu]) | (uint(t_[(a_ >> 8) & 0xFFu]) << 16);          \
    const uint p1_ = uint(t_[(a_ >> 16) & 0xFFu]) | (uint(t_[a_ >> 24]) << 16);            \
    const uint p2_ = uint(t_[b_ & 0xFFu]) | (uint(t_[(b_ >> 8) & 0xFFu]) << 16);          \
    const uint p3_ = uint(t_[(b_ >> 16) & 0xFFu]) | (uint(t_[b_ >> 24]) << 16);            \
    (out_u4_) = uint4(p0_, p1_, p2_, p3_);                                                 \
  } while (0)

#if defined(UNPACK_V3_SHUF) && (UNPACK_V3_SHUF == 1)
constexpr uint CHUNKS32_PER_THREAD = 8u;
#else
constexpr uint CHUNKS32_PER_THREAD = 4u;
#endif
const size_t total_chunks32 = size_t(TOTAL_ROWS) * (size_t(K) / 32u);
const size_t w_off32 = size_t(ROW_OFF) * (size_t(K) / 32u);
const size_t base32 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS32_PER_THREAD) + size_t(tid);
const uint ms_shift = (tid & 7u) << 3;
#if (defined(UNPACK_V3_SHUF) && (UNPACK_V3_SHUF == 1)) || (defined(UNPACK_V3_TG_STAGE) && (UNPACK_V3_TG_STAGE == 1))
const size_t sg_base32 = base32 - size_t(lane);
const bool fast_full = (sg_base32 + size_t(CHUNKS32_PER_THREAD - 1u) * 256u + 31u) < total_chunks32;
#else
const bool fast_full = (base32 + size_t(CHUNKS32_PER_THREAD - 1u) * 256u) < total_chunks32;
#endif

if (fast_full) {
  uint4 pw_cur = ((const device uint4*)W)[w_off32 + base32];
  uint mb_cur = uint((MS[(w_off32 + base32) >> 3] >> ms_shift) & 0xFFul);
#if defined(UNPACK_V3_SHUF) && (UNPACK_V3_SHUF == 1)
  const ushort src_lo = ushort(lane >> 1);
  const ushort src_hi = ushort(16u + (lane >> 1));
#endif
#pragma clang loop unroll(full)
  for (uint u = 0u; u < CHUNKS32_PER_THREAD; ++u) {
    const size_t idx32 = base32 + size_t(u) * 256u;
    uint4 pw_nxt = uint4(0u);
    uint mb_nxt = 0u;
    if (u + 1u < CHUNKS32_PER_THREAD) {
      const size_t nxt32 = idx32 + 256u;
      pw_nxt = ((const device uint4*)W)[w_off32 + nxt32];
      mb_nxt = uint((MS[(w_off32 + nxt32) >> 3] >> ms_shift) & 0xFFul);
    }
#if defined(UNPACK_V3_SHUF) && (UNPACK_V3_SHUF == 1)
    const uint4 pw_s0 = simd_shuffle(pw_cur, src_lo);
    const uint mb_s0 = simd_shuffle(mb_cur, src_lo);
    const uint4 pw_s1 = simd_shuffle(pw_cur, src_hi);
    const uint mb_s1 = simd_shuffle(mb_cur, src_hi);
    const uint2 pw_0 = ((lane & 1u) == 0u) ? pw_s0.xy : pw_s0.zw;
    const uint m_0 = ((lane & 1u) == 0u) ? (mb_s0 & 0xFu) : (mb_s0 >> 4);
    const uint2 pw_1 = ((lane & 1u) == 0u) ? pw_s1.xy : pw_s1.zw;
    const uint m_1 = ((lane & 1u) == 0u) ? (mb_s1 & 0xFu) : (mb_s1 >> 4);
    uint4 wr0, wr1;
    H4_DECODE_PACK16_U16(pw_0, m_0, wr0);
    H4_DECODE_PACK16_U16(pw_1, m_1, wr1);
    const size_t sg_q_base = (idx32 - size_t(lane)) * 2u;
    ((device uint4*)Q)[sg_q_base + size_t(lane)] = wr0;
    ((device uint4*)Q)[sg_q_base + 32u + size_t(lane)] = wr1;
#else
    uint4 wr0, wr1;
    H4_DECODE_PACK16_U16(pw_cur.xy, mb_cur & 0xFu, wr0);
    H4_DECODE_PACK16_U16(pw_cur.zw, mb_cur >> 4, wr1);
#if defined(UNPACK_V3_TG_STAGE) && (UNPACK_V3_TG_STAGE == 1)
    q_tg[sg_tg + lane * 2u] = wr0;
    q_tg[sg_tg + lane * 2u + 1u] = wr1;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 s0 = q_tg[sg_tg + lane];
    const uint4 s1 = q_tg[sg_tg + 32u + lane];
    const size_t sg_q_base = (idx32 - size_t(lane)) * 2u;
    ((device uint4*)Q)[sg_q_base + size_t(lane)] = s0;
    ((device uint4*)Q)[sg_q_base + 32u + size_t(lane)] = s1;
    if (u + 1u < CHUNKS32_PER_THREAD) simdgroup_barrier(mem_flags::mem_threadgroup);
#else
    ((device uint4*)Q)[idx32 * 2u] = wr0;
    ((device uint4*)Q)[idx32 * 2u + 1u] = wr1;
#endif
#endif
    pw_cur = pw_nxt;
    mb_cur = mb_nxt;
  }
} else {
  for (uint u = 0u; u < CHUNKS32_PER_THREAD; ++u) {
    const size_t idx32 = base32 + size_t(u) * 256u;
    if (idx32 >= total_chunks32) break;
    const uint4 pw = ((const device uint4*)W)[w_off32 + idx32];
    const uint mb = uint((MS[(w_off32 + idx32) >> 3] >> ms_shift) & 0xFFul);
    uint4 wr0, wr1;
    H4_DECODE_PACK16_U16(pw.xy, mb & 0xFu, wr0);
    H4_DECODE_PACK16_U16(pw.zw, mb >> 4, wr1);
    ((device uint4*)Q)[idx32 * 2u] = wr0;
    ((device uint4*)Q)[idx32 * 2u + 1u] = wr1;
  }
}
#undef H4_DECODE_PACK16_U16
#else

threadgroup uchar lut_u8[256] __attribute__((aligned(16)));
if (tid < 16u) {
  ((threadgroup uint4*)lut_u8)[tid] = ((const constant uint4*)((GROUP_SIZE == 16) ? HINT4_LUT_G16 : HINT4_LUT_G32))[tid];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#define H4_DECODE_PACK16(pw_, m_idx_, out_u4_)                                               \
  do {                                                                                       \
    const threadgroup uchar* r_ = lut_u8 + ((m_idx_) << 4);                                  \
    const uint a_ = (pw_).x;                                                                 \
    const uint b_ = (pw_).y;                                                                 \
    const uint p0_ = uint(r_[a_ & 0xFu]) | (uint(r_[(a_ >> 4) & 0xFu]) << 8)                 \
                   | (uint(r_[(a_ >> 8) & 0xFu]) << 16) | (uint(r_[(a_ >> 12) & 0xFu]) << 24); \
    const uint p1_ = uint(r_[(a_ >> 16) & 0xFu]) | (uint(r_[(a_ >> 20) & 0xFu]) << 8)        \
                   | (uint(r_[(a_ >> 24) & 0xFu]) << 16) | (uint(r_[a_ >> 28]) << 24);       \
    const uint p2_ = uint(r_[b_ & 0xFu]) | (uint(r_[(b_ >> 4) & 0xFu]) << 8)                 \
                   | (uint(r_[(b_ >> 8) & 0xFu]) << 16) | (uint(r_[(b_ >> 12) & 0xFu]) << 24); \
    const uint p3_ = uint(r_[(b_ >> 16) & 0xFu]) | (uint(r_[(b_ >> 20) & 0xFu]) << 8)        \
                   | (uint(r_[(b_ >> 24) & 0xFu]) << 16) | (uint(r_[b_ >> 28]) << 24);       \
    (out_u4_) = uint4(p0_, p1_, p2_, p3_);                                                   \
  } while (0)

if constexpr (GROUP_SIZE == 16) {
#if defined(UNPACK_V1) && (UNPACK_V1 == 1)
  constexpr uint CHUNKS16_PER_THREAD = 8u;
  const size_t total_chunks16 = size_t(TOTAL_ROWS) * (size_t(K) / 16u);
  const size_t w_off16 = size_t(ROW_OFF) * (size_t(K) / 16u);
  const size_t base16 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);

  if (base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u < total_chunks16) {
    uint2 pw_cur = ((const device uint2*)W)[w_off16 + base16];
    const uchar mb0_ = HINT4_MS_BYTE(MS, (w_off16 + base16) >> 1);
    uint m_cur = ((tid & 1u) == 0u) ? (uint(mb0_) & 0xFu) : (uint(mb0_) >> 4);
#pragma clang loop unroll(full)
    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
      const size_t idx16 = base16 + size_t(u) * 256u;
      uint2 pw_nxt = uint2(0u);
      uint m_nxt = 0u;
      if (u + 1u < CHUNKS16_PER_THREAD) {
        const size_t nxt16 = idx16 + 256u;
        pw_nxt = ((const device uint2*)W)[w_off16 + nxt16];
        const uchar mb_ = HINT4_MS_BYTE(MS, (w_off16 + nxt16) >> 1);
        m_nxt = ((tid & 1u) == 0u) ? (uint(mb_) & 0xFu) : (uint(mb_) >> 4);
      }
      uint4 wr;
      H4_DECODE_PACK16(pw_cur, m_cur, wr);
      ((device uint4*)Q)[idx16] = wr;
      pw_cur = pw_nxt;
      m_cur = m_nxt;
    }
  } else {
    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
      const size_t idx16 = base16 + size_t(u) * 256u;
      if (idx16 >= total_chunks16) break;
      const uint2 pw = ((const device uint2*)W)[w_off16 + idx16];
      const uchar mb_ = HINT4_MS_BYTE(MS, (w_off16 + idx16) >> 1);
      const uint m_idx = ((idx16 & 1u) == 0u) ? (uint(mb_) & 0xFu) : (uint(mb_) >> 4);
      uint4 wr;
      H4_DECODE_PACK16(pw, m_idx, wr);
      ((device uint4*)Q)[idx16] = wr;
    }
  }
#else
  constexpr uint CHUNKS32_PER_THREAD = 8u;
  const size_t total_chunks32 = size_t(TOTAL_ROWS) * (size_t(K) / 32u);
  const size_t w_off32 = size_t(ROW_OFF) * (size_t(K) / 32u);
  const size_t base32 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS32_PER_THREAD) + size_t(tid);
  const uint lane = tid & 31u;
  const size_t sg_base32 = base32 - size_t(lane);

  if ((sg_base32 + size_t(CHUNKS32_PER_THREAD - 1u) * 256u + 31u) < total_chunks32) {
    const ushort src_lo = ushort(lane >> 1);
    const ushort src_hi = ushort(16u + (lane >> 1));
    uint4 pw_cur = ((const device uint4*)W)[w_off32 + base32];
    uchar mb_cur = HINT4_MS_BYTE(MS, w_off32 + base32);
#pragma clang loop unroll(full)
    for (uint u = 0u; u < CHUNKS32_PER_THREAD; ++u) {
      const size_t idx32 = base32 + size_t(u) * 256u;
      uint4 pw_nxt = uint4(0u);
      uchar mb_nxt = 0u;
      if (u + 1u < CHUNKS32_PER_THREAD) {
        const size_t nxt32 = idx32 + 256u;
        pw_nxt = ((const device uint4*)W)[w_off32 + nxt32];
        mb_nxt = HINT4_MS_BYTE(MS, w_off32 + nxt32);
      }
      uint4 wr0, wr1;
      H4_DECODE_PACK16(pw_cur.xy, uint(mb_cur) & 0xFu, wr0);
      H4_DECODE_PACK16(pw_cur.zw, uint(mb_cur) >> 4, wr1);
      // Coalesce stride-2 stores across the 32-lane simdgroup (all shuffles before the ternary).
      const uint4 a0 = simd_shuffle(wr0, src_lo);
      const uint4 b0 = simd_shuffle(wr1, src_lo);
      const uint4 s0 = ((lane & 1u) == 0u) ? a0 : b0;
      const uint4 a1 = simd_shuffle(wr0, src_hi);
      const uint4 b1 = simd_shuffle(wr1, src_hi);
      const uint4 s1 = ((lane & 1u) == 0u) ? a1 : b1;
      const size_t sg_q_base = (idx32 - size_t(lane)) * 2u;
      ((device uint4*)Q)[sg_q_base + size_t(lane)] = s0;
      ((device uint4*)Q)[sg_q_base + 32u + size_t(lane)] = s1;
      pw_cur = pw_nxt;
      mb_cur = mb_nxt;
    }
  } else {
    for (uint u = 0u; u < CHUNKS32_PER_THREAD; ++u) {
      const size_t idx32 = base32 + size_t(u) * 256u;
      if (idx32 >= total_chunks32) break;
      const uint4 pw = ((const device uint4*)W)[w_off32 + idx32];
      const uchar mb = HINT4_MS_BYTE(MS, w_off32 + idx32);
      uint4 wr0, wr1;
      H4_DECODE_PACK16(pw.xy, uint(mb) & 0xFu, wr0);
      H4_DECODE_PACK16(pw.zw, uint(mb) >> 4, wr1);
      ((device uint4*)Q)[idx32 * 2u] = wr0;
      ((device uint4*)Q)[idx32 * 2u + 1u] = wr1;
    }
  }
#endif
} else {
  constexpr uint CHUNKS16_PER_THREAD = 8u;
  const size_t total_chunks16 = size_t(TOTAL_ROWS) * (size_t(K) / 16u);
  const size_t w_off16 = size_t(ROW_OFF) * (size_t(K) / 16u);
  const size_t base16 = size_t(threadgroup_position_in_grid.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);

  if (base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u < total_chunks16) {
    uint2 pw_cur = ((const device uint2*)W)[w_off16 + base16];
    const uchar mb0_ = HINT4_MS_BYTE(MS, (w_off16 + base16) >> 2);
    uint m_cur = ((base16 & 2u) == 0u) ? (uint(mb0_) & 0xFu) : (uint(mb0_) >> 4);
#pragma clang loop unroll(full)
    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
      const size_t idx16 = base16 + size_t(u) * 256u;
      uint2 pw_nxt = uint2(0u);
      uint m_nxt = 0u;
      if (u + 1u < CHUNKS16_PER_THREAD) {
        const size_t nxt16 = idx16 + 256u;
        pw_nxt = ((const device uint2*)W)[w_off16 + nxt16];
        const uchar mb_ = HINT4_MS_BYTE(MS, (w_off16 + nxt16) >> 2);
        m_nxt = ((nxt16 & 2u) == 0u) ? (uint(mb_) & 0xFu) : (uint(mb_) >> 4);
      }
      uint4 wr;
      H4_DECODE_PACK16(pw_cur, m_cur, wr);
      ((device uint4*)Q)[idx16] = wr;
      pw_cur = pw_nxt;
      m_cur = m_nxt;
    }
  } else {
    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
      const size_t idx16 = base16 + size_t(u) * 256u;
      if (idx16 >= total_chunks16) break;
      const uint2 pw = ((const device uint2*)W)[w_off16 + idx16];
      const uchar mb_ = HINT4_MS_BYTE(MS, (w_off16 + idx16) >> 2);
      const uint m_idx = ((idx16 & 2u) == 0u) ? (uint(mb_) & 0xFu) : (uint(mb_) >> 4);
      uint4 wr;
      H4_DECODE_PACK16(pw, m_idx, wr);
      ((device uint4*)Q)[idx16] = wr;
    }
  }
}

#undef H4_DECODE_PACK16
#endif
#endif

#if WITH_DEP != 0
if (tid == 0xFFFFFFFFu) ((device uchar*)Q)[0] = uchar(float(DEP[0]));
#endif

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
  const auto* ws_row0 = WS + ms_off0;
  const auto* ws_row1 = WS + ms_off1;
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
    const uchar m_idx0 = HINT4_MS_BYTE(MS, ms_off_u8_0 + size_t(g) * 16u + sub);
    const float ws0 = ws_row0[g];
    const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
    const uchar m_idx1 = HINT4_MS_BYTE(MS, ms_off_u8_1 + size_t(g) * 16u + sub);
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
    const auto* ws_row = WS + ms_off;
    float acc = 0.0f;
    for (int g = int(half_sg); g < nb; g += 2) {
      const uint k0 = uint(g) * 256u + sub * 16u;
      const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
      const uchar m_idx = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g) * 16u + sub);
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
const auto* ws_row = WS + ms_off;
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
  const uchar ma = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g_a) * 16u + sub);
  const uchar mb = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g_b) * 16u + sub);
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
  const uchar m_idx = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g) * 16u + sub);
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
  const uchar m_idx = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g) * 16u + lane);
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
    const ulong ma64 = ulong(MS[ms_off + g_a]);
    const ulong mb64 = ulong(MS[ms_off + g_b]);
    decode_hint4_g16_tg_f32_16(pw_a, ma64, sub, lut_tg, wa0, wa1, wa2, wa3);
    decode_hint4_g16_tg_f32_16(pw_b, mb64, sub, lut_tg, wb0, wb1, wb2, wb3);
  } else {
    const uint ma32 = uint(MS[ms_off + g_a]);
    const uint mb32 = uint(MS[ms_off + g_b]);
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
    const ulong m64 = ulong(MS[ms_off + g]);
    decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
  } else {
    const uint m32 = uint(MS[ms_off + g]);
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
    const ulong m64 = ulong(MS[ms_off + g]);
    decode_hint4_g16_tg_f32_16(pw, m64, lane, lut_tg, w0, w1, w2, w3);
  } else {
    const uint m32 = uint(MS[ms_off + g]);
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
static_assert(INLINE_ACT_ROT == 0 || (GROUP_SIZE == 16 && INTER == 512 && TOPK <= 8), "INLINE_ACT_ROT requires GROUP_SIZE=16, INTER=512, TOPK<=8");
static_assert(WITH_SHARED != 2 || ROWS_SG == 1, "WITH_SHARED==2 requires ROWS_SG=1");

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

#if INLINE_ACT_ROT != 0
#define H4_ACT_SPACE threadgroup
constexpr int ACT_TG_ROWS = (WITH_SHARED == 2 && TOPK < 4) ? 4 : TOPK;
threadgroup AT act_rot_tg[ACT_TG_ROWS * 512] __attribute__((aligned(16)));
#else
#define H4_ACT_SPACE device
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
#if INLINE_ACT_ROT != 0
if (int(sgid) < bm) {
  const size_t row_stride = (INLINE_ACT_ROT == 2) ? 1024u : 512u;
  const int s_row = M_TOK * TOPK + tok0 + int(sgid);
  H4_INLINE_ACT_ROT_512(ACT_ROT + size_t(s_row) * row_stride, act_rot_tg + size_t(sgid) * 512u, lane, INLINE_ACT_ROT);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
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
#else
if (int(sgid) < TOPK) {
  const size_t row_stride = (INLINE_ACT_ROT == 2) ? 1024u : 512u;
  const int pair_r = tok * TOPK + int(sgid);
  H4_INLINE_ACT_ROT_512(ACT_ROT + size_t(pair_r) * row_stride, act_rot_tg + size_t(sgid) * 512u, lane, INLINE_ACT_ROT);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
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
    const auto* ws_row0 = WS_DN + ms_off0;
    const auto* ws_row1 = WS_DN + ms_off1;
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
      const uchar m_idx0 = HINT4_MS_BYTE(MS_DN, ms_off_u8_0 + size_t(g) * 16u + sub);
      const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
      const uchar m_idx1 = HINT4_MS_BYTE(MS_DN, ms_off_u8_1 + size_t(g) * 16u + sub);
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
#if !(WITH_SHARED == 2 && INLINE_ACT_ROT != 0)
if (n >= K_OUT) return;
#endif

#if WITH_SHARED == 2
float sh_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
if (n < K_OUT) {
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
#if INLINE_ACT_ROT != 0
        const threadgroup AT* sx_ptr = act_rot_tg + size_t(b) * 512u + k0_s;
#else
        const int s_row = M_TOK * TOPK + tok0 + b;
        const device AT* sx_ptr = ACT_ROT + size_t(s_row) * size_t(INTER) + k0_s;
#endif
        const float4 x0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(sx_ptr));
        const float4 x1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(sx_ptr + 4u));
        const float4 x2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(sx_ptr + 8u));
        const float4 x3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(sx_ptr + 12u));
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
#if INLINE_ACT_ROT != 0
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(sgid) < TOPK) {
    const size_t row_stride = (INLINE_ACT_ROT == 2) ? 1024u : 512u;
    const int pair_r = tok * TOPK + int(sgid);
    H4_INLINE_ACT_ROT_512(ACT_ROT + size_t(pair_r) * row_stride, act_rot_tg + size_t(sgid) * 512u, lane, INLINE_ACT_ROT);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n < K_OUT) {
#endif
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
  uchar ma_cur = HINT4_MS_BYTE(MS_DN, ms_off_u8_cur_a + size_t(half_sg) * 16u + sub);
  uchar mb_cur = HINT4_MS_BYTE(MS_DN, ms_off_u8_cur_b + size_t(half_sg) * 16u + sub);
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
      ma_nxt = HINT4_MS_BYTE(MS_DN, ms_off_u8_nxt_a + size_t(half_sg) * 16u + sub);
      mb_nxt = HINT4_MS_BYTE(MS_DN, ms_off_u8_nxt_b + size_t(half_sg) * 16u + sub);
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
  const auto* ws_row = WS_DN + ms_off;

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
    const uchar m_idx = HINT4_MS_BYTE(MS_DN, ms_off_u8 + size_t(g) * 16u + sub);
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
#if INLINE_ACT_ROT != 0
  const threadgroup AT* x_ptr = act_rot_tg + size_t(t) * 512u;
#else
  const device AT* x_ptr = ACT_ROT + size_t(pair) * size_t(INTER);
#endif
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
      const ulong ma64 = ulong(MS_DN[ms_off + g_a]);
      const ulong mb64 = ulong(MS_DN[ms_off + g_b]);
      decode_hint4_g16_tg_f32_16(pw_a, ma64, sub, lut_tg, wa0, wa1, wa2, wa3);
      decode_hint4_g16_tg_f32_16(pw_b, mb64, sub, lut_tg, wb0, wb1, wb2, wb3);
    } else {
      const uint ma32 = uint(MS_DN[ms_off + g_a]);
      const uint mb32 = uint(MS_DN[ms_off + g_b]);
      decode_hint4_g32_tg_f32_16(pw_a, ma32, sub, lut_tg, wa0, wa1, wa2, wa3);
      decode_hint4_g32_tg_f32_16(pw_b, mb32, sub, lut_tg, wb0, wb1, wb2, wb3);
    }
    const float4 xa0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_a));
    const float4 xa1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_a + 4u));
    const float4 xa2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_a + 8u));
    const float4 xa3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_a + 12u));
    const float4 xb0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_b));
    const float4 xb1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_b + 4u));
    const float4 xb2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_b + 8u));
    const float4 xb3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0_b + 12u));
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
      const ulong m64 = ulong(MS_DN[ms_off + g]);
      decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = uint(MS_DN[ms_off + g]);
      decode_hint4_g32_tg_f32_16(pw, m32, sub, lut_tg, w0, w1, w2, w3);
    }
    const float4 x0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 12u));
    const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs256 * 2);
    const uint k0 = g * 256u + lane * 16u;
    const uint2 pw = *(const device uint2*)(w_row + (k0 >> 1));
    float4 w0, w1, w2, w3;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ulong(MS_DN[ms_off + g]);
      decode_hint4_g16_tg_f32_16(pw, m64, lane, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = uint(MS_DN[ms_off + g]);
      decode_hint4_g32_tg_f32_16(pw, m32, lane, lut_tg, w0, w1, w2, w3);
    }
    const float4 x0 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const H4_ACT_SPACE vec<AT, 4>*)(x_ptr + k0 + 12u));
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
#if INLINE_ACT_ROT != 0
  }
#endif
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
      const ulong m64 = ulong(MS[ms_row_off + size_t(g)]);
      decode_hint4_g16_tg_32_from_u64(pw0, m64, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g16_tg_32_from_u64(pw1, m64, chunk1, lut_i8, wr2, wr3);
    } else {
      const uint m32 = uint(MS[ms_row_off + size_t(g)]);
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
      const ulong m64 = ulong(MS[ms_row_off + size_t(g)]);
      decode_hint4_g16_tg_32_from_u64(pw0, m64, chunk0, lut_i8, wr0, wr1);
      decode_hint4_g16_tg_32_from_u64(pw1, m64, chunk1, lut_i8, wr2, wr3);
    } else {
      const uint m32 = uint(MS[ms_row_off + size_t(g)]);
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
      const ulong m64 = ulong(MS_GU[ms_g_off + size_t(g)]);
      decode_hint4_g16_32_from_u64(pw0, m64, chunk0, wr0, wr1);
      decode_hint4_g16_32_from_u64(pw1, m64, chunk1, wr2, wr3);
    } else {
      const uint m32 = uint(MS_GU[ms_g_off + size_t(g)]);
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
      const ulong m64 = ulong(MS_GU[ms_u_off + size_t(g)]);
      decode_hint4_g16_32_from_u64(pw0, m64, chunk0, wr0, wr1);
      decode_hint4_g16_32_from_u64(pw1, m64, chunk1, wr2, wr3);
    } else {
      const uint m32 = uint(MS_GU[ms_u_off + size_t(g)]);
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
const auto* ws_row = WS + ms_off;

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
    uchar m_cur = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(half_sg) * 16u + sub);
    for (int step = 0; step < n_pairs; ++step) {
      uint2 pw_nxt = uint2(0);
      float ws_nxt = 0.0f;
      uchar m_nxt = 0u;
      if (step + 1 < n_pairs) {
        const uint g_nxt = uint(step + 1) * 2u + half_sg;
        const uint k_nxt = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
        pw_nxt = *(const device uint2*)(w_row + (k_nxt >> 1));
        ws_nxt = ws_row[g_nxt];
        m_nxt = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g_nxt) * 16u + sub);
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
    const uchar m_idx = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g) * 16u + sub);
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
      const ulong m64 = ulong(MS[ms_off + g]);
      decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = uint(MS[ms_off + g]);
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
      const ulong m64 = ulong(MS[ms_off + g]);
      decode_hint4_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
    } else {
      const uint m32 = uint(MS[ms_off + g]);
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
  const uchar ma = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g_a) * 16u + sub);
  const uchar mb = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g_b) * 16u + sub);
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
  const uchar m_idx = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g) * 16u + sub);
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
  const uchar m_idx = HINT4_MS_BYTE(MS, ms_off_u8 + size_t(g) * 16u + sub);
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
    const ulong m64 = ulong(MS[ms_off + g]);
    decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
  } else {
    const uint m32 = uint(MS[ms_off + g]);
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
    const ulong m64 = ulong(MS[ms_off + g]);
    decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
  } else {
    const uint m32 = uint(MS[ms_off + g]);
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
    const uchar ma = HINT4_MS_BYTE(MS_DN, ms_off_u8_a + size_t(half_sg) * 16u + sub);
    const uchar mb = HINT4_MS_BYTE(MS_DN, ms_off_u8_b + size_t(half_sg) * 16u + sub);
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
    const uchar m_idx = HINT4_MS_BYTE(MS_DN, ms_off_u8 + size_t(g) * 16u + sub);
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
      const ulong m64 = ulong(MS_DN[ms_off + g]);
      decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
    } else {
      const uint m32 = uint(MS_DN[ms_off + g]);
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
      const ulong m64 = ulong(MS_DN[ms_off + g]);
      decode_hint4_g16_tg_i8_16(pw, m64, sub, lut_i8, wc0, wc1, wc2, wc3);
    } else {
      const uint m32 = uint(MS_DN[ms_off + g]);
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
const auto* ws_row_g = WS + ms_off_g;
const auto* ws_row_u = WS + ms_off_u;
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
  const uchar mg = HINT4_MS_BYTE(MS, ms_off_u8_g + size_t(g) * 16u + sub);
  const float wsg = ws_row_g[g];
  const uint2 pw_u = *(const device uint2*)(w_row_u + (k0 >> 1));
  const uchar mu = HINT4_MS_BYTE(MS, ms_off_u8_u + size_t(g) * 16u + sub);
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

#ifndef PAIR_S1_MODE
#define PAIR_S1_MODE 1
#endif

using namespace mpp::tensor_ops;
constexpr int BM = 128;
constexpr int BN = (PAIR_S1_MODE == 0) ? 128 : 64;
constexpr int NSG = (PAIR_S1_MODE != 0) ? 8 : 16;
constexpr int NT = 32 * NSG;
constexpr int FG = 256;
constexpr int KG = K / FG;
constexpr int CAP = (BM * BN) / NT;
constexpr int AK = 64;
constexpr int NSL = K / AK;
constexpr int OT_ROWS = (PAIR_S1_MODE != 0) ? 8 : 16;
constexpr int NUM_N_PASSES = 256 / BN;
constexpr float FLOOR_S = 1e-20f;
static_assert(K >= FG && (K % FG) == 0 && INTER >= FG && (INTER % FG) == 0, "invalid Stage-1 PairM shapes");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");
static_assert(HINT4_N_LUT == 16 || HINT4_N_LUT == 256, "HINT4_N_LUT must be 16 or 256");
static_assert(HINT4_N_LUT != 256 || GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");
static_assert(PAIR_S1_MODE == 0 || PAIR_S1_MODE == 1 || PAIR_S1_MODE == 2, "PAIR_S1_MODE must be 0, 1, or 2");

constexpr bool DIRECT_X = (MAP == 0);
constexpr bool SINGLE_K_LOOP = (PAIR_S1_MODE == 1) && DIRECT_X;
constexpr int C_A = DIRECT_X ? 0 : (BM * AK);
constexpr int C_W = SINGLE_K_LOOP ? (2 * BN * AK) : (BN * AK);
constexpr int C_SC = SINGLE_K_LOOP ? ((BM + 2 * BN) * 4) : ((BM + BN) * 4);
constexpr int LUT_COMP_BYTES = (HINT4_N_LUT == 256) ? 4096 : 256;
constexpr int COMP_BYTES = C_A + C_W + C_SC + LUT_COMP_BYTES;
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int SMEM = COMP_BYTES > OT_BYTES ? COMP_BYTES : OT_BYTES;

static_assert(HINT4_N_LUT != 16 || PAIR_S1_MODE != 1 || SMEM <= 16384, "Stage-1 PairM Mode 1 N_LUT=16 SMEM must be <= 16384 B");
static_assert(HINT4_N_LUT != 16 || PAIR_S1_MODE != 2 || SMEM <= 16384, "Stage-1 PairM Mode 2 N_LUT=16 SMEM must be <= 16384 B");
static_assert(HINT4_N_LUT != 16 || PAIR_S1_MODE != 0 || MAP != 0 || SMEM <= 16384, "Stage-1 PairM Mode 0 DIRECT_X N_LUT=16 SMEM must be <= 16384 B");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
threadgroup int8_t* lut_tg = (threadgroup int8_t*)(smem + C_A + C_W + C_SC);
if (tid < 256u) {
#if HINT4_N_LUT == 256
  ((threadgroup uint4*)lut_tg)[tid] = ((const constant uint4*)HINT4_LUT_G16_M8)[tid];
#else
  lut_tg[tid] = (GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid];
#endif
}
#if HINT4_N_LUT == 256
if constexpr (NT == 256) {
  // All 256 threads load 1 uint4 each = 4096 B above; barrier syncs the full LUT.
}
#endif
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
threadgroup int8_t* wbuf_g = (threadgroup int8_t*)(smem + C_A);
threadgroup int8_t* wbuf_u = wbuf_g + BN * AK;
threadgroup float* xs_t = (threadgroup float*)(wbuf_g + C_W);
threadgroup float* ws_g_t = xs_t + BM;
threadgroup float* ws_u_t = ws_g_t + BN;

constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
using a_tg_tensor = tensor<threadgroup int8_t, extents<int, AK, BM>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, AK, BN>, tensor_inline>;
w_tensor sWg(wbuf_g, extents<int, AK, BN>(), array<int, 2>({1, AK}));

const size_t xs_rows = size_t(XS_shape[1]);
const int s_row_s = (tid < 64u)
    ? (row_start0 + min(int(tid), cnt0 - 1))
    : (has_p1 ? (row_start1 + min(int(tid) - 64, cnt1 - 1)) : row_start0);
const size_t x_row_s = (MAP != 0) ? size_t(RMAP[s_row_s]) : size_t(s_row_s);

float sw0[CAP];
float sw1[CAP];
float sw2[CAP];
float acc_g[CAP];
float acc_u[CAP];
bool hover = false;

if constexpr (DIRECT_X) {
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
      (device int8_t*)XQ + size_t(row_start0) * size_t(K),
      dextents<int32_t, 2>(K, active_rows),
      array<int32_t, 2>({1, K}));
  auto cT = op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK, BM>(0, 0)), w_tensor, int>();
  const ulong hm = tnx_held_mask<CAP>(cT, hover);
  const bool hfull = (hm == TNX_FULL_MASK(CAP));

  if constexpr (SINGLE_K_LOOP) {
    w_tensor sWu(wbuf_u, extents<int, AK, BN>(), array<int, 2>({1, AK}));
    auto cT_u = op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<AK, BM>(0, 0)), w_tensor, int>();
    const uint w_is_up = tid >> 7;
    const uint w_loc = tid & 127u;
    const uint rw = w_loc >> 1;
    const uint hw = w_loc & 1u;
    threadgroup uint4* wdst = (threadgroup uint4*)(((w_is_up != 0u) ? wbuf_u : wbuf_g) + rw * uint(AK) + hw * 32u);

    #pragma clang loop unroll(full)
    for (int p_idx = 0; p_idx < NUM_N_PASSES; ++p_idx) {
      const int n_gate = n_base + p_idx * BN;
      const size_t row_w_g = size_t(ex) * size_t(2 * INTER) + size_t(w_is_up * uint(INTER) + uint(n_gate) + rw);
      const device uchar* wsrc = W_GU + row_w_g * size_t(K / 2) + size_t(hw) * 16u;
      const size_t ms_u16_off = row_w_g * size_t(K / 32);
      const size_t ms_g_off = row_w_g * size_t(KG);

      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
      }

      for (int sl = 0; sl < NSL; ++sl) {
        const int g = sl >> 2;
        if (tid < 256u) {
          const uint4 pw = *(const device uint4*)(wsrc + size_t(sl * 32));
          uint4 wr0, wr1;
#if HINT4_N_LUT == 256
          const ushort m_pair = ((const device ushort*)MS_GU)[ms_u16_off + size_t(sl) * 2u + size_t(hw)];
          decode_hint4_g16_m8_tg_32(pw, m_pair, lut_tg, wr0, wr1);
#else
          const uint chunk32 = ((uint(sl) & 3u) << 1) | hw;
          if constexpr (GROUP_SIZE == 16) {
            const ulong m64 = ulong(MS_GU[ms_g_off + size_t(g)]);
            decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_tg, wr0, wr1);
          } else {
            const uint m32 = uint(MS_GU[ms_g_off + size_t(g)]);
            decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_tg, wr0, wr1);
          }
#endif
          wdst[0] = wr0;
          wdst[1] = wr1;
        }
        if ((sl & 3) == 0) {
          if (tid < uint(BM)) {
            xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
          }
          if (tid < uint(2 * BN)) {
            const int sc_up = int(tid) / BN;
            const int sc_c = int(tid) % BN;
            const float wsv = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(sc_up * INTER + n_gate + sc_c)) * size_t(KG) + size_t(g)];
            if (sc_up == 0) ws_g_t[sc_c] = wsv;
            else ws_u_t[sc_c] = wsv;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tX.template slice<AK, BM>(sl * AK, 0);
        if ((sl & 3) == 0) {
          op_m.run(sA, sWg, cT);
          op_m.run(sA, sWu, cT_u);
        } else {
          op_a.run(sA, sWg, cT);
          op_a.run(sA, sWu, cT_u);
          if ((sl & 3) == 3) {
            if (hfull) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < CAP; ++i) {
                const auto ids = cT.get_multidimensional_index(i);
                const float xsv = xs_t[int(ids[1])];
                const int col_c = int(ids[0]);
                acc_g[i] = metal::fma(float(cT[i]), xsv * ws_g_t[col_c], acc_g[i]);
                acc_u[i] = metal::fma(float(cT_u[i]), xsv * ws_u_t[col_c], acc_u[i]);
              }
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN_V(hm, CAP, i) {
                const auto ids = cT.get_multidimensional_index(i);
                const float xsv = xs_t[int(ids[1])];
                const int col_c = int(ids[0]);
                acc_g[i] = metal::fma(float(cT[i]), xsv * ws_g_t[col_c], acc_g[i]);
                acc_u[i] = metal::fma(float(cT_u[i]), xsv * ws_u_t[col_c], acc_u[i]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      if (p_idx == 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          sw0[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      } else if (p_idx == 1) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          sw1[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      } else if (p_idx == 2) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          sw2[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          acc_g[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      }
    }
  } else {
    const uint rw = tid >> 1;
    const uint hw = tid & 1u;
    threadgroup uint4* wdst = (threadgroup uint4*)(wbuf_g + rw * uint(AK) + hw * 32u);

    #pragma clang loop unroll(full)
    for (int p_idx = 0; p_idx < NUM_N_PASSES; ++p_idx) {
      const int n_gate = n_base + p_idx * BN;
      const int n_up = INTER + n_gate;
      const device uchar* wsrc_g = W_GU + (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(K / 2) + size_t(hw) * 16u;
      const device uchar* wsrc_u = wsrc_g + size_t(INTER) * size_t(K / 2);
      const size_t ms_g_u16_off = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(K / 32);
      const size_t ms_u_u16_off = ms_g_u16_off + size_t(INTER) * size_t(K / 32);
      const size_t ms_g_off = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(KG);
      const size_t ms_u_off = ms_g_off + size_t(INTER) * size_t(KG);

      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
      }

      // Pass 1: Gate
      for (int sl = 0; sl < NSL; ++sl) {
        const int g = sl >> 2;
        if (tid < uint(2 * BN)) {
          const uint4 pw = *(const device uint4*)(wsrc_g + size_t(sl * 32));
          uint4 wr0, wr1;
#if HINT4_N_LUT == 256
          const ushort m_pair = ((const device ushort*)MS_GU)[ms_g_u16_off + size_t(sl) * 2u + size_t(hw)];
          decode_hint4_g16_m8_tg_32(pw, m_pair, lut_tg, wr0, wr1);
#else
          const uint chunk32 = ((uint(sl) & 3u) << 1) | hw;
          if constexpr (GROUP_SIZE == 16) {
            const ulong m64 = ulong(MS_GU[ms_g_off + size_t(g)]);
            decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_tg, wr0, wr1);
          } else {
            const uint m32 = uint(MS_GU[ms_g_off + size_t(g)]);
            decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_tg, wr0, wr1);
          }
#endif
          wdst[0] = wr0;
          wdst[1] = wr1;
        }
        if ((sl & 3) == 0) {
          if (tid < uint(BM)) xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
          if (tid < uint(BN)) ws_g_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(tid))) * size_t(KG) + size_t(g)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tX.template slice<AK, BM>(sl * AK, 0);
        if ((sl & 3) == 0) {
          op_m.run(sA, sWg, cT);
        } else {
          op_a.run(sA, sWg, cT);
          if ((sl & 3) == 3) {
            if (hfull) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < CAP; ++i) {
                const auto ids = cT.get_multidimensional_index(i);
                acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_g[i]);
              }
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN_V(hm, CAP, i) {
                const auto ids = cT.get_multidimensional_index(i);
                acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_g[i]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Pass 2: Up
      for (int sl = 0; sl < NSL; ++sl) {
        const int g = sl >> 2;
        if (tid < uint(2 * BN)) {
          const uint4 pw = *(const device uint4*)(wsrc_u + size_t(sl * 32));
          uint4 wr0, wr1;
#if HINT4_N_LUT == 256
          const ushort m_pair = ((const device ushort*)MS_GU)[ms_u_u16_off + size_t(sl) * 2u + size_t(hw)];
          decode_hint4_g16_m8_tg_32(pw, m_pair, lut_tg, wr0, wr1);
#else
          const uint chunk32 = ((uint(sl) & 3u) << 1) | hw;
          if constexpr (GROUP_SIZE == 16) {
            const ulong m64 = ulong(MS_GU[ms_u_off + size_t(g)]);
            decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_tg, wr0, wr1);
          } else {
            const uint m32 = uint(MS_GU[ms_u_off + size_t(g)]);
            decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_tg, wr0, wr1);
          }
#endif
          wdst[0] = wr0;
          wdst[1] = wr1;
        }
        if ((sl & 3) == 0) {
          if (tid < uint(BM)) xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
          if (tid < uint(BN)) ws_g_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_up + int(tid))) * size_t(KG) + size_t(g)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tX.template slice<AK, BM>(sl * AK, 0);
        if ((sl & 3) == 0) {
          op_m.run(sA, sWg, cT);
        } else {
          op_a.run(sA, sWg, cT);
          if ((sl & 3) == 3) {
            if (hfull) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < CAP; ++i) {
                const auto ids = cT.get_multidimensional_index(i);
                acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_u[i]);
              }
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN_V(hm, CAP, i) {
                const auto ids = cT.get_multidimensional_index(i);
                acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_u[i]);
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      if constexpr (NUM_N_PASSES == 2) {
        if (p_idx == 0) {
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
      } else {
        if (p_idx == 0) {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float g_val = acc_g[i];
            sw0[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
          }
        } else if (p_idx == 1) {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float g_val = acc_g[i];
            sw1[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
          }
        } else if (p_idx == 2) {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float g_val = acc_g[i];
            sw2[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float g_val = acc_g[i];
            acc_g[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
          }
        }
      }
    }
  }

  threadgroup float* ot = (threadgroup float*)smem;
  const size_t total_pairs = size_t(XQ_shape[0]);
  for (int h = 0; h < BM / OT_ROWS; ++h) {
    if (OT_ROWS * h >= active_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) {
          if constexpr (NUM_N_PASSES == 2) {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
          } else {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 64 + int(ids[0])] = sw1[i];
            ot[r * 256 + 128 + int(ids[0])] = sw2[i];
            ot[r * 256 + 192 + int(ids[0])] = acc_g[i];
          }
        }
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) {
          if constexpr (NUM_N_PASSES == 2) {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
          } else {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 64 + int(ids[0])] = sw1[i];
            ot[r * 256 + 128 + int(ids[0])] = sw2[i];
            ot[r * 256 + 192 + int(ids[0])] = acc_g[i];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = OT_ROWS * h + int(sgid);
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
} else {
  a_tg_tensor sA(abuf, extents<int, AK, BM>(), array<int, 2>({1, AK}));
  auto cT = op_m.template get_destination_cooperative_tensor<a_tg_tensor, w_tensor, int>();
  const ulong hm = tnx_held_mask<CAP>(cT, hover);
  const bool hfull = (hm == TNX_FULL_MASK(CAP));

  const uint ca = tid & 3u;
  const uint ra0 = tid >> 2;
  const int s_row_a0 = (ra0 < 64u)
      ? (row_start0 + min(int(ra0), cnt0 - 1))
      : (has_p1 ? (row_start1 + min(int(ra0) - 64, cnt1 - 1)) : row_start0);
  const size_t a_row0 = size_t(RMAP[s_row_a0]);
  const device uint4* asrc0 = (const device uint4*)(XQ + a_row0 * size_t(K) + size_t(ca) * 16u);
  threadgroup uint4* adst0 = (threadgroup uint4*)(abuf + ra0 * uint(AK) + ca * 16u);

  const int s_row_a1 = has_p1 ? (row_start1 + min(int(ra0), cnt1 - 1)) : row_start0;
  const size_t a_row1 = size_t(RMAP[s_row_a1]);
  const device uint4* asrc1 = (const device uint4*)(XQ + a_row1 * size_t(K) + size_t(ca) * 16u);
  threadgroup uint4* adst1 = (threadgroup uint4*)(abuf + (ra0 + 64u) * uint(AK) + ca * 16u);

  const uint rw = tid >> 1;
  const uint hw = tid & 1u;
  threadgroup uint4* wdst = (threadgroup uint4*)(wbuf_g + rw * uint(AK) + hw * 32u);

  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < NUM_N_PASSES; ++p_idx) {
    const int n_gate = n_base + p_idx * BN;
    const int n_up = INTER + n_gate;
    const device uchar* wsrc_g = W_GU + (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(K / 2) + size_t(hw) * 16u;
    const device uchar* wsrc_u = wsrc_g + size_t(INTER) * size_t(K / 2);
    const size_t ms_g_u16_off = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(K / 32);
    const size_t ms_u_u16_off = ms_g_u16_off + size_t(INTER) * size_t(K / 32);
    const size_t ms_g_off = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(rw))) * size_t(KG);
    const size_t ms_u_off = ms_g_off + size_t(INTER) * size_t(KG);

    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      acc_g[i] = 0.0f;
      acc_u[i] = 0.0f;
    }

    // Pass 1: Gate
    for (int sl = 0; sl < NSL; ++sl) {
      const int g = sl >> 2;
      adst0[0] = asrc0[sl * 4];
      if constexpr (NT == 256) {
        adst1[0] = asrc1[sl * 4];
      }

      if (tid < uint(2 * BN)) {
        const uint4 pw = *(const device uint4*)(wsrc_g + size_t(sl * 32));
        uint4 wr0, wr1;
#if HINT4_N_LUT == 256
        const ushort m_pair = ((const device ushort*)MS_GU)[ms_g_u16_off + size_t(sl) * 2u + size_t(hw)];
        decode_hint4_g16_m8_tg_32(pw, m_pair, lut_tg, wr0, wr1);
#else
        const uint chunk32 = ((uint(sl) & 3u) << 1) | hw;
        if constexpr (GROUP_SIZE == 16) {
          const ulong m64 = ulong(MS_GU[ms_g_off + size_t(g)]);
          decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_tg, wr0, wr1);
        } else {
          const uint m32 = uint(MS_GU[ms_g_off + size_t(g)]);
          decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_tg, wr0, wr1);
        }
#endif
        wdst[0] = wr0;
        wdst[1] = wr1;
      }

      if ((sl & 3) == 0) {
        if (tid < uint(BM)) xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
        if (tid < uint(BN)) ws_g_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_gate + int(tid))) * size_t(KG) + size_t(g)];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if ((sl & 3) == 0) {
        op_m.run(sA, sWg, cT);
      } else {
        op_a.run(sA, sWg, cT);
        if ((sl & 3) == 3) {
          if (hfull) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
              const auto ids = cT.get_multidimensional_index(i);
              acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_g[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, i) {
              const auto ids = cT.get_multidimensional_index(i);
              acc_g[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_g[i]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: Up
    for (int sl = 0; sl < NSL; ++sl) {
      const int g = sl >> 2;
      adst0[0] = asrc0[sl * 4];
      if constexpr (NT == 256) {
        adst1[0] = asrc1[sl * 4];
      }

      if (tid < uint(2 * BN)) {
        const uint4 pw = *(const device uint4*)(wsrc_u + size_t(sl * 32));
        uint4 wr0, wr1;
#if HINT4_N_LUT == 256
        const ushort m_pair = ((const device ushort*)MS_GU)[ms_u_u16_off + size_t(sl) * 2u + size_t(hw)];
        decode_hint4_g16_m8_tg_32(pw, m_pair, lut_tg, wr0, wr1);
#else
        const uint chunk32 = ((uint(sl) & 3u) << 1) | hw;
        if constexpr (GROUP_SIZE == 16) {
          const ulong m64 = ulong(MS_GU[ms_u_off + size_t(g)]);
          decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_tg, wr0, wr1);
        } else {
          const uint m32 = uint(MS_GU[ms_u_off + size_t(g)]);
          decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_tg, wr0, wr1);
        }
#endif
        wdst[0] = wr0;
        wdst[1] = wr1;
      }

      if ((sl & 3) == 0) {
        if (tid < uint(BM)) xs_t[tid] = XS[size_t(g) * xs_rows + x_row_s];
        if (tid < uint(BN)) ws_g_t[tid] = WS_GU[(size_t(ex) * size_t(2 * INTER) + size_t(n_up + int(tid))) * size_t(KG) + size_t(g)];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if ((sl & 3) == 0) {
        op_m.run(sA, sWg, cT);
      } else {
        op_a.run(sA, sWg, cT);
        if ((sl & 3) == 3) {
          if (hfull) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
              const auto ids = cT.get_multidimensional_index(i);
              acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_u[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, i) {
              const auto ids = cT.get_multidimensional_index(i);
              acc_u[i] = metal::fma(float(cT[i]), xs_t[int(ids[1])] * ws_g_t[int(ids[0])], acc_u[i]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (NUM_N_PASSES == 2) {
      if (p_idx == 0) {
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
    } else {
      if (p_idx == 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          sw0[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      } else if (p_idx == 1) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          sw1[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      } else if (p_idx == 2) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          sw2[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float g_val = acc_g[i];
          acc_g[i] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i]);
        }
      }
    }
  }

  threadgroup float* ot = (threadgroup float*)smem;
  const size_t total_pairs = size_t(RMAP_shape[0]);
  for (int h = 0; h < BM / OT_ROWS; ++h) {
    if (OT_ROWS * h >= active_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) {
          if constexpr (NUM_N_PASSES == 2) {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
          } else {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 64 + int(ids[0])] = sw1[i];
            ot[r * 256 + 128 + int(ids[0])] = sw2[i];
            ot[r * 256 + 192 + int(ids[0])] = acc_g[i];
          }
        }
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) {
        const auto ids = cT.get_multidimensional_index(i);
        const int r = int(ids[1]) - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) {
          if constexpr (NUM_N_PASSES == 2) {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 128 + int(ids[0])] = acc_g[i];
          } else {
            ot[r * 256 + int(ids[0])] = sw0[i];
            ot[r * 256 + 64 + int(ids[0])] = sw1[i];
            ot[r * 256 + 128 + int(ids[0])] = sw2[i];
            ot[r * 256 + 192 + int(ids[0])] = acc_g[i];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = OT_ROWS * h + int(sgid);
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
}

#elif HINT4_MOE_MODE == 12

using namespace mpp::tensor_ops;
constexpr int BM = 128, BN = 128, NSG = 16, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT, OTP = BN + 4;
constexpr int AK = (HINT4_N_LUT == 16) ? 64 : 128;
constexpr int NSL = K / AK;
constexpr int OT_ROWS = (HINT4_N_LUT == 16) ? 16 : 32;
static_assert(K >= FG && (K % FG) == 0, "K must be a multiple of 256");
static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32, "GROUP_SIZE must be 16 or 32");
static_assert(HINT4_N_LUT == 16 || HINT4_N_LUT == 256, "HINT4_N_LUT must be 16 or 256");
static_assert(HINT4_N_LUT != 256 || GROUP_SIZE == 16, "N_LUT=256 requires GROUP_SIZE=16");

constexpr bool PRELOAD_ALL_SC = (HINT4_N_LUT == 16) ? (KG <= 4) : (KG <= 8);
constexpr int C_W = BN * AK;
constexpr int C_SC = PRELOAD_ALL_SC ? ((BM + BN) * KG * 4) : ((BM + BN) * 4);
constexpr int LUT_COMP_BYTES = (HINT4_N_LUT == 256) ? 4096 : 256;
constexpr int OT_BYTES = OT_ROWS * OTP * 4;
constexpr int EP_META = BM * 8;
constexpr int EP_BYTES = OT_BYTES + EP_META;
constexpr int COMP_BYTES = C_W + C_SC + LUT_COMP_BYTES;
constexpr int SMEM = COMP_BYTES > EP_BYTES ? COMP_BYTES : EP_BYTES;
static_assert(HINT4_N_LUT != 16 || SMEM <= 16384, "Stage-2 PairM N_LUT=16 SMEM must be <= 16384 B");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
threadgroup int8_t* lut_tg = (threadgroup int8_t*)(smem + C_W + C_SC);
if (tid < 256u) {
#if HINT4_N_LUT == 256
  ((threadgroup uint4*)lut_tg)[tid] = ((const constant uint4*)HINT4_LUT_G16_M8)[tid];
#else
  lut_tg[tid] = (GROUP_SIZE == 16) ? HINT4_LUT_G16[tid] : HINT4_LUT_G32[tid];
#endif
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
constexpr uint W_SUB_SHIFT = (AK == 64) ? 1u : 2u;
constexpr uint W_SUB_MASK = (1u << W_SUB_SHIFT) - 1u;
constexpr uint W_DECODE_THREADS = uint(BN) << W_SUB_SHIFT;
const uint r_w = tid >> W_SUB_SHIFT;
const uint q_w = tid & W_SUB_MASK;
const int r_w_live = min(int(r_w), n_live - 1);
const device uchar* wsrc = W + (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(K / 2) + size_t(q_w) * 16u;
const size_t ms_u16_off = (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(K / 32);
const size_t ms_row_off = (size_t(ex) * size_t(N) + size_t(n0 + r_w_live)) * size_t(KG);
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

constexpr int SL_PER_FG = FG / AK;
constexpr int SL_MASK = SL_PER_FG - 1;
constexpr int SL_SHIFT = (AK == 64) ? 2 : 1;

for (int sl = 0; sl < NSL; ++sl) {
  const int g = sl >> SL_SHIFT;
  if (tid < W_DECODE_THREADS) {
    const uint4 pw = *(const device uint4*)(wsrc + size_t(sl * (AK / 2)));
    uint4 wr0, wr1;
#if HINT4_N_LUT == 256
    const ushort m_pair = ((const device ushort*)MS)[ms_u16_off + size_t(sl) * size_t(SL_PER_FG == 2 ? 4 : 2) + size_t(q_w)];
    decode_hint4_g16_m8_tg_32(pw, m_pair, lut_tg, wr0, wr1);
#else
    const uint chunk32 = (uint(sl & SL_MASK) << W_SUB_SHIFT) | q_w;
    if constexpr (GROUP_SIZE == 16) {
      const ulong m64 = ulong(MS[ms_row_off + size_t(g)]);
      decode_hint4_g16_tg_32_from_u64(pw, m64, chunk32, lut_tg, wr0, wr1);
    } else {
      const uint m32 = uint(MS[ms_row_off + size_t(g)]);
      decode_hint4_g32_tg_32_from_u32(pw, m32, chunk32, lut_tg, wr0, wr1);
    }
#endif
    wdst[0] = wr0;
    wdst[1] = wr1;
  }

  if constexpr (!PRELOAD_ALL_SC) {
    if ((sl & SL_MASK) == 0) {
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
  if ((sl & SL_MASK) == 0) {
    op_m.run(sA, sW, cT);
  } else {
    op_a.run(sA, sW, cT);
    if ((sl & SL_MASK) == SL_MASK) {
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
constexpr int ROWS_PER_SG = OT_ROWS / NSG;
for (int h = 0; h < BM / OT_ROWS; ++h) {
  if (OT_ROWS * h >= total_rows) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hfull) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - OT_ROWS * h;
      if (r >= 0 && r < OT_ROWS) ot[r * OTP + int(ids[0])] = acc[i];
    }
  } else {
    #pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, i) {
      const auto ids = cT.get_multidimensional_index(i);
      const int r = int(ids[1]) - OT_ROWS * h;
      if (r >= 0 && r < OT_ROWS) ot[r * OTP + int(ids[0])] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row_base = int(sgid) * ROWS_PER_SG;
  for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
    const int lr = row_base + r_sub;
    const int row = OT_ROWS * h + lr;
    if (row >= total_rows) break;
    const int tok = tok_t[row];
    const float w_row = wt_t[row];
    if (tok >= 0 && tok < m_rows) {
      const size_t y_base = size_t(tok) * size_t(N) + size_t(n0);
#if defined(HINT4_DET_I32_MODE) && HINT4_DET_I32_MODE == 5
      if (n_live == BN) {
        const threadgroup float* ot_row = ot + lr * OTP + int(lane);
        device atomic_int* y_ptr = &Y[y_base + size_t(lane)];
        const float v0 = ot_row[0] * w_row;
        const float v1 = ot_row[32] * w_row;
        const float v2 = ot_row[64] * w_row;
        const float v3 = ot_row[96] * w_row;
        const bool any_ovf = (!hover) && (!(metal::abs(v0) < 32.0f) || !(metal::abs(v1) < 32.0f) || !(metal::abs(v2) < 32.0f) || !(metal::abs(v3) < 32.0f));
        if (!simd_any(any_ovf)) {
          if (!hover) {
            atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), memory_order_relaxed);
          }
        } else if (!hover) {
          const float vals[4] = { v0, v1, v2, v3 };
          #pragma clang loop unroll(full)
          for (int chunk = 0; chunk < 4; ++chunk) {
            const float fv = vals[chunk];
            if (metal::abs(fv) < 32.0f) {
              atomic_fetch_add_explicit(&y_ptr[chunk * 32], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            } else if (metal::isnan(fv)) {
              atomic_fetch_or_explicit(&OVF_CNT[0], 0x80000000u, memory_order_relaxed);
            } else {
              const size_t y_idx = y_base + size_t(chunk * 32 + int(lane));
              const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
              const int hi = int(metal::trunc(fc * 0.03125f));
              const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
              atomic_fetch_add_explicit(&y_ptr[chunk * 32], lo, memory_order_relaxed);
              const uint pos = atomic_fetch_add_explicit(&OVF_CNT[0], 1u, memory_order_relaxed);
              if (pos < 262144u) {
                atomic_store_explicit(&OVF_IDX[pos], uint(y_idx), memory_order_relaxed);
                atomic_store_explicit(&OVF_VAL[pos], hi, memory_order_relaxed);
              }
            }
          }
        }
      } else {
        #pragma clang loop unroll(full)
        for (int chunk = 0; chunk < 4; ++chunk) {
          const int col_local = chunk * 32 + int(lane);
          const bool live_c = (col_local < n_live);
          const float fv = live_c ? (ot[lr * OTP + col_local] * w_row) : 0.0f;
          const bool is_ovf = (!hover) && live_c && !(metal::abs(fv) < 32.0f);
          if (!simd_any(is_ovf)) {
            if (!hover && live_c) {
              atomic_fetch_add_explicit(&Y[y_base + size_t(col_local)], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            }
          } else if (!hover && live_c) {
            if (!is_ovf) {
              atomic_fetch_add_explicit(&Y[y_base + size_t(col_local)], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            } else if (metal::isnan(fv)) {
              atomic_fetch_or_explicit(&OVF_CNT[0], 0x80000000u, memory_order_relaxed);
            } else {
              const size_t y_idx = y_base + size_t(col_local);
              const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
              const int hi = int(metal::trunc(fc * 0.03125f));
              const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
              atomic_fetch_add_explicit(&Y[y_idx], lo, memory_order_relaxed);
              const uint pos = atomic_fetch_add_explicit(&OVF_CNT[0], 1u, memory_order_relaxed);
              if (pos < 262144u) {
                atomic_store_explicit(&OVF_IDX[pos], uint(y_idx), memory_order_relaxed);
                atomic_store_explicit(&OVF_VAL[pos], hi, memory_order_relaxed);
              }
            }
          }
        }
      }
#else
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
#endif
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

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif
#ifndef WITH_SYNC
#define WITH_SYNC 0
#endif

const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(M_ROWS)) return;
#if WITH_SHARED == 1
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t off = size_t(row) * size_t(K_OUT) + size_t(c_idx) * size_t(VEC_W);
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
#if WITH_SYNC != 0
const bool has_hi = (Y_OVF[0] != 0u) && (SYNC_IN[0] != 0u) && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u);
#else
const bool has_hi = (Y_OVF[0] != 0u);
#endif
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
#if WITH_SHARED == 1
  if constexpr (sizeof(SH_T) == 2) {
    const uint4 su = *(const device uint4*)(SHARED + off);
    f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
    f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
  } else {
    const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f0 = metal::fma(float4(s0), float4(sg), f0);
    f1 = metal::fma(float4(s1), float4(sg), f1);
  }
#elif WITH_SHARED == 2
  if constexpr (sizeof(SH_T) == 2) {
    const uint4 su = *(const device uint4*)(SHARED + off);
    f0 += float4(as_type<vec<SH_T, 4>>(su.xy));
    f1 += float4(as_type<vec<SH_T, 4>>(su.zw));
  } else {
    const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f0 += float4(s0);
    f1 += float4(s1);
  }
#endif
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
#if WITH_SHARED == 1
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 = metal::fma(float4(s0), float4(sg), f0);
#elif WITH_SHARED == 2
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 += float4(s0);
#endif
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
} else {
  float f0 = float(Y_ACC[off]) * INV_Q22;
  if (has_hi) f0 = metal::fma(float(Y_HI[off]), 32.0f, f0);
#if WITH_SHARED == 1
  f0 = metal::fma(float(SHARED[off]), sg, f0);
#elif WITH_SHARED == 2
  f0 += float(SHARED[off]);
#endif
  Y[off] = OUT_T(f0);
}

#elif HINT4_MOE_MODE == 15

#ifndef WITH_SHARED_S1
#define WITH_SHARED_S1 0
#endif
#ifndef FAST_ROWS_SG
#define FAST_ROWS_SG 2
#endif

static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(FAST_ROWS_SG == 1 || FAST_ROWS_SG == 2, "FAST_ROWS_SG must be 1 or 2");

const uint lane = thread_index_in_simdgroup;
const int n0 = int(thread_position_in_grid.y) * FAST_ROWS_SG;
if (n0 >= N) return;
const bool has_n1 = (FAST_ROWS_SG == 2) && (n0 + 1 < N);
const uint pair = thread_position_in_grid.z;
constexpr int NB = K / 256;

#if WITH_SHARED_S1 != 0
if (pair >= uint(TOTAL_PAIRS)) {
  const uint tok = pair - uint(TOTAL_PAIRS);
  if (int(tok) >= M_TOK) return;
  const uint half_sg_s = lane >> 4;
  const uint sub_s = lane & 15u;
  const device int8_t* w_srow0 = W_SGU + size_t(n0) * size_t(K);
  const device int8_t* w_srow1 = has_n1 ? (w_srow0 + size_t(K)) : w_srow0;
  const device XT* sx_row = X_ROT + size_t(tok) * size_t(K);
  float s_acc0 = 0.0f;
  float s_acc1 = 0.0f;
  for (int g_s = int(half_sg_s); g_s < NB; g_s += 2) {
    const uint k0_s = uint(g_s) * 256u + sub_s * 16u;
    const uint4 wq0 = *(const device uint4*)(w_srow0 + k0_s);
    const uint4 wq1 = has_n1 ? *(const device uint4*)(w_srow1 + k0_s) : uint4(0u);
    const float ws_s0 = WS_SGU[size_t(g_s) * size_t(N) + size_t(n0)];
    const float ws_s1 = has_n1 ? WS_SGU[size_t(g_s) * size_t(N) + size_t(n0 + 1)] : 0.0f;
    const device XT* sx_ptr = sx_row + k0_s;
    if (has_n1) {
      float d0, d1;
      h4_dot16_i8_2row_lowreg_dev(wq0, wq1, sx_ptr, d0, d1);
      s_acc0 = metal::fma(d0, ws_s0, s_acc0);
      s_acc1 = metal::fma(d1, ws_s1, s_acc1);
    } else {
      s_acc0 = metal::fma(h4_dot16_i8_lowreg_dev(wq0, sx_ptr), ws_s0, s_acc0);
    }
  }
  const float s_tot0 = simd_sum(s_acc0);
  const float s_tot1 = has_n1 ? simd_sum(s_acc1) : 0.0f;
  if (lane == 0u) {
    const size_t y_base = (size_t(TOTAL_PAIRS) + size_t(tok)) * size_t(N) + size_t(n0);
    Y[y_base] = T(s_tot0);
    if (has_n1) Y[y_base + 1u] = T(s_tot1);
  }
  return;
}
#endif

const uint ex = uint(INDS[pair]);
const uint x_row = (IS_STAGE1 != 0) ? (pair / uint(K_TOP)) : pair;

const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
const device uchar* w_row0 = W + row_idx0 * size_t(K / 2);
const device uchar* w_row1 = has_n1 ? (w_row0 + size_t(K / 2)) : w_row0;
const size_t ms_base0 = row_idx0 * size_t(NB);
const size_t ms_base1 = ms_base0 + size_t(NB);
const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);

float acc0 = 0.0f;
float acc1 = 0.0f;
if constexpr (NB >= 4) {
  constexpr int NB4 = NB & ~3;
  const uint blk4 = lane >> 3;
  const uint chunk32 = lane & 7u;
  const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
  const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
  const uint m_sh0 = chunk32 * 8u;
  const uint m_sh1 = m_sh0 + 4u;

  if (has_n1) {
    uint4 pw0_cur = *(const device uint4*)(w_row0 + w_lane_off);
    uint4 pw1_cur = *(const device uint4*)(w_row1 + w_lane_off);
    ulong m64_0_cur = ulong(MS[ms_base0 + size_t(blk4)]);
    ulong m64_1_cur = ulong(MS[ms_base1 + size_t(blk4)]);
    float ws0_cur = WS[ms_base0 + size_t(blk4)];
    float ws1_cur = WS[ms_base1 + size_t(blk4)];
    for (int g0 = 0; g0 < NB4; g0 += 4) {
      uint4 pw0_nxt = uint4(0u);
      uint4 pw1_nxt = uint4(0u);
      ulong m64_0_nxt = 0ul;
      ulong m64_1_nxt = 0ul;
      float ws0_nxt = 0.0f;
      float ws1_nxt = 0.0f;
      if (g0 + 4 < NB4) {
        const size_t g_nxt0 = ms_base0 + size_t(g0 + 4) + size_t(blk4);
        const size_t g_nxt1 = ms_base1 + size_t(g0 + 4) + size_t(blk4);
        pw0_nxt = *(const device uint4*)(w_row0 + size_t(g0 + 4) * 128u + w_lane_off);
        pw1_nxt = *(const device uint4*)(w_row1 + size_t(g0 + 4) * 128u + w_lane_off);
        m64_0_nxt = ulong(MS[g_nxt0]);
        m64_1_nxt = ulong(MS[g_nxt1]);
        ws0_nxt = WS[g_nxt0];
        ws1_nxt = WS[g_nxt1];
      }
      const device XT* xp = x_ptr + size_t(g0) * 256u + x_lane_off;
      float4 x0, x1, x2, x3;
      h4_load_x16_dev(xp, x0, x1, x2, x3);
      const float d0_0 = h4_dot16_const_f32_regs(pw0_cur.xy, uint((m64_0_cur >> m_sh0) & 0xFul), x0, x1, x2, x3);
      const float d0_1 = h4_dot16_const_f32_regs(pw1_cur.xy, uint((m64_1_cur >> m_sh0) & 0xFul), x0, x1, x2, x3);
      h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
      const float d1_0 = h4_dot16_const_f32_regs(pw0_cur.zw, uint((m64_0_cur >> m_sh1) & 0xFul), x0, x1, x2, x3);
      const float d1_1 = h4_dot16_const_f32_regs(pw1_cur.zw, uint((m64_1_cur >> m_sh1) & 0xFul), x0, x1, x2, x3);
      acc0 = metal::fma(d0_0 + d1_0, ws0_cur, acc0);
      acc1 = metal::fma(d0_1 + d1_1, ws1_cur, acc1);
      pw0_cur = pw0_nxt;
      pw1_cur = pw1_nxt;
      m64_0_cur = m64_0_nxt;
      m64_1_cur = m64_1_nxt;
      ws0_cur = ws0_nxt;
      ws1_cur = ws1_nxt;
    }
    if constexpr ((NB & 3) != 0) {
      const int g_tail = NB4 + int(blk4);
      if (g_tail < NB) {
        const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
        const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(NB4) * 128u + w_lane_off);
        const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
        const ulong m64_1 = ulong(MS[ms_base1 + size_t(g_tail)]);
        const float ws0 = WS[ms_base0 + size_t(g_tail)];
        const float ws1 = WS[ms_base1 + size_t(g_tail)];
        const device XT* xp = x_ptr + size_t(NB4) * 256u + x_lane_off;
        float4 x0, x1, x2, x3;
        h4_load_x16_dev(xp, x0, x1, x2, x3);
        const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
        const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
        h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
        const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
        const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
        acc0 = metal::fma(d0_0 + d1_0, ws0, acc0);
        acc1 = metal::fma(d0_1 + d1_1, ws1, acc1);
      }
    }
  } else {
    uint4 pw_cur = *(const device uint4*)(w_row0 + w_lane_off);
    ulong m64_cur = ulong(MS[ms_base0 + blk4]);
    float ws_cur = WS[ms_base0 + blk4];
    for (int g0 = 0; g0 < NB4; g0 += 4) {
      uint4 pw_nxt = uint4(0u);
      ulong m64_nxt = 0ul;
      float ws_nxt = 0.0f;
      if (g0 + 4 < NB4) {
        const size_t g_nxt = ms_base0 + size_t(g0 + 4) + size_t(blk4);
        pw_nxt = *(const device uint4*)(w_row0 + size_t(g0 + 4) * 128u + w_lane_off);
        m64_nxt = ulong(MS[g_nxt]);
        ws_nxt = WS[g_nxt];
      }
      const device XT* xp = x_ptr + size_t(g0) * 256u + x_lane_off;
      const float d0 = h4_dot16_const_f32_dev(pw_cur.xy, uint((m64_cur >> m_sh0) & 0xFul), xp);
      const float d1 = h4_dot16_const_f32_dev(pw_cur.zw, uint((m64_cur >> m_sh1) & 0xFul), xp + 16u);
      acc0 = metal::fma(d0 + d1, ws_cur, acc0);
      pw_cur = pw_nxt;
      m64_cur = m64_nxt;
      ws_cur = ws_nxt;
    }
    if constexpr ((NB & 3) != 0) {
      const int g_tail = NB4 + int(blk4);
      if (g_tail < NB) {
        const uint4 pw = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
        const ulong m64 = ulong(MS[ms_base0 + size_t(g_tail)]);
        const float ws = WS[ms_base0 + size_t(g_tail)];
        const device XT* xp = x_ptr + size_t(NB4) * 256u + x_lane_off;
        const float d0 = h4_dot16_const_f32_dev(pw.xy, uint((m64 >> m_sh0) & 0xFul), xp);
        const float d1 = h4_dot16_const_f32_dev(pw.zw, uint((m64 >> m_sh1) & 0xFul), xp + 16u);
        acc0 = metal::fma(d0 + d1, ws, acc0);
      }
    }
  }
} else {
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  for (int g = int(half_sg); g < NB; g += 2) {
    const uint k0 = uint(g) * 256u + sub * 16u;
    const uint2 pw0 = *(const device uint2*)(w_row0 + (k0 >> 1));
    const ulong m64_0 = ulong(MS[ms_base0 + size_t(g)]);
    const float ws0 = WS[ms_base0 + size_t(g)];
    const uint m4_0 = uint((m64_0 >> (sub * 4u)) & 0xFul);
    if (has_n1) {
      const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
      const ulong m64_1 = ulong(MS[ms_base1 + size_t(g)]);
      const float ws1 = WS[ms_base1 + size_t(g)];
      const uint m4_1 = uint((m64_1 >> (sub * 4u)) & 0xFul);
      float4 x0, x1, x2, x3;
      h4_load_x16_dev(x_ptr + k0, x0, x1, x2, x3);
      acc0 = metal::fma(h4_dot16_const_f32_regs(pw0, m4_0, x0, x1, x2, x3), ws0, acc0);
      acc1 = metal::fma(h4_dot16_const_f32_regs(pw1, m4_1, x0, x1, x2, x3), ws1, acc1);
    } else {
      acc0 = metal::fma(h4_dot16_const_f32_dev(pw0, m4_0, x_ptr + k0), ws0, acc0);
    }
  }
}

const float total0 = simd_sum(acc0);
const float total1 = has_n1 ? simd_sum(acc1) : 0.0f;
if (lane == 0u) {
  const size_t y_base = size_t(pair) * size_t(N) + size_t(n0);
  Y[y_base] = T(total0);
  if (has_n1) Y[y_base + 1u] = T(total1);
}

#elif HINT4_MOE_MODE == 16

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif
#ifndef INLINE_ACT_ROT
#define INLINE_ACT_ROT 0
#endif
#ifndef FAST_NSG
#define FAST_NSG 8
#endif
#ifndef FAST_ROWS_SG
#define FAST_ROWS_SG 1
#endif

static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");
static_assert(INLINE_ACT_ROT == 0 || (INTER == 512 && TOPK <= 8), "INLINE_ACT_ROT requires INTER=512, TOPK<=8");
static_assert(FAST_ROWS_SG == 1 || FAST_ROWS_SG == 2, "FAST_ROWS_SG must be 1 or 2");

const uint lane = thread_index_in_simdgroup;
#if INLINE_ACT_ROT != 0
const uint sgid = simdgroup_index_in_threadgroup;
const int n0 = (int(threadgroup_position_in_grid.x) * FAST_NSG + int(sgid)) * FAST_ROWS_SG;
threadgroup AT act_rot_tg[TOPK * 512] __attribute__((aligned(16)));
#if WITH_SHARED != 2
const int tok = int(threadgroup_position_in_grid.y);
const size_t row_stride = (INLINE_ACT_ROT == 2) ? 1024u : 512u;
for (int t_r = int(sgid); t_r < TOPK; t_r += FAST_NSG) {
  const int src_row = tok * TOPK + t_r;
  H4_INLINE_ACT_ROT_512(ACT_ROT + size_t(src_row) * row_stride, act_rot_tg + size_t(t_r) * 512u, lane, INLINE_ACT_ROT);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (n0 >= K_OUT) return;
#endif
#else
const int n0 = int(thread_position_in_grid.y) * FAST_ROWS_SG;
if (n0 >= K_OUT) return;
#if WITH_SHARED != 2
const int tok = int(thread_position_in_grid.z);
#endif
#endif

const bool has_n1 = (FAST_ROWS_SG == 2) && (n0 + 1 < K_OUT);

#if WITH_SHARED == 2
const int tok = (INLINE_ACT_ROT != 0) ? int(threadgroup_position_in_grid.y) : int(thread_position_in_grid.z);
if (tok >= M_TOK) return;

#if INLINE_ACT_ROT != 0
const size_t row_stride = (INLINE_ACT_ROT == 2) ? 1024u : 512u;
if (sgid == 0u) {
  const int s_row = M_TOK * TOPK + tok;
  H4_INLINE_ACT_ROT_512(ACT_ROT + size_t(s_row) * row_stride, act_rot_tg, lane, INLINE_ACT_ROT);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

float sh_tot0 = 0.0f;
float sh_tot1 = 0.0f;
if (n0 < K_OUT) {
  const uint half_sg_s = lane >> 4;
  const uint sub_s = lane & 15u;
  constexpr int NB_S = INTER / 256;
  const device int8_t* w_sdn0 = W_SDN + size_t(n0) * size_t(INTER);
  const device int8_t* w_sdn1 = has_n1 ? (w_sdn0 + size_t(INTER)) : w_sdn0;
  float sh_acc0 = 0.0f;
  float sh_acc1 = 0.0f;
  for (int g_s = int(half_sg_s); g_s < NB_S; g_s += 2) {
    const uint k0_s = uint(g_s) * 256u + sub_s * 16u;
    const uint4 wqs0 = *(const device uint4*)(w_sdn0 + k0_s);
    const uint4 wqs1 = has_n1 ? *(const device uint4*)(w_sdn1 + k0_s) : uint4(0u);
    const float ws_s0 = WS_SDN[size_t(g_s) * size_t(K_OUT) + size_t(n0)];
    const float ws_s1 = has_n1 ? WS_SDN[size_t(g_s) * size_t(K_OUT) + size_t(n0 + 1)] : 0.0f;
#if INLINE_ACT_ROT != 0
    const threadgroup AT* sx_ptr = act_rot_tg + k0_s;
    if (has_n1) {
      float d0, d1;
      h4_dot16_i8_2row_lowreg_tg(wqs0, wqs1, sx_ptr, d0, d1);
      sh_acc0 = metal::fma(d0, ws_s0, sh_acc0);
      sh_acc1 = metal::fma(d1, ws_s1, sh_acc1);
    } else {
      sh_acc0 = metal::fma(h4_dot16_i8_lowreg_tg(wqs0, sx_ptr), ws_s0, sh_acc0);
    }
#else
    const int s_row = M_TOK * TOPK + tok;
    const device AT* sx_ptr = ACT_ROT + size_t(s_row) * size_t(INTER) + k0_s;
    if (has_n1) {
      float d0, d1;
      h4_dot16_i8_2row_lowreg_dev(wqs0, wqs1, sx_ptr, d0, d1);
      sh_acc0 = metal::fma(d0, ws_s0, sh_acc0);
      sh_acc1 = metal::fma(d1, ws_s1, sh_acc1);
    } else {
      sh_acc0 = metal::fma(h4_dot16_i8_lowreg_dev(wqs0, sx_ptr), ws_s0, sh_acc0);
    }
#endif
  }
  sh_tot0 = simd_sum(sh_acc0);
  if (has_n1) sh_tot1 = simd_sum(sh_acc1);
}

#if INLINE_ACT_ROT != 0
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int t_r = int(sgid); t_r < TOPK; t_r += FAST_NSG) {
  const int pair_r = tok * TOPK + t_r;
  H4_INLINE_ACT_ROT_512(ACT_ROT + size_t(pair_r) * row_stride, act_rot_tg + size_t(t_r) * 512u, lane, INLINE_ACT_ROT);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (n0 < K_OUT) {
#endif
#endif

float tok_acc0 = 0.0f;
float tok_acc1 = 0.0f;
if constexpr (INTER == 512 && (TOPK % 2) == 0 && TOPK > 0) {
  const uint half_sg = lane >> 4;
  const uint lane16 = lane & 15u;
  const uint g = lane16 >> 3;
  const uint chunk32 = lane16 & 7u;
  const uint w_lane_off = g * 128u + chunk32 * 16u;
  const uint x_lane_off = g * 256u + chunk32 * 32u;
  const uint m_sh0 = chunk32 * 8u;
  const uint m_sh1 = m_sh0 + 4u;

  if (has_n1) {
    for (int t = 0; t < TOPK; t += 2) {
      const int pair_cur = tok * TOPK + t + int(half_sg);
      const uint ex_cur = uint(INDS[pair_cur]);
      const float sc_cur = float(SCORES[pair_cur]);
      const size_t row0 = size_t(ex_cur) * size_t(K_OUT) + size_t(n0);
      const size_t row1 = row0 + 1u;
      const uint4 pw0 = *(const device uint4*)(W_DN + row0 * 256u + w_lane_off);
      const uint4 pw1 = *(const device uint4*)(W_DN + row1 * 256u + w_lane_off);
      const ulong m64_0 = ulong(MS_DN[row0 * 2u + g]);
      const ulong m64_1 = ulong(MS_DN[row1 * 2u + g]);
      const float ws0 = WS_DN[row0 * 2u + g];
      const float ws1 = WS_DN[row1 * 2u + g];
      float4 x0, x1, x2, x3;
#if INLINE_ACT_ROT != 0
      const threadgroup AT* xp = act_rot_tg + size_t(t + int(half_sg)) * 512u + x_lane_off;
      h4_load_x16_tg(xp, x0, x1, x2, x3);
      const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
      const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
      h4_load_x16_tg(xp + 16u, x0, x1, x2, x3);
      const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
      const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
#else
      const device AT* xp = ACT_ROT + size_t(pair_cur) * 512u + x_lane_off;
      h4_load_x16_dev(xp, x0, x1, x2, x3);
      const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
      const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
      h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
      const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
      const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
#endif
      tok_acc0 = metal::fma((d0_0 + d1_0) * ws0, sc_cur, tok_acc0);
      tok_acc1 = metal::fma((d0_1 + d1_1) * ws1, sc_cur, tok_acc1);
    }
  } else {
    const int pair0 = tok * TOPK + int(half_sg);
    const uint ex0 = uint(INDS[pair0]);
    float sc_cur = float(SCORES[pair0]);
    const size_t row0 = size_t(ex0) * size_t(K_OUT) + size_t(n0);
    uint4 pw_cur = *(const device uint4*)(W_DN + row0 * 256u + w_lane_off);
    ulong m64_cur = ulong(MS_DN[row0 * 2u + g]);
    float ws_cur = WS_DN[row0 * 2u + g];

    for (int t = 0; t < TOPK; t += 2) {
      uint4 pw_nxt = uint4(0u);
      ulong m64_nxt = 0ul;
      float ws_nxt = 0.0f;
      float sc_nxt = 0.0f;
      if (t + 2 < TOPK) {
        const int pair_n = tok * TOPK + t + 2 + int(half_sg);
        const uint ex_n = uint(INDS[pair_n]);
        sc_nxt = float(SCORES[pair_n]);
        const size_t row_n = size_t(ex_n) * size_t(K_OUT) + size_t(n0);
        pw_nxt = *(const device uint4*)(W_DN + row_n * 256u + w_lane_off);
        m64_nxt = ulong(MS_DN[row_n * 2u + g]);
        ws_nxt = WS_DN[row_n * 2u + g];
      }

      const uint m0 = uint((m64_cur >> m_sh0) & 0xFul);
      const uint m1 = uint((m64_cur >> m_sh1) & 0xFul);
#if INLINE_ACT_ROT != 0
      const threadgroup AT* xp = act_rot_tg + size_t(t + int(half_sg)) * 512u + x_lane_off;
      const float d0 = h4_dot16_const_f32_tg(pw_cur.xy, m0, xp);
      const float d1 = h4_dot16_const_f32_tg(pw_cur.zw, m1, xp + 16u);
#else
      const device AT* xp = ACT_ROT + size_t(tok * TOPK + t + int(half_sg)) * 512u + x_lane_off;
      const float d0 = h4_dot16_const_f32_dev(pw_cur.xy, m0, xp);
      const float d1 = h4_dot16_const_f32_dev(pw_cur.zw, m1, xp + 16u);
#endif
      tok_acc0 = metal::fma((d0 + d1) * ws_cur, sc_cur, tok_acc0);

      pw_cur = pw_nxt;
      m64_cur = m64_nxt;
      ws_cur = ws_nxt;
      sc_cur = sc_nxt;
    }
  }
} else {
  constexpr int NB = INTER / 256;
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  for (int t = 0; t < TOPK; ++t) {
    const int pair = tok * TOPK + t;
    const uint ex = uint(INDS[pair]);
    const float w_score = float(SCORES[pair]);
    const size_t row_idx0 = size_t(ex) * size_t(K_OUT) + size_t(n0);
    const device uchar* w_row0 = W_DN + row_idx0 * size_t(INTER / 2);
    const device uchar* w_row1 = has_n1 ? (w_row0 + size_t(INTER / 2)) : w_row0;
    const size_t ms_base0 = row_idx0 * size_t(NB);
    const size_t ms_base1 = ms_base0 + size_t(NB);
#if INLINE_ACT_ROT != 0
    const threadgroup AT* x_ptr = act_rot_tg + size_t(t) * 512u;
#else
    const device AT* x_ptr = ACT_ROT + size_t(pair) * size_t(INTER);
#endif
    float expert_acc0 = 0.0f;
    float expert_acc1 = 0.0f;
    for (int g = int(half_sg); g < NB; g += 2) {
      const uint k0 = uint(g) * 256u + sub * 16u;
      const uint2 pw0 = *(const device uint2*)(w_row0 + (k0 >> 1));
      const ulong m64_0 = ulong(MS_DN[ms_base0 + size_t(g)]);
      const float ws0 = WS_DN[ms_base0 + size_t(g)];
      const uint m4_0 = uint((m64_0 >> (sub * 4u)) & 0xFul);
      if (has_n1) {
        const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
        const ulong m64_1 = ulong(MS_DN[ms_base1 + size_t(g)]);
        const float ws1 = WS_DN[ms_base1 + size_t(g)];
        const uint m4_1 = uint((m64_1 >> (sub * 4u)) & 0xFul);
        float4 x0, x1, x2, x3;
#if INLINE_ACT_ROT != 0
        h4_load_x16_tg(x_ptr + k0, x0, x1, x2, x3);
#else
        h4_load_x16_dev(x_ptr + k0, x0, x1, x2, x3);
#endif
        expert_acc0 = metal::fma(h4_dot16_const_f32_regs(pw0, m4_0, x0, x1, x2, x3), ws0, expert_acc0);
        expert_acc1 = metal::fma(h4_dot16_const_f32_regs(pw1, m4_1, x0, x1, x2, x3), ws1, expert_acc1);
      } else {
#if INLINE_ACT_ROT != 0
        const float d = h4_dot16_const_f32_tg(pw0, m4_0, x_ptr + k0);
#else
        const float d = h4_dot16_const_f32_dev(pw0, m4_0, x_ptr + k0);
#endif
        expert_acc0 = metal::fma(d, ws0, expert_acc0);
      }
    }
    tok_acc0 = metal::fma(expert_acc0, w_score, tok_acc0);
    if (has_n1) tok_acc1 = metal::fma(expert_acc1, w_score, tok_acc1);
  }
}

const float total0 = simd_sum(tok_acc0);
const float total1 = has_n1 ? simd_sum(tok_acc1) : 0.0f;
#if WITH_SHARED == 2
if (lane == 0u) {
  const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  const size_t out_base = size_t(tok) * size_t(K_OUT) + size_t(n0);
  OUT[out_base] = T(metal::fma(float(T(sh_tot0)), sg, total0));
  if (has_n1) OUT[out_base + 1u] = T(metal::fma(float(T(sh_tot1)), sg, total1));
}
#if INLINE_ACT_ROT != 0
}
#endif
#elif WITH_SHARED == 1
if (lane == 0u) {
  const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  const size_t out_base = size_t(tok) * size_t(K_OUT) + size_t(n0);
  OUT[out_base] = T(metal::fma(float(SHARED[out_base]), sg, total0));
  if (has_n1) OUT[out_base + 1u] = T(metal::fma(float(SHARED[out_base + 1u]), sg, total1));
}
#else
if (lane == 0u) {
  const size_t out_base = size_t(tok) * size_t(K_OUT) + size_t(n0);
  OUT[out_base] = T(total0);
  if (has_n1) OUT[out_base + 1u] = T(total1);
}
#endif

#elif HINT4_MOE_MODE == 17

static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 17 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");

#ifndef H4_COLD_OFFSET
#define H4_COLD_OFFSET 0
#endif
#ifndef H4_WITH_SHARED
#define H4_WITH_SHARED 0
#endif
#ifndef H4_S1_REUSE
#define H4_S1_REUSE 0
#endif
#ifndef H4_SORTED_X
#define H4_SORTED_X 0
#endif
#ifndef H4_OUT_SORTED
#define H4_OUT_SORTED 0
#endif
#ifndef H4_S2_OUT_SORTED
#define H4_S2_OUT_SORTED 0
#endif
#ifndef H4_S2_SORTED_X
#define H4_S2_SORTED_X 0
#endif
#ifndef H4_S1_SWIGLU
#define H4_S1_SWIGLU 0
#endif
#ifndef H4_S1_OUT_SORTED
#define H4_S1_OUT_SORTED 0
#endif
#ifndef H4_S1_FIX57
#define H4_S1_FIX57 0
#endif
#ifndef H4_CNT1_FAST
#define H4_CNT1_FAST 0
#endif

constexpr int NB = K / 256;
static_assert(S2_ITERS >= 1, "S2_ITERS must be >= 1");
static_assert(NB == 2 || S2_ITERS == 1, "S2_ITERS > 1 requires NB == 2");
static_assert(H4_S1_SWIGLU == 0 || H4_S1_REUSE == 0, "H4_S1_SWIGLU requires H4_S1_REUSE == 0");

#define H4_M17_STORE2(Y_PTR_, OFF_, O0_, O1_, HAS_N1_)                                  \
  do {                                                                                  \
    if constexpr ((N & 1) == 0) {                                                       \
      if constexpr (sizeof(T) == 2) {                                                   \
        *(device uint*)((Y_PTR_) + (OFF_)) = as_type<uint>(vec<T, 2>(T(O0_), T(O1_)));  \
      } else {                                                                          \
        *(device vec<T, 2>*)((Y_PTR_) + (OFF_)) = vec<T, 2>(T(O0_), T(O1_));            \
      }                                                                                 \
    } else {                                                                            \
      (Y_PTR_)[(OFF_)] = T(O0_);                                                        \
      if (HAS_N1_) (Y_PTR_)[(OFF_) + 1u] = T(O1_);                                      \
    }                                                                                   \
  } while (0)

const uint lane = thread_index_in_simdgroup;
#if H4_COLD_OFFSET != 0
const uint u = thread_position_in_grid.z + HOT_META[0];
#else
const uint u = thread_position_in_grid.z;
#endif

#if H4_WITH_SHARED == 1
if (u >= uint(MAX_U)) {
  const int n0 = int(thread_position_in_grid.y) * 2;
  if (n0 >= N) return;
  const bool has_n1 = (n0 + 1 < N);
  const int tok_lo = int(u - uint(MAX_U)) * 8;
  const int tok_hi = metal::min(tok_lo + 8, M_TOK);
  if (tok_lo >= tok_hi) return;
  const int n_tok = tok_hi - tok_lo;
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const device int8_t* w_srow0 = W_SH + size_t(n0) * size_t(K);
  const device int8_t* w_srow1 = has_n1 ? (w_srow0 + size_t(K)) : w_srow0;
  float s_acc0[8];
  float s_acc1[8];
  #pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) {
    s_acc0[j] = 0.0f;
    s_acc1[j] = 0.0f;
  }
  for (int g_s = int(half_sg); g_s < NB; g_s += 2) {
    const uint k0_s = uint(g_s) * 256u + sub * 16u;
    const uint4 wq0 = *(const device uint4*)(w_srow0 + k0_s);
    const uint4 wq1 = has_n1 ? *(const device uint4*)(w_srow1 + k0_s) : uint4(0u);
    const float ws_s0 = WS_SH[size_t(g_s) * size_t(N) + size_t(n0)];
    const float ws_s1 = has_n1 ? WS_SH[size_t(g_s) * size_t(N) + size_t(n0 + 1)] : 0.0f;
    if (has_n1) {
      for (int j = 0; j < n_tok; ++j) {
        float d0, d1;
        h4_dot16_i8_2row_lowreg_dev(wq0, wq1, X_ROT + size_t(tok_lo + j) * size_t(K) + k0_s, d0, d1);
        s_acc0[j] = metal::fma(d0, ws_s0, s_acc0[j]);
        s_acc1[j] = metal::fma(d1, ws_s1, s_acc1[j]);
      }
    } else {
      for (int j = 0; j < n_tok; ++j) {
        const float d0 = h4_dot16_i8_lowreg_dev(wq0, X_ROT + size_t(tok_lo + j) * size_t(K) + k0_s);
        s_acc0[j] = metal::fma(d0, ws_s0, s_acc0[j]);
      }
    }
  }
  for (int j = 0; j < n_tok; ++j) {
    const float tot0 = simd_sum(s_acc0[j]);
    const float tot1 = has_n1 ? simd_sum(s_acc1[j]) : 0.0f;
    if (lane == 0u) {
      const size_t y_base = size_t(TOTAL_PAIRS + tok_lo + j) * size_t(N) + size_t(n0);
      H4_M17_STORE2(Y, y_base, tot0, tot1, has_n1);
    }
  }
  return;
}
#elif H4_WITH_SHARED == 2
if (u >= uint(MAX_U)) {
  const int tok_lo = int(u - uint(MAX_U)) * 8;
  const int tok_hi = metal::min(tok_lo + 8, M_TOK);
  if (tok_lo >= tok_hi) return;
  if constexpr (NB == 2) {
    const int n0_base = int(thread_position_in_grid.y) * (2 * S2_ITERS);
    if (n0_base >= N) return;
    const uint half_sg = lane >> 4;
    const uint sub16 = lane & 15u;
    const uint g = sub16 >> 3;
    const uint x_off = sub16 * 32u;
    for (int it = 0; it < S2_ITERS; ++it) {
      const int n0 = n0_base + it * 2;
      if (n0 >= N) break;
      const bool has_n1 = (n0 + 1 < N);
      const bool active_row = (half_sg == 0u) || has_n1;
      const int row_my = active_row ? (n0 + int(half_sg)) : n0;
      const device int8_t* w_ptr = W_SH + size_t(row_my) * 512u + x_off;
      const uint4 wq_lo = *(const device uint4*)w_ptr;
      const uint4 wq_hi = *(const device uint4*)(w_ptr + 16u);
      const float ws_s = WS_SH[size_t(g) * size_t(N) + size_t(row_my)];
      for (int tok = tok_lo; tok < tok_hi; ++tok) {
        const device XT* xp = X_ROT + size_t(TOTAL_PAIRS + tok) * 512u + x_off;
        const float d0 = h4_dot16_i8_lowreg_dev(wq_lo, xp);
        const float d1 = h4_dot16_i8_lowreg_dev(wq_hi, xp + 16u);
        float v = (d0 + d1) * ws_s;
        v += simd_shuffle_xor(v, ushort(8));
        v += simd_shuffle_xor(v, ushort(4));
        v += simd_shuffle_xor(v, ushort(2));
        v += simd_shuffle_xor(v, ushort(1));
        const float v1 = simd_shuffle(v, ushort(16));
        if (lane == 0u) {
          H4_M17_STORE2(Y_SH, size_t(tok) * size_t(N) + size_t(n0), v, v1, has_n1);
        }
      }
    }
  } else {
    const int n0 = int(thread_position_in_grid.y) * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int n_tok = tok_hi - tok_lo;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const device int8_t* w_srow0 = W_SH + size_t(n0) * size_t(K);
    const device int8_t* w_srow1 = has_n1 ? (w_srow0 + size_t(K)) : w_srow0;
    float s_acc0[8];
    float s_acc1[8];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
      s_acc0[j] = 0.0f;
      s_acc1[j] = 0.0f;
    }
    for (int g_s = int(half_sg); g_s < NB; g_s += 2) {
      const uint k0_s = uint(g_s) * 256u + sub * 16u;
      const uint4 wq0 = *(const device uint4*)(w_srow0 + k0_s);
      const uint4 wq1 = has_n1 ? *(const device uint4*)(w_srow1 + k0_s) : uint4(0u);
      const float ws_s0 = WS_SH[size_t(g_s) * size_t(N) + size_t(n0)];
      const float ws_s1 = has_n1 ? WS_SH[size_t(g_s) * size_t(N) + size_t(n0 + 1)] : 0.0f;
      if (has_n1) {
        for (int j = 0; j < n_tok; ++j) {
          float d0, d1;
          h4_dot16_i8_2row_lowreg_dev(wq0, wq1, X_ROT + size_t(TOTAL_PAIRS + tok_lo + j) * size_t(K) + k0_s, d0, d1);
          s_acc0[j] = metal::fma(d0, ws_s0, s_acc0[j]);
          s_acc1[j] = metal::fma(d1, ws_s1, s_acc1[j]);
        }
      } else {
        for (int j = 0; j < n_tok; ++j) {
          const float d0 = h4_dot16_i8_lowreg_dev(wq0, X_ROT + size_t(TOTAL_PAIRS + tok_lo + j) * size_t(K) + k0_s);
          s_acc0[j] = metal::fma(d0, ws_s0, s_acc0[j]);
        }
      }
    }
    for (int j = 0; j < n_tok; ++j) {
      const float tot0 = simd_sum(s_acc0[j]);
      const float tot1 = has_n1 ? simd_sum(s_acc1[j]) : 0.0f;
      if (lane == 0u) {
        H4_M17_STORE2(Y_SH, size_t(tok_lo + j) * size_t(N) + size_t(n0), tot0, tot1, has_n1);
      }
    }
  }
  return;
}
#endif

if (u >= NUM_ACTIVE[0]) return;

const uint ex = ACTIVE_EXP[u];
const uint p_lo = EXP_OFF[u];
const uint p_hi = EXP_OFF[u + 1u];

if constexpr (NB == 2) {
  const int n0_base = int(thread_position_in_grid.y) * (2 * S2_ITERS);
  if (n0_base >= N) return;
  const uint half_sg = lane >> 4;
  const uint sub16 = lane & 15u;
  const uint g = sub16 >> 3;
  const uint chunk32 = sub16 & 7u;
  const uint w_off = sub16 * 16u;
  const uint x_off = sub16 * 32u;

#if defined(H4_S2_REUSE) && (H4_S2_REUSE == 3)
  if (p_lo >= p_hi) return;
  const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];
  const ushort ms_src_lane = ushort((half_sg << 4) | g);
  const uint m_sh = (chunk32 & 3u) * 8u;

#if H4_SORTED_X != 0
#define H4_M17_S2RL_PAIR(P_IDX_)                                                        \
  do {                                                                                  \
    const uint p_cur_ = (P_IDX_);                                                       \
    const device XT* xp_ = X_ROT + size_t(p_cur_) * size_t(K) + x_off;                  \
    const float d0_ = h4_dot16_h4_dev(w00, w01, w02, w03, xp_);                         \
    const float d1_ = h4_dot16_h4_dev(w10, w11, w12, w13, xp_ + 16u);                   \
    float v_ = (d0_ + d1_) * ws;                                                        \
    v_ += simd_shuffle_xor(v_, ushort(8));                                              \
    v_ += simd_shuffle_xor(v_, ushort(4));                                              \
    v_ += simd_shuffle_xor(v_, ushort(2));                                              \
    v_ += simd_shuffle_xor(v_, ushort(1));                                              \
    const float v1_ = simd_shuffle(v_, ushort(16));                                     \
    if (lane == 0u) {                                                                   \
      const uint id_ = SORTED_PAIR[p_cur_];                                             \
      float o0_ = v_;                                                                   \
      float o1_ = v1_;                                                                  \
      if (APPLY_SCORE != 0) {                                                           \
        const float sc_ = float(SCORES[id_]);                                           \
        o0_ *= sc_;                                                                     \
        o1_ *= sc_;                                                                     \
      }                                                                                 \
      H4_M17_STORE2(Y, size_t(id_) * size_t(N) + size_t(n0), o0_, o1_, has_n1);         \
    }                                                                                   \
  } while (0)
#else
#define H4_M17_S2RL_PAIR(P_IDX_)                                                        \
  do {                                                                                  \
    const uint id_ = SORTED_PAIR[(P_IDX_)];                                             \
    const uint r_ = (IS_STAGE1 != 0) ? (id_ / uint(K_TOP)) : id_;                       \
    const device XT* xp_ = X_ROT + size_t(r_) * size_t(K) + x_off;                      \
    const float d0_ = h4_dot16_h4_dev(w00, w01, w02, w03, xp_);                         \
    const float d1_ = h4_dot16_h4_dev(w10, w11, w12, w13, xp_ + 16u);                   \
    float v_ = (d0_ + d1_) * ws;                                                        \
    v_ += simd_shuffle_xor(v_, ushort(8));                                              \
    v_ += simd_shuffle_xor(v_, ushort(4));                                              \
    v_ += simd_shuffle_xor(v_, ushort(2));                                              \
    v_ += simd_shuffle_xor(v_, ushort(1));                                              \
    const float v1_ = simd_shuffle(v_, ushort(16));                                     \
    if (lane == 0u) {                                                                   \
      float o0_ = v_;                                                                   \
      float o1_ = v1_;                                                                  \
      if (APPLY_SCORE != 0) {                                                           \
        const float sc_ = float(SCORES[id_]);                                           \
        o0_ *= sc_;                                                                     \
        o1_ *= sc_;                                                                     \
      }                                                                                 \
      H4_M17_STORE2(Y, size_t(id_) * size_t(N) + size_t(n0), o0_, o1_, has_n1);         \
    }                                                                                   \
  } while (0)
#endif

  const size_t exp_row_base = size_t(ex) * size_t(N);
  int n0_cur = n0_base;
  bool has_n1_cur = (n0_cur + 1 < N);
  const size_t row_my_0 = exp_row_base + size_t(n0_cur) + ((half_sg == 0u || has_n1_cur) ? size_t(half_sg) : 0u);
  uint4 pw_cur = *(const device uint4*)(W + row_my_0 * 256u + w_off);
  ulong m64_cur_l = (sub16 < 2u) ? ulong(MS[row_my_0 * 2u + size_t(sub16)]) : 0ul;
  float ws_cur_l = (sub16 < 2u) ? WS[row_my_0 * 2u + size_t(sub16)] : 0.0f;

  for (int it = 0; it < S2_ITERS; ++it) {
    const int n0 = n0_cur;
    const bool has_n1 = has_n1_cur;

    const int n0_nxt = n0 + 2;
    const bool has_nxt = (it + 1 < S2_ITERS) && (n0_nxt < N);
    const bool has_n1_nxt = has_nxt && (n0_nxt + 1 < N);
    uint4 pw_nxt = uint4(0u);
    ulong m64_nxt_l = 0ul;
    float ws_nxt_l = 0.0f;
    if (has_nxt) {
      const size_t row_my_nxt = exp_row_base + size_t(n0_nxt) + ((half_sg == 0u || has_n1_nxt) ? size_t(half_sg) : 0u);
      pw_nxt = *(const device uint4*)(W + row_my_nxt * 256u + w_off);
      if (sub16 < 2u) {
        m64_nxt_l = ulong(MS[row_my_nxt * 2u + size_t(sub16)]);
        ws_nxt_l = WS[row_my_nxt * 2u + size_t(sub16)];
      }
    }

    const uint m_lo = simd_shuffle(uint(m64_cur_l & 0xFFFFFFFFul), ms_src_lane);
    const uint m_hi = simd_shuffle(uint(m64_cur_l >> 32), ms_src_lane);
    const float ws = simd_shuffle(ws_cur_l, ms_src_lane);
    const uint m_w = (chunk32 < 4u) ? m_lo : m_hi;
    const uint m0 = (m_w >> m_sh) & 0xFu;
    const uint m1 = (m_w >> (m_sh + 4u)) & 0xFu;

    half4 w00, w01, w02, w03;
    half4 w10, w11, w12, w13;
    H4_DECODE_U2_REG_LUT_SYM_H4(pw_cur.xy, m0, lut_pos_lane, w00, w01, w02, w03);
    H4_DECODE_U2_REG_LUT_SYM_H4(pw_cur.zw, m1, lut_pos_lane, w10, w11, w12, w13);

    uint p = p_lo;
    for (; p + 4u <= p_hi; p += 4u) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        H4_M17_S2RL_PAIR(p + j);
      }
    }
    if (p + 2u <= p_hi) {
      H4_M17_S2RL_PAIR(p);
      H4_M17_S2RL_PAIR(p + 1u);
      p += 2u;
    }
    if (p < p_hi) {
      H4_M17_S2RL_PAIR(p);
    }

    if (!has_nxt) break;
    n0_cur = n0_nxt;
    has_n1_cur = has_n1_nxt;
    pw_cur = pw_nxt;
    m64_cur_l = m64_nxt_l;
    ws_cur_l = ws_nxt_l;
  }
#undef H4_M17_S2RL_PAIR
#else
#if H4_CNT1_FAST != 0
  if (p_lo + 1u == p_hi) {
    const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];
    const ushort ms_src_lane = ushort((half_sg << 4) | g);
    const uint m_sh = (chunk32 & 3u) * 8u;
#if H4_S2_SORTED_X != 0
    const device XT* xp = X_ROT + size_t(p_lo) * size_t(K) + x_off;
    const uint id = (H4_S2_OUT_SORTED == 0 || APPLY_SCORE != 0) ? SORTED_PAIR[p_lo] : 0u;
#else
    const uint id = SORTED_PAIR[p_lo];
    const uint r = (IS_STAGE1 != 0) ? (id / uint(K_TOP)) : id;
    const device XT* xp = X_ROT + size_t(r) * size_t(K) + x_off;
#endif
    const float sc = (APPLY_SCORE != 0 && lane == 0u) ? float(SCORES[id]) : 1.0f;
    const size_t dst_row = (H4_S2_OUT_SORTED != 0) ? size_t(p_lo) : size_t(id);

    const size_t exp_row_base = size_t(ex) * size_t(N);
    int n0_cur = n0_base;
    bool has_n1_cur = (n0_cur + 1 < N);
    const size_t row_my_0 = exp_row_base + size_t(n0_cur) + ((half_sg == 0u || has_n1_cur) ? size_t(half_sg) : 0u);
    uint4 pw_cur = *(const device uint4*)(W + row_my_0 * 256u + w_off);
    ulong m64_cur_l = (sub16 < 2u) ? ulong(MS[row_my_0 * 2u + size_t(sub16)]) : 0ul;
    float ws_cur_l = (sub16 < 2u) ? WS[row_my_0 * 2u + size_t(sub16)] : 0.0f;

    for (int it = 0; it < S2_ITERS; ++it) {
      const int n0 = n0_cur;
      const bool has_n1 = has_n1_cur;

      const int n0_nxt = n0 + 2;
      const bool has_nxt = (it + 1 < S2_ITERS) && (n0_nxt < N);
      const bool has_n1_nxt = has_nxt && (n0_nxt + 1 < N);
      uint4 pw_nxt = uint4(0u);
      ulong m64_nxt_l = 0ul;
      float ws_nxt_l = 0.0f;
      if (has_nxt) {
        const size_t row_my_nxt = exp_row_base + size_t(n0_nxt) + ((half_sg == 0u || has_n1_nxt) ? size_t(half_sg) : 0u);
        pw_nxt = *(const device uint4*)(W + row_my_nxt * 256u + w_off);
        if (sub16 < 2u) {
          m64_nxt_l = ulong(MS[row_my_nxt * 2u + size_t(sub16)]);
          ws_nxt_l = WS[row_my_nxt * 2u + size_t(sub16)];
        }
      }

      const uint m_lo = simd_shuffle(uint(m64_cur_l & 0xFFFFFFFFul), ms_src_lane);
      const uint m_hi = simd_shuffle(uint(m64_cur_l >> 32), ms_src_lane);
      const float ws = simd_shuffle(ws_cur_l, ms_src_lane);
      const uint m_w = (chunk32 < 4u) ? m_lo : m_hi;
      const uint m0 = (m_w >> m_sh) & 0xFu;
      const uint m1 = (m_w >> (m_sh + 4u)) & 0xFu;

      half4 w00, w01, w02, w03;
      half4 w10, w11, w12, w13;
      H4_DECODE_U2_REG_LUT_SYM_H4(pw_cur.xy, m0, lut_pos_lane, w00, w01, w02, w03);
      H4_DECODE_U2_REG_LUT_SYM_H4(pw_cur.zw, m1, lut_pos_lane, w10, w11, w12, w13);

      const float d0 = h4_dot16_h4_dev(w00, w01, w02, w03, xp);
      const float d1 = h4_dot16_h4_dev(w10, w11, w12, w13, xp + 16u);
      float tot = (d0 + d1) * ws;
      tot += simd_shuffle_xor(tot, ushort(8));
      tot += simd_shuffle_xor(tot, ushort(4));
      tot += simd_shuffle_xor(tot, ushort(2));
      tot += simd_shuffle_xor(tot, ushort(1));
      const float tot1 = simd_shuffle(tot, ushort(16));
      if (lane == 0u) {
        float o0 = tot;
        float o1 = tot1;
        if (APPLY_SCORE != 0) {
          o0 *= sc;
          o1 *= sc;
        }
        H4_M17_STORE2(Y, dst_row * size_t(N) + size_t(n0), o0, o1, has_n1);
      }

      if (!has_nxt) break;
      n0_cur = n0_nxt;
      has_n1_cur = has_n1_nxt;
      pw_cur = pw_nxt;
      m64_cur_l = m64_nxt_l;
      ws_cur_l = ws_nxt_l;
    }
  } else {
#endif
  const uint m_sh0 = chunk32 * 8u;
  const uint m_sh1 = m_sh0 + 4u;

  for (int it = 0; it < S2_ITERS; ++it) {
    const int n0 = n0_base + it * 2;
    if (n0 >= N) break;
    const bool has_n1 = (n0 + 1 < N);
    const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
    const bool active_row = (half_sg == 0u) || has_n1;
    const size_t row_my = active_row ? (row_idx0 + size_t(half_sg)) : row_idx0;
    const uint4 pw = *(const device uint4*)(W + row_my * 256u + w_off);
    const size_t ms_idx = row_my * 2u + size_t(g);
    const ulong m64 = ulong(MS[ms_idx]);
    const float ws = WS[ms_idx];
    const uint m0 = uint((m64 >> m_sh0) & 0xFul);
    const uint m1 = uint((m64 >> m_sh1) & 0xFul);

    uint p = p_lo;
#if defined(H4_S2_REUSE) && (H4_S2_REUSE == 2)
    if (p_hi - p >= 2u) {
      float4 a, b, c, d, e, f, g1, h;
      h4_decode16_const_f32(pw.xy, m0, a, b, c, d);
      h4_decode16_const_f32(pw.zw, m1, e, f, g1, h);
#if H4_S2_OUT_SORTED != 0 && H4_S2_SORTED_X != 0
#define H4_M17_S2R2_PAIR(P_IDX_)                                                              \
      do {                                                                                    \
        const uint p_cur_ = (P_IDX_);                                                         \
        const device XT* xp_ = X_ROT + size_t(p_cur_) * size_t(K) + x_off;                    \
        float4 x0_, x1_, x2_, x3_;                                                            \
        h4_load_x16_dev(xp_, x0_, x1_, x2_, x3_);                                             \
        const float lo_ = h4_dot16_wregs_f32(a, b, c, d, x0_, x1_, x2_, x3_);                 \
        h4_load_x16_dev(xp_ + 16u, x0_, x1_, x2_, x3_);                                       \
        const float hi_ = h4_dot16_wregs_f32(e, f, g1, h, x0_, x1_, x2_, x3_);                \
        float v_ = (lo_ + hi_) * ws;                                                          \
        v_ += simd_shuffle_xor(v_, ushort(8));                                                \
        v_ += simd_shuffle_xor(v_, ushort(4));                                                \
        v_ += simd_shuffle_xor(v_, ushort(2));                                                \
        v_ += simd_shuffle_xor(v_, ushort(1));                                                \
        const float v1_ = simd_shuffle(v_, ushort(16));                                       \
        if (lane == 0u) {                                                                     \
          float o0_ = v_;                                                                     \
          float o1_ = v1_;                                                                    \
          if (APPLY_SCORE != 0) {                                                             \
            const float sc_ = float(SCORES[SORTED_PAIR[p_cur_]]);                             \
            o0_ *= sc_;                                                                       \
            o1_ *= sc_;                                                                       \
          }                                                                                   \
          H4_M17_STORE2(Y, size_t(p_cur_) * size_t(N) + size_t(n0), o0_, o1_, has_n1);        \
        }                                                                                     \
      } while (0)
#elif H4_S2_OUT_SORTED != 0
#define H4_M17_S2R2_PAIR(P_IDX_)                                                              \
      do {                                                                                    \
        const uint p_cur_ = (P_IDX_);                                                         \
        const uint id_ = SORTED_PAIR[p_cur_];                                                 \
        const uint r_ = (IS_STAGE1 != 0) ? (id_ / uint(K_TOP)) : id_;                         \
        const device XT* xp_ = X_ROT + size_t(r_) * size_t(K) + x_off;                        \
        float4 x0_, x1_, x2_, x3_;                                                            \
        h4_load_x16_dev(xp_, x0_, x1_, x2_, x3_);                                             \
        const float lo_ = h4_dot16_wregs_f32(a, b, c, d, x0_, x1_, x2_, x3_);                 \
        h4_load_x16_dev(xp_ + 16u, x0_, x1_, x2_, x3_);                                       \
        const float hi_ = h4_dot16_wregs_f32(e, f, g1, h, x0_, x1_, x2_, x3_);                \
        float v_ = (lo_ + hi_) * ws;                                                          \
        v_ += simd_shuffle_xor(v_, ushort(8));                                                \
        v_ += simd_shuffle_xor(v_, ushort(4));                                                \
        v_ += simd_shuffle_xor(v_, ushort(2));                                                \
        v_ += simd_shuffle_xor(v_, ushort(1));                                                \
        const float v1_ = simd_shuffle(v_, ushort(16));                                       \
        if (lane == 0u) {                                                                     \
          float o0_ = v_;                                                                     \
          float o1_ = v1_;                                                                    \
          if (APPLY_SCORE != 0) {                                                             \
            const float sc_ = float(SCORES[id_]);                                             \
            o0_ *= sc_;                                                                       \
            o1_ *= sc_;                                                                       \
          }                                                                                   \
          H4_M17_STORE2(Y, size_t(p_cur_) * size_t(N) + size_t(n0), o0_, o1_, has_n1);        \
        }                                                                                     \
      } while (0)
#elif H4_S2_SORTED_X != 0
#define H4_M17_S2R2_PAIR(P_IDX_)                                                              \
      do {                                                                                    \
        const uint p_cur_ = (P_IDX_);                                                         \
        const device XT* xp_ = X_ROT + size_t(p_cur_) * size_t(K) + x_off;                    \
        float4 x0_, x1_, x2_, x3_;                                                            \
        h4_load_x16_dev(xp_, x0_, x1_, x2_, x3_);                                             \
        const float lo_ = h4_dot16_wregs_f32(a, b, c, d, x0_, x1_, x2_, x3_);                 \
        h4_load_x16_dev(xp_ + 16u, x0_, x1_, x2_, x3_);                                       \
        const float hi_ = h4_dot16_wregs_f32(e, f, g1, h, x0_, x1_, x2_, x3_);                \
        float v_ = (lo_ + hi_) * ws;                                                          \
        v_ += simd_shuffle_xor(v_, ushort(8));                                                \
        v_ += simd_shuffle_xor(v_, ushort(4));                                                \
        v_ += simd_shuffle_xor(v_, ushort(2));                                                \
        v_ += simd_shuffle_xor(v_, ushort(1));                                                \
        if (sub16 == 0u && active_row) {                                                      \
          const uint id_ = SORTED_PAIR[p_cur_];                                               \
          if (APPLY_SCORE != 0) v_ *= float(SCORES[id_]);                                     \
          Y[size_t(id_) * size_t(N) + size_t(n0) + size_t(half_sg)] = T(v_);                  \
        }                                                                                     \
      } while (0)
#else
#define H4_M17_S2R2_PAIR(P_IDX_)                                                              \
      do {                                                                                    \
        const uint id_ = SORTED_PAIR[(P_IDX_)];                                               \
        const uint r_ = (IS_STAGE1 != 0) ? (id_ / uint(K_TOP)) : id_;                         \
        const device XT* xp_ = X_ROT + size_t(r_) * size_t(K) + x_off;                        \
        float4 x0_, x1_, x2_, x3_;                                                            \
        h4_load_x16_dev(xp_, x0_, x1_, x2_, x3_);                                             \
        const float lo_ = h4_dot16_wregs_f32(a, b, c, d, x0_, x1_, x2_, x3_);                 \
        h4_load_x16_dev(xp_ + 16u, x0_, x1_, x2_, x3_);                                       \
        const float hi_ = h4_dot16_wregs_f32(e, f, g1, h, x0_, x1_, x2_, x3_);                \
        float v_ = (lo_ + hi_) * ws;                                                          \
        v_ += simd_shuffle_xor(v_, ushort(8));                                                \
        v_ += simd_shuffle_xor(v_, ushort(4));                                                \
        v_ += simd_shuffle_xor(v_, ushort(2));                                                \
        v_ += simd_shuffle_xor(v_, ushort(1));                                                \
        if (sub16 == 0u && active_row) {                                                      \
          if (APPLY_SCORE != 0) v_ *= float(SCORES[id_]);                                     \
          Y[size_t(id_) * size_t(N) + size_t(n0) + size_t(half_sg)] = T(v_);                  \
        }                                                                                     \
      } while (0)
#endif
      for (; p + 4u <= p_hi; p += 4u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          H4_M17_S2R2_PAIR(p + j);
        }
      }
      if (p + 2u <= p_hi) {
        H4_M17_S2R2_PAIR(p);
        H4_M17_S2R2_PAIR(p + 1u);
        p += 2u;
      }
      if (p < p_hi) {
        H4_M17_S2R2_PAIR(p);
        p += 1u;
      }
#undef H4_M17_S2R2_PAIR
    } else if (p < p_hi) {
#if H4_S2_SORTED_X != 0
      const device XT* xp = X_ROT + size_t(p) * size_t(K) + x_off;
#else
      const uint id = SORTED_PAIR[p];
      const uint r = (IS_STAGE1 != 0) ? (id / uint(K_TOP)) : id;
      const device XT* xp = X_ROT + size_t(r) * size_t(K) + x_off;
#endif
      const float d0 = h4_dot16_const_f32_dev(pw.xy, m0, xp);
      const float d1 = h4_dot16_const_f32_dev(pw.zw, m1, xp + 16u);
      float tot = (d0 + d1) * ws;
      tot += simd_shuffle_xor(tot, ushort(8));
      tot += simd_shuffle_xor(tot, ushort(4));
      tot += simd_shuffle_xor(tot, ushort(2));
      tot += simd_shuffle_xor(tot, ushort(1));
#if H4_S2_OUT_SORTED != 0
      const float tot1 = simd_shuffle(tot, ushort(16));
      if (lane == 0u) {
        float o0 = tot;
        float o1 = tot1;
        if (APPLY_SCORE != 0) {
#if H4_S2_SORTED_X != 0
          const float sc = float(SCORES[SORTED_PAIR[p]]);
#else
          const float sc = float(SCORES[id]);
#endif
          o0 *= sc;
          o1 *= sc;
        }
        H4_M17_STORE2(Y, size_t(p) * size_t(N) + size_t(n0), o0, o1, has_n1);
      }
#else
      if (sub16 == 0u && active_row) {
#if H4_S2_SORTED_X != 0
        const uint id = SORTED_PAIR[p];
#endif
        if (APPLY_SCORE != 0) tot *= float(SCORES[id]);
        Y[size_t(id) * size_t(N) + size_t(n0) + size_t(half_sg)] = T(tot);
      }
#endif
    }
#else
#ifdef H4_S2_REUSE
    if (p_hi - p >= 4u) {
      float4 a,b,c,d,e,f,g1,h;
      h4_decode16_const_f32(pw.xy, m0, a,b,c,d);
      h4_decode16_const_f32(pw.zw, m1, e,f,g1,h);
      for (; p + 4u <= p_hi; p += 4u) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
          const uint id = SORTED_PAIR[p+j];
          const device XT* x = X_ROT + size_t(id)*512u + x_off;
          float4 x0,x1,x2,x3;
          h4_load_x16_dev(x,x0,x1,x2,x3);
          const float lo = h4_dot16_wregs_f32(a,b,c,d,x0,x1,x2,x3);
          h4_load_x16_dev(x+16u,x0,x1,x2,x3);
          const float hi = h4_dot16_wregs_f32(e,f,g1,h,x0,x1,x2,x3);
          float v = (lo+hi)*ws;
          v += simd_shuffle_xor(v, ushort(8));
          v += simd_shuffle_xor(v, ushort(4));
          v += simd_shuffle_xor(v, ushort(2));
          v += simd_shuffle_xor(v, ushort(1));
          if (sub16 == 0u && active_row)
            Y[size_t(id)*size_t(N)+row_my%size_t(N)] = T(v*float(SCORES[id]));
        }
      }
    }
#endif
    for (; p + 2u <= p_hi; p += 2u) {
      const uint id0 = SORTED_PAIR[p];
      const uint id1 = SORTED_PAIR[p + 1u];
      const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
      const uint r1 = (IS_STAGE1 != 0) ? (id1 / uint(K_TOP)) : id1;
      const device XT* xp0 = X_ROT + size_t(r0) * size_t(K) + x_off;
      const device XT* xp1 = X_ROT + size_t(r1) * size_t(K) + x_off;
      const float d0_0 = h4_dot16_const_f32_dev(pw.xy, m0, xp0);
      const float d0_1 = h4_dot16_const_f32_dev(pw.zw, m1, xp0 + 16u);
      const float d1_0 = h4_dot16_const_f32_dev(pw.xy, m0, xp1);
      const float d1_1 = h4_dot16_const_f32_dev(pw.zw, m1, xp1 + 16u);
      float tot0 = (d0_0 + d0_1) * ws;
      float tot1 = (d1_0 + d1_1) * ws;
      tot0 += simd_shuffle_xor(tot0, ushort(8));
      tot0 += simd_shuffle_xor(tot0, ushort(4));
      tot0 += simd_shuffle_xor(tot0, ushort(2));
      tot0 += simd_shuffle_xor(tot0, ushort(1));
      tot1 += simd_shuffle_xor(tot1, ushort(8));
      tot1 += simd_shuffle_xor(tot1, ushort(4));
      tot1 += simd_shuffle_xor(tot1, ushort(2));
      tot1 += simd_shuffle_xor(tot1, ushort(1));
      if (sub16 == 0u && active_row) {
        if (APPLY_SCORE != 0) {
          tot0 *= float(SCORES[id0]);
          tot1 *= float(SCORES[id1]);
        }
        Y[size_t(id0) * size_t(N) + size_t(n0) + size_t(half_sg)] = T(tot0);
        Y[size_t(id1) * size_t(N) + size_t(n0) + size_t(half_sg)] = T(tot1);
      }
    }
    for (; p < p_hi; ++p) {
      const uint id = SORTED_PAIR[p];
      const uint r = (IS_STAGE1 != 0) ? (id / uint(K_TOP)) : id;
      const device XT* xp = X_ROT + size_t(r) * size_t(K) + x_off;
      const float d0 = h4_dot16_const_f32_dev(pw.xy, m0, xp);
      const float d1 = h4_dot16_const_f32_dev(pw.zw, m1, xp + 16u);
      float tot = (d0 + d1) * ws;
      tot += simd_shuffle_xor(tot, ushort(8));
      tot += simd_shuffle_xor(tot, ushort(4));
      tot += simd_shuffle_xor(tot, ushort(2));
      tot += simd_shuffle_xor(tot, ushort(1));
      if (sub16 == 0u && active_row) {
        if (APPLY_SCORE != 0) tot *= float(SCORES[id]);
        Y[size_t(id) * size_t(N) + size_t(n0) + size_t(half_sg)] = T(tot);
      }
    }
#endif
  }
#if H4_CNT1_FAST != 0
  }
#endif
#endif
} else {
#if H4_S1_SWIGLU != 0
const int n0 = int(thread_position_in_grid.y);
if (n0 >= N) return;
const bool has_n1 = true;
const size_t row_idx0 = size_t(ex) * size_t(2 * N) + size_t(n0);
const device uchar* w_row0 = W + row_idx0 * size_t(K / 2);
const device uchar* w_row1 = w_row0 + size_t(N) * size_t(K / 2);
const size_t ms_base0 = row_idx0 * size_t(NB);
const size_t ms_base1 = ms_base0 + size_t(N) * size_t(NB);
#else
const int n0 = int(thread_position_in_grid.y) * 2;
if (n0 >= N) return;
const bool has_n1 = (n0 + 1 < N);
const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
const device uchar* w_row0 = W + row_idx0 * size_t(K / 2);
const device uchar* w_row1 = has_n1 ? (w_row0 + size_t(K / 2)) : w_row0;
const size_t ms_base0 = row_idx0 * size_t(NB);
const size_t ms_base1 = ms_base0 + size_t(NB);
#endif

if constexpr (NB >= 4) {
  constexpr int NB4 = NB & ~3;
  const uint blk4 = lane >> 3;
  const uint chunk32 = lane & 7u;
  const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
  const uint x_lane_off = blk4 * 256u + chunk32 * 32u;

#if H4_S1_REUSE == 2
#ifndef H4_M17_S1_PCHUNK
#define H4_M17_S1_PCHUNK 8
#endif
  static_assert(H4_M17_S1_PCHUNK == 4 || H4_M17_S1_PCHUNK == 8, "H4_M17_S1_PCHUNK must be 4 or 8");
  if (p_lo >= p_hi) return;
  const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];
  const uint m_sh = (chunk32 & 3u) * 8u;

#if H4_M17_S1_PCHUNK == 8
#define H4_M17_S1RL_N2_DOT16_TAIL(W00_, W01_, W02_, W03_, W10_, W11_, W12_, W13_, XK_OFF_) \
  do {                                                                                      \
    if (p_cnt > 4u) {                                                                       \
      h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[4] + (XK_OFF_), d0_, d1_); \
      a0[4] = metal::fma(d0_, ws0, a0[4]);                                                  \
      a1[4] = metal::fma(d1_, ws1, a1[4]);                                                  \
      if (p_cnt > 5u) {                                                                     \
        h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[5] + (XK_OFF_), d0_, d1_); \
        a0[5] = metal::fma(d0_, ws0, a0[5]);                                                \
        a1[5] = metal::fma(d1_, ws1, a1[5]);                                                \
        if (p_cnt > 6u) {                                                                   \
          h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[6] + (XK_OFF_), d0_, d1_); \
          a0[6] = metal::fma(d0_, ws0, a0[6]);                                              \
          a1[6] = metal::fma(d1_, ws1, a1[6]);                                              \
          if (p_cnt > 7u) {                                                                 \
            h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[7] + (XK_OFF_), d0_, d1_); \
            a0[7] = metal::fma(d0_, ws0, a0[7]);                                            \
            a1[7] = metal::fma(d1_, ws1, a1[7]);                                            \
          }                                                                                 \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  } while (0)
#define H4_M17_S1RL_N1_DOT16_TAIL(W00_, W01_, W02_, W03_, XK_OFF_)                         \
  do {                                                                                      \
    if (p_cnt > 4u) {                                                                       \
      a0[4] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[4] + (XK_OFF_)), ws0, a0[4]); \
      if (p_cnt > 5u) {                                                                     \
        a0[5] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[5] + (XK_OFF_)), ws0, a0[5]); \
        if (p_cnt > 6u) {                                                                   \
          a0[6] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[6] + (XK_OFF_)), ws0, a0[6]); \
          if (p_cnt > 7u) {                                                                 \
            a0[7] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[7] + (XK_OFF_)), ws0, a0[7]); \
          }                                                                                 \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  } while (0)
#else
#define H4_M17_S1RL_N2_DOT16_TAIL(W00_, W01_, W02_, W03_, W10_, W11_, W12_, W13_, XK_OFF_) do { } while (0)
#define H4_M17_S1RL_N1_DOT16_TAIL(W00_, W01_, W02_, W03_, XK_OFF_) do { } while (0)
#endif

#define H4_M17_S1RL_N2_DOT16(W00_, W01_, W02_, W03_, W10_, W11_, W12_, W13_, XK_OFF_)      \
  do {                                                                                      \
    const size_t xk_off_ = (XK_OFF_);                                                       \
    float d0_, d1_;                                                                         \
    h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[0] + xk_off_, d0_, d1_); \
    a0[0] = metal::fma(d0_, ws0, a0[0]);                                                    \
    a1[0] = metal::fma(d1_, ws1, a1[0]);                                                    \
    if (p_cnt > 1u) {                                                                       \
      h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[1] + xk_off_, d0_, d1_); \
      a0[1] = metal::fma(d0_, ws0, a0[1]);                                                  \
      a1[1] = metal::fma(d1_, ws1, a1[1]);                                                  \
      if (p_cnt > 2u) {                                                                     \
        h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[2] + xk_off_, d0_, d1_); \
        a0[2] = metal::fma(d0_, ws0, a0[2]);                                                \
        a1[2] = metal::fma(d1_, ws1, a1[2]);                                                \
        if (p_cnt > 3u) {                                                                   \
          h4_dot16_h4_2row_dev((W00_), (W01_), (W02_), (W03_), (W10_), (W11_), (W12_), (W13_), xp[3] + xk_off_, d0_, d1_); \
          a0[3] = metal::fma(d0_, ws0, a0[3]);                                              \
          a1[3] = metal::fma(d1_, ws1, a1[3]);                                              \
          H4_M17_S1RL_N2_DOT16_TAIL(W00_, W01_, W02_, W03_, W10_, W11_, W12_, W13_, xk_off_); \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  } while (0)

#define H4_M17_S1RL_N1_DOT16(W00_, W01_, W02_, W03_, XK_OFF_)                              \
  do {                                                                                      \
    const size_t xk_off_ = (XK_OFF_);                                                       \
    a0[0] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[0] + xk_off_), ws0, a0[0]); \
    if (p_cnt > 1u) {                                                                       \
      a0[1] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[1] + xk_off_), ws0, a0[1]); \
      if (p_cnt > 2u) {                                                                     \
        a0[2] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[2] + xk_off_), ws0, a0[2]); \
        if (p_cnt > 3u) {                                                                   \
          a0[3] = metal::fma(h4_dot16_h4_dev((W00_), (W01_), (W02_), (W03_), xp[3] + xk_off_), ws0, a0[3]); \
          H4_M17_S1RL_N1_DOT16_TAIL(W00_, W01_, W02_, W03_, xk_off_);                      \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  } while (0)

  for (uint p0 = p_lo; p0 < p_hi; p0 += uint(H4_M17_S1_PCHUNK)) {
    const uint p_cnt = metal::min(uint(H4_M17_S1_PCHUNK), p_hi - p0);
    const uint id_lane = (lane < p_cnt) ? SORTED_PAIR[p0 + lane] : 0u;
    const uint r_lane = (IS_STAGE1 != 0) ? (id_lane / uint(K_TOP)) : id_lane;

    const device XT* xp[H4_M17_S1_PCHUNK];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < uint(H4_M17_S1_PCHUNK); ++j) {
      xp[j] = X_ROT + size_t(simd_shuffle(r_lane, ushort(j))) * size_t(K) + size_t(x_lane_off);
    }

    float a0[H4_M17_S1_PCHUNK];
    float a1[H4_M17_S1_PCHUNK];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < uint(H4_M17_S1_PCHUNK); ++j) {
      a0[j] = 0.0f;
      a1[j] = 0.0f;
    }

    if (has_n1) {
      uint4 pw0_cur = *(const device uint4*)(w_row0 + w_lane_off);
      uint4 pw1_cur = *(const device uint4*)(w_row1 + w_lane_off);
      ulong m64_0_cur_l = (lane < 4u) ? ulong(MS[ms_base0 + size_t(lane)]) : 0ul;
      ulong m64_1_cur_l = (lane < 4u) ? ulong(MS[ms_base1 + size_t(lane)]) : 0ul;
      float ws0_cur_l = (lane < 4u) ? WS[ms_base0 + size_t(lane)] : 0.0f;
      float ws1_cur_l = (lane < 4u) ? WS[ms_base1 + size_t(lane)] : 0.0f;

      for (int g0 = 0; g0 < NB4; g0 += 4) {
        const int g_nxt = g0 + 4;
        const bool has_nxt = (g_nxt < NB4);
        uint4 pw0_nxt = uint4(0u);
        uint4 pw1_nxt = uint4(0u);
        ulong m64_0_nxt_l = 0ul;
        ulong m64_1_nxt_l = 0ul;
        float ws0_nxt_l = 0.0f;
        float ws1_nxt_l = 0.0f;
        if (has_nxt) {
          pw0_nxt = *(const device uint4*)(w_row0 + size_t(g_nxt) * 128u + w_lane_off);
          pw1_nxt = *(const device uint4*)(w_row1 + size_t(g_nxt) * 128u + w_lane_off);
          if (lane < 4u) {
            m64_0_nxt_l = ulong(MS[ms_base0 + size_t(g_nxt) + size_t(lane)]);
            m64_1_nxt_l = ulong(MS[ms_base1 + size_t(g_nxt) + size_t(lane)]);
            ws0_nxt_l = WS[ms_base0 + size_t(g_nxt) + size_t(lane)];
            ws1_nxt_l = WS[ms_base1 + size_t(g_nxt) + size_t(lane)];
          }
        }

        const uint m0_lo = simd_shuffle(uint(m64_0_cur_l & 0xFFFFFFFFul), ushort(blk4));
        const uint m0_hi = simd_shuffle(uint(m64_0_cur_l >> 32), ushort(blk4));
        const uint m1_lo = simd_shuffle(uint(m64_1_cur_l & 0xFFFFFFFFul), ushort(blk4));
        const uint m1_hi = simd_shuffle(uint(m64_1_cur_l >> 32), ushort(blk4));
        const float ws0 = simd_shuffle(ws0_cur_l, ushort(blk4));
        const float ws1 = simd_shuffle(ws1_cur_l, ushort(blk4));
        const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
        const uint m1_w = (chunk32 < 4u) ? m1_lo : m1_hi;
        const uint m00 = (m0_w >> m_sh) & 0xFu;
        const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
        const uint m01 = (m1_w >> m_sh) & 0xFu;
        const uint m11 = (m1_w >> (m_sh + 4u)) & 0xFu;
        const size_t gk_off = size_t(g0) * 256u;

        half4 w00, w01, w02, w03;
        half4 w10, w11, w12, w13;
        H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.xy, m00, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1_cur.xy, m01, lut_pos_lane, w10, w11, w12, w13);
        H4_M17_S1RL_N2_DOT16(w00, w01, w02, w03, w10, w11, w12, w13, gk_off);

        H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.zw, m10, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1_cur.zw, m11, lut_pos_lane, w10, w11, w12, w13);
        H4_M17_S1RL_N2_DOT16(w00, w01, w02, w03, w10, w11, w12, w13, gk_off + 16u);

        pw0_cur = pw0_nxt;
        pw1_cur = pw1_nxt;
        m64_0_cur_l = m64_0_nxt_l;
        m64_1_cur_l = m64_1_nxt_l;
        ws0_cur_l = ws0_nxt_l;
        ws1_cur_l = ws1_nxt_l;
      }
      if constexpr ((NB & 3) != 0) {
        constexpr int NB_REM = NB - NB4;
        const int g_tail = NB4 + int(blk4);
        const bool live_g = (g_tail < NB);
        const int g_safe = metal::min(g_tail, NB - 1);
        const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
        const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
        const ulong m64_0_l = (int(lane) < NB_REM) ? ulong(MS[ms_base0 + size_t(NB4) + size_t(lane)]) : 0ul;
        const ulong m64_1_l = (int(lane) < NB_REM) ? ulong(MS[ms_base1 + size_t(NB4) + size_t(lane)]) : 0ul;
        const float ws0_l = (int(lane) < NB_REM) ? WS[ms_base0 + size_t(NB4) + size_t(lane)] : 0.0f;
        const float ws1_l = (int(lane) < NB_REM) ? WS[ms_base1 + size_t(NB4) + size_t(lane)] : 0.0f;
        const ushort b_src = ushort(metal::min(int(blk4), NB_REM - 1));
        const uint m0_lo = simd_shuffle(uint(m64_0_l & 0xFFFFFFFFul), b_src);
        const uint m0_hi = simd_shuffle(uint(m64_0_l >> 32), b_src);
        const uint m1_lo = simd_shuffle(uint(m64_1_l & 0xFFFFFFFFul), b_src);
        const uint m1_hi = simd_shuffle(uint(m64_1_l >> 32), b_src);
        const float ws0_sh = simd_shuffle(ws0_l, b_src);
        const float ws1_sh = simd_shuffle(ws1_l, b_src);
        const float ws0 = live_g ? ws0_sh : 0.0f;
        const float ws1 = live_g ? ws1_sh : 0.0f;
        const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
        const uint m1_w = (chunk32 < 4u) ? m1_lo : m1_hi;
        const uint m00 = (m0_w >> m_sh) & 0xFu;
        const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
        const uint m01 = (m1_w >> m_sh) & 0xFu;
        const uint m11 = (m1_w >> (m_sh + 4u)) & 0xFu;
        const size_t gk_tail = size_t(g_safe - int(blk4)) * 256u;

        half4 w00, w01, w02, w03;
        half4 w10, w11, w12, w13;
        H4_DECODE_U2_REG_LUT_SYM_H4(pw0.xy, m00, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1.xy, m01, lut_pos_lane, w10, w11, w12, w13);
        if (live_g) {
          H4_M17_S1RL_N2_DOT16(w00, w01, w02, w03, w10, w11, w12, w13, gk_tail);
        }

        H4_DECODE_U2_REG_LUT_SYM_H4(pw0.zw, m10, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1.zw, m11, lut_pos_lane, w10, w11, w12, w13);
        if (live_g) {
          H4_M17_S1RL_N2_DOT16(w00, w01, w02, w03, w10, w11, w12, w13, gk_tail + 16u);
        }
      }
    } else {
      if constexpr ((N & 1) != 0) {
        uint4 pw0_cur = *(const device uint4*)(w_row0 + w_lane_off);
        ulong m64_0_cur_l = (lane < 4u) ? ulong(MS[ms_base0 + size_t(lane)]) : 0ul;
        float ws0_cur_l = (lane < 4u) ? WS[ms_base0 + size_t(lane)] : 0.0f;

        for (int g0 = 0; g0 < NB4; g0 += 4) {
          const int g_nxt = g0 + 4;
          const bool has_nxt = (g_nxt < NB4);
          uint4 pw0_nxt = uint4(0u);
          ulong m64_0_nxt_l = 0ul;
          float ws0_nxt_l = 0.0f;
          if (has_nxt) {
            pw0_nxt = *(const device uint4*)(w_row0 + size_t(g_nxt) * 128u + w_lane_off);
            if (lane < 4u) {
              m64_0_nxt_l = ulong(MS[ms_base0 + size_t(g_nxt) + size_t(lane)]);
              ws0_nxt_l = WS[ms_base0 + size_t(g_nxt) + size_t(lane)];
            }
          }

          const uint m0_lo = simd_shuffle(uint(m64_0_cur_l & 0xFFFFFFFFul), ushort(blk4));
          const uint m0_hi = simd_shuffle(uint(m64_0_cur_l >> 32), ushort(blk4));
          const float ws0 = simd_shuffle(ws0_cur_l, ushort(blk4));
          const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
          const uint m00 = (m0_w >> m_sh) & 0xFu;
          const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
          const size_t gk_off = size_t(g0) * 256u;

          half4 w00, w01, w02, w03;
          H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.xy, m00, lut_pos_lane, w00, w01, w02, w03);
          H4_M17_S1RL_N1_DOT16(w00, w01, w02, w03, gk_off);

          H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.zw, m10, lut_pos_lane, w00, w01, w02, w03);
          H4_M17_S1RL_N1_DOT16(w00, w01, w02, w03, gk_off + 16u);

          pw0_cur = pw0_nxt;
          m64_0_cur_l = m64_0_nxt_l;
          ws0_cur_l = ws0_nxt_l;
        }
        if constexpr ((NB & 3) != 0) {
          constexpr int NB_REM = NB - NB4;
          const int g_tail = NB4 + int(blk4);
          const bool live_g = (g_tail < NB);
          const int g_safe = metal::min(g_tail, NB - 1);
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
          const ulong m64_0_l = (int(lane) < NB_REM) ? ulong(MS[ms_base0 + size_t(NB4) + size_t(lane)]) : 0ul;
          const float ws0_l = (int(lane) < NB_REM) ? WS[ms_base0 + size_t(NB4) + size_t(lane)] : 0.0f;
          const ushort b_src = ushort(metal::min(int(blk4), NB_REM - 1));
          const uint m0_lo = simd_shuffle(uint(m64_0_l & 0xFFFFFFFFul), b_src);
          const uint m0_hi = simd_shuffle(uint(m64_0_l >> 32), b_src);
          const float ws0_sh = simd_shuffle(ws0_l, b_src);
          const float ws0 = live_g ? ws0_sh : 0.0f;
          const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
          const uint m00 = (m0_w >> m_sh) & 0xFu;
          const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
          const size_t gk_tail = size_t(g_safe - int(blk4)) * 256u;

          half4 w00, w01, w02, w03;
          H4_DECODE_U2_REG_LUT_SYM_H4(pw0.xy, m00, lut_pos_lane, w00, w01, w02, w03);
          if (live_g) {
            H4_M17_S1RL_N1_DOT16(w00, w01, w02, w03, gk_tail);
          }

          H4_DECODE_U2_REG_LUT_SYM_H4(pw0.zw, m10, lut_pos_lane, w00, w01, w02, w03);
          if (live_g) {
            H4_M17_S1RL_N1_DOT16(w00, w01, w02, w03, gk_tail + 16u);
          }
        }
      }
    }

    float my_v0 = 0.0f;
    float my_v1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < uint(H4_M17_S1_PCHUNK); ++j) {
      if (j < p_cnt) {
        const float tv0 = simd_sum(a0[j]);
        const float tv1 = has_n1 ? simd_sum(a1[j]) : 0.0f;
        if (lane == j) {
          my_v0 = tv0;
          my_v1 = tv1;
        }
      }
    }
    if (lane < p_cnt) {
      if (APPLY_SCORE != 0) {
        const float sc_ = float(SCORES[id_lane]);
        my_v0 *= sc_;
        my_v1 *= sc_;
      }
      const size_t out_row = (H4_OUT_SORTED != 0) ? size_t(p0 + lane) : size_t(id_lane);
      H4_M17_STORE2(Y, out_row * size_t(N) + size_t(n0), my_v0, my_v1, has_n1);
    }
  }
#undef H4_M17_S1RL_N2_DOT16_TAIL
#undef H4_M17_S1RL_N1_DOT16_TAIL
#undef H4_M17_S1RL_N2_DOT16
#undef H4_M17_S1RL_N1_DOT16
#elif H4_S1_REUSE == 1
  const uint m_sh0 = chunk32 * 8u;
  const uint m_sh1 = m_sh0 + 4u;
  for (uint p0 = p_lo; p0 < p_hi; p0 += 4u) {
    const uint p_cnt = min(4u, p_hi - p0);
    if (p_cnt == 1u) {
      const uint id0 = SORTED_PAIR[p0];
      const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
      const device XT* x_ptr0 = X_ROT + size_t(r0) * size_t(K);
      float a00 = 0.0f;
      float a01 = 0.0f;
      if (has_n1) {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
          const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
          const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g0) * 128u + w_lane_off);
          const ulong m64_0 = ulong(MS[g_idx0]);
          const ulong m64_1 = ulong(MS[g_idx1]);
          const float ws0 = WS[g_idx0];
          const float ws1 = WS[g_idx1];
          const device XT* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
          float4 x0, x1, x2, x3;
          h4_load_x16_dev(xp, x0, x1, x2, x3);
          const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
          const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          a00 = metal::fma(d0_0 + d1_0, ws0, a00);
          a01 = metal::fma(d0_1 + d1_1, ws1, a01);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
            const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(NB4) * 128u + w_lane_off);
            const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
            const ulong m64_1 = ulong(MS[ms_base1 + size_t(g_tail)]);
            const float ws0 = WS[ms_base0 + size_t(g_tail)];
            const float ws1 = WS[ms_base1 + size_t(g_tail)];
            const device XT* xp = x_ptr0 + size_t(NB4) * 256u + x_lane_off;
            float4 x0, x1, x2, x3;
            h4_load_x16_dev(xp, x0, x1, x2, x3);
            const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
            const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
            h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
            const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
            const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
            a00 = metal::fma(d0_0 + d1_0, ws0, a00);
            a01 = metal::fma(d0_1 + d1_1, ws1, a01);
          }
        }
      } else {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
          const ulong m64_0 = ulong(MS[g_idx0]);
          const float ws0 = WS[g_idx0];
          const device XT* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
          float4 x0, x1, x2, x3;
          h4_load_x16_dev(xp, x0, x1, x2, x3);
          const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
          const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          a00 = metal::fma(d0_0 + d1_0, ws0, a00);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
            const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
            const float ws0 = WS[ms_base0 + size_t(g_tail)];
            const device XT* xp = x_ptr0 + size_t(NB4) * 256u + x_lane_off;
            float4 x0, x1, x2, x3;
            h4_load_x16_dev(xp, x0, x1, x2, x3);
            const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
            h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
            const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
            a00 = metal::fma(d0_0 + d1_0, ws0, a00);
          }
        }
      }
      float t00 = simd_sum(a00);
      float t01 = has_n1 ? simd_sum(a01) : 0.0f;
      if (lane == 0u) {
        if (APPLY_SCORE != 0) {
          const float s0 = float(SCORES[id0]);
          t00 *= s0;
          t01 *= s0;
        }
        const size_t y0 = size_t(id0) * size_t(N) + size_t(n0);
        Y[y0] = T(t00);
        if (has_n1) Y[y0 + 1u] = T(t01);
      }
    } else {
      const uint r0 = (IS_STAGE1 != 0) ? (SORTED_PAIR[p0] / uint(K_TOP)) : SORTED_PAIR[p0];
      const uint r1 = (IS_STAGE1 != 0) ? (SORTED_PAIR[p0 + 1u] / uint(K_TOP)) : SORTED_PAIR[p0 + 1u];
      const uint r2 = (p_cnt > 2u) ? ((IS_STAGE1 != 0) ? (SORTED_PAIR[p0 + 2u] / uint(K_TOP)) : SORTED_PAIR[p0 + 2u]) : 0u;
      const uint r3 = (p_cnt > 3u) ? ((IS_STAGE1 != 0) ? (SORTED_PAIR[p0 + 3u] / uint(K_TOP)) : SORTED_PAIR[p0 + 3u]) : 0u;

      float a00 = 0.0f, a01 = 0.0f;
      float a10 = 0.0f, a11 = 0.0f;
      float a20 = 0.0f, a21 = 0.0f;
      float a30 = 0.0f, a31 = 0.0f;

#define H4_M17_S1R_N2_WORD(W0_, W1_, M0_, M1_, XBASE_)                                        \
      do {                                                                                    \
        float4 w0_a_, w0_b_, w1_a_, w1_b_;                                                    \
        h4_decode8_const_f32((W0_), (M0_), w0_a_, w0_b_);                                     \
        h4_decode8_const_f32((W1_), (M1_), w1_a_, w1_b_);                                     \
        float4 xa_, xb_;                                                                      \
        h4_load_x8_dev((XBASE_) + size_t(r0) * size_t(K), xa_, xb_);                          \
        a00 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a00);                \
        a01 = metal::fma(h4_dot8_wregs_f32(w1_a_, w1_b_, xa_, xb_), ws1, a01);                \
        h4_load_x8_dev((XBASE_) + size_t(r1) * size_t(K), xa_, xb_);                          \
        a10 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a10);                \
        a11 = metal::fma(h4_dot8_wregs_f32(w1_a_, w1_b_, xa_, xb_), ws1, a11);                \
        if (p_cnt > 2u) {                                                                     \
          h4_load_x8_dev((XBASE_) + size_t(r2) * size_t(K), xa_, xb_);                        \
          a20 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a20);              \
          a21 = metal::fma(h4_dot8_wregs_f32(w1_a_, w1_b_, xa_, xb_), ws1, a21);              \
        }                                                                                     \
        if (p_cnt > 3u) {                                                                     \
          h4_load_x8_dev((XBASE_) + size_t(r3) * size_t(K), xa_, xb_);                        \
          a30 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a30);              \
          a31 = metal::fma(h4_dot8_wregs_f32(w1_a_, w1_b_, xa_, xb_), ws1, a31);              \
        }                                                                                     \
      } while (0)
#define H4_M17_S1R_N2_STEP(W_BYTE_OFF_, MS_OFF_, XK_OFF_)                                     \
      do {                                                                                    \
        const uint4 pw0 = *(const device uint4*)(w_row0 + (W_BYTE_OFF_) + w_lane_off);        \
        const uint4 pw1 = *(const device uint4*)(w_row1 + (W_BYTE_OFF_) + w_lane_off);        \
        const ulong m64_0 = ulong(MS[ms_base0 + (MS_OFF_)]);                                  \
        const ulong m64_1 = ulong(MS[ms_base1 + (MS_OFF_)]);                                  \
        const float ws0 = WS[ms_base0 + (MS_OFF_)];                                           \
        const float ws1 = WS[ms_base1 + (MS_OFF_)];                                           \
        const uint m_pack = uint((m64_0 >> m_sh0) & 0xFul)                                    \
                          | (uint((m64_1 >> m_sh0) & 0xFul) << 8)                             \
                          | (uint((m64_0 >> m_sh1) & 0xFul) << 16)                            \
                          | (uint((m64_1 >> m_sh1) & 0xFul) << 24);                           \
        const device XT* x_base = X_ROT + (XK_OFF_) + size_t(x_lane_off);                     \
        H4_M17_S1R_N2_WORD(pw0.x, pw1.x, m_pack & 0xFu, (m_pack >> 8) & 0xFu, x_base);        \
        H4_M17_S1R_N2_WORD(pw0.y, pw1.y, m_pack & 0xFu, (m_pack >> 8) & 0xFu, x_base + 8u);   \
        H4_M17_S1R_N2_WORD(pw0.z, pw1.z, (m_pack >> 16) & 0xFu, m_pack >> 24, x_base + 16u);  \
        H4_M17_S1R_N2_WORD(pw0.w, pw1.w, (m_pack >> 16) & 0xFu, m_pack >> 24, x_base + 24u);  \
      } while (0)
#define H4_M17_S1R_N1_WORD(W0_, M0_, XBASE_)                                                  \
      do {                                                                                    \
        float4 w0_a_, w0_b_;                                                                  \
        h4_decode8_const_f32((W0_), (M0_), w0_a_, w0_b_);                                     \
        float4 xa_, xb_;                                                                      \
        h4_load_x8_dev((XBASE_) + size_t(r0) * size_t(K), xa_, xb_);                          \
        a00 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a00);                \
        h4_load_x8_dev((XBASE_) + size_t(r1) * size_t(K), xa_, xb_);                          \
        a10 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a10);                \
        if (p_cnt > 2u) {                                                                     \
          h4_load_x8_dev((XBASE_) + size_t(r2) * size_t(K), xa_, xb_);                        \
          a20 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a20);              \
        }                                                                                     \
        if (p_cnt > 3u) {                                                                     \
          h4_load_x8_dev((XBASE_) + size_t(r3) * size_t(K), xa_, xb_);                        \
          a30 = metal::fma(h4_dot8_wregs_f32(w0_a_, w0_b_, xa_, xb_), ws0, a30);              \
        }                                                                                     \
      } while (0)
#define H4_M17_S1R_N1_STEP(W_BYTE_OFF_, MS_OFF_, XK_OFF_)                                     \
      do {                                                                                    \
        const uint4 pw0 = *(const device uint4*)(w_row0 + (W_BYTE_OFF_) + w_lane_off);        \
        const ulong m64_0 = ulong(MS[ms_base0 + (MS_OFF_)]);                                  \
        const float ws0 = WS[ms_base0 + (MS_OFF_)];                                           \
        const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);                                      \
        const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);                                      \
        const device XT* x_base = X_ROT + (XK_OFF_) + size_t(x_lane_off);                     \
        H4_M17_S1R_N1_WORD(pw0.x, m00, x_base);                                               \
        H4_M17_S1R_N1_WORD(pw0.y, m00, x_base + 8u);                                          \
        H4_M17_S1R_N1_WORD(pw0.z, m10, x_base + 16u);                                         \
        H4_M17_S1R_N1_WORD(pw0.w, m10, x_base + 24u);                                         \
      } while (0)

      if (has_n1) {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          H4_M17_S1R_N2_STEP(size_t(g0) * 128u, size_t(g0) + size_t(blk4), size_t(g0) * 256u);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            H4_M17_S1R_N2_STEP(size_t(NB4) * 128u, size_t(g_tail), size_t(NB4) * 256u);
          }
        }
      } else {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          H4_M17_S1R_N1_STEP(size_t(g0) * 128u, size_t(g0) + size_t(blk4), size_t(g0) * 256u);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            H4_M17_S1R_N1_STEP(size_t(NB4) * 128u, size_t(g_tail), size_t(NB4) * 256u);
          }
        }
      }
#undef H4_M17_S1R_N2_WORD
#undef H4_M17_S1R_N2_STEP
#undef H4_M17_S1R_N1_WORD
#undef H4_M17_S1R_N1_STEP

      float t00 = simd_sum(a00);
      float t01 = has_n1 ? simd_sum(a01) : 0.0f;
      float t10 = simd_sum(a10);
      float t11 = has_n1 ? simd_sum(a11) : 0.0f;
      float t20 = (p_cnt > 2u) ? simd_sum(a20) : 0.0f;
      float t21 = (p_cnt > 2u && has_n1) ? simd_sum(a21) : 0.0f;
      float t30 = (p_cnt > 3u) ? simd_sum(a30) : 0.0f;
      float t31 = (p_cnt > 3u && has_n1) ? simd_sum(a31) : 0.0f;
      if (lane == 0u) {
        const uint id0 = SORTED_PAIR[p0];
        const uint id1 = SORTED_PAIR[p0 + 1u];
        const uint id2 = (p_cnt > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
        const uint id3 = (p_cnt > 3u) ? SORTED_PAIR[p0 + 3u] : id0;
        if (APPLY_SCORE != 0) {
          const float s0 = float(SCORES[id0]); t00 *= s0; t01 *= s0;
          const float s1 = float(SCORES[id1]); t10 *= s1; t11 *= s1;
          if (p_cnt > 2u) { const float s2 = float(SCORES[id2]); t20 *= s2; t21 *= s2; }
          if (p_cnt > 3u) { const float s3 = float(SCORES[id3]); t30 *= s3; t31 *= s3; }
        }
        const size_t y0 = size_t(id0) * size_t(N) + size_t(n0);
        Y[y0] = T(t00);
        if (has_n1) Y[y0 + 1u] = T(t01);
        const size_t y1 = size_t(id1) * size_t(N) + size_t(n0);
        Y[y1] = T(t10);
        if (has_n1) Y[y1 + 1u] = T(t11);
        if (p_cnt > 2u) {
          const size_t y2 = size_t(id2) * size_t(N) + size_t(n0);
          Y[y2] = T(t20);
          if (has_n1) Y[y2 + 1u] = T(t21);
        }
        if (p_cnt > 3u) {
          const size_t y3 = size_t(id3) * size_t(N) + size_t(n0);
          Y[y3] = T(t30);
          if (has_n1) Y[y3 + 1u] = T(t31);
        }
      }
    }
  }
#else
  const uint m_sh0 = chunk32 * 8u;
  const uint m_sh1 = m_sh0 + 4u;
  if (p_lo + 1u == p_hi) {
    const uint id0 = SORTED_PAIR[p_lo];
    const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
    const device XT* x_ptr0 = X_ROT + size_t(r0) * size_t(K);
    float a00 = 0.0f;
    float a01 = 0.0f;
#if H4_CNT1_FAST != 0
    const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];
    const uint m_sh = (chunk32 & 3u) * 8u;
    if (has_n1) {
      uint4 pw0_cur = *(const device uint4*)(w_row0 + w_lane_off);
      uint4 pw1_cur = *(const device uint4*)(w_row1 + w_lane_off);
      ulong m64_0_cur_l = (lane < 4u) ? ulong(MS[ms_base0 + size_t(lane)]) : 0ul;
      ulong m64_1_cur_l = (lane < 4u) ? ulong(MS[ms_base1 + size_t(lane)]) : 0ul;
      float ws0_cur_l = (lane < 4u) ? WS[ms_base0 + size_t(lane)] : 0.0f;
      float ws1_cur_l = (lane < 4u) ? WS[ms_base1 + size_t(lane)] : 0.0f;

      for (int g0 = 0; g0 < NB4; g0 += 4) {
        const int g_nxt = g0 + 4;
        const bool has_nxt = (g_nxt < NB4);
        uint4 pw0_nxt = uint4(0u);
        uint4 pw1_nxt = uint4(0u);
        ulong m64_0_nxt_l = 0ul;
        ulong m64_1_nxt_l = 0ul;
        float ws0_nxt_l = 0.0f;
        float ws1_nxt_l = 0.0f;
        if (has_nxt) {
          pw0_nxt = *(const device uint4*)(w_row0 + size_t(g_nxt) * 128u + w_lane_off);
          pw1_nxt = *(const device uint4*)(w_row1 + size_t(g_nxt) * 128u + w_lane_off);
          if (lane < 4u) {
            m64_0_nxt_l = ulong(MS[ms_base0 + size_t(g_nxt) + size_t(lane)]);
            m64_1_nxt_l = ulong(MS[ms_base1 + size_t(g_nxt) + size_t(lane)]);
            ws0_nxt_l = WS[ms_base0 + size_t(g_nxt) + size_t(lane)];
            ws1_nxt_l = WS[ms_base1 + size_t(g_nxt) + size_t(lane)];
          }
        }

        const uint m0_lo = simd_shuffle(uint(m64_0_cur_l & 0xFFFFFFFFul), ushort(blk4));
        const uint m0_hi = simd_shuffle(uint(m64_0_cur_l >> 32), ushort(blk4));
        const uint m1_lo = simd_shuffle(uint(m64_1_cur_l & 0xFFFFFFFFul), ushort(blk4));
        const uint m1_hi = simd_shuffle(uint(m64_1_cur_l >> 32), ushort(blk4));
        const float ws0 = simd_shuffle(ws0_cur_l, ushort(blk4));
        const float ws1 = simd_shuffle(ws1_cur_l, ushort(blk4));
        const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
        const uint m1_w = (chunk32 < 4u) ? m1_lo : m1_hi;
        const uint m00 = (m0_w >> m_sh) & 0xFu;
        const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
        const uint m01 = (m1_w >> m_sh) & 0xFu;
        const uint m11 = (m1_w >> (m_sh + 4u)) & 0xFu;

        const device XT* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
        half4 w00, w01, w02, w03;
        half4 w10, w11, w12, w13;
        float d0_0, d0_1, d1_0, d1_1;
        H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.xy, m00, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1_cur.xy, m01, lut_pos_lane, w10, w11, w12, w13);
        h4_dot16_h4_2row_dev(w00, w01, w02, w03, w10, w11, w12, w13, xp, d0_0, d0_1);

        H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.zw, m10, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1_cur.zw, m11, lut_pos_lane, w10, w11, w12, w13);
        h4_dot16_h4_2row_dev(w00, w01, w02, w03, w10, w11, w12, w13, xp + 16u, d1_0, d1_1);

        a00 = metal::fma(d0_0 + d1_0, ws0, a00);
        a01 = metal::fma(d0_1 + d1_1, ws1, a01);

        pw0_cur = pw0_nxt;
        pw1_cur = pw1_nxt;
        m64_0_cur_l = m64_0_nxt_l;
        m64_1_cur_l = m64_1_nxt_l;
        ws0_cur_l = ws0_nxt_l;
        ws1_cur_l = ws1_nxt_l;
      }
      if constexpr ((NB & 3) != 0) {
        constexpr int NB_REM = NB - NB4;
        const int g_tail = NB4 + int(blk4);
        const bool live_g = (g_tail < NB);
        const int g_safe = metal::min(g_tail, NB - 1);
        const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
        const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
        const ulong m64_0_l = (int(lane) < NB_REM) ? ulong(MS[ms_base0 + size_t(NB4) + size_t(lane)]) : 0ul;
        const ulong m64_1_l = (int(lane) < NB_REM) ? ulong(MS[ms_base1 + size_t(NB4) + size_t(lane)]) : 0ul;
        const float ws0_l = (int(lane) < NB_REM) ? WS[ms_base0 + size_t(NB4) + size_t(lane)] : 0.0f;
        const float ws1_l = (int(lane) < NB_REM) ? WS[ms_base1 + size_t(NB4) + size_t(lane)] : 0.0f;
        const ushort b_src = ushort(metal::min(int(blk4), NB_REM - 1));
        const uint m0_lo = simd_shuffle(uint(m64_0_l & 0xFFFFFFFFul), b_src);
        const uint m0_hi = simd_shuffle(uint(m64_0_l >> 32), b_src);
        const uint m1_lo = simd_shuffle(uint(m64_1_l & 0xFFFFFFFFul), b_src);
        const uint m1_hi = simd_shuffle(uint(m64_1_l >> 32), b_src);
        const float ws0_sh = simd_shuffle(ws0_l, b_src);
        const float ws1_sh = simd_shuffle(ws1_l, b_src);
        const float ws0 = live_g ? ws0_sh : 0.0f;
        const float ws1 = live_g ? ws1_sh : 0.0f;
        const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
        const uint m1_w = (chunk32 < 4u) ? m1_lo : m1_hi;
        const uint m00 = (m0_w >> m_sh) & 0xFu;
        const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
        const uint m01 = (m1_w >> m_sh) & 0xFu;
        const uint m11 = (m1_w >> (m_sh + 4u)) & 0xFu;
        const device XT* xp = x_ptr0 + size_t(g_safe) * 256u + size_t(chunk32) * 32u;

        half4 w00, w01, w02, w03;
        half4 w10, w11, w12, w13;
        float d0_0 = 0.0f, d0_1 = 0.0f, d1_0 = 0.0f, d1_1 = 0.0f;
        H4_DECODE_U2_REG_LUT_SYM_H4(pw0.xy, m00, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1.xy, m01, lut_pos_lane, w10, w11, w12, w13);
        if (live_g) {
          h4_dot16_h4_2row_dev(w00, w01, w02, w03, w10, w11, w12, w13, xp, d0_0, d0_1);
        }
        H4_DECODE_U2_REG_LUT_SYM_H4(pw0.zw, m10, lut_pos_lane, w00, w01, w02, w03);
        H4_DECODE_U2_REG_LUT_SYM_H4(pw1.zw, m11, lut_pos_lane, w10, w11, w12, w13);
        if (live_g) {
          h4_dot16_h4_2row_dev(w00, w01, w02, w03, w10, w11, w12, w13, xp + 16u, d1_0, d1_1);
          a00 = metal::fma(d0_0 + d1_0, ws0, a00);
          a01 = metal::fma(d0_1 + d1_1, ws1, a01);
        }
      }
    } else {
      if constexpr ((N & 1) != 0) {
        uint4 pw0_cur = *(const device uint4*)(w_row0 + w_lane_off);
        ulong m64_0_cur_l = (lane < 4u) ? ulong(MS[ms_base0 + size_t(lane)]) : 0ul;
        float ws0_cur_l = (lane < 4u) ? WS[ms_base0 + size_t(lane)] : 0.0f;

        for (int g0 = 0; g0 < NB4; g0 += 4) {
          const int g_nxt = g0 + 4;
          const bool has_nxt = (g_nxt < NB4);
          uint4 pw0_nxt = uint4(0u);
          ulong m64_0_nxt_l = 0ul;
          float ws0_nxt_l = 0.0f;
          if (has_nxt) {
            pw0_nxt = *(const device uint4*)(w_row0 + size_t(g_nxt) * 128u + w_lane_off);
            if (lane < 4u) {
              m64_0_nxt_l = ulong(MS[ms_base0 + size_t(g_nxt) + size_t(lane)]);
              ws0_nxt_l = WS[ms_base0 + size_t(g_nxt) + size_t(lane)];
            }
          }

          const uint m0_lo = simd_shuffle(uint(m64_0_cur_l & 0xFFFFFFFFul), ushort(blk4));
          const uint m0_hi = simd_shuffle(uint(m64_0_cur_l >> 32), ushort(blk4));
          const float ws0 = simd_shuffle(ws0_cur_l, ushort(blk4));
          const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
          const uint m00 = (m0_w >> m_sh) & 0xFu;
          const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;

          const device XT* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
          half4 w00, w01, w02, w03;
          H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.xy, m00, lut_pos_lane, w00, w01, w02, w03);
          const float d0_0 = h4_dot16_h4_dev(w00, w01, w02, w03, xp);

          H4_DECODE_U2_REG_LUT_SYM_H4(pw0_cur.zw, m10, lut_pos_lane, w00, w01, w02, w03);
          const float d1_0 = h4_dot16_h4_dev(w00, w01, w02, w03, xp + 16u);

          a00 = metal::fma(d0_0 + d1_0, ws0, a00);

          pw0_cur = pw0_nxt;
          m64_0_cur_l = m64_0_nxt_l;
          ws0_cur_l = ws0_nxt_l;
        }
        if constexpr ((NB & 3) != 0) {
          constexpr int NB_REM = NB - NB4;
          const int g_tail = NB4 + int(blk4);
          const bool live_g = (g_tail < NB);
          const int g_safe = metal::min(g_tail, NB - 1);
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
          const ulong m64_0_l = (int(lane) < NB_REM) ? ulong(MS[ms_base0 + size_t(NB4) + size_t(lane)]) : 0ul;
          const float ws0_l = (int(lane) < NB_REM) ? WS[ms_base0 + size_t(NB4) + size_t(lane)] : 0.0f;
          const ushort b_src = ushort(metal::min(int(blk4), NB_REM - 1));
          const uint m0_lo = simd_shuffle(uint(m64_0_l & 0xFFFFFFFFul), b_src);
          const uint m0_hi = simd_shuffle(uint(m64_0_l >> 32), b_src);
          const float ws0_sh = simd_shuffle(ws0_l, b_src);
          const float ws0 = live_g ? ws0_sh : 0.0f;
          const uint m0_w = (chunk32 < 4u) ? m0_lo : m0_hi;
          const uint m00 = (m0_w >> m_sh) & 0xFu;
          const uint m10 = (m0_w >> (m_sh + 4u)) & 0xFu;
          const device XT* xp = x_ptr0 + size_t(g_safe) * 256u + size_t(chunk32) * 32u;

          half4 w00, w01, w02, w03;
          float d0_0 = 0.0f;
          H4_DECODE_U2_REG_LUT_SYM_H4(pw0.xy, m00, lut_pos_lane, w00, w01, w02, w03);
          if (live_g) {
            d0_0 = h4_dot16_h4_dev(w00, w01, w02, w03, xp);
          }
          H4_DECODE_U2_REG_LUT_SYM_H4(pw0.zw, m10, lut_pos_lane, w00, w01, w02, w03);
          if (live_g) {
            const float d1_0 = h4_dot16_h4_dev(w00, w01, w02, w03, xp + 16u);
            a00 = metal::fma(d0_0 + d1_0, ws0, a00);
          }
        }
      }
    }
#else
    if (has_n1) {
      for (int g0 = 0; g0 < NB4; g0 += 4) {
        const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
        const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
        const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
        const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g0) * 128u + w_lane_off);
        const ulong m64_0 = ulong(MS[g_idx0]);
        const ulong m64_1 = ulong(MS[g_idx1]);
        const float ws0 = WS[g_idx0];
        const float ws1 = WS[g_idx1];
        const device XT* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
        float4 x0, x1, x2, x3;
        h4_load_x16_dev(xp, x0, x1, x2, x3);
        const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
        const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
        h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
        const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
        const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
        a00 = metal::fma(d0_0 + d1_0, ws0, a00);
        a01 = metal::fma(d0_1 + d1_1, ws1, a01);
      }
      if constexpr ((NB & 3) != 0) {
        const int g_tail = NB4 + int(blk4);
        if (g_tail < NB) {
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
          const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(NB4) * 128u + w_lane_off);
          const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
          const ulong m64_1 = ulong(MS[ms_base1 + size_t(g_tail)]);
          const float ws0 = WS[ms_base0 + size_t(g_tail)];
          const float ws1 = WS[ms_base1 + size_t(g_tail)];
          const device XT* xp = x_ptr0 + size_t(NB4) * 256u + x_lane_off;
          float4 x0, x1, x2, x3;
          h4_load_x16_dev(xp, x0, x1, x2, x3);
          const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          const float d0_1 = h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
          const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          const float d1_1 = h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          a00 = metal::fma(d0_0 + d1_0, ws0, a00);
          a01 = metal::fma(d0_1 + d1_1, ws1, a01);
        }
      }
    } else {
      for (int g0 = 0; g0 < NB4; g0 += 4) {
        const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
        const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
        const ulong m64_0 = ulong(MS[g_idx0]);
        const float ws0 = WS[g_idx0];
        const device XT* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
        float4 x0, x1, x2, x3;
        h4_load_x16_dev(xp, x0, x1, x2, x3);
        const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
        h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
        const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
        a00 = metal::fma(d0_0 + d1_0, ws0, a00);
      }
      if constexpr ((NB & 3) != 0) {
        const int g_tail = NB4 + int(blk4);
        if (g_tail < NB) {
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
          const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
          const float ws0 = WS[ms_base0 + size_t(g_tail)];
          const device XT* xp = x_ptr0 + size_t(NB4) * 256u + x_lane_off;
          float4 x0, x1, x2, x3;
          h4_load_x16_dev(xp, x0, x1, x2, x3);
          const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
          const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          a00 = metal::fma(d0_0 + d1_0, ws0, a00);
        }
      }
    }
#endif
    float t00 = simd_sum(a00);
    float t01 = has_n1 ? simd_sum(a01) : 0.0f;
    if (lane == 0u) {
#if H4_S1_SWIGLU != 0
      float sw0 = (t00 / (1.0f + metal::exp(-t00))) * t01;
      if (APPLY_SCORE != 0) sw0 *= float(SCORES[id0]);
      const size_t dst_row0 = (H4_S1_OUT_SORTED != 0) ? size_t(p_lo) : size_t(id0);
      Y[dst_row0 * size_t(N) + size_t(n0)] = T(sw0);
#else
      if (APPLY_SCORE != 0) {
        const float s0 = float(SCORES[id0]);
        t00 *= s0;
        t01 *= s0;
      }
      const size_t y0 = ((H4_S1_OUT_SORTED != 0) ? size_t(p_lo) : size_t(id0)) * size_t(N) + size_t(n0);
#if H4_CNT1_FAST != 0
      H4_M17_STORE2(Y, y0, t00, t01, has_n1);
#else
      Y[y0] = T(t00);
      if (has_n1) Y[y0 + 1u] = T(t01);
#endif
#endif
    }
  } else {
    uint p0 = p_lo;
#if H4_S1_FIX57 != 0
#define H4_M17_8PAIR_N2_STEP(W_BYTE_OFF_, MS_OFF_, XK_OFF_)                                \
    do {                                                                                    \
      const uint4 pw0 = *(const device uint4*)(w_row0 + (W_BYTE_OFF_) + w_lane_off);       \
      const uint4 pw1 = *(const device uint4*)(w_row1 + (W_BYTE_OFF_) + w_lane_off);       \
      const ulong m64_0 = ulong(MS[ms_base0 + (MS_OFF_)]);                                  \
      const ulong m64_1 = ulong(MS[ms_base1 + (MS_OFF_)]);                                  \
      const float ws0 = WS[ms_base0 + (MS_OFF_)];                                           \
      const float ws1 = WS[ms_base1 + (MS_OFF_)];                                           \
      const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);                                      \
      const uint m01 = uint((m64_1 >> m_sh0) & 0xFul);                                      \
      const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);                                      \
      const uint m11 = uint((m64_1 >> m_sh1) & 0xFul);                                      \
      const size_t xk = (XK_OFF_) + size_t(x_lane_off);                                     \
      float4 w0_0, w0_1, w0_2, w0_3;                                                        \
      float4 w1_0, w1_1, w1_2, w1_3;                                                        \
      h4_decode16_const_f32(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);                           \
      h4_decode16_const_f32(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);                           \
      float4 x0, x1, x2, x3;                                                                \
      h4_load_x16_dev(x_ptr0 + xk, x0, x1, x2, x3);                                         \
      const float d00_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d01_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr1 + xk, x0, x1, x2, x3);                                         \
      const float d10_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d11_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr2 + xk, x0, x1, x2, x3);                                         \
      const float d20_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d21_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr3 + xk, x0, x1, x2, x3);                                         \
      const float d30_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d31_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr4 + xk, x0, x1, x2, x3);                                         \
      const float d40_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d41_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      float d50_0 = 0.0f, d51_0 = 0.0f;                                                     \
      if (p_cnt > 5u) {                                                                     \
        h4_load_x16_dev(x_ptr5 + xk, x0, x1, x2, x3);                                       \
        d50_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);                 \
        d51_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);                 \
      }                                                                                     \
      float d60_0 = 0.0f, d61_0 = 0.0f;                                                     \
      if (p_cnt > 6u) {                                                                     \
        h4_load_x16_dev(x_ptr6 + xk, x0, x1, x2, x3);                                       \
        d60_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);                 \
        d61_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);                 \
      }                                                                                     \
      float d70_0 = 0.0f, d71_0 = 0.0f;                                                     \
      if (p_cnt > 7u) {                                                                     \
        h4_load_x16_dev(x_ptr7 + xk, x0, x1, x2, x3);                                       \
        d70_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);                 \
        d71_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);                 \
      }                                                                                     \
      h4_decode16_const_f32(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);                           \
      h4_decode16_const_f32(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);                           \
      h4_load_x16_dev(x_ptr0 + xk + 16u, x0, x1, x2, x3);                                   \
      a00 = metal::fma(d00_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00); \
      a01 = metal::fma(d01_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01); \
      h4_load_x16_dev(x_ptr1 + xk + 16u, x0, x1, x2, x3);                                   \
      a10 = metal::fma(d10_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10); \
      a11 = metal::fma(d11_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11); \
      h4_load_x16_dev(x_ptr2 + xk + 16u, x0, x1, x2, x3);                                   \
      a20 = metal::fma(d20_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20); \
      a21 = metal::fma(d21_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21); \
      h4_load_x16_dev(x_ptr3 + xk + 16u, x0, x1, x2, x3);                                   \
      a30 = metal::fma(d30_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30); \
      a31 = metal::fma(d31_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31); \
      h4_load_x16_dev(x_ptr4 + xk + 16u, x0, x1, x2, x3);                                   \
      a40 = metal::fma(d40_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40); \
      a41 = metal::fma(d41_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a41); \
      if (p_cnt > 5u) {                                                                     \
        h4_load_x16_dev(x_ptr5 + xk + 16u, x0, x1, x2, x3);                                 \
        a50 = metal::fma(d50_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50); \
        a51 = metal::fma(d51_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a51); \
      }                                                                                     \
      if (p_cnt > 6u) {                                                                     \
        h4_load_x16_dev(x_ptr6 + xk + 16u, x0, x1, x2, x3);                                 \
        a60 = metal::fma(d60_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60); \
        a61 = metal::fma(d61_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a61); \
      }                                                                                     \
      if (p_cnt > 7u) {                                                                     \
        h4_load_x16_dev(x_ptr7 + xk + 16u, x0, x1, x2, x3);                                 \
        a70 = metal::fma(d70_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70); \
        a71 = metal::fma(d71_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a71); \
      }                                                                                     \
    } while (0)
#define H4_M17_8PAIR_N1_STEP(W_BYTE_OFF_, MS_OFF_, XK_OFF_)                                \
    do {                                                                                    \
      const uint4 pw0 = *(const device uint4*)(w_row0 + (W_BYTE_OFF_) + w_lane_off);       \
      const ulong m64_0 = ulong(MS[ms_base0 + (MS_OFF_)]);                                  \
      const float ws0 = WS[ms_base0 + (MS_OFF_)];                                           \
      const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);                                      \
      const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);                                      \
      const size_t xk = (XK_OFF_) + size_t(x_lane_off);                                     \
      float4 w0_0, w0_1, w0_2, w0_3;                                                        \
      h4_decode16_const_f32(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);                           \
      float4 x0, x1, x2, x3;                                                                \
      h4_load_x16_dev(x_ptr0 + xk, x0, x1, x2, x3);                                         \
      const float d00_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr1 + xk, x0, x1, x2, x3);                                         \
      const float d10_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr2 + xk, x0, x1, x2, x3);                                         \
      const float d20_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr3 + xk, x0, x1, x2, x3);                                         \
      const float d30_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr4 + xk, x0, x1, x2, x3);                                         \
      const float d40_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      float d50_0 = 0.0f;                                                                   \
      if (p_cnt > 5u) {                                                                     \
        h4_load_x16_dev(x_ptr5 + xk, x0, x1, x2, x3);                                       \
        d50_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);                 \
      }                                                                                     \
      float d60_0 = 0.0f;                                                                   \
      if (p_cnt > 6u) {                                                                     \
        h4_load_x16_dev(x_ptr6 + xk, x0, x1, x2, x3);                                       \
        d60_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);                 \
      }                                                                                     \
      float d70_0 = 0.0f;                                                                   \
      if (p_cnt > 7u) {                                                                     \
        h4_load_x16_dev(x_ptr7 + xk, x0, x1, x2, x3);                                       \
        d70_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);                 \
      }                                                                                     \
      h4_decode16_const_f32(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);                           \
      h4_load_x16_dev(x_ptr0 + xk + 16u, x0, x1, x2, x3);                                   \
      a00 = metal::fma(d00_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00); \
      h4_load_x16_dev(x_ptr1 + xk + 16u, x0, x1, x2, x3);                                   \
      a10 = metal::fma(d10_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10); \
      h4_load_x16_dev(x_ptr2 + xk + 16u, x0, x1, x2, x3);                                   \
      a20 = metal::fma(d20_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20); \
      h4_load_x16_dev(x_ptr3 + xk + 16u, x0, x1, x2, x3);                                   \
      a30 = metal::fma(d30_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30); \
      h4_load_x16_dev(x_ptr4 + xk + 16u, x0, x1, x2, x3);                                   \
      a40 = metal::fma(d40_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40); \
      if (p_cnt > 5u) {                                                                     \
        h4_load_x16_dev(x_ptr5 + xk + 16u, x0, x1, x2, x3);                                 \
        a50 = metal::fma(d50_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50); \
      }                                                                                     \
      if (p_cnt > 6u) {                                                                     \
        h4_load_x16_dev(x_ptr6 + xk + 16u, x0, x1, x2, x3);                                 \
        a60 = metal::fma(d60_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60); \
      }                                                                                     \
      if (p_cnt > 7u) {                                                                     \
        h4_load_x16_dev(x_ptr7 + xk + 16u, x0, x1, x2, x3);                                 \
        a70 = metal::fma(d70_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70); \
      }                                                                                     \
    } while (0)
#else
#define H4_M17_8PAIR_N2_STEP(W_BYTE_OFF_, MS_OFF_, XK_OFF_)                                \
    do {                                                                                    \
      const uint4 pw0 = *(const device uint4*)(w_row0 + (W_BYTE_OFF_) + w_lane_off);       \
      const uint4 pw1 = *(const device uint4*)(w_row1 + (W_BYTE_OFF_) + w_lane_off);       \
      const ulong m64_0 = ulong(MS[ms_base0 + (MS_OFF_)]);                  \
      const ulong m64_1 = ulong(MS[ms_base1 + (MS_OFF_)]);                  \
      const float ws0 = WS[ms_base0 + (MS_OFF_)];                                           \
      const float ws1 = WS[ms_base1 + (MS_OFF_)];                                           \
      const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);                                      \
      const uint m01 = uint((m64_1 >> m_sh0) & 0xFul);                                      \
      const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);                                      \
      const uint m11 = uint((m64_1 >> m_sh1) & 0xFul);                                      \
      const size_t xk = (XK_OFF_) + size_t(x_lane_off);                                     \
      float4 w0_0, w0_1, w0_2, w0_3;                                                        \
      float4 w1_0, w1_1, w1_2, w1_3;                                                        \
      h4_decode16_const_f32(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);                           \
      h4_decode16_const_f32(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);                           \
      float4 x0, x1, x2, x3;                                                                \
      h4_load_x16_dev(x_ptr0 + xk, x0, x1, x2, x3);                                         \
      const float d00_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d01_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr1 + xk, x0, x1, x2, x3);                                         \
      const float d10_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d11_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr2 + xk, x0, x1, x2, x3);                                         \
      const float d20_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d21_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr3 + xk, x0, x1, x2, x3);                                         \
      const float d30_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d31_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr4 + xk, x0, x1, x2, x3);                                         \
      const float d40_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d41_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr5 + xk, x0, x1, x2, x3);                                         \
      const float d50_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d51_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr6 + xk, x0, x1, x2, x3);                                         \
      const float d60_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d61_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr7 + xk, x0, x1, x2, x3);                                         \
      const float d70_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      const float d71_0 = h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);       \
      h4_decode16_const_f32(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);                           \
      h4_decode16_const_f32(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);                           \
      h4_load_x16_dev(x_ptr0 + xk + 16u, x0, x1, x2, x3);                                   \
      a00 = metal::fma(d00_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00); \
      a01 = metal::fma(d01_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01); \
      h4_load_x16_dev(x_ptr1 + xk + 16u, x0, x1, x2, x3);                                   \
      a10 = metal::fma(d10_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10); \
      a11 = metal::fma(d11_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11); \
      h4_load_x16_dev(x_ptr2 + xk + 16u, x0, x1, x2, x3);                                   \
      a20 = metal::fma(d20_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20); \
      a21 = metal::fma(d21_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21); \
      h4_load_x16_dev(x_ptr3 + xk + 16u, x0, x1, x2, x3);                                   \
      a30 = metal::fma(d30_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30); \
      a31 = metal::fma(d31_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31); \
      h4_load_x16_dev(x_ptr4 + xk + 16u, x0, x1, x2, x3);                                   \
      a40 = metal::fma(d40_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40); \
      a41 = metal::fma(d41_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a41); \
      h4_load_x16_dev(x_ptr5 + xk + 16u, x0, x1, x2, x3);                                   \
      a50 = metal::fma(d50_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50); \
      a51 = metal::fma(d51_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a51); \
      h4_load_x16_dev(x_ptr6 + xk + 16u, x0, x1, x2, x3);                                   \
      a60 = metal::fma(d60_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60); \
      a61 = metal::fma(d61_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a61); \
      h4_load_x16_dev(x_ptr7 + xk + 16u, x0, x1, x2, x3);                                   \
      a70 = metal::fma(d70_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70); \
      a71 = metal::fma(d71_0 + h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a71); \
    } while (0)
#define H4_M17_8PAIR_N1_STEP(W_BYTE_OFF_, MS_OFF_, XK_OFF_)                                \
    do {                                                                                    \
      const uint4 pw0 = *(const device uint4*)(w_row0 + (W_BYTE_OFF_) + w_lane_off);       \
      const ulong m64_0 = ulong(MS[ms_base0 + (MS_OFF_)]);                  \
      const float ws0 = WS[ms_base0 + (MS_OFF_)];                                           \
      const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);                                      \
      const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);                                      \
      const size_t xk = (XK_OFF_) + size_t(x_lane_off);                                     \
      float4 w0_0, w0_1, w0_2, w0_3;                                                        \
      h4_decode16_const_f32(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);                           \
      float4 x0, x1, x2, x3;                                                                \
      h4_load_x16_dev(x_ptr0 + xk, x0, x1, x2, x3);                                         \
      const float d00_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr1 + xk, x0, x1, x2, x3);                                         \
      const float d10_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr2 + xk, x0, x1, x2, x3);                                         \
      const float d20_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr3 + xk, x0, x1, x2, x3);                                         \
      const float d30_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr4 + xk, x0, x1, x2, x3);                                         \
      const float d40_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr5 + xk, x0, x1, x2, x3);                                         \
      const float d50_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr6 + xk, x0, x1, x2, x3);                                         \
      const float d60_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_load_x16_dev(x_ptr7 + xk, x0, x1, x2, x3);                                         \
      const float d70_0 = h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);       \
      h4_decode16_const_f32(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);                           \
      h4_load_x16_dev(x_ptr0 + xk + 16u, x0, x1, x2, x3);                                   \
      a00 = metal::fma(d00_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00); \
      h4_load_x16_dev(x_ptr1 + xk + 16u, x0, x1, x2, x3);                                   \
      a10 = metal::fma(d10_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10); \
      h4_load_x16_dev(x_ptr2 + xk + 16u, x0, x1, x2, x3);                                   \
      a20 = metal::fma(d20_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20); \
      h4_load_x16_dev(x_ptr3 + xk + 16u, x0, x1, x2, x3);                                   \
      a30 = metal::fma(d30_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30); \
      h4_load_x16_dev(x_ptr4 + xk + 16u, x0, x1, x2, x3);                                   \
      a40 = metal::fma(d40_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40); \
      h4_load_x16_dev(x_ptr5 + xk + 16u, x0, x1, x2, x3);                                   \
      a50 = metal::fma(d50_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50); \
      h4_load_x16_dev(x_ptr6 + xk + 16u, x0, x1, x2, x3);                                   \
      a60 = metal::fma(d60_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60); \
      h4_load_x16_dev(x_ptr7 + xk + 16u, x0, x1, x2, x3);                                   \
      a70 = metal::fma(d70_0 + h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70); \
    } while (0)
#endif

#if H4_S1_FIX57 != 0
    for (; p0 + 5u <= p_hi; p0 += 8u) {
      const uint p_cnt = min(8u, p_hi - p0);
      const uint id0 = SORTED_PAIR[p0];
      const uint id1 = SORTED_PAIR[p0 + 1u];
      const uint id2 = SORTED_PAIR[p0 + 2u];
      const uint id3 = SORTED_PAIR[p0 + 3u];
      const uint id4 = SORTED_PAIR[p0 + 4u];
      const uint id5 = (p_cnt > 5u) ? SORTED_PAIR[p0 + 5u] : id0;
      const uint id6 = (p_cnt > 6u) ? SORTED_PAIR[p0 + 6u] : id0;
      const uint id7 = (p_cnt > 7u) ? SORTED_PAIR[p0 + 7u] : id0;
#else
    for (; p0 + 8u <= p_hi; p0 += 8u) {
      const uint id0 = SORTED_PAIR[p0];
      const uint id1 = SORTED_PAIR[p0 + 1u];
      const uint id2 = SORTED_PAIR[p0 + 2u];
      const uint id3 = SORTED_PAIR[p0 + 3u];
      const uint id4 = SORTED_PAIR[p0 + 4u];
      const uint id5 = SORTED_PAIR[p0 + 5u];
      const uint id6 = SORTED_PAIR[p0 + 6u];
      const uint id7 = SORTED_PAIR[p0 + 7u];
#endif
      const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
      const uint r1 = (IS_STAGE1 != 0) ? (id1 / uint(K_TOP)) : id1;
      const uint r2 = (IS_STAGE1 != 0) ? (id2 / uint(K_TOP)) : id2;
      const uint r3 = (IS_STAGE1 != 0) ? (id3 / uint(K_TOP)) : id3;
      const uint r4 = (IS_STAGE1 != 0) ? (id4 / uint(K_TOP)) : id4;
      const uint r5 = (IS_STAGE1 != 0) ? (id5 / uint(K_TOP)) : id5;
      const uint r6 = (IS_STAGE1 != 0) ? (id6 / uint(K_TOP)) : id6;
      const uint r7 = (IS_STAGE1 != 0) ? (id7 / uint(K_TOP)) : id7;
      const device XT* x_ptr0 = X_ROT + size_t(r0) * size_t(K);
      const device XT* x_ptr1 = X_ROT + size_t(r1) * size_t(K);
      const device XT* x_ptr2 = X_ROT + size_t(r2) * size_t(K);
      const device XT* x_ptr3 = X_ROT + size_t(r3) * size_t(K);
      const device XT* x_ptr4 = X_ROT + size_t(r4) * size_t(K);
      const device XT* x_ptr5 = X_ROT + size_t(r5) * size_t(K);
      const device XT* x_ptr6 = X_ROT + size_t(r6) * size_t(K);
      const device XT* x_ptr7 = X_ROT + size_t(r7) * size_t(K);

      float a00 = 0.0f, a01 = 0.0f;
      float a10 = 0.0f, a11 = 0.0f;
      float a20 = 0.0f, a21 = 0.0f;
      float a30 = 0.0f, a31 = 0.0f;
      float a40 = 0.0f, a41 = 0.0f;
      float a50 = 0.0f, a51 = 0.0f;
      float a60 = 0.0f, a61 = 0.0f;
      float a70 = 0.0f, a71 = 0.0f;

      if (has_n1) {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          H4_M17_8PAIR_N2_STEP(size_t(g0) * 128u, size_t(g0) + size_t(blk4), size_t(g0) * 256u);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            H4_M17_8PAIR_N2_STEP(size_t(NB4) * 128u, size_t(g_tail), size_t(NB4) * 256u);
          }
        }
      } else {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          H4_M17_8PAIR_N1_STEP(size_t(g0) * 128u, size_t(g0) + size_t(blk4), size_t(g0) * 256u);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            H4_M17_8PAIR_N1_STEP(size_t(NB4) * 128u, size_t(g_tail), size_t(NB4) * 256u);
          }
        }
      }

      float t00 = simd_sum(a00);
      float t01 = has_n1 ? simd_sum(a01) : 0.0f;
      float t10 = simd_sum(a10);
      float t11 = has_n1 ? simd_sum(a11) : 0.0f;
      float t20 = simd_sum(a20);
      float t21 = has_n1 ? simd_sum(a21) : 0.0f;
      float t30 = simd_sum(a30);
      float t31 = has_n1 ? simd_sum(a31) : 0.0f;
      float t40 = simd_sum(a40);
      float t41 = has_n1 ? simd_sum(a41) : 0.0f;
#if H4_S1_FIX57 != 0
      float t50 = (p_cnt > 5u) ? simd_sum(a50) : 0.0f;
      float t51 = (p_cnt > 5u && has_n1) ? simd_sum(a51) : 0.0f;
      float t60 = (p_cnt > 6u) ? simd_sum(a60) : 0.0f;
      float t61 = (p_cnt > 6u && has_n1) ? simd_sum(a61) : 0.0f;
      float t70 = (p_cnt > 7u) ? simd_sum(a70) : 0.0f;
      float t71 = (p_cnt > 7u && has_n1) ? simd_sum(a71) : 0.0f;
#else
      float t50 = simd_sum(a50);
      float t51 = has_n1 ? simd_sum(a51) : 0.0f;
      float t60 = simd_sum(a60);
      float t61 = has_n1 ? simd_sum(a61) : 0.0f;
      float t70 = simd_sum(a70);
      float t71 = has_n1 ? simd_sum(a71) : 0.0f;
#endif
      if (lane == 0u) {
#if H4_S1_SWIGLU != 0
        const uint ids_o[8] = { id0, id1, id2, id3, id4, id5, id6, id7 };
        const float g_o[8] = { t00, t10, t20, t30, t40, t50, t60, t70 };
        const float u_o[8] = { t01, t11, t21, t31, t41, t51, t61, t71 };
        #pragma clang loop unroll(full)
        for (int oi = 0; oi < 8; ++oi) {
#if H4_S1_FIX57 != 0
          if (uint(oi) < p_cnt)
#endif
          {
            float sw_o = (g_o[oi] / (1.0f + metal::exp(-g_o[oi]))) * u_o[oi];
            if (APPLY_SCORE != 0) sw_o *= float(SCORES[ids_o[oi]]);
            const size_t dst_row = (H4_S1_OUT_SORTED != 0) ? size_t(p0 + uint(oi)) : size_t(ids_o[oi]);
            Y[dst_row * size_t(N) + size_t(n0)] = T(sw_o);
          }
        }
#else
        const uint ids_o[8] = { id0, id1, id2, id3, id4, id5, id6, id7 };
        const float v0_o[8] = { t00, t10, t20, t30, t40, t50, t60, t70 };
        const float v1_o[8] = { t01, t11, t21, t31, t41, t51, t61, t71 };
        #pragma clang loop unroll(full)
        for (int oi = 0; oi < 8; ++oi) {
#if H4_S1_FIX57 != 0
          if (uint(oi) < p_cnt)
#endif
          {
            float o0 = v0_o[oi];
            float o1 = v1_o[oi];
            if (APPLY_SCORE != 0) {
              const float sc_o = float(SCORES[ids_o[oi]]);
              o0 *= sc_o;
              o1 *= sc_o;
            }
            const size_t dst_row = (H4_S1_OUT_SORTED != 0) ? size_t(p0 + uint(oi)) : size_t(ids_o[oi]);
            const size_t y_out = dst_row * size_t(N) + size_t(n0);
            Y[y_out] = T(o0);
            if (has_n1) Y[y_out + 1u] = T(o1);
          }
        }
#endif
      }
    }
#undef H4_M17_8PAIR_N2_STEP
#undef H4_M17_8PAIR_N1_STEP
    for (; p0 < p_hi; p0 += 4u) {
      const uint p_cnt = min(4u, p_hi - p0);
      const uint id0 = SORTED_PAIR[p0];
      const uint id1 = (p_cnt > 1u) ? SORTED_PAIR[p0 + 1u] : id0;
      const uint id2 = (p_cnt > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
      const uint id3 = (p_cnt > 3u) ? SORTED_PAIR[p0 + 3u] : id0;
      const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
      const uint r1 = (IS_STAGE1 != 0) ? (id1 / uint(K_TOP)) : id1;
      const uint r2 = (IS_STAGE1 != 0) ? (id2 / uint(K_TOP)) : id2;
      const uint r3 = (IS_STAGE1 != 0) ? (id3 / uint(K_TOP)) : id3;
      const device XT* x_ptr0 = X_ROT + size_t(r0) * size_t(K);
      const device XT* x_ptr1 = X_ROT + size_t(r1) * size_t(K);
      const device XT* x_ptr2 = X_ROT + size_t(r2) * size_t(K);
      const device XT* x_ptr3 = X_ROT + size_t(r3) * size_t(K);

      float a00 = 0.0f, a01 = 0.0f;
      float a10 = 0.0f, a11 = 0.0f;
      float a20 = 0.0f, a21 = 0.0f;
      float a30 = 0.0f, a31 = 0.0f;

      if (has_n1) {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
          const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
          const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g0) * 128u + w_lane_off);
          const ulong m64_0 = ulong(MS[g_idx0]);
          const ulong m64_1 = ulong(MS[g_idx1]);
          const float ws0 = WS[g_idx0];
          const float ws1 = WS[g_idx1];
          const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);
          const uint m01 = uint((m64_1 >> m_sh0) & 0xFul);
          const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);
          const uint m11 = uint((m64_1 >> m_sh1) & 0xFul);
          const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);
          float4 x0, x1, x2, x3;

          h4_load_x16_dev(x_ptr0 + xk, x0, x1, x2, x3);
          const float d00_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
          const float d01_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
          float d10_0 = 0.0f, d11_0 = 0.0f;
          if (p_cnt > 1u) {
            h4_load_x16_dev(x_ptr1 + xk, x0, x1, x2, x3);
            d10_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
            d11_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
          }
          float d20_0 = 0.0f, d21_0 = 0.0f;
          if (p_cnt > 2u) {
            h4_load_x16_dev(x_ptr2 + xk, x0, x1, x2, x3);
            d20_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
            d21_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
          }
          float d30_0 = 0.0f, d31_0 = 0.0f;
          if (p_cnt > 3u) {
            h4_load_x16_dev(x_ptr3 + xk, x0, x1, x2, x3);
            d30_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
            d31_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
          }

          h4_load_x16_dev(x_ptr0 + xk + 16u, x0, x1, x2, x3);
          const float d00_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
          const float d01_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
          a00 = metal::fma(d00_0 + d00_1, ws0, a00);
          a01 = metal::fma(d01_0 + d01_1, ws1, a01);
          if (p_cnt > 1u) {
            h4_load_x16_dev(x_ptr1 + xk + 16u, x0, x1, x2, x3);
            const float d10_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
            const float d11_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
            a10 = metal::fma(d10_0 + d10_1, ws0, a10);
            a11 = metal::fma(d11_0 + d11_1, ws1, a11);
          }
          if (p_cnt > 2u) {
            h4_load_x16_dev(x_ptr2 + xk + 16u, x0, x1, x2, x3);
            const float d20_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
            const float d21_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
            a20 = metal::fma(d20_0 + d20_1, ws0, a20);
            a21 = metal::fma(d21_0 + d21_1, ws1, a21);
          }
          if (p_cnt > 3u) {
            h4_load_x16_dev(x_ptr3 + xk + 16u, x0, x1, x2, x3);
            const float d30_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
            const float d31_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
            a30 = metal::fma(d30_0 + d30_1, ws0, a30);
            a31 = metal::fma(d31_0 + d31_1, ws1, a31);
          }
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
            const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(NB4) * 128u + w_lane_off);
            const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
            const ulong m64_1 = ulong(MS[ms_base1 + size_t(g_tail)]);
            const float ws0 = WS[ms_base0 + size_t(g_tail)];
            const float ws1 = WS[ms_base1 + size_t(g_tail)];
            const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);
            const uint m01 = uint((m64_1 >> m_sh0) & 0xFul);
            const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);
            const uint m11 = uint((m64_1 >> m_sh1) & 0xFul);
            const size_t xk = size_t(NB4) * 256u + size_t(x_lane_off);
            float4 x0, x1, x2, x3;

            h4_load_x16_dev(x_ptr0 + xk, x0, x1, x2, x3);
            const float d00_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
            const float d01_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
            float d10_0 = 0.0f, d11_0 = 0.0f;
            if (p_cnt > 1u) {
              h4_load_x16_dev(x_ptr1 + xk, x0, x1, x2, x3);
              d10_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
              d11_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
            }
            float d20_0 = 0.0f, d21_0 = 0.0f;
            if (p_cnt > 2u) {
              h4_load_x16_dev(x_ptr2 + xk, x0, x1, x2, x3);
              d20_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
              d21_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
            }
            float d30_0 = 0.0f, d31_0 = 0.0f;
            if (p_cnt > 3u) {
              h4_load_x16_dev(x_ptr3 + xk, x0, x1, x2, x3);
              d30_0 = h4_dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
              d31_0 = h4_dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
            }

            h4_load_x16_dev(x_ptr0 + xk + 16u, x0, x1, x2, x3);
            const float d00_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
            const float d01_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
            a00 = metal::fma(d00_0 + d00_1, ws0, a00);
            a01 = metal::fma(d01_0 + d01_1, ws1, a01);
            if (p_cnt > 1u) {
              h4_load_x16_dev(x_ptr1 + xk + 16u, x0, x1, x2, x3);
              const float d10_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
              const float d11_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
              a10 = metal::fma(d10_0 + d10_1, ws0, a10);
              a11 = metal::fma(d11_0 + d11_1, ws1, a11);
            }
            if (p_cnt > 2u) {
              h4_load_x16_dev(x_ptr2 + xk + 16u, x0, x1, x2, x3);
              const float d20_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
              const float d21_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
              a20 = metal::fma(d20_0 + d20_1, ws0, a20);
              a21 = metal::fma(d21_0 + d21_1, ws1, a21);
            }
            if (p_cnt > 3u) {
              h4_load_x16_dev(x_ptr3 + xk + 16u, x0, x1, x2, x3);
              const float d30_1 = h4_dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
              const float d31_1 = h4_dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
              a30 = metal::fma(d30_0 + d30_1, ws0, a30);
              a31 = metal::fma(d31_0 + d31_1, ws1, a31);
            }
          }
        }
      } else {
        for (int g0 = 0; g0 < NB4; g0 += 4) {
          const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
          const ulong m64_0 = ulong(MS[g_idx0]);
          const float ws0 = WS[g_idx0];
          const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);
          const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);
          const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);
          const float d00_0 = h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr0 + xk);
          const float d10_0 = (p_cnt > 1u) ? h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr1 + xk) : 0.0f;
          const float d20_0 = (p_cnt > 2u) ? h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr2 + xk) : 0.0f;
          const float d30_0 = (p_cnt > 3u) ? h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr3 + xk) : 0.0f;
          a00 = metal::fma(d00_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr0 + xk + 16u), ws0, a00);
          if (p_cnt > 1u) a10 = metal::fma(d10_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr1 + xk + 16u), ws0, a10);
          if (p_cnt > 2u) a20 = metal::fma(d20_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr2 + xk + 16u), ws0, a20);
          if (p_cnt > 3u) a30 = metal::fma(d30_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr3 + xk + 16u), ws0, a30);
        }
        if constexpr ((NB & 3) != 0) {
          const int g_tail = NB4 + int(blk4);
          if (g_tail < NB) {
            const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
            const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
            const float ws0 = WS[ms_base0 + size_t(g_tail)];
            const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);
            const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);
            const size_t xk = size_t(NB4) * 256u + size_t(x_lane_off);
            const float d00_0 = h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr0 + xk);
            const float d10_0 = (p_cnt > 1u) ? h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr1 + xk) : 0.0f;
            const float d20_0 = (p_cnt > 2u) ? h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr2 + xk) : 0.0f;
            const float d30_0 = (p_cnt > 3u) ? h4_dot16_const_f32_dev(pw0.xy, m00, x_ptr3 + xk) : 0.0f;
            a00 = metal::fma(d00_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr0 + xk + 16u), ws0, a00);
            if (p_cnt > 1u) a10 = metal::fma(d10_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr1 + xk + 16u), ws0, a10);
            if (p_cnt > 2u) a20 = metal::fma(d20_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr2 + xk + 16u), ws0, a20);
            if (p_cnt > 3u) a30 = metal::fma(d30_0 + h4_dot16_const_f32_dev(pw0.zw, m10, x_ptr3 + xk + 16u), ws0, a30);
          }
        }
      }

      float t00 = simd_sum(a00);
      float t01 = has_n1 ? simd_sum(a01) : 0.0f;
      float t10 = (p_cnt > 1u) ? simd_sum(a10) : 0.0f;
      float t11 = (p_cnt > 1u && has_n1) ? simd_sum(a11) : 0.0f;
      float t20 = (p_cnt > 2u) ? simd_sum(a20) : 0.0f;
      float t21 = (p_cnt > 2u && has_n1) ? simd_sum(a21) : 0.0f;
      float t30 = (p_cnt > 3u) ? simd_sum(a30) : 0.0f;
      float t31 = (p_cnt > 3u && has_n1) ? simd_sum(a31) : 0.0f;
      if (lane == 0u) {
#if H4_S1_SWIGLU != 0
        float sw0 = (t00 / (1.0f + metal::exp(-t00))) * t01;
        if (APPLY_SCORE != 0) sw0 *= float(SCORES[id0]);
        Y[((H4_S1_OUT_SORTED != 0) ? size_t(p0) : size_t(id0)) * size_t(N) + size_t(n0)] = T(sw0);
        if (p_cnt > 1u) {
          float sw1 = (t10 / (1.0f + metal::exp(-t10))) * t11;
          if (APPLY_SCORE != 0) sw1 *= float(SCORES[id1]);
          Y[((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 1u) : size_t(id1)) * size_t(N) + size_t(n0)] = T(sw1);
        }
        if (p_cnt > 2u) {
          float sw2 = (t20 / (1.0f + metal::exp(-t20))) * t21;
          if (APPLY_SCORE != 0) sw2 *= float(SCORES[id2]);
          Y[((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 2u) : size_t(id2)) * size_t(N) + size_t(n0)] = T(sw2);
        }
        if (p_cnt > 3u) {
          float sw3 = (t30 / (1.0f + metal::exp(-t30))) * t31;
          if (APPLY_SCORE != 0) sw3 *= float(SCORES[id3]);
          Y[((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 3u) : size_t(id3)) * size_t(N) + size_t(n0)] = T(sw3);
        }
#else
        if (APPLY_SCORE != 0) {
          const float s0 = float(SCORES[id0]);
          t00 *= s0;
          t01 *= s0;
          if (p_cnt > 1u) { const float s1 = float(SCORES[id1]); t10 *= s1; t11 *= s1; }
          if (p_cnt > 2u) { const float s2 = float(SCORES[id2]); t20 *= s2; t21 *= s2; }
          if (p_cnt > 3u) { const float s3 = float(SCORES[id3]); t30 *= s3; t31 *= s3; }
        }
        const size_t y0 = ((H4_S1_OUT_SORTED != 0) ? size_t(p0) : size_t(id0)) * size_t(N) + size_t(n0);
        Y[y0] = T(t00);
        if (has_n1) Y[y0 + 1u] = T(t01);
        if (p_cnt > 1u) {
          const size_t y1 = ((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 1u) : size_t(id1)) * size_t(N) + size_t(n0);
          Y[y1] = T(t10);
          if (has_n1) Y[y1 + 1u] = T(t11);
        }
        if (p_cnt > 2u) {
          const size_t y2 = ((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 2u) : size_t(id2)) * size_t(N) + size_t(n0);
          Y[y2] = T(t20);
          if (has_n1) Y[y2 + 1u] = T(t21);
        }
        if (p_cnt > 3u) {
          const size_t y3 = ((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 3u) : size_t(id3)) * size_t(N) + size_t(n0);
          Y[y3] = T(t30);
          if (has_n1) Y[y3 + 1u] = T(t31);
        }
#endif
      }
    }
  }
#endif
} else {
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  for (uint p0 = p_lo; p0 < p_hi; p0 += 2u) {
    const bool has_p1 = (p0 + 1u < p_hi);
    const uint id0 = SORTED_PAIR[p0];
    const uint id1 = has_p1 ? SORTED_PAIR[p0 + 1u] : id0;
    const uint r0 = (IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0;
    const uint r1 = (IS_STAGE1 != 0) ? (id1 / uint(K_TOP)) : id1;
    const device XT* x_ptr0 = X_ROT + size_t(r0) * size_t(K);
    const device XT* x_ptr1 = X_ROT + size_t(r1) * size_t(K);

    float a00 = 0.0f;
    float a01 = 0.0f;
    float a10 = 0.0f;
    float a11 = 0.0f;

    for (int g = int(half_sg); g < NB; g += 2) {
      const uint k0 = uint(g) * 256u + sub * 16u;
      const uint2 pw0 = *(const device uint2*)(w_row0 + (k0 >> 1));
      const uint2 pw1 = has_n1 ? *(const device uint2*)(w_row1 + (k0 >> 1)) : uint2(0u);
      const ulong m64_0 = ulong(MS[ms_base0 + size_t(g)]);
      const ulong m64_1 = has_n1 ? ulong(MS[ms_base1 + size_t(g)]) : 0ul;
      const float ws0 = WS[ms_base0 + size_t(g)];
      const float ws1 = has_n1 ? WS[ms_base1 + size_t(g)] : 0.0f;
      const uint m4_0 = uint((m64_0 >> (sub * 4u)) & 0xFul);
      const uint m4_1 = uint((m64_1 >> (sub * 4u)) & 0xFul);
      float4 x0, x1, x2, x3;
      h4_load_x16_dev(x_ptr0 + k0, x0, x1, x2, x3);
      a00 = metal::fma(h4_dot16_const_f32_regs(pw0, m4_0, x0, x1, x2, x3), ws0, a00);
      if (has_n1) a01 = metal::fma(h4_dot16_const_f32_regs(pw1, m4_1, x0, x1, x2, x3), ws1, a01);
      if (has_p1) {
        h4_load_x16_dev(x_ptr1 + k0, x0, x1, x2, x3);
        a10 = metal::fma(h4_dot16_const_f32_regs(pw0, m4_0, x0, x1, x2, x3), ws0, a10);
        if (has_n1) a11 = metal::fma(h4_dot16_const_f32_regs(pw1, m4_1, x0, x1, x2, x3), ws1, a11);
      }
    }

    float t00 = simd_sum(a00);
    float t01 = has_n1 ? simd_sum(a01) : 0.0f;
    float t10 = has_p1 ? simd_sum(a10) : 0.0f;
    float t11 = (has_p1 && has_n1) ? simd_sum(a11) : 0.0f;
    if (lane == 0u) {
#if H4_S1_SWIGLU != 0
      float sw0 = (t00 / (1.0f + metal::exp(-t00))) * t01;
      if (APPLY_SCORE != 0) sw0 *= float(SCORES[id0]);
      Y[((H4_S1_OUT_SORTED != 0) ? size_t(p0) : size_t(id0)) * size_t(N) + size_t(n0)] = T(sw0);
      if (has_p1) {
        float sw1 = (t10 / (1.0f + metal::exp(-t10))) * t11;
        if (APPLY_SCORE != 0) sw1 *= float(SCORES[id1]);
        Y[((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 1u) : size_t(id1)) * size_t(N) + size_t(n0)] = T(sw1);
      }
#else
      if (APPLY_SCORE != 0) {
        const float s0 = float(SCORES[id0]);
        t00 *= s0;
        t01 *= s0;
        if (has_p1) {
          const float s1 = float(SCORES[id1]);
          t10 *= s1;
          t11 *= s1;
        }
      }
      const size_t y0 = ((H4_S1_OUT_SORTED != 0) ? size_t(p0) : size_t(id0)) * size_t(N) + size_t(n0);
      Y[y0] = T(t00);
      if (has_n1) Y[y0 + 1u] = T(t01);
      if (has_p1) {
        const size_t y1 = ((H4_S1_OUT_SORTED != 0) ? size_t(p0 + 1u) : size_t(id1)) * size_t(N) + size_t(n0);
        Y[y1] = T(t10);
        if (has_n1) Y[y1 + 1u] = T(t11);
      }
#endif
    }
  }
}
}
#undef H4_M17_STORE2

#elif HINT4_MOE_MODE == 18

static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 18 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 128, BK = 64, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K_IN / FG;
constexpr int NSL = K_IN / BK;
constexpr int CAP = (BM * BN) / NT;
constexpr int OT_ROWS = 24;
constexpr int OTP = BN + 1;
static_assert(K_IN >= FG && (K_IN % FG) == 0, "HINT4_MOE_MODE 18 requires K_IN % 256 == 0");
static_assert(N_OUT >= BN && (N_OUT % BN) == 0, "HINT4_MOE_MODE 18 requires N_OUT % 128 == 0");

threadgroup union {
  int8_t w_tg[2][BN * BK];
  struct {
    float ot[OT_ROWS][OTP];
    int omap[256];
  } epi;
} smem __attribute__((aligned(16)));
static_assert(sizeof(smem) == 16384u, "HINT4_MOE_MODE 18 SMEM must be 16384 B");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint pair_idx = threadgroup_position_in_grid.x;
if (pair_idx >= TCOUNT[0]) return;

const uint4 td = ((const device uint4*)TILES)[pair_idx];
const int row_s0 = int(td.x);
const uint ex = td.y;
const int tr0 = int(td.z);
const int tr1 = int(td.w);
const int n0 = int(threadgroup_position_in_grid.y) * BN;
if (n0 >= N_OUT || tr0 <= 0) return;

const bool has_t1 = (tr1 > 0);
const int row_s1 = row_s0 + BM;
const size_t xs_rows = size_t(ACT_S_shape[1]);
const int m_rows = int(ORDER_shape[0]) / TOPK;

const uint lut_neg_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + (lane & 1u)];
const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];

const uint r_w = tid >> 1;
const uint h_w = tid & 1u;
const device uchar* wsrc = W_DN_Q + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w))) * size_t(K_IN / 2) + size_t(h_w) * 16u;
const size_t ms_row_off = (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w))) * size_t(KG);
const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(KG);

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX0(
    (device int8_t*)ACT_Q + size_t(row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, tr0),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX1(
    (device int8_t*)ACT_Q + size_t(has_t1 ? row_s1 : row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, has_t1 ? tr1 : 1),
    array<int32_t, 2>({1, K_IN}));

using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;

bool hover = false;
auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX0.template slice<BK, BM>(0, 0)), w_tensor, int>();
auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX1.template slice<BK, BM>(0, 0)), w_tensor, int>();
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc0[CAP];
float acc1[CAP];

// Prologue: decode sl = 0 into w_tg[0]
ulong m64_reg = ((const device ulong*)W_DN_M)[ms_row_off];
{
  const uint4 pw0 = *(const device uint4*)(wsrc);
  const uint chunk0 = h_w << 1;
  const uint chunk1 = chunk0 | 1u;
  const uint m0 = uint((m64_reg >> (chunk0 * 4u)) & 0xFul);
  const uint m1 = uint((m64_reg >> (chunk1 * 4u)) & 0xFul);
  uint4 wr0, wr1;
  H4_DECODE_U2_REG_LUT(pw0.xy, m0, lut_neg_lane, lut_pos_lane, wr0);
  H4_DECODE_U2_REG_LUT(pw0.zw, m1, lut_neg_lane, lut_pos_lane, wr1);
  threadgroup uint4* wdst0 = (threadgroup uint4*)(&smem.w_tg[0][r_w * 64u + h_w * 32u]);
  wdst0[0] = wr0;
  wdst0[1] = wr1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int sl = 0; sl < NSL; ++sl) {
  const int cur = sl & 1;
  const int nxt = cur ^ 1;
  const int g = sl >> 2;
  const int hk = sl & 3;
  w_tensor sW_cur(&smem.w_tg[cur][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
  auto sa0 = tX0.template slice<BK, BM>(sl * BK, 0);
  auto sa1 = tX1.template slice<BK, BM>(sl * BK, 0);
  if (hk == 0) {
    op_m.run(sa0, sW_cur, cT0);
    if (has_t1) op_m.run(sa1, sW_cur, cT1);
  } else {
    op_a.run(sa0, sW_cur, cT0);
    if (has_t1) op_a.run(sa1, sW_cur, cT1);
  }

  if (sl + 1 < NSL) {
    const int nxt_sl = sl + 1;
    const int nxt_hk = nxt_sl & 3;
    if (nxt_hk == 0) {
      m64_reg = ((const device ulong*)W_DN_M)[ms_row_off + size_t(nxt_sl >> 2)];
    }
    const uint4 pw_nxt = *(const device uint4*)(wsrc + size_t(nxt_sl) * 32u);
    const uint chunk0 = (uint(nxt_hk) << 2) | (h_w << 1);
    const uint chunk1 = chunk0 | 1u;
    const uint m0 = uint((m64_reg >> (chunk0 * 4u)) & 0xFul);
    const uint m1 = uint((m64_reg >> (chunk1 * 4u)) & 0xFul);
    uint4 wr0, wr1;
    H4_DECODE_U2_REG_LUT(pw_nxt.xy, m0, lut_neg_lane, lut_pos_lane, wr0);
    H4_DECODE_U2_REG_LUT(pw_nxt.zw, m1, lut_neg_lane, lut_pos_lane, wr1);
    threadgroup uint4* wdst = (threadgroup uint4*)(&smem.w_tg[nxt][r_w * 64u + h_w * 32u]);
    wdst[0] = wr0;
    wdst[1] = wr1;
  }

  if (hk == 3) {
    const size_t xs0_g_off = size_t(g) * xs_rows + size_t(row_s0);
    const size_t xs1_g_off = size_t(g) * xs_rows + size_t(row_s1);
    const size_t ws_g_off = ws_base + size_t(g);
    if (g == 0) {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r);
        }
      }
      if (has_t1) {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT1, i, r_c, n_c) {
            const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
            acc1[i] = float(cT1[i]) * (ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT1, i, r_c, n_c) {
            const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
            acc1[i] = float(cT1[i]) * (ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r);
          }
        }
      }
    } else {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r, acc0[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r, acc0[i]);
        }
      }
      if (has_t1) {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT1, i, r_c, n_c) {
            const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
            acc1[i] = metal::fma(float(cT1[i]), ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r, acc1[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT1, i, r_c, n_c) {
            const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
            acc1[i] = metal::fma(float(cT1[i]), ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r, acc1[i]);
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup int* tok_t = smem.epi.omap;
threadgroup float* wt_t = (threadgroup float*)(smem.epi.omap + 2 * BM);
if (int(tid) < tr0) {
  const int orig_pair0 = int(ORDER[row_s0 + int(tid)]);
  tok_t[tid] = orig_pair0 / TOPK;
  wt_t[tid] = float(SCORES[orig_pair0]);
}
if (has_t1 && int(tid) < tr1) {
  const int orig_pair1 = int(ORDER[row_s1 + int(tid)]);
  tok_t[BM + tid] = orig_pair1 / TOPK;
  wt_t[BM + tid] = float(SCORES[orig_pair1]);
}

constexpr int ROWS_PER_SG = OT_ROWS / NSG;
const int n_sub = has_t1 ? 2 : 1;
for (int p = 0; p < n_sub; ++p) {
  const int p_rows = (p == 0) ? tr0 : tr1;
  const int meta_off = (p == 0) ? 0 : BM;
  for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
    if (OT_ROWS * h >= p_rows) break;
    if (p > 0 || h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) smem.epi.ot[r][n_c] = (p == 0) ? acc0[i] : acc1[i];
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) smem.epi.ot[r][n_c] = (p == 0) ? acc0[i] : acc1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_base = int(sgid) * ROWS_PER_SG;
    #pragma clang loop unroll(full)
    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
      const int lr = row_base + r_sub;
      const int row = OT_ROWS * h + lr;
      if (row >= p_rows) break;
      const int tok = tok_t[meta_off + row];
      const float w_row = wt_t[meta_off + row];
      if (tok >= 0 && tok < m_rows) {
        const size_t y_base = size_t(tok) * size_t(N_OUT) + size_t(n0);
        const threadgroup float* ot_row = &smem.epi.ot[lr][int(lane)];
        device atomic_int* y_ptr = &Y[y_base + size_t(lane)];
        const float v0 = ot_row[0] * w_row;
        const float v1 = ot_row[32] * w_row;
        const float v2 = ot_row[64] * w_row;
        const float v3 = ot_row[96] * w_row;
        const bool any_ovf = (!hover) && (!(metal::abs(v0) < 32.0f) || !(metal::abs(v1) < 32.0f) || !(metal::abs(v2) < 32.0f) || !(metal::abs(v3) < 32.0f));
        if (!simd_any(any_ovf)) {
          if (!hover) {
            atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), memory_order_relaxed);
          }
        } else if (!hover) {
          const float vals[4] = { v0, v1, v2, v3 };
          #pragma clang loop unroll(full)
          for (int chunk = 0; chunk < 4; ++chunk) {
            const float fv = vals[chunk];
            if (metal::abs(fv) < 32.0f) {
              atomic_fetch_add_explicit(&y_ptr[chunk * 32], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            } else if (metal::isnan(fv)) {
              atomic_fetch_or_explicit(&OVF_CNT[0], 0x80000000u, memory_order_relaxed);
            } else {
              const size_t y_idx = y_base + size_t(chunk * 32 + int(lane));
              const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
              const int hi = int(metal::trunc(fc * 0.03125f));
              const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
              atomic_fetch_add_explicit(&y_ptr[chunk * 32], lo, memory_order_relaxed);
              const uint pos = atomic_fetch_add_explicit(&OVF_CNT[0], 1u, memory_order_relaxed);
              if (pos < 262144u) {
                atomic_store_explicit(&OVF_IDX[pos], uint(y_idx), memory_order_relaxed);
                atomic_store_explicit(&OVF_VAL[pos], hi, memory_order_relaxed);
              }
            }
          }
        }
      }
    }
  }
}

#elif HINT4_MOE_MODE == 19

static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 19 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(TILE_QUAD == 2 || TILE_QUAD == 4, "HINT4_MOE_MODE 19 requires TILE_QUAD == 2 or 4");
using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 64, BK = 64, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K_IN / FG;
constexpr int NSL = K_IN / BK;
constexpr int CAP = (BM * BN) / NT;
constexpr int OT_ROWS = 16;
constexpr int OTP = BN + 1;
static_assert(K_IN >= FG && (K_IN % FG) == 0, "HINT4_MOE_MODE 19 requires K_IN % 256 == 0");
static_assert(N_OUT >= BN && (N_OUT % BN) == 0, "HINT4_MOE_MODE 19 requires N_OUT % 64 == 0");

threadgroup union {
  int8_t w_tg[2][BN * BK];
  struct {
    float ot[OT_ROWS][OTP];
    int tok_t[4 * BM];
    float wt_t[4 * BM];
  } epi;
} smem __attribute__((aligned(16)));
static_assert(sizeof(smem) == 8192u, "HINT4_MOE_MODE 19 SMEM must be 8192 B");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint q_idx = threadgroup_position_in_grid.x;
if (q_idx >= QCOUNT[0]) return;

const uint4 qd = ((const device uint4*)QUADS)[q_idx];
const int row_s0 = int(qd.x);
const uint ex = qd.y;
const uint packed_tr = qd.z;
const int n0 = int(threadgroup_position_in_grid.y) * BN;
if (n0 >= N_OUT) return;

const int tr0 = int(packed_tr & 0xFFu);
if (tr0 <= 0) return;
const int tr1 = int((packed_tr >> 8) & 0xFFu);
const int tr2 = (TILE_QUAD == 4) ? int((packed_tr >> 16) & 0xFFu) : 0;
const int tr3 = (TILE_QUAD == 4) ? int((packed_tr >> 24) & 0xFFu) : 0;

const int row_s1 = row_s0 + tr0;
const int row_s2 = row_s1 + tr1;
const int row_s3 = row_s2 + tr2;

const size_t xs_rows = size_t(ACT_S_shape[1]);
const int m_rows = int(ORDER_shape[0]) / TOPK;

const uint lut_neg_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + (lane & 1u)];
const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];

const uint r_w = tid >> 2;
const uint c_w = tid & 3u;
const device uchar* wsrc = W_DN_Q + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w))) * size_t(K_IN / 2) + size_t(c_w) * 8u;
const size_t ms_row_off = (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w))) * size_t(KG);
const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(KG);

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX0(
    (device int8_t*)ACT_Q + size_t(row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, tr0),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX1(
    (device int8_t*)ACT_Q + size_t((tr1 > 0) ? row_s1 : row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, (tr1 > 0) ? tr1 : 1),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX2(
    (device int8_t*)ACT_Q + size_t((tr2 > 0) ? row_s2 : row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, (tr2 > 0) ? tr2 : 1),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX3(
    (device int8_t*)ACT_Q + size_t((tr3 > 0) ? row_s3 : row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, (tr3 > 0) ? tr3 : 1),
    array<int32_t, 2>({1, K_IN}));

using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;

bool hover = false;
auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX0.template slice<BK, BM>(0, 0)), w_tensor, int>();
auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX1.template slice<BK, BM>(0, 0)), w_tensor, int>();
auto cT2 = op_m.template get_destination_cooperative_tensor<decltype(tX2.template slice<BK, BM>(0, 0)), w_tensor, int>();
auto cT3 = op_m.template get_destination_cooperative_tensor<decltype(tX3.template slice<BK, BM>(0, 0)), w_tensor, int>();
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc0[CAP];
float acc1[CAP];
float acc2[CAP];
float acc3[CAP];

// Prologue: decode sl = 0 into w_tg[0]
ulong m64_reg = ((const device ulong*)W_DN_M)[ms_row_off];
{
  const uint2 pw0 = *(const device uint2*)(wsrc);
  const uint m4 = uint((m64_reg >> (c_w * 4u)) & 0xFul);
  uint4 wr;
  H4_DECODE_U2_REG_LUT(pw0, m4, lut_neg_lane, lut_pos_lane, wr);
  *(threadgroup uint4*)(&smem.w_tg[0][r_w * 64u + c_w * 16u]) = wr;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int sl = 0; sl < NSL; ++sl) {
  const int cur = sl & 1;
  const int nxt = cur ^ 1;
  const int g = sl >> 2;
  const int hk = sl & 3;
  w_tensor sW_cur(&smem.w_tg[cur][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
  auto sa0 = tX0.template slice<BK, BM>(sl * BK, 0);
  auto sa1 = tX1.template slice<BK, BM>(sl * BK, 0);
  if (hk == 0) {
    op_m.run(sa0, sW_cur, cT0);
    if (tr1 > 0) op_m.run(sa1, sW_cur, cT1);
    if constexpr (TILE_QUAD == 4) {
      auto sa2 = tX2.template slice<BK, BM>(sl * BK, 0);
      auto sa3 = tX3.template slice<BK, BM>(sl * BK, 0);
      if (tr2 > 0) op_m.run(sa2, sW_cur, cT2);
      if (tr3 > 0) op_m.run(sa3, sW_cur, cT3);
    }
  } else {
    op_a.run(sa0, sW_cur, cT0);
    if (tr1 > 0) op_a.run(sa1, sW_cur, cT1);
    if constexpr (TILE_QUAD == 4) {
      auto sa2 = tX2.template slice<BK, BM>(sl * BK, 0);
      auto sa3 = tX3.template slice<BK, BM>(sl * BK, 0);
      if (tr2 > 0) op_a.run(sa2, sW_cur, cT2);
      if (tr3 > 0) op_a.run(sa3, sW_cur, cT3);
    }
  }

  if (sl + 1 < NSL) {
    const int nxt_sl = sl + 1;
    const int nxt_hk = nxt_sl & 3;
    if (nxt_hk == 0) {
      m64_reg = ((const device ulong*)W_DN_M)[ms_row_off + size_t(nxt_sl >> 2)];
    }
    const uint2 pw_nxt = *(const device uint2*)(wsrc + size_t(nxt_sl) * 32u);
    const uint chunk16 = (uint(nxt_hk) << 2) | c_w;
    const uint m4 = uint((m64_reg >> (chunk16 * 4u)) & 0xFul);
    uint4 wr;
    H4_DECODE_U2_REG_LUT(pw_nxt, m4, lut_neg_lane, lut_pos_lane, wr);
    *(threadgroup uint4*)(&smem.w_tg[nxt][r_w * 64u + c_w * 16u]) = wr;
  }

  if (hk == 3) {
    const size_t xs0_g_off = size_t(g) * xs_rows + size_t(row_s0);
    const size_t xs1_g_off = size_t(g) * xs_rows + size_t(row_s1);
    const size_t xs2_g_off = size_t(g) * xs_rows + size_t(row_s2);
    const size_t xs3_g_off = size_t(g) * xs_rows + size_t(row_s3);
    const size_t ws_g_off = ws_base + size_t(g);
#define H4_M19_SCALE_BODY()                                                                      \
    const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];                               \
    const float s0 = ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r;                        \
    acc0[i] = (g == 0) ? (float(cT0[i]) * s0) : metal::fma(float(cT0[i]), s0, acc0[i]);          \
    if (tr1 > 0) {                                                                               \
      const float s1 = ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r;                      \
      acc1[i] = (g == 0) ? (float(cT1[i]) * s1) : metal::fma(float(cT1[i]), s1, acc1[i]);        \
    }                                                                                            \
    if constexpr (TILE_QUAD == 4) {                                                              \
      if (tr2 > 0) {                                                                             \
        const float s2 = ACT_S[xs2_g_off + size_t(min(r_c, tr2 - 1))] * ws_r;                    \
        acc2[i] = (g == 0) ? (float(cT2[i]) * s2) : metal::fma(float(cT2[i]), s2, acc2[i]);      \
      }                                                                                          \
      if (tr3 > 0) {                                                                             \
        const float s3 = ACT_S[xs3_g_off + size_t(min(r_c, tr3 - 1))] * ws_r;                    \
        acc3[i] = (g == 0) ? (float(cT3[i]) * s3) : metal::fma(float(cT3[i]), s3, acc3[i]);      \
      }                                                                                          \
    }
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
        H4_M19_SCALE_BODY();
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        H4_M19_SCALE_BODY();
      }
    }
#undef H4_M19_SCALE_BODY
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

{
  const int t_slot = int(tid >> 6);
  const int r_slot = int(tid & 63u);
  const int tr_slot = (t_slot == 0) ? tr0 : ((t_slot == 1) ? tr1 : ((t_slot == 2) ? tr2 : tr3));
  const int rs_slot = (t_slot == 0) ? row_s0 : ((t_slot == 1) ? row_s1 : ((t_slot == 2) ? row_s2 : row_s3));
  if (t_slot < TILE_QUAD && r_slot < tr_slot) {
    const int orig_pair = int(ORDER[rs_slot + r_slot]);
    smem.epi.tok_t[t_slot * BM + r_slot] = orig_pair / TOPK;
    smem.epi.wt_t[t_slot * BM + r_slot] = float(SCORES[orig_pair]);
  }
}

constexpr int ROWS_PER_SG = OT_ROWS / NSG;
#pragma clang loop unroll(full)
for (int p = 0; p < TILE_QUAD; ++p) {
  const int p_rows = (p == 0) ? tr0 : ((p == 1) ? tr1 : ((p == 2) ? tr2 : tr3));
  if (p_rows <= 0) break;
  const int meta_off = p * BM;
  for (int h = 0; h < BM / OT_ROWS; ++h) {
    if (OT_ROWS * h >= p_rows) break;
    if (p > 0 || h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) {
          float v = acc0[i];
          if (p == 1) v = acc1[i];
          else if constexpr (TILE_QUAD == 4) {
            if (p == 2) v = acc2[i];
            else if (p == 3) v = acc3[i];
          }
          smem.epi.ot[r][n_c] = v;
        }
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) {
          float v = acc0[i];
          if (p == 1) v = acc1[i];
          else if constexpr (TILE_QUAD == 4) {
            if (p == 2) v = acc2[i];
            else if (p == 3) v = acc3[i];
          }
          smem.epi.ot[r][n_c] = v;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_base = int(sgid) * ROWS_PER_SG;
    #pragma clang loop unroll(full)
    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
      const int lr = row_base + r_sub;
      const int row = OT_ROWS * h + lr;
      if (row >= p_rows) break;
      const int tok = smem.epi.tok_t[meta_off + row];
      const float w_row = smem.epi.wt_t[meta_off + row];
      if (tok >= 0 && tok < m_rows) {
        const size_t y_base = size_t(tok) * size_t(N_OUT) + size_t(n0);
        const threadgroup float* ot_row = &smem.epi.ot[lr][int(lane)];
        device atomic_int* y_ptr = &Y[y_base + size_t(lane)];
        const float v0 = ot_row[0] * w_row;
        const float v1 = ot_row[32] * w_row;
        const bool any_ovf = (!hover) && (!(metal::abs(v0) < 32.0f) || !(metal::abs(v1) < 32.0f));
        if (!simd_any(any_ovf)) {
          if (!hover) {
            atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), memory_order_relaxed);
            atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), memory_order_relaxed);
          }
        } else if (!hover) {
          const float vals[2] = { v0, v1 };
          #pragma clang loop unroll(full)
          for (int chunk = 0; chunk < 2; ++chunk) {
            const float fv = vals[chunk];
            if (metal::abs(fv) < 32.0f) {
              atomic_fetch_add_explicit(&y_ptr[chunk * 32], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            } else if (metal::isnan(fv)) {
              atomic_fetch_or_explicit(&OVF_CNT[0], 0x80000000u, memory_order_relaxed);
            } else {
              const size_t y_idx = y_base + size_t(chunk * 32 + int(lane));
              const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
              const int hi = int(metal::trunc(fc * 0.03125f));
              const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
              atomic_fetch_add_explicit(&y_ptr[chunk * 32], lo, memory_order_relaxed);
              const uint pos = atomic_fetch_add_explicit(&OVF_CNT[0], 1u, memory_order_relaxed);
              if (pos < 262144u) {
                atomic_store_explicit(&OVF_IDX[pos], uint(y_idx), memory_order_relaxed);
                atomic_store_explicit(&OVF_VAL[pos], hi, memory_order_relaxed);
              }
            }
          }
        }
      }
    }
  }
}

#elif HINT4_MOE_MODE == 20

static_assert(QUAD_LIM >= 1 && QUAD_LIM <= 4, "HINT4_MOE_MODE 20 requires 1 <= QUAD_LIM <= 4");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const uint n_tiles = TCOUNT[0];
const device uint4* tiles = (const device uint4*)TILES;
device uint4* quads = (device uint4*)QUADS;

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

  const bool is_emit = valid && (((idx - rs) % uint(QUAD_LIM)) == 0u);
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
    const uint tr0 = td.z;
    uint tr1 = 0u;
    uint tr2 = 0u;
    uint tr3 = 0u;
    uint prev_x = td.x;
    uint prev_z = td.z;
    #pragma clang loop unroll(full)
    for (uint k = 1u; k < uint(QUAD_LIM); ++k) {
      if (idx + k < n_tiles && prev_z == 64u) {
        const uint4 td_k = tiles[idx + k];
        if (td_k.y == td.y && td_k.x == prev_x + 64u) {
          if (k == 1u) tr1 = td_k.z;
          else if (k == 2u) tr2 = td_k.z;
          else if (k == 3u) tr3 = td_k.z;
          prev_x = td_k.x;
          prev_z = td_k.z;
        } else {
          prev_z = 0u;
        }
      } else {
        prev_z = 0u;
      }
    }
    const uint packed_tr = (tr0 & 0xFFu) | ((tr1 & 0xFFu) << 8) | ((tr2 & 0xFFu) << 16) | ((tr3 & 0xFFu) << 24);
    quads[my_out] = uint4(td.x, td.y, packed_tr, 0u);
  }
  out_base += chunk_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) QCOUNT[0] = out_base;

#elif HINT4_MOE_MODE == 21

static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 21 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(K >= 256 && (K % 256) == 0, "HINT4_MOE_MODE 21 requires K % 256 == 0");
static_assert(INTER >= 256 && (INTER % 256) == 0, "HINT4_MOE_MODE 21 requires INTER % 256 == 0");

const uint u = threadgroup_position_in_grid.z;
if (u >= NUM_ACTIVE[0]) return;

const uint h = threadgroup_position_in_grid.y;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint ex = ACTIVE_EXP[u];
const uint p_lo = EXP_OFF[u];
const uint p_hi = EXP_OFF[u + 1u];

const uint lut_neg_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + (lane & 1u)];
const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];

threadgroup float sw_tg[8][256] __attribute__((aligned(16)));

constexpr int NB = K / 256;
constexpr int NB4 = NB & ~3;
const uint blk4 = lane >> 3;
const uint chunk32 = lane & 7u;
const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
const uint m_sh = (chunk32 & 3u) * 8u;
const size_t ex_row_base = size_t(ex) * size_t(2 * INTER);
const uint h_col0 = h * 256u;

#define H4_M21_DOT16_PAIR(WQ_G_, WQ_U_, K_OFF_)                                                              \
  do {                                                                                                       \
    float dg_, du_;                                                                                          \
    h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[0]) * size_t(K) + (K_OFF_), dg_, du_); \
    g_acc0 = metal::fma(dg_, ws_g, g_acc0);                                                                  \
    u_acc0 = metal::fma(du_, ws_u, u_acc0);                                                                  \
    if (p_chunk > 1u) {                                                                                      \
      h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[1]) * size_t(K) + (K_OFF_), dg_, du_); \
      g_acc1 = metal::fma(dg_, ws_g, g_acc1);                                                                \
      u_acc1 = metal::fma(du_, ws_u, u_acc1);                                                                \
      if (p_chunk > 2u) {                                                                                    \
        h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[2]) * size_t(K) + (K_OFF_), dg_, du_); \
        g_acc2 = metal::fma(dg_, ws_g, g_acc2);                                                              \
        u_acc2 = metal::fma(du_, ws_u, u_acc2);                                                              \
        if (p_chunk > 3u) {                                                                                  \
          h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[3]) * size_t(K) + (K_OFF_), dg_, du_); \
          g_acc3 = metal::fma(dg_, ws_g, g_acc3);                                                            \
          u_acc3 = metal::fma(du_, ws_u, u_acc3);                                                            \
          if (p_chunk > 4u) {                                                                                \
            h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[4]) * size_t(K) + (K_OFF_), dg_, du_); \
            g_acc4 = metal::fma(dg_, ws_g, g_acc4);                                                          \
            u_acc4 = metal::fma(du_, ws_u, u_acc4);                                                          \
            if (p_chunk > 5u) {                                                                              \
              h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[5]) * size_t(K) + (K_OFF_), dg_, du_); \
              g_acc5 = metal::fma(dg_, ws_g, g_acc5);                                                        \
              u_acc5 = metal::fma(du_, ws_u, u_acc5);                                                        \
              if (p_chunk > 6u) {                                                                            \
                h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[6]) * size_t(K) + (K_OFF_), dg_, du_); \
                g_acc6 = metal::fma(dg_, ws_g, g_acc6);                                                      \
                u_acc6 = metal::fma(du_, ws_u, u_acc6);                                                      \
                if (p_chunk > 7u) {                                                                          \
                  h4_dot16_i8_2row_lowreg_dev((WQ_G_), (WQ_U_), X_ROT + size_t(xrow[7]) * size_t(K) + (K_OFF_), dg_, du_); \
                  g_acc7 = metal::fma(dg_, ws_g, g_acc7);                                                    \
                  u_acc7 = metal::fma(du_, ws_u, u_acc7);                                                    \
                }                                                                                            \
              }                                                                                              \
            }                                                                                                \
          }                                                                                                  \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  } while (0)

for (uint p0 = p_lo; p0 < p_hi; p0 += 8u) {
  if (p0 > p_lo) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p_chunk = metal::min(8u, p_hi - p0);
  const uint xrow_lane = (lane < p_chunk) ? (SORTED_PAIR[p0 + lane] / uint(K_TOP)) : 0u;
  uint xrow[8];
#pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    xrow[j] = simd_shuffle(xrow_lane, ushort(j));
  }

  for (int r = 0; r < 32; ++r) {
    const uint col_local = uint(r) * 8u + sgid;
    const size_t row_g = ex_row_base + size_t(h_col0 + col_local);
    const size_t row_u = row_g + size_t(INTER);
    const device uchar* wg_ptr = W + row_g * size_t(K / 2);
    const device uchar* wu_ptr = W + row_u * size_t(K / 2);
    const size_t ms_g_base = row_g * size_t(NB);
    const size_t ms_u_base = row_u * size_t(NB);

    float g_acc0 = 0.0f, u_acc0 = 0.0f;
    float g_acc1 = 0.0f, u_acc1 = 0.0f;
    float g_acc2 = 0.0f, u_acc2 = 0.0f;
    float g_acc3 = 0.0f, u_acc3 = 0.0f;
    float g_acc4 = 0.0f, u_acc4 = 0.0f;
    float g_acc5 = 0.0f, u_acc5 = 0.0f;
    float g_acc6 = 0.0f, u_acc6 = 0.0f;
    float g_acc7 = 0.0f, u_acc7 = 0.0f;

    for (int g0 = 0; g0 < NB4; g0 += 4) {
      const uint4 pw_g = *(const device uint4*)(wg_ptr + size_t(g0) * 128u + w_lane_off);
      const uint4 pw_u = *(const device uint4*)(wu_ptr + size_t(g0) * 128u + w_lane_off);
      const ulong mg64_l = (lane < 4u) ? ulong(MS[ms_g_base + size_t(g0) + size_t(lane)]) : 0ul;
      const ulong mu64_l = (lane < 4u) ? ulong(MS[ms_u_base + size_t(g0) + size_t(lane)]) : 0ul;
      const float ws_g_l = (lane < 4u) ? WS[ms_g_base + size_t(g0) + size_t(lane)] : 0.0f;
      const float ws_u_l = (lane < 4u) ? WS[ms_u_base + size_t(g0) + size_t(lane)] : 0.0f;
      const uint mg_lo = simd_shuffle(uint(mg64_l & 0xFFFFFFFFul), ushort(blk4));
      const uint mg_hi = simd_shuffle(uint(mg64_l >> 32), ushort(blk4));
      const uint mu_lo = simd_shuffle(uint(mu64_l & 0xFFFFFFFFul), ushort(blk4));
      const uint mu_hi = simd_shuffle(uint(mu64_l >> 32), ushort(blk4));
      const float ws_g = simd_shuffle(ws_g_l, ushort(blk4));
      const float ws_u = simd_shuffle(ws_u_l, ushort(blk4));
      const uint mg_w = (chunk32 < 4u) ? mg_lo : mg_hi;
      const uint mu_w = (chunk32 < 4u) ? mu_lo : mu_hi;
      const uint mg0 = (mg_w >> m_sh) & 0xFu;
      const uint mg1 = (mg_w >> (m_sh + 4u)) & 0xFu;
      const uint mu0 = (mu_w >> m_sh) & 0xFu;
      const uint mu1 = (mu_w >> (m_sh + 4u)) & 0xFu;
      const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);

      uint4 wqg, wqu;
      H4_DECODE_U2_REG_LUT(pw_g.xy, mg0, lut_neg_lane, lut_pos_lane, wqg);
      H4_DECODE_U2_REG_LUT(pw_u.xy, mu0, lut_neg_lane, lut_pos_lane, wqu);
      H4_M21_DOT16_PAIR(wqg, wqu, xk);

      H4_DECODE_U2_REG_LUT(pw_g.zw, mg1, lut_neg_lane, lut_pos_lane, wqg);
      H4_DECODE_U2_REG_LUT(pw_u.zw, mu1, lut_neg_lane, lut_pos_lane, wqu);
      H4_M21_DOT16_PAIR(wqg, wqu, xk + 16u);
    }

    if constexpr ((NB & 3) != 0) {
      constexpr int NB_REM = NB - NB4;
      const int g_tail = NB4 + int(blk4);
      const bool live_g = (g_tail < NB);
      const int g_safe = metal::min(g_tail, NB - 1);
      const uint4 pw_g = *(const device uint4*)(wg_ptr + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
      const uint4 pw_u = *(const device uint4*)(wu_ptr + size_t(g_safe) * 128u + size_t(chunk32) * 16u);
      const ulong mg64_l = (int(lane) < NB_REM) ? ulong(MS[ms_g_base + size_t(NB4) + size_t(lane)]) : 0ul;
      const ulong mu64_l = (int(lane) < NB_REM) ? ulong(MS[ms_u_base + size_t(NB4) + size_t(lane)]) : 0ul;
      const float ws_g_l = (int(lane) < NB_REM) ? WS[ms_g_base + size_t(NB4) + size_t(lane)] : 0.0f;
      const float ws_u_l = (int(lane) < NB_REM) ? WS[ms_u_base + size_t(NB4) + size_t(lane)] : 0.0f;
      const ushort b_src = ushort(metal::min(int(blk4), NB_REM - 1));
      const uint mg_lo = simd_shuffle(uint(mg64_l & 0xFFFFFFFFul), b_src);
      const uint mg_hi = simd_shuffle(uint(mg64_l >> 32), b_src);
      const uint mu_lo = simd_shuffle(uint(mu64_l & 0xFFFFFFFFul), b_src);
      const uint mu_hi = simd_shuffle(uint(mu64_l >> 32), b_src);
      const float ws_g_sh = simd_shuffle(ws_g_l, b_src);
      const float ws_u_sh = simd_shuffle(ws_u_l, b_src);
      const float ws_g = live_g ? ws_g_sh : 0.0f;
      const float ws_u = live_g ? ws_u_sh : 0.0f;
      const uint mg_w = (chunk32 < 4u) ? mg_lo : mg_hi;
      const uint mu_w = (chunk32 < 4u) ? mu_lo : mu_hi;
      const uint mg0 = (mg_w >> m_sh) & 0xFu;
      const uint mg1 = (mg_w >> (m_sh + 4u)) & 0xFu;
      const uint mu0 = (mu_w >> m_sh) & 0xFu;
      const uint mu1 = (mu_w >> (m_sh + 4u)) & 0xFu;
      const size_t xk = size_t(g_safe) * 256u + size_t(chunk32) * 32u;

      uint4 wqg, wqu;
      H4_DECODE_U2_REG_LUT(pw_g.xy, mg0, lut_neg_lane, lut_pos_lane, wqg);
      H4_DECODE_U2_REG_LUT(pw_u.xy, mu0, lut_neg_lane, lut_pos_lane, wqu);
      if (live_g) {
        H4_M21_DOT16_PAIR(wqg, wqu, xk);
      }

      H4_DECODE_U2_REG_LUT(pw_g.zw, mg1, lut_neg_lane, lut_pos_lane, wqg);
      H4_DECODE_U2_REG_LUT(pw_u.zw, mu1, lut_neg_lane, lut_pos_lane, wqu);
      if (live_g) {
        H4_M21_DOT16_PAIR(wqg, wqu, xk + 16u);
      }
    }

    float g_lane = 0.0f;
    float u_lane = 0.0f;
    {
      const float gt = simd_sum(g_acc0);
      const float ut = simd_sum(u_acc0);
      if (lane == 0u) { g_lane = gt; u_lane = ut; }
    }
    if (p_chunk > 1u) {
      {
        const float gt = simd_sum(g_acc1);
        const float ut = simd_sum(u_acc1);
        if (lane == 1u) { g_lane = gt; u_lane = ut; }
      }
      if (p_chunk > 2u) {
        {
          const float gt = simd_sum(g_acc2);
          const float ut = simd_sum(u_acc2);
          if (lane == 2u) { g_lane = gt; u_lane = ut; }
        }
        if (p_chunk > 3u) {
          {
            const float gt = simd_sum(g_acc3);
            const float ut = simd_sum(u_acc3);
            if (lane == 3u) { g_lane = gt; u_lane = ut; }
          }
          if (p_chunk > 4u) {
            {
              const float gt = simd_sum(g_acc4);
              const float ut = simd_sum(u_acc4);
              if (lane == 4u) { g_lane = gt; u_lane = ut; }
            }
            if (p_chunk > 5u) {
              {
                const float gt = simd_sum(g_acc5);
                const float ut = simd_sum(u_acc5);
                if (lane == 5u) { g_lane = gt; u_lane = ut; }
              }
              if (p_chunk > 6u) {
                {
                  const float gt = simd_sum(g_acc6);
                  const float ut = simd_sum(u_acc6);
                  if (lane == 6u) { g_lane = gt; u_lane = ut; }
                }
                if (p_chunk > 7u) {
                  const float gt = simd_sum(g_acc7);
                  const float ut = simd_sum(u_acc7);
                  if (lane == 7u) { g_lane = gt; u_lane = ut; }
                }
              }
            }
          }
        }
      }
    }
    if (lane < p_chunk) {
      sw_tg[lane][col_local] = (g_lane / (1.0f + metal::exp(-g_lane))) * u_lane;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid < p_chunk) {
    const uint k0 = h_col0 + lane * 8u;
    const uint smask = tnx_sign_mask8(k0);
    float rv[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      const float swv = sw_tg[sgid][lane * 8u + uint(i)];
      rv[i] = (((smask >> i) & 1u) != 0u) ? -swv : swv;
    }
    TNX_FWHT256(rv, 0, lane);
    const size_t out_off = size_t(p0 + sgid) * size_t(INTER) + size_t(k0);
    if constexpr (sizeof(OT) == 2) {
      const vec<OT, 4> o0 = vec<OT, 4>(OT(rv[0]), OT(rv[1]), OT(rv[2]), OT(rv[3]));
      const vec<OT, 4> o1 = vec<OT, 4>(OT(rv[4]), OT(rv[5]), OT(rv[6]), OT(rv[7]));
      *(device uint4*)(ACT_ROT_SORTED + out_off) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    } else {
      *(device vec<OT, 4>*)(ACT_ROT_SORTED + out_off) = vec<OT, 4>(OT(rv[0]), OT(rv[1]), OT(rv[2]), OT(rv[3]));
      *(device vec<OT, 4>*)(ACT_ROT_SORTED + out_off + 4u) = vec<OT, 4>(OT(rv[4]), OT(rv[5]), OT(rv[6]), OT(rv[7]));
    }
  }
}
#undef H4_M21_DOT16_PAIR

#elif HINT4_MOE_MODE == 22

static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 22 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(K == 512, "HINT4_MOE_MODE 22 requires K == 512");

const uint u = threadgroup_position_in_grid.z;
if (u >= NUM_ACTIVE[0]) return;
const int n0 = int(threadgroup_position_in_grid.y) * 64;
if (n0 >= N) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const uint ex = ACTIVE_EXP[u];
const uint p_lo = EXP_OFF[u];
const uint p_hi = EXP_OFF[u + 1u];

const uint lut_neg_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + (lane & 1u)];
const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];

constexpr uint P_CHUNK_MAX = (sizeof(AT) == 2) ? 8u : 4u;
threadgroup AT x_tg[P_CHUNK_MAX][512] __attribute__((aligned(16)));

const uint half_sg = lane >> 4;
const uint sub16 = lane & 15u;
const uint g = sub16 >> 3;
const uint chunk32 = sub16 & 7u;
const uint w_off = sub16 * 16u;
const uint x_off = sub16 * 32u;
const ushort ms_src_lane = ushort((half_sg << 4) | g);
const uint m_sh = (chunk32 & 3u) * 8u;

#define H4_M22_DOT_J(J_)                                                                \
  do {                                                                                  \
    const threadgroup AT* xp_ = &x_tg[(J_)][x_off];                                     \
    const float d0_ = h4_dot16_i8_lowreg_tg(wq0, xp_);                                  \
    const float d1_ = h4_dot16_i8_lowreg_tg(wq1, xp_ + 16u);                            \
    float v_ = (d0_ + d1_) * ws;                                                        \
    v_ += simd_shuffle_xor(v_, ushort(8));                                              \
    v_ += simd_shuffle_xor(v_, ushort(4));                                              \
    v_ += simd_shuffle_xor(v_, ushort(2));                                              \
    v_ += simd_shuffle_xor(v_, ushort(1));                                              \
    if (sub16 == uint(J_)) my_val = v_;                                                 \
  } while (0)

for (uint p0 = p_lo; p0 < p_hi; p0 += P_CHUNK_MAX) {
  if (p0 > p_lo) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p_chunk = metal::min(P_CHUNK_MAX, p_hi - p0);

  if constexpr (sizeof(AT) == 2) {
    const uint r_load0 = tid >> 6;
    const uint v_load = tid & 63u;
    if (r_load0 < p_chunk) {
      ((threadgroup uint4*)x_tg)[r_load0 * 64u + v_load] =
          ((const device uint4*)(ACT_ROT_SORTED + size_t(p0 + r_load0) * 512u))[v_load];
    }
    if (p_chunk > 4u) {
      const uint r_load1 = r_load0 + 4u;
      if (r_load1 < p_chunk) {
        ((threadgroup uint4*)x_tg)[r_load1 * 64u + v_load] =
            ((const device uint4*)(ACT_ROT_SORTED + size_t(p0 + r_load1) * 512u))[v_load];
      }
    }
  } else {
    const uint r_load0 = tid >> 7;
    const uint v_load = tid & 127u;
    if (r_load0 < p_chunk) {
      ((threadgroup float4*)x_tg)[r_load0 * 128u + v_load] =
          ((const device float4*)(ACT_ROT_SORTED + size_t(p0 + r_load0) * 512u))[v_load];
    }
    if (p_chunk > 2u) {
      const uint r_load1 = r_load0 + 2u;
      if (r_load1 < p_chunk) {
        ((threadgroup float4*)x_tg)[r_load1 * 128u + v_load] =
            ((const device float4*)(ACT_ROT_SORTED + size_t(p0 + r_load1) * 512u))[v_load];
      }
    }
  }

  const uint id_sub = (sub16 < p_chunk) ? SORTED_PAIR[p0 + sub16] : 0u;
  const uint tok_sub = id_sub / uint(K_TOP);
  const float sc_sub = (sub16 < p_chunk) ? float(SCORES[id_sub]) : 0.0f;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row_n0 = n0 + int(sgid) * 8 + int(half_sg);
  const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(metal::min(row_n0, N - 1));
  uint4 pw_cur = *(const device uint4*)(W + row_idx0 * 256u + w_off);
  ulong m64_cur = (sub16 < 2u) ? ulong(MS[row_idx0 * 2u + size_t(sub16)]) : 0ul;
  float ws_cur = (sub16 < 2u) ? WS[row_idx0 * 2u + size_t(sub16)] : 0.0f;

  #pragma clang loop unroll(full)
  for (int r_pair = 0; r_pair < 4; ++r_pair) {
    const int row_n = row_n0 + r_pair * 2;
    const bool active_row = (row_n < N);

    uint4 pw_nxt = uint4(0u);
    ulong m64_nxt = 0ul;
    float ws_nxt = 0.0f;
    if (r_pair < 3) {
      const size_t row_idx_nxt = size_t(ex) * size_t(N) + size_t(metal::min(row_n + 2, N - 1));
      pw_nxt = *(const device uint4*)(W + row_idx_nxt * 256u + w_off);
      if (sub16 < 2u) {
        m64_nxt = ulong(MS[row_idx_nxt * 2u + size_t(sub16)]);
        ws_nxt = WS[row_idx_nxt * 2u + size_t(sub16)];
      }
    }

    const uint m_lo = simd_shuffle(uint(m64_cur & 0xFFFFFFFFul), ms_src_lane);
    const uint m_hi = simd_shuffle(uint(m64_cur >> 32), ms_src_lane);
    const float ws = simd_shuffle(ws_cur, ms_src_lane);
    const uint m_w = (chunk32 < 4u) ? m_lo : m_hi;
    const uint m0 = (m_w >> m_sh) & 0xFu;
    const uint m1 = (m_w >> (m_sh + 4u)) & 0xFu;

    uint4 wq0, wq1;
    H4_DECODE_U2_REG_LUT(pw_cur.xy, m0, lut_neg_lane, lut_pos_lane, wq0);
    H4_DECODE_U2_REG_LUT(pw_cur.zw, m1, lut_neg_lane, lut_pos_lane, wq1);

    float my_val = 0.0f;
    H4_M22_DOT_J(0);
    if (p_chunk > 1u) {
      H4_M22_DOT_J(1);
      if (p_chunk > 2u) {
        H4_M22_DOT_J(2);
        if (p_chunk > 3u) {
          H4_M22_DOT_J(3);
          if constexpr (P_CHUNK_MAX == 8u) {
            if (p_chunk > 4u) {
              H4_M22_DOT_J(4);
              if (p_chunk > 5u) {
                H4_M22_DOT_J(5);
                if (p_chunk > 6u) {
                  H4_M22_DOT_J(6);
                  if (p_chunk > 7u) {
                    H4_M22_DOT_J(7);
                  }
                }
              }
            }
          }
        }
      }
    }

    const bool live_out = (sub16 < p_chunk) && active_row && (tok_sub < uint(M_ROWS));
    const float fv = live_out ? (my_val * sc_sub) : 0.0f;
    const bool is_ovf = live_out && !(metal::abs(fv) < 32.0f);
    if (!simd_any(is_ovf)) {
      if (live_out) {
        const size_t y_idx = size_t(tok_sub) * size_t(N) + size_t(row_n);
        atomic_fetch_add_explicit(&Y_ACC[y_idx], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
      }
    } else if (live_out) {
      const size_t y_idx = size_t(tok_sub) * size_t(N) + size_t(row_n);
      if (metal::abs(fv) < 32.0f) {
        atomic_fetch_add_explicit(&Y_ACC[y_idx], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
      } else {
        const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
        const int hi = int(metal::trunc(fc * 0.03125f));
        const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
        atomic_fetch_add_explicit(&Y_ACC[y_idx], lo, memory_order_relaxed);
        atomic_fetch_add_explicit(&Y_HI[y_idx], hi, memory_order_relaxed);
        atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);
      }
    }

    pw_cur = pw_nxt;
    m64_cur = m64_nxt;
    ws_cur = ws_nxt;
  }
}
#undef H4_M22_DOT_J

#elif HINT4_MOE_MODE == 23

// Deterministic expert-grouped routing for small-M up to M=1024 (total_pairs <= 8192, E <= 256).
// Grid: (256, 1, 1), TG: (256, 1, 1). SMEM = 16,384 B exact (union of hist 3,200 B and bitmasks 16,384 B).
// Sorts active experts descending by token count (ties broken by ascending expert ID) and emits
// strictly ascending-pair SORTED_PAIR (and optional INV_PAIR) via 512-pair chunked bitmask scatter (zero scatter atomics).
#ifndef EMIT_INV
#define EMIT_INV 0
#endif
#ifndef EMIT_HOT
#define EMIT_HOT 0
#endif
static_assert(E >= 1 && E <= 256, "invalid small_m_2048 group args");
#if EMIT_HOT != 0
static_assert(T_HOT >= 1 && T_HOT <= 64, "invalid T_HOT");
#endif

const uint total_pairs = uint(INDS_shape[0]);
const uint max_u = metal::min(uint(E), total_pairs);
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup union {
  struct {
    atomic_uint cnt[256];      // 1,024 B
    uint sort_cnt[256];        // 1,024 B
    uint sort_ex[256];         // 1,024 B
    uint w_act[8];             //    32 B
    uint w_cnt[8];             //    32 B
    uint w_hot[8];             //    32 B
    uint w_htile[8];           //    32 B
  } hist;                      // 3,200 B
  atomic_uint masks[16][256];  // 16,384 B (512 pairs/chunk)
} smem __attribute__((aligned(16)));
static_assert(sizeof(smem) == 16384u, "HINT4_MOE_MODE 23 SMEM must be 16384 B");

atomic_store_explicit(&smem.hist.cnt[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint p = tid; p < total_pairs; p += 256u) {
  const uint ex = uint(INDS[p]);
  if (ex < uint(E)) {
    atomic_fetch_add_explicit(&smem.hist.cnt[ex], 1u, memory_order_relaxed);
  }
#if EMIT_INV != 0
  else {
    INV_PAIR[p] = 0u;
  }
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint c = (int(tid) < E) ? atomic_load_explicit(&smem.hist.cnt[tid], memory_order_relaxed) : 0u;
uint ex_id = tid;
smem.hist.sort_cnt[tid] = c;
smem.hist.sort_ex[tid] = ex_id;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint k_step = 2u; k_step <= 256u; k_step <<= 1) {
  for (uint j_step = k_step >> 1; j_step > 0u; j_step >>= 1) {
    const uint ixj = tid ^ j_step;
    if (ixj > tid) {
      const uint ca = smem.hist.sort_cnt[tid];
      const uint ea = smem.hist.sort_ex[tid];
      const uint cb = smem.hist.sort_cnt[ixj];
      const uint eb = smem.hist.sort_ex[ixj];
      const bool asc = ((tid & k_step) == 0u);
      const bool a_before_b = (ca > cb) || (ca == cb && ea < eb);
      const bool swap_it = asc ? !a_before_b : a_before_b;
      if (swap_it) {
        smem.hist.sort_cnt[tid] = cb;
        smem.hist.sort_ex[tid] = eb;
        smem.hist.sort_cnt[ixj] = ca;
        smem.hist.sort_ex[ixj] = ea;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
c = smem.hist.sort_cnt[tid];
ex_id = smem.hist.sort_ex[tid];

const uint is_a = (c > 0u) ? 1u : 0u;
const uint pu = simd_prefix_exclusive_sum(is_a);
const uint pp = simd_prefix_exclusive_sum(c);
#if EMIT_HOT != 0
const uint is_hot = (c >= uint(T_HOT)) ? 1u : 0u;
const uint n_htiles = (is_hot != 0u) ? ((c + 63u) >> 6) : 0u;
const uint ph = simd_prefix_exclusive_sum(is_hot);
const uint pht = simd_prefix_exclusive_sum(n_htiles);
#endif
if (lane == 31u) {
  smem.hist.w_act[sg] = pu + is_a;
  smem.hist.w_cnt[sg] = pp + c;
#if EMIT_HOT != 0
  smem.hist.w_hot[sg] = ph + is_hot;
  smem.hist.w_htile[sg] = pht + n_htiles;
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint u_off = 0u;
uint p_off = 0u;
#if EMIT_HOT != 0
uint h_off = 0u;
uint ht_off = 0u;
#endif
for (uint s_idx = 0u; s_idx < sg; ++s_idx) {
  u_off += smem.hist.w_act[s_idx];
  p_off += smem.hist.w_cnt[s_idx];
#if EMIT_HOT != 0
  h_off += smem.hist.w_hot[s_idx];
  ht_off += smem.hist.w_htile[s_idx];
#endif
}
const uint u_idx = u_off + pu;
const uint p_base = p_off + pp;
if (is_a != 0u && u_idx < max_u) {
  ACTIVE_EXP[u_idx] = ex_id;
  EXP_OFF[u_idx] = p_base;
}
#if EMIT_HOT != 0
const uint h_idx = h_off + ph;
const uint ht_base = ht_off + pht;
const uint max_ht = metal::max(1u, metal::min(uint(E), total_pairs / uint(T_HOT)) + (total_pairs >> 6));
if (is_hot != 0u) {
  for (uint t = 0u; t < n_htiles; ++t) {
    const uint dst_t = ht_base + t;
    if (dst_t < max_ht) {
      const uint p_t = p_base + t * 64u;
      const uint cnt_t = metal::min(64u, c - t * 64u);
      ((device uint4*)HOT_TILES)[dst_t] = uint4(ex_id, p_t, cnt_t, 0u);
    }
  }
}
#endif
if (tid == 255u) {
  const uint tot_u = u_idx + is_a;
  const uint tot_p = p_base + c;
  NUM_ACTIVE[0] = tot_u;
  EXP_OFF[metal::min(tot_u, max_u)] = tot_p;
#if EMIT_HOT != 0
  HOT_META[0] = h_idx + is_hot;
  HOT_META[1] = ht_base + n_htiles;
#endif
}
// Barrier before repurposing union smem from hist -> masks.
threadgroup_barrier(mem_flags::mem_threadgroup);

uint wp = p_base;
for (uint chunk_base = 0u; chunk_base < total_pairs; chunk_base += 512u) {
  if (chunk_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint chunk_len = metal::min(512u, total_pairs - chunk_base);
  const uint groups = (chunk_len + 31u) >> 5;
  for (uint j = 0u; j < groups; ++j) {
    atomic_store_explicit(&smem.masks[j][tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = tid; off < chunk_len; off += 256u) {
    const uint ex = uint(INDS[chunk_base + off]);
    if (ex < uint(E)) {
      atomic_fetch_or_explicit(&smem.masks[off >> 5][ex], 1u << (off & 31u), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (is_a != 0u) {
    for (uint j = 0u; j < groups; ++j) {
      uint m_bits = atomic_load_explicit(&smem.masks[j][ex_id], memory_order_relaxed);
      while (m_bits != 0u) {
        const uint bit = metal::ctz(m_bits);
        const uint p = chunk_base + ((j << 5) | bit);
#if EMIT_INV != 0
        INV_PAIR[p] = wp;
#endif
        SORTED_PAIR[wp++] = p;
        m_bits &= (m_bits - 1u);
      }
    }
  }
}

#elif HINT4_MOE_MODE == 24

// Wave 11/14A-1 Hot Stage-1: Weight-Stationary K-Outer / M-Inner BF16 NAX (W4A16, HINT4_LUT_G16_BF16).
// SMEM = 16,384 B exact (2 TGs/core = 8 SGs/core): s_tok aliased in prologue, zero ws_t SMEM.
// Accumulates 4x BK=64 slices via op_m + 3x op_a and folds WS once per FG=256 block (4x fewer scalar FMAs).
// When H4_HOT_PURE_OUT == 0: writes hot tiles [0, EXP_OFF[num_hot]) directly into Y_IN (allocated by Cold S1) + emits SYNC[0] = num_hot_tiles.
// When H4_HOT_PURE_OUT != 0: pure-hot (T_HOT == 1), writes all rows directly into MLX output Y_OUT (no Y_IN, no SYNC).
#ifndef H4_HOT_PURE_OUT
#define H4_HOT_PURE_OUT 0
#endif
using namespace mpp::tensor_ops;
constexpr int BM_STEP = 16;
constexpr int MAX_MSTEPS = 4;
constexpr int BN = 64;
constexpr int BK = 64;
constexpr int NSG = 4;
constexpr int NT = 128;
constexpr int CAP = (BM_STEP * BN) / NT;
constexpr int FG = 256;
constexpr int KG = K / FG;
constexpr int NSL = K / BK;
constexpr int OTP = BN + 4;
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "MODE 24 requires N_LUT=16, GROUP_SIZE=16");
static_assert(K >= FG && (K % FG) == 0, "MODE 24 requires K multiple of 256");
static_assert(N >= BN && (N % BN) == 0, "MODE 24 requires N multiple of 64");
static_assert(CAP == 8, "MODE 24 CAP must be 8");

const uint n_tile = threadgroup_position_in_grid.x;
const uint ht_idx = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint num_ht = HOT_META[1];
#if H4_HOT_PURE_OUT == 0
if (n_tile == 0u && ht_idx == 0u && tid == 0u) {
  SYNC[0] = num_ht;
}
#endif
if (ht_idx >= num_ht) return;

const uint tb = ht_idx * 4u;
const uint ex = HOT_TILES[tb];
const uint p0 = HOT_TILES[tb + 1u];
const int cnt = int(HOT_TILES[tb + 2u]);
const int n0 = int(n_tile) * BN;
if (cnt <= 0 || n0 >= N) return;
const int n_msteps = (cnt + BM_STEP - 1) / BM_STEP;

union HotS1Smem {
  struct {
    bfloat w_tg[BN * BK];   // 8,192 B
    bfloat x_tg[64 * BK];   // 8,192 B
  } comp;                   // 16,384 B
  uint s_tok[64];           //    256 B (prologue only)
  float ot[BM_STEP][OTP];   //  4,352 B (epilogue only)
};
threadgroup HotS1Smem smem __attribute__((aligned(16)));
static_assert(sizeof(smem) == 16384u, "HINT4_MOE_MODE 24 SMEM must be 16384 B");

if (tid < 64u) {
  const uint rc = metal::min(tid, uint(cnt - 1));
  smem.s_tok[tid] = SORTED_PAIR[p0 + rc] / uint(K_TOP);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint x_r0 = tid >> 3;         // 0..15
const uint x_c0 = (tid & 7u) * 8u;  // 0, 8, ..., 56
uint tok_r[MAX_MSTEPS];
#pragma clang loop unroll(full)
for (int ms = 0; ms < MAX_MSTEPS; ++ms) {
  tok_r[ms] = smem.s_tok[ms * BM_STEP + int(x_r0)];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint r_w = tid >> 1;          // 0..63
const uint h_w = tid & 1u;          // 0..1
const device uchar* w_row_ptr = W + (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(K / 2);
const size_t ms_row_base = (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(KG);
const size_t ws_tile_base = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(KG);
threadgroup uint4* wdst = (threadgroup uint4*)(smem.comp.w_tg + r_w * uint(BK) + h_w * 32u);

constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
using x_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BM_STEP>, tensor_inline>;
using w_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>;
w_tg_tensor sW(smem.comp.w_tg, extents<int, BK, BN>(), array<int, 2>({1, BK}));
auto cT0 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
auto cT1 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
auto cT2 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
auto cT3 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc[MAX_MSTEPS][CAP];

ulong m64_reg = 0ul;
for (int sl = 0; sl < NSL; ++sl) {
  const int g = sl >> 2;
  const uint hk = uint(sl & 3);
  if (hk == 0u) {
    m64_reg = ulong(MS[ms_row_base + size_t(g)]);
  }
  const uint4 pw = *(const device uint4*)(w_row_ptr + size_t(sl) * 32u + size_t(h_w) * 16u);
  const uint chunk32 = (hk << 1) | h_w;
  const uint m_byte = uint((m64_reg >> (chunk32 * 8u)) & 0xFFul);
  constant bfloat* r0 = HINT4_LUT_G16_BF16 + ((m_byte & 0xFu) << 4);
  constant bfloat* r1 = HINT4_LUT_G16_BF16 + ((m_byte >> 4) << 4);
  H4_DECODE8_BF16_U4(r0, pw.x, wdst[0]);
  H4_DECODE8_BF16_U4(r0, pw.y, wdst[1]);
  H4_DECODE8_BF16_U4(r1, pw.z, wdst[2]);
  H4_DECODE8_BF16_U4(r1, pw.w, wdst[3]);

  const size_t k_off = size_t(sl) * size_t(BK) + size_t(x_c0);
  #pragma clang loop unroll(full)
  for (int ms = 0; ms < MAX_MSTEPS; ++ms) {
    if (ms >= n_msteps) break;
    const size_t x_dst_off = size_t(ms * BM_STEP + int(x_r0)) * size_t(BK) + size_t(x_c0);
    *(threadgroup uint4*)(smem.comp.x_tg + x_dst_off) = *(const device uint4*)(X_ROT + size_t(tok_r[ms]) * size_t(K) + k_off);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  x_tg_tensor sX0(smem.comp.x_tg, extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  if (hk == 0u) {
    op_m.run(sX0, sW, cT0);
    if (n_msteps > 1) {
      x_tg_tensor sX1(smem.comp.x_tg + size_t(1 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
      op_m.run(sX1, sW, cT1);
    }
    if (n_msteps > 2) {
      x_tg_tensor sX2(smem.comp.x_tg + size_t(2 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
      op_m.run(sX2, sW, cT2);
    }
    if (n_msteps > 3) {
      x_tg_tensor sX3(smem.comp.x_tg + size_t(3 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
      op_m.run(sX3, sW, cT3);
    }
  } else {
    op_a.run(sX0, sW, cT0);
    if (n_msteps > 1) {
      x_tg_tensor sX1(smem.comp.x_tg + size_t(1 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
      op_a.run(sX1, sW, cT1);
    }
    if (n_msteps > 2) {
      x_tg_tensor sX2(smem.comp.x_tg + size_t(2 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
      op_a.run(sX2, sW, cT2);
    }
    if (n_msteps > 3) {
      x_tg_tensor sX3(smem.comp.x_tg + size_t(3 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
      op_a.run(sX3, sW, cT3);
    }
  }

  if (hk == 3u) {
    const size_t ws_g_off = ws_tile_base + size_t(g);
    if (g == 0) {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = cT0[i] * ws_v;
          if (n_msteps > 1) acc[1][i] = cT1[i] * ws_v;
          if (n_msteps > 2) acc[2][i] = cT2[i] * ws_v;
          if (n_msteps > 3) acc[3][i] = cT3[i] * ws_v;
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = cT0[i] * ws_v;
          if (n_msteps > 1) acc[1][i] = cT1[i] * ws_v;
          if (n_msteps > 2) acc[2][i] = cT2[i] * ws_v;
          if (n_msteps > 3) acc[3][i] = cT3[i] * ws_v;
        }
      }
    } else {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = metal::fma(cT0[i], ws_v, acc[0][i]);
          if (n_msteps > 1) acc[1][i] = metal::fma(cT1[i], ws_v, acc[1][i]);
          if (n_msteps > 2) acc[2][i] = metal::fma(cT2[i], ws_v, acc[2][i]);
          if (n_msteps > 3) acc[3][i] = metal::fma(cT3[i], ws_v, acc[3][i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = metal::fma(cT0[i], ws_v, acc[0][i]);
          if (n_msteps > 1) acc[1][i] = metal::fma(cT1[i], ws_v, acc[1][i]);
          if (n_msteps > 2) acc[2][i] = metal::fma(cT2[i], ws_v, acc[2][i]);
          if (n_msteps > 3) acc[3][i] = metal::fma(cT3[i], ws_v, acc[3][i]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#if H4_HOT_PURE_OUT != 0
device T* y_out = Y_OUT;
#else
device T* y_out = (device T*)Y_IN;
#endif
const int lr = int(x_r0);
const int c0 = int(x_c0);
#pragma clang loop unroll(full)
for (int ms = 0; ms < MAX_MSTEPS; ++ms) {
  if (ms >= n_msteps) break;
  if (ms > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hover) {
    TNX_FOR_HELD(cT0, i, r_c, n_c) {
      smem.ot[r_c][n_c] = TNX_NAN;
    }
  } else if (hfull) {
    #pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
      smem.ot[r_c][n_c] = acc[ms][i];
    }
  } else {
    #pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
      smem.ot[r_c][n_c] = acc[ms][i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row = ms * BM_STEP + lr;
  if (row < cnt) {
    const threadgroup float* src = &smem.ot[lr][c0];
    device T* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + c0);
    if constexpr (sizeof(T) == 2) {
      const vec<T, 4> v0 = vec<T, 4>(T(src[0]), T(src[1]), T(src[2]), T(src[3]));
      const vec<T, 4> v1 = vec<T, 4>(T(src[4]), T(src[5]), T(src[6]), T(src[7]));
      *(device uint4*)dst = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    } else {
      *(device float4*)dst = float4(src[0], src[1], src[2], src[3]);
      *(device float4*)(dst + 4) = float4(src[4], src[5], src[6], src[7]);
    }
  }
}

#elif HINT4_MOE_MODE == 25

// Wave 11/14A-1 Hot Stage-2: Weight-Stationary K-Outer / M-Inner BF16 NAX (W4A16, DIRECT_X zero-SMEM input + double-buffered w_tg[2]).
// SMEM = 16,384 B exact (2 TGs/core = 8 SGs/core): zero ws_t SMEM.
// Accumulates 4x BK=64 slices via op_m + 3x op_a and folds WS once per FG=256 block (4x fewer scalar FMAs).
// Reads contiguous ACT_ROT_SORTED[p0..p0+cnt-1, 512], multiplies SCORES in epilogue.
// When H4_HOT_PURE_OUT == 0: writes directly into Y_IN + emits SYNC[0].
// When H4_HOT_PURE_OUT != 0: pure-hot (T_HOT == 1), writes directly into MLX output Y_OUT (no Y_IN, no SYNC).
#ifndef H4_HOT_PURE_OUT
#define H4_HOT_PURE_OUT 0
#endif
using namespace mpp::tensor_ops;
constexpr int BM_STEP = 16;
constexpr int MAX_MSTEPS = 4;
constexpr int BN = 64;
constexpr int BK = 64;
constexpr int NSG = 4;
constexpr int NT = 128;
constexpr int CAP = (BM_STEP * BN) / NT;
constexpr int FG = 256;
constexpr int KG = K / FG;
constexpr int NSL = K / BK;
constexpr int OTP = BN + 4;
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "MODE 25 requires N_LUT=16, GROUP_SIZE=16");
static_assert(K == 512, "MODE 25 requires K == 512");
static_assert(N >= BN && (N % BN) == 0, "MODE 25 requires N multiple of 64");
static_assert(CAP == 8, "MODE 25 CAP must be 8");

const uint n_tile = threadgroup_position_in_grid.x;
const uint ht_idx = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint num_ht = HOT_META[1];
#if H4_HOT_PURE_OUT == 0
if (n_tile == 0u && ht_idx == 0u && tid == 0u) {
  SYNC[0] = num_ht;
}
#endif
if (ht_idx >= num_ht) return;

const uint tb = ht_idx * 4u;
const uint ex = HOT_TILES[tb];
const uint p0 = HOT_TILES[tb + 1u];
const int cnt = int(HOT_TILES[tb + 2u]);
const int n0 = int(n_tile) * BN;
if (cnt <= 0 || n0 >= N) return;
const int n_msteps = (cnt + BM_STEP - 1) / BM_STEP;

union HotS2Smem {
  bfloat w_tg[2][BN * BK]; // 16,384 B double-buffered W
  struct {
    float ot[BM_STEP][OTP]; // 4,352 B
    float s_sc[64];         //   256 B
  } epi;
};
threadgroup HotS2Smem smem __attribute__((aligned(16)));
static_assert(sizeof(smem) == 16384u, "HINT4_MOE_MODE 25 SMEM must be 16384 B");

const uint r_w = tid >> 1;
const uint h_w = tid & 1u;
const device uchar* w_row_ptr = W + (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(K / 2);
const size_t ms_row_base = (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(KG);
const size_t ws_tile_base = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(KG);
const ulong m64_0 = ulong(MS[ms_row_base]);
const ulong m64_1 = ulong(MS[ms_row_base + 1u]);

// Prologue unpack sl = 0 into smem.w_tg[0]
{
  const uint4 pw0 = *(const device uint4*)(w_row_ptr + size_t(h_w) * 16u);
  const uint m_byte0 = uint((m64_0 >> (h_w * 8u)) & 0xFFul);
  constant bfloat* r0 = HINT4_LUT_G16_BF16 + ((m_byte0 & 0xFu) << 4);
  constant bfloat* r1 = HINT4_LUT_G16_BF16 + ((m_byte0 >> 4) << 4);
  threadgroup uint4* wdst0 = (threadgroup uint4*)(smem.w_tg[0] + r_w * uint(BK) + h_w * 32u);
  H4_DECODE8_BF16_U4(r0, pw0.x, wdst0[0]);
  H4_DECODE8_BF16_U4(r0, pw0.y, wdst0[1]);
  H4_DECODE8_BF16_U4(r1, pw0.z, wdst0[2]);
  H4_DECODE8_BF16_U4(r1, pw0.w, wdst0[3]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tX(
    (device bfloat*)ACT_ROT_SORTED + size_t(p0) * size_t(K),
    dextents<int32_t, 2>(K, cnt),
    array<int32_t, 2>({1, K}));
using w_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>;
auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
auto cT2 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
auto cT3 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc[MAX_MSTEPS][CAP];

for (int sl = 0; sl < NSL; ++sl) {
  const int cur = sl & 1;
  const int nxt = cur ^ 1;
  const int g = sl >> 2;
  const int hk = sl & 3;

  uint4 pw_nxt = uint4(0u);
  if (sl + 1 < NSL) {
    pw_nxt = *(const device uint4*)(w_row_ptr + size_t(sl + 1) * 32u + size_t(h_w) * 16u);
  }

  w_tg_tensor sW_cur(smem.w_tg[cur], extents<int, BK, BN>(), array<int, 2>({1, BK}));
  auto sX0 = tX.slice(sl * BK, 0);
  if (hk == 0) {
    op_m.run(sX0, sW_cur, cT0);
    if (n_msteps > 1) {
      auto sX1 = tX.slice(sl * BK, 1 * BM_STEP);
      op_m.run(sX1, sW_cur, cT1);
    }
    if (n_msteps > 2) {
      auto sX2 = tX.slice(sl * BK, 2 * BM_STEP);
      op_m.run(sX2, sW_cur, cT2);
    }
    if (n_msteps > 3) {
      auto sX3 = tX.slice(sl * BK, 3 * BM_STEP);
      op_m.run(sX3, sW_cur, cT3);
    }
  } else {
    op_a.run(sX0, sW_cur, cT0);
    if (n_msteps > 1) {
      auto sX1 = tX.slice(sl * BK, 1 * BM_STEP);
      op_a.run(sX1, sW_cur, cT1);
    }
    if (n_msteps > 2) {
      auto sX2 = tX.slice(sl * BK, 2 * BM_STEP);
      op_a.run(sX2, sW_cur, cT2);
    }
    if (n_msteps > 3) {
      auto sX3 = tX.slice(sl * BK, 3 * BM_STEP);
      op_a.run(sX3, sW_cur, cT3);
    }
  }

  if (sl + 1 < NSL) {
    const int sl_n = sl + 1;
    const ulong m64_n = (sl_n < 4) ? m64_0 : m64_1;
    const uint chunk32_n = (uint(sl_n & 3) << 1) | h_w;
    const uint m_byte_n = uint((m64_n >> (chunk32_n * 8u)) & 0xFFul);
    constant bfloat* r0 = HINT4_LUT_G16_BF16 + ((m_byte_n & 0xFu) << 4);
    constant bfloat* r1 = HINT4_LUT_G16_BF16 + ((m_byte_n >> 4) << 4);
    threadgroup uint4* wdst_n = (threadgroup uint4*)(smem.w_tg[nxt] + r_w * uint(BK) + h_w * 32u);
    H4_DECODE8_BF16_U4(r0, pw_nxt.x, wdst_n[0]);
    H4_DECODE8_BF16_U4(r0, pw_nxt.y, wdst_n[1]);
    H4_DECODE8_BF16_U4(r1, pw_nxt.z, wdst_n[2]);
    H4_DECODE8_BF16_U4(r1, pw_nxt.w, wdst_n[3]);
  }

  if (hk == 3) {
    const size_t ws_g_off = ws_tile_base + size_t(g);
    if (g == 0) {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = cT0[i] * ws_v;
          if (n_msteps > 1) acc[1][i] = cT1[i] * ws_v;
          if (n_msteps > 2) acc[2][i] = cT2[i] * ws_v;
          if (n_msteps > 3) acc[3][i] = cT3[i] * ws_v;
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = cT0[i] * ws_v;
          if (n_msteps > 1) acc[1][i] = cT1[i] * ws_v;
          if (n_msteps > 2) acc[2][i] = cT2[i] * ws_v;
          if (n_msteps > 3) acc[3][i] = cT3[i] * ws_v;
        }
      }
    } else {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = metal::fma(cT0[i], ws_v, acc[0][i]);
          if (n_msteps > 1) acc[1][i] = metal::fma(cT1[i], ws_v, acc[1][i]);
          if (n_msteps > 2) acc[2][i] = metal::fma(cT2[i], ws_v, acc[2][i]);
          if (n_msteps > 3) acc[3][i] = metal::fma(cT3[i], ws_v, acc[3][i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          (void)r_c;
          const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
          acc[0][i] = metal::fma(cT0[i], ws_v, acc[0][i]);
          if (n_msteps > 1) acc[1][i] = metal::fma(cT1[i], ws_v, acc[1][i]);
          if (n_msteps > 2) acc[2][i] = metal::fma(cT2[i], ws_v, acc[2][i]);
          if (n_msteps > 3) acc[3][i] = metal::fma(cT3[i], ws_v, acc[3][i]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (APPLY_SCORE != 0 && int(tid) < cnt) {
  smem.epi.s_sc[tid] = float(SCORES[SORTED_PAIR[p0 + tid]]);
}

#if H4_HOT_PURE_OUT != 0
device T* y_out = Y_OUT;
#else
device T* y_out = (device T*)Y_IN;
#endif
const int lr = int(tid >> 3);
const int c0 = int((tid & 7u) * 8u);
#pragma clang loop unroll(full)
for (int ms = 0; ms < MAX_MSTEPS; ++ms) {
  if (ms >= n_msteps) break;
  if (ms > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hover) {
    TNX_FOR_HELD(cT0, i, r_c, n_c) {
      smem.epi.ot[r_c][n_c] = TNX_NAN;
    }
  } else if (hfull) {
    #pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
      smem.epi.ot[r_c][n_c] = acc[ms][i];
    }
  } else {
    #pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
      smem.epi.ot[r_c][n_c] = acc[ms][i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row = ms * BM_STEP + lr;
  if (row < cnt) {
    const float sc = (APPLY_SCORE != 0) ? smem.epi.s_sc[row] : 1.0f;
    const threadgroup float* src = &smem.epi.ot[lr][c0];
    device T* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + c0);
    if constexpr (sizeof(T) == 2) {
      const vec<T, 4> v0 = vec<T, 4>(T(src[0] * sc), T(src[1] * sc), T(src[2] * sc), T(src[3] * sc));
      const vec<T, 4> v1 = vec<T, 4>(T(src[4] * sc), T(src[5] * sc), T(src[6] * sc), T(src[7] * sc));
      *(device uint4*)dst = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    } else {
      *(device float4*)dst = float4(src[0] * sc, src[1] * sc, src[2] * sc, src[3] * sc);
      *(device float4*)(dst + 4) = float4(src[4] * sc, src[5] * sc, src[6] * sc, src[7] * sc);
    }
  }
}

#elif HINT4_MOE_MODE == 26

// Wave 12A Deterministic Bitmask Route + BM=32 Tile Emitter (total_pairs <= 2048, E <= 256).
// 1 TG of 256 threads (NSG=8). SMEM = 17.5 KB (masks[16][256] + counts[256] + w_tot[8] + w_act[8]).
// - Fast path (total_pairs <= 512): 3 threadgroup_barriers total!
// - Chunked path (512 < total_pairs <= 2048): 3 + 2 * ceil(total_pairs / 512) barriers (7 at 1024, 11 at 2048).
// Emits strictly ascending-pair SORTED_PAIR, exact inverse INV_PAIR, BM=32 TILES (ex, p0, cnt32, 0), TILE_META (num_active, num_tiles).
static_assert(E >= 1 && E <= 256, "MODE 26 requires 1 <= E <= 256");

const uint total_pairs = uint(INDS_shape[0]);
const uint max_tiles = metal::max(1u, metal::min(uint(E), total_pairs) + (total_pairs >> 5));
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup atomic_uint masks[16][256];
threadgroup atomic_uint counts[256];
threadgroup uint w_tot[8];
threadgroup uint w_act[8];

if (total_pairs <= 512u) {
  const uint groups = (total_pairs + 31u) >> 5;
  for (uint j = 0u; j < groups; ++j) {
    atomic_store_explicit(&masks[j][tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = tid; p < total_pairs; p += 256u) {
    const uint ex = uint(INDS[p]);
    if (ex < uint(E)) {
      atomic_fetch_or_explicit(&masks[p >> 5][ex], 1u << (p & 31u), memory_order_relaxed);
    } else {
      INV_PAIR[p] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint count = 0u;
  if (tid < uint(E)) {
    for (uint j = 0u; j < groups; ++j) {
      count += metal::popcount(atomic_load_explicit(&masks[j][tid], memory_order_relaxed));
    }
  }
  const uint nt = (count + 31u) >> 5;
  const uint is_a = (count > 0u) ? 1u : 0u;
  const uint pair_pack = count | (nt << 16);
  uint start_pack = simd_prefix_exclusive_sum(pair_pack);
  uint act_prefix = simd_prefix_exclusive_sum(is_a);
  if (lane == 31u) {
    w_tot[sg] = start_pack + pair_pack;
    w_act[sg] = act_prefix + is_a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s_idx = 0u; s_idx < sg; ++s_idx) {
    start_pack += w_tot[s_idx];
    act_prefix += w_act[s_idx];
  }
  const uint p_base = start_pack & 0xFFFFu;
  const uint t_base = start_pack >> 16;

  for (uint j = 0u; j < nt; ++j) {
    const uint dst_t = t_base + j;
    if (dst_t < max_tiles) {
      ((device uint4*)TILES)[dst_t] = uint4(tid, p_base + j * 32u, metal::min(32u, count - j * 32u), 0u);
    }
  }
  if (tid == 255u) {
    TILE_META[0] = act_prefix + is_a;
    TILE_META[1] = t_base + nt;
  }
  if (count > 0u) {
    uint wp = p_base;
    for (uint j = 0u; j < groups; ++j) {
      uint m_bits = atomic_load_explicit(&masks[j][tid], memory_order_relaxed);
      while (m_bits != 0u) {
        const uint bit = metal::ctz(m_bits);
        const uint p = (j << 5) | bit;
        SORTED_PAIR[wp] = p;
        INV_PAIR[p] = wp;
        ++wp;
        m_bits &= (m_bits - 1u);
      }
    }
  }
} else {
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = tid; p < total_pairs; p += 256u) {
    const uint ex = uint(INDS[p]);
    if (ex < uint(E)) {
      atomic_fetch_add_explicit(&counts[ex], 1u, memory_order_relaxed);
    } else {
      INV_PAIR[p] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = (tid < uint(E)) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
  const uint nt = (count + 31u) >> 5;
  const uint is_a = (count > 0u) ? 1u : 0u;
  const uint pair_pack = count | (nt << 16);
  uint start_pack = simd_prefix_exclusive_sum(pair_pack);
  uint act_prefix = simd_prefix_exclusive_sum(is_a);
  if (lane == 31u) {
    w_tot[sg] = start_pack + pair_pack;
    w_act[sg] = act_prefix + is_a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s_idx = 0u; s_idx < sg; ++s_idx) {
    start_pack += w_tot[s_idx];
    act_prefix += w_act[s_idx];
  }
  const uint p_base = start_pack & 0xFFFFu;
  const uint t_base = start_pack >> 16;

  for (uint j = 0u; j < nt; ++j) {
    const uint dst_t = t_base + j;
    if (dst_t < max_tiles) {
      ((device uint4*)TILES)[dst_t] = uint4(tid, p_base + j * 32u, metal::min(32u, count - j * 32u), 0u);
    }
  }
  if (tid == 255u) {
    TILE_META[0] = act_prefix + is_a;
    TILE_META[1] = t_base + nt;
  }

  uint wp = p_base;
  for (uint chunk_base = 0u; chunk_base < total_pairs; chunk_base += 512u) {
    const uint chunk_len = metal::min(512u, total_pairs - chunk_base);
    const uint groups = (chunk_len + 31u) >> 5;
    for (uint j = 0u; j < groups; ++j) {
      atomic_store_explicit(&masks[j][tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = tid; off < chunk_len; off += 256u) {
      const uint ex = uint(INDS[chunk_base + off]);
      if (ex < uint(E)) {
        atomic_fetch_or_explicit(&masks[off >> 5][ex], 1u << (off & 31u), memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (count > 0u) {
      for (uint j = 0u; j < groups; ++j) {
        uint m_bits = atomic_load_explicit(&masks[j][tid], memory_order_relaxed);
        while (m_bits != 0u) {
          const uint bit = metal::ctz(m_bits);
          const uint p = chunk_base + ((j << 5) | bit);
          SORTED_PAIR[wp] = p;
          INV_PAIR[p] = wp;
          ++wp;
          m_bits &= (m_bits - 1u);
        }
      }
    }
  }
}

#elif HINT4_MOE_MODE == 27

// Wave 12A Stage-1 Fused Gate + Up + SwiGLU BF16 NAX Kernel:
//   BM=32, BN=64 (32 gate + 32 up -> 32 SwiGLU outputs/TG), BK=64, NSG=2 (64 threads/TG).
//   SG0 computes Gate[n0..n0+15] + Up[n0..n0+15] -> SwiGLU[n0..n0+15] in registers.
//   SG1 computes Gate[n0+16..n0+31] + Up[n0+16..n0+31] -> SwiGLU[n0+16..n0+31] in registers.
//   SMEM = 16,384 B exact (double-buffered XOR-swizzled w_sg[2][2][32][8] uint4, bank-conflict-free).
//   ZERO threadgroup_barriers in the entire kernel (simdgroup_barrier ONLY), DIRECT_X zero-SMEM A, zero epilogue SMEM!
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "MODE 27 requires N_LUT=16, GROUP_SIZE=16");
static_assert(K >= 256 && (K % 256) == 0, "MODE 27 requires K multiple of 256");
static_assert(INTER >= 32 && (INTER % 32) == 0, "MODE 27 requires INTER multiple of 32");

const uint tile_idx = threadgroup_position_in_grid.y;
if (tile_idx >= TILE_META[1]) return;

const uint tb = tile_idx * 4u;
const uint ex = TILES[tb];
const uint p0 = TILES[tb + 1u];
const int cnt = int(TILES[tb + 2u]);
const int n0 = int(threadgroup_position_in_grid.x) * 32;
if (cnt <= 0 || n0 >= INTER) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
constexpr int KG = K / 256;
constexpr int NSL = K / 64;

threadgroup uint4 w_sg[2][2][32][8] __attribute__((aligned(16)));

// Lanes 0..15 own Gate cols (n0 + sgid*16 + 0..15), lanes 16..31 own Up cols (INTER + n0 + sgid*16 + 0..15).
const uint is_up = lane >> 4;
const uint w_n_row = is_up * uint(INTER) + uint(n0) + sgid * 16u + (lane & 15u);
const size_t full_row = size_t(ex) * size_t(2 * INTER) + size_t(w_n_row);
const device uchar* w_row_ptr = W + full_row * size_t(K / 2);
const size_t ms_row_base = full_row * size_t(KG);
const uint w_swz = lane & 7u;

// Prologue: load & decode sl = 0 into w_sg[sgid][0]
ulong m64_cur = ulong(MS[ms_row_base]);
float ws_cur = WS[ms_row_base];
{
  const device uint4* wp0 = (const device uint4*)w_row_ptr;
  const uint4 pw0 = wp0[0];
  const uint4 pw1 = wp0[1];
  H4_DECODE64_BF16_SWZ(pw0, pw1, m64_cur, 0u, w_sg[sgid][0][lane], w_swz);
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const short2 sc = h4_nax_coord(lane);
const uint b_swz = uint(sc.y);
const uint half8 = (uint(sc.x) >> 2) & 1u;
const uint x_col8 = uint(sc.x) >> 3;
const int m_frags = (cnt > 16) ? 2 : 1;

const int r00 = metal::min(int(sc.y), cnt - 1);
const int r01 = metal::min(8 + int(sc.y), cnt - 1);
const uint x_off00 = (SORTED_PAIR[p0 + uint(r00)] / uint(K_TOP)) * uint(K) + uint(sc.x);
const uint x_off01 = (SORTED_PAIR[p0 + uint(r01)] / uint(K_TOP)) * uint(K) + uint(sc.x);
const uint x_off10 = (m_frags > 1)
    ? ((SORTED_PAIR[p0 + uint(metal::min(16 + int(sc.y), cnt - 1))] / uint(K_TOP)) * uint(K) + uint(sc.x))
    : x_off00;
const uint x_off11 = (m_frags > 1)
    ? ((SORTED_PAIR[p0 + uint(metal::min(24 + int(sc.y), cnt - 1))] / uint(K_TOP)) * uint(K) + uint(sc.x))
    : x_off00;

float4 a0_g_lo = float4(0.0f), a0_g_hi = float4(0.0f), a0_u_lo = float4(0.0f), a0_u_hi = float4(0.0f);
float4 a1_g_lo = float4(0.0f), a1_g_hi = float4(0.0f), a1_u_lo = float4(0.0f), a1_u_hi = float4(0.0f);
float4 b0_g_lo = float4(0.0f), b0_g_hi = float4(0.0f), b0_u_lo = float4(0.0f), b0_u_hi = float4(0.0f);
float4 b1_g_lo = float4(0.0f), b1_g_hi = float4(0.0f), b1_u_lo = float4(0.0f), b1_u_hi = float4(0.0f);

for (int sl = 0; sl < NSL; ++sl) {
  const int cur = sl & 1;
  const int nxt = cur ^ 1;
  const int g = sl >> 2;
  const int hk = sl & 3;
  const bool has_nxt = (sl + 1 < NSL);

  // Prefetch next K-slice weights/scales ahead of MMAs to hide DRAM latency.
  uint4 pw0_nxt = uint4(0u);
  uint4 pw1_nxt = uint4(0u);
  ulong m64_nxt = m64_cur;
  float ws_nxt = ws_cur;
  if (has_nxt) {
    const device uint4* wp_n = (const device uint4*)(w_row_ptr + size_t(sl + 1) * 32u);
    pw0_nxt = wp_n[0];
    pw1_nxt = wp_n[1];
    if (hk == 3) {
      m64_nxt = ulong(MS[ms_row_base + size_t(g + 1)]);
      ws_nxt = WS[ms_row_base + size_t(g + 1)];
    }
  }

  if (hk == 0) {
    b0_g_lo = float4(0.0f); b0_g_hi = float4(0.0f); b0_u_lo = float4(0.0f); b0_u_hi = float4(0.0f);
    if (m_frags > 1) {
      b1_g_lo = float4(0.0f); b1_g_hi = float4(0.0f); b1_u_lo = float4(0.0f); b1_u_hi = float4(0.0f);
    }
  }

  const threadgroup uint2* wb2 = (const threadgroup uint2*)&w_sg[sgid][cur][0][0];
  #pragma clang loop unroll(full)
  for (int k_sub = 0; k_sub < 4; ++k_sub) {
    const uint slot = ((uint(k_sub) << 1) + x_col8) ^ b_swz;
    const uint b_off = slot * 2u + half8;
    const metal::vec<bfloat, 4> bn0_lo = as_type<metal::vec<bfloat, 4>>(wb2[uint(sc.y) * 16u + b_off]);
    const metal::vec<bfloat, 4> bn0_hi = as_type<metal::vec<bfloat, 4>>(wb2[uint(8 + sc.y) * 16u + b_off]);
    const metal::vec<bfloat, 4> bn1_lo = as_type<metal::vec<bfloat, 4>>(wb2[uint(16 + sc.y) * 16u + b_off]);
    const metal::vec<bfloat, 4> bn1_hi = as_type<metal::vec<bfloat, 4>>(wb2[uint(24 + sc.y) * 16u + b_off]);

    const uint k_abs = uint(sl * 64 + k_sub * 16);
    const metal::vec<bfloat, 4> a0_lo = *(const device metal::vec<bfloat, 4>*)(X_ROT + x_off00 + k_abs);
    const metal::vec<bfloat, 4> a0_hi = *(const device metal::vec<bfloat, 4>*)(X_ROT + x_off01 + k_abs);
    h4_nax_mma_16x32x16(b0_g_lo, b0_g_hi, b0_u_lo, b0_u_hi, a0_lo, a0_hi, bn0_lo, bn0_hi, bn1_lo, bn1_hi);
    if (m_frags > 1) {
      const metal::vec<bfloat, 4> a1_lo = *(const device metal::vec<bfloat, 4>*)(X_ROT + x_off10 + k_abs);
      const metal::vec<bfloat, 4> a1_hi = *(const device metal::vec<bfloat, 4>*)(X_ROT + x_off11 + k_abs);
      h4_nax_mma_16x32x16(b1_g_lo, b1_g_hi, b1_u_lo, b1_u_hi, a1_lo, a1_hi, bn0_lo, bn0_hi, bn1_lo, bn1_hi);
    }
  }

  if (hk == 3) {
    const float4 ws_g(
        simd_shuffle(ws_cur, ushort(sc.x + 0)),
        simd_shuffle(ws_cur, ushort(sc.x + 1)),
        simd_shuffle(ws_cur, ushort(sc.x + 2)),
        simd_shuffle(ws_cur, ushort(sc.x + 3)));
    const float4 ws_u(
        simd_shuffle(ws_cur, ushort(16 + sc.x + 0)),
        simd_shuffle(ws_cur, ushort(16 + sc.x + 1)),
        simd_shuffle(ws_cur, ushort(16 + sc.x + 2)),
        simd_shuffle(ws_cur, ushort(16 + sc.x + 3)));
    if (g == 0) {
      a0_g_lo = b0_g_lo * ws_g; a0_g_hi = b0_g_hi * ws_g;
      a0_u_lo = b0_u_lo * ws_u; a0_u_hi = b0_u_hi * ws_u;
      if (m_frags > 1) {
        a1_g_lo = b1_g_lo * ws_g; a1_g_hi = b1_g_hi * ws_g;
        a1_u_lo = b1_u_lo * ws_u; a1_u_hi = b1_u_hi * ws_u;
      }
    } else {
      a0_g_lo = metal::fma(b0_g_lo, ws_g, a0_g_lo); a0_g_hi = metal::fma(b0_g_hi, ws_g, a0_g_hi);
      a0_u_lo = metal::fma(b0_u_lo, ws_u, a0_u_lo); a0_u_hi = metal::fma(b0_u_hi, ws_u, a0_u_hi);
      if (m_frags > 1) {
        a1_g_lo = metal::fma(b1_g_lo, ws_g, a1_g_lo); a1_g_hi = metal::fma(b1_g_hi, ws_g, a1_g_hi);
        a1_u_lo = metal::fma(b1_u_lo, ws_u, a1_u_lo); a1_u_hi = metal::fma(b1_u_hi, ws_u, a1_u_hi);
      }
    }
    ws_cur = ws_nxt;
  }

  if (has_nxt) {
    H4_DECODE64_BF16_SWZ(pw0_nxt, pw1_nxt, m64_nxt, uint((sl + 1) & 3), w_sg[sgid][nxt][lane], w_swz);
    m64_cur = m64_nxt;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Register-only FP32 SwiGLU epilogue (exact silu(g) * u matching swigluRotHint8) -> Y_OUT [total_pairs, INTER].
const int out_col = n0 + int(sgid) * 16 + int(sc.x);
#define H4_M27_STORE_SWIGLU(row_local_, g4_, u4_)                                                    \
  do {                                                                                               \
    if ((row_local_) < cnt) {                                                                        \
      const float4 gv_ = (g4_);                                                                      \
      const float4 sw_ = (gv_ / (float4(1.0f) + metal::exp(-gv_))) * (u4_);                          \
      *(device metal::vec<T, 4>*)(Y_OUT + size_t(p0 + uint(row_local_)) * size_t(INTER) + size_t(out_col)) = \
          metal::vec<T, 4>(T(sw_.x), T(sw_.y), T(sw_.z), T(sw_.w));                                  \
    }                                                                                                \
  } while (0)

H4_M27_STORE_SWIGLU(int(sc.y), a0_g_lo, a0_u_lo);
H4_M27_STORE_SWIGLU(8 + int(sc.y), a0_g_hi, a0_u_hi);
if (m_frags > 1) {
  H4_M27_STORE_SWIGLU(16 + int(sc.y), a1_g_lo, a1_u_lo);
  H4_M27_STORE_SWIGLU(24 + int(sc.y), a1_g_hi, a1_u_hi);
}
#undef H4_M27_STORE_SWIGLU

#elif HINT4_MOE_MODE == 28

// Wave 12A Stage-2 Down BF16 NAX Kernel:
//   BM=32, BN=64 (SG0: n0..n0+31, SG1: n0+32..n0+63), BK=64, NSG=2 (64 threads/TG).
//   DIRECT_X over contiguous ACT_ROT_SORTED[p0..p0+cnt-1, K] (clamped rows -> zero OOB reads on cnt%16!=0).
//   SMEM = 16,384 B exact (double-buffered XOR-swizzled w_sg[2][2][32][8] uint4, bank-conflict-free).
//   ZERO threadgroup_barriers in the entire kernel (simdgroup_barrier ONLY), pure MLX Y_OUT [total_pairs, N].
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "MODE 28 requires N_LUT=16, GROUP_SIZE=16");
static_assert(K >= 256 && (K % 256) == 0, "MODE 28 requires K multiple of 256");
static_assert(N >= 64 && (N % 64) == 0, "MODE 28 requires N multiple of 64");

const uint tile_idx = threadgroup_position_in_grid.y;
if (tile_idx >= TILE_META[1]) return;

const uint tb = tile_idx * 4u;
const uint ex = TILES[tb];
const uint p0 = TILES[tb + 1u];
const int cnt = int(TILES[tb + 2u]);
const int n0 = int(threadgroup_position_in_grid.x) * 64;
if (cnt <= 0 || n0 >= N) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
constexpr int KG = K / 256;
constexpr int NSL = K / 64;

threadgroup uint4 w_sg[2][2][32][8] __attribute__((aligned(16)));

const uint w_n_row = uint(n0) + sgid * 32u + lane;
const size_t full_row = size_t(ex) * size_t(N) + size_t(w_n_row);
const device uchar* w_row_ptr = W + full_row * size_t(K / 2);
const size_t ms_row_base = full_row * size_t(KG);
const uint w_swz = lane & 7u;

// Prologue: load & decode sl = 0 into w_sg[sgid][0]
ulong m64_cur = ulong(MS[ms_row_base]);
float ws_cur = WS[ms_row_base];
{
  const device uint4* wp0 = (const device uint4*)w_row_ptr;
  const uint4 pw0 = wp0[0];
  const uint4 pw1 = wp0[1];
  H4_DECODE64_BF16_SWZ(pw0, pw1, m64_cur, 0u, w_sg[sgid][0][lane], w_swz);
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const short2 sc = h4_nax_coord(lane);
const uint b_swz = uint(sc.y);
const uint half8 = (uint(sc.x) >> 2) & 1u;
const uint x_col8 = uint(sc.x) >> 3;
const int m_frags = (cnt > 16) ? 2 : 1;

const device bfloat* x_base = ACT_ROT_SORTED + size_t(p0) * size_t(K);
const uint x_off00 = uint(metal::min(int(sc.y), cnt - 1)) * uint(K) + uint(sc.x);
const uint x_off01 = uint(metal::min(8 + int(sc.y), cnt - 1)) * uint(K) + uint(sc.x);
const uint x_off10 = uint(metal::min(16 + int(sc.y), cnt - 1)) * uint(K) + uint(sc.x);
const uint x_off11 = uint(metal::min(24 + int(sc.y), cnt - 1)) * uint(K) + uint(sc.x);

float4 a0_n0_lo = float4(0.0f), a0_n0_hi = float4(0.0f), a0_n1_lo = float4(0.0f), a0_n1_hi = float4(0.0f);
float4 a1_n0_lo = float4(0.0f), a1_n0_hi = float4(0.0f), a1_n1_lo = float4(0.0f), a1_n1_hi = float4(0.0f);
float4 b0_n0_lo = float4(0.0f), b0_n0_hi = float4(0.0f), b0_n1_lo = float4(0.0f), b0_n1_hi = float4(0.0f);
float4 b1_n0_lo = float4(0.0f), b1_n0_hi = float4(0.0f), b1_n1_lo = float4(0.0f), b1_n1_hi = float4(0.0f);

for (int sl = 0; sl < NSL; ++sl) {
  const int cur = sl & 1;
  const int nxt = cur ^ 1;
  const int g = sl >> 2;
  const int hk = sl & 3;
  const bool has_nxt = (sl + 1 < NSL);

  uint4 pw0_nxt = uint4(0u);
  uint4 pw1_nxt = uint4(0u);
  ulong m64_nxt = m64_cur;
  float ws_nxt = ws_cur;
  if (has_nxt) {
    const device uint4* wp_n = (const device uint4*)(w_row_ptr + size_t(sl + 1) * 32u);
    pw0_nxt = wp_n[0];
    pw1_nxt = wp_n[1];
    if (hk == 3) {
      m64_nxt = ulong(MS[ms_row_base + size_t(g + 1)]);
      ws_nxt = WS[ms_row_base + size_t(g + 1)];
    }
  }

  if (hk == 0) {
    b0_n0_lo = float4(0.0f); b0_n0_hi = float4(0.0f); b0_n1_lo = float4(0.0f); b0_n1_hi = float4(0.0f);
    if (m_frags > 1) {
      b1_n0_lo = float4(0.0f); b1_n0_hi = float4(0.0f); b1_n1_lo = float4(0.0f); b1_n1_hi = float4(0.0f);
    }
  }

  const threadgroup uint2* wb2 = (const threadgroup uint2*)&w_sg[sgid][cur][0][0];
  #pragma clang loop unroll(full)
  for (int k_sub = 0; k_sub < 4; ++k_sub) {
    const uint slot = ((uint(k_sub) << 1) + x_col8) ^ b_swz;
    const uint b_off = slot * 2u + half8;
    const metal::vec<bfloat, 4> bn0_lo = as_type<metal::vec<bfloat, 4>>(wb2[uint(sc.y) * 16u + b_off]);
    const metal::vec<bfloat, 4> bn0_hi = as_type<metal::vec<bfloat, 4>>(wb2[uint(8 + sc.y) * 16u + b_off]);
    const metal::vec<bfloat, 4> bn1_lo = as_type<metal::vec<bfloat, 4>>(wb2[uint(16 + sc.y) * 16u + b_off]);
    const metal::vec<bfloat, 4> bn1_hi = as_type<metal::vec<bfloat, 4>>(wb2[uint(24 + sc.y) * 16u + b_off]);

    const uint k_abs = uint(sl * 64 + k_sub * 16);
    const metal::vec<bfloat, 4> a0_lo = *(const device metal::vec<bfloat, 4>*)(x_base + x_off00 + k_abs);
    const metal::vec<bfloat, 4> a0_hi = *(const device metal::vec<bfloat, 4>*)(x_base + x_off01 + k_abs);
    h4_nax_mma_16x32x16(b0_n0_lo, b0_n0_hi, b0_n1_lo, b0_n1_hi, a0_lo, a0_hi, bn0_lo, bn0_hi, bn1_lo, bn1_hi);
    if (m_frags > 1) {
      const metal::vec<bfloat, 4> a1_lo = *(const device metal::vec<bfloat, 4>*)(x_base + x_off10 + k_abs);
      const metal::vec<bfloat, 4> a1_hi = *(const device metal::vec<bfloat, 4>*)(x_base + x_off11 + k_abs);
      h4_nax_mma_16x32x16(b1_n0_lo, b1_n0_hi, b1_n1_lo, b1_n1_hi, a1_lo, a1_hi, bn0_lo, bn0_hi, bn1_lo, bn1_hi);
    }
  }

  if (hk == 3) {
    const float4 ws_n0(
        simd_shuffle(ws_cur, ushort(sc.x + 0)),
        simd_shuffle(ws_cur, ushort(sc.x + 1)),
        simd_shuffle(ws_cur, ushort(sc.x + 2)),
        simd_shuffle(ws_cur, ushort(sc.x + 3)));
    const float4 ws_n1(
        simd_shuffle(ws_cur, ushort(16 + sc.x + 0)),
        simd_shuffle(ws_cur, ushort(16 + sc.x + 1)),
        simd_shuffle(ws_cur, ushort(16 + sc.x + 2)),
        simd_shuffle(ws_cur, ushort(16 + sc.x + 3)));
    if (g == 0) {
      a0_n0_lo = b0_n0_lo * ws_n0; a0_n0_hi = b0_n0_hi * ws_n0;
      a0_n1_lo = b0_n1_lo * ws_n1; a0_n1_hi = b0_n1_hi * ws_n1;
      if (m_frags > 1) {
        a1_n0_lo = b1_n0_lo * ws_n0; a1_n0_hi = b1_n0_hi * ws_n0;
        a1_n1_lo = b1_n1_lo * ws_n1; a1_n1_hi = b1_n1_hi * ws_n1;
      }
    } else {
      a0_n0_lo = metal::fma(b0_n0_lo, ws_n0, a0_n0_lo); a0_n0_hi = metal::fma(b0_n0_hi, ws_n0, a0_n0_hi);
      a0_n1_lo = metal::fma(b0_n1_lo, ws_n1, a0_n1_lo); a0_n1_hi = metal::fma(b0_n1_hi, ws_n1, a0_n1_hi);
      if (m_frags > 1) {
        a1_n0_lo = metal::fma(b1_n0_lo, ws_n0, a1_n0_lo); a1_n0_hi = metal::fma(b1_n0_hi, ws_n0, a1_n0_hi);
        a1_n1_lo = metal::fma(b1_n1_lo, ws_n1, a1_n1_lo); a1_n1_hi = metal::fma(b1_n1_hi, ws_n1, a1_n1_hi);
      }
    }
    ws_cur = ws_nxt;
  }

  if (has_nxt) {
    H4_DECODE64_BF16_SWZ(pw0_nxt, pw1_nxt, m64_nxt, uint((sl + 1) & 3), w_sg[sgid][nxt][lane], w_swz);
    m64_cur = m64_nxt;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Register-only FP32 SCORES epilogue -> pure MLX Y_OUT [total_pairs, N].
const int out_col0 = n0 + int(sgid) * 32 + int(sc.x);
const int out_col1 = out_col0 + 16;
#define H4_M28_STORE_S2(row_local_, d0_, d1_)                                                        \
  do {                                                                                               \
    if ((row_local_) < cnt) {                                                                        \
      const float sc_r_ = (APPLY_SCORE != 0) ? float(SCORES[SORTED_PAIR[p0 + uint(row_local_)]]) : 1.0f; \
      const float4 v0_ = (d0_) * sc_r_;                                                              \
      const float4 v1_ = (d1_) * sc_r_;                                                              \
      device T* dst_r_ = Y_OUT + size_t(p0 + uint(row_local_)) * size_t(N);                          \
      *(device metal::vec<T, 4>*)(dst_r_ + size_t(out_col0)) =                                       \
          metal::vec<T, 4>(T(v0_.x), T(v0_.y), T(v0_.z), T(v0_.w));                                  \
      *(device metal::vec<T, 4>*)(dst_r_ + size_t(out_col1)) =                                       \
          metal::vec<T, 4>(T(v1_.x), T(v1_.y), T(v1_.z), T(v1_.w));                                  \
    }                                                                                                \
  } while (0)

H4_M28_STORE_S2(int(sc.y), a0_n0_lo, a0_n1_lo);
H4_M28_STORE_S2(8 + int(sc.y), a0_n0_hi, a0_n1_hi);
if (m_frags > 1) {
  H4_M28_STORE_S2(16 + int(sc.y), a1_n0_lo, a1_n1_lo);
  H4_M28_STORE_S2(24 + int(sc.y), a1_n0_hi, a1_n1_hi);
}
#undef H4_M28_STORE_S2

#elif HINT4_MOE_MODE == 29

// Wave 14A-1 Direct Weight-Stationary Inline INT8 NAX Stage-1 + SwiGLU (L4G16-H256-B256F):
//   BM=64, BN=64, BK=64, NSG=8 (NT=256), FG=256, CAP=16.
//   SMEM = 16,384 B exact (2 TGs/core = 16 SGs/core):
//     xa[2][64*64]   =  8,192 B (rmap_s[128] = 512 B aliased over xa[1] during prologue only)
//     w_tg[2][64*64] =  8,192 B
//     TOTAL          = 16,384 B (static_assert verified)
//   Apple Silicon Law 4: constant-cache HINT4_LUT_G16[256] (ZERO simd_shuffle register-LUT).
//   Apple Silicon Law 5: 4x BK=64 INT8 NAX (op_m on hk==0, op_a on hk==1..3) + 1 WS*XS scale fold per FG=256.
//   Supports TILE_PAIR_T=1 or 2:
//     - Single-tile (!has_t1): double-buffered xa[2], Gate(w_tg[0])+Up(w_tg[1]), 64 acc regs, fused Gate+Up XS fold.
//     - Paired-tile (has_t1):  xa[0]=tile0, xa[1]=tile1, double-buffered w_tg[2] Pass-A Gate / Pass-B Up per FG=256,
//                              96 acc regs (no 128-reg spill), 2x weight reuse across hot-expert paired tiles.
//   100% deterministic (zero float atomics). Emits ACT_SW [total_pairs, INTER] bfloat.
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 29 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 64, BK = 64, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K / FG;
constexpr int NSL = K / BK;
constexpr int CAP = (BM * BN) / NT;
static_assert(K >= FG && (K % FG) == 0, "HINT4_MOE_MODE 29 requires K multiple of 256");
static_assert(INTER >= BN && (INTER % BN) == 0, "HINT4_MOE_MODE 29 requires INTER multiple of 64");
static_assert(FAST_SILU == 0 || FAST_SILU == 1, "HINT4_MOE_MODE 29 invalid FAST_SILU");
static_assert(TILE_PAIR_T == 1 || TILE_PAIR_T == 2, "HINT4_MOE_MODE 29 invalid TILE_PAIR_T");
static_assert(CAP == 16, "HINT4_MOE_MODE 29 CAP must be 16");

struct Smem29 {
  int8_t xa[2][BM * BK];   // 8,192 B (rmap_s[128] = 512 B aliased over xa[1] during prologue)
  int8_t w_tg[2][BN * BK]; // 8,192 B
};
static_assert(sizeof(Smem29) == 16384u, "HINT4_MOE_MODE 29 SMEM must be 16384 B");

threadgroup Smem29 smem __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint n_tiles = uint(INTER / BN);
const uint tile_0 = threadgroup_position_in_grid.x;
const uint nblk = threadgroup_position_in_grid.y;
if (tc == 0u || nblk >= n_tiles || tile_0 >= tc) return;

const uint4 td0 = ((const device uint4*)TILES)[tile_0];
const int row_s0 = int(td0.x);
const uint ex = td0.y;
const int tr0 = int(td0.z);
if (tr0 <= 0) return;
const int row_s1 = row_s0 + BM;
const int tr1 = (TILE_PAIR_T == 2) ? int(td0.w) : 0;
const bool has_t1 = (TILE_PAIR_T == 2) && (tr1 > 0);

const int col_base = int(nblk) * BN;
const size_t xs_rows = size_t(XS_shape[1]);

threadgroup uint* rmap_s = (threadgroup uint*)smem.xa[1];
const int r0_ld = int(tid >> 2);
const int k_ld = int((tid & 3u) << 4);
const uint r_w = tid >> 2;
const uint c_w = tid & 3u;

const size_t row_w_g = size_t(ex) * size_t(2 * INTER) + size_t(col_base + int(r_w));
const size_t row_w_u = row_w_g + size_t(INTER);
const device uint2* wsrc_g = (const device uint2*)(W_Q + row_w_g * size_t(K / 2)) + size_t(c_w);
const device uint2* wsrc_u = (const device uint2*)(W_Q + row_w_u * size_t(K / 2)) + size_t(c_w);
const device ulong* wm_g = ((const device ulong*)W_M) + row_w_g * size_t(KG);
const device ulong* wm_u = ((const device ulong*)W_M) + row_w_u * size_t(KG);
const size_t ws_g_base = size_t(ex) * size_t(2 * INTER) + size_t(col_base);
const size_t ws_u_base = ws_g_base + size_t(INTER);

threadgroup uint4* wdst0 = (threadgroup uint4*)(smem.w_tg[0] + size_t(r_w) * 64u + size_t(c_w) * 16u);
threadgroup uint4* wdst1 = (threadgroup uint4*)(smem.w_tg[1] + size_t(r_w) * 64u + size_t(c_w) * 16u);

using a_tensor = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
w_tensor sW0(smem.w_tg[0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
w_tensor sW1(smem.w_tg[1], extents<int, BK, BN>(), array<int, 2>({1, BK}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;

auto c_g0 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c_g0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc_g0[CAP];
float acc_u0[CAP];

#define H4_M29_DECODE_16(PW_, M4_, DST_U4_)                                    \
  do {                                                                         \
    constant int8_t* row_ = HINT4_LUT_G16 + ((M4_) << 4);                      \
    (DST_U4_) = uint4(                                                         \
        hint4_decode_lut_word(row_, (PW_).x),                                  \
        hint4_decode_lut_word(row_, (PW_).x >> 16),                            \
        hint4_decode_lut_word(row_, (PW_).y),                                  \
        hint4_decode_lut_word(row_, (PW_).y >> 16));                           \
  } while (0)

#define H4_M29_SILU(gv_)                                                                  \
  ((FAST_SILU != 0) ? ((gv_) / (1.0f + metal::fast::exp2(-(gv_) * 1.4426950408889634f)))  \
                    : ((gv_) / (1.0f + metal::exp(-(gv_)))))

#define H4_M29_STORE_TILE(ROW_S_, TR_, ACC_G_, ACC_U_)                                     \
  do {                                                                                     \
    if ((TR_) == BM) {                                                                     \
      auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, bfloat>(); \
      _Pragma("clang loop unroll(full)")                                                   \
      TNX_FOR_HELD_IN_V(hm, CAP, i_) {                                                     \
        const float gv_ = (ACC_G_)[i_];                                                    \
        dT[i_] = hover ? bfloat(TNX_NAN) : bfloat(H4_M29_SILU(gv_) * (ACC_U_)[i_]);        \
      }                                                                                    \
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tY(                       \
          ACT_SW + size_t(ROW_S_) * size_t(INTER) + size_t(col_base),                      \
          dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, INTER}));                    \
      dT.store(tY);                                                                        \
    } else {                                                                               \
      if (hfull) {                                                                         \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_ALL_IN(CAP, c_g0, i_, r_c_, n_c_) {                                        \
          if (r_c_ < (TR_)) {                                                              \
            const float gv_ = (ACC_G_)[i_];                                                \
            const float sv_ = hover ? TNX_NAN : (H4_M29_SILU(gv_) * (ACC_U_)[i_]);         \
            ACT_SW[size_t((ROW_S_) + r_c_) * size_t(INTER) + size_t(col_base + n_c_)] = bfloat(sv_); \
          }                                                                                \
        }                                                                                  \
      } else {                                                                             \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_HELD_IN(hm, CAP, c_g0, i_, r_c_, n_c_) {                                   \
          if (r_c_ < (TR_)) {                                                              \
            const float gv_ = (ACC_G_)[i_];                                                \
            const float sv_ = hover ? TNX_NAN : (H4_M29_SILU(gv_) * (ACC_U_)[i_]);         \
            ACT_SW[size_t((ROW_S_) + r_c_) * size_t(INTER) + size_t(col_base + n_c_)] = bfloat(sv_); \
          }                                                                                \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
  } while (0)

#define H4_M29_FOLD_PAIR_GU(G_, ROW_S_, TR_, C_G_, C_U_, ACC_G_, ACC_U_)                   \
  do {                                                                                     \
    if ((G_) == 0) {                                                                       \
      if (hfull) {                                                                         \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_ALL_IN(CAP, C_G_, i_, r_c_, n_c_) {                                        \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float wsg_ = WS[(ws_g_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          const float wsu_ = WS[(ws_u_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          (ACC_G_)[i_] = float((C_G_)[i_]) * (xs_v_ * wsg_);                               \
          (ACC_U_)[i_] = float((C_U_)[i_]) * (xs_v_ * wsu_);                               \
        }                                                                                  \
      } else {                                                                             \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_HELD_IN(hm, CAP, C_G_, i_, r_c_, n_c_) {                                   \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float wsg_ = WS[(ws_g_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          const float wsu_ = WS[(ws_u_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          (ACC_G_)[i_] = float((C_G_)[i_]) * (xs_v_ * wsg_);                               \
          (ACC_U_)[i_] = float((C_U_)[i_]) * (xs_v_ * wsu_);                               \
        }                                                                                  \
      }                                                                                    \
    } else {                                                                               \
      if (hfull) {                                                                         \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_ALL_IN(CAP, C_G_, i_, r_c_, n_c_) {                                        \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float wsg_ = WS[(ws_g_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          const float wsu_ = WS[(ws_u_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          (ACC_G_)[i_] = metal::fma(float((C_G_)[i_]), xs_v_ * wsg_, (ACC_G_)[i_]);        \
          (ACC_U_)[i_] = metal::fma(float((C_U_)[i_]), xs_v_ * wsu_, (ACC_U_)[i_]);        \
        }                                                                                  \
      } else {                                                                             \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_HELD_IN(hm, CAP, C_G_, i_, r_c_, n_c_) {                                   \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float wsg_ = WS[(ws_g_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          const float wsu_ = WS[(ws_u_base + size_t(n_c_)) * size_t(KG) + size_t(G_)];     \
          (ACC_G_)[i_] = metal::fma(float((C_G_)[i_]), xs_v_ * wsg_, (ACC_G_)[i_]);        \
          (ACC_U_)[i_] = metal::fma(float((C_U_)[i_]), xs_v_ * wsu_, (ACC_U_)[i_]);        \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
  } while (0)

#define H4_M29_FOLD_ONE(G_, ROW_S_, TR_, WS_BASE_, C_T_, ACC_)                             \
  do {                                                                                     \
    if ((G_) == 0) {                                                                       \
      if (hfull) {                                                                         \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                        \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float ws_v_ = WS[((WS_BASE_) + size_t(n_c_)) * size_t(KG) + size_t(G_)];   \
          (ACC_)[i_] = float((C_T_)[i_]) * (xs_v_ * ws_v_);                                \
        }                                                                                  \
      } else {                                                                             \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                   \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float ws_v_ = WS[((WS_BASE_) + size_t(n_c_)) * size_t(KG) + size_t(G_)];   \
          (ACC_)[i_] = float((C_T_)[i_]) * (xs_v_ * ws_v_);                                \
        }                                                                                  \
      }                                                                                    \
    } else {                                                                               \
      if (hfull) {                                                                         \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                        \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float ws_v_ = WS[((WS_BASE_) + size_t(n_c_)) * size_t(KG) + size_t(G_)];   \
          (ACC_)[i_] = metal::fma(float((C_T_)[i_]), xs_v_ * ws_v_, (ACC_)[i_]);           \
        }                                                                                  \
      } else {                                                                             \
        _Pragma("clang loop unroll(full)")                                                 \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                   \
          const size_t x_idx_ = (MAP != 0)                                                 \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])                \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                   \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                           \
          const float ws_v_ = WS[((WS_BASE_) + size_t(n_c_)) * size_t(KG) + size_t(G_)];   \
          (ACC_)[i_] = metal::fma(float((C_T_)[i_]), xs_v_ * ws_v_, (ACC_)[i_]);           \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
  } while (0)

if (!has_t1) {
  // Single-tile path (TG-uniform): double-buffered xa[2], Gate(w_tg[0]) + Up(w_tg[1]), 64 acc regs.
  auto c_u0 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
  size_t xq_row_off0;
  if constexpr (MAP != 0) {
    if (tid < 64u) {
      rmap_s[tid] = RMAP[size_t(row_s0) + size_t(min(int(tid), tr0 - 1))];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    xq_row_off0 = size_t(row_s0 + min(r0_ld, tr0 - 1)) * size_t(K) + size_t(k_ld);
  }

  *(threadgroup uint4*)(smem.xa[0] + size_t(r0_ld) * 64u + size_t(k_ld)) =
      *(const device uint4*)(XQ + xq_row_off0);
  ulong m64_g = wm_g[0];
  ulong m64_u = wm_u[0];
  {
    const uint2 pw0 = wsrc_g[0];
    const uint m4 = uint((m64_g >> (4u * c_w)) & 0xFul);
    uint4 wr0;
    H4_M29_DECODE_16(pw0, m4, wr0);
    *wdst0 = wr0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int sl = 0; sl < NSL; ++sl) {
    const int cur = sl & 1;
    const int nxt = cur ^ 1;
    const int g = sl >> 2;
    const int hk = sl & 3;
    if (hk == 0 && sl > 0) m64_u = wm_u[size_t(g)];
    const uint2 pw_u = wsrc_u[size_t(sl) * 4u];
    uint4 x_pref = uint4(0);
    if (sl + 1 < NSL) {
      x_pref = *(const device uint4*)(XQ + xq_row_off0 + size_t(sl + 1) * 64u);
    }

    a_tensor sXa_cur(smem.xa[cur], extents<int, BK, BM>(), array<int, 2>({1, BK}));
    if (hk == 0) {
      op_m.run(sXa_cur, sW0, c_g0);
    } else {
      op_a.run(sXa_cur, sW0, c_g0);
    }

    {
      const uint st16 = (uint(hk) << 2) | c_w;
      const uint m4_u = uint((m64_u >> (4u * st16)) & 0xFul);
      uint4 wr_u;
      H4_M29_DECODE_16(pw_u, m4_u, wr_u);
      *wdst1 = wr_u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 pw_g = uint2(0);
    int ng = 0, nhk = 0;
    if (sl + 1 < NSL) {
      *(threadgroup uint4*)(smem.xa[nxt] + size_t(r0_ld) * 64u + size_t(k_ld)) = x_pref;
      ng = (sl + 1) >> 2;
      nhk = (sl + 1) & 3;
      if (nhk == 0) m64_g = wm_g[size_t(ng)];
      pw_g = wsrc_g[size_t(sl + 1) * 4u];
    }

    if (hk == 0) {
      op_m.run(sXa_cur, sW1, c_u0);
    } else {
      op_a.run(sXa_cur, sW1, c_u0);
    }

    if (hk == 3) {
      H4_M29_FOLD_PAIR_GU(g, row_s0, tr0, c_g0, c_u0, acc_g0, acc_u0);
    }

    if (sl + 1 < NSL) {
      const uint st16 = (uint(nhk) << 2) | c_w;
      const uint m4_g = uint((m64_g >> (4u * st16)) & 0xFul);
      uint4 wr_g;
      H4_M29_DECODE_16(pw_g, m4_g, wr_g);
      *wdst0 = wr_g;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  H4_M29_STORE_TILE(row_s0, tr0, acc_g0, acc_u0);
} else if constexpr (TILE_PAIR_T == 2) {
  // Paired-tile path (TG-uniform, hot experts cnt > 64):
  //   xa[0]=tile0, xa[1]=tile1; double-buffered w_tg[2]; Pass-A Gate (hk=0..3), Pass-B Up (hk=0..3) per FG=256.
  //   Reuses c_g0 + c1 across Gate & Up (96 acc regs total -> avoids 128-reg spill), 2x weight reuse!
  auto c1 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
  float acc_g1[CAP];
  float acc_u1[CAP];

  size_t xq_row_off0;
  size_t xq_row_off1;
  if constexpr (MAP != 0) {
    if (tid < 64u) {
      rmap_s[tid] = RMAP[size_t(row_s0) + size_t(min(int(tid), tr0 - 1))];
    } else if (tid < 128u) {
      rmap_s[tid] = RMAP[size_t(row_s1) + size_t(min(int(tid - 64u), tr1 - 1))];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
    xq_row_off1 = size_t(rmap_s[64 + r0_ld]) * size_t(K) + size_t(k_ld);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    xq_row_off0 = size_t(row_s0 + min(r0_ld, tr0 - 1)) * size_t(K) + size_t(k_ld);
    xq_row_off1 = size_t(row_s1 + min(r0_ld, tr1 - 1)) * size_t(K) + size_t(k_ld);
  }

  *(threadgroup uint4*)(smem.xa[0] + size_t(r0_ld) * 64u + size_t(k_ld)) =
      *(const device uint4*)(XQ + xq_row_off0);
  *(threadgroup uint4*)(smem.xa[1] + size_t(r0_ld) * 64u + size_t(k_ld)) =
      *(const device uint4*)(XQ + xq_row_off1);
  ulong m64_g = wm_g[0];
  ulong m64_u = wm_u[0];
  {
    const uint2 pw0 = wsrc_g[0];
    const uint m4 = uint((m64_g >> (4u * c_w)) & 0xFul);
    uint4 wr0;
    H4_M29_DECODE_16(pw0, m4, wr0);
    *wdst0 = wr0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  a_tensor sXa0(smem.xa[0], extents<int, BK, BM>(), array<int, 2>({1, BK}));
  a_tensor sXa1(smem.xa[1], extents<int, BK, BM>(), array<int, 2>({1, BK}));

  constexpr int TOT_STEPS = KG * 8;
  for (int g = 0; g < KG; ++g) {
    #pragma clang loop unroll(full)
    for (int pass = 0; pass < 2; ++pass) {
      #pragma clang loop unroll(full)
      for (int hk = 0; hk < 4; ++hk) {
        const int step_idx = g * 8 + pass * 4 + hk;
        const int cur = step_idx & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (step_idx + 1 < TOT_STEPS);

        uint4 x_pref0 = uint4(0);
        uint4 x_pref1 = uint4(0);
        uint2 pw_n = uint2(0);
        int pass_n = 0, hk_n = 0;
        if (has_nxt) {
          const int nxt_step = step_idx + 1;
          const int g_n = nxt_step >> 3;
          pass_n = (nxt_step >> 2) & 1;
          hk_n = nxt_step & 3;
          const int sl_n = (g_n << 2) | hk_n;
          x_pref0 = *(const device uint4*)(XQ + xq_row_off0 + size_t(sl_n) * 64u);
          x_pref1 = *(const device uint4*)(XQ + xq_row_off1 + size_t(sl_n) * 64u);
          pw_n = (pass_n == 0) ? wsrc_g[size_t(sl_n) * 4u] : wsrc_u[size_t(sl_n) * 4u];
          if (pass_n == 0 && hk_n == 0) m64_g = wm_g[size_t(g_n)];
          if (pass_n == 1 && hk_n == 0 && g_n > 0) m64_u = wm_u[size_t(g_n)];
        }

        w_tensor sW_cur(smem.w_tg[cur], extents<int, BK, BN>(), array<int, 2>({1, BK}));
        if (hk == 0) {
          op_m.run(sXa0, sW_cur, c_g0);
          op_m.run(sXa1, sW_cur, c1);
        } else {
          op_a.run(sXa0, sW_cur, c_g0);
          op_a.run(sXa1, sW_cur, c1);
        }

        if (has_nxt) {
          const ulong m64_n = (pass_n == 0) ? m64_g : m64_u;
          const uint st16_n = (uint(hk_n) << 2) | c_w;
          const uint m4_n = uint((m64_n >> (4u * st16_n)) & 0xFul);
          uint4 wr_n;
          H4_M29_DECODE_16(pw_n, m4_n, wr_n);
          *(threadgroup uint4*)(smem.w_tg[nxt] + size_t(r_w) * 64u + size_t(c_w) * 16u) = wr_n;
        }

        if (hk == 3) {
          if (pass == 0) {
            H4_M29_FOLD_ONE(g, row_s0, tr0, ws_g_base, c_g0, acc_g0);
            H4_M29_FOLD_ONE(g, row_s1, tr1, ws_g_base, c1, acc_g1);
          } else {
            H4_M29_FOLD_ONE(g, row_s0, tr0, ws_u_base, c_g0, acc_u0);
            H4_M29_FOLD_ONE(g, row_s1, tr1, ws_u_base, c1, acc_u1);
          }
        }

        if (has_nxt) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          *(threadgroup uint4*)(smem.xa[0] + size_t(r0_ld) * 64u + size_t(k_ld)) = x_pref0;
          *(threadgroup uint4*)(smem.xa[1] + size_t(r0_ld) * 64u + size_t(k_ld)) = x_pref1;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
  H4_M29_STORE_TILE(row_s0, tr0, acc_g0, acc_u0);
  H4_M29_STORE_TILE(row_s1, tr1, acc_g1, acc_u1);
}

#undef H4_M29_FOLD_ONE
#undef H4_M29_FOLD_PAIR_GU
#undef H4_M29_STORE_TILE
#undef H4_M29_SILU
#undef H4_M29_DECODE_16

#elif HINT4_MOE_MODE == 30

// Wave 14A-1 Direct Weight-Stationary Inline INT8 NAX Stage-2 + Unbounded DET_I32=2 Scatter (L4G16-H256-B256F):
//   BM=64, BN=BN_T (64 or 128), BK=64, NSG=8 (NT=256), FG=256, DIRECT device tensor tX0/tX1 (0 B act SMEM).
//   SMEM exact:
//     - BN_T == 64:  w_tg[2][64*64]  =  8,192 B (epi: ot[24][65]=6,240 + tok_t[128]=512 + wt_t[128]=512 = 7,264 B <= 8,192 B) -> up to 4 TGs/core, 64 acc regs at TILE_PAIR=2!
//     - BN_T == 128: w_tg[2][128*64] = 16,384 B (epi: ot[24][129]=12,384 + tok_t[128]=512 + wt_t[128]=512 = 13,408 B <= 16,384 B) -> 2 TGs/core.
//   Apple Silicon Law 4: constant-cache HINT4_LUT_G16[256] (ZERO simd_shuffle register-LUT).
//   Apple Silicon Law 5: 4x BK=64 INT8 NAX (op_m on hk==0, op_a on hk==1..3) + 1 WS*XS scale fold per FG=256.
//   Zero float atomics: unbounded Q31.22 DET_I32=2 (Y, Y_HI, Y_OVF, Y_ROW_OVF) -> zero y2_sorted roundtrip, 100% bit-exact!
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 30 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(BN_T == 64 || BN_T == 128, "HINT4_MOE_MODE 30 requires BN_T == 64 or 128");
static_assert(TILE_PAIR_T == 1 || TILE_PAIR_T == 2, "HINT4_MOE_MODE 30 requires TILE_PAIR_T == 1 or 2");
using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = BN_T, BK = 64, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K_IN / FG;
constexpr int NSL = K_IN / BK;
constexpr int CAP = (BM * BN) / NT;
constexpr int OT_ROWS = 24;
constexpr int OTP = BN + 1;
static_assert(K_IN >= FG && (K_IN % FG) == 0, "HINT4_MOE_MODE 30 requires K_IN % 256 == 0");
static_assert(N_OUT >= BN && (N_OUT % BN) == 0, "HINT4_MOE_MODE 30 requires N_OUT % BN_T == 0");

threadgroup union {
  int8_t w_tg[2][BN * BK];   // BN=64: 8,192 B | BN=128: 16,384 B
  struct {
    float ot[OT_ROWS][OTP];  // BN=64: 6,240 B | BN=128: 12,384 B
    int tok_t[2 * BM];       // 512 B
    float wt_t[2 * BM];      // 512 B
  } epi;
} smem __attribute__((aligned(16)));
static_assert(sizeof(smem) == ((BN == 64) ? 8192u : 16384u), "HINT4_MOE_MODE 30 SMEM size check");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint pair_idx = threadgroup_position_in_grid.x;
if (pair_idx >= TCOUNT[0]) return;

const uint4 td = ((const device uint4*)TILES)[pair_idx];
const int row_s0 = int(td.x);
const uint ex = td.y;
const int tr0 = int(td.z);
const int tr1 = (TILE_PAIR_T == 2) ? int(td.w) : 0;
const int n0 = int(threadgroup_position_in_grid.y) * BN;
if (n0 >= N_OUT || tr0 <= 0) return;

const bool has_t1 = (TILE_PAIR_T == 2) && (tr1 > 0);
const int row_s1 = row_s0 + BM;
const size_t xs_rows = size_t(ACT_S_shape[1]);
const int m_rows = int(ORDER_shape[0]) / TOPK;

const uint r_w = (BN == 64) ? (tid >> 2) : (tid >> 1);
const uint c_w = (BN == 64) ? (tid & 3u) : (tid & 1u);
const device uchar* wsrc = W_DN_Q + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w))) * size_t(K_IN / 2)
                         + size_t(c_w) * size_t((BN == 64) ? 8u : 16u);
const size_t ms_row_off = (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w))) * size_t(KG);
const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(KG);

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX0(
    (device int8_t*)ACT_Q + size_t(row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, tr0),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX1(
    (device int8_t*)ACT_Q + size_t(has_t1 ? row_s1 : row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, has_t1 ? tr1 : 1),
    array<int32_t, 2>({1, K_IN}));

using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;

bool hover = false;
auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX0.template slice<BK, BM>(0, 0)), w_tensor, int>();
auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX1.template slice<BK, BM>(0, 0)), w_tensor, int>();
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc0[CAP];
float acc1[CAP];

// Prologue: decode sl = 0 into smem.w_tg[0] via constant-cache HINT4_LUT_G16 (Law 4)
ulong m64_cur = ((const device ulong*)W_DN_M)[ms_row_off];
if constexpr (BN == 64) {
  const uint2 pw0 = *(const device uint2*)(wsrc);
  const uint m4 = uint((m64_cur >> (c_w * 4u)) & 0xFul);
  constant int8_t* row0 = HINT4_LUT_G16 + (m4 << 4);
  *(threadgroup uint4*)(&smem.w_tg[0][r_w * 64u + c_w * 16u]) = uint4(
      hint4_decode_lut_word(row0, pw0.x),
      hint4_decode_lut_word(row0, pw0.x >> 16),
      hint4_decode_lut_word(row0, pw0.y),
      hint4_decode_lut_word(row0, pw0.y >> 16));
} else {
  const uint4 pw0 = *(const device uint4*)(wsrc);
  uint4 wr0, wr1;
  decode_hint4_g16_32_from_u64(pw0, m64_cur, c_w, wr0, wr1);
  threadgroup uint4* wdst0 = (threadgroup uint4*)(&smem.w_tg[0][r_w * 64u + c_w * 32u]);
  wdst0[0] = wr0;
  wdst0[1] = wr1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int sl = 0; sl < NSL; ++sl) {
  const int cur = sl & 1;
  const int nxt = cur ^ 1;
  const int g = sl >> 2;
  const int hk = sl & 3;
  const bool has_nxt = (sl + 1 < NSL);

  // Prefetch next slice weights & mscales ahead of MMA to overlap DRAM latency with NAX compute.
  uint2 pw_nxt2 = uint2(0u);
  uint4 pw_nxt4 = uint4(0u);
  ulong m64_nxt = m64_cur;
  if (has_nxt) {
    if constexpr (BN == 64) {
      pw_nxt2 = *(const device uint2*)(wsrc + size_t(sl + 1) * 32u);
    } else {
      pw_nxt4 = *(const device uint4*)(wsrc + size_t(sl + 1) * 32u);
    }
    if (hk == 3) {
      m64_nxt = ((const device ulong*)W_DN_M)[ms_row_off + size_t(g + 1)];
    }
  }

  w_tensor sW_cur(&smem.w_tg[cur][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
  auto sa0 = tX0.template slice<BK, BM>(sl * BK, 0);
  if (hk == 0) {
    op_m.run(sa0, sW_cur, cT0);
    if constexpr (TILE_PAIR_T == 2) {
      if (has_t1) {
        auto sa1 = tX1.template slice<BK, BM>(sl * BK, 0);
        op_m.run(sa1, sW_cur, cT1);
      }
    }
  } else {
    op_a.run(sa0, sW_cur, cT0);
    if constexpr (TILE_PAIR_T == 2) {
      if (has_t1) {
        auto sa1 = tX1.template slice<BK, BM>(sl * BK, 0);
        op_a.run(sa1, sW_cur, cT1);
      }
    }
  }

  if (has_nxt) {
    const int nxt_hk = (sl + 1) & 3;
    if constexpr (BN == 64) {
      const uint st16 = (uint(nxt_hk) << 2) | c_w;
      const uint m4 = uint((m64_nxt >> (st16 * 4u)) & 0xFul);
      constant int8_t* rown = HINT4_LUT_G16 + (m4 << 4);
      *(threadgroup uint4*)(&smem.w_tg[nxt][r_w * 64u + c_w * 16u]) = uint4(
          hint4_decode_lut_word(rown, pw_nxt2.x),
          hint4_decode_lut_word(rown, pw_nxt2.x >> 16),
          hint4_decode_lut_word(rown, pw_nxt2.y),
          hint4_decode_lut_word(rown, pw_nxt2.y >> 16));
    } else {
      const uint chunk32 = (uint(nxt_hk) << 1) | c_w;
      uint4 wr0, wr1;
      decode_hint4_g16_32_from_u64(pw_nxt4, m64_nxt, chunk32, wr0, wr1);
      threadgroup uint4* wdst = (threadgroup uint4*)(&smem.w_tg[nxt][r_w * 64u + c_w * 32u]);
      wdst[0] = wr0;
      wdst[1] = wr1;
    }
    m64_cur = m64_nxt;
  }

  if (hk == 3) {
    const size_t xs0_g_off = size_t(g) * xs_rows + size_t(row_s0);
    const size_t xs1_g_off = size_t(g) * xs_rows + size_t(row_s1);
    const size_t ws_g_off = ws_base + size_t(g);
    if (g == 0) {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r);
        }
      }
      if constexpr (TILE_PAIR_T == 2) {
        if (has_t1) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT1, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc1[i] = float(cT1[i]) * (ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT1, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc1[i] = float(cT1[i]) * (ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r);
            }
          }
        }
      }
    } else {
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r, acc0[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
          acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r, acc0[i]);
        }
      }
      if constexpr (TILE_PAIR_T == 2) {
        if (has_t1) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT1, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc1[i] = metal::fma(float(cT1[i]), ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r, acc1[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT1, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc1[i] = metal::fma(float(cT1[i]), ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r, acc1[i]);
            }
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Epilogue: load token indices & routing scores into non-overlapping smem.epi.{tok_t, wt_t},
// then stage OT_ROWS=24 rows at a time through smem.epi.ot and scatter via unbounded DET_I32=2.
if (int(tid) < tr0) {
  const int orig_pair0 = int(ORDER[row_s0 + int(tid)]);
  smem.epi.tok_t[tid] = orig_pair0 / TOPK;
  smem.epi.wt_t[tid] = float(SCORES[orig_pair0]);
}
if constexpr (TILE_PAIR_T == 2) {
  if (has_t1 && int(tid) < tr1) {
    const int orig_pair1 = int(ORDER[row_s1 + int(tid)]);
    smem.epi.tok_t[BM + tid] = orig_pair1 / TOPK;
    smem.epi.wt_t[BM + tid] = float(SCORES[orig_pair1]);
  }
}

constexpr int ROWS_PER_SG = OT_ROWS / NSG;
constexpr int NCH = BN / 32;
const int n_sub = (TILE_PAIR_T == 2 && has_t1) ? 2 : 1;
for (int p = 0; p < n_sub; ++p) {
  const int p_rows = (p == 0) ? tr0 : tr1;
  const int meta_off = (p == 0) ? 0 : BM;
  for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
    if (OT_ROWS * h >= p_rows) break;
    if (p > 0 || h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) smem.epi.ot[r][n_c] = (TILE_PAIR_T == 2 && p != 0) ? acc1[i] : acc0[i];
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) smem.epi.ot[r][n_c] = (TILE_PAIR_T == 2 && p != 0) ? acc1[i] : acc0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_base = int(sgid) * ROWS_PER_SG;
    #pragma clang loop unroll(full)
    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
      const int lr = row_base + r_sub;
      const int row = OT_ROWS * h + lr;
      if (row >= p_rows) break;
      const int tok = smem.epi.tok_t[meta_off + row];
      const float w_row = smem.epi.wt_t[meta_off + row];
      if (tok >= 0 && tok < m_rows) {
        const size_t y_base = size_t(tok) * size_t(N_OUT) + size_t(n0);
        const threadgroup float* ot_row = &smem.epi.ot[lr][int(lane)];
        device atomic_int* y_ptr = &Y[y_base + size_t(lane)];
        float vals[NCH];
        bool any_ovf = false;
        #pragma clang loop unroll(full)
        for (int c = 0; c < NCH; ++c) {
          vals[c] = ot_row[c * 32] * w_row;
          if (!hover && !(metal::abs(vals[c]) < 32.0f)) any_ovf = true;
        }
        if (!simd_any(any_ovf)) {
          if (!hover) {
            #pragma clang loop unroll(full)
            for (int c = 0; c < NCH; ++c) {
              atomic_fetch_add_explicit(&y_ptr[c * 32], int(metal::rint(vals[c] * 4194304.0f)), memory_order_relaxed);
            }
          }
        } else if (!hover) {
          bool row_hit = false;
          #pragma clang loop unroll(full)
          for (int c = 0; c < NCH; ++c) {
            const float fv = vals[c];
            if (metal::abs(fv) < 32.0f) {
              atomic_fetch_add_explicit(&y_ptr[c * 32], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
            } else {
              const size_t y_idx = y_base + size_t(c * 32 + int(lane));
              const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
              const int hi = int(metal::trunc(fc * 0.03125f));
              const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
              atomic_fetch_add_explicit(&y_ptr[c * 32], lo, memory_order_relaxed);
              atomic_fetch_add_explicit(&Y_HI[y_idx], hi, memory_order_relaxed);
              row_hit = true;
            }
          }
          if (row_hit) {
            atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);
            atomic_fetch_or_explicit(&Y_ROW_OVF[uint(tok) >> 5u], 1u << (uint(tok) & 31u), memory_order_relaxed);
          }
        }
      }
    }
  }
}

#elif HINT4_MOE_MODE == 31

#ifndef EMIT_INV_PAIR
#define EMIT_INV_PAIR 0
#endif
#ifndef USE_HOT_MIN_M
#define USE_HOT_MIN_M 0
#endif

// Big Swing #1A Deterministic Bitmask Route + Exact 2-Bucket (big HOT_MIN_M..32 first, then small 1..16) TILE_BM=16/32 Emitter.
// Grid/TG: (256, 1, 1) / (256, 1, 1), 1 TG, SMEM = 16,384 B exact (union hist/masks[16][256]), P <= 8192, E <= 256.
// Zero 36-barrier bitonic sort:
//   - Fast path (P <= 512): single-pass bitmask (3 barriers for P <= 480; 4 barriers for 481..512 by saving row 15 in reg).
//   - Chunked path (512 < P <= 8192): histogram + exact 2-bucket emit + 512-pair chunked bitmask scatter.
// Outputs: SORTED_PAIR[P] u32, RMAP[P] u32 (SORTED_PAIR[p] / TOPK), TILES[max_tiles, 4] u32 (ex, p0, cnt, 0),
//          TILE_META[4] u32 (num_active, num_tiles, num_big_tiles, num_sml_tiles).
static_assert(E >= 1 && E <= 256, "HINT4_MOE_MODE 31 requires 1 <= E <= 256");
static_assert(TILE_BM == 16 || TILE_BM == 32, "HINT4_MOE_MODE 31 requires TILE_BM == 16 or 32");
static_assert(TOPK >= 1, "HINT4_MOE_MODE 31 requires TOPK >= 1");
#if USE_HOT_MIN_M != 0
static_assert(HOT_MIN_M >= 1 && HOT_MIN_M <= 32, "HINT4_MOE_MODE 31 requires 1 <= HOT_MIN_M <= 32");
constexpr uint M31_HOT_MIN = uint(HOT_MIN_M);
#else
constexpr uint M31_HOT_MIN = 17u;
#endif

const uint total_pairs = uint(INDS_shape[0]);
const uint max_tiles = (TILE_BM == 32 && M31_HOT_MIN <= 17u)
    ? metal::max(1u, metal::min(uint(E), total_pairs) + total_pairs / 32u)
    : metal::max(1u, metal::min(uint(E), total_pairs) + total_pairs / 16u);
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup union {
  atomic_uint masks[16][256]; // 16,384 B (<=512 fast path & 512-pair chunks in >512 path)
  struct {
    atomic_uint masks_lo[15][256]; // 15,360 B (rows 0..14)
    uint w_pair[8];                // 32 B (overlays row 15)
    uint w_tbig[8];                // 32 B
    uint w_tsml[8];                // 32 B
    uint w_act[8];                 // 32 B
  } fast;                          // 15,488 B
  struct {
    atomic_uint hist[256];         // 1,024 B
    uint w_pair[8];                // 32 B
    uint w_tbig[8];                // 32 B
    uint w_tsml[8];                // 32 B
    uint w_act[8];                 // 32 B
  } slow;                          // 1,152 B
} smem31 __attribute__((aligned(16)));
static_assert(sizeof(smem31) == 16384u, "HINT4_MOE_MODE 31 SMEM must be 16384 B");

if (total_pairs <= 512u) {
  const uint groups = (total_pairs + 31u) >> 5;
  for (uint j = 0u; j < groups; ++j) {
    atomic_store_explicit(&smem31.masks[j][tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = tid; p < total_pairs; p += 256u) {
    const uint ex = uint(INDS[p]);
    if (ex < uint(E)) {
      atomic_fetch_or_explicit(&smem31.masks[p >> 5][ex], 1u << (p & 31u), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint count = 0u;
  uint m15_reg = 0u;
  if (tid < uint(E)) {
    for (uint j = 0u; j < groups; ++j) {
      const uint mb = atomic_load_explicit(&smem31.masks[j][tid], memory_order_relaxed);
      if (j == 15u) m15_reg = mb;
      count += metal::popcount(mb);
    }
  }
  // If row 15 was populated (481..512 pairs), ensure all threads have copied row 15 into m15_reg before fast.w_* reuses it.
  if (groups == 16u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint nt_big = 0u;
  uint nt_sml = 0u;
  if (count > 0u) {
    if (TILE_BM == 32) {
      const uint q32 = count >> 5;
      const uint r32 = count & 31u;
      if (r32 >= M31_HOT_MIN) {
        nt_big = q32 + 1u;
        nt_sml = 0u;
      } else {
        nt_big = q32;
        nt_sml = (r32 + 15u) >> 4;
      }
    } else {
      const bool is_big = (count > 16u);
      nt_big = is_big ? ((count + 15u) >> 4) : 0u;
      nt_sml = (!is_big) ? 1u : 0u;
    }
  }
  const uint is_a = (count > 0u) ? 1u : 0u;

  const uint p_pre = simd_prefix_exclusive_sum(count);
  const uint tb_pre = simd_prefix_exclusive_sum(nt_big);
  const uint ts_pre = simd_prefix_exclusive_sum(nt_sml);
  const uint act_pre = simd_prefix_exclusive_sum(is_a);
  if (lane == 31u) {
    smem31.fast.w_pair[sg] = p_pre + count;
    smem31.fast.w_tbig[sg] = tb_pre + nt_big;
    smem31.fast.w_tsml[sg] = ts_pre + nt_sml;
    smem31.fast.w_act[sg] = act_pre + is_a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint p_off = 0u, tb_off = 0u, ts_off = 0u, act_off = 0u, tot_big = 0u;
  #pragma clang loop unroll(full)
  for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
    const uint wp_s = smem31.fast.w_pair[s_idx];
    const uint wtb_s = smem31.fast.w_tbig[s_idx];
    const uint wts_s = smem31.fast.w_tsml[s_idx];
    const uint wa_s = smem31.fast.w_act[s_idx];
    tot_big += wtb_s;
    if (s_idx < sg) {
      p_off += wp_s;
      tb_off += wtb_s;
      ts_off += wts_s;
      act_off += wa_s;
    }
  }
  const uint p_base = p_off + p_pre;
  const uint tb_base = tb_off + tb_pre;
  const uint ts_base = tot_big + ts_off + ts_pre;

  for (uint j = 0u; j < nt_big; ++j) {
    const uint dst_t = tb_base + j;
    if (dst_t < max_tiles) {
      ((device uint4*)TILES)[dst_t] = uint4(tid, p_base + j * uint(TILE_BM), metal::min(uint(TILE_BM), count - j * uint(TILE_BM)), 0u);
    }
  }
  if (nt_sml != 0u) {
    const uint p_sml0 = p_base + nt_big * uint(TILE_BM);
    const uint c_rem = count - nt_big * uint(TILE_BM);
    for (uint j = 0u; j < nt_sml; ++j) {
      const uint dst_t = ts_base + j;
      if (dst_t < max_tiles) {
        ((device uint4*)TILES)[dst_t] = uint4(tid, p_sml0 + j * 16u, metal::min(16u, c_rem - j * 16u), 0u);
      }
    }
  }
  if (tid == 255u) {
    const uint tot_tiles = ts_base + nt_sml;
    TILE_META[0] = act_off + act_pre + is_a;
    TILE_META[1] = tot_tiles;
    TILE_META[2] = tot_big;
    TILE_META[3] = tot_tiles - tot_big;
  }
  if (count > 0u) {
    uint wp = p_base;
    for (uint j = 0u; j < groups; ++j) {
      uint m_bits = (j < 15u) ? atomic_load_explicit(&smem31.masks[j][tid], memory_order_relaxed) : m15_reg;
      while (m_bits != 0u) {
        const uint bit = metal::ctz(m_bits);
        const uint p = (j << 5) | bit;
        SORTED_PAIR[wp] = p;
        RMAP[wp] = p / uint(TOPK);
#if EMIT_INV_PAIR
        INV_PAIR[p] = wp;
#endif
        ++wp;
        m_bits &= (m_bits - 1u);
      }
    }
  }
} else {
  atomic_store_explicit(&smem31.slow.hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = tid; p < total_pairs; p += 256u) {
    const uint ex = uint(INDS[p]);
    if (ex < uint(E)) {
      atomic_fetch_add_explicit(&smem31.slow.hist[ex], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = (tid < uint(E)) ? atomic_load_explicit(&smem31.slow.hist[tid], memory_order_relaxed) : 0u;
  uint nt_big = 0u;
  uint nt_sml = 0u;
  if (count > 0u) {
    if (TILE_BM == 32) {
      const uint q32 = count >> 5;
      const uint r32 = count & 31u;
      if (r32 >= M31_HOT_MIN) {
        nt_big = q32 + 1u;
        nt_sml = 0u;
      } else {
        nt_big = q32;
        nt_sml = (r32 + 15u) >> 4;
      }
    } else {
      const bool is_big = (count > 16u);
      nt_big = is_big ? ((count + 15u) >> 4) : 0u;
      nt_sml = (!is_big) ? 1u : 0u;
    }
  }
  const uint is_a = (count > 0u) ? 1u : 0u;

  const uint p_pre = simd_prefix_exclusive_sum(count);
  const uint tb_pre = simd_prefix_exclusive_sum(nt_big);
  const uint ts_pre = simd_prefix_exclusive_sum(nt_sml);
  const uint act_pre = simd_prefix_exclusive_sum(is_a);
  if (lane == 31u) {
    smem31.slow.w_pair[sg] = p_pre + count;
    smem31.slow.w_tbig[sg] = tb_pre + nt_big;
    smem31.slow.w_tsml[sg] = ts_pre + nt_sml;
    smem31.slow.w_act[sg] = act_pre + is_a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint p_off = 0u, tb_off = 0u, ts_off = 0u, act_off = 0u, tot_big = 0u;
  #pragma clang loop unroll(full)
  for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
    const uint wp_s = smem31.slow.w_pair[s_idx];
    const uint wtb_s = smem31.slow.w_tbig[s_idx];
    const uint wts_s = smem31.slow.w_tsml[s_idx];
    const uint wa_s = smem31.slow.w_act[s_idx];
    tot_big += wtb_s;
    if (s_idx < sg) {
      p_off += wp_s;
      tb_off += wtb_s;
      ts_off += wts_s;
      act_off += wa_s;
    }
  }
  const uint p_base = p_off + p_pre;
  const uint tb_base = tb_off + tb_pre;
  const uint ts_base = tot_big + ts_off + ts_pre;

  for (uint j = 0u; j < nt_big; ++j) {
    const uint dst_t = tb_base + j;
    if (dst_t < max_tiles) {
      ((device uint4*)TILES)[dst_t] = uint4(tid, p_base + j * uint(TILE_BM), metal::min(uint(TILE_BM), count - j * uint(TILE_BM)), 0u);
    }
  }
  if (nt_sml != 0u) {
    const uint p_sml0 = p_base + nt_big * uint(TILE_BM);
    const uint c_rem = count - nt_big * uint(TILE_BM);
    for (uint j = 0u; j < nt_sml; ++j) {
      const uint dst_t = ts_base + j;
      if (dst_t < max_tiles) {
        ((device uint4*)TILES)[dst_t] = uint4(tid, p_sml0 + j * 16u, metal::min(16u, c_rem - j * 16u), 0u);
      }
    }
  }
  if (tid == 255u) {
    const uint tot_tiles = ts_base + nt_sml;
    TILE_META[0] = act_off + act_pre + is_a;
    TILE_META[1] = tot_tiles;
    TILE_META[2] = tot_big;
    TILE_META[3] = tot_tiles - tot_big;
  }
  // Barrier before repurposing union smem31 from slow -> masks.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint wp = p_base;
  for (uint chunk_base = 0u; chunk_base < total_pairs; chunk_base += 512u) {
    if (chunk_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk_len = metal::min(512u, total_pairs - chunk_base);
    const uint groups = (chunk_len + 31u) >> 5;
    for (uint j = 0u; j < groups; ++j) {
      atomic_store_explicit(&smem31.masks[j][tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = tid; off < chunk_len; off += 256u) {
      const uint ex = uint(INDS[chunk_base + off]);
      if (ex < uint(E)) {
        atomic_fetch_or_explicit(&smem31.masks[off >> 5][ex], 1u << (off & 31u), memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (count > 0u) {
      for (uint j = 0u; j < groups; ++j) {
        uint m_bits = atomic_load_explicit(&smem31.masks[j][tid], memory_order_relaxed);
        while (m_bits != 0u) {
          const uint bit = metal::ctz(m_bits);
          const uint p = chunk_base + ((j << 5) | bit);
          SORTED_PAIR[wp] = p;
          RMAP[wp] = p / uint(TOPK);
#if EMIT_INV_PAIR
          INV_PAIR[p] = wp;
#endif
          ++wp;
          m_bits &= (m_bits - 1u);
        }
      }
    }
  }
}

#elif HINT4_MOE_MODE == 32

// Big Swing #1A Fused 2-Pass Direct HINT4L -> INT8 NAX Stage-1 + SwiGLU + FWHT256 + Dynamic INT8 Quant (L4G16-H256-B256F):
//   BM_STEP=16, MAX_MSTEPS_T in {1, 2} (BM<=16 or BM<=32), BN=128 (64 Gate + 64 Up), BK=32, NSG=8 (NT=256), CAP=8.
//   Grid: (INTER / 256, max_tiles, 1) -> each TG owns one full 256-col FWHT256 block across 4 inner n_sub passes.
//   SMEM <= 10,496 B (<= 10,752 B -> 3 TGs/core x 8 SGs = 24 SGs/core):
//     struct Smem32 { union u { comp(<=10,240B); simt(10,240B); sw_pair(8,192B); epi(8,224B); }; rmap_t; xs_t[32]; }.
//   Optimizations:
//     - 128-bit uint4 2-slice coalesced W_Q fetch (32 B/row/load, 2-slice prefetch latency hiding across 2 NAX MMAs).
//     - Unrolled g/p=0..3 inner loop (compile-time cur/nxt/op_m/op_a/m4 shift, zero runtime branch in NAX inner loop).
//     - SMEM rmap_t + hk==6 overlapped xs_t preload + fused cT0/cT1 WS fold (zero global RMAP/XS reloads in fold).
//     - vec<bfloat, 4> SwiGLU register storage (-16 regs -> ~76 regs total, zero spilling, 0-ULP BM32==BM16==SIMT).
//     - Optional D4 zero-barrier INT8 SIMT fast-path (SIMT_MAX_CNT in {3, 4}, K <= 2048): 1.0x XQ load, 0 K-loop barriers!
//   Zero y1 or act_sw DRAM roundtrips; emits ACT_Q [P, INTER] i8 and ACT_S [INTER/256, P] f32.
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 32 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(MAX_MSTEPS_T == 1 || MAX_MSTEPS_T == 2, "HINT4_MOE_MODE 32 requires MAX_MSTEPS_T == 1 or 2");
static_assert(SIMT_MAX_CNT >= 0 && SIMT_MAX_CNT <= 4, "HINT4_MOE_MODE 32 requires 0 <= SIMT_MAX_CNT <= 4");
using namespace mpp::tensor_ops;
constexpr int BM_STEP = 16, BN = 128, BK = 32, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K / FG;
constexpr int CAP = (BM_STEP * BN) / NT;
constexpr float FLOOR_S_32 = 1e-20f;
static_assert(K >= FG && (K % FG) == 0, "HINT4_MOE_MODE 32 requires K multiple of 256");
static_assert(INTER >= 256 && (INTER % 256) == 0, "HINT4_MOE_MODE 32 requires INTER multiple of 256");
static_assert(CAP == 8, "HINT4_MOE_MODE 32 CAP must be 8");

struct Smem32 {
  union {
    struct {
      int8_t w_tg[2][BN * BK];                      // 8,192 B
      int8_t x_tg[2][MAX_MSTEPS_T * BM_STEP * BK];  // 2,048 B (M=2) | 1,024 B (M=1)
    } comp;                                         // 10,240 B | 9,216 B
    struct {
      int8_t x_full[4 * 2048];                      // 8,192 B (for SIMT_MAX_CNT > 0, K <= 2048)
      float sw_simt[4][128];                        // 2,048 B
    } simt;                                         // 10,240 B
    float sw_pair[BM_STEP][BN];                     // 8,192 B
    struct {
      float fwht_f32[8][256];                       // 8,192 B
      uint sg_hover[8];                             //    32 B
    } epi;                                          // 8,224 B
  } u;
  uint rmap_t[MAX_MSTEPS_T * BM_STEP];              // 128 B (M=2) | 64 B (M=1)
  float xs_t[32];                                   // 128 B
};
static_assert(sizeof(Smem32) <= 10752u, "HINT4_MOE_MODE 32 SMEM must fit 3 TGs/core (<= 10752 B)");

threadgroup Smem32 smem32 __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint h_blk = threadgroup_position_in_grid.x;
const uint tile_idx = threadgroup_position_in_grid.y;
if (h_blk >= uint(INTER / 256) || tile_idx >= TILE_META[1]) return;

const uint4 td = ((const device uint4*)TILES)[tile_idx];
const uint ex = td.x;
const uint p0 = td.y;
const int cnt = int(td.z);
if (cnt <= 0) return;

const size_t xs_rows = size_t(XS_shape[1]);
const size_t total_pairs = size_t(RMAP_shape[0]);
const int h_col_base = int(h_blk) * 256;
const size_t ex_row_base = size_t(ex) * size_t(2 * INTER);

const uint r_w = tid >> 1;               // 0..127 (0..63 = Gate, 64..127 = Up)
const uint c_w = tid & 1u;               // 0..1   (each 16 elements of BK=32)
const int sw_r = int(tid >> 4);          // 0..15
const int sw_c0 = int((tid & 15u) << 2); // 0, 4, ..., 60

// Preload RMAP once per TG (eliminates 256x..512x global RMAP loads inside K-loop scale folds).
if (int(tid) < cnt && int(tid) < MAX_MSTEPS_T * BM_STEP) {
  smem32.rmap_t[tid] = RMAP[p0 + tid];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#define H4_M32_DECODE_16(PW_, M4_, DST_U4_)                                    \
  do {                                                                         \
    constant int8_t* row_ = HINT4_LUT_G16 + ((M4_) << 4);                      \
    (DST_U4_) = uint4(                                                         \
        hint4_decode_lut_word(row_, (PW_).x),                                  \
        hint4_decode_lut_word(row_, (PW_).x >> 16),                            \
        hint4_decode_lut_word(row_, (PW_).y),                                  \
        hint4_decode_lut_word(row_, (PW_).y >> 16));                           \
  } while (0)

#define H4_M32_DOT16_I8_I32(A_, B_, ACC_)                                      \
  do {                                                                         \
    const char4 a0_ = as_type<char4>((A_).x), b0_ = as_type<char4>((B_).x);    \
    const char4 a1_ = as_type<char4>((A_).y), b1_ = as_type<char4>((B_).y);    \
    const char4 a2_ = as_type<char4>((A_).z), b2_ = as_type<char4>((B_).z);    \
    const char4 a3_ = as_type<char4>((A_).w), b3_ = as_type<char4>((B_).w);    \
    (ACC_) += (int(a0_.x) * int(b0_.x) + int(a0_.y) * int(b0_.y)               \
             + int(a0_.z) * int(b0_.z) + int(a0_.w) * int(b0_.w))              \
            + (int(a1_.x) * int(b1_.x) + int(a1_.y) * int(b1_.y)               \
             + int(a1_.z) * int(b1_.z) + int(a1_.w) * int(b1_.w))              \
            + (int(a2_.x) * int(b2_.x) + int(a2_.y) * int(b2_.y)               \
             + int(a2_.z) * int(b2_.z) + int(a2_.w) * int(b2_.w))              \
            + (int(a3_.x) * int(b3_.x) + int(a3_.y) * int(b3_.y)               \
             + int(a3_.z) * int(b3_.z) + int(a3_.w) * int(b3_.w));             \
  } while (0)

#define H4_M32_SHUF_U2(V_, OUT_)                                               \
  do {                                                                         \
    (OUT_) = uint2(simd_shuffle_xor((V_).x, ushort(1)),                        \
                   simd_shuffle_xor((V_).y, ushort(1)));                       \
  } while (0)

#define H4_M32_FOLD_STEP_1(G_, CNT_LIM_, C_T_, ACC_)                                               \
  do {                                                                                             \
    if ((G_) == 0) {                                                                               \
      if (hfull) {                                                                                 \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                                \
          const float xs_v_ = smem32.xs_t[metal::min(r_c_, (CNT_LIM_) - 1)];                       \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC_)[i_] = float((C_T_)[i_]) * (xs_v_ * ws_v_);                                        \
        }                                                                                          \
      } else {                                                                                     \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                           \
          const float xs_v_ = smem32.xs_t[metal::min(r_c_, (CNT_LIM_) - 1)];                       \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC_)[i_] = float((C_T_)[i_]) * (xs_v_ * ws_v_);                                        \
        }                                                                                          \
      }                                                                                            \
    } else {                                                                                       \
      if (hfull) {                                                                                 \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                                \
          const float xs_v_ = smem32.xs_t[metal::min(r_c_, (CNT_LIM_) - 1)];                       \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC_)[i_] = metal::fma(float((C_T_)[i_]), xs_v_ * ws_v_, (ACC_)[i_]);                   \
        }                                                                                          \
      } else {                                                                                     \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                           \
          const float xs_v_ = smem32.xs_t[metal::min(r_c_, (CNT_LIM_) - 1)];                       \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC_)[i_] = metal::fma(float((C_T_)[i_]), xs_v_ * ws_v_, (ACC_)[i_]);                   \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define H4_M32_FOLD_STEP_2(G_, CNT1_LIM_, C_T0_, ACC0_, C_T1_, ACC1_)                              \
  do {                                                                                             \
    if ((G_) == 0) {                                                                               \
      if (hfull) {                                                                                 \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_ALL_IN(CAP, C_T0_, i_, r_c_, n_c_) {                                               \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC0_)[i_] = float((C_T0_)[i_]) * (smem32.xs_t[r_c_] * ws_v_);                          \
          (ACC1_)[i_] = float((C_T1_)[i_]) * (smem32.xs_t[BM_STEP + metal::min(r_c_, (CNT1_LIM_) - 1)] * ws_v_); \
        }                                                                                          \
      } else {                                                                                     \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_HELD_IN(hm, CAP, C_T0_, i_, r_c_, n_c_) {                                          \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC0_)[i_] = float((C_T0_)[i_]) * (smem32.xs_t[r_c_] * ws_v_);                          \
          (ACC1_)[i_] = float((C_T1_)[i_]) * (smem32.xs_t[BM_STEP + metal::min(r_c_, (CNT1_LIM_) - 1)] * ws_v_); \
        }                                                                                          \
      }                                                                                            \
    } else {                                                                                       \
      if (hfull) {                                                                                 \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_ALL_IN(CAP, C_T0_, i_, r_c_, n_c_) {                                               \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC0_)[i_] = metal::fma(float((C_T0_)[i_]), smem32.xs_t[r_c_] * ws_v_, (ACC0_)[i_]);    \
          (ACC1_)[i_] = metal::fma(float((C_T1_)[i_]), smem32.xs_t[BM_STEP + metal::min(r_c_, (CNT1_LIM_) - 1)] * ws_v_, (ACC1_)[i_]); \
        }                                                                                          \
      } else {                                                                                     \
        _Pragma("clang loop unroll(full)")                                                         \
        TNX_FOR_HELD_IN(hm, CAP, C_T0_, i_, r_c_, n_c_) {                                          \
          const size_t w_col_ = (n_c_ < 64) ? size_t(n_sub_base + n_c_)                            \
                                            : size_t(INTER + n_sub_base + (n_c_ - 64));            \
          const float ws_v_ = WS[(ex_row_base + w_col_) * size_t(KG) + size_t(G_)];                \
          (ACC0_)[i_] = metal::fma(float((C_T0_)[i_]), smem32.xs_t[r_c_] * ws_v_, (ACC0_)[i_]);    \
          (ACC1_)[i_] = metal::fma(float((C_T1_)[i_]), smem32.xs_t[BM_STEP + metal::min(r_c_, (CNT1_LIM_) - 1)] * ws_v_, (ACC1_)[i_]); \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define H4_M32_FWHT_QUANT_8ROWS(R_BASE_, R_HALF_, SW_A_, SW_B_, SW_C_, SW_D_)                      \
  do {                                                                                             \
    if (sw_r >= (R_HALF_) * 8 && sw_r < (R_HALF_) * 8 + 8) {                                       \
      threadgroup float* dst_row_ = smem32.u.epi.fwht_f32[sw_r - (R_HALF_) * 8];                   \
      *(threadgroup float4*)(dst_row_ +   0 + sw_c0) = float4(SW_A_);                              \
      *(threadgroup float4*)(dst_row_ +  64 + sw_c0) = float4(SW_B_);                              \
      *(threadgroup float4*)(dst_row_ + 128 + sw_c0) = float4(SW_C_);                              \
      *(threadgroup float4*)(dst_row_ + 192 + sw_c0) = float4(SW_D_);                              \
    }                                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
    const int row_local_ = (R_BASE_) + int(sgid);                                                  \
    if (row_local_ < cnt) {                                                                        \
      const bool tg_hover_ = ((smem32.u.epi.sg_hover[0] | smem32.u.epi.sg_hover[1]                 \
                             | smem32.u.epi.sg_hover[2] | smem32.u.epi.sg_hover[3]                 \
                             | smem32.u.epi.sg_hover[4] | smem32.u.epi.sg_hover[5]                 \
                             | smem32.u.epi.sg_hover[6] | smem32.u.epi.sg_hover[7]) != 0u);        \
      const size_t col_off_ = size_t(h_col_base) + size_t(lane) * 8u;                              \
      const uint smask_ = tnx_sign_mask8(col_off_);                                                \
      const float4 f0_ = *(const threadgroup float4*)(&smem32.u.epi.fwht_f32[sgid][lane * 8u]);    \
      const float4 f1_ = *(const threadgroup float4*)(&smem32.u.epi.fwht_f32[sgid][lane * 8u + 4u]); \
      float rv_[8];                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int c_ = 0; c_ < 4; ++c_) {                                                             \
        rv_[c_]     = ((smask_ >> uint(c_)) & 1u) != 0u ? -f0_[c_] : f0_[c_];                      \
        rv_[4 + c_] = ((smask_ >> uint(4 + c_)) & 1u) != 0u ? -f1_[c_] : f1_[c_];                  \
      }                                                                                            \
      TNX_FWHT256(rv_, 0, lane);                                                                   \
      float t_max_ = 0.0f;                                                                         \
      bool any_nf_ = false;                                                                        \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int r_ = 0; r_ < 8; ++r_) {                                                             \
        const float av_ = metal::abs(rv_[r_]);                                                     \
        if (!metal::isfinite(av_)) any_nf_ = true;                                                 \
        t_max_ = metal::max(t_max_, av_);                                                          \
      }                                                                                            \
      const float amax_ = simd_max(t_max_);                                                        \
      const bool bad_a_ = simd_any(any_nf_) || !metal::isfinite(amax_);                            \
      const float sv_ = tg_hover_ ? TNX_NAN                                                        \
                                  : (bad_a_ ? FLOOR_S_32 : metal::max(precise::divide(amax_, 127.0f), FLOOR_S_32)); \
      const float inv_ = (tg_hover_ || bad_a_) ? 0.0f : precise::divide(1.0f, sv_);                \
      char4 q0_, q1_;                                                                              \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int r_ = 0; r_ < 4; ++r_) {                                                             \
        q0_[r_] = bad_a_ ? char(0) : char(metal::clamp(metal::rint(rv_[r_] * inv_), -127.0f, 127.0f));     \
        q1_[r_] = bad_a_ ? char(0) : char(metal::clamp(metal::rint(rv_[4 + r_] * inv_), -127.0f, 127.0f)); \
      }                                                                                            \
      const uint out_row_ = p0 + uint(row_local_);                                                 \
      *(device uint2*)(ACT_Q + size_t(out_row_) * size_t(INTER) + col_off_) =                      \
          uint2(as_type<uint>(q0_), as_type<uint>(q1_));                                           \
      if (lane == 0u) {                                                                            \
        ACT_S[size_t(h_blk) * total_pairs + size_t(out_row_)] = sv_;                               \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// Optional D4 cold-expert zero-barrier INT8 SIMT fast-path (0-ULP bit-identical to NAX!).
if constexpr (SIMT_MAX_CNT > 0 && K <= 2048) {
  if (cnt <= SIMT_MAX_CNT) {
    constexpr int N_U4_ROW = K / 16;
    const int tot_u4 = cnt * N_U4_ROW;
    for (int idx = int(tid); idx < tot_u4; idx += int(NT)) {
      const int rr = idx / N_U4_ROW;
      const int cc = idx - rr * N_U4_ROW;
      const uint r_tok = smem32.rmap_t[rr];
      *(threadgroup uint4*)(&smem32.u.simt.x_full[size_t(rr) * size_t(K) + size_t(cc) * 16u]) =
          *(const device uint4*)(XQ + size_t(r_tok) * size_t(K) + size_t(cc) * 16u);
    }
    if (int(tid) < cnt * KG) {
      const int gg = int(tid) / cnt;
      const int rr = int(tid) - gg * cnt;
      smem32.xs_t[gg * 4 + rr] = XS[size_t(gg) * xs_rows + size_t(smem32.rmap_t[rr])];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat sw_s[4][4];
    for (int n_sub = 0; n_sub < 4; ++n_sub) {
      const int n_sub_base = h_col_base + n_sub * 64;
      const size_t w_col = (r_w < 64u) ? size_t(n_sub_base + int(r_w))
                                       : size_t(INTER + n_sub_base + int(r_w - 64u));
      const size_t full_row_w = ex_row_base + w_col;
      const device uint4* wsrc_u4 = (const device uint4*)(W_Q + full_row_w * size_t(K / 2)) + size_t(c_w);
      const device ulong* wm = ((const device ulong*)W_M) + full_row_w * size_t(KG);
      float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int g = 0; g < KG; ++g) {
        const ulong m64 = wm[size_t(g)];
        int dot_s[4] = {0, 0, 0, 0};
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          const uint4 pw = wsrc_u4[size_t(g * 4 + p) * 2u];
          uint4 wr0, wr1;
          decode_hint4_g16_32_from_u64(pw, m64, (uint(p) << 1) | c_w, wr0, wr1);
          const int k_off = g * 256 + p * 64 + int(c_w) * 32;
          for (int rr = 0; rr < cnt; ++rr) {
            const threadgroup uint4* xp = (const threadgroup uint4*)(&smem32.u.simt.x_full[size_t(rr) * size_t(K) + size_t(k_off)]);
            H4_M32_DOT16_I8_I32(wr0, xp[0], dot_s[rr]);
            H4_M32_DOT16_I8_I32(wr1, xp[1], dot_s[rr]);
          }
        }
        for (int rr = 0; rr < cnt; ++rr) {
          dot_s[rr] += simd_shuffle_xor(dot_s[rr], ushort(1));
        }
        if (c_w == 0u) {
          const float ws_v = WS[full_row_w * size_t(KG) + size_t(g)];
          for (int rr = 0; rr < cnt; ++rr) {
            const float sc = smem32.xs_t[g * 4 + rr] * ws_v;
            acc_s[rr] = (g == 0) ? (float(dot_s[rr]) * sc) : metal::fma(float(dot_s[rr]), sc, acc_s[rr]);
          }
        }
      }
      if (c_w == 0u) {
        for (int rr = 0; rr < cnt; ++rr) {
          smem32.u.simt.sw_simt[rr][r_w] = acc_s[rr];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64u) {
        for (int rr = 0; rr < cnt; ++rr) {
          const float gv = smem32.u.simt.sw_simt[rr][tid];
          const float uv = smem32.u.simt.sw_simt[rr][64u + tid];
          sw_s[rr][n_sub] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 64u) {
      for (int rr = 0; rr < cnt; ++rr) {
        smem32.u.epi.fwht_f32[rr][  0u + tid] = float(sw_s[rr][0]);
        smem32.u.epi.fwht_f32[rr][ 64u + tid] = float(sw_s[rr][1]);
        smem32.u.epi.fwht_f32[rr][128u + tid] = float(sw_s[rr][2]);
        smem32.u.epi.fwht_f32[rr][192u + tid] = float(sw_s[rr][3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sgid) < cnt) {
      const size_t col_off = size_t(h_col_base) + size_t(lane) * 8u;
      const uint smask = tnx_sign_mask8(col_off);
      const float4 f0 = *(const threadgroup float4*)(&smem32.u.epi.fwht_f32[sgid][lane * 8u]);
      const float4 f1 = *(const threadgroup float4*)(&smem32.u.epi.fwht_f32[sgid][lane * 8u + 4u]);
      float rv[8];
      #pragma clang loop unroll(full)
      for (int c = 0; c < 4; ++c) {
        rv[c]     = ((smask >> uint(c)) & 1u) != 0u ? -f0[c] : f0[c];
        rv[4 + c] = ((smask >> uint(4 + c)) & 1u) != 0u ? -f1[c] : f1[c];
      }
      TNX_FWHT256(rv, 0, lane);
      float t_max = 0.0f;
      bool any_nf = false;
      #pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        const float av = metal::abs(rv[r]);
        if (!metal::isfinite(av)) any_nf = true;
        t_max = metal::max(t_max, av);
      }
      const float amax = simd_max(t_max);
      const bool bad_a = simd_any(any_nf) || !metal::isfinite(amax);
      const float sv = bad_a ? FLOOR_S_32 : metal::max(precise::divide(amax, 127.0f), FLOOR_S_32);
      const float inv = bad_a ? 0.0f : precise::divide(1.0f, sv);
      char4 q0, q1;
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        q0[r] = bad_a ? char(0) : char(metal::clamp(metal::rint(rv[r] * inv), -127.0f, 127.0f));
        q1[r] = bad_a ? char(0) : char(metal::clamp(metal::rint(rv[4 + r] * inv), -127.0f, 127.0f));
      }
      const uint out_row = p0 + sgid;
      *(device uint2*)(ACT_Q + size_t(out_row) * size_t(INTER) + col_off) =
          uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) {
        ACT_S[size_t(h_blk) * total_pairs + size_t(out_row)] = sv;
      }
    }
    return;
  }
}

using a_tensor = tensor<threadgroup int8_t, extents<int, BK, BM_STEP>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
w_tensor sW0(&smem32.u.comp.w_tg[0][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
w_tensor sW1(&smem32.u.comp.w_tg[1][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));

constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;

auto cT0 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

if (MAX_MSTEPS_T == 1 || cnt <= BM_STEP) {
  // TG-uniform m_steps = 1 path (16 MMA/acc regs + 8 bfloat4 SwiGLU regs -> zero spilling, 24 SGs/core).
  const int rx = int(tid >> 1);
  const int cx = int((tid & 1u) << 4);
  const size_t xq_row_off = (tid < 32u)
      ? (size_t(smem32.rmap_t[metal::min(rx, cnt - 1)]) * size_t(K) + size_t(cx))
      : 0u;
  a_tensor sX0_buf(&smem32.u.comp.x_tg[0][0], extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  a_tensor sX1_buf(&smem32.u.comp.x_tg[1][0], extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  float acc0[CAP];
  metal::vec<bfloat, 4> sw0_0 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw0_1 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw0_2 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw0_3 = metal::vec<bfloat, 4>(bfloat(0.0f));

  for (int n_sub = 0; n_sub < 4; ++n_sub) {
    const int n_sub_base = h_col_base + n_sub * 64;
    const size_t w_col = (r_w < 64u) ? size_t(n_sub_base + int(r_w))
                                     : size_t(INTER + n_sub_base + int(r_w - 64u));
    const size_t full_row_w = ex_row_base + w_col;
    const device uint4* wsrc_u4 = (const device uint4*)(W_Q + full_row_w * size_t(K / 2)) + size_t(c_w);
    const device ulong* wm = ((const device ulong*)W_M) + full_row_w * size_t(KG);

    // Prologue: load pair 0 (slices 0 & 1 coalesced 32 B/row), decode slice 0 -> buf 0.
    ulong m64_cur = wm[0];
    uint4 pw_cur = wsrc_u4[0];
    {
      uint2 peer_e;
      H4_M32_SHUF_U2(pw_cur.zw, peer_e);
      const uint2 pw0 = (c_w == 0u) ? pw_cur.xy : peer_e;
      const uint m4 = uint((m64_cur >> (c_w * 4u)) & 0xFul);
      uint4 wr0;
      H4_M32_DECODE_16(pw0, m4, wr0);
      *(threadgroup uint4*)(&smem32.u.comp.w_tg[0][r_w * 32u + c_w * 16u]) = wr0;
    }
    if (tid < 32u) {
      *(threadgroup uint4*)(&smem32.u.comp.x_tg[0][uint(rx) * 32u + uint(cx)]) =
          *(const device uint4*)(XQ + xq_row_off);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int sl_e = g * 8 + p * 2;
        const bool has_nxt_pair = (p < 3) || (g + 1 < KG);

        // Even slice (buf 0): prefetch next 2-slice uint4 pair ahead of BOTH even & odd MMAs!
        uint4 pw_nxt = uint4(0u);
        ulong m64_nxt = m64_cur;
        if (has_nxt_pair) {
          pw_nxt = wsrc_u4[size_t(g * 4 + p + 1) * 2u];
          if (p == 3) m64_nxt = wm[size_t(g + 1)];
        }
        uint4 x_odd = uint4(0u);
        if (tid < 32u) {
          x_odd = *(const device uint4*)(XQ + xq_row_off + size_t(sl_e + 1) * 32u);
        }
        if (p == 3 && int(tid) < cnt) {
          smem32.xs_t[tid] = XS[size_t(g) * xs_rows + size_t(smem32.rmap_t[tid])];
        }

        if (p == 0) op_m.run(sX0_buf, sW0, cT0);
        else        op_a.run(sX0_buf, sW0, cT0);

        {
          uint2 peer_o;
          H4_M32_SHUF_U2(pw_cur.xy, peer_o);
          const uint2 pw_o = (c_w == 0u) ? peer_o : pw_cur.zw;
          const uint st16_o = (uint(p * 2 + 1) << 1) | c_w;
          const uint m4_o = uint((m64_cur >> (st16_o * 4u)) & 0xFul);
          uint4 wr_o;
          H4_M32_DECODE_16(pw_o, m4_o, wr_o);
          *(threadgroup uint4*)(&smem32.u.comp.w_tg[1][r_w * 32u + c_w * 16u]) = wr_o;
        }
        if (tid < 32u) {
          *(threadgroup uint4*)(&smem32.u.comp.x_tg[1][uint(rx) * 32u + uint(cx)]) = x_odd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Odd slice (buf 1): pw_nxt has been in flight across 2 MMAs + 1 decode + 1 barrier!
        uint4 x_even_nxt = uint4(0u);
        if (has_nxt_pair && tid < 32u) {
          x_even_nxt = *(const device uint4*)(XQ + xq_row_off + size_t(sl_e + 2) * 32u);
        }

        op_a.run(sX1_buf, sW1, cT0);

        if (has_nxt_pair) {
          uint2 peer_en;
          H4_M32_SHUF_U2(pw_nxt.zw, peer_en);
          const uint2 pw_en = (c_w == 0u) ? pw_nxt.xy : peer_en;
          const uint st16_en = (uint(((p + 1) & 3) * 2) << 1) | c_w;
          const uint m4_en = uint((m64_nxt >> (st16_en * 4u)) & 0xFul);
          uint4 wr_en;
          H4_M32_DECODE_16(pw_en, m4_en, wr_en);
          *(threadgroup uint4*)(&smem32.u.comp.w_tg[0][r_w * 32u + c_w * 16u]) = wr_en;
          if (tid < 32u) {
            *(threadgroup uint4*)(&smem32.u.comp.x_tg[0][uint(rx) * 32u + uint(cx)]) = x_even_nxt;
          }
          pw_cur = pw_nxt;
          m64_cur = m64_nxt;
        }
        if (p == 3) {
          H4_M32_FOLD_STEP_1(g, cnt, cT0, acc0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // Stage 16x128 (64g+64u) into union sw_pair -> compute register-resident SwiGLU (bfloat4/thread).
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
        smem32.u.sw_pair[r_c][n_c] = acc0[i];
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        smem32.u.sw_pair[r_c][n_c] = acc0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup float* gp = &smem32.u.sw_pair[sw_r][sw_c0];
    const threadgroup float* up = &smem32.u.sw_pair[sw_r][64 + sw_c0];
    metal::vec<bfloat, 4> sw_v;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const float gv = gp[j];
      sw_v[j] = bfloat((gv / (1.0f + metal::exp(-gv))) * up[j]);
    }
    if (n_sub == 0) sw0_0 = sw_v;
    else if (n_sub == 1) sw0_1 = sw_v;
    else if (n_sub == 2) sw0_2 = sw_v;
    else sw0_3 = sw_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused FWHT256 + dynamic INT8 quant epilogue: 8 rows/pass (1 row/SG).
  const bool sg_ov = simd_any(hover);
  if (lane == 0u) smem32.u.epi.sg_hover[sgid] = sg_ov ? 1u : 0u;
  H4_M32_FWHT_QUANT_8ROWS(0, 0, sw0_0, sw0_1, sw0_2, sw0_3);
  if (cnt > 8) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    H4_M32_FWHT_QUANT_8ROWS(8, 1, sw0_0, sw0_1, sw0_2, sw0_3);
  }
} else if constexpr (MAX_MSTEPS_T == 2) {
  // TG-uniform m_steps = 2 path (17 <= cnt <= 32, 32 MMA/acc regs + 16 bfloat4 SwiGLU regs, 2x weight reuse!).
  const int cnt1 = cnt - BM_STEP;
  const int rx = int(tid >> 1);
  const int cx = int((tid & 1u) << 4);
  const size_t xq_row_off = (tid < 64u)
      ? (size_t(smem32.rmap_t[metal::min(rx, cnt - 1)]) * size_t(K) + size_t(cx))
      : 0u;
  a_tensor sX0_0(&smem32.u.comp.x_tg[0][0], extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  a_tensor sX1_0(&smem32.u.comp.x_tg[0][BM_STEP * BK], extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  a_tensor sX0_1(&smem32.u.comp.x_tg[1][0], extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  a_tensor sX1_1(&smem32.u.comp.x_tg[1][BM_STEP * BK], extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
  auto cT1 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
  float acc0[CAP];
  float acc1[CAP];
  metal::vec<bfloat, 4> sw0_0 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw0_1 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw0_2 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw0_3 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw1_0 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw1_1 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw1_2 = metal::vec<bfloat, 4>(bfloat(0.0f));
  metal::vec<bfloat, 4> sw1_3 = metal::vec<bfloat, 4>(bfloat(0.0f));

  for (int n_sub = 0; n_sub < 4; ++n_sub) {
    const int n_sub_base = h_col_base + n_sub * 64;
    const size_t w_col = (r_w < 64u) ? size_t(n_sub_base + int(r_w))
                                     : size_t(INTER + n_sub_base + int(r_w - 64u));
    const size_t full_row_w = ex_row_base + w_col;
    const device uint4* wsrc_u4 = (const device uint4*)(W_Q + full_row_w * size_t(K / 2)) + size_t(c_w);
    const device ulong* wm = ((const device ulong*)W_M) + full_row_w * size_t(KG);

    // Prologue: load pair 0 (slices 0 & 1 coalesced 32 B/row), decode slice 0 -> buf 0.
    ulong m64_cur = wm[0];
    uint4 pw_cur = wsrc_u4[0];
    {
      uint2 peer_e;
      H4_M32_SHUF_U2(pw_cur.zw, peer_e);
      const uint2 pw0 = (c_w == 0u) ? pw_cur.xy : peer_e;
      const uint m4 = uint((m64_cur >> (c_w * 4u)) & 0xFul);
      uint4 wr0;
      H4_M32_DECODE_16(pw0, m4, wr0);
      *(threadgroup uint4*)(&smem32.u.comp.w_tg[0][r_w * 32u + c_w * 16u]) = wr0;
    }
    if (tid < 64u) {
      *(threadgroup uint4*)(&smem32.u.comp.x_tg[0][uint(rx) * 32u + uint(cx)]) =
          *(const device uint4*)(XQ + xq_row_off);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int sl_e = g * 8 + p * 2;
        const bool has_nxt_pair = (p < 3) || (g + 1 < KG);

        // Even slice (buf 0): prefetch next 2-slice uint4 pair ahead of BOTH even & odd MMAs!
        uint4 pw_nxt = uint4(0u);
        ulong m64_nxt = m64_cur;
        if (has_nxt_pair) {
          pw_nxt = wsrc_u4[size_t(g * 4 + p + 1) * 2u];
          if (p == 3) m64_nxt = wm[size_t(g + 1)];
        }
        uint4 x_odd = uint4(0u);
        if (tid < 64u) {
          x_odd = *(const device uint4*)(XQ + xq_row_off + size_t(sl_e + 1) * 32u);
        }
        if (p == 3 && int(tid) < cnt) {
          smem32.xs_t[tid] = XS[size_t(g) * xs_rows + size_t(smem32.rmap_t[tid])];
        }

        if (p == 0) { op_m.run(sX0_0, sW0, cT0); op_m.run(sX1_0, sW0, cT1); }
        else        { op_a.run(sX0_0, sW0, cT0); op_a.run(sX1_0, sW0, cT1); }

        {
          uint2 peer_o;
          H4_M32_SHUF_U2(pw_cur.xy, peer_o);
          const uint2 pw_o = (c_w == 0u) ? peer_o : pw_cur.zw;
          const uint st16_o = (uint(p * 2 + 1) << 1) | c_w;
          const uint m4_o = uint((m64_cur >> (st16_o * 4u)) & 0xFul);
          uint4 wr_o;
          H4_M32_DECODE_16(pw_o, m4_o, wr_o);
          *(threadgroup uint4*)(&smem32.u.comp.w_tg[1][r_w * 32u + c_w * 16u]) = wr_o;
        }
        if (tid < 64u) {
          *(threadgroup uint4*)(&smem32.u.comp.x_tg[1][uint(rx) * 32u + uint(cx)]) = x_odd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Odd slice (buf 1)
        uint4 x_even_nxt = uint4(0u);
        if (has_nxt_pair && tid < 64u) {
          x_even_nxt = *(const device uint4*)(XQ + xq_row_off + size_t(sl_e + 2) * 32u);
        }

        op_a.run(sX0_1, sW1, cT0);
        op_a.run(sX1_1, sW1, cT1);

        if (has_nxt_pair) {
          uint2 peer_en;
          H4_M32_SHUF_U2(pw_nxt.zw, peer_en);
          const uint2 pw_en = (c_w == 0u) ? pw_nxt.xy : peer_en;
          const uint st16_en = (uint(((p + 1) & 3) * 2) << 1) | c_w;
          const uint m4_en = uint((m64_nxt >> (st16_en * 4u)) & 0xFul);
          uint4 wr_en;
          H4_M32_DECODE_16(pw_en, m4_en, wr_en);
          *(threadgroup uint4*)(&smem32.u.comp.w_tg[0][r_w * 32u + c_w * 16u]) = wr_en;
          if (tid < 64u) {
            *(threadgroup uint4*)(&smem32.u.comp.x_tg[0][uint(rx) * 32u + uint(cx)]) = x_even_nxt;
          }
          pw_cur = pw_nxt;
          m64_cur = m64_nxt;
        }
        if (p == 3) {
          H4_M32_FOLD_STEP_2(g, cnt1, cT0, acc0, cT1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // Stage m_step 0 -> SwiGLU into sw0_*
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
        smem32.u.sw_pair[r_c][n_c] = acc0[i];
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        smem32.u.sw_pair[r_c][n_c] = acc0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      const threadgroup float* gp = &smem32.u.sw_pair[sw_r][sw_c0];
      const threadgroup float* up = &smem32.u.sw_pair[sw_r][64 + sw_c0];
      metal::vec<bfloat, 4> sw_v;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const float gv = gp[j];
        sw_v[j] = bfloat((gv / (1.0f + metal::exp(-gv))) * up[j]);
      }
      if (n_sub == 0) sw0_0 = sw_v;
      else if (n_sub == 1) sw0_1 = sw_v;
      else if (n_sub == 2) sw0_2 = sw_v;
      else sw0_3 = sw_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage m_step 1 -> SwiGLU into sw1_*
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT1, i, r_c, n_c) {
        smem32.u.sw_pair[r_c][n_c] = acc1[i];
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT1, i, r_c, n_c) {
        smem32.u.sw_pair[r_c][n_c] = acc1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      const threadgroup float* gp = &smem32.u.sw_pair[sw_r][sw_c0];
      const threadgroup float* up = &smem32.u.sw_pair[sw_r][64 + sw_c0];
      metal::vec<bfloat, 4> sw_v;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const float gv = gp[j];
        sw_v[j] = bfloat((gv / (1.0f + metal::exp(-gv))) * up[j]);
      }
      if (n_sub == 0) sw1_0 = sw_v;
      else if (n_sub == 1) sw1_1 = sw_v;
      else if (n_sub == 2) sw1_2 = sw_v;
      else sw1_3 = sw_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused FWHT256 + dynamic INT8 quant epilogue: 8 rows/pass (rows 0..7, 8..15, 16..23, [24..31]).
  const bool sg_ov = simd_any(hover || (short(cT1.get_capacity()) > CAP));
  if (lane == 0u) smem32.u.epi.sg_hover[sgid] = sg_ov ? 1u : 0u;
  H4_M32_FWHT_QUANT_8ROWS(0, 0, sw0_0, sw0_1, sw0_2, sw0_3);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H4_M32_FWHT_QUANT_8ROWS(8, 1, sw0_0, sw0_1, sw0_2, sw0_3);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H4_M32_FWHT_QUANT_8ROWS(16, 0, sw1_0, sw1_1, sw1_2, sw1_3);
  if (cnt > 24) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    H4_M32_FWHT_QUANT_8ROWS(24, 1, sw1_0, sw1_1, sw1_2, sw1_3);
  }
}

#undef H4_M32_FWHT_QUANT_8ROWS
#undef H4_M32_FOLD_STEP_2
#undef H4_M32_FOLD_STEP_1
#undef H4_M32_SHUF_U2
#undef H4_M32_DOT16_I8_I32
#undef H4_M32_DECODE_16

#elif HINT4_MOE_MODE == 33

// Big Swing #1A Fused 2-Pass Direct HINT4L -> INT8 NAX Stage-2 DIRECT_X + Unbounded DET_I32=2 Scatter (L4G16-H256-B256F):
//   BM_STEP=16, MAX_MSTEPS_T in {1, 2} (BM<=16 or BM<=32), BN=128, BK=32, NSG=8 (NT=256), CAP=8, DIRECT device tensor tX0/tX1.
//   Grid: (N_OUT / 128, max_tiles, 1) -> all 16 n_blocks of big tiles run concurrently for 16x L2/SLC ACT_Q reuse + smooth small-tile tail!
//   SMEM = 8,192 B exact (4 TGs/core x 8 SGs = 32 SGs/core = 100% peak AGX occupancy!):
//     union Smem33 { w_tg[2][128*32]=8,192B; epi(4,384B); simt(4,192B); }.
//   Optimizations:
//     - 128-bit uint4 2-slice coalesced W_DN_Q fetch (32 B/row/load, 2-slice prefetch latency hiding).
//     - Unrolled g/p=0..3 inner loop + fused cT0/cT1 WS_DN fold (single WS_DN load for both sub-tiles).
//     - Optional D4 1-barrier INT8 SIMT fast-path (SIMT_MAX_CNT in {3, 4}, K_IN <= 1024): 0-ULP bit-identical to NAX!
//   100% deterministic Q31.22 DET_I32=2 scatter (zero float atomics) compatible with existing finalizeDetI32.
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 33 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(MAX_MSTEPS_T == 1 || MAX_MSTEPS_T == 2, "HINT4_MOE_MODE 33 requires MAX_MSTEPS_T == 1 or 2");
static_assert(SIMT_MAX_CNT >= 0 && SIMT_MAX_CNT <= 4, "HINT4_MOE_MODE 33 requires 0 <= SIMT_MAX_CNT <= 4");
using namespace mpp::tensor_ops;
constexpr int BM_STEP = 16, BN = 128, BK = 32, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K_IN / FG;
constexpr int CAP = (BM_STEP * BN) / NT;
constexpr int OT_ROWS = 8;
constexpr int OTP = BN + 1;
static_assert(K_IN >= FG && (K_IN % FG) == 0, "HINT4_MOE_MODE 33 requires K_IN multiple of 256");
static_assert(N_OUT >= BN && (N_OUT % BN) == 0, "HINT4_MOE_MODE 33 requires N_OUT multiple of 128");
static_assert(CAP == 8, "HINT4_MOE_MODE 33 CAP must be 8");

union Smem33 {
  int8_t w_tg[2][BN * BK];                // 8,192 B
  struct {
    float ot[OT_ROWS][OTP];               // 4,128 B
    int tok_t[MAX_MSTEPS_T * BM_STEP];    //   128 B (M=2) | 64 B (M=1)
    float wt_t[MAX_MSTEPS_T * BM_STEP];   //   128 B (M=2) | 64 B (M=1)
  } epi;                                  // <= 4,384 B
  struct {
    int8_t x_s[4 * 1024];                 // 4,096 B (K_IN <= 1024)
    float xs_s[4 * 4];                    //    64 B
    int tok_s[4];                         //    16 B
    float wt_s[4];                        //    16 B
  } simt;                                 // 4,192 B <= 8,192 B
};
static_assert(sizeof(Smem33) == 8192u, "HINT4_MOE_MODE 33 SMEM must be 8192 B");

threadgroup Smem33 smem33 __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const uint tile_idx = threadgroup_position_in_grid.y;
const uint num_tiles = TILE_META[1];
if (tid == 0u && threadgroup_position_in_grid.x == 0u && tile_idx == 0u) {
  SYNC_OUT[0] = num_tiles;
}
if (n0 >= N_OUT || tile_idx >= num_tiles) return;

const uint4 td = ((const device uint4*)TILES)[tile_idx];
const uint ex = td.x;
const uint p0 = td.y;
const int cnt = int(td.z);
if (cnt <= 0) return;

device atomic_int* y_acc_buf = (device atomic_int*)Y_IN;
device atomic_int* y_hi_buf = (device atomic_int*)Y_HI_IN;
device atomic_uint* y_ovf_buf = (device atomic_uint*)Y_OVF_IN;
device atomic_uint* y_row_ovf_buf = (device atomic_uint*)Y_ROW_OVF_IN;

const size_t xs_rows = size_t(ACT_S_shape[1]);
const int m_rows = int(SORTED_PAIR_shape[0]) / TOPK;

const uint r_w = tid >> 1; // 0..127
const uint c_w = tid & 1u; // 0..1
const size_t w_row_idx = size_t(ex) * size_t(N_OUT) + size_t(n0 + int(r_w));
const device uint4* wsrc_u4 = (const device uint4*)(W_DN_Q + w_row_idx * size_t(K_IN / 2)) + size_t(c_w);
const device ulong* wm = ((const device ulong*)W_DN_M) + w_row_idx * size_t(KG);
const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(KG);

#define H4_M33_DECODE_16(PW_, M4_, DST_U4_)                                    \
  do {                                                                         \
    constant int8_t* row_ = HINT4_LUT_G16 + ((M4_) << 4);                      \
    (DST_U4_) = uint4(                                                         \
        hint4_decode_lut_word(row_, (PW_).x),                                  \
        hint4_decode_lut_word(row_, (PW_).x >> 16),                            \
        hint4_decode_lut_word(row_, (PW_).y),                                  \
        hint4_decode_lut_word(row_, (PW_).y >> 16));                           \
  } while (0)

#define H4_M33_DOT16_I8_I32(A_, B_, ACC_)                                      \
  do {                                                                         \
    const char4 a0_ = as_type<char4>((A_).x), b0_ = as_type<char4>((B_).x);    \
    const char4 a1_ = as_type<char4>((A_).y), b1_ = as_type<char4>((B_).y);    \
    const char4 a2_ = as_type<char4>((A_).z), b2_ = as_type<char4>((B_).z);    \
    const char4 a3_ = as_type<char4>((A_).w), b3_ = as_type<char4>((B_).w);    \
    (ACC_) += (int(a0_.x) * int(b0_.x) + int(a0_.y) * int(b0_.y)               \
             + int(a0_.z) * int(b0_.z) + int(a0_.w) * int(b0_.w))              \
            + (int(a1_.x) * int(b1_.x) + int(a1_.y) * int(b1_.y)               \
             + int(a1_.z) * int(b1_.z) + int(a1_.w) * int(b1_.w))              \
            + (int(a2_.x) * int(b2_.x) + int(a2_.y) * int(b2_.y)               \
             + int(a2_.z) * int(b2_.z) + int(a2_.w) * int(b2_.w))              \
            + (int(a3_.x) * int(b3_.x) + int(a3_.y) * int(b3_.y)               \
             + int(a3_.z) * int(b3_.z) + int(a3_.w) * int(b3_.w));             \
  } while (0)

#define H4_M33_SHUF_U2(V_, OUT_)                                               \
  do {                                                                         \
    (OUT_) = uint2(simd_shuffle_xor((V_).x, ushort(1)),                        \
                   simd_shuffle_xor((V_).y, ushort(1)));                       \
  } while (0)

// Optional D4 cold-expert 1-barrier INT8 SIMT fast-path (0-ULP bit-identical to NAX!).
if constexpr (SIMT_MAX_CNT > 0 && K_IN <= 1024) {
  if (cnt <= SIMT_MAX_CNT) {
    constexpr int N_U4_ROW = K_IN / 16;
    const int tot_u4 = cnt * N_U4_ROW;
    for (int idx = int(tid); idx < tot_u4; idx += int(NT)) {
      const int rr = idx / N_U4_ROW;
      const int cc = idx - rr * N_U4_ROW;
      *(threadgroup uint4*)(&smem33.simt.x_s[size_t(rr) * size_t(K_IN) + size_t(cc) * 16u]) =
          *(const device uint4*)(ACT_Q + size_t(p0 + uint(rr)) * size_t(K_IN) + size_t(cc) * 16u);
    }
    if (int(tid) < cnt) {
      const uint orig_pair = SORTED_PAIR[p0 + tid];
      smem33.simt.tok_s[tid] = int(orig_pair / uint(TOPK));
      smem33.simt.wt_s[tid] = float(SCORES[orig_pair]);
      for (int g = 0; g < KG; ++g) {
        smem33.simt.xs_s[g * 4 + int(tid)] = ACT_S[size_t(g) * xs_rows + size_t(p0 + tid)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < KG; ++g) {
      const ulong m64 = wm[size_t(g)];
      int dot_s[4] = {0, 0, 0, 0};
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const uint4 pw = wsrc_u4[size_t(g * 4 + p) * 2u];
        uint4 wr0, wr1;
        decode_hint4_g16_32_from_u64(pw, m64, (uint(p) << 1) | c_w, wr0, wr1);
        const int k_off = g * 256 + p * 64 + int(c_w) * 32;
        for (int rr = 0; rr < cnt; ++rr) {
          const threadgroup uint4* xp = (const threadgroup uint4*)(&smem33.simt.x_s[size_t(rr) * size_t(K_IN) + size_t(k_off)]);
          H4_M33_DOT16_I8_I32(wr0, xp[0], dot_s[rr]);
          H4_M33_DOT16_I8_I32(wr1, xp[1], dot_s[rr]);
        }
      }
      for (int rr = 0; rr < cnt; ++rr) {
        dot_s[rr] += simd_shuffle_xor(dot_s[rr], ushort(1));
      }
      if (c_w == 0u) {
        const float ws_r = WS_DN[ws_base + size_t(r_w) * size_t(KG) + size_t(g)];
        for (int rr = 0; rr < cnt; ++rr) {
          const float sc = smem33.simt.xs_s[g * 4 + rr] * ws_r;
          acc_s[rr] = (g == 0) ? (float(dot_s[rr]) * sc) : metal::fma(float(dot_s[rr]), sc, acc_s[rr]);
        }
      }
    }

    for (int rr = 0; rr < cnt; ++rr) {
      const int tok = smem33.simt.tok_s[rr];
      const float w_row = smem33.simt.wt_s[rr];
      if (tok >= 0 && tok < m_rows) {
        const float fv = (c_w == 0u) ? (acc_s[rr] * w_row) : 0.0f;
        const bool is_ovf = (c_w == 0u) && !(metal::abs(fv) < 32.0f);
        const size_t y_idx = size_t(tok) * size_t(N_OUT) + size_t(n0 + int(r_w));
        if (!simd_any(is_ovf)) {
          if (c_w == 0u) {
            atomic_fetch_add_explicit(&y_acc_buf[y_idx], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
          }
        } else if (c_w == 0u) {
          if (metal::abs(fv) < 32.0f) {
            atomic_fetch_add_explicit(&y_acc_buf[y_idx], int(metal::rint(fv * 4194304.0f)), memory_order_relaxed);
          } else {
            const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
            const int hi = int(metal::trunc(fc * 0.03125f));
            const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
            atomic_fetch_add_explicit(&y_acc_buf[y_idx], lo, memory_order_relaxed);
            atomic_fetch_add_explicit(&y_hi_buf[y_idx], hi, memory_order_relaxed);
            atomic_store_explicit(&y_ovf_buf[0], 1u, memory_order_relaxed);
            atomic_fetch_or_explicit(&y_row_ovf_buf[uint(tok) >> 5u], 1u << (uint(tok) & 31u), memory_order_relaxed);
          }
        }
      }
    }
    return;
  }
}

const bool two_steps = (MAX_MSTEPS_T == 2) && (cnt > BM_STEP);
const int cnt0 = metal::min(cnt, BM_STEP);
const int cnt1 = two_steps ? (cnt - BM_STEP) : 0;

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX0(
    (device int8_t*)ACT_Q + size_t(p0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, cnt0),
    array<int32_t, 2>({1, K_IN}));

using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
w_tensor sW0(&smem33.w_tg[0][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
w_tensor sW1(&smem33.w_tg[1][0], extents<int, BK, BN>(), array<int, 2>({1, BK}));

constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;

auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX0.template slice<BK, BM_STEP>(0, 0)), w_tensor, int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

#define H4_M33_SCATTER_8ROWS(P_ROWS_, META_OFF_, H_IDX_, C_T_, ACC_)                               \
  do {                                                                                             \
    if (hfull) {                                                                                   \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                                  \
        const int r_ = r_c_ - OT_ROWS * (H_IDX_);                                                  \
        if (r_ >= 0 && r_ < OT_ROWS) smem33.epi.ot[r_][n_c_] = (ACC_)[i_];                         \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                             \
        const int r_ = r_c_ - OT_ROWS * (H_IDX_);                                                  \
        if (r_ >= 0 && r_ < OT_ROWS) smem33.epi.ot[r_][n_c_] = (ACC_)[i_];                         \
      }                                                                                            \
    }                                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
    const int row_ = OT_ROWS * (H_IDX_) + int(sgid);                                               \
    if (row_ < (P_ROWS_)) {                                                                        \
      const int tok_ = smem33.epi.tok_t[(META_OFF_) + row_];                                       \
      const float w_row_ = smem33.epi.wt_t[(META_OFF_) + row_];                                    \
      if (tok_ >= 0 && tok_ < m_rows) {                                                            \
        const size_t y_base_ = size_t(tok_) * size_t(N_OUT) + size_t(n0);                          \
        const threadgroup float* ot_row_ = &smem33.epi.ot[sgid][int(lane)];                        \
        device atomic_int* y_ptr_ = &y_acc_buf[y_base_ + size_t(lane)];                            \
        float vals_[4];                                                                            \
        bool any_ovf_ = false;                                                                     \
        _Pragma("clang loop unroll(full)")                                                         \
        for (int c_ = 0; c_ < 4; ++c_) {                                                           \
          vals_[c_] = ot_row_[c_ * 32] * w_row_;                                                   \
          if (!hover && !(metal::abs(vals_[c_]) < 32.0f)) any_ovf_ = true;                         \
        }                                                                                          \
        if (!simd_any(any_ovf_)) {                                                                 \
          if (!hover) {                                                                            \
            _Pragma("clang loop unroll(full)")                                                     \
            for (int c_ = 0; c_ < 4; ++c_) {                                                       \
              atomic_fetch_add_explicit(&y_ptr_[c_ * 32], int(metal::rint(vals_[c_] * 4194304.0f)), memory_order_relaxed); \
            }                                                                                      \
          }                                                                                        \
        } else if (!hover) {                                                                       \
          bool row_hit_ = false;                                                                   \
          _Pragma("clang loop unroll(full)")                                                       \
          for (int c_ = 0; c_ < 4; ++c_) {                                                         \
            const float fv_ = vals_[c_];                                                           \
            if (metal::abs(fv_) < 32.0f) {                                                         \
              atomic_fetch_add_explicit(&y_ptr_[c_ * 32], int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed); \
            } else {                                                                               \
              const size_t y_idx_ = y_base_ + size_t(c_ * 32 + int(lane));                         \
              const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                  \
              const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                   \
              const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));           \
              atomic_fetch_add_explicit(&y_ptr_[c_ * 32], lo_, memory_order_relaxed);              \
              atomic_fetch_add_explicit(&y_hi_buf[y_idx_], hi_, memory_order_relaxed);             \
              row_hit_ = true;                                                                     \
            }                                                                                      \
          }                                                                                        \
          if (row_hit_) {                                                                          \
            atomic_store_explicit(&y_ovf_buf[0], 1u, memory_order_relaxed);                        \
            atomic_fetch_or_explicit(&y_row_ovf_buf[uint(tok_) >> 5u], 1u << (uint(tok_) & 31u), memory_order_relaxed); \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// Prologue: load pair 0 (slices 0 & 1 coalesced 32 B/row), decode slice 0 into smem33.w_tg[0].
ulong m64_cur = wm[0];
uint4 pw_cur = wsrc_u4[0];
{
  uint2 peer_e;
  H4_M33_SHUF_U2(pw_cur.zw, peer_e);
  const uint2 pw0 = (c_w == 0u) ? pw_cur.xy : peer_e;
  const uint m4 = uint((m64_cur >> (c_w * 4u)) & 0xFul);
  uint4 wr0;
  H4_M33_DECODE_16(pw0, m4, wr0);
  *(threadgroup uint4*)(&smem33.w_tg[0][r_w * 32u + c_w * 16u]) = wr0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (MAX_MSTEPS_T == 1 || !two_steps) {
  float acc0[CAP];
  for (int g = 0; g < KG; ++g) {
    #pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
      const int sl_e = g * 8 + p * 2;
      const bool has_nxt_pair = (p < 3) || (g + 1 < KG);

      uint4 pw_nxt = uint4(0u);
      ulong m64_nxt = m64_cur;
      if (has_nxt_pair) {
        pw_nxt = wsrc_u4[size_t(g * 4 + p + 1) * 2u];
        if (p == 3) m64_nxt = wm[size_t(g + 1)];
      }

      auto sa0_e = tX0.template slice<BK, BM_STEP>(sl_e * BK, 0);
      if (p == 0) op_m.run(sa0_e, sW0, cT0);
      else        op_a.run(sa0_e, sW0, cT0);

      {
        uint2 peer_o;
        H4_M33_SHUF_U2(pw_cur.xy, peer_o);
        const uint2 pw_o = (c_w == 0u) ? peer_o : pw_cur.zw;
        const uint st16_o = (uint(p * 2 + 1) << 1) | c_w;
        const uint m4_o = uint((m64_cur >> (st16_o * 4u)) & 0xFul);
        uint4 wr_o;
        H4_M33_DECODE_16(pw_o, m4_o, wr_o);
        *(threadgroup uint4*)(&smem33.w_tg[1][r_w * 32u + c_w * 16u]) = wr_o;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto sa0_o = tX0.template slice<BK, BM_STEP>((sl_e + 1) * BK, 0);
      op_a.run(sa0_o, sW1, cT0);

      if (has_nxt_pair) {
        uint2 peer_en;
        H4_M33_SHUF_U2(pw_nxt.zw, peer_en);
        const uint2 pw_en = (c_w == 0u) ? pw_nxt.xy : peer_en;
        const uint st16_en = (uint(((p + 1) & 3) * 2) << 1) | c_w;
        const uint m4_en = uint((m64_nxt >> (st16_en * 4u)) & 0xFul);
        uint4 wr_en;
        H4_M33_DECODE_16(pw_en, m4_en, wr_en);
        *(threadgroup uint4*)(&smem33.w_tg[0][r_w * 32u + c_w * 16u]) = wr_en;
        pw_cur = pw_nxt;
        m64_cur = m64_nxt;
      }

      if (p == 3) {
        const size_t xs0_g_off = size_t(g) * xs_rows + size_t(p0);
        const size_t ws_g_off = ws_base + size_t(g);
        if (g == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(metal::min(r_c, cnt0 - 1))] * ws_r);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(metal::min(r_c, cnt0 - 1))] * ws_r);
            }
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(metal::min(r_c, cnt0 - 1))] * ws_r, acc0[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(metal::min(r_c, cnt0 - 1))] * ws_r, acc0[i]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (int(tid) < cnt0) {
    const uint orig_pair = SORTED_PAIR[p0 + tid];
    smem33.epi.tok_t[tid] = int(orig_pair / uint(TOPK));
    smem33.epi.wt_t[tid] = float(SCORES[orig_pair]);
  }
  H4_M33_SCATTER_8ROWS(cnt0, 0, 0, cT0, acc0);
  if (cnt0 > OT_ROWS) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    H4_M33_SCATTER_8ROWS(cnt0, 0, 1, cT0, acc0);
  }
} else if constexpr (MAX_MSTEPS_T == 2) {
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX1(
      (device int8_t*)ACT_Q + size_t(p0 + uint(BM_STEP)) * size_t(K_IN),
      dextents<int32_t, 2>(K_IN, cnt1),
      array<int32_t, 2>({1, K_IN}));
  auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX1.template slice<BK, BM_STEP>(0, 0)), w_tensor, int>();
  hover = hover || (short(cT1.get_capacity()) > CAP);
  float acc0[CAP];
  float acc1[CAP];

  for (int g = 0; g < KG; ++g) {
    #pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
      const int sl_e = g * 8 + p * 2;
      const bool has_nxt_pair = (p < 3) || (g + 1 < KG);

      uint4 pw_nxt = uint4(0u);
      ulong m64_nxt = m64_cur;
      if (has_nxt_pair) {
        pw_nxt = wsrc_u4[size_t(g * 4 + p + 1) * 2u];
        if (p == 3) m64_nxt = wm[size_t(g + 1)];
      }

      auto sa0_e = tX0.template slice<BK, BM_STEP>(sl_e * BK, 0);
      auto sa1_e = tX1.template slice<BK, BM_STEP>(sl_e * BK, 0);
      if (p == 0) { op_m.run(sa0_e, sW0, cT0); op_m.run(sa1_e, sW0, cT1); }
      else        { op_a.run(sa0_e, sW0, cT0); op_a.run(sa1_e, sW0, cT1); }

      {
        uint2 peer_o;
        H4_M33_SHUF_U2(pw_cur.xy, peer_o);
        const uint2 pw_o = (c_w == 0u) ? peer_o : pw_cur.zw;
        const uint st16_o = (uint(p * 2 + 1) << 1) | c_w;
        const uint m4_o = uint((m64_cur >> (st16_o * 4u)) & 0xFul);
        uint4 wr_o;
        H4_M33_DECODE_16(pw_o, m4_o, wr_o);
        *(threadgroup uint4*)(&smem33.w_tg[1][r_w * 32u + c_w * 16u]) = wr_o;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto sa0_o = tX0.template slice<BK, BM_STEP>((sl_e + 1) * BK, 0);
      auto sa1_o = tX1.template slice<BK, BM_STEP>((sl_e + 1) * BK, 0);
      op_a.run(sa0_o, sW1, cT0);
      op_a.run(sa1_o, sW1, cT1);

      if (has_nxt_pair) {
        uint2 peer_en;
        H4_M33_SHUF_U2(pw_nxt.zw, peer_en);
        const uint2 pw_en = (c_w == 0u) ? pw_nxt.xy : peer_en;
        const uint st16_en = (uint(((p + 1) & 3) * 2) << 1) | c_w;
        const uint m4_en = uint((m64_nxt >> (st16_en * 4u)) & 0xFul);
        uint4 wr_en;
        H4_M33_DECODE_16(pw_en, m4_en, wr_en);
        *(threadgroup uint4*)(&smem33.w_tg[0][r_w * 32u + c_w * 16u]) = wr_en;
        pw_cur = pw_nxt;
        m64_cur = m64_nxt;
      }

      if (p == 3) {
        const size_t xs0_g_off = size_t(g) * xs_rows + size_t(p0);
        const size_t xs1_g_off = size_t(g) * xs_rows + size_t(p0 + uint(BM_STEP));
        const size_t ws_g_off = ws_base + size_t(g);
        if (g == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(r_c)] * ws_r);
              acc1[i] = float(cT1[i]) * (ACT_S[xs1_g_off + size_t(metal::min(r_c, cnt1 - 1))] * ws_r);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(r_c)] * ws_r);
              acc1[i] = float(cT1[i]) * (ACT_S[xs1_g_off + size_t(metal::min(r_c, cnt1 - 1))] * ws_r);
            }
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(r_c)] * ws_r, acc0[i]);
              acc1[i] = metal::fma(float(cT1[i]), ACT_S[xs1_g_off + size_t(metal::min(r_c, cnt1 - 1))] * ws_r, acc1[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
              const float ws_r = WS_DN[ws_g_off + size_t(n_c) * size_t(KG)];
              acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(r_c)] * ws_r, acc0[i]);
              acc1[i] = metal::fma(float(cT1[i]), ACT_S[xs1_g_off + size_t(metal::min(r_c, cnt1 - 1))] * ws_r, acc1[i]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (int(tid) < cnt) {
    const uint orig_pair = SORTED_PAIR[p0 + tid];
    smem33.epi.tok_t[tid] = int(orig_pair / uint(TOPK));
    smem33.epi.wt_t[tid] = float(SCORES[orig_pair]);
  }
  H4_M33_SCATTER_8ROWS(BM_STEP, 0, 0, cT0, acc0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H4_M33_SCATTER_8ROWS(BM_STEP, 0, 1, cT0, acc0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H4_M33_SCATTER_8ROWS(cnt1, BM_STEP, 0, cT1, acc1);
  if (cnt1 > OT_ROWS) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    H4_M33_SCATTER_8ROWS(cnt1, BM_STEP, 1, cT1, acc1);
  }
}

#undef H4_M33_SCATTER_8ROWS
#undef H4_M33_SHUF_U2
#undef H4_M33_DOT16_I8_I32
#undef H4_M33_DECODE_16

#elif HINT4_MOE_MODE == 34

// Big Swing #1B M=1..8 (P<=64) 0 B SMEM Self-Grouped HINT4L Stage-1 + 1.00x HINT8 Shared Gate+Up -> Y1_ALL[P+M, 2*INTER].
// Grid/TG: (32, ceil(N / 8) * 4, P + 1) / (32, 4, 1) -> NSG=4, ROWS_SG=2, 32 SGs/core!
//   - z < P:  64-bit simd_ballot over INDS[0..P-1]; leader (z == ctz64(mask64)) reads HINT4L W_gu[ex] 1.00x via
//             constant-cache HINT4_LUT_G16_F32 and dots all p in mask64 -> Y[p, n0..n1].
//   - z == P: reads HINT8 B256F W_SGU [N, K] i8 + WS_SGU [K/256, N] f32 1.00x across all tok=0..M-1 -> Y[P+tok, n0..n1].
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 34 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(K >= 256 && (K % 256) == 0, "HINT4_MOE_MODE 34 requires K multiple of 256");
static_assert(M_TOK >= 1 && M_TOK <= 8, "HINT4_MOE_MODE 34 requires 1 <= M_TOK <= 8");
static_assert(TOTAL_PAIRS >= 1 && TOTAL_PAIRS <= 64, "HINT4_MOE_MODE 34 requires 1 <= TOTAL_PAIRS <= 64");

const uint lane = thread_index_in_simdgroup;
const int n0 = int(thread_position_in_grid.y) * 2;
if (n0 >= N) return;
const bool has_n1 = (n0 + 1 < N);
const uint z = thread_position_in_grid.z;
constexpr int NB = K / 256;

if (z == uint(TOTAL_PAIRS)) {
  // Shared Gate+Up (HINT8 B256F: W_SGU [N, K] i8, WS_SGU [K/256, N] f32), read EXACTLY 1.00x across all M_TOK tokens.
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const device int8_t* w_srow0 = W_SGU + size_t(n0) * size_t(K);
  const device int8_t* w_srow1 = has_n1 ? (w_srow0 + size_t(K)) : w_srow0;
  float s_acc0[M_TOK];
  float s_acc1[M_TOK];
  #pragma clang loop unroll(full)
  for (int tok = 0; tok < M_TOK; ++tok) {
    s_acc0[tok] = 0.0f;
    s_acc1[tok] = 0.0f;
  }
  for (int g_s = int(half_sg); g_s < NB; g_s += 2) {
    const uint k0_s = uint(g_s) * 256u + sub * 16u;
    const uint4 wq0 = *(const device uint4*)(w_srow0 + k0_s);
    const uint4 wq1 = has_n1 ? *(const device uint4*)(w_srow1 + k0_s) : uint4(0u);
    const float ws_s0 = WS_SGU[size_t(g_s) * size_t(N) + size_t(n0)];
    const float ws_s1 = has_n1 ? WS_SGU[size_t(g_s) * size_t(N) + size_t(n0 + 1)] : 0.0f;
    const float4 w00 = float4(as_type<char4>(wq0.x));
    const float4 w01 = float4(as_type<char4>(wq0.y));
    const float4 w02 = float4(as_type<char4>(wq0.z));
    const float4 w03 = float4(as_type<char4>(wq0.w));
    const float4 w10 = has_n1 ? float4(as_type<char4>(wq1.x)) : float4(0.0f);
    const float4 w11 = has_n1 ? float4(as_type<char4>(wq1.y)) : float4(0.0f);
    const float4 w12 = has_n1 ? float4(as_type<char4>(wq1.z)) : float4(0.0f);
    const float4 w13 = has_n1 ? float4(as_type<char4>(wq1.w)) : float4(0.0f);
    #pragma clang loop unroll(full)
    for (int tok = 0; tok < M_TOK; ++tok) {
      float4 x0, x1, x2, x3;
      h4_load_x16_dev(X_ROT + size_t(tok) * size_t(K) + k0_s, x0, x1, x2, x3);
      s_acc0[tok] = metal::fma(h4_dot16_wregs_f32(w00, w01, w02, w03, x0, x1, x2, x3), ws_s0, s_acc0[tok]);
      if (has_n1) {
        s_acc1[tok] = metal::fma(h4_dot16_wregs_f32(w10, w11, w12, w13, x0, x1, x2, x3), ws_s1, s_acc1[tok]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int tok = 0; tok < M_TOK; ++tok) {
    const float tot0 = simd_sum(s_acc0[tok]);
    const float tot1 = has_n1 ? simd_sum(s_acc1[tok]) : 0.0f;
    if (lane == 0u) {
      const size_t y_base = size_t(TOTAL_PAIRS + tok) * size_t(N) + size_t(n0);
      Y[y_base] = T(tot0);
      if (has_n1) Y[y_base + 1u] = T(tot1);
    }
  }
  return;
}
if (z > uint(TOTAL_PAIRS)) return;

// Routed Gate+Up (HINT4L self-grouped via 64-bit simd_ballot): leader reads W[ex_me] EXACTLY 1.00x!
const uint e_lo = (lane < uint(TOTAL_PAIRS)) ? uint(INDS[lane]) : 0xFFFFFFFFu;
const uint e_hi = ((lane + 32u) < uint(TOTAL_PAIRS)) ? uint(INDS[lane + 32u]) : 0xFFFFFFFFu;
const uint ex_me = uint(INDS[z]);
const ulong mask64 = ulong(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot((lane < uint(TOTAL_PAIRS)) && (e_lo == ex_me))))
                   | (ulong(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(((lane + 32u) < uint(TOTAL_PAIRS)) && (e_hi == ex_me)))) << 32);
if (z != uint(metal::ctz(mask64))) return;

const size_t row_idx0 = size_t(ex_me) * size_t(N) + size_t(n0);
const device uchar* w_row0 = W + row_idx0 * size_t(K / 2);
const device uchar* w_row1 = has_n1 ? (w_row0 + size_t(K / 2)) : w_row0;
const size_t ms_base0 = row_idx0 * size_t(NB);
const size_t ms_base1 = ms_base0 + size_t(NB);

#define H4_M34_RUN_BATCH(MAX_G_)                                                                   \
  do {                                                                                             \
    float acc0_[(MAX_G_)];                                                                         \
    float acc1_[(MAX_G_)];                                                                         \
    _Pragma("clang loop unroll(full)")                                                             \
    for (int j_ = 0; j_ < (MAX_G_); ++j_) { acc0_[j_] = 0.0f; acc1_[j_] = 0.0f; }                  \
    if constexpr (NB >= 4) {                                                                       \
      constexpr int NB4_ = NB & ~3;                                                                \
      const uint blk4_ = lane >> 3;                                                                \
      const uint chunk32_ = lane & 7u;                                                             \
      const uint w_lane_off_ = blk4_ * 128u + chunk32_ * 16u;                                      \
      const uint x_lane_off_ = blk4_ * 256u + chunk32_ * 32u;                                      \
      const uint m_sh0_ = chunk32_ * 8u;                                                           \
      const uint m_sh1_ = m_sh0_ + 4u;                                                             \
      for (int g0_ = 0; g0_ < NB4_; g0_ += 4) {                                                    \
        const size_t g_i0_ = ms_base0 + size_t(g0_) + size_t(blk4_);                               \
        const size_t g_i1_ = ms_base1 + size_t(g0_) + size_t(blk4_);                               \
        const uint4 pw0_ = *(const device uint4*)(w_row0 + size_t(g0_) * 128u + w_lane_off_);      \
        const uint4 pw1_ = has_n1 ? *(const device uint4*)(w_row1 + size_t(g0_) * 128u + w_lane_off_) : uint4(0u); \
        const ulong m64_0_ = ulong(MS[g_i0_]);                                                     \
        const ulong m64_1_ = has_n1 ? ulong(MS[g_i1_]) : 0ul;                                      \
        const float ws0_ = WS[g_i0_];                                                              \
        const float ws1_ = has_n1 ? WS[g_i1_] : 0.0f;                                              \
        const size_t x_off0_ = size_t(g0_) * 256u + x_lane_off_;                                   \
        float4 w00_, w01_, w02_, w03_, w10_, w11_, w12_, w13_;                                     \
        h4_decode16_const_f32(pw0_.xy, uint((m64_0_ >> m_sh0_) & 0xFul), w00_, w01_, w02_, w03_);  \
        if (has_n1) h4_decode16_const_f32(pw1_.xy, uint((m64_1_ >> m_sh0_) & 0xFul), w10_, w11_, w12_, w13_); \
        _Pragma("clang loop unroll(full)")                                                         \
        for (int j_ = 0; j_ < (MAX_G_); ++j_) {                                                    \
          if (j_ < n_grp) {                                                                        \
            float4 x0_, x1_, x2_, x3_;                                                             \
            h4_load_x16_dev(X_ROT + size_t(t_list[j_]) * size_t(K) + x_off0_, x0_, x1_, x2_, x3_); \
            acc0_[j_] = metal::fma(h4_dot16_wregs_f32(w00_, w01_, w02_, w03_, x0_, x1_, x2_, x3_), ws0_, acc0_[j_]); \
            if (has_n1) acc1_[j_] = metal::fma(h4_dot16_wregs_f32(w10_, w11_, w12_, w13_, x0_, x1_, x2_, x3_), ws1_, acc1_[j_]); \
          }                                                                                        \
        }                                                                                          \
        h4_decode16_const_f32(pw0_.zw, uint((m64_0_ >> m_sh1_) & 0xFul), w00_, w01_, w02_, w03_);  \
        if (has_n1) h4_decode16_const_f32(pw1_.zw, uint((m64_1_ >> m_sh1_) & 0xFul), w10_, w11_, w12_, w13_); \
        _Pragma("clang loop unroll(full)")                                                         \
        for (int j_ = 0; j_ < (MAX_G_); ++j_) {                                                    \
          if (j_ < n_grp) {                                                                        \
            float4 x0_, x1_, x2_, x3_;                                                             \
            h4_load_x16_dev(X_ROT + size_t(t_list[j_]) * size_t(K) + x_off0_ + 16u, x0_, x1_, x2_, x3_); \
            acc0_[j_] = metal::fma(h4_dot16_wregs_f32(w00_, w01_, w02_, w03_, x0_, x1_, x2_, x3_), ws0_, acc0_[j_]); \
            if (has_n1) acc1_[j_] = metal::fma(h4_dot16_wregs_f32(w10_, w11_, w12_, w13_, x0_, x1_, x2_, x3_), ws1_, acc1_[j_]); \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      if constexpr ((NB & 3) != 0) {                                                               \
        const int g_tail_ = NB4_ + int(blk4_);                                                     \
        if (g_tail_ < NB) {                                                                        \
          const uint4 pw0_ = *(const device uint4*)(w_row0 + size_t(NB4_) * 128u + w_lane_off_);   \
          const uint4 pw1_ = has_n1 ? *(const device uint4*)(w_row1 + size_t(NB4_) * 128u + w_lane_off_) : uint4(0u); \
          const ulong m64_0_ = ulong(MS[ms_base0 + size_t(g_tail_)]);                              \
          const ulong m64_1_ = has_n1 ? ulong(MS[ms_base1 + size_t(g_tail_)]) : 0ul;               \
          const float ws0_ = WS[ms_base0 + size_t(g_tail_)];                                       \
          const float ws1_ = has_n1 ? WS[ms_base1 + size_t(g_tail_)] : 0.0f;                       \
          const size_t x_off0_ = size_t(NB4_) * 256u + x_lane_off_;                                \
          float4 w00_, w01_, w02_, w03_, w10_, w11_, w12_, w13_;                                   \
          h4_decode16_const_f32(pw0_.xy, uint((m64_0_ >> m_sh0_) & 0xFul), w00_, w01_, w02_, w03_); \
          if (has_n1) h4_decode16_const_f32(pw1_.xy, uint((m64_1_ >> m_sh0_) & 0xFul), w10_, w11_, w12_, w13_); \
          _Pragma("clang loop unroll(full)")                                                       \
          for (int j_ = 0; j_ < (MAX_G_); ++j_) {                                                  \
            if (j_ < n_grp) {                                                                      \
              float4 x0_, x1_, x2_, x3_;                                                           \
              h4_load_x16_dev(X_ROT + size_t(t_list[j_]) * size_t(K) + x_off0_, x0_, x1_, x2_, x3_); \
              acc0_[j_] = metal::fma(h4_dot16_wregs_f32(w00_, w01_, w02_, w03_, x0_, x1_, x2_, x3_), ws0_, acc0_[j_]); \
              if (has_n1) acc1_[j_] = metal::fma(h4_dot16_wregs_f32(w10_, w11_, w12_, w13_, x0_, x1_, x2_, x3_), ws1_, acc1_[j_]); \
            }                                                                                      \
          }                                                                                        \
          h4_decode16_const_f32(pw0_.zw, uint((m64_0_ >> m_sh1_) & 0xFul), w00_, w01_, w02_, w03_); \
          if (has_n1) h4_decode16_const_f32(pw1_.zw, uint((m64_1_ >> m_sh1_) & 0xFul), w10_, w11_, w12_, w13_); \
          _Pragma("clang loop unroll(full)")                                                       \
          for (int j_ = 0; j_ < (MAX_G_); ++j_) {                                                  \
            if (j_ < n_grp) {                                                                      \
              float4 x0_, x1_, x2_, x3_;                                                           \
              h4_load_x16_dev(X_ROT + size_t(t_list[j_]) * size_t(K) + x_off0_ + 16u, x0_, x1_, x2_, x3_); \
              acc0_[j_] = metal::fma(h4_dot16_wregs_f32(w00_, w01_, w02_, w03_, x0_, x1_, x2_, x3_), ws0_, acc0_[j_]); \
              if (has_n1) acc1_[j_] = metal::fma(h4_dot16_wregs_f32(w10_, w11_, w12_, w13_, x0_, x1_, x2_, x3_), ws1_, acc1_[j_]); \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    } else {                                                                                       \
      const uint half_sg_ = lane >> 4;                                                             \
      const uint sub_ = lane & 15u;                                                                \
      for (int g_ = int(half_sg_); g_ < NB; g_ += 2) {                                             \
        const uint k0_ = uint(g_) * 256u + sub_ * 16u;                                             \
        const uint2 pw0_ = *(const device uint2*)(w_row0 + (k0_ >> 1));                            \
        const uint2 pw1_ = has_n1 ? *(const device uint2*)(w_row1 + (k0_ >> 1)) : uint2(0u);       \
        const ulong m64_0_ = ulong(MS[ms_base0 + size_t(g_)]);                                     \
        const ulong m64_1_ = has_n1 ? ulong(MS[ms_base1 + size_t(g_)]) : 0ul;                      \
        const float ws0_ = WS[ms_base0 + size_t(g_)];                                              \
        const float ws1_ = has_n1 ? WS[ms_base1 + size_t(g_)] : 0.0f;                              \
        float4 w00_, w01_, w02_, w03_, w10_, w11_, w12_, w13_;                                     \
        h4_decode16_const_f32(pw0_, uint((m64_0_ >> (sub_ * 4u)) & 0xFul), w00_, w01_, w02_, w03_); \
        if (has_n1) h4_decode16_const_f32(pw1_, uint((m64_1_ >> (sub_ * 4u)) & 0xFul), w10_, w11_, w12_, w13_); \
        _Pragma("clang loop unroll(full)")                                                         \
        for (int j_ = 0; j_ < (MAX_G_); ++j_) {                                                    \
          if (j_ < n_grp) {                                                                        \
            float4 x0_, x1_, x2_, x3_;                                                             \
            h4_load_x16_dev(X_ROT + size_t(t_list[j_]) * size_t(K) + k0_, x0_, x1_, x2_, x3_);     \
            acc0_[j_] = metal::fma(h4_dot16_wregs_f32(w00_, w01_, w02_, w03_, x0_, x1_, x2_, x3_), ws0_, acc0_[j_]); \
            if (has_n1) acc1_[j_] = metal::fma(h4_dot16_wregs_f32(w10_, w11_, w12_, w13_, x0_, x1_, x2_, x3_), ws1_, acc1_[j_]); \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
    _Pragma("clang loop unroll(full)")                                                             \
    for (int j_ = 0; j_ < (MAX_G_); ++j_) {                                                        \
      if (j_ < n_grp) {                                                                            \
        const float tot0_ = simd_sum(acc0_[j_]);                                                   \
        const float tot1_ = has_n1 ? simd_sum(acc1_[j_]) : 0.0f;                                   \
        if (lane == 0u) {                                                                          \
          const size_t y_base_ = size_t(p_list[j_]) * size_t(N) + size_t(n0);                      \
          Y[y_base_] = T(tot0_);                                                                   \
          if (has_n1) Y[y_base_ + 1u] = T(tot1_);                                                  \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

ulong rem = mask64;
while (rem != 0ul) {
  uint p_list[8];
  uint t_list[8];
  int n_grp = 0;
  while (rem != 0ul && n_grp < 8) {
    const uint p_idx = uint(metal::ctz(rem));
    p_list[n_grp] = p_idx;
    t_list[n_grp] = p_idx / uint(K_TOP);
    ++n_grp;
    rem &= (rem - 1ul);
  }
  if (n_grp == 1) {
    const device XT* x_ptr = X_ROT + size_t(t_list[0]) * size_t(K);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if constexpr (NB >= 4) {
      constexpr int NB4 = NB & ~3;
      const uint blk4 = lane >> 3;
      const uint chunk32 = lane & 7u;
      const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
      const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
      const uint m_sh0 = chunk32 * 8u;
      const uint m_sh1 = m_sh0 + 4u;
      uint4 pw0_cur = *(const device uint4*)(w_row0 + w_lane_off);
      uint4 pw1_cur = has_n1 ? *(const device uint4*)(w_row1 + w_lane_off) : uint4(0u);
      ulong m64_0_cur = ulong(MS[ms_base0 + size_t(blk4)]);
      ulong m64_1_cur = has_n1 ? ulong(MS[ms_base1 + size_t(blk4)]) : 0ul;
      float ws0_cur = WS[ms_base0 + size_t(blk4)];
      float ws1_cur = has_n1 ? WS[ms_base1 + size_t(blk4)] : 0.0f;
      for (int g0 = 0; g0 < NB4; g0 += 4) {
        uint4 pw0_nxt = uint4(0u), pw1_nxt = uint4(0u);
        ulong m64_0_nxt = 0ul, m64_1_nxt = 0ul;
        float ws0_nxt = 0.0f, ws1_nxt = 0.0f;
        if (g0 + 4 < NB4) {
          const size_t g_nxt0 = ms_base0 + size_t(g0 + 4) + size_t(blk4);
          const size_t g_nxt1 = ms_base1 + size_t(g0 + 4) + size_t(blk4);
          pw0_nxt = *(const device uint4*)(w_row0 + size_t(g0 + 4) * 128u + w_lane_off);
          if (has_n1) pw1_nxt = *(const device uint4*)(w_row1 + size_t(g0 + 4) * 128u + w_lane_off);
          m64_0_nxt = ulong(MS[g_nxt0]);
          if (has_n1) m64_1_nxt = ulong(MS[g_nxt1]);
          ws0_nxt = WS[g_nxt0];
          if (has_n1) ws1_nxt = WS[g_nxt1];
        }
        const device XT* xp = x_ptr + size_t(g0) * 256u + x_lane_off;
        float4 x0, x1, x2, x3;
        h4_load_x16_dev(xp, x0, x1, x2, x3);
        const float d0_0 = h4_dot16_const_f32_regs(pw0_cur.xy, uint((m64_0_cur >> m_sh0) & 0xFul), x0, x1, x2, x3);
        const float d0_1 = has_n1 ? h4_dot16_const_f32_regs(pw1_cur.xy, uint((m64_1_cur >> m_sh0) & 0xFul), x0, x1, x2, x3) : 0.0f;
        h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
        const float d1_0 = h4_dot16_const_f32_regs(pw0_cur.zw, uint((m64_0_cur >> m_sh1) & 0xFul), x0, x1, x2, x3);
        const float d1_1 = has_n1 ? h4_dot16_const_f32_regs(pw1_cur.zw, uint((m64_1_cur >> m_sh1) & 0xFul), x0, x1, x2, x3) : 0.0f;
        acc0 = metal::fma(d0_0 + d1_0, ws0_cur, acc0);
        if (has_n1) acc1 = metal::fma(d0_1 + d1_1, ws1_cur, acc1);
        pw0_cur = pw0_nxt; pw1_cur = pw1_nxt;
        m64_0_cur = m64_0_nxt; m64_1_cur = m64_1_nxt;
        ws0_cur = ws0_nxt; ws1_cur = ws1_nxt;
      }
      if constexpr ((NB & 3) != 0) {
        const int g_tail = NB4 + int(blk4);
        if (g_tail < NB) {
          const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(NB4) * 128u + w_lane_off);
          const uint4 pw1 = has_n1 ? *(const device uint4*)(w_row1 + size_t(NB4) * 128u + w_lane_off) : uint4(0u);
          const ulong m64_0 = ulong(MS[ms_base0 + size_t(g_tail)]);
          const ulong m64_1 = has_n1 ? ulong(MS[ms_base1 + size_t(g_tail)]) : 0ul;
          const float ws0 = WS[ms_base0 + size_t(g_tail)];
          const float ws1 = has_n1 ? WS[ms_base1 + size_t(g_tail)] : 0.0f;
          const device XT* xp = x_ptr + size_t(NB4) * 256u + x_lane_off;
          float4 x0, x1, x2, x3;
          h4_load_x16_dev(xp, x0, x1, x2, x3);
          const float d0_0 = h4_dot16_const_f32_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
          const float d0_1 = has_n1 ? h4_dot16_const_f32_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3) : 0.0f;
          h4_load_x16_dev(xp + 16u, x0, x1, x2, x3);
          const float d1_0 = h4_dot16_const_f32_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
          const float d1_1 = has_n1 ? h4_dot16_const_f32_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3) : 0.0f;
          acc0 = metal::fma(d0_0 + d1_0, ws0, acc0);
          if (has_n1) acc1 = metal::fma(d0_1 + d1_1, ws1, acc1);
        }
      }
    } else {
      const uint half_sg = lane >> 4;
      const uint sub = lane & 15u;
      for (int g = int(half_sg); g < NB; g += 2) {
        const uint k0 = uint(g) * 256u + sub * 16u;
        const uint2 pw0 = *(const device uint2*)(w_row0 + (k0 >> 1));
        const ulong m64_0 = ulong(MS[ms_base0 + size_t(g)]);
        const float ws0 = WS[ms_base0 + size_t(g)];
        const uint m4_0 = uint((m64_0 >> (sub * 4u)) & 0xFul);
        if (has_n1) {
          const uint2 pw1 = *(const device uint2*)(w_row1 + (k0 >> 1));
          const ulong m64_1 = ulong(MS[ms_base1 + size_t(g)]);
          const float ws1 = WS[ms_base1 + size_t(g)];
          const uint m4_1 = uint((m64_1 >> (sub * 4u)) & 0xFul);
          float4 x0, x1, x2, x3;
          h4_load_x16_dev(x_ptr + k0, x0, x1, x2, x3);
          acc0 = metal::fma(h4_dot16_const_f32_regs(pw0, m4_0, x0, x1, x2, x3), ws0, acc0);
          acc1 = metal::fma(h4_dot16_const_f32_regs(pw1, m4_1, x0, x1, x2, x3), ws1, acc1);
        } else {
          acc0 = metal::fma(h4_dot16_const_f32_dev(pw0, m4_0, x_ptr + k0), ws0, acc0);
        }
      }
    }
    const float tot0 = simd_sum(acc0);
    const float tot1 = has_n1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
      const size_t y_base = size_t(p_list[0]) * size_t(N) + size_t(n0);
      Y[y_base] = T(tot0);
      if (has_n1) Y[y_base + 1u] = T(tot1);
    }
  } else if (n_grp <= 4) {
    H4_M34_RUN_BATCH(4);
  } else {
    H4_M34_RUN_BATCH(8);
  }
}

#undef H4_M34_RUN_BATCH

#elif HINT4_MOE_MODE == 35

// Big Swing #1B M=1..8 (P<=64) 0 B SMEM Self-Grouped HINT4L Stage-2 Weighted Sum + 1.00x HINT8 Inline Shared Down.
// Grid/TG: (32, ceil(K_OUT / 4) * 4, 1) / (32, 4, 1) -> NSG=4, ROWS_SG=1, 32 SGs/core!
// Each SG owns 1 output row n0 and holds float tok_acc[M_TOK]:
//   1. Shared down: read HINT8 B256F W_SDN[n0, 0..INTER-1] + WS_SDN[g, n0] 1.00x, dot ACT_ROT[P + 0..M-1],
//      init lane 0 of tok_acc[tok] = simd_sum(sh_acc[tok]) * sigmoid(GATE[tok]) (lanes 1..31 = 0.0f).
//   2. Routed down: iterate remaining 64-bit mask in strictly ascending order by first occurrence p_first = ctz(remaining),
//      group all matching pairs via 64-bit simd_ballot, read HINT4L W_DN[ex, n0] 1.00x via constant-cache HINT4_LUT_G16_F32,
//      dot ACT_ROT[p] and accumulate fma(d * ws, sc, tok_acc[tok]).
//   3. Store OUT[tok * K_OUT + n0] = T(simd_sum(tok_acc[tok])) (ZERO atomics, 100% deterministic ascending order!).
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 35 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(INTER >= 256 && (INTER % 256) == 0, "HINT4_MOE_MODE 35 requires INTER multiple of 256");
static_assert(M_TOK >= 1 && M_TOK <= 8, "HINT4_MOE_MODE 35 requires 1 <= M_TOK <= 8");
static_assert(TOTAL_PAIRS >= 1 && TOTAL_PAIRS <= 64, "HINT4_MOE_MODE 35 requires 1 <= TOTAL_PAIRS <= 64");

const uint lane = thread_index_in_simdgroup;
const int n0 = int(thread_position_in_grid.y);
if (n0 >= K_OUT) return;

constexpr int NB = INTER / 256;
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;

// 1. Shared Down (HINT8 B256F: W_SDN [K_OUT, INTER] i8, WS_SDN [INTER/256, K_OUT] f32), read EXACTLY 1.00x.
float sh_acc[M_TOK];
#pragma clang loop unroll(full)
for (int tok = 0; tok < M_TOK; ++tok) sh_acc[tok] = 0.0f;

const device int8_t* w_sdn_row = W_SDN + size_t(n0) * size_t(INTER);
for (int g_s = int(half_sg); g_s < NB; g_s += 2) {
  const uint k0_s = uint(g_s) * 256u + sub * 16u;
  const uint4 wqs = *(const device uint4*)(w_sdn_row + k0_s);
  const float ws_s = WS_SDN[size_t(g_s) * size_t(K_OUT) + size_t(n0)];
  const float4 sw0 = float4(as_type<char4>(wqs.x));
  const float4 sw1 = float4(as_type<char4>(wqs.y));
  const float4 sw2 = float4(as_type<char4>(wqs.z));
  const float4 sw3 = float4(as_type<char4>(wqs.w));
  #pragma clang loop unroll(full)
  for (int tok = 0; tok < M_TOK; ++tok) {
    float4 x0, x1, x2, x3;
    h4_load_x16_dev(ACT_ROT + size_t(TOTAL_PAIRS + tok) * size_t(INTER) + k0_s, x0, x1, x2, x3);
    sh_acc[tok] = metal::fma(h4_dot16_wregs_f32(sw0, sw1, sw2, sw3, x0, x1, x2, x3), ws_s, sh_acc[tok]);
  }
}

float tok_acc[M_TOK];
#pragma clang loop unroll(full)
for (int tok = 0; tok < M_TOK; ++tok) {
  const float sh_tot = simd_sum(sh_acc[tok]);
  const float sg_w = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  tok_acc[tok] = (lane == 0u) ? (sh_tot * sg_w) : 0.0f;
}

// 2. Routed Down (HINT4L self-grouped in strictly ascending order): each unique expert read EXACTLY 1.00x.
const uint e_lo = (lane < uint(TOTAL_PAIRS)) ? uint(INDS[lane]) : 0xFFFFFFFFu;
const uint e_hi = ((lane + 32u) < uint(TOTAL_PAIRS)) ? uint(INDS[lane + 32u]) : 0xFFFFFFFFu;

ulong remaining = (TOTAL_PAIRS == 64) ? ~0ul : ((1ul << uint(TOTAL_PAIRS)) - 1ul);
while (remaining != 0ul) {
  const uint p_first = uint(metal::ctz(remaining));
  const uint ex = (p_first < 32u) ? simd_shuffle(e_lo, ushort(p_first))
                                  : simd_shuffle(e_hi, ushort(p_first - 32u));
  const ulong match_all = ulong(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(e_lo == ex)))
                        | (ulong(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(e_hi == ex))) << 32);
  ulong match_mask = match_all & remaining;
  remaining &= ~match_mask;

  const size_t row_idx = size_t(ex) * size_t(K_OUT) + size_t(n0);
  if constexpr (INTER == 512) {
    const uint k0 = half_sg * 256u + sub * 16u;
    const uint2 pw = *(const device uint2*)(W_DN + row_idx * 256u + size_t(k0 >> 1));
    const ulong m64 = ulong(MS_DN[row_idx * 2u + size_t(half_sg)]);
    const float ws = WS_DN[row_idx * 2u + size_t(half_sg)];
    const uint m4 = uint((m64 >> (sub * 4u)) & 0xFul);
    float4 w0, w1, w2, w3;
    h4_decode16_const_f32(pw, m4, w0, w1, w2, w3);

    while (match_mask != 0ul) {
      const uint p = uint(metal::ctz(match_mask));
      match_mask &= (match_mask - 1ul);
      const uint tok = p / uint(TOPK);
      const float sc = float(SCORES[p]);
      float4 x0, x1, x2, x3;
      h4_load_x16_dev(ACT_ROT + size_t(p) * 512u + size_t(k0), x0, x1, x2, x3);
      const float d = h4_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
      const float dw = d * ws;
      #pragma clang loop unroll(full)
      for (int t_i = 0; t_i < M_TOK; ++t_i) {
        if (uint(t_i) == tok) tok_acc[t_i] = metal::fma(dw, sc, tok_acc[t_i]);
      }
    }
  } else {
    const device uchar* w_row = W_DN + row_idx * size_t(INTER / 2);
    const size_t ms_base = row_idx * size_t(NB);
    for (int g = int(half_sg); g < NB; g += 2) {
      const uint k0 = uint(g) * 256u + sub * 16u;
      const uint2 pw = *(const device uint2*)(w_row + size_t(k0 >> 1));
      const ulong m64 = ulong(MS_DN[ms_base + size_t(g)]);
      const float ws = WS_DN[ms_base + size_t(g)];
      const uint m4 = uint((m64 >> (sub * 4u)) & 0xFul);
      float4 w0, w1, w2, w3;
      h4_decode16_const_f32(pw, m4, w0, w1, w2, w3);

      ulong mm = match_mask;
      while (mm != 0ul) {
        const uint p = uint(metal::ctz(mm));
        mm &= (mm - 1ul);
        const uint tok = p / uint(TOPK);
        const float sc = float(SCORES[p]);
        float4 x0, x1, x2, x3;
        h4_load_x16_dev(ACT_ROT + size_t(p) * size_t(INTER) + size_t(k0), x0, x1, x2, x3);
        const float d = h4_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
        const float dw = d * ws;
        #pragma clang loop unroll(full)
        for (int t_i = 0; t_i < M_TOK; ++t_i) {
          if (uint(t_i) == tok) tok_acc[t_i] = metal::fma(dw, sc, tok_acc[t_i]);
        }
      }
    }
  }
}

// 3. Finalize & store OUT[tok * K_OUT + n0]
#pragma clang loop unroll(full)
for (int tok = 0; tok < M_TOK; ++tok) {
  const float final_v = simd_sum(tok_acc[tok]);
  if (lane == 0u) {
    OUT[size_t(tok) * size_t(K_OUT) + size_t(n0)] = T(final_v);
  }
}

#elif HINT4_MOE_MODE == 36

#ifndef INPLACE_OUT
#define INPLACE_OUT 0
#endif

// Wave 19B/20 Zero-SMEM, Zero-Barrier, Zero-Atomic Register-Direct bT INT8-NAX Stage-1 Gate+Up+SwiGLU (L4G16-H256-B256F):
//   TILE_BM_T in {16, 32} (dynamic 2x weight reuse for 17..32 rows; fast 16-row path for cnt<=16),
//   BN_SG_T in {16, 32}:
//     BN_SG_T=32: 16 Gate cols [n_g..n_g+15] + 16 Up cols [INTER+n_g..INTER+n_g+15], INTER_TG = NSG_T * 16.
//     BN_SG_T=16:  8 Gate cols [n_g..n_g+7]  +  8 Up cols [INTER+n_g..INTER+n_g+7],  INTER_TG = NSG_T * 8
//                  (half acc/bT/weight regs -> zero-spill BM=32 + 4-shuffle lane^8 SwiGLU epilogue).
//   W_PREF_T in {0, 1}: software-prefetch next (g, h) W_Q/W_M before the 4 s-step MMAs.
//   BUCKET_MODE_T in {0=all [0..TILE_META[1]), 1=hot [0..TILE_META[2]), 2=cold [TILE_META[2]..TILE_META[2]+TILE_META[3])}.
//   INPLACE_OUT in {0=normal ACT_SW output, 1=disjoint in-place write into ACT_SW_IN + SYNC[0]=tile_cnt}.
//   BK=32, NSG_T in {4, 8}, GRID_SWAP_T in {0, 1}.
//   0 B threadgroup memory, 0 barriers, 0 atomics -> peak SG occupancy (24-32 SGs/core).
//   Verified execution_simdgroup 16x{16,32}x32 (false, true, false) int8->int32 lane layout:
//     fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)  in 0..7
//     fn = (((lane >> 2) & 2) | (lane & 1)) * 4   in {0, 4, 8, 12}
//     ct_a[0..3]=(fm, fn..+3), [4..7]=(fm+8, fn..+3), [8..11]=(fm, 16+fn..+3), [12..15]=(fm+8, 16+fn..+3)
//     BN_SG_T=32: bT[4*r..+3]=(fm+8*r, fn..+3), [16+4*r..+3]=(fm+8*r, 16+fn..+3) for r=0..3
//                 cT[0..3]=(fm, fn..+3), [4..7]=(fm+8, fn..+3), [8..11]=(fm, 16+fn..+3), [12..15]=(fm+8, 16+fn..+3)
//     BN_SG_T=16: bT[4*r..+3]=(fm+8*r, fn..+3), [8+4*r..+3]=(fm+8*r, 16+fn..+3) for r=0..1
//                 cT[0..3]=(fm, fn..+3), [4..7]=(fm+8, fn..+3) [b3==0: Gate 0..7, b3==1: Up 0..7]
//   Outputs: ACT_SW [total_pairs, INTER] bfloat16 (or SYNC[1] u32 when INPLACE_OUT != 0).
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 36 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(TILE_BM_T == 16 || TILE_BM_T == 32, "HINT4_MOE_MODE 36 requires TILE_BM_T == 16 or 32");
static_assert(BN_SG_T == 16 || BN_SG_T == 32, "HINT4_MOE_MODE 36 requires BN_SG_T == 16 or 32");
static_assert(W_PREF_T == 0 || W_PREF_T == 1, "HINT4_MOE_MODE 36 requires W_PREF_T == 0 or 1");
static_assert(NSG_T == 4 || NSG_T == 8, "HINT4_MOE_MODE 36 requires NSG_T == 4 or 8");
static_assert(GRID_SWAP_T == 0 || GRID_SWAP_T == 1, "HINT4_MOE_MODE 36 requires GRID_SWAP_T == 0 or 1");
static_assert(BUCKET_MODE_T >= 0 && BUCKET_MODE_T <= 2, "HINT4_MOE_MODE 36 requires BUCKET_MODE_T in {0, 1, 2}");
static_assert(K >= 256 && (K % 256) == 0, "HINT4_MOE_MODE 36 requires K multiple of 256");
static_assert(INTER >= (NSG_T * (BN_SG_T / 2)) && (INTER % (NSG_T * (BN_SG_T / 2))) == 0, "HINT4_MOE_MODE 36 requires INTER multiple of NSG_T*(BN_SG_T/2)");
using namespace mpp::tensor_ops;
constexpr int GATE_SG = BN_SG_T / 2;
constexpr int INTER_TG = NSG_T * GATE_SG;
constexpr int KG = K / 256;
constexpr size_t ROW_U4_STRIDE = size_t(K / 32);
constexpr size_t ROW_WM_U32_STRIDE = size_t(KG) * 2u;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_blk = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile_idx = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint tile_off = (BUCKET_MODE_T == 2) ? TILE_META[2] : 0u;
const uint tile_cnt = (BUCKET_MODE_T == 1) ? TILE_META[2] : ((BUCKET_MODE_T == 2) ? TILE_META[3] : TILE_META[1]);
#if INPLACE_OUT != 0
if (n_blk == 0u && tile_idx == 0u && sgid == 0u && lane == 0u) {
  SYNC[0] = tile_cnt;
}
#endif
if (n_blk >= uint(INTER / INTER_TG) || tile_idx >= tile_cnt) return;

#if INPLACE_OUT != 0
device bfloat* act_sw_out = (device bfloat*)ACT_SW_IN;
#else
device bfloat* act_sw_out = ACT_SW;
#endif

const size_t t_off = size_t(tile_off + tile_idx) * 4u;
const uint ex = TILES[t_off + 0u];
const uint p0 = TILES[t_off + 1u];
const int cnt = int(TILES[t_off + 2u]);
if (cnt <= 0) return;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const uint fn_idx = ((lane >> 2) & 2u) | (lane & 1u);
const short fn = short(fn_idx * 4u);
const bool b3 = ((lane >> 3) & 1u) != 0u;
const bool b0 = (lane & 1u) != 0u;

const int n_g = int(n_blk) * INTER_TG + int(sgid) * GATE_SG;
const size_t xs_rows = size_t(XS_shape[1]);
const size_t ex_row_base = size_t(ex) * size_t(2 * INTER);

const size_t w_row0 = ex_row_base + size_t(n_g + int(fm));
const device uint4* w_u4_g0 = (const device uint4*)(W_Q + w_row0 * size_t(K / 2)) + size_t(fn_idx);
const device uint* wm_u32 = ((const device uint*)W_M) + w_row0 * ROW_WM_U32_STRIDE;

constexpr auto desc_m = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroup> op_m;
matmul2d<desc_a, execution_simdgroup> op_a;
auto ct_a = op_m.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto bT = op_m.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

if constexpr (BN_SG_T == 16) {
  const size_t ws_lane_base = (ex_row_base + size_t(b3 ? (INTER + n_g + int(fn) - 8) : (n_g + int(fn)))) * size_t(KG);
  const int out_col = n_g + int(fn & 7);
  const int r_lo = int(fm) + (b3 ? 8 : 0);

  if (TILE_BM_T == 16 || cnt <= 16) {
    auto cT = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(metal::min(int(fm), cnt - 1))];
    const uint tok1 = RMAP[p0 + uint(metal::min(int(fm) + 8, cnt - 1))];
    const device int8_t* xa_base = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* xb_base = XQ + size_t(tok1) * size_t(K) + size_t(fn);

    float acc[8];
    uint a_lo0 = *(const device uint*)(xa_base);
    uint a_lo1 = *(const device uint*)(xb_base);
    uint a_hi0 = *(const device uint*)(xa_base + 16);
    uint a_hi1 = *(const device uint*)(xb_base + 16);

    uint m0 = 0u, m1 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
      pw0 = w_u4_g0[0];
      pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_g0[kh_u4];
          pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

        uint m0_nxt = 0u, m1_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_g0[kh_nxt];
            pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32_S(bT, 0, 8, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32_S(bT, 1, 8, m1, s, ws1[s]);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const int kn = (sl + 1) * 32;
            n_lo0 = *(const device uint*)(xa_base + kn);
            n_lo1 = *(const device uint*)(xb_base + kn);
            n_hi0 = *(const device uint*)(xa_base + kn + 16);
            n_hi1 = *(const device uint*)(xb_base + kn + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
          else                  op_a.run(ct_a, bT, cT);

          if (has_nxt) {
            a_lo0 = n_lo0;
            a_lo1 = n_lo1;
            a_hi0 = n_hi0;
            a_hi1 = n_hi1;
          }
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
        }
      }

      const float xs0 = XS[size_t(g) * xs_rows + size_t(tok0)];
      const float xs1 = XS[size_t(g) * xs_rows + size_t(tok1)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c] = float(cT[0 + c]) * (xs0 * wv);
          acc[4 + c] = float(cT[4 + c]) * (xs1 * wv);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c] = metal::fma(float(cT[0 + c]), xs0 * wv, acc[0 + c]);
          acc[4 + c] = metal::fma(float(cT[4 + c]), xs1 * wv, acc[4 + c]);
        }
      }
    }

    metal::vec<bfloat, 4> sw;
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      const float partner = simd_shuffle_xor(b3 ? acc[0 + c] : acc[4 + c], ushort(8));
      const float gv = b3 ? partner : acc[0 + c];
      const float uv = b3 ? acc[4 + c] : partner;
      sw[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
    }
    if (r_lo < cnt) {
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + uint(r_lo)) * size_t(INTER) + size_t(out_col)) = sw;
    }
  } else if constexpr (TILE_BM_T == 32) {
    // Zero-spill dual-M-step path (17 <= cnt <= 32): 32 FP32 acc regs total, 2x weight reuse across both 16-row blocks!
    auto cT0 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();
    auto cT1 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(fm)];
    const uint tok1 = RMAP[p0 + uint(fm) + 8u];
    const uint tok2 = RMAP[p0 + uint(metal::min(16 + int(fm), cnt - 1))];
    const uint tok3 = RMAP[p0 + uint(metal::min(24 + int(fm), cnt - 1))];

    float acc0[8];
    float acc1[8];
    const device int8_t* x0_0 = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* x1_0 = XQ + size_t(tok1) * size_t(K) + size_t(fn);
    uint a_lo0 = *(const device uint*)(x0_0);
    uint a_lo1 = *(const device uint*)(x1_0);
    uint a_hi0 = *(const device uint*)(x0_0 + 16);
    uint a_hi1 = *(const device uint*)(x1_0 + 16);

    uint m0 = 0u, m1 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
      pw0 = w_u4_g0[0];
      pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_g0[kh_u4];
          pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

        uint m0_nxt = 0u, m1_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_g0[kh_nxt];
            pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
          const size_t k_fn = size_t(sl) * 32u + size_t(fn);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32_S(bT, 0, 8, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32_S(bT, 1, 8, m1, s, ws1[s]);

          const device int8_t* x2p = XQ + size_t(tok2) * size_t(K) + k_fn;
          const device int8_t* x3p = XQ + size_t(tok3) * size_t(K) + k_fn;
          const uint b_lo0 = *(const device uint*)(x2p);
          const uint b_lo1 = *(const device uint*)(x3p);
          const uint b_hi0 = *(const device uint*)(x2p + 16);
          const uint b_hi1 = *(const device uint*)(x3p + 16);

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
          else                  op_a.run(ct_a, bT, cT0);

          H4_REGDIR_STORE4(ct_a, 0,  b_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  b_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  b_hi0);
          H4_REGDIR_STORE4(ct_a, 12, b_hi1);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
            const device int8_t* x0p = XQ + size_t(tok0) * size_t(K) + kn_fn;
            const device int8_t* x1p = XQ + size_t(tok1) * size_t(K) + kn_fn;
            n_lo0 = *(const device uint*)(x0p);
            n_lo1 = *(const device uint*)(x1p);
            n_hi0 = *(const device uint*)(x0p + 16);
            n_hi1 = *(const device uint*)(x1p + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
          else                  op_a.run(ct_a, bT, cT1);

          a_lo0 = n_lo0;
          a_lo1 = n_lo1;
          a_hi0 = n_hi0;
          a_hi1 = n_hi1;
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
        }
      }

      const size_t xs_g_off = size_t(g) * xs_rows;
      const float xs0 = XS[xs_g_off + size_t(tok0)];
      const float xs1 = XS[xs_g_off + size_t(tok1)];
      const float xs2 = XS[xs_g_off + size_t(tok2)];
      const float xs3 = XS[xs_g_off + size_t(tok3)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c] = float(cT0[0 + c]) * (xs0 * wv);
          acc0[4 + c] = float(cT0[4 + c]) * (xs1 * wv);
          acc1[0 + c] = float(cT1[0 + c]) * (xs2 * wv);
          acc1[4 + c] = float(cT1[4 + c]) * (xs3 * wv);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c] = metal::fma(float(cT0[0 + c]), xs0 * wv, acc0[0 + c]);
          acc0[4 + c] = metal::fma(float(cT0[4 + c]), xs1 * wv, acc0[4 + c]);
          acc1[0 + c] = metal::fma(float(cT1[0 + c]), xs2 * wv, acc1[0 + c]);
          acc1[4 + c] = metal::fma(float(cT1[4 + c]), xs3 * wv, acc1[4 + c]);
        }
      }
    }

    // Rows 0..15 are all valid since cnt > 16; shuffles run uniformly across all 32 lanes.
    {
      metal::vec<bfloat, 4> sw0;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float partner = simd_shuffle_xor(b3 ? acc0[0 + c] : acc0[4 + c], ushort(8));
        const float gv = b3 ? partner : acc0[0 + c];
        const float uv = b3 ? acc0[4 + c] : partner;
        sw0[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
      }
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + uint(r_lo)) * size_t(INTER) + size_t(out_col)) = sw0;
    }
    {
      metal::vec<bfloat, 4> sw1;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float partner = simd_shuffle_xor(b3 ? acc1[0 + c] : acc1[4 + c], ushort(8));
        const float gv = b3 ? partner : acc1[0 + c];
        const float uv = b3 ? acc1[4 + c] : partner;
        sw1[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
      }
      if (16 + r_lo < cnt) {
        *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + 16u + uint(r_lo)) * size_t(INTER) + size_t(out_col)) = sw1;
      }
    }
  }
} else {
  const size_t ws_g_base = (ex_row_base + size_t(n_g + int(fn))) * size_t(KG);
  const size_t ws_u_base = (ex_row_base + size_t(INTER + n_g + int(fn))) * size_t(KG);

  if (TILE_BM_T == 16 || cnt <= 16) {
    auto cT = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(metal::min(int(fm), cnt - 1))];
    const uint tok1 = RMAP[p0 + uint(metal::min(int(fm) + 8, cnt - 1))];
    const device int8_t* xa_base = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* xb_base = XQ + size_t(tok1) * size_t(K) + size_t(fn);

    float acc[16];
    uint a_lo0 = *(const device uint*)(xa_base);
    uint a_lo1 = *(const device uint*)(xb_base);
    uint a_hi0 = *(const device uint*)(xa_base + 16);
    uint a_hi1 = *(const device uint*)(xb_base + 16);

    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u), pw2 = uint4(0u), pw3 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
      m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
      m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE];
      pw0 = w_u4_g0[0];
      pw1 = w_u4_g0[8u * ROW_U4_STRIDE];
      pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
      pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
          m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
          m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_gh];

          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_g0[kh_u4];
          pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_u4];
          pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
          pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1, ws2, ws3;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);
        H4_REGDIR_TRANSPOSE4(pw2, b3, b0, ws2);
        H4_REGDIR_TRANSPOSE4(pw3, b3, b0, ws3);

        uint m0_nxt = 0u, m1_nxt = 0u, m2_nxt = 0u, m3_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
            m2_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
            m3_nxt = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_g0[kh_nxt];
            pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_nxt];
            pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
            pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32(bT, 0, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 1, m1, s, ws1[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 2, m2, s, ws2[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 3, m3, s, ws3[s]);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const int kn = (sl + 1) * 32;
            n_lo0 = *(const device uint*)(xa_base + kn);
            n_lo1 = *(const device uint*)(xb_base + kn);
            n_hi0 = *(const device uint*)(xa_base + kn + 16);
            n_hi1 = *(const device uint*)(xb_base + kn + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
          else                  op_a.run(ct_a, bT, cT);

          if (has_nxt) {
            a_lo0 = n_lo0;
            a_lo1 = n_lo1;
            a_hi0 = n_hi0;
            a_hi1 = n_hi1;
          }
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
          m2 = m2_nxt;
          m3 = m3_nxt;
        }
      }

      const float xs0 = XS[size_t(g) * xs_rows + size_t(tok0)];
      const float xs1 = XS[size_t(g) * xs_rows + size_t(tok1)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
          const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c]  = float(cT[0 + c])  * (xs0 * wg);
          acc[4 + c]  = float(cT[4 + c])  * (xs1 * wg);
          acc[8 + c]  = float(cT[8 + c])  * (xs0 * wu);
          acc[12 + c] = float(cT[12 + c]) * (xs1 * wu);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
          const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c]  = metal::fma(float(cT[0 + c]),  xs0 * wg, acc[0 + c]);
          acc[4 + c]  = metal::fma(float(cT[4 + c]),  xs1 * wg, acc[4 + c]);
          acc[8 + c]  = metal::fma(float(cT[8 + c]),  xs0 * wu, acc[8 + c]);
          acc[12 + c] = metal::fma(float(cT[12 + c]), xs1 * wu, acc[12 + c]);
        }
      }
    }

    if (int(fm) < cnt) {
      metal::vec<bfloat, 4> sw0;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float gv = acc[0 + c];
        sw0[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * acc[8 + c]);
      }
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + uint(fm)) * size_t(INTER) + size_t(n_g + int(fn))) = sw0;
    }
    if (int(fm) + 8 < cnt) {
      metal::vec<bfloat, 4> sw1;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float gv = acc[4 + c];
        sw1[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * acc[12 + c]);
      }
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + uint(fm) + 8u) * size_t(INTER) + size_t(n_g + int(fn))) = sw1;
    }
  } else if constexpr (TILE_BM_T == 32) {
    // Dual-M-step path (17 <= cnt <= 32): loads & decodes W_Q/W_M/WS ONCE across both 16-row blocks!
    auto cT0 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();
    auto cT1 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(fm)];
    const uint tok1 = RMAP[p0 + uint(fm) + 8u];
    const uint tok2 = RMAP[p0 + uint(metal::min(16 + int(fm), cnt - 1))];
    const uint tok3 = RMAP[p0 + uint(metal::min(24 + int(fm), cnt - 1))];

    float acc0[16];
    float acc1[16];
    const device int8_t* x0_0 = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* x1_0 = XQ + size_t(tok1) * size_t(K) + size_t(fn);
    uint a_lo0 = *(const device uint*)(x0_0);
    uint a_lo1 = *(const device uint*)(x1_0);
    uint a_hi0 = *(const device uint*)(x0_0 + 16);
    uint a_hi1 = *(const device uint*)(x1_0 + 16);

    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u), pw2 = uint4(0u), pw3 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
      m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
      m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE];
      pw0 = w_u4_g0[0];
      pw1 = w_u4_g0[8u * ROW_U4_STRIDE];
      pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
      pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
          m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
          m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_gh];

          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_g0[kh_u4];
          pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_u4];
          pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
          pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1, ws2, ws3;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);
        H4_REGDIR_TRANSPOSE4(pw2, b3, b0, ws2);
        H4_REGDIR_TRANSPOSE4(pw3, b3, b0, ws3);

        uint m0_nxt = 0u, m1_nxt = 0u, m2_nxt = 0u, m3_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
            m2_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
            m3_nxt = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_g0[kh_nxt];
            pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_nxt];
            pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
            pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
          const size_t k_fn = size_t(sl) * 32u + size_t(fn);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32(bT, 0, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 1, m1, s, ws1[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 2, m2, s, ws2[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 3, m3, s, ws3[s]);

          const device int8_t* x2p = XQ + size_t(tok2) * size_t(K) + k_fn;
          const device int8_t* x3p = XQ + size_t(tok3) * size_t(K) + k_fn;
          const uint b_lo0 = *(const device uint*)(x2p);
          const uint b_lo1 = *(const device uint*)(x3p);
          const uint b_hi0 = *(const device uint*)(x2p + 16);
          const uint b_hi1 = *(const device uint*)(x3p + 16);

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
          else                  op_a.run(ct_a, bT, cT0);

          H4_REGDIR_STORE4(ct_a, 0,  b_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  b_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  b_hi0);
          H4_REGDIR_STORE4(ct_a, 12, b_hi1);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
            const device int8_t* x0p = XQ + size_t(tok0) * size_t(K) + kn_fn;
            const device int8_t* x1p = XQ + size_t(tok1) * size_t(K) + kn_fn;
            n_lo0 = *(const device uint*)(x0p);
            n_lo1 = *(const device uint*)(x1p);
            n_hi0 = *(const device uint*)(x0p + 16);
            n_hi1 = *(const device uint*)(x1p + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
          else                  op_a.run(ct_a, bT, cT1);

          a_lo0 = n_lo0;
          a_lo1 = n_lo1;
          a_hi0 = n_hi0;
          a_hi1 = n_hi1;
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
          m2 = m2_nxt;
          m3 = m3_nxt;
        }
      }

      const size_t xs_g_off = size_t(g) * xs_rows;
      const float xs0 = XS[xs_g_off + size_t(tok0)];
      const float xs1 = XS[xs_g_off + size_t(tok1)];
      const float xs2 = XS[xs_g_off + size_t(tok2)];
      const float xs3 = XS[xs_g_off + size_t(tok3)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
          const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c]  = float(cT0[0 + c])  * (xs0 * wg);
          acc0[4 + c]  = float(cT0[4 + c])  * (xs1 * wg);
          acc0[8 + c]  = float(cT0[8 + c])  * (xs0 * wu);
          acc0[12 + c] = float(cT0[12 + c]) * (xs1 * wu);
          acc1[0 + c]  = float(cT1[0 + c])  * (xs2 * wg);
          acc1[4 + c]  = float(cT1[4 + c])  * (xs3 * wg);
          acc1[8 + c]  = float(cT1[8 + c])  * (xs2 * wu);
          acc1[12 + c] = float(cT1[12 + c]) * (xs3 * wu);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
          const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c]  = metal::fma(float(cT0[0 + c]),  xs0 * wg, acc0[0 + c]);
          acc0[4 + c]  = metal::fma(float(cT0[4 + c]),  xs1 * wg, acc0[4 + c]);
          acc0[8 + c]  = metal::fma(float(cT0[8 + c]),  xs0 * wu, acc0[8 + c]);
          acc0[12 + c] = metal::fma(float(cT0[12 + c]), xs1 * wu, acc0[12 + c]);
          acc1[0 + c]  = metal::fma(float(cT1[0 + c]),  xs2 * wg, acc1[0 + c]);
          acc1[4 + c]  = metal::fma(float(cT1[4 + c]),  xs3 * wg, acc1[4 + c]);
          acc1[8 + c]  = metal::fma(float(cT1[8 + c]),  xs2 * wu, acc1[8 + c]);
          acc1[12 + c] = metal::fma(float(cT1[12 + c]), xs3 * wu, acc1[12 + c]);
        }
      }
    }

    // Rows 0..15 are all valid since cnt > 16.
    {
      metal::vec<bfloat, 4> sw0;
      metal::vec<bfloat, 4> sw1;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float g0 = acc0[0 + c];
        const float g1 = acc0[4 + c];
        sw0[c] = bfloat((g0 / (1.0f + metal::exp(-g0))) * acc0[8 + c]);
        sw1[c] = bfloat((g1 / (1.0f + metal::exp(-g1))) * acc0[12 + c]);
      }
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + uint(fm)) * size_t(INTER) + size_t(n_g + int(fn))) = sw0;
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + uint(fm) + 8u) * size_t(INTER) + size_t(n_g + int(fn))) = sw1;
    }
    if (16 + int(fm) < cnt) {
      metal::vec<bfloat, 4> sw2;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float g2 = acc1[0 + c];
        sw2[c] = bfloat((g2 / (1.0f + metal::exp(-g2))) * acc1[8 + c]);
      }
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + 16u + uint(fm)) * size_t(INTER) + size_t(n_g + int(fn))) = sw2;
    }
    if (24 + int(fm) < cnt) {
      metal::vec<bfloat, 4> sw3;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float g3 = acc1[4 + c];
        sw3[c] = bfloat((g3 / (1.0f + metal::exp(-g3))) * acc1[12 + c]);
      }
      *(device metal::vec<bfloat, 4>*)(act_sw_out + size_t(p0 + 24u + uint(fm)) * size_t(INTER) + size_t(n_g + int(fn))) = sw3;
    }
  }
}

#elif HINT4_MOE_MODE == 37

#ifndef INPLACE_OUT
#define INPLACE_OUT 0
#endif

// Wave 19B/20 Zero-SMEM, Zero-Barrier, Zero-Atomic Register-Direct bT INT8-NAX Stage-2 Down*SCORES -> Y2_SORTED (L4G16-H256-B256F):
//   TILE_BM_T in {16, 32} (dynamic 2x weight reuse for 17..32 rows; fast 16-row path for cnt<=16),
//   BN_SG_T in {16, 32}, W_PREF_T in {0, 1}, BK=32, NSG_T in {4, 8} (BN_TG = NSG_T * BN_SG_T), GRID_SWAP_T in {0, 1},
//   BUCKET_MODE_T in {0=all [0..TILE_META[1]), 1=hot [0..TILE_META[2]), 2=cold [TILE_META[2]..TILE_META[2]+TILE_META[3])},
//   INPLACE_OUT in {0=normal Y2_SORTED output, 1=disjoint in-place write into Y2_IN + SYNC[0]=tile_cnt}.
//   0 B threadgroup memory, 0 barriers, 0 atomics, ZERO Y_HI/Y_OVF zero-fill, ZERO finalizeDetI32.
//   Outputs: Y2_SORTED [total_pairs, N_OUT] T (or SYNC[1] u32 when INPLACE_OUT != 0).
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 37 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(TILE_BM_T == 16 || TILE_BM_T == 32, "HINT4_MOE_MODE 37 requires TILE_BM_T == 16 or 32");
static_assert(BN_SG_T == 16 || BN_SG_T == 32, "HINT4_MOE_MODE 37 requires BN_SG_T == 16 or 32");
static_assert(W_PREF_T == 0 || W_PREF_T == 1, "HINT4_MOE_MODE 37 requires W_PREF_T == 0 or 1");
static_assert(NSG_T == 4 || NSG_T == 8, "HINT4_MOE_MODE 37 requires NSG_T == 4 or 8");
static_assert(GRID_SWAP_T == 0 || GRID_SWAP_T == 1, "HINT4_MOE_MODE 37 requires GRID_SWAP_T == 0 or 1");
static_assert(BUCKET_MODE_T >= 0 && BUCKET_MODE_T <= 2, "HINT4_MOE_MODE 37 requires BUCKET_MODE_T in {0, 1, 2}");
static_assert(K_IN >= 256 && (K_IN % 256) == 0, "HINT4_MOE_MODE 37 requires K_IN multiple of 256");
static_assert(N_OUT >= (NSG_T * BN_SG_T) && (N_OUT % (NSG_T * BN_SG_T)) == 0, "HINT4_MOE_MODE 37 requires N_OUT multiple of NSG_T*BN_SG_T");
using namespace mpp::tensor_ops;
constexpr int BN_TG = NSG_T * BN_SG_T;
constexpr int KG = K_IN / 256;
constexpr size_t ROW_U4_STRIDE = size_t(K_IN / 32);
constexpr size_t ROW_WM_U32_STRIDE = size_t(KG) * 2u;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_blk = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile_idx = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint tile_off = (BUCKET_MODE_T == 2) ? TILE_META[2] : 0u;
const uint tile_cnt = (BUCKET_MODE_T == 1) ? TILE_META[2] : ((BUCKET_MODE_T == 2) ? TILE_META[3] : TILE_META[1]);
#if INPLACE_OUT != 0
if (n_blk == 0u && tile_idx == 0u && sgid == 0u && lane == 0u) {
  SYNC[0] = tile_cnt;
}
#endif
if (n_blk >= uint(N_OUT / BN_TG) || tile_idx >= tile_cnt) return;

#if INPLACE_OUT != 0
device T* y2_out = (device T*)Y2_IN;
#else
device T* y2_out = Y2_SORTED;
#endif

const size_t t_off = size_t(tile_off + tile_idx) * 4u;
const uint ex = TILES[t_off + 0u];
const uint p0 = TILES[t_off + 1u];
const int cnt = int(TILES[t_off + 2u]);
if (cnt <= 0) return;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const uint fn_idx = ((lane >> 2) & 2u) | (lane & 1u);
const short fn = short(fn_idx * 4u);
const bool b3 = ((lane >> 3) & 1u) != 0u;
const bool b0 = (lane & 1u) != 0u;

const int n_sg = int(n_blk) * BN_TG + int(sgid) * BN_SG_T;
const size_t as_stride = size_t(ACT_S_shape[1]);
const size_t ex_row_base = size_t(ex) * size_t(N_OUT);

const size_t w_row0 = ex_row_base + size_t(n_sg + int(fm));
const device uint4* w_u4_0 = (const device uint4*)(W_DN_Q + w_row0 * size_t(K_IN / 2)) + size_t(fn_idx);
const device uint* wm_u32 = ((const device uint*)W_DN_M) + w_row0 * ROW_WM_U32_STRIDE;
const size_t ws0_base = (ex_row_base + size_t(n_sg + int(fn))) * size_t(KG);

constexpr auto desc_m = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroup> op_m;
matmul2d<desc_a, execution_simdgroup> op_a;
auto ct_a = op_m.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto bT = op_m.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

if constexpr (BN_SG_T == 16) {
  if (TILE_BM_T == 16 || cnt <= 16) {
    auto cT = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint row0 = p0 + uint(metal::min(int(fm), cnt - 1));
    const uint row1 = p0 + uint(metal::min(int(fm) + 8, cnt - 1));
    const device int8_t* xa_base = ACT_Q + size_t(row0) * size_t(K_IN) + size_t(fn);
    const device int8_t* xb_base = ACT_Q + size_t(row1) * size_t(K_IN) + size_t(fn);

    float acc[8];
    uint a_lo0 = *(const device uint*)(xa_base);
    uint a_lo1 = *(const device uint*)(xb_base);
    uint a_hi0 = *(const device uint*)(xa_base + 16);
    uint a_hi1 = *(const device uint*)(xb_base + 16);

    uint m0 = 0u, m1 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
      pw0 = w_u4_0[0];
      pw1 = w_u4_0[8u * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_0[kh_u4];
          pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

        uint m0_nxt = 0u, m1_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_0[kh_nxt];
            pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32_S(bT, 0, 8, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32_S(bT, 1, 8, m1, s, ws1[s]);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const int kn = (sl + 1) * 32;
            n_lo0 = *(const device uint*)(xa_base + kn);
            n_lo1 = *(const device uint*)(xb_base + kn);
            n_hi0 = *(const device uint*)(xa_base + kn + 16);
            n_hi1 = *(const device uint*)(xb_base + kn + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
          else                  op_a.run(ct_a, bT, cT);

          if (has_nxt) {
            a_lo0 = n_lo0;
            a_lo1 = n_lo1;
            a_hi0 = n_hi0;
            a_hi1 = n_hi1;
          }
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
        }
      }

      const float as0 = ACT_S[size_t(g) * as_stride + size_t(row0)];
      const float as1 = ACT_S[size_t(g) * as_stride + size_t(row1)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c] = float(cT[0 + c]) * (as0 * w0);
          acc[4 + c] = float(cT[4 + c]) * (as1 * w0);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c] = metal::fma(float(cT[0 + c]), as0 * w0, acc[0 + c]);
          acc[4 + c] = metal::fma(float(cT[4 + c]), as1 * w0, acc[4 + c]);
        }
      }
    }

    if (int(fm) < cnt) {
      const float sc0 = float(SCORES[SORTED_PAIR[row0]]);
      device T* y0 = y2_out + size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
          T(acc[0] * sc0), T(acc[1] * sc0), T(acc[2] * sc0), T(acc[3] * sc0));
    }
    if (int(fm) + 8 < cnt) {
      const float sc1 = float(SCORES[SORTED_PAIR[row1]]);
      device T* y1 = y2_out + size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
          T(acc[4] * sc1), T(acc[5] * sc1), T(acc[6] * sc1), T(acc[7] * sc1));
    }
  } else if constexpr (TILE_BM_T == 32) {
    // Zero-spill dual-M-step path (17 <= cnt <= 32): 32 FP32 acc regs total, 2x weight reuse across both 16-row blocks!
    auto cT0 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();
    auto cT1 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint row0 = p0 + uint(fm);
    const uint row1 = p0 + uint(fm) + 8u;
    const uint row2 = p0 + uint(metal::min(16 + int(fm), cnt - 1));
    const uint row3 = p0 + uint(metal::min(24 + int(fm), cnt - 1));

    float acc0[8];
    float acc1[8];
    const device int8_t* x0_0 = ACT_Q + size_t(row0) * size_t(K_IN) + size_t(fn);
    const device int8_t* x1_0 = ACT_Q + size_t(row1) * size_t(K_IN) + size_t(fn);
    uint a_lo0 = *(const device uint*)(x0_0);
    uint a_lo1 = *(const device uint*)(x1_0);
    uint a_hi0 = *(const device uint*)(x0_0 + 16);
    uint a_hi1 = *(const device uint*)(x1_0 + 16);

    uint m0 = 0u, m1 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
      pw0 = w_u4_0[0];
      pw1 = w_u4_0[8u * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_0[kh_u4];
          pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

        uint m0_nxt = 0u, m1_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_0[kh_nxt];
            pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
          const size_t k_fn = size_t(sl) * 32u + size_t(fn);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32_S(bT, 0, 8, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32_S(bT, 1, 8, m1, s, ws1[s]);

          const device int8_t* x2p = ACT_Q + size_t(row2) * size_t(K_IN) + k_fn;
          const device int8_t* x3p = ACT_Q + size_t(row3) * size_t(K_IN) + k_fn;
          const uint b_lo0 = *(const device uint*)(x2p);
          const uint b_lo1 = *(const device uint*)(x3p);
          const uint b_hi0 = *(const device uint*)(x2p + 16);
          const uint b_hi1 = *(const device uint*)(x3p + 16);

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
          else                  op_a.run(ct_a, bT, cT0);

          H4_REGDIR_STORE4(ct_a, 0,  b_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  b_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  b_hi0);
          H4_REGDIR_STORE4(ct_a, 12, b_hi1);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
            const device int8_t* x0p = ACT_Q + size_t(row0) * size_t(K_IN) + kn_fn;
            const device int8_t* x1p = ACT_Q + size_t(row1) * size_t(K_IN) + kn_fn;
            n_lo0 = *(const device uint*)(x0p);
            n_lo1 = *(const device uint*)(x1p);
            n_hi0 = *(const device uint*)(x0p + 16);
            n_hi1 = *(const device uint*)(x1p + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
          else                  op_a.run(ct_a, bT, cT1);

          a_lo0 = n_lo0;
          a_lo1 = n_lo1;
          a_hi0 = n_hi0;
          a_hi1 = n_hi1;
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
        }
      }

      const size_t as_g_off = size_t(g) * as_stride;
      const float as0 = ACT_S[as_g_off + size_t(row0)];
      const float as1 = ACT_S[as_g_off + size_t(row1)];
      const float as2 = ACT_S[as_g_off + size_t(row2)];
      const float as3 = ACT_S[as_g_off + size_t(row3)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c] = float(cT0[0 + c]) * (as0 * w0);
          acc0[4 + c] = float(cT0[4 + c]) * (as1 * w0);
          acc1[0 + c] = float(cT1[0 + c]) * (as2 * w0);
          acc1[4 + c] = float(cT1[4 + c]) * (as3 * w0);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c] = metal::fma(float(cT0[0 + c]), as0 * w0, acc0[0 + c]);
          acc0[4 + c] = metal::fma(float(cT0[4 + c]), as1 * w0, acc0[4 + c]);
          acc1[0 + c] = metal::fma(float(cT1[0 + c]), as2 * w0, acc1[0 + c]);
          acc1[4 + c] = metal::fma(float(cT1[4 + c]), as3 * w0, acc1[4 + c]);
        }
      }
    }

    // Rows 0..15 are all valid since cnt > 16.
    {
      const float sc0 = float(SCORES[SORTED_PAIR[row0]]);
      device T* y0 = y2_out + size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
          T(acc0[0] * sc0), T(acc0[1] * sc0), T(acc0[2] * sc0), T(acc0[3] * sc0));
    }
    {
      const float sc1 = float(SCORES[SORTED_PAIR[row1]]);
      device T* y1 = y2_out + size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
          T(acc0[4] * sc1), T(acc0[5] * sc1), T(acc0[6] * sc1), T(acc0[7] * sc1));
    }
    if (16 + int(fm) < cnt) {
      const uint r2 = p0 + 16u + uint(fm);
      const float sc2 = float(SCORES[SORTED_PAIR[r2]]);
      device T* y2 = y2_out + size_t(r2) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y2) = metal::vec<T, 4>(
          T(acc1[0] * sc2), T(acc1[1] * sc2), T(acc1[2] * sc2), T(acc1[3] * sc2));
    }
    if (24 + int(fm) < cnt) {
      const uint r3 = p0 + 24u + uint(fm);
      const float sc3 = float(SCORES[SORTED_PAIR[r3]]);
      device T* y3 = y2_out + size_t(r3) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y3) = metal::vec<T, 4>(
          T(acc1[4] * sc3), T(acc1[5] * sc3), T(acc1[6] * sc3), T(acc1[7] * sc3));
    }
  }
} else {
  const size_t ws1_base = (ex_row_base + size_t(n_sg + 16 + int(fn))) * size_t(KG);

  if (TILE_BM_T == 16 || cnt <= 16) {
    auto cT = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint row0 = p0 + uint(metal::min(int(fm), cnt - 1));
    const uint row1 = p0 + uint(metal::min(int(fm) + 8, cnt - 1));
    const device int8_t* xa_base = ACT_Q + size_t(row0) * size_t(K_IN) + size_t(fn);
    const device int8_t* xb_base = ACT_Q + size_t(row1) * size_t(K_IN) + size_t(fn);

    float acc[16];
    uint a_lo0 = *(const device uint*)(xa_base);
    uint a_lo1 = *(const device uint*)(xb_base);
    uint a_hi0 = *(const device uint*)(xa_base + 16);
    uint a_hi1 = *(const device uint*)(xb_base + 16);

    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u), pw2 = uint4(0u), pw3 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
      m2 = wm_u32[16u * ROW_WM_U32_STRIDE];
      m3 = wm_u32[24u * ROW_WM_U32_STRIDE];
      pw0 = w_u4_0[0];
      pw1 = w_u4_0[8u * ROW_U4_STRIDE];
      pw2 = w_u4_0[16u * ROW_U4_STRIDE];
      pw3 = w_u4_0[24u * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
          m2 = wm_u32[16u * ROW_WM_U32_STRIDE + wm_gh];
          m3 = wm_u32[24u * ROW_WM_U32_STRIDE + wm_gh];

          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_0[kh_u4];
          pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_u4];
          pw2 = w_u4_0[16u * ROW_U4_STRIDE + kh_u4];
          pw3 = w_u4_0[24u * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1, ws2, ws3;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);
        H4_REGDIR_TRANSPOSE4(pw2, b3, b0, ws2);
        H4_REGDIR_TRANSPOSE4(pw3, b3, b0, ws3);

        uint m0_nxt = 0u, m1_nxt = 0u, m2_nxt = 0u, m3_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
            m2_nxt = wm_u32[16u * ROW_WM_U32_STRIDE + wm_nxt];
            m3_nxt = wm_u32[24u * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_0[kh_nxt];
            pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_nxt];
            pw2 = w_u4_0[16u * ROW_U4_STRIDE + kh_nxt];
            pw3 = w_u4_0[24u * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32(bT, 0, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 1, m1, s, ws1[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 2, m2, s, ws2[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 3, m3, s, ws3[s]);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const int kn = (sl + 1) * 32;
            n_lo0 = *(const device uint*)(xa_base + kn);
            n_lo1 = *(const device uint*)(xb_base + kn);
            n_hi0 = *(const device uint*)(xa_base + kn + 16);
            n_hi1 = *(const device uint*)(xb_base + kn + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
          else                  op_a.run(ct_a, bT, cT);

          if (has_nxt) {
            a_lo0 = n_lo0;
            a_lo1 = n_lo1;
            a_hi0 = n_hi0;
            a_hi1 = n_hi1;
          }
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
          m2 = m2_nxt;
          m3 = m3_nxt;
        }
      }

      const float as0 = ACT_S[size_t(g) * as_stride + size_t(row0)];
      const float as1 = ACT_S[size_t(g) * as_stride + size_t(row1)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          const float w1 = WS_DN[ws1_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c]  = float(cT[0 + c])  * (as0 * w0);
          acc[4 + c]  = float(cT[4 + c])  * (as1 * w0);
          acc[8 + c]  = float(cT[8 + c])  * (as0 * w1);
          acc[12 + c] = float(cT[12 + c]) * (as1 * w1);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          const float w1 = WS_DN[ws1_base + size_t(c) * size_t(KG) + size_t(g)];
          acc[0 + c]  = metal::fma(float(cT[0 + c]),  as0 * w0, acc[0 + c]);
          acc[4 + c]  = metal::fma(float(cT[4 + c]),  as1 * w0, acc[4 + c]);
          acc[8 + c]  = metal::fma(float(cT[8 + c]),  as0 * w1, acc[8 + c]);
          acc[12 + c] = metal::fma(float(cT[12 + c]), as1 * w1, acc[12 + c]);
        }
      }
    }

    if (int(fm) < cnt) {
      const float sc0 = float(SCORES[SORTED_PAIR[row0]]);
      device T* y0 = y2_out + size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
          T(acc[0] * sc0), T(acc[1] * sc0), T(acc[2] * sc0), T(acc[3] * sc0));
      *(device metal::vec<T, 4>*)(y0 + 16) = metal::vec<T, 4>(
          T(acc[8] * sc0), T(acc[9] * sc0), T(acc[10] * sc0), T(acc[11] * sc0));
    }
    if (int(fm) + 8 < cnt) {
      const float sc1 = float(SCORES[SORTED_PAIR[row1]]);
      device T* y1 = y2_out + size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
          T(acc[4] * sc1), T(acc[5] * sc1), T(acc[6] * sc1), T(acc[7] * sc1));
      *(device metal::vec<T, 4>*)(y1 + 16) = metal::vec<T, 4>(
          T(acc[12] * sc1), T(acc[13] * sc1), T(acc[14] * sc1), T(acc[15] * sc1));
    }
  } else if constexpr (TILE_BM_T == 32) {
    // Dual-M-step path (17 <= cnt <= 32): loads & decodes W_DN_Q/W_DN_M/WS_DN ONCE across both 16-row blocks!
    auto cT0 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();
    auto cT1 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint row0 = p0 + uint(fm);
    const uint row1 = p0 + uint(fm) + 8u;
    const uint row2 = p0 + uint(metal::min(16 + int(fm), cnt - 1));
    const uint row3 = p0 + uint(metal::min(24 + int(fm), cnt - 1));

    float acc0[16];
    float acc1[16];
    const device int8_t* x0_0 = ACT_Q + size_t(row0) * size_t(K_IN) + size_t(fn);
    const device int8_t* x1_0 = ACT_Q + size_t(row1) * size_t(K_IN) + size_t(fn);
    uint a_lo0 = *(const device uint*)(x0_0);
    uint a_lo1 = *(const device uint*)(x1_0);
    uint a_hi0 = *(const device uint*)(x0_0 + 16);
    uint a_hi1 = *(const device uint*)(x1_0 + 16);

    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    uint4 pw0 = uint4(0u), pw1 = uint4(0u), pw2 = uint4(0u), pw3 = uint4(0u);
    if constexpr (W_PREF_T != 0) {
      m0 = wm_u32[0];
      m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
      m2 = wm_u32[16u * ROW_WM_U32_STRIDE];
      m3 = wm_u32[24u * ROW_WM_U32_STRIDE];
      pw0 = w_u4_0[0];
      pw1 = w_u4_0[8u * ROW_U4_STRIDE];
      pw2 = w_u4_0[16u * ROW_U4_STRIDE];
      pw3 = w_u4_0[24u * ROW_U4_STRIDE];
    }

    for (int g = 0; g < KG; ++g) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 2; ++h) {
        const int gh = g * 2 + h;
        if constexpr (W_PREF_T == 0) {
          const size_t wm_gh = size_t(gh);
          m0 = wm_u32[wm_gh];
          m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
          m2 = wm_u32[16u * ROW_WM_U32_STRIDE + wm_gh];
          m3 = wm_u32[24u * ROW_WM_U32_STRIDE + wm_gh];

          const size_t kh_u4 = size_t(gh) * 4u;
          pw0 = w_u4_0[kh_u4];
          pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_u4];
          pw2 = w_u4_0[16u * ROW_U4_STRIDE + kh_u4];
          pw3 = w_u4_0[24u * ROW_U4_STRIDE + kh_u4];
        }

        uint4 ws0, ws1, ws2, ws3;
        H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
        H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);
        H4_REGDIR_TRANSPOSE4(pw2, b3, b0, ws2);
        H4_REGDIR_TRANSPOSE4(pw3, b3, b0, ws3);

        uint m0_nxt = 0u, m1_nxt = 0u, m2_nxt = 0u, m3_nxt = 0u;
        if constexpr (W_PREF_T != 0) {
          if (gh + 1 < KG * 2) {
            const size_t wm_nxt = size_t(gh + 1);
            const size_t kh_nxt = size_t(gh + 1) * 4u;
            m0_nxt = wm_u32[wm_nxt];
            m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
            m2_nxt = wm_u32[16u * ROW_WM_U32_STRIDE + wm_nxt];
            m3_nxt = wm_u32[24u * ROW_WM_U32_STRIDE + wm_nxt];
            pw0 = w_u4_0[kh_nxt];
            pw1 = w_u4_0[8u * ROW_U4_STRIDE + kh_nxt];
            pw2 = w_u4_0[16u * ROW_U4_STRIDE + kh_nxt];
            pw3 = w_u4_0[24u * ROW_U4_STRIDE + kh_nxt];
          }
        }

        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
          const int sl = g * 8 + h * 4 + s;
          const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
          const size_t k_fn = size_t(sl) * 32u + size_t(fn);

          H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
          H4_REGDIR_STORE4(ct_a, 12, a_hi1);

          H4_REGDIR_DECODE_ROW_U32(bT, 0, m0, s, ws0[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 1, m1, s, ws1[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 2, m2, s, ws2[s]);
          H4_REGDIR_DECODE_ROW_U32(bT, 3, m3, s, ws3[s]);

          const device int8_t* x2p = ACT_Q + size_t(row2) * size_t(K_IN) + k_fn;
          const device int8_t* x3p = ACT_Q + size_t(row3) * size_t(K_IN) + k_fn;
          const uint b_lo0 = *(const device uint*)(x2p);
          const uint b_lo1 = *(const device uint*)(x3p);
          const uint b_hi0 = *(const device uint*)(x2p + 16);
          const uint b_hi1 = *(const device uint*)(x3p + 16);

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
          else                  op_a.run(ct_a, bT, cT0);

          H4_REGDIR_STORE4(ct_a, 0,  b_lo0);
          H4_REGDIR_STORE4(ct_a, 4,  b_lo1);
          H4_REGDIR_STORE4(ct_a, 8,  b_hi0);
          H4_REGDIR_STORE4(ct_a, 12, b_hi1);

          uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
          if (has_nxt) {
            const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
            const device int8_t* x0p = ACT_Q + size_t(row0) * size_t(K_IN) + kn_fn;
            const device int8_t* x1p = ACT_Q + size_t(row1) * size_t(K_IN) + kn_fn;
            n_lo0 = *(const device uint*)(x0p);
            n_lo1 = *(const device uint*)(x1p);
            n_hi0 = *(const device uint*)(x0p + 16);
            n_hi1 = *(const device uint*)(x1p + 16);
          }

          if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
          else                  op_a.run(ct_a, bT, cT1);

          a_lo0 = n_lo0;
          a_lo1 = n_lo1;
          a_hi0 = n_hi0;
          a_hi1 = n_hi1;
        }

        if constexpr (W_PREF_T != 0) {
          m0 = m0_nxt;
          m1 = m1_nxt;
          m2 = m2_nxt;
          m3 = m3_nxt;
        }
      }

      const size_t as_g_off = size_t(g) * as_stride;
      const float as0 = ACT_S[as_g_off + size_t(row0)];
      const float as1 = ACT_S[as_g_off + size_t(row1)];
      const float as2 = ACT_S[as_g_off + size_t(row2)];
      const float as3 = ACT_S[as_g_off + size_t(row3)];
      if (g == 0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          const float w1 = WS_DN[ws1_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c]  = float(cT0[0 + c])  * (as0 * w0);
          acc0[4 + c]  = float(cT0[4 + c])  * (as1 * w0);
          acc0[8 + c]  = float(cT0[8 + c])  * (as0 * w1);
          acc0[12 + c] = float(cT0[12 + c]) * (as1 * w1);
          acc1[0 + c]  = float(cT1[0 + c])  * (as2 * w0);
          acc1[4 + c]  = float(cT1[4 + c])  * (as3 * w0);
          acc1[8 + c]  = float(cT1[8 + c])  * (as2 * w1);
          acc1[12 + c] = float(cT1[12 + c]) * (as3 * w1);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float w0 = WS_DN[ws0_base + size_t(c) * size_t(KG) + size_t(g)];
          const float w1 = WS_DN[ws1_base + size_t(c) * size_t(KG) + size_t(g)];
          acc0[0 + c]  = metal::fma(float(cT0[0 + c]),  as0 * w0, acc0[0 + c]);
          acc0[4 + c]  = metal::fma(float(cT0[4 + c]),  as1 * w0, acc0[4 + c]);
          acc0[8 + c]  = metal::fma(float(cT0[8 + c]),  as0 * w1, acc0[8 + c]);
          acc0[12 + c] = metal::fma(float(cT0[12 + c]), as1 * w1, acc0[12 + c]);
          acc1[0 + c]  = metal::fma(float(cT1[0 + c]),  as2 * w0, acc1[0 + c]);
          acc1[4 + c]  = metal::fma(float(cT1[4 + c]),  as3 * w0, acc1[4 + c]);
          acc1[8 + c]  = metal::fma(float(cT1[8 + c]),  as2 * w1, acc1[8 + c]);
          acc1[12 + c] = metal::fma(float(cT1[12 + c]), as3 * w1, acc1[12 + c]);
        }
      }
    }

    // Rows 0..15 are all valid since cnt > 16.
    {
      const float sc0 = float(SCORES[SORTED_PAIR[row0]]);
      device T* y0 = y2_out + size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y0) = metal::vec<T, 4>(
          T(acc0[0] * sc0), T(acc0[1] * sc0), T(acc0[2] * sc0), T(acc0[3] * sc0));
      *(device metal::vec<T, 4>*)(y0 + 16) = metal::vec<T, 4>(
          T(acc0[8] * sc0), T(acc0[9] * sc0), T(acc0[10] * sc0), T(acc0[11] * sc0));
    }
    {
      const float sc1 = float(SCORES[SORTED_PAIR[row1]]);
      device T* y1 = y2_out + size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y1) = metal::vec<T, 4>(
          T(acc0[4] * sc1), T(acc0[5] * sc1), T(acc0[6] * sc1), T(acc0[7] * sc1));
      *(device metal::vec<T, 4>*)(y1 + 16) = metal::vec<T, 4>(
          T(acc0[12] * sc1), T(acc0[13] * sc1), T(acc0[14] * sc1), T(acc0[15] * sc1));
    }
    if (16 + int(fm) < cnt) {
      const uint r2 = p0 + 16u + uint(fm);
      const float sc2 = float(SCORES[SORTED_PAIR[r2]]);
      device T* y2 = y2_out + size_t(r2) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y2) = metal::vec<T, 4>(
          T(acc1[0] * sc2), T(acc1[1] * sc2), T(acc1[2] * sc2), T(acc1[3] * sc2));
      *(device metal::vec<T, 4>*)(y2 + 16) = metal::vec<T, 4>(
          T(acc1[8] * sc2), T(acc1[9] * sc2), T(acc1[10] * sc2), T(acc1[11] * sc2));
    }
    if (24 + int(fm) < cnt) {
      const uint r3 = p0 + 24u + uint(fm);
      const float sc3 = float(SCORES[SORTED_PAIR[r3]]);
      device T* y3 = y2_out + size_t(r3) * size_t(N_OUT) + size_t(n_sg + int(fn));
      *(device metal::vec<T, 4>*)(y3) = metal::vec<T, 4>(
          T(acc1[4] * sc3), T(acc1[5] * sc3), T(acc1[6] * sc3), T(acc1[7] * sc3));
      *(device metal::vec<T, 4>*)(y3 + 16) = metal::vec<T, 4>(
          T(acc1[12] * sc3), T(acc1[13] * sc3), T(acc1[14] * sc3), T(acc1[15] * sc3));
    }
  }
}

#elif HINT4_MOE_MODE == 38

// Wave 20 Multi-TG Parallel Route Pass 1 (P > 512, E <= 256):
//   Grid: (B * 256, 1, 1), TG: (256, 1, 1), where B = ceil(P / 256) (3 <= B <= 32).
//   SMEM: 8,192 B (8 SG-private 256-entry bitmasks -> zero cross-SG atomic contention, 2 barriers total).
//   Emits LOCAL_RANK[P] u8 (exact within-256-chunk deterministic rank 0..255) and BLOCK_HIST[B, 256] u32.
static_assert(E >= 1 && E <= 256, "HINT4_MOE_MODE 38 requires 1 <= E <= 256");

const uint b = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint total_pairs = uint(INDS_shape[0]);
const uint p = b * 256u + tid;

threadgroup atomic_uint sg_mask[8][256] __attribute__((aligned(16)));
#pragma clang loop unroll(full)
for (uint s_i = 0u; s_i < 8u; ++s_i) {
  atomic_store_explicit(&sg_mask[s_i][tid], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint ex = (p < total_pairs) ? uint(INDS[p]) : uint(E);
if (ex < uint(E)) {
  atomic_fetch_or_explicit(&sg_mask[sg][ex], 1u << lane, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (p < total_pairs) {
  uint rank = 0u;
  if (ex < uint(E)) {
    rank = metal::popcount(atomic_load_explicit(&sg_mask[sg][ex], memory_order_relaxed) & ((1u << lane) - 1u));
    for (uint s_i = 0u; s_i < sg; ++s_i) {
      rank += metal::popcount(atomic_load_explicit(&sg_mask[s_i][ex], memory_order_relaxed));
    }
  }
  LOCAL_RANK[p] = uchar(rank);
}

uint cnt = 0u;
if (tid < uint(E)) {
  #pragma clang loop unroll(full)
  for (uint s_i = 0u; s_i < 8u; ++s_i) {
    cnt += metal::popcount(atomic_load_explicit(&sg_mask[s_i][tid], memory_order_relaxed));
  }
}
BLOCK_HIST[size_t(b) * 256u + size_t(tid)] = cnt;

#elif HINT4_MOE_MODE == 39

#ifndef EMIT_INV_PAIR
#define EMIT_INV_PAIR 0
#endif
#ifndef PAR_SINGLE_PASS
#define PAR_SINGLE_PASS 0
#endif

// Wave 20 Deterministic Parallel Route:
//   - PAR_SINGLE_PASS == 1 (P <= 512): 1-launch, 1-TG parallel scatter (zero serial while(m_bits), coalesced INV_PAIR, 1x INDS read).
//   - PAR_SINGLE_PASS == 0 (512 < P <= 8192): Pass 2 across B = ceil(P / 256) TGs in parallel (zero serial while(m_bits),
//     coalesced INV_PAIR, 2 barriers, 1,152 B SMEM).
//   Outputs bit-for-bit identical SORTED_PAIR[P], RMAP[P], TILES[max_tiles, 4], TILE_META[4], and optional INV_PAIR[P].
static_assert(E >= 1 && E <= 256, "HINT4_MOE_MODE 39 requires 1 <= E <= 256");
static_assert(TILE_BM == 16 || TILE_BM == 32, "HINT4_MOE_MODE 39 requires TILE_BM == 16 or 32");
static_assert(TOPK >= 1, "HINT4_MOE_MODE 39 requires TOPK >= 1");
static_assert(HOT_MIN_M >= 1 && HOT_MIN_M <= 32, "HINT4_MOE_MODE 39 requires 1 <= HOT_MIN_M <= 32");

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint total_pairs = uint(INDS_shape[0]);
const uint max_tiles = (TILE_BM == 32 && uint(HOT_MIN_M) <= 17u)
    ? metal::max(1u, metal::min(uint(E), total_pairs) + total_pairs / 32u)
    : metal::max(1u, metal::min(uint(E), total_pairs) + total_pairs / 16u);

#if PAR_SINGLE_PASS != 0
struct Smem39Fast {
  atomic_uint masks[16][256]; // 16,384 B
  uint exp_off[256];          //  1,024 B
  uint w_pair[8];             //     32 B
  uint w_tbig[8];             //     32 B
  uint w_tsml[8];             //     32 B
  uint w_act[8];              //     32 B
};
threadgroup Smem39Fast smem39f __attribute__((aligned(16)));

const uint groups = (total_pairs + 31u) >> 5;
for (uint j = 0u; j < groups; ++j) {
  atomic_store_explicit(&smem39f.masks[j][tid], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint ex0 = (tid < total_pairs) ? uint(INDS[tid]) : uint(E);
const uint ex1 = (tid + 256u < total_pairs) ? uint(INDS[tid + 256u]) : uint(E);
if (ex0 < uint(E)) {
  atomic_fetch_or_explicit(&smem39f.masks[sg][ex0], 1u << lane, memory_order_relaxed);
}
if (ex1 < uint(E)) {
  atomic_fetch_or_explicit(&smem39f.masks[sg + 8u][ex1], 1u << lane, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint count = 0u;
if (tid < uint(E)) {
  for (uint j = 0u; j < groups; ++j) {
    count += metal::popcount(atomic_load_explicit(&smem39f.masks[j][tid], memory_order_relaxed));
  }
}

uint nt_big = 0u;
uint nt_sml = 0u;
if (count > 0u) {
  if (TILE_BM == 32) {
    const uint q32 = count >> 5;
    const uint r32 = count & 31u;
    if (r32 >= uint(HOT_MIN_M)) {
      nt_big = q32 + 1u;
      nt_sml = 0u;
    } else {
      nt_big = q32;
      nt_sml = (r32 + 15u) >> 4;
    }
  } else {
    const bool is_big = (count > 16u);
    nt_big = is_big ? ((count + 15u) >> 4) : 0u;
    nt_sml = (!is_big) ? 1u : 0u;
  }
}
const uint is_a = (count > 0u) ? 1u : 0u;

const uint p_pre = simd_prefix_exclusive_sum(count);
const uint tb_pre = simd_prefix_exclusive_sum(nt_big);
const uint ts_pre = simd_prefix_exclusive_sum(nt_sml);
const uint act_pre = simd_prefix_exclusive_sum(is_a);
if (lane == 31u) {
  smem39f.w_pair[sg] = p_pre + count;
  smem39f.w_tbig[sg] = tb_pre + nt_big;
  smem39f.w_tsml[sg] = ts_pre + nt_sml;
  smem39f.w_act[sg] = act_pre + is_a;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint p_off = 0u, tb_off = 0u, ts_off = 0u, act_off = 0u, tot_big = 0u;
#pragma clang loop unroll(full)
for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
  const uint wp_s = smem39f.w_pair[s_idx];
  const uint wtb_s = smem39f.w_tbig[s_idx];
  const uint wts_s = smem39f.w_tsml[s_idx];
  const uint wa_s = smem39f.w_act[s_idx];
  tot_big += wtb_s;
  if (s_idx < sg) {
    p_off += wp_s;
    tb_off += wtb_s;
    ts_off += wts_s;
    act_off += wa_s;
  }
}
const uint p_base = p_off + p_pre;
const uint tb_base = tb_off + tb_pre;
const uint ts_base = tot_big + ts_off + ts_pre;

smem39f.exp_off[tid] = p_base;

for (uint j = 0u; j < nt_big; ++j) {
  const uint dst_t = tb_base + j;
  if (dst_t < max_tiles) {
    ((device uint4*)TILES)[dst_t] = uint4(tid, p_base + j * uint(TILE_BM), metal::min(uint(TILE_BM), count - j * uint(TILE_BM)), 0u);
  }
}
if (nt_sml != 0u) {
  const uint p_sml0 = p_base + nt_big * uint(TILE_BM);
  const uint c_rem = count - nt_big * uint(TILE_BM);
  for (uint j = 0u; j < nt_sml; ++j) {
    const uint dst_t = ts_base + j;
    if (dst_t < max_tiles) {
      ((device uint4*)TILES)[dst_t] = uint4(tid, p_sml0 + j * 16u, metal::min(16u, c_rem - j * 16u), 0u);
    }
  }
}
if (tid == 255u) {
  const uint tot_tiles = ts_base + nt_sml;
  TILE_META[0] = act_off + act_pre + is_a;
  TILE_META[1] = tot_tiles;
  TILE_META[2] = tot_big;
  TILE_META[3] = tot_tiles - tot_big;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint lane_mask = (1u << lane) - 1u;
if (ex0 < uint(E)) {
  uint r0 = metal::popcount(atomic_load_explicit(&smem39f.masks[sg][ex0], memory_order_relaxed) & lane_mask);
  for (uint g = 0u; g < sg; ++g) {
    r0 += metal::popcount(atomic_load_explicit(&smem39f.masks[g][ex0], memory_order_relaxed));
  }
  const uint wp0 = smem39f.exp_off[ex0] + r0;
  SORTED_PAIR[wp0] = tid;
  RMAP[wp0] = tid / uint(TOPK);
#if EMIT_INV_PAIR
  INV_PAIR[tid] = wp0;
#endif
}
if (ex1 < uint(E)) {
  const uint sg1 = sg + 8u;
  uint r1 = metal::popcount(atomic_load_explicit(&smem39f.masks[sg1][ex1], memory_order_relaxed) & lane_mask);
  for (uint g = 0u; g < sg1; ++g) {
    r1 += metal::popcount(atomic_load_explicit(&smem39f.masks[g][ex1], memory_order_relaxed));
  }
  const uint p1 = tid + 256u;
  const uint wp1 = smem39f.exp_off[ex1] + r1;
  SORTED_PAIR[wp1] = p1;
  RMAP[wp1] = p1 / uint(TOPK);
#if EMIT_INV_PAIR
  INV_PAIR[p1] = wp1;
#endif
}

#else

static_assert(NUM_BLOCKS >= 1 && NUM_BLOCKS <= 32, "HINT4_MOE_MODE 39 requires 1 <= NUM_BLOCKS <= 32");
const uint b = threadgroup_position_in_grid.x;

threadgroup uint exp_off[256];
threadgroup uint w_pair[8];
threadgroup uint w_tbig[8];
threadgroup uint w_tsml[8];
threadgroup uint w_act[8];

uint prev_b = 0u;
uint count = 0u;
if (tid < uint(E)) {
  for (uint k = 0u; k < uint(NUM_BLOCKS); ++k) {
    const uint c_k = BLOCK_HIST[size_t(k) * 256u + size_t(tid)];
    if (k < b) prev_b += c_k;
    count += c_k;
  }
}

const uint p_pre = simd_prefix_exclusive_sum(count);
if (lane == 31u) {
  w_pair[sg] = p_pre + count;
}

uint nt_big = 0u;
uint nt_sml = 0u;
uint is_a = 0u;
uint tb_pre = 0u;
uint ts_pre = 0u;
uint act_pre = 0u;
if (b == 0u) {
  if (count > 0u) {
    if (TILE_BM == 32) {
      const uint q32 = count >> 5;
      const uint r32 = count & 31u;
      if (r32 >= uint(HOT_MIN_M)) {
        nt_big = q32 + 1u;
        nt_sml = 0u;
      } else {
        nt_big = q32;
        nt_sml = (r32 + 15u) >> 4;
      }
    } else {
      const bool is_big = (count > 16u);
      nt_big = is_big ? ((count + 15u) >> 4) : 0u;
      nt_sml = (!is_big) ? 1u : 0u;
    }
    is_a = 1u;
  }
  tb_pre = simd_prefix_exclusive_sum(nt_big);
  ts_pre = simd_prefix_exclusive_sum(nt_sml);
  act_pre = simd_prefix_exclusive_sum(is_a);
  if (lane == 31u) {
    w_tbig[sg] = tb_pre + nt_big;
    w_tsml[sg] = ts_pre + nt_sml;
    w_act[sg] = act_pre + is_a;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint p_off = 0u;
#pragma clang loop unroll(full)
for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
  if (s_idx < sg) p_off += w_pair[s_idx];
}
const uint p_base = p_off + p_pre;
exp_off[tid] = p_base + prev_b;

if (b == 0u) {
  uint tb_off = 0u, ts_off = 0u, act_off = 0u, tot_big = 0u;
  #pragma clang loop unroll(full)
  for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
    const uint wtb_s = w_tbig[s_idx];
    const uint wts_s = w_tsml[s_idx];
    const uint wa_s = w_act[s_idx];
    tot_big += wtb_s;
    if (s_idx < sg) {
      tb_off += wtb_s;
      ts_off += wts_s;
      act_off += wa_s;
    }
  }
  const uint tb_base = tb_off + tb_pre;
  const uint ts_base = tot_big + ts_off + ts_pre;

  for (uint j = 0u; j < nt_big; ++j) {
    const uint dst_t = tb_base + j;
    if (dst_t < max_tiles) {
      ((device uint4*)TILES)[dst_t] = uint4(tid, p_base + j * uint(TILE_BM), metal::min(uint(TILE_BM), count - j * uint(TILE_BM)), 0u);
    }
  }
  if (nt_sml != 0u) {
    const uint p_sml0 = p_base + nt_big * uint(TILE_BM);
    const uint c_rem = count - nt_big * uint(TILE_BM);
    for (uint j = 0u; j < nt_sml; ++j) {
      const uint dst_t = ts_base + j;
      if (dst_t < max_tiles) {
        ((device uint4*)TILES)[dst_t] = uint4(tid, p_sml0 + j * 16u, metal::min(16u, c_rem - j * 16u), 0u);
      }
    }
  }
  if (tid == 255u) {
    const uint tot_tiles = ts_base + nt_sml;
    TILE_META[0] = act_off + act_pre + is_a;
    TILE_META[1] = tot_tiles;
    TILE_META[2] = tot_big;
    TILE_META[3] = tot_tiles - tot_big;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint p = b * 256u + tid;
if (p < total_pairs) {
  const uint ex = uint(INDS[p]);
  if (ex < uint(E)) {
    const uint wp = exp_off[ex] + uint(LOCAL_RANK[p]);
    SORTED_PAIR[wp] = p;
    RMAP[wp] = p / uint(TOPK);
#if EMIT_INV_PAIR
    INV_PAIR[p] = wp;
#endif
  }
}

#endif

#elif HINT4_MOE_MODE == 40

// Wave 30C Fused Register-Direct bT INT8-NAX Stage-1 Gate+Up+SwiGLU + 0-ULP rotQuant256 (L4G16-H256-B256F):
//   Computes a full 256-col Hadamard block per TG (n_blocks = INTER / 256 = 2 for Qwen4 INTER = 512),
//   eliminating ACT_SW [P, INTER] bf16 allocation/write/read and 40 separate rotQuant256 dispatches.
//   TILE_BM_T in {16, 32}: SMEM = 8,192 B (BM=16) or 16,384 B (BM=32) with XOR-swizzled bf16 layout
//   for bank-conflict-free uint4 reads in rotQuant256 and 1 single threadgroup_barrier per TG.
//   BN_SG_T in {16, 32}, NSG_T in {4, 8}, W_PREF_T in {0, 1}, GRID_SWAP_T in {0, 1}, BK = 32.
//   0-ULP bit-exact with MODE 36 + MODE 26 (rotQuant256); zero float atomics.
//   Outputs: ACT_Q [total_pairs, INTER] int8, ACT_S [INTER / 256, total_pairs] float32.
static_assert(HINT4_N_LUT == 16 && GROUP_SIZE == 16, "HINT4_MOE_MODE 40 requires HINT4_N_LUT == 16 and GROUP_SIZE == 16");
static_assert(TILE_BM_T == 16 || TILE_BM_T == 32, "HINT4_MOE_MODE 40 requires TILE_BM_T == 16 or 32");
static_assert(BN_SG_T == 16 || BN_SG_T == 32, "HINT4_MOE_MODE 40 requires BN_SG_T == 16 or 32");
static_assert(W_PREF_T == 0 || W_PREF_T == 1, "HINT4_MOE_MODE 40 requires W_PREF_T == 0 or 1");
static_assert(NSG_T == 4 || NSG_T == 8, "HINT4_MOE_MODE 40 requires NSG_T == 4 or 8");
static_assert(GRID_SWAP_T == 0 || GRID_SWAP_T == 1, "HINT4_MOE_MODE 40 requires GRID_SWAP_T == 0 or 1");
static_assert(K >= 256 && (K % 256) == 0, "HINT4_MOE_MODE 40 requires K multiple of 256");
static_assert(INTER >= 256 && (INTER % 256) == 0, "HINT4_MOE_MODE 40 requires INTER multiple of 256");
static_assert((256 % (NSG_T * (BN_SG_T / 2))) == 0, "HINT4_MOE_MODE 40 requires NSG_T*(BN_SG_T/2) to divide 256");

using namespace mpp::tensor_ops;
constexpr int GATE_SG = BN_SG_T / 2;
constexpr int PASS_COLS = NSG_T * GATE_SG;
constexpr int N_PASSES = 256 / PASS_COLS;
constexpr int SMEM_ROWS = TILE_BM_T;
constexpr int KG = K / 256;
constexpr size_t ROW_U4_STRIDE = size_t(K / 32);
constexpr size_t ROW_WM_U32_STRIDE = size_t(KG) * 2u;

threadgroup bfloat sw_smem[SMEM_ROWS][256] __attribute__((aligned(16)));

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint h_blk = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile_idx = (GRID_SWAP_T != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint tile_cnt = TILE_META[1];
if (h_blk >= uint(INTER / 256) || tile_idx >= tile_cnt) return;

const size_t t_off = size_t(tile_idx) * 4u;
const uint ex = TILES[t_off + 0u];
const uint p0 = TILES[t_off + 1u];
const int cnt_raw = int(TILES[t_off + 2u]);
if (cnt_raw <= 0) return;
const int cnt = metal::min(cnt_raw, TILE_BM_T);

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const uint fn_idx = ((lane >> 2) & 2u) | (lane & 1u);
const short fn = short(fn_idx * 4u);
const bool b3 = ((lane >> 3) & 1u) != 0u;
const bool b0 = (lane & 1u) != 0u;
const uint fm_swz = uint(fm) << 1;

const int n_base = int(h_blk) * 256;
const size_t xs_rows = size_t(XS_shape[1]);
const size_t ex_row_base = size_t(ex) * size_t(2 * INTER);

constexpr auto desc_m = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(16, BN_SG_T, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroup> op_m;
matmul2d<desc_a, execution_simdgroup> op_a;
auto ct_a = op_m.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto bT = op_m.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

if constexpr (BN_SG_T == 16) {
  const int r_lo = int(fm) + (b3 ? 8 : 0);

  if (TILE_BM_T == 16 || cnt <= 16) {
    auto cT = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(metal::min(int(fm), cnt - 1))];
    const uint tok1 = RMAP[p0 + uint(metal::min(int(fm) + 8, cnt - 1))];
    const device int8_t* xa_base = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* xb_base = XQ + size_t(tok1) * size_t(K) + size_t(fn);

    for (int pass = 0; pass < N_PASSES; ++pass) {
      const int n_local = pass * PASS_COLS + int(sgid) * GATE_SG;
      const int n_g = n_base + n_local;
      const size_t w_row0 = ex_row_base + size_t(n_g + int(fm));
      const device uint4* w_u4_g0 = (const device uint4*)(W_Q + w_row0 * size_t(K / 2)) + size_t(fn_idx);
      const device uint* wm_u32 = ((const device uint*)W_M) + w_row0 * ROW_WM_U32_STRIDE;
      const size_t ws_lane_base = (ex_row_base + size_t(b3 ? (INTER + n_g + int(fn) - 8) : (n_g + int(fn)))) * size_t(KG);
      const uint col_u2 = uint(n_local + int(fn & 7)) >> 2;

      float acc[8];
      uint a_lo0 = *(const device uint*)(xa_base);
      uint a_lo1 = *(const device uint*)(xb_base);
      uint a_hi0 = *(const device uint*)(xa_base + 16);
      uint a_hi1 = *(const device uint*)(xb_base + 16);

      uint m0 = 0u, m1 = 0u;
      uint4 pw0 = uint4(0u), pw1 = uint4(0u);
      if constexpr (W_PREF_T != 0) {
        m0 = wm_u32[0];
        m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
        pw0 = w_u4_g0[0];
        pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
      }

      for (int g = 0; g < KG; ++g) {
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h) {
          const int gh = g * 2 + h;
          if constexpr (W_PREF_T == 0) {
            const size_t wm_gh = size_t(gh);
            m0 = wm_u32[wm_gh];
            m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
            const size_t kh_u4 = size_t(gh) * 4u;
            pw0 = w_u4_g0[kh_u4];
            pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
          }

          uint4 ws0, ws1;
          H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
          H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

          uint m0_nxt = 0u, m1_nxt = 0u;
          if constexpr (W_PREF_T != 0) {
            if (gh + 1 < KG * 2) {
              const size_t wm_nxt = size_t(gh + 1);
              const size_t kh_nxt = size_t(gh + 1) * 4u;
              m0_nxt = wm_u32[wm_nxt];
              m1_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
              pw0 = w_u4_g0[kh_nxt];
              pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
            }
          }

          #pragma clang loop unroll(full)
          for (int s = 0; s < 4; ++s) {
            const int sl = g * 8 + h * 4 + s;
            const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

            H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
            H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
            H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
            H4_REGDIR_STORE4(ct_a, 12, a_hi1);

            H4_REGDIR_DECODE_ROW_U32_S(bT, 0, 8, m0, s, ws0[s]);
            H4_REGDIR_DECODE_ROW_U32_S(bT, 1, 8, m1, s, ws1[s]);

            uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
            if (has_nxt) {
              const int kn = (sl + 1) * 32;
              n_lo0 = *(const device uint*)(xa_base + kn);
              n_lo1 = *(const device uint*)(xb_base + kn);
              n_hi0 = *(const device uint*)(xa_base + kn + 16);
              n_hi1 = *(const device uint*)(xb_base + kn + 16);
            }

            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
            else                  op_a.run(ct_a, bT, cT);

            if (has_nxt) {
              a_lo0 = n_lo0;
              a_lo1 = n_lo1;
              a_hi0 = n_hi0;
              a_hi1 = n_hi1;
            }
          }

          if constexpr (W_PREF_T != 0) {
            m0 = m0_nxt;
            m1 = m1_nxt;
          }
        }

        const float xs0 = XS[size_t(g) * xs_rows + size_t(tok0)];
        const float xs1 = XS[size_t(g) * xs_rows + size_t(tok1)];
        if (g == 0) {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
            acc[0 + c] = float(cT[0 + c]) * (xs0 * wv);
            acc[4 + c] = float(cT[4 + c]) * (xs1 * wv);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
            acc[0 + c] = metal::fma(float(cT[0 + c]), xs0 * wv, acc[0 + c]);
            acc[4 + c] = metal::fma(float(cT[4 + c]), xs1 * wv, acc[4 + c]);
          }
        }
      }

      metal::vec<bfloat, 4> sw;
      #pragma clang loop unroll(full)
      for (short c = 0; c < 4; ++c) {
        const float partner = simd_shuffle_xor(b3 ? acc[0 + c] : acc[4 + c], ushort(8));
        const float gv = b3 ? partner : acc[0 + c];
        const float uv = b3 ? acc[4 + c] : partner;
        sw[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
      }
      if (r_lo < cnt) {
        const uint swz_col = (col_u2 ^ fm_swz) << 2;
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[r_lo][swz_col]) = sw;
      }
    }
  } else if constexpr (TILE_BM_T == 32) {
    // Zero-spill dual-M-step path (17 <= cnt <= 32): 2x weight reuse across both 16-row blocks!
    auto cT0 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();
    auto cT1 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(fm)];
    const uint tok1 = RMAP[p0 + uint(fm) + 8u];
    const uint tok2 = RMAP[p0 + uint(metal::min(16 + int(fm), cnt - 1))];
    const uint tok3 = RMAP[p0 + uint(metal::min(24 + int(fm), cnt - 1))];
    const device int8_t* x0_0 = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* x1_0 = XQ + size_t(tok1) * size_t(K) + size_t(fn);

    for (int pass = 0; pass < N_PASSES; ++pass) {
      const int n_local = pass * PASS_COLS + int(sgid) * GATE_SG;
      const int n_g = n_base + n_local;
      const size_t w_row0 = ex_row_base + size_t(n_g + int(fm));
      const device uint4* w_u4_g0 = (const device uint4*)(W_Q + w_row0 * size_t(K / 2)) + size_t(fn_idx);
      const device uint* wm_u32 = ((const device uint*)W_M) + w_row0 * ROW_WM_U32_STRIDE;
      const size_t ws_lane_base = (ex_row_base + size_t(b3 ? (INTER + n_g + int(fn) - 8) : (n_g + int(fn)))) * size_t(KG);
      const uint swz_col = ((uint(n_local + int(fn & 7)) >> 2) ^ fm_swz) << 2;

      float acc0[8];
      float acc1[8];
      uint a_lo0 = *(const device uint*)(x0_0);
      uint a_lo1 = *(const device uint*)(x1_0);
      uint a_hi0 = *(const device uint*)(x0_0 + 16);
      uint a_hi1 = *(const device uint*)(x1_0 + 16);

      uint m0 = 0u, m1 = 0u;
      uint4 pw0 = uint4(0u), pw1 = uint4(0u);
      if constexpr (W_PREF_T != 0) {
        m0 = wm_u32[0];
        m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
        pw0 = w_u4_g0[0];
        pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
      }

      for (int g = 0; g < KG; ++g) {
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h) {
          const int gh = g * 2 + h;
          if constexpr (W_PREF_T == 0) {
            const size_t wm_gh = size_t(gh);
            m0 = wm_u32[wm_gh];
            m1 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
            const size_t kh_u4 = size_t(gh) * 4u;
            pw0 = w_u4_g0[kh_u4];
            pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
          }

          uint4 ws0, ws1;
          H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
          H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);

          uint m0_nxt = 0u, m1_nxt = 0u;
          if constexpr (W_PREF_T != 0) {
            if (gh + 1 < KG * 2) {
              const size_t wm_nxt = size_t(gh + 1);
              const size_t kh_nxt = size_t(gh + 1) * 4u;
              m0_nxt = wm_u32[wm_nxt];
              m1_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
              pw0 = w_u4_g0[kh_nxt];
              pw1 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
            }
          }

          #pragma clang loop unroll(full)
          for (int s = 0; s < 4; ++s) {
            const int sl = g * 8 + h * 4 + s;
            const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
            const size_t k_fn = size_t(sl) * 32u + size_t(fn);

            H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
            H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
            H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
            H4_REGDIR_STORE4(ct_a, 12, a_hi1);

            H4_REGDIR_DECODE_ROW_U32_S(bT, 0, 8, m0, s, ws0[s]);
            H4_REGDIR_DECODE_ROW_U32_S(bT, 1, 8, m1, s, ws1[s]);

            const device int8_t* x2p = XQ + size_t(tok2) * size_t(K) + k_fn;
            const device int8_t* x3p = XQ + size_t(tok3) * size_t(K) + k_fn;
            const uint b_lo0 = *(const device uint*)(x2p);
            const uint b_lo1 = *(const device uint*)(x3p);
            const uint b_hi0 = *(const device uint*)(x2p + 16);
            const uint b_hi1 = *(const device uint*)(x3p + 16);

            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
            else                  op_a.run(ct_a, bT, cT0);

            H4_REGDIR_STORE4(ct_a, 0,  b_lo0);
            H4_REGDIR_STORE4(ct_a, 4,  b_lo1);
            H4_REGDIR_STORE4(ct_a, 8,  b_hi0);
            H4_REGDIR_STORE4(ct_a, 12, b_hi1);

            uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
            if (has_nxt) {
              const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
              const device int8_t* x0p = XQ + size_t(tok0) * size_t(K) + kn_fn;
              const device int8_t* x1p = XQ + size_t(tok1) * size_t(K) + kn_fn;
              n_lo0 = *(const device uint*)(x0p);
              n_lo1 = *(const device uint*)(x1p);
              n_hi0 = *(const device uint*)(x0p + 16);
              n_hi1 = *(const device uint*)(x1p + 16);
            }

            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
            else                  op_a.run(ct_a, bT, cT1);

            a_lo0 = n_lo0;
            a_lo1 = n_lo1;
            a_hi0 = n_hi0;
            a_hi1 = n_hi1;
          }

          if constexpr (W_PREF_T != 0) {
            m0 = m0_nxt;
            m1 = m1_nxt;
          }
        }

        const size_t xs_g_off = size_t(g) * xs_rows;
        const float xs0 = XS[xs_g_off + size_t(tok0)];
        const float xs1 = XS[xs_g_off + size_t(tok1)];
        const float xs2 = XS[xs_g_off + size_t(tok2)];
        const float xs3 = XS[xs_g_off + size_t(tok3)];
        if (g == 0) {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
            acc0[0 + c] = float(cT0[0 + c]) * (xs0 * wv);
            acc0[4 + c] = float(cT0[4 + c]) * (xs1 * wv);
            acc1[0 + c] = float(cT1[0 + c]) * (xs2 * wv);
            acc1[4 + c] = float(cT1[4 + c]) * (xs3 * wv);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wv = WS[ws_lane_base + size_t(c) * size_t(KG) + size_t(g)];
            acc0[0 + c] = metal::fma(float(cT0[0 + c]), xs0 * wv, acc0[0 + c]);
            acc0[4 + c] = metal::fma(float(cT0[4 + c]), xs1 * wv, acc0[4 + c]);
            acc1[0 + c] = metal::fma(float(cT1[0 + c]), xs2 * wv, acc1[0 + c]);
            acc1[4 + c] = metal::fma(float(cT1[4 + c]), xs3 * wv, acc1[4 + c]);
          }
        }
      }

      {
        metal::vec<bfloat, 4> sw0;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float partner = simd_shuffle_xor(b3 ? acc0[0 + c] : acc0[4 + c], ushort(8));
          const float gv = b3 ? partner : acc0[0 + c];
          const float uv = b3 ? acc0[4 + c] : partner;
          sw0[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
        }
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[r_lo][swz_col]) = sw0;
      }
      {
        metal::vec<bfloat, 4> sw1;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float partner = simd_shuffle_xor(b3 ? acc1[0 + c] : acc1[4 + c], ushort(8));
          const float gv = b3 ? partner : acc1[0 + c];
          const float uv = b3 ? acc1[4 + c] : partner;
          sw1[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * uv);
        }
        if (16 + r_lo < cnt) {
          *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[16 + r_lo][swz_col]) = sw1;
        }
      }
    }
  }
} else {
  if (TILE_BM_T == 16 || cnt <= 16) {
    auto cT = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(metal::min(int(fm), cnt - 1))];
    const uint tok1 = RMAP[p0 + uint(metal::min(int(fm) + 8, cnt - 1))];
    const device int8_t* xa_base = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* xb_base = XQ + size_t(tok1) * size_t(K) + size_t(fn);

    for (int pass = 0; pass < N_PASSES; ++pass) {
      const int n_local = pass * PASS_COLS + int(sgid) * GATE_SG;
      const int n_g = n_base + n_local;
      const size_t w_row0 = ex_row_base + size_t(n_g + int(fm));
      const device uint4* w_u4_g0 = (const device uint4*)(W_Q + w_row0 * size_t(K / 2)) + size_t(fn_idx);
      const device uint* wm_u32 = ((const device uint*)W_M) + w_row0 * ROW_WM_U32_STRIDE;
      const size_t ws_g_base = (ex_row_base + size_t(n_g + int(fn))) * size_t(KG);
      const size_t ws_u_base = (ex_row_base + size_t(INTER + n_g + int(fn))) * size_t(KG);
      const uint swz_col = ((uint(n_local + int(fn)) >> 2) ^ fm_swz) << 2;

      float acc[16];
      uint a_lo0 = *(const device uint*)(xa_base);
      uint a_lo1 = *(const device uint*)(xb_base);
      uint a_hi0 = *(const device uint*)(xa_base + 16);
      uint a_hi1 = *(const device uint*)(xb_base + 16);

      uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
      uint4 pw0 = uint4(0u), pw1 = uint4(0u), pw2 = uint4(0u), pw3 = uint4(0u);
      if constexpr (W_PREF_T != 0) {
        m0 = wm_u32[0];
        m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
        m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
        m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE];
        pw0 = w_u4_g0[0];
        pw1 = w_u4_g0[8u * ROW_U4_STRIDE];
        pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
        pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE];
      }

      for (int g = 0; g < KG; ++g) {
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h) {
          const int gh = g * 2 + h;
          if constexpr (W_PREF_T == 0) {
            const size_t wm_gh = size_t(gh);
            m0 = wm_u32[wm_gh];
            m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
            m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
            m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_gh];

            const size_t kh_u4 = size_t(gh) * 4u;
            pw0 = w_u4_g0[kh_u4];
            pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_u4];
            pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
            pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_u4];
          }

          uint4 ws0, ws1, ws2, ws3;
          H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
          H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);
          H4_REGDIR_TRANSPOSE4(pw2, b3, b0, ws2);
          H4_REGDIR_TRANSPOSE4(pw3, b3, b0, ws3);

          uint m0_nxt = 0u, m1_nxt = 0u, m2_nxt = 0u, m3_nxt = 0u;
          if constexpr (W_PREF_T != 0) {
            if (gh + 1 < KG * 2) {
              const size_t wm_nxt = size_t(gh + 1);
              const size_t kh_nxt = size_t(gh + 1) * 4u;
              m0_nxt = wm_u32[wm_nxt];
              m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
              m2_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
              m3_nxt = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_nxt];
              pw0 = w_u4_g0[kh_nxt];
              pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_nxt];
              pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
              pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_nxt];
            }
          }

          #pragma clang loop unroll(full)
          for (int s = 0; s < 4; ++s) {
            const int sl = g * 8 + h * 4 + s;
            const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

            H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
            H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
            H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
            H4_REGDIR_STORE4(ct_a, 12, a_hi1);

            H4_REGDIR_DECODE_ROW_U32(bT, 0, m0, s, ws0[s]);
            H4_REGDIR_DECODE_ROW_U32(bT, 1, m1, s, ws1[s]);
            H4_REGDIR_DECODE_ROW_U32(bT, 2, m2, s, ws2[s]);
            H4_REGDIR_DECODE_ROW_U32(bT, 3, m3, s, ws3[s]);

            uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
            if (has_nxt) {
              const int kn = (sl + 1) * 32;
              n_lo0 = *(const device uint*)(xa_base + kn);
              n_lo1 = *(const device uint*)(xb_base + kn);
              n_hi0 = *(const device uint*)(xa_base + kn + 16);
              n_hi1 = *(const device uint*)(xb_base + kn + 16);
            }

            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
            else                  op_a.run(ct_a, bT, cT);

            if (has_nxt) {
              a_lo0 = n_lo0;
              a_lo1 = n_lo1;
              a_hi0 = n_hi0;
              a_hi1 = n_hi1;
            }
          }

          if constexpr (W_PREF_T != 0) {
            m0 = m0_nxt;
            m1 = m1_nxt;
            m2 = m2_nxt;
            m3 = m3_nxt;
          }
        }

        const float xs0 = XS[size_t(g) * xs_rows + size_t(tok0)];
        const float xs1 = XS[size_t(g) * xs_rows + size_t(tok1)];
        if (g == 0) {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
            const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
            acc[0 + c]  = float(cT[0 + c])  * (xs0 * wg);
            acc[4 + c]  = float(cT[4 + c])  * (xs1 * wg);
            acc[8 + c]  = float(cT[8 + c])  * (xs0 * wu);
            acc[12 + c] = float(cT[12 + c]) * (xs1 * wu);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
            const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
            acc[0 + c]  = metal::fma(float(cT[0 + c]),  xs0 * wg, acc[0 + c]);
            acc[4 + c]  = metal::fma(float(cT[4 + c]),  xs1 * wg, acc[4 + c]);
            acc[8 + c]  = metal::fma(float(cT[8 + c]),  xs0 * wu, acc[8 + c]);
            acc[12 + c] = metal::fma(float(cT[12 + c]), xs1 * wu, acc[12 + c]);
          }
        }
      }

      if (int(fm) < cnt) {
        metal::vec<bfloat, 4> sw0;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float gv = acc[0 + c];
          sw0[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * acc[8 + c]);
        }
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[int(fm)][swz_col]) = sw0;
      }
      if (int(fm) + 8 < cnt) {
        metal::vec<bfloat, 4> sw1;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float gv = acc[4 + c];
          sw1[c] = bfloat((gv / (1.0f + metal::exp(-gv))) * acc[12 + c]);
        }
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[int(fm) + 8][swz_col]) = sw1;
      }
    }
  } else if constexpr (TILE_BM_T == 32) {
    // Dual-M-step path (17 <= cnt <= 32): loads & decodes W_Q/W_M/WS ONCE across both 16-row blocks!
    auto cT0 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();
    auto cT1 = op_m.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(bT)>,
        int32_t>();

    const uint tok0 = RMAP[p0 + uint(fm)];
    const uint tok1 = RMAP[p0 + uint(fm) + 8u];
    const uint tok2 = RMAP[p0 + uint(metal::min(16 + int(fm), cnt - 1))];
    const uint tok3 = RMAP[p0 + uint(metal::min(24 + int(fm), cnt - 1))];
    const device int8_t* x0_0 = XQ + size_t(tok0) * size_t(K) + size_t(fn);
    const device int8_t* x1_0 = XQ + size_t(tok1) * size_t(K) + size_t(fn);

    for (int pass = 0; pass < N_PASSES; ++pass) {
      const int n_local = pass * PASS_COLS + int(sgid) * GATE_SG;
      const int n_g = n_base + n_local;
      const size_t w_row0 = ex_row_base + size_t(n_g + int(fm));
      const device uint4* w_u4_g0 = (const device uint4*)(W_Q + w_row0 * size_t(K / 2)) + size_t(fn_idx);
      const device uint* wm_u32 = ((const device uint*)W_M) + w_row0 * ROW_WM_U32_STRIDE;
      const size_t ws_g_base = (ex_row_base + size_t(n_g + int(fn))) * size_t(KG);
      const size_t ws_u_base = (ex_row_base + size_t(INTER + n_g + int(fn))) * size_t(KG);
      const uint swz_col = ((uint(n_local + int(fn)) >> 2) ^ fm_swz) << 2;

      float acc0[16];
      float acc1[16];
      uint a_lo0 = *(const device uint*)(x0_0);
      uint a_lo1 = *(const device uint*)(x1_0);
      uint a_hi0 = *(const device uint*)(x0_0 + 16);
      uint a_hi1 = *(const device uint*)(x1_0 + 16);

      uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
      uint4 pw0 = uint4(0u), pw1 = uint4(0u), pw2 = uint4(0u), pw3 = uint4(0u);
      if constexpr (W_PREF_T != 0) {
        m0 = wm_u32[0];
        m1 = wm_u32[8u * ROW_WM_U32_STRIDE];
        m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE];
        m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE];
        pw0 = w_u4_g0[0];
        pw1 = w_u4_g0[8u * ROW_U4_STRIDE];
        pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE];
        pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE];
      }

      for (int g = 0; g < KG; ++g) {
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h) {
          const int gh = g * 2 + h;
          if constexpr (W_PREF_T == 0) {
            const size_t wm_gh = size_t(gh);
            m0 = wm_u32[wm_gh];
            m1 = wm_u32[8u * ROW_WM_U32_STRIDE + wm_gh];
            m2 = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_gh];
            m3 = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_gh];

            const size_t kh_u4 = size_t(gh) * 4u;
            pw0 = w_u4_g0[kh_u4];
            pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_u4];
            pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_u4];
            pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_u4];
          }

          uint4 ws0, ws1, ws2, ws3;
          H4_REGDIR_TRANSPOSE4(pw0, b3, b0, ws0);
          H4_REGDIR_TRANSPOSE4(pw1, b3, b0, ws1);
          H4_REGDIR_TRANSPOSE4(pw2, b3, b0, ws2);
          H4_REGDIR_TRANSPOSE4(pw3, b3, b0, ws3);

          uint m0_nxt = 0u, m1_nxt = 0u, m2_nxt = 0u, m3_nxt = 0u;
          if constexpr (W_PREF_T != 0) {
            if (gh + 1 < KG * 2) {
              const size_t wm_nxt = size_t(gh + 1);
              const size_t kh_nxt = size_t(gh + 1) * 4u;
              m0_nxt = wm_u32[wm_nxt];
              m1_nxt = wm_u32[8u * ROW_WM_U32_STRIDE + wm_nxt];
              m2_nxt = wm_u32[size_t(INTER) * ROW_WM_U32_STRIDE + wm_nxt];
              m3_nxt = wm_u32[size_t(INTER + 8) * ROW_WM_U32_STRIDE + wm_nxt];
              pw0 = w_u4_g0[kh_nxt];
              pw1 = w_u4_g0[8u * ROW_U4_STRIDE + kh_nxt];
              pw2 = w_u4_g0[size_t(INTER) * ROW_U4_STRIDE + kh_nxt];
              pw3 = w_u4_g0[size_t(INTER + 8) * ROW_U4_STRIDE + kh_nxt];
            }
          }

          #pragma clang loop unroll(full)
          for (int s = 0; s < 4; ++s) {
            const int sl = g * 8 + h * 4 + s;
            const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
            const size_t k_fn = size_t(sl) * 32u + size_t(fn);

            H4_REGDIR_STORE4(ct_a, 0,  a_lo0);
            H4_REGDIR_STORE4(ct_a, 4,  a_lo1);
            H4_REGDIR_STORE4(ct_a, 8,  a_hi0);
            H4_REGDIR_STORE4(ct_a, 12, a_hi1);

            H4_REGDIR_DECODE_ROW_U32(bT, 0, m0, s, ws0[s]);
            H4_REGDIR_DECODE_ROW_U32(bT, 1, m1, s, ws1[s]);
            H4_REGDIR_DECODE_ROW_U32(bT, 2, m2, s, ws2[s]);
            H4_REGDIR_DECODE_ROW_U32(bT, 3, m3, s, ws3[s]);

            const device int8_t* x2p = XQ + size_t(tok2) * size_t(K) + k_fn;
            const device int8_t* x3p = XQ + size_t(tok3) * size_t(K) + k_fn;
            const uint b_lo0 = *(const device uint*)(x2p);
            const uint b_lo1 = *(const device uint*)(x3p);
            const uint b_hi0 = *(const device uint*)(x2p + 16);
            const uint b_hi1 = *(const device uint*)(x3p + 16);

            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
            else                  op_a.run(ct_a, bT, cT0);

            H4_REGDIR_STORE4(ct_a, 0,  b_lo0);
            H4_REGDIR_STORE4(ct_a, 4,  b_lo1);
            H4_REGDIR_STORE4(ct_a, 8,  b_hi0);
            H4_REGDIR_STORE4(ct_a, 12, b_hi1);

            uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
            if (has_nxt) {
              const size_t kn_fn = size_t(sl + 1) * 32u + size_t(fn);
              const device int8_t* x0p = XQ + size_t(tok0) * size_t(K) + kn_fn;
              const device int8_t* x1p = XQ + size_t(tok1) * size_t(K) + kn_fn;
              n_lo0 = *(const device uint*)(x0p);
              n_lo1 = *(const device uint*)(x1p);
              n_hi0 = *(const device uint*)(x0p + 16);
              n_hi1 = *(const device uint*)(x1p + 16);
            }

            if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
            else                  op_a.run(ct_a, bT, cT1);

            a_lo0 = n_lo0;
            a_lo1 = n_lo1;
            a_hi0 = n_hi0;
            a_hi1 = n_hi1;
          }

          if constexpr (W_PREF_T != 0) {
            m0 = m0_nxt;
            m1 = m1_nxt;
            m2 = m2_nxt;
            m3 = m3_nxt;
          }
        }

        const size_t xs_g_off = size_t(g) * xs_rows;
        const float xs0 = XS[xs_g_off + size_t(tok0)];
        const float xs1 = XS[xs_g_off + size_t(tok1)];
        const float xs2 = XS[xs_g_off + size_t(tok2)];
        const float xs3 = XS[xs_g_off + size_t(tok3)];
        if (g == 0) {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
            const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
            acc0[0 + c]  = float(cT0[0 + c])  * (xs0 * wg);
            acc0[4 + c]  = float(cT0[4 + c])  * (xs1 * wg);
            acc0[8 + c]  = float(cT0[8 + c])  * (xs0 * wu);
            acc0[12 + c] = float(cT0[12 + c]) * (xs1 * wu);
            acc1[0 + c]  = float(cT1[0 + c])  * (xs2 * wg);
            acc1[4 + c]  = float(cT1[4 + c])  * (xs3 * wg);
            acc1[8 + c]  = float(cT1[8 + c])  * (xs2 * wu);
            acc1[12 + c] = float(cT1[12 + c]) * (xs3 * wu);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) {
            const float wg = WS[ws_g_base + size_t(c) * size_t(KG) + size_t(g)];
            const float wu = WS[ws_u_base + size_t(c) * size_t(KG) + size_t(g)];
            acc0[0 + c]  = metal::fma(float(cT0[0 + c]),  xs0 * wg, acc0[0 + c]);
            acc0[4 + c]  = metal::fma(float(cT0[4 + c]),  xs1 * wg, acc0[4 + c]);
            acc0[8 + c]  = metal::fma(float(cT0[8 + c]),  xs0 * wu, acc0[8 + c]);
            acc0[12 + c] = metal::fma(float(cT0[12 + c]), xs1 * wu, acc0[12 + c]);
            acc1[0 + c]  = metal::fma(float(cT1[0 + c]),  xs2 * wg, acc1[0 + c]);
            acc1[4 + c]  = metal::fma(float(cT1[4 + c]),  xs3 * wg, acc1[4 + c]);
            acc1[8 + c]  = metal::fma(float(cT1[8 + c]),  xs2 * wu, acc1[8 + c]);
            acc1[12 + c] = metal::fma(float(cT1[12 + c]), xs3 * wu, acc1[12 + c]);
          }
        }
      }

      {
        metal::vec<bfloat, 4> sw0;
        metal::vec<bfloat, 4> sw1;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float g0 = acc0[0 + c];
          const float g1 = acc0[4 + c];
          sw0[c] = bfloat((g0 / (1.0f + metal::exp(-g0))) * acc0[8 + c]);
          sw1[c] = bfloat((g1 / (1.0f + metal::exp(-g1))) * acc0[12 + c]);
        }
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[int(fm)][swz_col]) = sw0;
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[int(fm) + 8][swz_col]) = sw1;
      }
      if (16 + int(fm) < cnt) {
        metal::vec<bfloat, 4> sw2;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float g2 = acc1[0 + c];
          sw2[c] = bfloat((g2 / (1.0f + metal::exp(-g2))) * acc1[8 + c]);
        }
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[16 + int(fm)][swz_col]) = sw2;
      }
      if (24 + int(fm) < cnt) {
        metal::vec<bfloat, 4> sw3;
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
          const float g3 = acc1[4 + c];
          sw3[c] = bfloat((g3 / (1.0f + metal::exp(-g3))) * acc1[12 + c]);
        }
        *(threadgroup metal::vec<bfloat, 4>*)(&sw_smem[24 + int(fm)][swz_col]) = sw3;
      }
    }
  }
}

// Single threadgroup barrier before 0-ULP rotQuant256 (exact MODE 26 formula).
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr float FLOOR_S_40 = 1e-20f;
const size_t total_pairs = size_t(ACT_S_shape[1]);
const uint col0 = lane * 8u;
const size_t col_off = size_t(n_base) + size_t(col0);
const uint smask = tnx_sign_mask8(col_off);

for (int r_row = int(sgid); r_row < cnt; r_row += NSG_T) {
  const uint u4_idx = lane ^ (uint(r_row) & 7u);
  const uint4 raw4 = ((const threadgroup uint4*)(&sw_smem[r_row][0]))[u4_idx];
  const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(raw4.xy);
  const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(raw4.zw);
  float v[8];
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    v[r]     = ((smask >> uint(r)) & 1u) != 0u ? -float(x0[r]) : float(x0[r]);
    v[4 + r] = ((smask >> uint(4 + r)) & 1u) != 0u ? -float(x1[r]) : float(x1[r]);
  }
  TNX_FWHT256(v, 0, lane);
  float t = 0.0f;
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
  const float a = simd_max(t);
  const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S_40);
  const float inv = precise::divide(1.0f, sv);
  char4 q0, q1;
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    q0[r] = char(metal::clamp(metal::rint(v[r] * inv), -127.0f, 127.0f));
    q1[r] = char(metal::clamp(metal::rint(v[4 + r] * inv), -127.0f, 127.0f));
  }
  const uint out_row = p0 + uint(r_row);
  *(device uint2*)(ACT_Q + size_t(out_row) * size_t(INTER) + col_off) =
      uint2(as_type<uint>(q0), as_type<uint>(q1));
  if (lane == 0u) {
    ACT_S[size_t(h_blk) * total_pairs + size_t(out_row)] = sv;
  }
}

#endif
#if HINT4_MOE_MODE == 1 || HINT4_MOE_MODE == 17 || HINT4_MOE_MODE == 18 || HINT4_MOE_MODE == 19 || HINT4_MOE_MODE == 21 || HINT4_MOE_MODE == 22
#undef H4_LUT_BYTE_REG
#undef H4_DECODE_U2_REG_LUT
#endif
#if HINT4_MOE_MODE == 17
#undef H4_DECODE_U2_REG_LUT_SYM_H4
#endif
#if HINT4_MOE_MODE == 3 || HINT4_MOE_MODE == 6 || HINT4_MOE_MODE == 11 || HINT4_MOE_MODE == 16 || HINT4_MOE_MODE == 21 || HINT4_MOE_MODE == 32 || HINT4_MOE_MODE == 40
#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#endif
#if HINT4_MOE_MODE == 3 || HINT4_MOE_MODE == 16
#undef H4_INLINE_ACT_ROT_512
#endif
#if HINT4_MOE_MODE == 24 || HINT4_MOE_MODE == 25 || HINT4_MOE_MODE == 27 || HINT4_MOE_MODE == 28
#undef H4_DECODE8_BF16_U4
#endif
#if HINT4_MOE_MODE == 27 || HINT4_MOE_MODE == 28
#undef H4_DECODE64_BF16_SWZ
#endif
#if HINT4_MOE_MODE == 36 || HINT4_MOE_MODE == 37 || HINT4_MOE_MODE == 40
#undef H4_REGDIR_TRANSPOSE4
#undef H4_REGDIR_STORE4
#undef H4_REGDIR_DECODE_ROW_U32
#undef H4_REGDIR_DECODE_ROW_U32_S
#endif
