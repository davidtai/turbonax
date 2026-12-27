// Fused HINT8 3D MoE Metal kernels (I8-H256-B256F):
//   FUSED_MOE_MODE == 1: coopGemmStage1SwigluQuantB256 (BM=64, block_inter=256 NAX Stage-1 + SwiGLU + H256 + F quant)
//   FUSED_MOE_MODE == 2: coopGemmStage2ScatterB256     (BM=64, BN=128 NAX Stage-2 + weighted atomic scatter-reduce)
//   FUSED_MOE_MODE == 3: swigluQuantHint8              (standalone fused SwiGLU + splitmix64 + FWHT + F quantizer)
//   FUSED_MOE_MODE == 4: moeGemvStage1SwigluRot        (decode multi-row Stage-1 + SwiGLU + splitmix64 + H256 FWHT)
//   FUSED_MOE_MODE == 5: moeGemvStage2WeightedSum      (decode multi-row Stage-2 across topk + weighted sum -> [M, K])
//   FUSED_MOE_MODE == 6: swigluRotHint8                (standalone fused SwiGLU + splitmix64 + H=256 FWHT -> pre-rotated f32/bf16)
//   FUSED_MOE_MODE == 7: moeRouteTilesB256             (1-launch E<=256 counting sort + BM=64 tile scan -> tiles, tcount, rmap, order)

#if FUSED_MOE_MODE == 1 || FUSED_MOE_MODE == 3 || FUSED_MOE_MODE == 4 || FUSED_MOE_MODE == 6 || FUSED_MOE_MODE == 17 || FUSED_MOE_MODE == 18 || FUSED_MOE_MODE == 20 || FUSED_MOE_MODE == 25 || FUSED_MOE_MODE == 26 || FUSED_MOE_MODE == 30 || FUSED_MOE_MODE == 31 || FUSED_MOE_MODE == 33 || FUSED_MOE_MODE == 36 || FUSED_MOE_MODE == 37 || FUSED_MOE_MODE == 40 || FUSED_MOE_MODE == 47 || FUSED_MOE_MODE == 53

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

#define TNX_FWHT256_UNSCALED(v_, off_, lane_)                                               \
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
  } while (0)

#define TNX_FWHT256(v_, off_, lane_)                                                        \
  do {                                                                                      \
    TNX_FWHT256_UNSCALED(v_, off_, lane_);                                                  \
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)

constexpr float FLOOR_S = 1e-20f; // 0x1E3CE508

#ifndef SPLIT_W
#define SPLIT_W 0
#endif

#if SPLIT_W != 0
#define TNX_S1_W_PTR(EX_) ((((EX_) < uint(E_HALF)) ? (device int8_t*)W_LO : (device int8_t*)W_HI) + (size_t(((EX_) < uint(E_HALF)) ? (EX_) : ((EX_) - uint(E_HALF))) * size_t(2 * INTER)) * size_t(K))
#define TNX_S1_W_TYPE_PTR ((device int8_t*)W_LO)
#else
#define TNX_S1_W_PTR(EX_) ((device int8_t*)W_GU + (size_t(EX_) * size_t(2 * INTER)) * size_t(K))
#define TNX_S1_W_TYPE_PTR ((device int8_t*)W_GU)
#endif

#endif // FUSED_MOE_MODE == 1 || 3 || 4

#if FUSED_MOE_MODE == 7 || FUSED_MOE_MODE == 9 || FUSED_MOE_MODE == 11
#define TNX_SORT_EXPERTS_DESC(tid_, cnt_, ex_, s_cnt_, s_ex_)                                \
  do {                                                                                       \
    for (uint k_ = 2u; k_ <= 256u; k_ <<= 1) {                                               \
      for (uint j_ = k_ >> 1; j_ >= 32u; j_ >>= 1) {                                         \
        if ((tid_) < 256u) {                                                                 \
          (s_cnt_)[(tid_)] = (cnt_);                                                         \
          (s_ex_)[(tid_)] = (ex_);                                                           \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        if ((tid_) < 256u) {                                                                 \
          const uint ixj_ = (tid_) ^ j_;                                                     \
          const uint oc_ = (s_cnt_)[ixj_];                                                   \
          const uint oe_ = (s_ex_)[ixj_];                                                    \
          const bool wb_ = (((tid_) & k_) == 0u) != ((tid_) > ixj_);                         \
          const bool ob_ = (oc_ > (cnt_)) || (oc_ == (cnt_) && oe_ < (ex_));                 \
          if (wb_ == ob_) {                                                                  \
            (cnt_) = oc_;                                                                    \
            (ex_) = oe_;                                                                     \
          }                                                                                  \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
      }                                                                                      \
      if ((tid_) < 256u) {                                                                   \
        for (uint j_ = (k_ >> 1) < 16u ? (k_ >> 1) : 16u; j_ >= 1u; j_ >>= 1) {              \
          const uint oc_ = simd_shuffle_xor((cnt_), ushort(j_));                             \
          const uint oe_ = simd_shuffle_xor((ex_), ushort(j_));                              \
          const uint ixj_ = (tid_) ^ j_;                                                     \
          const bool wb_ = (((tid_) & k_) == 0u) != ((tid_) > ixj_);                         \
          const bool ob_ = (oc_ > (cnt_)) || (oc_ == (cnt_) && oe_ < (ex_));                 \
          if (wb_ == ob_) {                                                                  \
            (cnt_) = oc_;                                                                    \
            (ex_) = oe_;                                                                     \
          }                                                                                  \
        }                                                                                    \
      }                                                                                      \
    }                                                                                        \
  } while (0)
#endif

#if FUSED_MOE_MODE == 2 || FUSED_MOE_MODE == 20 || FUSED_MOE_MODE == 25 || FUSED_MOE_MODE == 36
#define TNX_FIND_EXPERT_TILE_RANGE(TILES_, tc_, exp_slot_, tid_, sgid_, lane_, NT_, NSG_, smem_, t_lo_, t_hi_) \
  uint t_lo_ = (tc_);                                                                                              \
  uint t_hi_ = (tc_);                                                                                              \
  {                                                                                                                \
    threadgroup uint* s_ex_ = (threadgroup uint*)(smem_);                                                          \
    threadgroup uint* s_warp_ = s_ex_ + (NT_);                                                                     \
    threadgroup uint* s_range_ = s_warp_ + (NSG_) + 1;                                                             \
    if ((tid_) == 0u) {                                                                                            \
      s_range_[0] = (tc_);                                                                                         \
      s_range_[1] = (tc_);                                                                                         \
    }                                                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
    uint run_base_ = 0u;                                                                                           \
    uint prev_ex_ = 0xFFFFFFFFu;                                                                                   \
    for (uint t0_ = 0u; t0_ < (tc_); t0_ += uint(NT_)) {                                                           \
      if (t0_ > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
      const uint t_ = t0_ + (tid_);                                                                                \
      const uint ex_t_ = (t_ < (tc_)) ? ((const device uint4*)(TILES_))[t_].y : 0xFFFFFFFFu;                      \
      s_ex_[(tid_)] = ex_t_;                                                                                       \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
      const uint ex_prev_ = (t_ == 0u) ? 0xFFFFFFFFu : (((tid_) > 0u) ? s_ex_[(tid_) - 1u] : prev_ex_);            \
      const uint is_start_ = (t_ < (tc_) && ex_t_ != ex_prev_) ? 1u : 0u;                                          \
      const uint p_sg_ = simd_prefix_inclusive_sum(is_start_);                                                     \
      if ((lane_) == 31u) s_warp_[(sgid_)] = p_sg_;                                                                \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
      if ((sgid_) == 0u) {                                                                                         \
        const uint wv_ = ((lane_) < uint(NSG_)) ? s_warp_[(lane_)] : 0u;                                           \
        const uint wp_ = simd_prefix_exclusive_sum(wv_);                                                           \
        if ((lane_) < uint(NSG_)) s_warp_[(lane_)] = wp_;                                                          \
        if ((lane_) == uint((NSG_) - 1)) s_warp_[(NSG_)] = wp_ + wv_;                                              \
      }                                                                                                            \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
      const uint run_1_ = run_base_ + s_warp_[(sgid_)] + p_sg_;                                                    \
      if (is_start_ != 0u) {                                                                                       \
        if (run_1_ == (exp_slot_) + 1u) s_range_[0] = t_;                                                          \
        if (run_1_ == (exp_slot_) + 2u) s_range_[1] = t_;                                                          \
      }                                                                                                            \
      const uint last_t_ = min((tc_), t0_ + uint(NT_)) - 1u;                                                       \
      prev_ex_ = s_ex_[last_t_ - t0_];                                                                             \
      run_base_ += s_warp_[(NSG_)];                                                                                \
      if (run_base_ > (exp_slot_) + 1u) break;                                                                     \
    }                                                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
    t_lo_ = s_range_[0];                                                                                           \
    t_hi_ = s_range_[1];                                                                                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
  }
#elif FUSED_MOE_MODE == 42

// Grouped small-M V2 HINT8 GEMV: Grid (((N + 7) / 8) * 256, MAX_U, 1), TG (256, 1, 1).
// Single-pass (up to 8 pairs per expert) with double-buffered uint4 weights + scales.
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");

const uint u = threadgroup_position_in_grid.y;
if (u >= NUM_ACTIVE[0]) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint ex = ACTIVE_EXP[u];
const uint p_lo = EXP_OFF[u];
const uint p_hi = EXP_OFF[u + 1u];

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;
const int n_pairs = K / 512;

const device int8_t* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K);
const device float* ws_row = WS + (size_t(ex) * size_t(N) + size_t(n)) * size_t(nb);

#define TNX_M42_UNPACK_W(WQ_)                                                                        \
  const char4 c0 = as_type<char4>((WQ_).x);                                                          \
  const char4 c1 = as_type<char4>((WQ_).y);                                                          \
  const char4 c2 = as_type<char4>((WQ_).z);                                                          \
  const char4 c3 = as_type<char4>((WQ_).w);                                                          \
  const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));                      \
  const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));                      \
  const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));                      \
  const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w))

#define TNX_M42_DOT4(XP_, KO_)                                                                       \
  (metal::dot(w0, float4(*(const device vec<XT, 4>*)((XP_) + (KO_)))) +                              \
   metal::dot(w1, float4(*(const device vec<XT, 4>*)((XP_) + (KO_) + 4u))) +                         \
   metal::dot(w2, float4(*(const device vec<XT, 4>*)((XP_) + (KO_) + 8u))) +                         \
   metal::dot(w3, float4(*(const device vec<XT, 4>*)((XP_) + (KO_) + 12u))))

for (uint p0 = p_lo; p0 < p_hi; p0 += 8u) {
  const uint chunk = metal::min(8u, p_hi - p0);
  const uint id0 = SORTED_PAIR[p0];
  const uint id1 = (chunk > 1u) ? SORTED_PAIR[p0 + 1u] : id0;
  const uint id2 = (chunk > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
  const uint id3 = (chunk > 3u) ? SORTED_PAIR[p0 + 3u] : id0;
  const uint id4 = (chunk > 4u) ? SORTED_PAIR[p0 + 4u] : id0;
  const uint id5 = (chunk > 5u) ? SORTED_PAIR[p0 + 5u] : id0;
  const uint id6 = (chunk > 6u) ? SORTED_PAIR[p0 + 6u] : id0;
  const uint id7 = (chunk > 7u) ? SORTED_PAIR[p0 + 7u] : id0;

  const device XT* xp0 = X_ROT + size_t((IS_STAGE1 != 0) ? (id0 / uint(K_TOP)) : id0) * size_t(K);
  const device XT* xp1 = X_ROT + size_t((IS_STAGE1 != 0) ? (id1 / uint(K_TOP)) : id1) * size_t(K);
  const device XT* xp2 = X_ROT + size_t((IS_STAGE1 != 0) ? (id2 / uint(K_TOP)) : id2) * size_t(K);
  const device XT* xp3 = X_ROT + size_t((IS_STAGE1 != 0) ? (id3 / uint(K_TOP)) : id3) * size_t(K);
  const device XT* xp4 = X_ROT + size_t((IS_STAGE1 != 0) ? (id4 / uint(K_TOP)) : id4) * size_t(K);
  const device XT* xp5 = X_ROT + size_t((IS_STAGE1 != 0) ? (id5 / uint(K_TOP)) : id5) * size_t(K);
  const device XT* xp6 = X_ROT + size_t((IS_STAGE1 != 0) ? (id6 / uint(K_TOP)) : id6) * size_t(K);
  const device XT* xp7 = X_ROT + size_t((IS_STAGE1 != 0) ? (id7 / uint(K_TOP)) : id7) * size_t(K);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

  if (n_pairs > 0) {
    uint4 wq_cur = *(const device uint4*)(w_row + half_sg * 256u + sub * 16u);
    float ws_cur = ws_row[half_sg];
    for (int step = 0; step < n_pairs; ++step) {
      uint4 wq_nxt = uint4(0);
      float ws_nxt = 0.0f;
      if (step + 1 < n_pairs) {
        const uint k_nxt = uint(step + 1) * 512u + half_sg * 256u + sub * 16u;
        const uint g_nxt = uint(step + 1) * 2u + half_sg;
        wq_nxt = *(const device uint4*)(w_row + k_nxt);
        ws_nxt = ws_row[g_nxt];
      }
      const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
      TNX_M42_UNPACK_W(wq_cur);

      if (chunk == 1u) {
        acc0 = metal::fma(TNX_M42_DOT4(xp0, k0), ws_cur, acc0);
      } else if (chunk == 2u) {
        acc0 = metal::fma(TNX_M42_DOT4(xp0, k0), ws_cur, acc0);
        acc1 = metal::fma(TNX_M42_DOT4(xp1, k0), ws_cur, acc1);
      } else if (chunk <= 4u) {
        acc0 = metal::fma(TNX_M42_DOT4(xp0, k0), ws_cur, acc0);
        acc1 = metal::fma(TNX_M42_DOT4(xp1, k0), ws_cur, acc1);
        acc2 = metal::fma(TNX_M42_DOT4(xp2, k0), ws_cur, acc2);
        if (chunk > 3u) acc3 = metal::fma(TNX_M42_DOT4(xp3, k0), ws_cur, acc3);
      } else {
        acc0 = metal::fma(TNX_M42_DOT4(xp0, k0), ws_cur, acc0);
        acc1 = metal::fma(TNX_M42_DOT4(xp1, k0), ws_cur, acc1);
        acc2 = metal::fma(TNX_M42_DOT4(xp2, k0), ws_cur, acc2);
        acc3 = metal::fma(TNX_M42_DOT4(xp3, k0), ws_cur, acc3);
        acc4 = metal::fma(TNX_M42_DOT4(xp4, k0), ws_cur, acc4);
        if (chunk > 5u) acc5 = metal::fma(TNX_M42_DOT4(xp5, k0), ws_cur, acc5);
        if (chunk > 6u) acc6 = metal::fma(TNX_M42_DOT4(xp6, k0), ws_cur, acc6);
        if (chunk > 7u) acc7 = metal::fma(TNX_M42_DOT4(xp7, k0), ws_cur, acc7);
      }
      wq_cur = wq_nxt;
      ws_cur = ws_nxt;
    }
  }

  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs * 2);
    const uint k0 = g * 256u + sub * 16u;
    const float wsv = ws_row[g];
    const uint4 wq = *(const device uint4*)(w_row + k0);
    TNX_M42_UNPACK_W(wq);
    acc0 = metal::fma(TNX_M42_DOT4(xp0, k0), wsv, acc0);
    if (chunk > 1u) acc1 = metal::fma(TNX_M42_DOT4(xp1, k0), wsv, acc1);
    if (chunk > 2u) acc2 = metal::fma(TNX_M42_DOT4(xp2, k0), wsv, acc2);
    if (chunk > 3u) acc3 = metal::fma(TNX_M42_DOT4(xp3, k0), wsv, acc3);
    if (chunk > 4u) acc4 = metal::fma(TNX_M42_DOT4(xp4, k0), wsv, acc4);
    if (chunk > 5u) acc5 = metal::fma(TNX_M42_DOT4(xp5, k0), wsv, acc5);
    if (chunk > 6u) acc6 = metal::fma(TNX_M42_DOT4(xp6, k0), wsv, acc6);
    if (chunk > 7u) acc7 = metal::fma(TNX_M42_DOT4(xp7, k0), wsv, acc7);
  }

  const float s0 = simd_sum(acc0);
  const float s1 = (chunk > 1u) ? simd_sum(acc1) : 0.0f;
  const float s2 = (chunk > 2u) ? simd_sum(acc2) : 0.0f;
  const float s3 = (chunk > 3u) ? simd_sum(acc3) : 0.0f;
  const float s4 = (chunk > 4u) ? simd_sum(acc4) : 0.0f;
  const float s5 = (chunk > 5u) ? simd_sum(acc5) : 0.0f;
  const float s6 = (chunk > 6u) ? simd_sum(acc6) : 0.0f;
  const float s7 = (chunk > 7u) ? simd_sum(acc7) : 0.0f;

  if (lane == 0u) {
    if (APPLY_SCORE != 0) {
      Y[size_t(id0) * size_t(N) + size_t(n)] = T(s0 * float(SCORES[id0]));
      if (chunk > 1u) Y[size_t(id1) * size_t(N) + size_t(n)] = T(s1 * float(SCORES[id1]));
      if (chunk > 2u) Y[size_t(id2) * size_t(N) + size_t(n)] = T(s2 * float(SCORES[id2]));
      if (chunk > 3u) Y[size_t(id3) * size_t(N) + size_t(n)] = T(s3 * float(SCORES[id3]));
      if (chunk > 4u) Y[size_t(id4) * size_t(N) + size_t(n)] = T(s4 * float(SCORES[id4]));
      if (chunk > 5u) Y[size_t(id5) * size_t(N) + size_t(n)] = T(s5 * float(SCORES[id5]));
      if (chunk > 6u) Y[size_t(id6) * size_t(N) + size_t(n)] = T(s6 * float(SCORES[id6]));
      if (chunk > 7u) Y[size_t(id7) * size_t(N) + size_t(n)] = T(s7 * float(SCORES[id7]));
    } else {
      Y[size_t(id0) * size_t(N) + size_t(n)] = T(s0);
      if (chunk > 1u) Y[size_t(id1) * size_t(N) + size_t(n)] = T(s1);
      if (chunk > 2u) Y[size_t(id2) * size_t(N) + size_t(n)] = T(s2);
      if (chunk > 3u) Y[size_t(id3) * size_t(N) + size_t(n)] = T(s3);
      if (chunk > 4u) Y[size_t(id4) * size_t(N) + size_t(n)] = T(s4);
      if (chunk > 5u) Y[size_t(id5) * size_t(N) + size_t(n)] = T(s5);
      if (chunk > 6u) Y[size_t(id6) * size_t(N) + size_t(n)] = T(s6);
      if (chunk > 7u) Y[size_t(id7) * size_t(N) + size_t(n)] = T(s7);
    }
  }
}

#undef TNX_M42_UNPACK_W
#undef TNX_M42_DOT4

#elif FUSED_MOE_MODE == 43

// Vectorized topk reduction + fused shared sigmoid-gated add:
// OUT[tok, col] = T(sum_{k=0..TOPK-1} Y_PAIRS[row_idx, col] + SHARED[tok, col] * sigmoid(GATE[tok])).
// When USE_INV_PAIR != 0, row_idx = INV_PAIR[tok * TOPK + k] (for coalesced y2_sorted).
// Default (`SUM_TOPK_VEC8 == 0`): 4 elems/thread (`vec<IN_T, 4>`).
// Fast (`SUM_TOPK_VEC8 != 0`, `TNX_SUM_TOPK_V4=1`): 8 elems/thread (`uint4` = 16B for bf16/f16) +
// `simd_broadcast` preloaded `rows[8]` (zero SMEM, zero TG barrier), covering `K_OUT = 2048` in 1 TG/token.
#ifndef USE_INV_PAIR
#define USE_INV_PAIR 0
#endif
#ifndef SUM_TOPK_VEC8
#define SUM_TOPK_VEC8 0
#endif
#if SUM_TOPK_VEC8 != 0
static_assert((K_OUT % 8) == 0, "K_OUT must be divisible by 8");
static_assert(TOPK >= 1 && TOPK <= 8, "SUM_TOPK_VEC8 requires 1 <= TOPK <= 8");
static_assert(sizeof(IN_T) == 2, "SUM_TOPK_VEC8 requires 16-bit IN_T (bf16/f16)");
const uint c8 = thread_position_in_grid.x;
const uint tok = thread_position_in_grid.y;
if (tok >= uint(SHARED_shape[0])) return;

const uint lane = thread_index_in_simdgroup;
const float sg_lane0 = (lane == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[tok])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#if USE_INV_PAIR != 0
// Preload all TOPK row indices once per SIMD group (zero SMEM, zero TG barrier).
// Host rounds tg_x up to a multiple of 32 so all 32 lanes in each SIMD group are active here.
const uint pair_base = tok * uint(TOPK);
const uint r_lane = (lane < uint(TOPK)) ? INV_PAIR[pair_base + lane] : 0u;
uint rows[8];
#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
  rows[k] = simd_broadcast(r_lane, ushort(k));
}
#endif
const size_t col8 = size_t(c8) * 8u;
if (col8 >= size_t(K_OUT)) return;

// Issue all TOPK 16B gather loads up front to overlap memory latency.
const bool yp_aligned = (reinterpret_cast<ulong>(Y_PAIRS) & 15ul) == 0ul;
uint4 raw[8];
#if USE_INV_PAIR != 0
#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
  const device IN_T* yp_ptr = Y_PAIRS + size_t(rows[k]) * size_t(K_OUT) + col8;
  if (yp_aligned) {
    raw[k] = *(const device uint4*)(yp_ptr);
  } else {
    const vec<IN_T, 4> y0 = vec<IN_T, 4>(yp_ptr[0], yp_ptr[1], yp_ptr[2], yp_ptr[3]);
    const vec<IN_T, 4> y1 = vec<IN_T, 4>(yp_ptr[4], yp_ptr[5], yp_ptr[6], yp_ptr[7]);
    raw[k] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
  }
}
#else
const size_t tok_pair_base = size_t(tok) * size_t(TOPK) * size_t(K_OUT) + col8;
#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
  const device IN_T* yp_ptr = Y_PAIRS + tok_pair_base + size_t(k) * size_t(K_OUT);
  if (yp_aligned) {
    raw[k] = *(const device uint4*)(yp_ptr);
  } else {
    const vec<IN_T, 4> y0 = vec<IN_T, 4>(yp_ptr[0], yp_ptr[1], yp_ptr[2], yp_ptr[3]);
    const vec<IN_T, 4> y1 = vec<IN_T, 4>(yp_ptr[4], yp_ptr[5], yp_ptr[6], yp_ptr[7]);
    raw[k] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
  }
}
#endif

const size_t tok_off = size_t(tok) * size_t(K_OUT) + col8;
const device SH_T* sh_ptr = SHARED + tok_off;
float4 sh0, sh1;
if ((reinterpret_cast<ulong>(sh_ptr) & 15ul) == 0ul) {
  if constexpr (sizeof(SH_T) == 2) {
    const uint4 sh_raw = *(const device uint4*)(sh_ptr);
    sh0 = float4(as_type<vec<SH_T, 4>>(sh_raw.xy));
    sh1 = float4(as_type<vec<SH_T, 4>>(sh_raw.zw));
  } else {
    sh0 = float4(*(const device vec<SH_T, 4>*)(sh_ptr));
    sh1 = float4(*(const device vec<SH_T, 4>*)(sh_ptr + 4u));
  }
} else {
  sh0 = float4(float(sh_ptr[0]), float(sh_ptr[1]), float(sh_ptr[2]), float(sh_ptr[3]));
  sh1 = float4(float(sh_ptr[4]), float(sh_ptr[5]), float(sh_ptr[6]), float(sh_ptr[7]));
}

// Accumulate in exact k = 0..TOPK-1 order -> guaranteed 0-ULP bit-exact with scalar/vec4 MODE 43.
float4 acc0 = float4(0.0f);
float4 acc1 = float4(0.0f);
{
  #pragma clang fp reassociate(off)
  #pragma clang loop unroll(full)
  for (int k = 0; k < TOPK; ++k) {
    acc0 += float4(as_type<vec<IN_T, 4>>(raw[k].xy));
    acc1 += float4(as_type<vec<IN_T, 4>>(raw[k].zw));
  }
}

const vec<T, 4> o0 = vec<T, 4>(metal::fma(sh0, float4(sg), acc0));
const vec<T, 4> o1 = vec<T, 4>(metal::fma(sh1, float4(sg), acc1));
device T* out_ptr = OUT + tok_off;
if ((reinterpret_cast<ulong>(out_ptr) & 15ul) == 0ul) {
  if constexpr (sizeof(T) == 2) {
    *(device uint4*)(out_ptr) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
  } else {
    *(device vec<T, 4>*)(out_ptr) = o0;
    *(device vec<T, 4>*)(out_ptr + 4u) = o1;
  }
} else {
  out_ptr[0] = o0[0]; out_ptr[1] = o0[1]; out_ptr[2] = o0[2]; out_ptr[3] = o0[3];
  out_ptr[4] = o1[0]; out_ptr[5] = o1[1]; out_ptr[6] = o1[2]; out_ptr[7] = o1[3];
}
#else
static_assert((K_OUT % 4) == 0, "K_OUT must be divisible by 4");
const uint c4 = thread_position_in_grid.x;
const uint tok = thread_position_in_grid.y;
if (tok >= uint(SHARED_shape[0])) return;

const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[tok])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
if (c4 * 4u >= uint(K_OUT)) return;

float4 acc = float4(0.0f);
const size_t col4 = size_t(c4) * 4u;
const bool yp_aligned = (reinterpret_cast<ulong>(Y_PAIRS) & (sizeof(vec<IN_T, 4>) - 1ul)) == 0ul;
#if USE_INV_PAIR != 0
const uint pair_base = tok * uint(TOPK);
{
  #pragma clang fp reassociate(off)
  for (int k = 0; k < TOPK; ++k) {
    const uint row_idx = INV_PAIR[pair_base + uint(k)];
    const device IN_T* yp_ptr = Y_PAIRS + size_t(row_idx) * size_t(K_OUT) + col4;
    if (yp_aligned) {
      acc += float4(*(const device vec<IN_T, 4>*)(yp_ptr));
    } else {
      acc += float4(float(yp_ptr[0]), float(yp_ptr[1]), float(yp_ptr[2]), float(yp_ptr[3]));
    }
  }
}
#else
const size_t tok_pair_base = size_t(tok) * size_t(TOPK) * size_t(K_OUT) + col4;
{
  #pragma clang fp reassociate(off)
  for (int k = 0; k < TOPK; ++k) {
    const device IN_T* yp_ptr = Y_PAIRS + tok_pair_base + size_t(k) * size_t(K_OUT);
    if (yp_aligned) {
      acc += float4(*(const device vec<IN_T, 4>*)(yp_ptr));
    } else {
      acc += float4(float(yp_ptr[0]), float(yp_ptr[1]), float(yp_ptr[2]), float(yp_ptr[3]));
    }
  }
}
#endif
const size_t tok_off = size_t(tok) * size_t(K_OUT) + col4;
const device SH_T* sh_ptr = SHARED + tok_off;
const float4 sh = ((reinterpret_cast<ulong>(sh_ptr) & (sizeof(vec<SH_T, 4>) - 1ul)) == 0ul)
    ? float4(*(const device vec<SH_T, 4>*)(sh_ptr))
    : float4(float(sh_ptr[0]), float(sh_ptr[1]), float(sh_ptr[2]), float(sh_ptr[3]));
const vec<T, 4> out_v = vec<T, 4>(metal::fma(sh, float4(sg), acc));
device T* out_ptr = OUT + tok_off;
if ((reinterpret_cast<ulong>(out_ptr) & (sizeof(vec<T, 4>) - 1ul)) == 0ul) {
  *(device vec<T, 4>*)(out_ptr) = out_v;
} else {
  out_ptr[0] = out_v[0];
  out_ptr[1] = out_v[1];
  out_ptr[2] = out_v[2];
  out_ptr[3] = out_v[3];
}
#endif

#endif

#if FUSED_MOE_MODE == 1

#define TNX_MODE1_ACCUM_SCALES(cT_, ws_g_off_, acc_)                                                 \
  do {                                                                                               \
    if (hfull) {                                                                                     \
      _Pragma("clang loop unroll(full)")                                                             \
      TNX_FOR_ALL_IN(CAP, cT_, i, r_c, n_c) {                                                        \
        const size_t x_idx_ = (MAP != 0) ? size_t(RMAP[row_start + min(r_c, tile_rows - 1)])         \
                                         : size_t(min(r_c, tile_rows - 1));                          \
        const float xs_r_ = XS[xs_g_off + x_idx_];                                                   \
        const float ws_r_ = WS_GU[(ws_g_off_) + size_t(n_c) * size_t(KG)];                           \
        (acc_)[i] = metal::fma(float((cT_)[i]), xs_r_ * ws_r_, (acc_)[i]);                           \
      }                                                                                              \
    } else {                                                                                         \
      _Pragma("clang loop unroll(full)")                                                             \
      TNX_FOR_HELD_IN(hm, CAP, cT_, i, r_c, n_c) {                                                   \
        const size_t x_idx_ = (MAP != 0) ? size_t(RMAP[row_start + min(r_c, tile_rows - 1)])         \
                                         : size_t(min(r_c, tile_rows - 1));                          \
        const float xs_r_ = XS[xs_g_off + x_idx_];                                                   \
        const float ws_r_ = WS_GU[(ws_g_off_) + size_t(n_c) * size_t(KG)];                           \
        (acc_)[i] = metal::fma(float((cT_)[i]), xs_r_ * ws_r_, (acc_)[i]);                           \
      }                                                                                              \
    }                                                                                                \
  } while (0)

#define TNX_MODE1_EPILOGUE(cT_)                                                                      \
  do {                                                                                               \
    threadgroup float* ot_ = (threadgroup float*)smem;                                               \
    const size_t total_pairs_ = (MAP != 0) ? size_t(RMAP_shape[0]) : size_t(XQ_shape[0]);            \
    for (int h_ = 0; h_ < BM / 16; ++h_) {                                                           \
      if (16 * h_ >= tile_rows) break;                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
      if (hfull) {                                                                                   \
        _Pragma("clang loop unroll(full)")                                                           \
        TNX_FOR_ALL_IN(CAP, cT_, i, r_c, n_c) {                                                      \
          const int r_ = r_c - 16 * h_;                                                              \
          if (r_ >= 0 && r_ < 16) {                                                                  \
            const int c0_ = n_c;                                                                     \
            const int c1_ = 128 + c0_;                                                               \
            ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = sw0[i];                                \
            ot_[r_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = acc_g[i];                              \
          }                                                                                          \
        }                                                                                            \
      } else {                                                                                       \
        _Pragma("clang loop unroll(full)")                                                           \
        TNX_FOR_HELD_IN(hm, CAP, cT_, i, r_c, n_c) {                                                 \
          const int r_ = r_c - 16 * h_;                                                              \
          if (r_ >= 0 && r_ < 16) {                                                                  \
            const int c0_ = n_c;                                                                     \
            const int c1_ = 128 + c0_;                                                               \
            ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = sw0[i];                                \
            ot_[r_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = acc_g[i];                              \
          }                                                                                          \
        }                                                                                            \
      }                                                                                              \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
      for (int r_sub_ = 0; r_sub_ < 2; ++r_sub_) {                                                   \
        const int lr_ = r_sub_ * 8 + int(sgid);                                                      \
        const int row_ = 16 * h_ + lr_;                                                              \
        if (row_ < tile_rows) {                                                                      \
          const int k0_ = n_base + int(lane) * 8;                                                    \
          const uint smask_ = tnx_sign_mask8(size_t(k0_));                                           \
          float v_[8];                                                                               \
          _Pragma("clang loop unroll(full)")                                                         \
          for (int r_ = 0; r_ < 8; ++r_) {                                                           \
            const float raw_ = ot_[lr_ * 256 + r_ * 32 + int(lane)];                                 \
            v_[r_] = ((smask_ >> uint(r_)) & 1u) != 0u ? -raw_ : raw_;                               \
          }                                                                                          \
          TNX_FWHT256(v_, 0, lane);                                                                  \
          float t_ = 0.0f;                                                                           \
          _Pragma("clang loop unroll(full)")                                                         \
          for (int r_ = 0; r_ < 8; ++r_) t_ = max(t_, abs(v_[r_]));                                  \
          const float a_ = simd_max(t_);                                                             \
          const float sv_ = hover ? TNX_NAN : max(precise::divide(a_, 127.0f), FLOOR_S);             \
          const float inv_ = precise::divide(1.0f, sv_);                                             \
          char4 q0_, q1_;                                                                            \
          _Pragma("clang loop unroll(full)")                                                         \
          for (int r_ = 0; r_ < 4; ++r_) {                                                           \
            q0_[r_] = char(clamp(rint(v_[r_] * inv_), -127.0f, 127.0f));                             \
            q1_[r_] = char(clamp(rint(v_[4 + r_] * inv_), -127.0f, 127.0f));                         \
          }                                                                                          \
          const int out_row_ = row_start + row_;                                                     \
          *(device uint2*)(ACT_Q + size_t(out_row_) * size_t(INTER) + size_t(k0_)) =                 \
              uint2(as_type<uint>(q0_), as_type<uint>(q1_));                                         \
          if (lane == 0u) {                                                                          \
            ACT_S[size_t(g_inter) * total_pairs_ + size_t(out_row_)] = sv_;                          \
          }                                                                                          \
        }                                                                                            \
      }                                                                                              \
    }                                                                                                \
  } while (0)

using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 128, NSG = 8, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid Stage-1 shapes");

constexpr int C_A = (MAP != 0) ? (BM * FG) : 0; // 16,384 B single-buffered int8 A tile when gathered via RMAP
constexpr int OT_BYTES = 16 * 256 * 4;          // 16,384 B (16 rows x 256 cols float epilogue, unioned over smem)
constexpr int SMEM = C_A > OT_BYTES ? C_A : OT_BYTES; // 16,384 B (<= 16 KB exact for both MAP=0 and MAP!=0)

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tile = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if (tile >= TCOUNT[0]) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int g_inter = int((TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x);
const int n_base = g_inter * 256;
if (n_base >= INTER || tile_rows <= 0) return;

const size_t xs_rows = size_t(XS_shape[1]);
const int ar = max(0, min(int(tid) / 4, tile_rows - 1));
const size_t a_row = (MAP != 0) ? size_t(RMAP[row_start + ar]) : size_t(row_start + ar);
const device uint4* asrc = (const device uint4*)(XQ + a_row * size_t(K) + (tid % 4u) * 64u);

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;

const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
    (device int8_t*)w_ex_ptr + size_t(n_base) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

bool hover = false;
ulong hm = 0;
bool hfull = false;

float sw0[CAP];
float acc_g[CAP];
float acc_u[CAP];

if constexpr (MAP != 0) {
  using a_tensor = tensor<threadgroup int8_t, extents<int, FG, BM>, tensor_inline>;
  threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
  threadgroup uint4* adst = (threadgroup uint4*)(abuf + (tid / 4u) * size_t(FG) + (tid % 4u) * 64u);
  a_tensor sA(abuf, extents<int, FG, BM>(), array<int, 2>({1, FG}));
  auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(tW0.template slice<FG, BN>(0, 0)), int>();
  hm = tnx_held_mask<CAP>(cT, hover);
  hfull = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int n_gate = n_base + half_idx * BN;
    const int n_up = INTER + n_gate;
    const size_t wsg_base = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate)) * size_t(KG);
    const size_t wsu_base = (size_t(ex) * size_t(2 * INTER) + size_t(n_up)) * size_t(KG);

#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      acc_g[i] = 0.0f;
      acc_u[i] = 0.0f;
    }

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWg(
        (device int8_t*)w_ex_ptr + size_t(n_gate) * size_t(K),
        dextents<int32_t, 2>(K, BN),
        array<int32_t, 2>({1, K}));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWu(
        (device int8_t*)w_ex_ptr + size_t(n_up) * size_t(K),
        dextents<int32_t, 2>(K, BN),
        array<int32_t, 2>({1, K}));

    for (int g = 0; g < KG; ++g) {
      const int q_cur = (g * FG) / 16;
      adst[0] = asrc[q_cur + 0];
      adst[1] = asrc[q_cur + 1];
      adst[2] = asrc[q_cur + 2];
      adst[3] = asrc[q_cur + 3];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const size_t xs_g_off = size_t(g) * xs_rows;
      const size_t wsg_g_off = wsg_base + size_t(g);
      const size_t wsu_g_off = wsu_base + size_t(g);

      auto sWg = tWg.template slice<FG, BN>(g * FG, 0);
      op_m.run(sA, sWg, cT);
      TNX_MODE1_ACCUM_SCALES(cT, wsg_g_off, acc_g);

      auto sWu = tWu.template slice<FG, BN>(g * FG, 0);
      op_m.run(sA, sWu, cT);
      TNX_MODE1_ACCUM_SCALES(cT, wsu_g_off, acc_u);

      if (g + 1 < KG || half_idx == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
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
  TNX_MODE1_EPILOGUE(cT);
} else {
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
      (device int8_t*)XQ + size_t(row_start) * size_t(K),
      dextents<int32_t, 2>(K, tile_rows),
      array<int32_t, 2>({1, K}));
  auto cT = op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<FG, BM>(0, 0)), decltype(tW0.template slice<FG, BN>(0, 0)), int>();
  hm = tnx_held_mask<CAP>(cT, hover);
  hfull = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int n_gate = n_base + half_idx * BN;
    const int n_up = INTER + n_gate;
    const size_t wsg_base = (size_t(ex) * size_t(2 * INTER) + size_t(n_gate)) * size_t(KG);
    const size_t wsu_base = (size_t(ex) * size_t(2 * INTER) + size_t(n_up)) * size_t(KG);

#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      acc_g[i] = 0.0f;
      acc_u[i] = 0.0f;
    }

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWg(
        (device int8_t*)w_ex_ptr + size_t(n_gate) * size_t(K),
        dextents<int32_t, 2>(K, BN),
        array<int32_t, 2>({1, K}));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWu(
        (device int8_t*)w_ex_ptr + size_t(n_up) * size_t(K),
        dextents<int32_t, 2>(K, BN),
        array<int32_t, 2>({1, K}));

    for (int g = 0; g < KG; ++g) {
      const size_t xs_g_off = size_t(g) * xs_rows + size_t(row_start);
      const size_t wsg_g_off = wsg_base + size_t(g);
      const size_t wsu_g_off = wsu_base + size_t(g);
      auto sA = tX.template slice<FG, BM>(g * FG, 0);
      auto sWg = tWg.template slice<FG, BN>(g * FG, 0);
      op_m.run(sA, sWg, cT);
      TNX_MODE1_ACCUM_SCALES(cT, wsg_g_off, acc_g);

      auto sWu = tWu.template slice<FG, BN>(g * FG, 0);
      op_m.run(sA, sWu, cT);
      TNX_MODE1_ACCUM_SCALES(cT, wsu_g_off, acc_u);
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
  TNX_MODE1_EPILOGUE(cT);
}

#elif FUSED_MOE_MODE == 2

#ifndef SLOT_SCATTER
#define SLOT_SCATTER 0
#endif
#ifndef DET_I32_MODE
#define DET_I32_MODE 0
#endif
#ifndef DET5_ROWCHECK
#define DET5_ROWCHECK 0
#endif
#ifndef INPLACE_ACC
#define INPLACE_ACC 0
#endif
#ifndef E_RANGE_T
#define E_RANGE_T 0
#endif
static_assert(INPLACE_ACC == 0 || (DET_I32_MODE == 5 && SLOT_SCATTER == 0), "INPLACE_ACC requires DET_I32_MODE == 5");
#if INPLACE_ACC == 0
#define TNX_M2_Y_ARR Y
#define TNX_M2_Y_INT_PTR ((const device int*)Y)
#define TNX_M2_OVF_CNT_ARR OVF_CNT
#define TNX_M2_OVF_IDX_ARR OVF_IDX
#define TNX_M2_OVF_VAL_ARR OVF_VAL
#elif INPLACE_ACC == 1
#define TNX_M2_Y_ARR ((device atomic_int*)Y_IN)
#define TNX_M2_Y_INT_PTR ((const device int*)Y_IN)
#define TNX_M2_OVF_CNT_ARR ((device atomic_uint*)OVF_CNT_IN)
#define TNX_M2_OVF_IDX_ARR OVF_IDX
#define TNX_M2_OVF_VAL_ARR OVF_VAL
#elif INPLACE_ACC == 2
#define TNX_M2_Y_ARR ((device atomic_int*)Y_IN)
#define TNX_M2_Y_INT_PTR ((const device int*)Y_IN)
#define TNX_M2_OVF_CNT_ARR ((device atomic_uint*)OVF_CNT_IN)
#define TNX_M2_OVF_IDX_ARR ((device atomic_uint*)OVF_IDX_IN)
#define TNX_M2_OVF_VAL_ARR ((device atomic_int*)OVF_VAL_IN)
#endif

#if SLOT_SCATTER != 0
#define TNX_M2_OUT_W N_STRIP
#define TNX_M2_W_OFF N_OFF
#define TNX_M2_PAIR_TO_ROW(P_) (P_)
#define TNX_M2_ROW_LIM (int(ORDER_shape[0]))
#define TNX_M2_Y_PTR_T device SLOT_T*
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      *(PTR_) = SLOT_T(RAW_VAL_);                                                                                \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 1
#define TNX_M2_OUT_W N_OUT
#define TNX_M2_W_OFF 0
#define TNX_M2_PAIR_TO_ROW(P_) ((P_) / TOPK)
#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)
#define TNX_M2_Y_PTR_T device atomic_int*
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = metal::clamp((RAW_VAL_), -1023.99f, 1023.99f);                                           \
      atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 262144.0f)), memory_order_relaxed);                \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 2
#define TNX_M2_OUT_W N_OUT
#define TNX_M2_W_OFF 0
#define TNX_M2_PAIR_TO_ROW(P_) ((P_) / TOPK)
#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)
#define TNX_M2_Y_PTR_T device atomic_int*
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = (RAW_VAL_);                                                                              \
      if (metal::abs(fv_) < 32.0f) {                                                                             \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - (const device int*)Y);                            \
        const uint row_idx_ = uint(idx_ / size_t(N_OUT));                                                        \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        atomic_fetch_add_explicit(&Y_HI[idx_], hi_, memory_order_relaxed);                                       \
        atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);                                              \
        atomic_fetch_or_explicit(&Y_ROW_OVF[row_idx_ >> 5u], 1u << (row_idx_ & 31u), memory_order_relaxed);      \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
#define TNX_M2_OUT_W N_OUT
#define TNX_M2_W_OFF 0
#define TNX_M2_PAIR_TO_ROW(P_) ((P_) / TOPK)
#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)
#define TNX_M2_Y_PTR_T device atomic_int*
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = (RAW_VAL_);                                                                              \
      if (metal::abs(fv_) < 32.0f) {                                                                             \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - (const device int*)Y);                            \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        const uint key_ = uint(idx_) + 1u;                                                                       \
        uint slot_ = (key_ * 2654435761u) & (DET4_HT_SIZE - 1u);                                                 \
        bool ok_ = false;                                                                                        \
        for (uint p_ = 0u; p_ < 128u; ++p_) {                                                                    \
          const uint cur_ = atomic_load_explicit(&HT_KEY[slot_], memory_order_relaxed);                        \
          if (cur_ == key_) { ok_ = true; break; }                                                               \
          if (cur_ == 0u) {                                                                                      \
            uint exp_ = 0u;                                                                                      \
            while (!atomic_compare_exchange_weak_explicit(&HT_KEY[slot_], &exp_, key_, memory_order_relaxed, memory_order_relaxed)) { \
              if (exp_ == key_) { ok_ = true; break; }                                                           \
              if (exp_ != 0u) break;                                                                             \
            }                                                                                                    \
            if (exp_ == 0u) { ok_ = true; break; }                                                               \
            if (ok_) break;                                                                                      \
          }                                                                                                      \
          slot_ = (slot_ + 1u) & (DET4_HT_SIZE - 1u);                                                            \
        }                                                                                                        \
        if (ok_) {                                                                                               \
          atomic_fetch_add_explicit(&HT_VAL[slot_], hi_, memory_order_relaxed);                                  \
          atomic_fetch_or_explicit(&OVF_MASK[idx_ >> 11u], 1u << ((idx_ >> 6u) & 31u), memory_order_relaxed);    \
          atomic_fetch_or_explicit(&Y_OVF[0], 1u, memory_order_relaxed);                                         \
        } else {                                                                                                 \
          atomic_fetch_or_explicit(&Y_OVF[0], 2u, memory_order_relaxed);                                         \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 5
#define TNX_M2_OUT_W N_OUT
#define TNX_M2_W_OFF 0
#define TNX_M2_PAIR_TO_ROW(P_) ((P_) / TOPK)
#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)
#define TNX_M2_Y_PTR_T device atomic_int*
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    const bool tnx_m2_live = (LIVE_);                                                                            \
    const float fv_ = tnx_m2_live ? (RAW_VAL_) : 0.0f;                                                           \
    const bool is_ovf_ = tnx_m2_live && ((HOVER_) || !(metal::abs(fv_) < 32.0f));                                \
    if (!simd_any(is_ovf_)) {                                                                                    \
      if (tnx_m2_live) {                                                                                         \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      }                                                                                                          \
    } else if (tnx_m2_live) {                                                                                    \
      if (!is_ovf_) {                                                                                            \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else if ((HOVER_) || metal::isnan(fv_)) {                                                                \
        atomic_fetch_or_explicit(&TNX_M2_OVF_CNT_ARR[0], 0x80000000u, memory_order_relaxed);                     \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - TNX_M2_Y_INT_PTR);                                \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        const uint pos_ = atomic_fetch_add_explicit(&TNX_M2_OVF_CNT_ARR[0], 1u, memory_order_relaxed);           \
        if (pos_ < 262144u) {                                                                                    \
          atomic_store_explicit(&TNX_M2_OVF_IDX_ARR[pos_], uint(idx_), memory_order_relaxed);                    \
          atomic_store_explicit(&TNX_M2_OVF_VAL_ARR[pos_], hi_, memory_order_relaxed);                           \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
#else
#define TNX_M2_OUT_W N_OUT
#define TNX_M2_W_OFF 0
#define TNX_M2_PAIR_TO_ROW(P_) ((P_) / TOPK)
#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)
#define TNX_M2_Y_PTR_T device atomic_float*
#define TNX_M2_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                     \
  do {                                                                                                           \
    if (LIVE_) {                                                                                                 \
      const float fv_ = (HOVER_) ? TNX_NAN : (RAW_VAL_);                                                         \
      atomic_fetch_add_explicit((PTR_), fv_, memory_order_relaxed);                                              \
    }                                                                                                            \
  } while (0)
#endif

using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K_IN / FG, CAP = (BM * BN) / NT;
constexpr int OT_ROWS = OT_ROWS_T;
constexpr int OT_F16 = OT_F16_T;
constexpr int TILE_PAIR = TILE_PAIR_T;
constexpr int DIRECT_SCATTER = DIRECT_SCATTER_T;
constexpr int N_REP = N_REP_T;
constexpr int COMPACT_SMEM = COMPACT_SMEM_T;
constexpr int KG2_OVERLAP = KG2_OVERLAP_T;
constexpr int OTP = (COMPACT_SMEM != 0) ? BN : ((OT_F16 != 0) ? (BN + 2) : (BN + 1));
constexpr int OT_ELEM_BYTES = (OT_F16 != 0) ? 2 : 4;
using ot_t = metal::conditional_t<(OT_F16 != 0), bfloat, float>;
static_assert(K_IN >= FG && K_IN % FG == 0, "invalid Stage-2 K_IN");
static_assert(BM == 32 || BM == 64 || BM == 128, "invalid Stage-2 BM_T");
static_assert(BM_IN == 32 || BM_IN == 64 || BM_IN == 128, "invalid Stage-2 BM_IN");
static_assert(BM <= BM_IN && (BM_IN % BM) == 0, "invalid Stage-2 BM_T vs BM_IN");
static_assert(BN == 64 || BN == 128 || BN == 256, "invalid Stage-2 BN_T");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "invalid Stage-2 NSG_T");
static_assert(OT_F16 == 0 || OT_F16 == 1, "invalid Stage-2 OT_F16_T");
static_assert(OT_ROWS == 8 || OT_ROWS == 16 || (OT_ROWS == 24 && (BN == 64 || BN == 128) && (NSG == 4 || NSG == 8)) || (OT_ROWS == 32 && (BN == 64 || BN == 128)) || (OT_ROWS == 64 && BM == 64 && (BN == 64 || BN == 128)), "invalid Stage-2 OT_ROWS_T");
static_assert(TILE_PAIR == 1 || (TILE_PAIR == 2 && BM == 64 && BM_IN == 64 && EXPERT_PERSIST == 0), "invalid Stage-2 TILE_PAIR_T");
static_assert(DIRECT_SCATTER == 0 || DIRECT_SCATTER == 1, "invalid Stage-2 DIRECT_SCATTER_T");
static_assert(DIRECT_SCATTER != 0 || (NSG * BN) % (OT_ROWS * 32) == 0 || (NSG < OT_ROWS && (OT_ROWS % NSG) == 0 && (BN % 32) == 0), "invalid Stage-2 scatter mapping");
static_assert(E_RANGE_T == 0 || (EXPERT_PERSIST == 0 && TILE_PAIR == 1), "invalid Stage-2 E_RANGE_T");
static_assert(N_REP == 1 || N_REP == 2 || N_REP == 4, "invalid Stage-2 N_REP_T");
static_assert(N_REP == 1 || (EXPERT_PERSIST == 0 && TILE_PAIR == 1 && TILE_X != 0 && BM == 64 && BM_IN == 64 && BN == 128 && NSG == 8 && ((TNX_M2_OUT_W) % (BN * N_REP)) == 0), "invalid Stage-2 N_REP_T config");
static_assert(COMPACT_SMEM == 0 || COMPACT_SMEM == 1, "invalid Stage-2 COMPACT_SMEM_T");
static_assert(KG2_OVERLAP == 0 || KG2_OVERLAP == 1, "invalid Stage-2 KG2_OVERLAP_T");
static_assert(COMPACT_SMEM == 0 || (EXPERT_PERSIST == 0 && TILE_PAIR == 1 && DIRECT_SCATTER == 0 && N_REP == 1 && OT_F16 == 0 && OT_ROWS == 32 && BN == 128 && BM == 64 && NSG == 8 && SLOT_SCATTER == 0), "invalid Stage-2 COMPACT_SMEM_T config");
constexpr int OT_BYTES = (DIRECT_SCATTER != 0) ? 0 : (OT_ROWS * OTP * OT_ELEM_BYTES);
constexpr int EP_META = (COMPACT_SMEM != 0) ? 0 : (TILE_PAIR * BM * 8);
constexpr int EP_BYTES = OT_BYTES + EP_META;
constexpr int WS_BYTES_RAW = BN * KG * 4;
constexpr int XS_BYTES_RAW = BM * KG * 4;
constexpr int SCRATCH_BYTES_RAW = XS_BYTES_RAW > EP_BYTES ? XS_BYTES_RAW : EP_BYTES;
constexpr int NREP_SCRATCH_MAX = WS_BYTES_RAW > OT_BYTES ? WS_BYTES_RAW : OT_BYTES;
constexpr bool USE_SC_SMEM = (EXPERT_PERSIST != 0)
    ? ((WS_BYTES_RAW + SCRATCH_BYTES_RAW) <= 12288)
    : ((N_REP > 1)
        ? ((NREP_SCRATCH_MAX + XS_BYTES_RAW + EP_META) <= 16384)
        : (((TILE_PAIR * BM + BN) * KG * 4) <= 16384));
constexpr int NREP_SCRATCH_BYTES = USE_SC_SMEM ? NREP_SCRATCH_MAX : OT_BYTES;
constexpr int NREP_XS_OFF = NREP_SCRATCH_BYTES;
constexpr int NREP_META_OFF = NREP_SCRATCH_BYTES + (USE_SC_SMEM ? XS_BYTES_RAW : 0);
constexpr int NREP_BODY_BYTES = NREP_META_OFF + EP_META;
constexpr int C_SC = USE_SC_SMEM ? ((TILE_PAIR * BM + BN) * KG * 4) : 0;
constexpr bool NONOVERLAP_META = (COMPACT_SMEM != 0)
    ? false
    : ((N_REP > 1)
        ? true
        : ((EXPERT_PERSIST == 0) && USE_SC_SMEM &&
            ((DIRECT_SCATTER != 0) ? ((C_SC + EP_META) <= 16384) : (OT_BYTES >= C_SC))));
constexpr int META_OFF = (COMPACT_SMEM != 0) ? 0 : ((N_REP > 1) ? NREP_META_OFF : ((DIRECT_SCATTER != 0 && NONOVERLAP_META) ? C_SC : OT_BYTES));
constexpr int WS_BYTES = (EXPERT_PERSIST != 0 && USE_SC_SMEM) ? WS_BYTES_RAW : 0;
constexpr int XS_BYTES = (EXPERT_PERSIST != 0 && USE_SC_SMEM) ? XS_BYTES_RAW : 0;
constexpr int SCRATCH_BYTES = XS_BYTES > EP_BYTES ? XS_BYTES : EP_BYTES;
constexpr int BODY_BYTES = (EXPERT_PERSIST != 0)
    ? (WS_BYTES + SCRATCH_BYTES)
    : ((N_REP > 1)
        ? NREP_BODY_BYTES
        : ((DIRECT_SCATTER != 0 && NONOVERLAP_META) ? (C_SC + EP_META) : (C_SC > EP_BYTES ? C_SC : EP_BYTES)));
constexpr int MIN_SCAN_BYTES = (EXPERT_PERSIST != 0) ? ((NT + NSG + 3) * 4) : 0;
constexpr int SMEM = BODY_BYTES > MIN_SCAN_BYTES ? BODY_BYTES : MIN_SCAN_BYTES;
static_assert(SMEM <= 32768, "Stage-2 SMEM exceeds 32 KB");
static_assert(N_REP == 1 || SMEM <= 16384, "Stage-2 N_REP_T SMEM exceeds 16 KB");
static_assert(COMPACT_SMEM == 0 || SMEM <= 16384, "Stage-2 COMPACT_SMEM_T exceeds 16 KB");
#define TNX_M2_OT_IDX(R_, C_) ((COMPACT_SMEM != 0) ? ((R_) * 128 + ((C_) ^ (((R_) & 7) << 2))) : ((R_) * OTP + (C_)))

#define TNX_M2_DIRECT_SCATTER(C_OP_, ACC_, T_ROWS_, META_BASE_, N_ALIGN_, N_LIVE_, TOK_T_, WT_T_)                \
  do {                                                                                                           \
    if (simd_all(hfull)) {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                                         \
      TNX_FOR_ALL_IN(CAP, (C_OP_), i_, r_c_, n_c_) {                                                             \
        const bool in_bounds_ = (r_c_ < (T_ROWS_)) && ((N_ALIGN_) || n_c_ < (N_LIVE_));                        \
        const int tok_ = in_bounds_ ? (TOK_T_)[(META_BASE_) + r_c_] : -1;                                        \
        const bool live_ = in_bounds_ && (tok_ >= 0 && tok_ < m_rows);                                           \
        const size_t safe_idx_ = live_ ? (size_t(tok_) * size_t(TNX_M2_OUT_W) + size_t(n0 + n_c_)) : 0ul;        \
        const float val_ = live_ ? ((ACC_)[i_] * (WT_T_)[(META_BASE_) + r_c_]) : 0.0f;                           \
        TNX_M2_ATOMIC_SCATTER(&TNX_M2_Y_ARR[safe_idx_], val_, hover, live_);                                     \
      }                                                                                                          \
    } else {                                                                                                     \
      _Pragma("clang loop unroll(full)")                                                                         \
      for (short i_ = 0; i_ < short(CAP); ++i_) {                                                                \
        bool live_ = false;                                                                                      \
        size_t safe_idx_ = 0ul;                                                                                  \
        float val_ = 0.0f;                                                                                       \
        if (TNX_HELD_BIT(hm, i_)) {                                                                              \
          const auto ids_ = (C_OP_).get_multidimensional_index(i_);                                              \
          const int n_c_ = int(ids_[0]);                                                                         \
          const int r_c_ = int(ids_[1]);                                                                         \
          if (r_c_ < (T_ROWS_) && ((N_ALIGN_) || n_c_ < (N_LIVE_))) {                                            \
            const int tok_ = (TOK_T_)[(META_BASE_) + r_c_];                                                      \
            if (tok_ >= 0 && tok_ < m_rows) {                                                                    \
              live_ = true;                                                                                      \
              safe_idx_ = size_t(tok_) * size_t(TNX_M2_OUT_W) + size_t(n0 + n_c_);                               \
              val_ = (ACC_)[i_] * (WT_T_)[(META_BASE_) + r_c_];                                                  \
            }                                                                                                    \
          }                                                                                                      \
        }                                                                                                        \
        TNX_M2_ATOMIC_SCATTER(&TNX_M2_Y_ARR[safe_idx_], val_, hover, live_);                                     \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];

if constexpr (EXPERT_PERSIST != 0) {
  const uint nblk = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
  const uint exp_slot = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
  const int n0 = int(nblk) * BN;
  if (tc == 0u || n0 >= TNX_M2_OUT_W) return;
  const int n_live = min(BN, TNX_M2_OUT_W - n0);

  TNX_FIND_EXPERT_TILE_RANGE(TILES, tc, exp_slot, tid, sgid, lane, NT, NSG, smem, t_lo, t_hi);
  if (t_lo >= t_hi) return;

  const uint ex = ((const device uint4*)TILES)[t_lo].y;
  const size_t xs_rows = size_t(ACT_S_shape[1]);
  const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0)) * size_t(KG);
  const int m_rows = TNX_M2_ROW_LIM;

  threadgroup float* ws_t = (threadgroup float*)smem;
  threadgroup uchar* scratch = smem + WS_BYTES;
  if constexpr (USE_SC_SMEM) {
    for (uint i = tid; i < uint(BN * KG); i += NT) {
      const int col_local = int(i) / KG;
      const int g_idx = int(i) % KG;
      ws_t[g_idx * BN + col_local] = (col_local < n_live)
          ? WS_DN[ws_base + size_t(col_local) * size_t(KG) + size_t(g_idx)]
          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
      (device int8_t*)W_DN + (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0)) * size_t(K_IN),
      dextents<int32_t, 2>(K_IN, n_live),
      array<int32_t, 2>({1, K_IN}));

  constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
  bool hover = false;
  auto cT0 = op_m.template get_destination_cooperative_tensor<
      decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)ACT_Q, dextents<int32_t, 2>(K_IN, BM), array<int32_t, 2>({1, K_IN})).template slice<FG, BM>(0, 0)),
      decltype(tW.template slice<FG, BN>(0, 0)), int>();
  const ulong hm = tnx_held_mask<CAP>(cT0, hover);
  const bool hfull = (hm == TNX_FULL_MASK(CAP));

  for (uint tile_i = t_lo; tile_i < t_hi;) {
    const uint4 td = ((const device uint4*)TILES)[tile_i];
    const int row_start = int(td.x);
    int tile_rows = int(td.z);
    uint step = 1u;
    if constexpr (COALESCE_TILES != 0) {
      if (tile_i + 1u < t_hi) {
        const uint4 td1 = ((const device uint4*)TILES)[tile_i + 1u];
        const int tr1 = int(td1.z);
        if (tile_rows > 0 && tr1 > 0 && int(td1.x) == row_start + tile_rows && (tile_rows + tr1) <= BM) {
          tile_rows += tr1;
          step = 2u;
        }
      }
    }
    const bool need_pre_bar = (tile_i > t_lo);
    tile_i += step;
    if (tile_rows <= 0) continue;
    if (need_pre_bar) threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;

    threadgroup float* xs_t = (threadgroup float*)scratch;
    if constexpr (USE_SC_SMEM) {
      for (uint i = tid; i < uint(BM * KG); i += NT) {
        const int g = int(i) / BM;
        const int xr_raw = int(i) % BM;
        const int xr = max(0, min(xr_raw, tile_rows - 1));
        xs_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_start + xr)];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
        (device int8_t*)ACT_Q + size_t(row_start) * size_t(K_IN),
        dextents<int32_t, 2>(K_IN, tile_rows),
        array<int32_t, 2>({1, K_IN}));

    for (int g = 0; g < KG; ++g) {
      auto sa = tX.template slice<FG, BM>(g * FG, 0);
      auto sb = tW.template slice<FG, BN>(g * FG, 0);
      op_m.run(sa, sb, cT0);
      if constexpr (USE_SC_SMEM) {
        const threadgroup float* xsg = xs_t + g * BM;
        const threadgroup float* wsg = ws_t + g * BN;
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
            acc[i] = metal::fma(float(cT0[i]), xsg[r_c] * wsg[n_c], acc[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
            acc[i] = metal::fma(float(cT0[i]), xsg[r_c] * wsg[n_c], acc[i]);
          }
        }
      } else {
        const size_t xs_g_off = size_t(g) * xs_rows + size_t(row_start);
        const size_t ws_g_off = ws_base + size_t(g);
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
            const int xr = min(r_c, tile_rows - 1);
            const float xs_r = ACT_S[xs_g_off + size_t(xr)];
            const float ws_r = (n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc[i] = metal::fma(float(cT0[i]), xs_r * ws_r, acc[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
            const int xr = min(r_c, tile_rows - 1);
            const float xs_r = ACT_S[xs_g_off + size_t(xr)];
            const float ws_r = (n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc[i] = metal::fma(float(cT0[i]), xs_r * ws_r, acc[i]);
          }
        }
      }
    }

    if constexpr (USE_SC_SMEM) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup ot_t* ot = (threadgroup ot_t*)scratch;
    threadgroup int* tok_t = (threadgroup int*)(scratch + OT_BYTES);
    threadgroup float* wt_t = (threadgroup float*)(scratch + OT_BYTES + BM * 4);
    if (int(tid) < tile_rows) {
      const int orig_pair = int(ORDER[row_start + int(tid)]);
      tok_t[tid] = TNX_M2_PAIR_TO_ROW(orig_pair);
      wt_t[tid] = float(SCORES[orig_pair]);
    }

    if constexpr (DIRECT_SCATTER != 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TNX_M2_DIRECT_SCATTER(cT0, acc, tile_rows, 0, false, n_live, tok_t, wt_t);
    } else {
    for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
      if (OT_ROWS * h >= tile_rows) break;
      if (h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          const int r = r_c - OT_ROWS * h;
          if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = ot_t(acc[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          const int r = r_c - OT_ROWS * h;
          if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = ot_t(acc[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (NSG >= OT_ROWS) {
        constexpr int SGS_PER_ROW = NSG / OT_ROWS;
        constexpr int COLS_PER_SG = BN / SGS_PER_ROW;
        constexpr int CHUNKS = COLS_PER_SG / 32;
        const int lr = int(sgid) / SGS_PER_ROW;
        const int col_base_sg = (int(sgid) % SGS_PER_ROW) * COLS_PER_SG;
        const int row = OT_ROWS * h + lr;
        if (row < tile_rows) {
          const int tok = tok_t[row];
          const float w_row = wt_t[row];
          if (tok >= 0 && tok < m_rows) {
            const size_t y_base = size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0);
            #pragma clang loop unroll(full)
            for (int chunk = 0; chunk < CHUNKS; ++chunk) {
              const int col_local = col_base_sg + chunk * 32 + int(lane);
              const bool col_live = ((TNX_M2_OUT_W % BN) == 0) || (col_local < n_live);
              TNX_M2_ATOMIC_SCATTER(
                  &TNX_M2_Y_ARR[y_base + (col_live ? size_t(col_local) : 0ul)],
                  col_live ? (float(ot[lr * OTP + col_local]) * w_row) : 0.0f,
                  hover,
                  col_live);
            }
          }
        }
      } else {
        constexpr int ROWS_PER_SG = OT_ROWS / NSG;
        constexpr int CHUNKS = BN / 32;
        const int row_base = int(sgid) * ROWS_PER_SG;
        for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
          const int lr = row_base + r_sub;
          const int row = OT_ROWS * h + lr;
          if (row >= tile_rows) break;
          const int tok = tok_t[row];
          const float w_row = wt_t[row];
          if (tok >= 0 && tok < m_rows) {
            const size_t y_base = size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0);
            #pragma clang loop unroll(full)
            for (int chunk = 0; chunk < CHUNKS; ++chunk) {
              const int col_local = chunk * 32 + int(lane);
              const bool col_live = ((TNX_M2_OUT_W % BN) == 0) || (col_local < n_live);
              TNX_M2_ATOMIC_SCATTER(
                  &TNX_M2_Y_ARR[y_base + (col_live ? size_t(col_local) : 0ul)],
                  col_live ? (float(ot[lr * OTP + col_local]) * w_row) : 0.0f,
                  hover,
                  col_live);
            }
          }
        }
      }
    }
    }
  }
} else if constexpr (TILE_PAIR == 2) {
const uint pair_idx = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if (pair_idx >= tc) return;

const uint4 td = ((const device uint4*)TILES)[pair_idx];
const int row_s0 = int(td.x);
const uint ex = td.y;
const int tr0 = int(td.z);
const int tr1 = int(td.w);
const int n0 = int((TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x) * BN;
if (n0 >= TNX_M2_OUT_W || tr0 <= 0) return;

constexpr bool N_ALIGNED = (TNX_M2_OUT_W % BN) == 0;
const int n_live = N_ALIGNED ? BN : min(BN, TNX_M2_OUT_W - n0);
const bool has_t1 = (tr1 > 0);
const int row_s1 = row_s0 + BM;
const size_t xs_rows = size_t(ACT_S_shape[1]);
const int m_rows = TNX_M2_ROW_LIM;

threadgroup float* xs0_t = (threadgroup float*)smem;
threadgroup float* xs1_t = xs0_t + BM * KG;
threadgroup float* ws_t = xs1_t + BM * KG;
threadgroup int* tok_t = (threadgroup int*)(smem + META_OFF);
threadgroup float* wt_t = (threadgroup float*)(smem + META_OFF + 2 * BM * 4);

if constexpr (USE_SC_SMEM) {
  if constexpr (KG == 2 && BM <= NT) {
    if (int(tid) < BM * 2) {
      const int g = int(tid) / BM;
      const int xr_raw = int(tid) % BM;
      const int xr0 = min(xr_raw, tr0 - 1);
      xs0_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_s0 + xr0)];
      if (has_t1) {
        const int xr1 = min(xr_raw, tr1 - 1);
        xs1_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_s1 + xr1)];
      }
    }
  } else {
    for (uint i = tid; i < uint(BM * KG); i += NT) {
      const int g = int(i) / BM;
      const int xr_raw = int(i) % BM;
      const int xr0 = min(xr_raw, tr0 - 1);
      xs0_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_s0 + xr0)];
      if (has_t1) {
        const int xr1 = min(xr_raw, tr1 - 1);
        xs1_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_s1 + xr1)];
      }
    }
  }
  if constexpr (KG == 2 && N_ALIGNED && BN <= NT) {
    if (int(tid) < BN) {
      const float2 wv = *(const device float2*)(WS_DN + (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0 + int(tid))) * 2u);
      ws_t[tid] = wv.x;
      ws_t[BN + tid] = wv.y;
    }
  } else if constexpr (KG == 4 && N_ALIGNED && BN <= NT) {
    if (int(tid) < BN) {
      const float4 wv = *(const device float4*)(WS_DN + (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0 + int(tid))) * 4u);
      ws_t[tid] = wv.x;
      ws_t[BN + tid] = wv.y;
      ws_t[2 * BN + tid] = wv.z;
      ws_t[3 * BN + tid] = wv.w;
    }
  } else {
    for (uint i = tid; i < uint(BN * KG); i += NT) {
      const int col_local = int(i) / KG;
      const int g_idx = int(i) % KG;
      ws_t[g_idx * BN + col_local] = (N_ALIGNED || col_local < n_live)
          ? WS_DN[(size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0 + col_local)) * size_t(KG) + size_t(g_idx)]
          : 0.0f;
    }
  }
  if constexpr (NONOVERLAP_META) {
    if (int(tid) < tr0) {
      const int orig_pair0 = int(ORDER[row_s0 + int(tid)]);
      tok_t[tid] = TNX_M2_PAIR_TO_ROW(orig_pair0);
      wt_t[tid] = float(SCORES[orig_pair0]);
    }
    if (has_t1 && int(tid) < tr1) {
      const int orig_pair1 = int(ORDER[row_s1 + int(tid)]);
      tok_t[BM + tid] = TNX_M2_PAIR_TO_ROW(orig_pair1);
      wt_t[BM + tid] = float(SCORES[orig_pair1]);
    }
  }
}

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
    (device int8_t*)W_DN + (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0)) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, N_ALIGNED ? BN : n_live),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX0(
    (device int8_t*)ACT_Q + size_t(row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, tr0),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX1(
    (device int8_t*)ACT_Q + size_t(has_t1 ? row_s1 : row_s0) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, has_t1 ? tr1 : 1),
    array<int32_t, 2>({1, K_IN}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
bool hover = false;
auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX0.template slice<FG, BM>(0, 0)), decltype(tW.template slice<FG, BN>(0, 0)), int>();
const ulong hm = tnx_held_mask<CAP>(cT0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));
if constexpr (USE_SC_SMEM) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

float acc0[CAP];
float acc1[CAP];
const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0)) * size_t(KG);
if constexpr (KG == 2 && USE_SC_SMEM) {
  auto sb0 = tW.template slice<FG, BN>(0, 0);
  auto sa00 = tX0.template slice<FG, BM>(0, 0);
  auto sb1 = tW.template slice<FG, BN>(FG, 0);
  auto sa01 = tX0.template slice<FG, BM>(FG, 0);
  const threadgroup float* xsg00 = xs0_t;
  const threadgroup float* wsg0 = ws_t;
  const threadgroup float* xsg01 = xs0_t + BM;
  const threadgroup float* wsg1 = ws_t + BN;
  if constexpr (KG2_OVERLAP != 0) {
    auto cT1 = cT0;
    if (has_t1) {
      auto sa10 = tX1.template slice<FG, BM>(0, 0);
      auto sa11 = tX1.template slice<FG, BM>(FG, 0);
      const threadgroup float* xsg10 = xs1_t;
      const threadgroup float* xsg11 = xs1_t + BM;
      op_m.run(sa00, sb0, cT0);
      op_m.run(sa10, sb0, cT1);
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          acc0[i] = float(cT0[i]) * (xsg00[r_c] * wsg0[n_c]);
          acc1[i] = float(cT1[i]) * (xsg10[r_c] * wsg0[n_c]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          acc0[i] = float(cT0[i]) * (xsg00[r_c] * wsg0[n_c]);
          acc1[i] = float(cT1[i]) * (xsg10[r_c] * wsg0[n_c]);
        }
      }
      op_m.run(sa01, sb1, cT0);
      op_m.run(sa11, sb1, cT1);
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          acc0[i] = metal::fma(float(cT0[i]), xsg01[r_c] * wsg1[n_c], acc0[i]);
          acc1[i] = metal::fma(float(cT1[i]), xsg11[r_c] * wsg1[n_c], acc1[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          acc0[i] = metal::fma(float(cT0[i]), xsg01[r_c] * wsg1[n_c], acc0[i]);
          acc1[i] = metal::fma(float(cT1[i]), xsg11[r_c] * wsg1[n_c], acc1[i]);
        }
      }
    } else {
      op_m.run(sa00, sb0, cT0);
      op_m.run(sa01, sb1, cT1);
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
          acc0[i] = float(cT0[i]) * (xsg00[r_c] * wsg0[n_c]);
          acc0[i] = metal::fma(float(cT1[i]), xsg01[r_c] * wsg1[n_c], acc0[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
          acc0[i] = float(cT0[i]) * (xsg00[r_c] * wsg0[n_c]);
          acc0[i] = metal::fma(float(cT1[i]), xsg01[r_c] * wsg1[n_c], acc0[i]);
        }
      }
    }
  } else {
    op_m.run(sa00, sb0, cT0);
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc0[i] = float(cT0[i]) * (xsg00[r_c] * wsg0[n_c]);
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc0[i] = float(cT0[i]) * (xsg00[r_c] * wsg0[n_c]);
    }
    if (has_t1) {
      auto sa10 = tX1.template slice<FG, BM>(0, 0);
      op_m.run(sa10, sb0, cT0);
      const threadgroup float* xsg10 = xs1_t;
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc1[i] = float(cT0[i]) * (xsg10[r_c] * wsg0[n_c]);
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc1[i] = float(cT0[i]) * (xsg10[r_c] * wsg0[n_c]);
      }
    }
    op_m.run(sa01, sb1, cT0);
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc0[i] = metal::fma(float(cT0[i]), xsg01[r_c] * wsg1[n_c], acc0[i]);
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc0[i] = metal::fma(float(cT0[i]), xsg01[r_c] * wsg1[n_c], acc0[i]);
    }
    if (has_t1) {
      auto sa11 = tX1.template slice<FG, BM>(FG, 0);
      op_m.run(sa11, sb1, cT0);
      const threadgroup float* xsg11 = xs1_t + BM;
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc1[i] = metal::fma(float(cT0[i]), xsg11[r_c] * wsg1[n_c], acc1[i]);
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc1[i] = metal::fma(float(cT0[i]), xsg11[r_c] * wsg1[n_c], acc1[i]);
      }
    }
  }
} else {
  for (int g = 0; g < KG; ++g) {
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    auto sa0 = tX0.template slice<FG, BM>(g * FG, 0);
    op_m.run(sa0, sb, cT0);
    if constexpr (USE_SC_SMEM) {
      const threadgroup float* xsg0 = xs0_t + g * BM;
      const threadgroup float* wsg = ws_t + g * BN;
      if (g == 0) {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc0[i] = float(cT0[i]) * (xsg0[r_c] * wsg[n_c]);
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc0[i] = float(cT0[i]) * (xsg0[r_c] * wsg[n_c]);
        }
      } else {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc0[i] = metal::fma(float(cT0[i]), xsg0[r_c] * wsg[n_c], acc0[i]);
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc0[i] = metal::fma(float(cT0[i]), xsg0[r_c] * wsg[n_c], acc0[i]);
        }
      }
      if (has_t1) {
        auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
        op_m.run(sa1, sb, cT0);
        const threadgroup float* xsg1 = xs1_t + g * BM;
        if (g == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc1[i] = float(cT0[i]) * (xsg1[r_c] * wsg[n_c]);
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc1[i] = float(cT0[i]) * (xsg1[r_c] * wsg[n_c]);
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) acc1[i] = metal::fma(float(cT0[i]), xsg1[r_c] * wsg[n_c], acc1[i]);
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) acc1[i] = metal::fma(float(cT0[i]), xsg1[r_c] * wsg[n_c], acc1[i]);
          }
        }
      }
    } else {
      const size_t xs0_g_off = size_t(g) * xs_rows + size_t(row_s0);
      const size_t xs1_g_off = size_t(g) * xs_rows + size_t(row_s1);
      const size_t ws_g_off = ws_base + size_t(g);
      if (g == 0) {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc0[i] = float(cT0[i]) * (ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r);
          }
        }
      } else {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r, acc0[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc0[i] = metal::fma(float(cT0[i]), ACT_S[xs0_g_off + size_t(min(r_c, tr0 - 1))] * ws_r, acc0[i]);
          }
        }
      }
      if (has_t1) {
        auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
        op_m.run(sa1, sb, cT0);
        if (g == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
              const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
              acc1[i] = float(cT0[i]) * (ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
              const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
              acc1[i] = float(cT0[i]) * (ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r);
            }
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
              const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
              acc1[i] = metal::fma(float(cT0[i]), ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r, acc1[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
              const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
              acc1[i] = metal::fma(float(cT0[i]), ACT_S[xs1_g_off + size_t(min(r_c, tr1 - 1))] * ws_r, acc1[i]);
            }
          }
        }
      }
    }
  }
}

if constexpr (USE_SC_SMEM && (DIRECT_SCATTER == 0 || !NONOVERLAP_META)) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup ot_t* ot = (threadgroup ot_t*)smem;
if constexpr (!NONOVERLAP_META) {
  if (int(tid) < tr0) {
    const int orig_pair0 = int(ORDER[row_s0 + int(tid)]);
    tok_t[tid] = TNX_M2_PAIR_TO_ROW(orig_pair0);
    wt_t[tid] = float(SCORES[orig_pair0]);
  }
  if (has_t1 && int(tid) < tr1) {
    const int orig_pair1 = int(ORDER[row_s1 + int(tid)]);
    tok_t[BM + tid] = TNX_M2_PAIR_TO_ROW(orig_pair1);
    wt_t[BM + tid] = float(SCORES[orig_pair1]);
  }
  if constexpr (DIRECT_SCATTER != 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if constexpr (DIRECT_SCATTER != 0) {
  TNX_M2_DIRECT_SCATTER(cT0, acc0, tr0, 0, N_ALIGNED, n_live, tok_t, wt_t);
  if (has_t1) {
    TNX_M2_DIRECT_SCATTER(cT0, acc1, tr1, BM, N_ALIGNED, n_live, tok_t, wt_t);
  }
} else {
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
        if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = ot_t((p == 0) ? acc0[i] : acc1[i]);
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = ot_t((p == 0) ? acc0[i] : acc1[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (NSG >= OT_ROWS) {
      constexpr int SGS_PER_ROW = NSG / OT_ROWS;
      constexpr int COLS_PER_SG = BN / SGS_PER_ROW;
      constexpr int CHUNKS = COLS_PER_SG / 32;
      const int lr = int(sgid) / SGS_PER_ROW;
      const int col_base_sg = (int(sgid) % SGS_PER_ROW) * COLS_PER_SG;
      const int row = OT_ROWS * h + lr;
      if (row < p_rows) {
        const int tok = tok_t[meta_off + row];
        const float w_row = wt_t[meta_off + row];
        if (tok >= 0 && tok < m_rows) {
          const size_t y_base = size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0);
#if SLOT_SCATTER != 0
          if constexpr (sizeof(SLOT_T) == 2 && N_ALIGNED && COLS_PER_SG == 128) {
            if (!hover) {
              const int col4 = col_base_sg + int(lane) * 4;
              const threadgroup ot_t* src = ot + lr * OTP + col4;
              const vec<SLOT_T, 4> vv = vec<SLOT_T, 4>(
                  SLOT_T(float(src[0]) * w_row), SLOT_T(float(src[1]) * w_row),
                  SLOT_T(float(src[2]) * w_row), SLOT_T(float(src[3]) * w_row));
              *(device uint2*)(&Y[y_base + size_t(col4)]) = as_type<uint2>(vv);
            }
          } else if constexpr (sizeof(SLOT_T) == 2 && N_ALIGNED && COLS_PER_SG == 64) {
            if (!hover) {
              const int col2 = col_base_sg + int(lane) * 2;
              const threadgroup ot_t* src = ot + lr * OTP + col2;
              const vec<SLOT_T, 2> vv = vec<SLOT_T, 2>(SLOT_T(float(src[0]) * w_row), SLOT_T(float(src[1]) * w_row));
              *(device uint*)(&Y[y_base + size_t(col2)]) = as_type<uint>(vv);
            }
          } else if constexpr (sizeof(SLOT_T) == 4 && N_ALIGNED && COLS_PER_SG == 128) {
            if (!hover) {
              const int col4 = col_base_sg + int(lane) * 4;
              const threadgroup ot_t* src = ot + lr * OTP + col4;
              *(device float4*)(&Y[y_base + size_t(col4)]) = float4(
                  float(src[0]) * w_row, float(src[1]) * w_row,
                  float(src[2]) * w_row, float(src[3]) * w_row);
            }
          } else if constexpr (sizeof(SLOT_T) == 4 && N_ALIGNED && COLS_PER_SG == 64) {
            if (!hover) {
              const int col2 = col_base_sg + int(lane) * 2;
              const threadgroup ot_t* src = ot + lr * OTP + col2;
              *(device float2*)(&Y[y_base + size_t(col2)]) = float2(
                  float(src[0]) * w_row, float(src[1]) * w_row);
            }
          } else
#endif
          {
            #pragma clang loop unroll(full)
            for (int chunk = 0; chunk < CHUNKS; ++chunk) {
              const int col_local = col_base_sg + chunk * 32 + int(lane);
              const bool col_live = (N_ALIGNED || col_local < n_live);
              TNX_M2_ATOMIC_SCATTER(
                  &TNX_M2_Y_ARR[y_base + (col_live ? size_t(col_local) : 0ul)],
                  col_live ? (float(ot[lr * OTP + col_local]) * w_row) : 0.0f,
                  hover,
                  col_live);
            }
          }
        }
      }
    } else {
      constexpr int ROWS_PER_SG = OT_ROWS / NSG;
      constexpr int CHUNKS = BN / 32;
      const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
      for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
        const int lr = row_base + r_sub;
        const int row = OT_ROWS * h + lr;
        if (row >= p_rows) break;
        const int tok = tok_t[meta_off + row];
        const float w_row = wt_t[meta_off + row];
        if (tok >= 0 && tok < m_rows) {
          const size_t y_base = size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0);
#if SLOT_SCATTER != 0
          if constexpr (sizeof(SLOT_T) == 2 && N_ALIGNED && BN == 128) {
            if (!hover) {
              const int col4 = int(lane) * 4;
              const threadgroup ot_t* src = ot + lr * OTP + col4;
              const vec<SLOT_T, 4> vv = vec<SLOT_T, 4>(
                  SLOT_T(float(src[0]) * w_row), SLOT_T(float(src[1]) * w_row),
                  SLOT_T(float(src[2]) * w_row), SLOT_T(float(src[3]) * w_row));
              *(device uint2*)(&Y[y_base + size_t(col4)]) = as_type<uint2>(vv);
            }
          } else if constexpr (sizeof(SLOT_T) == 4 && N_ALIGNED && BN == 128) {
            if (!hover) {
              const int col4 = int(lane) * 4;
              const threadgroup ot_t* src = ot + lr * OTP + col4;
              *(device float4*)(&Y[y_base + size_t(col4)]) = float4(
                  float(src[0]) * w_row, float(src[1]) * w_row,
                  float(src[2]) * w_row, float(src[3]) * w_row);
            }
          } else
#endif
          {
#if (DET_I32_MODE == 2 || DET_I32_MODE == 5) && DET5_ROWCHECK != 0
            if constexpr (N_ALIGNED && CHUNKS == 4) {
              const threadgroup ot_t* ot_row = ot + lr * OTP + int(lane);
              TNX_M2_Y_PTR_T y_ptr = &TNX_M2_Y_ARR[y_base + size_t(lane)];
              const float v0 = float(ot_row[0]) * w_row;
              const float v1 = float(ot_row[32]) * w_row;
              const float v2 = float(ot_row[64]) * w_row;
              const float v3 = float(ot_row[96]) * w_row;
              const float vmax = metal::max(metal::max(metal::abs(v0), metal::abs(v1)), metal::max(metal::abs(v2), metal::abs(v3)));
              const bool any_ovf = (!hover) && !(vmax < 32.0f);
              if (!simd_any(any_ovf)) {
                if (!hover) {
                  atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), memory_order_relaxed);
                  atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), memory_order_relaxed);
                  atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), memory_order_relaxed);
                  atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), memory_order_relaxed);
                }
              } else {
                const float vals[4] = { v0, v1, v2, v3 };
                for (int chunk = 0; chunk < 4; ++chunk) {
                  TNX_M2_ATOMIC_SCATTER(&y_ptr[chunk * 32], vals[chunk], hover, true);
                }
              }
            } else
#endif
            {
              #pragma clang loop unroll(full)
              for (int chunk = 0; chunk < CHUNKS; ++chunk) {
                const int col_local = chunk * 32 + int(lane);
                const bool col_live = (N_ALIGNED || col_local < n_live);
                TNX_M2_ATOMIC_SCATTER(
                    &TNX_M2_Y_ARR[y_base + (col_live ? size_t(col_local) : 0ul)],
                    col_live ? (float(ot[lr * OTP + col_local]) * w_row) : 0.0f,
                    hover,
                    col_live);
              }
            }
          }
        }
      }
    }
  }
}
}
} else {
constexpr int SUB_N = BM_IN / BM;
const uint tile_0 = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const int n_blk_base = int((TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x);
#if INPLACE_ACC == 2
if (tid == 0u && tile_0 == 0u && n_blk_base == 0) {
  atomic_store_explicit(&SYNC_OUT[0], 0u, memory_order_relaxed);
}
#endif
if (n_blk_base * N_REP * BN >= TNX_M2_OUT_W) return;
#if E_RANGE_T != 0
const uint e_lo = E_RANGE[0];
const uint e_hi = E_RANGE[1];
const uint tile_stride = E_RANGE[2];
const uint r_lo = (e_lo < e_hi) ? (EXPERT_TILE_OFF[e_lo] * uint(SUB_N)) : 0u;
const uint r_hi = (e_lo < e_hi) ? (min(tc, EXPERT_TILE_OFF[e_hi]) * uint(SUB_N)) : 0u;
#else
const uint e_lo = 0u;
const uint tile_stride = 1u;
const uint r_lo = 0u;
const uint r_hi = tc * uint(SUB_N);
#endif
const uint first_raw = r_lo + tile_0;
if (first_raw >= r_hi) return;

constexpr bool N_ALIGNED = (TNX_M2_OUT_W % BN) == 0;
const int m_rows = TNX_M2_ROW_LIM;

threadgroup float* xs_t = (N_REP > 1) ? (threadgroup float*)(smem + NREP_XS_OFF) : (threadgroup float*)smem;
threadgroup float* ws_t = (N_REP > 1) ? (threadgroup float*)smem : (xs_t + BM * KG);
threadgroup int* tok_t = (threadgroup int*)(smem + META_OFF);
threadgroup float* wt_t = (threadgroup float*)(smem + META_OFF + BM * 4);
const size_t xs_rows = size_t(ACT_S_shape[1]);

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;

bool hover = false;
auto cT = op_m.template get_destination_cooperative_tensor<
    decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)ACT_Q, dextents<int32_t, 2>(K_IN, BM), array<int32_t, 2>({1, K_IN})).template slice<FG, BM>(0, 0)),
    decltype(tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)W_DN, dextents<int32_t, 2>(K_IN, BN), array<int32_t, 2>({1, K_IN})).template slice<FG, BN>(0, 0)),
    int>();
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

for (uint tile_raw = first_raw; tile_raw < r_hi; tile_raw += tile_stride) {
  if constexpr (E_RANGE_T != 0) {
    if (tile_raw > first_raw) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
  const uint4 td = ((const device uint4*)TILES)[tile];
  const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
  const int row_start = int(td.x) + sub_off;
  const uint ex = td.y;
  const int tile_rows = min(BM, int(td.z + td.w) - sub_off);
  if (tile_rows > 0) {
    int sg_tok = -1;
    float sg_wt = 0.0f;
    if constexpr (COMPACT_SMEM != 0) {
      if (lane < 8u) {
        const int h_s = int(lane >> 2);
        const int r_s = int(lane & 3u);
        const int row_s = h_s * OT_ROWS + int(sgid) * 4 + r_s;
        if (row_s < tile_rows) {
          const int orig_pair = int(ORDER[row_start + row_s]);
          sg_tok = TNX_M2_PAIR_TO_ROW(orig_pair);
          sg_wt = float(SCORES[orig_pair]);
        }
      }
    }
    if constexpr (USE_SC_SMEM) {
      if constexpr (KG == 2 && BM <= NT) {
        if (int(tid) < BM * 2) {
          const int g = int(tid) / BM;
          const int xr_raw = int(tid) % BM;
          const int xr = min(xr_raw, tile_rows - 1);
          xs_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_start + xr)];
        }
      } else {
        for (uint i = tid; i < uint(BM * KG); i += NT) {
          const int g = int(i) / BM;
          const int xr_raw = int(i) % BM;
          const int xr = max(0, min(xr_raw, tile_rows - 1));
          xs_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_start + xr)];
        }
      }
    }
    if constexpr (NONOVERLAP_META) {
      if (int(tid) < tile_rows) {
        const int orig_pair = int(ORDER[row_start + int(tid)]);
        tok_t[tid] = TNX_M2_PAIR_TO_ROW(orig_pair);
        wt_t[tid] = float(SCORES[orig_pair]);
      }
      if constexpr (N_REP > 1 && !USE_SC_SMEM) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
        (device int8_t*)ACT_Q + size_t(row_start) * size_t(K_IN),
        dextents<int32_t, 2>(K_IN, tile_rows),
        array<int32_t, 2>({1, K_IN}));

    for (int n_rep = 0; n_rep < N_REP; ++n_rep) {
      const int n0 = (n_blk_base * N_REP + n_rep) * BN;
      if constexpr (!N_ALIGNED) {
        if (n0 >= TNX_M2_OUT_W) break;
      }
      const int n_live = N_ALIGNED ? BN : min(BN, TNX_M2_OUT_W - n0);

      if constexpr (USE_SC_SMEM) {
        if constexpr (N_REP > 1) {
          if (n_rep > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (KG == 2 && N_ALIGNED && BN <= NT) {
          if (int(tid) < BN) {
            const float2 wv = *(const device float2*)(WS_DN + (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0 + int(tid))) * 2u);
            ws_t[tid] = wv.x;
            ws_t[BN + tid] = wv.y;
          }
        } else if constexpr (KG == 4 && N_ALIGNED && BN <= NT) {
          if (int(tid) < BN) {
            const float4 wv = *(const device float4*)(WS_DN + (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0 + int(tid))) * 4u);
            ws_t[tid] = wv.x;
            ws_t[BN + tid] = wv.y;
            ws_t[2 * BN + tid] = wv.z;
            ws_t[3 * BN + tid] = wv.w;
          }
        } else {
          for (uint i = tid; i < uint(BN * KG); i += NT) {
            const int col_local = int(i) / KG;
            const int g_idx = int(i) % KG;
            ws_t[g_idx * BN + col_local] = (N_ALIGNED || col_local < n_live)
                ? WS_DN[(size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0 + col_local)) * size_t(KG) + size_t(g_idx)]
                : 0.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
          (device int8_t*)W_DN + (size_t(ex - e_lo) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0)) * size_t(K_IN),
          dextents<int32_t, 2>(K_IN, N_ALIGNED ? BN : n_live),
          array<int32_t, 2>({1, K_IN}));

  float acc[CAP];

const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(TNX_M2_W_OFF + n0)) * size_t(KG);
if constexpr (KG == 2 && USE_SC_SMEM) {
  if constexpr (KG2_OVERLAP != 0) {
    auto sa0 = tX.template slice<FG, BM>(0, 0);
    auto sb0 = tW.template slice<FG, BN>(0, 0);
    auto sa1 = tX.template slice<FG, BM>(FG, 0);
    auto sb1 = tW.template slice<FG, BN>(FG, 0);
    auto cT1 = cT;
    op_m.run(sa0, sb0, cT);
    op_m.run(sa1, sb1, cT1);
    const threadgroup float* xsg0 = xs_t;
    const threadgroup float* wsg0 = ws_t;
    const threadgroup float* xsg1 = xs_t + BM;
    const threadgroup float* wsg1 = ws_t + BN;
    if (hfull) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
        acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
        acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
      }
    }
  } else {
    auto sa0 = tX.template slice<FG, BM>(0, 0);
    auto sb0 = tW.template slice<FG, BN>(0, 0);
    op_m.run(sa0, sb0, cT);
    const threadgroup float* xsg0 = xs_t;
    const threadgroup float* wsg0 = ws_t;
    if (hfull) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
      }
    }
    auto sa1 = tX.template slice<FG, BM>(FG, 0);
    auto sb1 = tW.template slice<FG, BN>(FG, 0);
    op_m.run(sa1, sb1, cT);
    const threadgroup float* xsg1 = xs_t + BM;
    const threadgroup float* wsg1 = ws_t + BN;
    if (hfull) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        acc[i] = metal::fma(float(cT[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
        acc[i] = metal::fma(float(cT[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
      }
    }
  }
} else {
  for (int g = 0; g < KG; ++g) {
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op_m.run(sa, sb, cT);
    if constexpr (USE_SC_SMEM) {
      const threadgroup float* xsg = xs_t + g * BM;
      const threadgroup float* wsg = ws_t + g * BN;
      if (g == 0) {
        if (hfull) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
            acc[i] = float(cT[i]) * (xsg[r_c] * wsg[n_c]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
            acc[i] = float(cT[i]) * (xsg[r_c] * wsg[n_c]);
          }
        }
      } else {
        if (hfull) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
            acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
            acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
          }
        }
      }
    } else {
      const size_t xs_g_off = size_t(g) * xs_rows + size_t(row_start);
      const size_t ws_g_off = ws_base + size_t(g);
      if (g == 0) {
        if (hfull) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
            const int xr = min(r_c, tile_rows - 1);
            const float xs_r = ACT_S[xs_g_off + size_t(xr)];
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc[i] = float(cT[i]) * (xs_r * ws_r);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
            const int xr = min(r_c, tile_rows - 1);
            const float xs_r = ACT_S[xs_g_off + size_t(xr)];
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc[i] = float(cT[i]) * (xs_r * ws_r);
          }
        }
      } else {
        if (hfull) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
            const int xr = min(r_c, tile_rows - 1);
            const float xs_r = ACT_S[xs_g_off + size_t(xr)];
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc[i] = metal::fma(float(cT[i]), xs_r * ws_r, acc[i]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
            const int xr = min(r_c, tile_rows - 1);
            const float xs_r = ACT_S[xs_g_off + size_t(xr)];
            const float ws_r = (N_ALIGNED || n_c < n_live) ? WS_DN[ws_g_off + size_t(n_c) * size_t(KG)] : 0.0f;
            acc[i] = metal::fma(float(cT[i]), xs_r * ws_r, acc[i]);
          }
        }
      }
    }
  }
}

if (USE_SC_SMEM && (DIRECT_SCATTER == 0 || !NONOVERLAP_META)) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup ot_t* ot = (threadgroup ot_t*)smem;
if constexpr (!NONOVERLAP_META && COMPACT_SMEM == 0) {
  if (int(tid) < tile_rows) {
    const int orig_pair = int(ORDER[row_start + int(tid)]);
    tok_t[tid] = TNX_M2_PAIR_TO_ROW(orig_pair);
    wt_t[tid] = float(SCORES[orig_pair]);
  }
  if constexpr (DIRECT_SCATTER != 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if constexpr (DIRECT_SCATTER != 0) {
  TNX_M2_DIRECT_SCATTER(cT, acc, tile_rows, 0, N_ALIGNED, n_live, tok_t, wt_t);
} else {
#pragma clang loop unroll(full)
for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
  if (OT_ROWS * h < tile_rows) {
    if (h > 0 || (N_REP > 1 && !USE_SC_SMEM && n_rep > 0)) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hfull) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) ot[TNX_M2_OT_IDX(r, n_c)] = ot_t(acc[i]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
        const int r = r_c - OT_ROWS * h;
        if (r >= 0 && r < OT_ROWS) ot[TNX_M2_OT_IDX(r, n_c)] = ot_t(acc[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (NSG >= OT_ROWS) {
      constexpr int SGS_PER_ROW = NSG / OT_ROWS;
      constexpr int COLS_PER_SG = BN / SGS_PER_ROW;
      constexpr int CHUNKS = COLS_PER_SG / 32;
      const int lr = int(sgid) / SGS_PER_ROW;
      const int col_base_sg = (int(sgid) % SGS_PER_ROW) * COLS_PER_SG;
      const int row = OT_ROWS * h + lr;
      if (row < tile_rows) {
        const int tok = tok_t[row];
        if (tok >= 0 && tok < m_rows) {
          const float w_row = wt_t[row];
#if SLOT_SCATTER != 0
          if constexpr (sizeof(SLOT_T) == 2 && N_ALIGNED && COLS_PER_SG == 128) {
            if (!hover) {
              const int col4 = col_base_sg + int(lane) * 4;
              const threadgroup ot_t* src = ot + lr * OTP + col4;
              const vec<SLOT_T, 4> vv = vec<SLOT_T, 4>(
                  SLOT_T(float(src[0]) * w_row), SLOT_T(float(src[1]) * w_row),
                  SLOT_T(float(src[2]) * w_row), SLOT_T(float(src[3]) * w_row));
              *(device uint2*)(&Y[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col4)]) = as_type<uint2>(vv);
            }
          } else if constexpr (sizeof(SLOT_T) == 2 && N_ALIGNED && COLS_PER_SG == 64) {
            if (!hover) {
              const int col2 = col_base_sg + int(lane) * 2;
              const threadgroup ot_t* src = ot + lr * OTP + col2;
              const vec<SLOT_T, 2> vv = vec<SLOT_T, 2>(SLOT_T(float(src[0]) * w_row), SLOT_T(float(src[1]) * w_row));
              *(device uint*)(&Y[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col2)]) = as_type<uint>(vv);
            }
          } else if constexpr (sizeof(SLOT_T) == 4 && N_ALIGNED && COLS_PER_SG == 128) {
            if (!hover) {
              const int col4 = col_base_sg + int(lane) * 4;
              const threadgroup ot_t* src = ot + lr * OTP + col4;
              *(device float4*)(&Y[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col4)]) = float4(
                  float(src[0]) * w_row, float(src[1]) * w_row,
                  float(src[2]) * w_row, float(src[3]) * w_row);
            }
          } else if constexpr (sizeof(SLOT_T) == 4 && N_ALIGNED && COLS_PER_SG == 64) {
            if (!hover) {
              const int col2 = col_base_sg + int(lane) * 2;
              const threadgroup ot_t* src = ot + lr * OTP + col2;
              *(device float2*)(&Y[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col2)]) = float2(
                  float(src[0]) * w_row, float(src[1]) * w_row);
            }
          } else
#endif
          {
            const threadgroup ot_t* ot_row = ot + lr * OTP + col_base_sg + int(lane);
            TNX_M2_Y_PTR_T y_ptr = &TNX_M2_Y_ARR[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col_base_sg) + size_t(lane)];
#pragma clang loop unroll(full)
            for (int chunk = 0; chunk < CHUNKS; ++chunk) {
              const int col_local = col_base_sg + chunk * 32 + int(lane);
              const bool col_live = (N_ALIGNED || col_local < n_live);
              TNX_M2_ATOMIC_SCATTER(
                  col_live ? &y_ptr[chunk * 32] : &TNX_M2_Y_ARR[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0)],
                  col_live ? (float(ot_row[chunk * 32]) * w_row) : 0.0f,
                  hover,
                  col_live);
            }
          }
        }
      }
    } else {
      constexpr int ROWS_PER_SG = OT_ROWS / NSG;
      constexpr int CHUNKS = BN / 32;
      const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
      for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
        const int lr = row_base + r_sub;
        const int row = OT_ROWS * h + lr;
        int tok_bc = 0;
        float wt_bc = 0.0f;
        if constexpr (COMPACT_SMEM != 0) {
          tok_bc = simd_broadcast(sg_tok, ushort(h * 4 + r_sub));
          wt_bc = simd_broadcast(sg_wt, ushort(h * 4 + r_sub));
        }
        if (row < tile_rows) {
          int tok;
          if constexpr (COMPACT_SMEM != 0) {
            tok = tok_bc;
          } else {
            tok = tok_t[row];
          }
          if (tok >= 0 && tok < m_rows) {
            float w_row;
            if constexpr (COMPACT_SMEM != 0) {
              w_row = wt_bc;
            } else {
              w_row = wt_t[row];
            }
#if SLOT_SCATTER != 0
            if constexpr (sizeof(SLOT_T) == 2 && N_ALIGNED && BN == 128) {
              if (!hover) {
                const int col4 = int(lane) * 4;
                const threadgroup ot_t* src = ot + lr * OTP + col4;
                const vec<SLOT_T, 4> vv = vec<SLOT_T, 4>(
                    SLOT_T(float(src[0]) * w_row), SLOT_T(float(src[1]) * w_row),
                    SLOT_T(float(src[2]) * w_row), SLOT_T(float(src[3]) * w_row));
                *(device uint2*)(&Y[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col4)]) = as_type<uint2>(vv);
              }
            } else if constexpr (sizeof(SLOT_T) == 4 && N_ALIGNED && BN == 128) {
              if (!hover) {
                const int col4 = int(lane) * 4;
                const threadgroup ot_t* src = ot + lr * OTP + col4;
                *(device float4*)(&Y[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0 + col4)]) = float4(
                    float(src[0]) * w_row, float(src[1]) * w_row,
                    float(src[2]) * w_row, float(src[3]) * w_row);
              }
            } else
#endif
            {
              const int swz_lane = (COMPACT_SMEM != 0) ? (int(lane) ^ ((lr & 7) << 2)) : int(lane);
              const threadgroup ot_t* ot_row = ot + lr * OTP + swz_lane;
              TNX_M2_Y_PTR_T y_ptr = &TNX_M2_Y_ARR[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0) + size_t(lane)];
#if (DET_I32_MODE == 2 || DET_I32_MODE == 5) && DET5_ROWCHECK != 0
              if constexpr (N_ALIGNED && CHUNKS == 4) {
                const float v0 = float(ot_row[0]) * w_row;
                const float v1 = float(ot_row[32]) * w_row;
                const float v2 = float(ot_row[64]) * w_row;
                const float v3 = float(ot_row[96]) * w_row;
                const float vmax = metal::max(metal::max(metal::abs(v0), metal::abs(v1)), metal::max(metal::abs(v2), metal::abs(v3)));
                const bool any_ovf = (!hover) && !(vmax < 32.0f);
                if (!simd_any(any_ovf)) {
                  if (!hover) {
                    atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), memory_order_relaxed);
                  }
                } else {
                  const float vals[4] = { v0, v1, v2, v3 };
                  for (int chunk = 0; chunk < 4; ++chunk) {
                    TNX_M2_ATOMIC_SCATTER(&y_ptr[chunk * 32], vals[chunk], hover, true);
                  }
                }
              } else
#endif
              {
#pragma clang loop unroll(full)
                for (int chunk = 0; chunk < CHUNKS; ++chunk) {
                  const int col_local = chunk * 32 + int(lane);
                  const bool col_live = (N_ALIGNED || col_local < n_live);
                  TNX_M2_ATOMIC_SCATTER(
                      col_live ? &y_ptr[chunk * 32] : &TNX_M2_Y_ARR[size_t(tok) * size_t(TNX_M2_OUT_W) + size_t(n0)],
                      col_live ? (float(ot_row[chunk * 32]) * w_row) : 0.0f,
                      hover,
                      col_live);
                }
              }
            }
          }
        }
      }
    }
  }
}
}
}
  }
  if constexpr (E_RANGE_T == 0) break;
}
}
#undef TNX_M2_OT_IDX
#undef TNX_M2_Y_ARR
#undef TNX_M2_Y_INT_PTR
#undef TNX_M2_OVF_CNT_ARR
#undef TNX_M2_OVF_IDX_ARR
#undef TNX_M2_OVF_VAL_ARR
#undef TNX_M2_DIRECT_SCATTER
#undef TNX_M2_Y_PTR_T
#undef TNX_M2_ATOMIC_SCATTER
#undef TNX_M2_OUT_W
#undef TNX_M2_W_OFF
#undef TNX_M2_PAIR_TO_ROW
#undef TNX_M2_ROW_LIM

#elif FUSED_MOE_MODE == 3

if constexpr (SWQ_FAST != 0) {
  static_assert(B == 256 && H == 256 && (INTER % 512) == 0 && sizeof(IN_T) == 2 &&
                (SWQ_RPS == 1 || SWQ_RPS == 2 || SWQ_RPS == 4 || SWQ_RPS == 8),
                "SWQ_FAST requires H=256, B=256, INTER % 512 == 0, fp16/bf16, SWQ_RPS in {1,2,4,8}");
  if constexpr (sizeof(IN_T) == 2) {
    constexpr int NSEG = INTER / 256;
    constexpr int SPG_F = NSEG / 2;
    const size_t total_rows = size_t(Y1_shape[0]);
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int row_base = (int(threadgroup_position_in_grid.x) * 4 + int(sgi >> 1)) * SWQ_RPS;
    if (size_t(row_base) >= total_rows) return;

    const int seg_base = int(sgi & 1u);
    #pragma clang loop unroll(full)
    for (int j = 0; j < SPG_F; ++j) {
      const int seg = seg_base + j * 2;
      const int k0 = seg * 256 + int(lane) * 8;
      const uint smask = tnx_sign_mask8(size_t(k0));

      const size_t base_in_row = size_t(row_base) * size_t(2 * INTER);
      uint4 g_cur = *(const device uint4*)(Y1 + base_in_row + size_t(k0));
      uint4 u_cur = *(const device uint4*)(Y1 + base_in_row + size_t(INTER) + size_t(k0));

      for (int r = 0; r < SWQ_RPS; ++r) {
        const int m = row_base + r;
        if (size_t(m) >= total_rows) break;

        const vec<IN_T, 4> g0 = as_type<vec<IN_T, 4>>(g_cur.xy);
        const vec<IN_T, 4> g1 = as_type<vec<IN_T, 4>>(g_cur.zw);
        const vec<IN_T, 4> u0 = as_type<vec<IN_T, 4>>(u_cur.xy);
        const vec<IN_T, 4> u1 = as_type<vec<IN_T, 4>>(u_cur.zw);

        float v[8];
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const float gv0 = float(g0[c]);
          const float sw0 = (gv0 * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-gv0))) * float(u0[c]);
          v[c] = ((smask >> uint(c)) & 1u) != 0u ? -sw0 : sw0;
          const float gv1 = float(g1[c]);
          const float sw1 = (gv1 * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-gv1))) * float(u1[c]);
          v[4 + c] = ((smask >> uint(4 + c)) & 1u) != 0u ? -sw1 : sw1;
        }

        if constexpr (SWQ_RPS > 1) {
          uint4 g_nxt = uint4(0);
          uint4 u_nxt = uint4(0);
          if (r + 1 < SWQ_RPS && size_t(m + 1) < total_rows) {
            const size_t nxt_in_row = size_t(m + 1) * size_t(2 * INTER);
            g_nxt = *(const device uint4*)(Y1 + nxt_in_row + size_t(k0));
            u_nxt = *(const device uint4*)(Y1 + nxt_in_row + size_t(INTER) + size_t(k0));
          }
          TNX_FWHT256_UNSCALED(v, 0, lane);
          g_cur = g_nxt;
          u_cur = u_nxt;
        } else {
          TNX_FWHT256_UNSCALED(v, 0, lane);
        }

        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (int c = 0; c < 8; ++c) amax = metal::max(amax, metal::abs(v[c]));
        amax = simd_max(amax);
        const float sv = max(amax * (1.0f / (127.0f * 16.0f)), FLOOR_S);
        const float inv = metal::fast::divide(1.0f / 16.0f, sv);
        char4 q0, q1;
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          q0[c] = char(clamp(rint(v[c] * inv), -127.0f, 127.0f));
          q1[c] = char(clamp(rint(v[4 + c] * inv), -127.0f, 127.0f));
        }
        const size_t out_row = size_t(m) * size_t(INTER);
        *(device uint2*)(ACT_Q + out_row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) {
          ACT_S[size_t(seg) * total_rows + size_t(m)] = sv;
        }
      }
    }
  }
} else if constexpr (SWQ_4ROW != 0) {
  static_assert(B == 256 && H == 256 && (INTER % 512) == 0, "SWQ_4ROW requires H=256, B=256, INTER % 512 == 0");
  constexpr int NSEG = INTER / 256;
  constexpr int SPG_4 = NSEG / 2;
  const size_t total_rows = size_t(Y1_shape[0]);
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int m = int(threadgroup_position_in_grid.x) * 4 + int(sgi >> 1);
  if (size_t(m) >= total_rows) return;

  const int seg_base = int(sgi & 1u);
  const size_t in_row = size_t(m) * size_t(2 * INTER);
  const size_t out_row = size_t(m) * size_t(INTER);

  #pragma clang loop unroll(full)
  for (int j = 0; j < SPG_4; ++j) {
    const int seg = seg_base + j * 2;
    const int k0 = seg * 256 + int(lane) * 8;
    vec<IN_T, 4> g0, g1, u0, u1;
    if constexpr (sizeof(IN_T) == 2) {
      const uint4 g_u4 = *(const device uint4*)(Y1 + in_row + size_t(k0));
      const uint4 u_u4 = *(const device uint4*)(Y1 + in_row + size_t(INTER) + size_t(k0));
      g0 = as_type<vec<IN_T, 4>>(g_u4.xy);
      g1 = as_type<vec<IN_T, 4>>(g_u4.zw);
      u0 = as_type<vec<IN_T, 4>>(u_u4.xy);
      u1 = as_type<vec<IN_T, 4>>(u_u4.zw);
    } else {
      g0 = *(const device vec<IN_T, 4>*)(Y1 + in_row + size_t(k0));
      g1 = *(const device vec<IN_T, 4>*)(Y1 + in_row + size_t(k0) + 4u);
      u0 = *(const device vec<IN_T, 4>*)(Y1 + in_row + size_t(INTER) + size_t(k0));
      u1 = *(const device vec<IN_T, 4>*)(Y1 + in_row + size_t(INTER) + size_t(k0) + 4u);
    }
    const uint smask = tnx_sign_mask8(size_t(k0));
    float v[8];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float gv0 = float(g0[r]);
      const float sw0 = (gv0 / (1.0f + metal::exp(-gv0))) * float(u0[r]);
      v[r] = ((smask >> uint(r)) & 1u) != 0u ? -sw0 : sw0;
      const float gv1 = float(g1[r]);
      const float sw1 = (gv1 / (1.0f + metal::exp(-gv1))) * float(u1[r]);
      v[4 + r] = ((smask >> uint(4 + r)) & 1u) != 0u ? -sw1 : sw1;
    }
    TNX_FWHT256(v, 0, lane);
    float t = 0.0f;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
    const float a = simd_max(t);
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
    char4 q0, q1;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(ACT_Q + out_row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) {
      ACT_S[size_t(seg) * total_rows + size_t(m)] = sv;
    }
  }
} else {

constexpr int NSG = 8;
constexpr int SG0 = H > 32 ? H : 32;
constexpr int SG = B > SG0 ? B : SG0;
constexpr int RR = SG / 32;
constexpr int NSEG = INTER / SG;
constexpr int SPG = (NSEG + NSG - 1) / NSG;
constexpr int LG = B == 0 ? 32 : (32 * B) / SG;
static_assert(INTER % SG == 0 && (B == 0 || INTER % B == 0) && (H == 0 || INTER % H == 0), "invalid swigluQuantHint8 shapes");

const int m = int(threadgroup_position_in_grid.x);
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t in_row = size_t(m) * size_t(2 * INTER);
const size_t out_row = size_t(m) * size_t(INTER);

float v[SPG * RR];
#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG;
  const bool live = seg < NSEG;
  const int k0 = seg * SG + int(lane) * RR;
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) {
    if (live) {
      const float g_val = float(Y1[in_row + size_t(k0 + r)]);
      const float u_val = float(Y1[in_row + size_t(INTER) + size_t(k0 + r)]);
      const float sw = (g_val / (1.0f + metal::exp(-g_val))) * u_val;
      if (H > 0) {
        float sgn;
        TNX_SPLITMIX_SIGN(k0 + r, sgn);
        v[j * RR + r] = sw * sgn;
      } else {
        v[j * RR + r] = sw;
      }
    } else {
      v[j * RR + r] = 0.0f;
    }
  }
  if (H > 0) {
#pragma clang loop unroll(full)
    for (int bit = 1; bit < (H > 0 ? H : 1); bit <<= 1) {
      if (bit < RR) {
#pragma clang loop unroll(full)
        for (int r = 0; r < RR; ++r) {
          if ((r & bit) == 0) {
            const float p = v[j * RR + r];
            const float q2 = v[j * RR + r + bit];
            v[j * RR + r] = p + q2;
            v[j * RR + r + bit] = p - q2;
          }
        }
      } else {
        const ushort lb = ushort(bit / RR);
#pragma clang loop unroll(full)
        for (int r = 0; r < RR; ++r) {
          const float o = simd_shuffle_xor(v[j * RR + r], lb);
          v[j * RR + r] = (lane & lb) != 0 ? o - v[j * RR + r] : v[j * RR + r] + o;
        }
      }
    }
    const float c = as_type<float>(uint(INVB));
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) v[j * RR + r] *= c;
  }
}

if (B == 0) {
  threadgroup float red[NSG];
  float t = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < SPG * RR; ++i) t = max(t, abs(v[i]));
  t = simd_max(t);
  if (lane == 0u) red[sgi] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float a_row = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) a_row = max(a_row, red[i]);
  const float s_row = max(precise::divide(a_row, 127.0f), FLOOR_S);
  const float inv_row = precise::divide(1.0f, s_row);
#pragma clang loop unroll(full)
  for (int j = 0; j < SPG; ++j) {
    const int seg = int(sgi) + j * NSG;
    if (seg >= NSEG) continue;
    const int k0 = seg * SG + int(lane) * RR;
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      ACT_Q[out_row + size_t(k0 + r)] = char(clamp(rint(v[j * RR + r] * inv_row), -127.0f, 127.0f));
    }
  }
  if (sgi == 0u && lane == 0u) ACT_S[m] = s_row;
} else {
  const size_t total_rows = size_t(Y1_shape[0]);
#pragma clang loop unroll(full)
  for (int j = 0; j < SPG; ++j) {
    const int seg = int(sgi) + j * NSG;
    if (seg >= NSEG) continue;
    const int k0 = seg * SG + int(lane) * RR;
    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) t = max(t, abs(v[j * RR + r]));
    float a = 0.0f;
    if (LG == 32) {
      a = simd_max(t);
    } else {
#pragma clang loop unroll(full)
      for (ushort off = 1; off < LG; off <<= 1) t = max(t, simd_shuffle_xor(t, off));
      a = t;
    }
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
      ACT_Q[out_row + size_t(k0 + r)] = char(clamp(rint(v[j * RR + r] * inv), -127.0f, 127.0f));
    }
    if ((lane % LG) == 0u) {
      const int g = k0 / (B > 0 ? B : 1);
      ACT_S[size_t(g) * total_rows + size_t(m)] = sv;
    }
  }
}
}

#elif FUSED_MOE_MODE == 4

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int g_inter = int(threadgroup_position_in_grid.x);
const int c_base = g_inter * 256;
const uint pair = threadgroup_position_in_grid.y;
#if WITH_SHARED != 0
const bool is_shared = (pair >= uint(TOTAL_PAIRS));
const uint x_row = is_shared ? (pair - uint(TOTAL_PAIRS)) : (pair / uint(TOPK));
#else
const uint x_row = pair / uint(TOPK);
#endif

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;
const int n_pairs256 = K / 512;

const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);
threadgroup float sw_buf[256] __attribute__((aligned(16)));

#define TNX_MODE4_COMPUTE_SW(WG_ROW_EXPR_, WU_ROW_EXPR_, WS_G_EXPR_, WS_U_EXPR_)                     \
  do {                                                                                               \
    for (int c_step = 0; c_step < 32; ++c_step) {                                                    \
      const int col_local = c_step * 8 + int(sgid);                                                  \
      const int n_g = c_base + col_local;                                                            \
      const int n_u = INTER + n_g;                                                                   \
      const device int8_t* wg_row = (WG_ROW_EXPR_);                                                  \
      const device int8_t* wu_row = (WU_ROW_EXPR_);                                                  \
      float acc_g = 0.0f;                                                                            \
      float acc_u = 0.0f;                                                                            \
      for (int step = 0; step < n_pairs256; ++step) {                                                \
        const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;                              \
        const uint g = uint(step) * 2u + half_sg;                                                    \
        const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));                           \
        const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));                      \
        const float4 x2 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 8u));                      \
        const float4 x3 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 12u));                     \
        const uint4 wg4 = *(const device uint4*)(wg_row + k0);                                       \
        const char4 cg0 = as_type<char4>(wg4.x);                                                     \
        const char4 cg1 = as_type<char4>(wg4.y);                                                     \
        const char4 cg2 = as_type<char4>(wg4.z);                                                     \
        const char4 cg3 = as_type<char4>(wg4.w);                                                     \
        const float dg =                                                                             \
            float(cg0.x) * x0.x + float(cg0.y) * x0.y + float(cg0.z) * x0.z + float(cg0.w) * x0.w +  \
            float(cg1.x) * x1.x + float(cg1.y) * x1.y + float(cg1.z) * x1.z + float(cg1.w) * x1.w +  \
            float(cg2.x) * x2.x + float(cg2.y) * x2.y + float(cg2.z) * x2.z + float(cg2.w) * x2.w +  \
            float(cg3.x) * x3.x + float(cg3.y) * x3.y + float(cg3.z) * x3.z + float(cg3.w) * x3.w;   \
        acc_g = metal::fma(dg, (WS_G_EXPR_), acc_g);                                                 \
        const uint4 wu4 = *(const device uint4*)(wu_row + k0);                                       \
        const char4 cu0 = as_type<char4>(wu4.x);                                                     \
        const char4 cu1 = as_type<char4>(wu4.y);                                                     \
        const char4 cu2 = as_type<char4>(wu4.z);                                                     \
        const char4 cu3 = as_type<char4>(wu4.w);                                                     \
        const float du =                                                                             \
            float(cu0.x) * x0.x + float(cu0.y) * x0.y + float(cu0.z) * x0.z + float(cu0.w) * x0.w +  \
            float(cu1.x) * x1.x + float(cu1.y) * x1.y + float(cu1.z) * x1.z + float(cu1.w) * x1.w +  \
            float(cu2.x) * x2.x + float(cu2.y) * x2.y + float(cu2.z) * x2.z + float(cu2.w) * x2.w +  \
            float(cu3.x) * x3.x + float(cu3.y) * x3.y + float(cu3.z) * x3.z + float(cu3.w) * x3.w;   \
        acc_u = metal::fma(du, (WS_U_EXPR_), acc_u);                                                 \
      }                                                                                              \
      if ((nb & 1) != 0) {                                                                           \
        const uint g = uint(n_pairs256 * 2);                                                         \
        const uint k0 = g * 256u + lane * 8u;                                                        \
        const float4 x0 = float4(*(const device vec<XT, 4>*)(x_ptr + k0));                           \
        const float4 x1 = float4(*(const device vec<XT, 4>*)(x_ptr + k0 + 4u));                      \
        const uint2 wg2 = *(const device uint2*)(wg_row + k0);                                       \
        const char4 cg0 = as_type<char4>(wg2.x);                                                     \
        const char4 cg1 = as_type<char4>(wg2.y);                                                     \
        const float dg =                                                                             \
            float(cg0.x) * x0.x + float(cg0.y) * x0.y + float(cg0.z) * x0.z + float(cg0.w) * x0.w +  \
            float(cg1.x) * x1.x + float(cg1.y) * x1.y + float(cg1.z) * x1.z + float(cg1.w) * x1.w;   \
        acc_g = metal::fma(dg, (WS_G_EXPR_), acc_g);                                                 \
        const uint2 wu2 = *(const device uint2*)(wu_row + k0);                                       \
        const char4 cu0 = as_type<char4>(wu2.x);                                                     \
        const char4 cu1 = as_type<char4>(wu2.y);                                                     \
        const float du =                                                                             \
            float(cu0.x) * x0.x + float(cu0.y) * x0.y + float(cu0.z) * x0.z + float(cu0.w) * x0.w +  \
            float(cu1.x) * x1.x + float(cu1.y) * x1.y + float(cu1.z) * x1.z + float(cu1.w) * x1.w;   \
        acc_u = metal::fma(du, (WS_U_EXPR_), acc_u);                                                 \
      }                                                                                              \
      const float g_tot = simd_sum(acc_g);                                                           \
      const float u_tot = simd_sum(acc_u);                                                           \
      if (lane == 0u) {                                                                              \
        sw_buf[col_local] = (g_tot / (1.0f + metal::exp(-g_tot))) * u_tot;                           \
      }                                                                                              \
    }                                                                                                \
  } while (0)

#if WITH_SHARED != 0
if (is_shared) {
  TNX_MODE4_COMPUTE_SW(
      W_SGU + size_t(n_g) * size_t(K),
      W_SGU + size_t(n_u) * size_t(K),
      WS_SGU[size_t(g) * size_t(2 * INTER) + size_t(n_g)],
      WS_SGU[size_t(g) * size_t(2 * INTER) + size_t(n_u)]);
} else {
  const uint ex = uint(INDS[pair]);
  const device int8_t* w_ex = W_GU + size_t(ex) * size_t(2 * INTER) * size_t(K);
  const device float* ws_ex = WS_GU + size_t(ex) * size_t(2 * INTER) * size_t(nb);
  TNX_MODE4_COMPUTE_SW(
      w_ex + size_t(n_g) * size_t(K),
      w_ex + size_t(n_u) * size_t(K),
      ws_ex[size_t(n_g) * size_t(nb) + size_t(g)],
      ws_ex[size_t(n_u) * size_t(nb) + size_t(g)]);
}
#else
{
  const uint ex = uint(INDS[pair]);
  const device int8_t* w_ex = W_GU + size_t(ex) * size_t(2 * INTER) * size_t(K);
  const device float* ws_ex = WS_GU + size_t(ex) * size_t(2 * INTER) * size_t(nb);
  TNX_MODE4_COMPUTE_SW(
      w_ex + size_t(n_g) * size_t(K),
      w_ex + size_t(n_u) * size_t(K),
      ws_ex[size_t(n_g) * size_t(nb) + size_t(g)],
      ws_ex[size_t(n_u) * size_t(nb) + size_t(g)]);
}
#endif
#undef TNX_MODE4_COMPUTE_SW

threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgid == 0u) {
  const int k0 = c_base + int(lane) * 8;
  float v[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    float sgn;
    TNX_SPLITMIX_SIGN(k0 + r, sgn);
    v[r] = sw_buf[int(lane) * 8 + r] * sgn;
  }
  TNX_FWHT256(v, 0, lane);
  const size_t out_off = size_t(pair) * size_t(INTER) + size_t(k0);
  *(device vec<OT, 4>*)(ACT_ROT + out_off) = vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
  *(device vec<OT, 4>*)(ACT_ROT + out_off + 4u) = vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
}

#elif FUSED_MOE_MODE == 5

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= K_OUT) return;

const int tok = int(threadgroup_position_in_grid.y);
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = INTER / 256;
const int n_pairs256 = INTER / 512;

#if WITH_SHARED == 2
float sh_tot = 0.0f;
{
  float sh_acc = 0.0f;
  const device int8_t* ws_dn_row = W_SDN + size_t(n) * size_t(INTER);
  const device AT* sx_ptr = ACT_ROT + size_t(M_TOK * TOPK + tok) * size_t(INTER);
  for (int g = int(half_sg); g < nb; g += 2) {
    const uint k0_s = uint(g) * 256u + sub * 16u;
    const uint4 wqs = *(const device uint4*)(ws_dn_row + k0_s);
    const char4 c0 = as_type<char4>(wqs.x), c1 = as_type<char4>(wqs.y), c2 = as_type<char4>(wqs.z), c3 = as_type<char4>(wqs.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const float4 x0 = float4(*(const device vec<AT, 4>*)(sx_ptr + k0_s));
    const float4 x1 = float4(*(const device vec<AT, 4>*)(sx_ptr + k0_s + 4u));
    const float4 x2 = float4(*(const device vec<AT, 4>*)(sx_ptr + k0_s + 8u));
    const float4 x3 = float4(*(const device vec<AT, 4>*)(sx_ptr + k0_s + 12u));
    const float dot_s = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    sh_acc = metal::fma(dot_s, WS_SDN[size_t(g) * size_t(K_OUT) + size_t(n)], sh_acc);
  }
  sh_tot = simd_sum(sh_acc);
}
#endif

float tok_acc = 0.0f;
for (int t = 0; t < TOPK; ++t) {
  const int pair = tok * TOPK + t;
  const uint ex = uint(INDS[pair]);
  const float w_score = float(SCORES[pair]);
  const device int8_t* w_row = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER);
  const device float* ws_row = WS_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(nb);
  const device AT* x_ptr = ACT_ROT + size_t(pair) * size_t(INTER);

  float expert_acc = 0.0f;
  for (int step = 0; step < n_pairs256; ++step) {
    const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint g = uint(step) * 2u + half_sg;
    const uint4 wq = *(const device uint4*)(w_row + k0);
    const float4 x0 = float4(*(const device vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 4u));
    const float4 x2 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 8u));
    const float4 x3 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 12u));
    const char4 c0 = as_type<char4>(wq.x);
    const char4 c1 = as_type<char4>(wq.y);
    const char4 c2 = as_type<char4>(wq.z);
    const char4 c3 = as_type<char4>(wq.w);
    const float dot_val =
        float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w +
        float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w +
        float(c2.x) * x2.x + float(c2.y) * x2.y + float(c2.z) * x2.z + float(c2.w) * x2.w +
        float(c3.x) * x3.x + float(c3.y) * x3.y + float(c3.z) * x3.z + float(c3.w) * x3.w;
    expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
  }
  if ((nb & 1) != 0) {
    const uint g = uint(n_pairs256 * 2);
    const uint k0 = g * 256u + lane * 8u;
    const uint2 wq = *(const device uint2*)(w_row + k0);
    const float4 x0 = float4(*(const device vec<AT, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<AT, 4>*)(x_ptr + k0 + 4u));
    const char4 c0 = as_type<char4>(wq.x);
    const char4 c1 = as_type<char4>(wq.y);
    const float dot_val =
        float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w +
        float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w;
    expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
  }
  const float expert_total = simd_sum(expert_acc);
  tok_acc = metal::fma(expert_total, w_score, tok_acc);
}

if (lane == 0u) {
#if WITH_SHARED == 2
  const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(metal::fma(sh_tot, sg, tok_acc));
#elif WITH_SHARED != 0
  const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(metal::fma(float(SHARED[size_t(tok) * size_t(K_OUT) + size_t(n)]), sg, tok_acc));
#else
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(tok_acc);
#endif
}

#elif FUSED_MOE_MODE == 6

#ifndef ROT_ONLY
#define ROT_ONLY 0
#endif

// One TG of 32 threads (1 simdgroup) per (row m, 256-col block g) computes [SwiGLU +] splitmix64 + FWHT256.
static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");

const int g = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);
const uint lane = thread_index_in_simdgroup;
const int k0 = g * 256 + int(lane) * 8;

#if ROT_ONLY != 0
const size_t in_off = size_t(m) * size_t(INTER) + size_t(k0);
vec<IN_T, 4> a0, a1;
if constexpr (sizeof(IN_T) == 2) {
  const uint4 av = *(const device uint4*)(Y1 + in_off);
  a0 = as_type<vec<IN_T, 4>>(av.xy);
  a1 = as_type<vec<IN_T, 4>>(av.zw);
} else {
  a0 = *(const device vec<IN_T, 4>*)(Y1 + in_off);
  a1 = *(const device vec<IN_T, 4>*)(Y1 + in_off + 4u);
}

float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  float s0, s1;
  TNX_SPLITMIX_SIGN(k0 + r, s0);
  TNX_SPLITMIX_SIGN(k0 + 4 + r, s1);
  v[r] = float(a0[r]) * s0;
  v[4 + r] = float(a1[r]) * s1;
}
TNX_FWHT256(v, 0, lane);

const size_t out_off = size_t(m) * size_t(INTER) + size_t(k0);
if constexpr (sizeof(OT) == 2) {
  const vec<OT, 4> o0 = vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
  const vec<OT, 4> o1 = vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
  *(device uint4*)(ACT_ROT + out_off) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
} else {
  *(device vec<OT, 4>*)(ACT_ROT + out_off) = vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
  *(device vec<OT, 4>*)(ACT_ROT + out_off + 4u) = vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
}
#else
const size_t in_base = size_t(m) * size_t(2 * INTER);
const vec<IN_T, 4> g0 = *(const device vec<IN_T, 4>*)(Y1 + in_base + size_t(k0));
const vec<IN_T, 4> g1 = *(const device vec<IN_T, 4>*)(Y1 + in_base + size_t(k0) + 4u);
const vec<IN_T, 4> u0 = *(const device vec<IN_T, 4>*)(Y1 + in_base + size_t(INTER) + size_t(k0));
const vec<IN_T, 4> u1 = *(const device vec<IN_T, 4>*)(Y1 + in_base + size_t(INTER) + size_t(k0) + 4u);

float v[8];
for (int r = 0; r < 4; ++r) {
  const float gv0 = float(g0[r]);
  const float gv1 = float(g1[r]);
  const float sw0 = (gv0 / (1.0f + metal::exp(-gv0))) * float(u0[r]);
  const float sw1 = (gv1 / (1.0f + metal::exp(-gv1))) * float(u1[r]);
  float s0, s1;
  TNX_SPLITMIX_SIGN(k0 + r, s0);
  TNX_SPLITMIX_SIGN(k0 + 4 + r, s1);
  v[r] = sw0 * s0;
  v[4 + r] = sw1 * s1;
}
TNX_FWHT256(v, 0, lane);

const size_t out_off = size_t(m) * size_t(INTER) + size_t(k0);
*(device vec<OT, 4>*)(ACT_ROT + out_off) = vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
*(device vec<OT, 4>*)(ACT_ROT + out_off + 4u) = vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
#endif

#elif FUSED_MOE_MODE == 7

#ifndef EMIT_EXPERT_OFF
#define EMIT_EXPERT_OFF 0
#endif

// Single-launch GPU counting sort + BM=64 tile emission for E <= 256 experts (sorted descending by token count unless EMIT_EXPERT_OFF != 0).
// Grid: (512, 1, 1), TG: (512, 1, 1). Emits: TILES [MAX_TILES*4], TCOUNT [1], RMAP [TOTAL_PAIRS], ORDER [TOTAL_PAIRS] (+ EXPERT_TILE_OFF [E+1] if EMIT_EXPERT_OFF != 0).
static_assert(E >= 1 && E <= 256, "E must be 1..256");
static_assert((BM == 32 || BM == 64 || BM == 128) && TOPK >= 1, "invalid routing args");
const int total_pairs = int(INDS_shape[0]);

constexpr int NSG = 16;
threadgroup atomic_uint sg_cnt[NSG * 256];
threadgroup uint warp_e[8];
threadgroup uint warp_t[8];
threadgroup uint sort_cnt[256];
threadgroup uint sort_ex[256];

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

for (int i = int(tid); i < NSG * 256; i += 512) {
  atomic_store_explicit(&sg_cnt[i], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int per_sg = (total_pairs + NSG - 1) / NSG;
const int s_lo = int(sg) * per_sg;
const int s_hi = metal::min(total_pairs, s_lo + per_sg);

for (int i = s_lo + int(lane); i < s_hi; i += 32) {
  const uint ex = uint(INDS[i]);
  if (ex < uint(E)) {
    atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint my_cnt = 0u;
uint my_ex = tid;
if (tid < 256u && int(tid) < E) {
  uint s_tot = 0u;
  for (int k = 0; k < NSG; ++k) {
    s_tot += atomic_load_explicit(&sg_cnt[k * 256 + int(tid)], memory_order_relaxed);
  }
  my_cnt = s_tot;
}
#if EMIT_EXPERT_OFF == 0
TNX_SORT_EXPERTS_DESC(tid, my_cnt, my_ex, sort_cnt, sort_ex);
#else
(void)sort_cnt;
(void)sort_ex;
#endif

uint my_nt = 0u;
uint pe = 0u;
uint pt = 0u;
if (tid < 256u) {
  if (int(tid) < E) {
    my_nt = (my_cnt + uint(BM) - 1u) / uint(BM);
  }
  pe = simd_prefix_exclusive_sum(my_cnt);
  pt = simd_prefix_exclusive_sum(my_nt);
  if (lane == 31u) {
    warp_e[sg] = pe + my_cnt;
    warp_t[sg] = pt + my_nt;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint we = (lane < 8u) ? warp_e[lane] : 0u;
  const uint wt = (lane < 8u) ? warp_t[lane] : 0u;
  const uint pe_w = simd_prefix_exclusive_sum(we);
  const uint pt_w = simd_prefix_exclusive_sum(wt);
  if (lane < 8u) {
    warp_e[lane] = pe_w;
    warp_t[lane] = pt_w;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (int(tid) < E) {
  const uint base_e = pe + warp_e[sg];
  const uint base_t = pt + warp_t[sg];
  uint cur = base_e;
  for (int k = 0; k < NSG; ++k) {
    const uint c = atomic_load_explicit(&sg_cnt[k * 256 + int(my_ex)], memory_order_relaxed);
    atomic_store_explicit(&sg_cnt[k * 256 + int(my_ex)], cur, memory_order_relaxed);
    cur += c;
  }
  for (uint t = 0u; t < my_nt; ++t) {
    const uint row0 = base_e + t * uint(BM);
    const uint rows_t = metal::min(uint(BM), my_cnt - t * uint(BM));
    const uint tile_idx = base_t + t;
    ((device uint4*)TILES)[tile_idx] = uint4(row0, my_ex, rows_t, 0u);
  }
#if EMIT_EXPERT_OFF != 0
  EXPERT_TILE_OFF[tid] = base_t;
  if (int(tid) == E - 1) EXPERT_TILE_OFF[E] = base_t + my_nt;
#endif
  if (int(tid) == E - 1) TCOUNT[0] = base_t + my_nt;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int i = s_lo + int(lane); i < s_hi; i += 32) {
  const uint ex = uint(INDS[i]);
  if (ex < uint(E)) {
    const uint pos = atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, memory_order_relaxed);
    RMAP[pos] = uint(i / TOPK);
    ORDER[pos] = uint(i);
  }
}

#elif FUSED_MOE_MODE == 8

// Stage 1/3 parallel GPU counting histogram across NTG threadgroups (Grid: NTG*512, TG: 512).
// Emits TG_CNT [NTG * E] and per-simdgroup exclusive offsets SG_OFF [NTG * 16 * E].
static_assert(E >= 1 && E <= 256 && NTG >= 1, "invalid hist args");
const int total_pairs = int(INDS_shape[0]);

constexpr int NSG = 16;
threadgroup atomic_uint sg_cnt[NSG * 256];

const uint tid = thread_index_in_threadgroup;
const uint tg = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

for (int i = int(tid); i < NSG * 256; i += 512) {
  atomic_store_explicit(&sg_cnt[i], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int per_tg = (total_pairs + NTG - 1) / NTG;
const int tg_lo = int(tg) * per_tg;
const int tg_hi = metal::min(total_pairs, tg_lo + per_tg);
const int tg_n = metal::max(0, tg_hi - tg_lo);
const int per_sg = (tg_n + NSG - 1) / NSG;
const int s_lo = tg_lo + int(sg) * per_sg;
const int s_hi = metal::min(tg_hi, s_lo + per_sg);

for (int i = s_lo + int(lane); i < s_hi; i += 32) {
  const uint ex = uint(INDS[i]);
  if (ex < uint(E)) {
    atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (int(tid) < E) {
  uint cur = 0u;
  for (int k = 0; k < NSG; ++k) {
    const uint c = atomic_load_explicit(&sg_cnt[k * 256 + int(tid)], memory_order_relaxed);
    SG_OFF[(int(tg) * NSG + k) * E + int(tid)] = cur;
    cur += c;
  }
  TG_CNT[int(tg) * E + int(tid)] = cur;
}

#elif FUSED_MOE_MODE == 9

#ifndef EMIT_EXPERT_OFF
#define EMIT_EXPERT_OFF 0
#endif

// Stage 2/3 expert prefix sum & BM=64 tile emission over NTG histograms (Grid: 512, TG: 512, sorted descending by token count unless EMIT_EXPERT_OFF != 0).
// Consumes TG_CNT [NTG * E]; emits TILES [MAX_TILES * 4], TCOUNT [1], TG_BASE [NTG * E] (+ EXPERT_TILE_OFF [E+1] if EMIT_EXPERT_OFF != 0).
static_assert(E >= 1 && E <= 256 && (BM == 32 || BM == 64 || BM == 128) && NTG >= 1, "invalid scan args");

threadgroup uint warp_e[8];
threadgroup uint warp_t[8];
threadgroup uint sort_cnt[256];
threadgroup uint sort_ex[256];

const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

uint my_cnt = 0u;
uint my_ex = tid;
if (tid < 256u && int(tid) < E) {
  uint s_tot = 0u;
  for (int t = 0; t < NTG; ++t) {
    s_tot += TG_CNT[t * E + int(tid)];
  }
  my_cnt = s_tot;
}
#if EMIT_EXPERT_OFF == 0
TNX_SORT_EXPERTS_DESC(tid, my_cnt, my_ex, sort_cnt, sort_ex);
#else
(void)sort_cnt;
(void)sort_ex;
#endif

uint my_nt = 0u;
uint pe = 0u;
uint pt = 0u;
if (tid < 256u) {
  if (int(tid) < E) {
    my_nt = (my_cnt + uint(BM) - 1u) / uint(BM);
  }
  pe = simd_prefix_exclusive_sum(my_cnt);
  pt = simd_prefix_exclusive_sum(my_nt);
  if (lane == 31u) {
    warp_e[sg] = pe + my_cnt;
    warp_t[sg] = pt + my_nt;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint we = (lane < 8u) ? warp_e[lane] : 0u;
  const uint wt = (lane < 8u) ? warp_t[lane] : 0u;
  const uint pe_w = simd_prefix_exclusive_sum(we);
  const uint pt_w = simd_prefix_exclusive_sum(wt);
  if (lane < 8u) {
    warp_e[lane] = pe_w;
    warp_t[lane] = pt_w;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (int(tid) < E) {
  const uint base_e = pe + warp_e[sg];
  const uint base_t = pt + warp_t[sg];
  uint cur = base_e;
  for (int t = 0; t < NTG; ++t) {
    TG_BASE[t * E + int(my_ex)] = cur;
    cur += TG_CNT[t * E + int(my_ex)];
  }
  for (uint t = 0u; t < my_nt; ++t) {
    const uint row0 = base_e + t * uint(BM);
    const uint rows_t = metal::min(uint(BM), my_cnt - t * uint(BM));
    const uint tile_idx = base_t + t;
    ((device uint4*)TILES)[tile_idx] = uint4(row0, my_ex, rows_t, 0u);
  }
#if EMIT_EXPERT_OFF != 0
  EXPERT_TILE_OFF[tid] = base_t;
  if (int(tid) == E - 1) EXPERT_TILE_OFF[E] = base_t + my_nt;
#endif
  if (int(tid) == E - 1) TCOUNT[0] = base_t + my_nt;
}

#elif FUSED_MOE_MODE == 10

// Stage 3/3 parallel scatter into RMAP & ORDER using TG_BASE + SG_OFF (Grid: NTG*512, TG: 512).
static_assert(E >= 1 && E <= 256 && TOPK >= 1 && NTG >= 1, "invalid scatter args");
const int total_pairs = int(INDS_shape[0]);

constexpr int NSG = 16;
threadgroup atomic_uint sg_cnt[NSG * 256];

const uint tid = thread_index_in_threadgroup;
const uint tg = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

for (int idx = int(tid); idx < NSG * E; idx += 512) {
  const int k = idx / E;
  const int ex = idx - k * E;
  const uint pos0 = TG_BASE[int(tg) * E + ex] + SG_OFF[(int(tg) * NSG + k) * E + ex];
  atomic_store_explicit(&sg_cnt[k * 256 + ex], pos0, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int per_tg = (total_pairs + NTG - 1) / NTG;
const int tg_lo = int(tg) * per_tg;
const int tg_hi = metal::min(total_pairs, tg_lo + per_tg);
const int tg_n = metal::max(0, tg_hi - tg_lo);
const int per_sg = (tg_n + NSG - 1) / NSG;
const int s_lo = tg_lo + int(sg) * per_sg;
const int s_hi = metal::min(tg_hi, s_lo + per_sg);

for (int i = s_lo + int(lane); i < s_hi; i += 32) {
  const uint ex = uint(INDS[i]);
  if (ex < uint(E)) {
    const uint pos = atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, memory_order_relaxed);
    RMAP[pos] = uint(i / TOPK);
    ORDER[pos] = uint(i);
  }
}

#elif FUSED_MOE_MODE == 11

// Expert-grouped routing for small-M (M <= 128, total_pairs <= 1024, E <= 256).
// Grid: (256, 1, 1), TG: (256, 1, 1).
// Emits: ACTIVE_EXP [max_u], EXP_OFF [max_u + 1], NUM_ACTIVE [1], SORTED_PAIR [total_pairs]
//        (, and INV_PAIR [total_pairs] where INV_PAIR[orig_pair] = p_sorted when EMIT_INV != 0).
// Reads total_pairs from INDS_shape[0] so one PSO serves every M = 1..128 without drain recompiles.
// When SORT_DESC != 0, sorts active experts descending by token count (ties broken by ascending expert ID)
// and emits deterministic ascending-pair SORTED_PAIR per expert via SMEM broadcast (zero scatter atomics).
#ifndef SORT_DESC
#define SORT_DESC 0
#endif
#ifndef EMIT_INV
#define EMIT_INV 0
#endif
static_assert(E >= 1 && E <= 256, "invalid small_m group args");

const uint total_pairs = uint(INDS_shape[0]);
const uint max_u = metal::min(uint(E), total_pairs);
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup atomic_uint cnt[256];
threadgroup uint w_act[8];
threadgroup uint w_cnt[8];
#if SORT_DESC != 0
threadgroup uint sort_cnt[256];
threadgroup uint sort_ex[256];
threadgroup uint s_inds[1024];
#endif

atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint p = tid; p < total_pairs; p += 256u) {
  const uint ex = uint(INDS[p]);
#if SORT_DESC != 0
  if (p < 1024u) s_inds[p] = ex;
#endif
  if (ex < uint(E)) {
    atomic_fetch_add_explicit(&cnt[ex], 1u, memory_order_relaxed);
  }
#if SORT_DESC != 0 && EMIT_INV != 0
  else {
    INV_PAIR[p] = 0u;
  }
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint c = (int(tid) < E) ? atomic_load_explicit(&cnt[tid], memory_order_relaxed) : 0u;
uint ex_id = tid;
#if SORT_DESC != 0
TNX_SORT_EXPERTS_DESC(tid, c, ex_id, sort_cnt, sort_ex);
#endif
const uint is_a = (c > 0u) ? 1u : 0u;
const uint pu = simd_prefix_exclusive_sum(is_a);
const uint pp = simd_prefix_exclusive_sum(c);
if (lane == 31u) {
  w_act[sg] = pu + is_a;
  w_cnt[sg] = pp + c;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint wa = (lane < 8u) ? w_act[lane] : 0u;
  const uint wc = (lane < 8u) ? w_cnt[lane] : 0u;
  const uint pa = simd_prefix_exclusive_sum(wa);
  const uint pc = simd_prefix_exclusive_sum(wc);
  if (lane < 8u) {
    w_act[lane] = pa;
    w_cnt[lane] = pc;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint u_idx = pu + w_act[sg];
const uint p_base = pp + w_cnt[sg];
if (is_a != 0u) {
  if (u_idx < max_u) {
    ACTIVE_EXP[u_idx] = ex_id;
    EXP_OFF[u_idx] = p_base;
  }
#if SORT_DESC == 0
  atomic_store_explicit(&cnt[ex_id], p_base, memory_order_relaxed);
#endif
}
if (tid == 255u) {
  const uint tot_u = u_idx + is_a;
  const uint tot_p = p_base + c;
  NUM_ACTIVE[0] = tot_u;
  EXP_OFF[metal::min(tot_u, max_u)] = tot_p;
}
#if SORT_DESC != 0
if (is_a != 0u && total_pairs <= 1024u) {
  uint wp = p_base;
  for (uint p = 0u; p < total_pairs; ++p) {
    if (s_inds[p] == ex_id) {
#if EMIT_INV != 0
      INV_PAIR[p] = wp;
#endif
      SORTED_PAIR[wp++] = p;
    }
  }
}
#else
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint p = tid; p < total_pairs; p += 256u) {
  const uint ex = uint(INDS[p]);
  if (ex < uint(E)) {
    const uint pos = atomic_fetch_add_explicit(&cnt[ex], 1u, memory_order_relaxed);
    SORTED_PAIR[pos] = p;
#if EMIT_INV != 0
    INV_PAIR[p] = pos;
#endif
  }
#if EMIT_INV != 0
  else {
    INV_PAIR[p] = 0u;
  }
#endif
}
#endif

#elif FUSED_MOE_MODE == 12

// Expert-grouped small-M HINT8 GEMV: Grid (((N + 7) / 8) * 256, MAX_U, 1), TG (256, 1, 1).
// Loads W and WS ONCE per up to 4 routed pairs targeting ACTIVE_EXP[u].
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");

const uint u = threadgroup_position_in_grid.y;
if (u >= NUM_ACTIVE[0]) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint ex = ACTIVE_EXP[u];
const uint p_lo = EXP_OFF[u];
const uint p_hi = EXP_OFF[u + 1u];

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;
const int n_pairs = K / 512;

const device int8_t* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K);
const device float* ws_row = WS + (size_t(ex) * size_t(N) + size_t(n)) * size_t(nb);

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

  for (int step = 0; step < n_pairs; ++step) {
    const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint g = uint(step) * 2u + half_sg;
    const float wsv = ws_row[g];
    const uint4 wq = *(const device uint4*)(w_row + k0);
    const char4 c0 = as_type<char4>(wq.x);
    const char4 c1 = as_type<char4>(wq.y);
    const char4 c2 = as_type<char4>(wq.z);
    const char4 c3 = as_type<char4>(wq.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));

    const float dot0 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp0 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 12u)));
    acc0 = metal::fma(dot0, wsv, acc0);
    if (chunk == 4u) {
      const float dot1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
      const float dot2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
      const float dot3 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp3 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 12u)));
      acc1 = metal::fma(dot1, wsv, acc1);
      acc2 = metal::fma(dot2, wsv, acc2);
      acc3 = metal::fma(dot3, wsv, acc3);
    } else {
      if (chunk > 1u) {
        const float dot1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                           metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                           metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                           metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
        acc1 = metal::fma(dot1, wsv, acc1);
      }
      if (chunk > 2u) {
        const float dot2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                           metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                           metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                           metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
        acc2 = metal::fma(dot2, wsv, acc2);
      }
    }
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs * 2);
    const uint k0 = g * 256u + sub * 16u;
    const float wsv = ws_row[g];
    const uint4 wq = *(const device uint4*)(w_row + k0);
    const char4 c0 = as_type<char4>(wq.x);
    const char4 c1 = as_type<char4>(wq.y);
    const char4 c2 = as_type<char4>(wq.z);
    const char4 c3 = as_type<char4>(wq.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const float dot0 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp0 + k0))) +
                       metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 4u))) +
                       metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 8u))) +
                       metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp0 + k0 + 12u)));
    acc0 = metal::fma(dot0, wsv, acc0);
    if (chunk > 1u) {
      const float dot1 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp1 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp1 + k0 + 12u)));
      acc1 = metal::fma(dot1, wsv, acc1);
    }
    if (chunk > 2u) {
      const float dot2 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp2 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp2 + k0 + 12u)));
      acc2 = metal::fma(dot2, wsv, acc2);
    }
    if (chunk > 3u) {
      const float dot3 = metal::dot(w0, float4(*(const device vec<XT, 4>*)(xp3 + k0))) +
                         metal::dot(w1, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 4u))) +
                         metal::dot(w2, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 8u))) +
                         metal::dot(w3, float4(*(const device vec<XT, 4>*)(xp3 + k0 + 12u)));
      acc3 = metal::fma(dot3, wsv, acc3);
    }
  }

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

#elif FUSED_MOE_MODE == 13

// Deterministic topk reduction: Y_PAIRS [M * TOPK, K_OUT] -> OUT [M, K_OUT].
// When USE_INV_PAIR != 0, reads coalesced sorted Y_PAIRS at row INV_PAIR[tok * TOPK + k].
// Default (`SUM_TOPK_VEC8 == 0`): 1 elem/thread, Grid: (((K_OUT + 255) / 256) * 256, M, 1), TG: (256, 1, 1).
// Fast (`SUM_TOPK_VEC8 != 0`, `TNX_SUM_TOPK_V4=1`): 8 elems/thread (`uint4` = 16B for bf16/f16) +
// `simd_broadcast` preloaded `rows[8]` (zero SMEM, zero TG barrier), covering `K_OUT = 2048` in 1 TG/token.
#ifndef USE_INV_PAIR
#define USE_INV_PAIR 0
#endif
#ifndef SUM_TOPK_VEC8
#define SUM_TOPK_VEC8 0
#endif
#if SUM_TOPK_VEC8 != 0
static_assert((K_OUT % 8) == 0, "K_OUT must be divisible by 8");
static_assert(TOPK >= 1 && TOPK <= 8, "SUM_TOPK_VEC8 requires 1 <= TOPK <= 8");
static_assert(sizeof(IN_T) == 2, "SUM_TOPK_VEC8 requires 16-bit IN_T (bf16/f16)");
const uint c8 = thread_position_in_grid.x;
const uint tok = thread_position_in_grid.y;
const uint m_rows = uint(Y_PAIRS_shape[0]) / uint(TOPK);
if (tok >= m_rows) return;

#if USE_INV_PAIR != 0
const uint lane = thread_index_in_simdgroup;
const uint pair_base = tok * uint(TOPK);
const uint r_lane = (lane < uint(TOPK)) ? INV_PAIR[pair_base + lane] : 0u;
uint rows[8];
#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
  rows[k] = simd_broadcast(r_lane, ushort(k));
}
#endif
const size_t col8 = size_t(c8) * 8u;
if (col8 >= size_t(K_OUT)) return;

const bool yp_aligned = (reinterpret_cast<ulong>(Y_PAIRS) & 15ul) == 0ul;
uint4 raw[8];
#if USE_INV_PAIR != 0
#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
  const device IN_T* yp_ptr = Y_PAIRS + size_t(rows[k]) * size_t(K_OUT) + col8;
  if (yp_aligned) {
    raw[k] = *(const device uint4*)(yp_ptr);
  } else {
    const vec<IN_T, 4> y0 = vec<IN_T, 4>(yp_ptr[0], yp_ptr[1], yp_ptr[2], yp_ptr[3]);
    const vec<IN_T, 4> y1 = vec<IN_T, 4>(yp_ptr[4], yp_ptr[5], yp_ptr[6], yp_ptr[7]);
    raw[k] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
  }
}
#else
const size_t base = size_t(tok) * size_t(TOPK) * size_t(K_OUT) + col8;
#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
  const device IN_T* yp_ptr = Y_PAIRS + base + size_t(k) * size_t(K_OUT);
  if (yp_aligned) {
    raw[k] = *(const device uint4*)(yp_ptr);
  } else {
    const vec<IN_T, 4> y0 = vec<IN_T, 4>(yp_ptr[0], yp_ptr[1], yp_ptr[2], yp_ptr[3]);
    const vec<IN_T, 4> y1 = vec<IN_T, 4>(yp_ptr[4], yp_ptr[5], yp_ptr[6], yp_ptr[7]);
    raw[k] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
  }
}
#endif

float4 acc0 = float4(0.0f);
float4 acc1 = float4(0.0f);
{
  #pragma clang fp reassociate(off)
  #pragma clang loop unroll(full)
  for (int k = 0; k < TOPK; ++k) {
    acc0 += float4(as_type<vec<IN_T, 4>>(raw[k].xy));
    acc1 += float4(as_type<vec<IN_T, 4>>(raw[k].zw));
  }
}

const vec<T, 4> o0 = vec<T, 4>(acc0);
const vec<T, 4> o1 = vec<T, 4>(acc1);
device T* out_ptr = OUT + size_t(tok) * size_t(K_OUT) + col8;
if ((reinterpret_cast<ulong>(out_ptr) & 15ul) == 0ul) {
  if constexpr (sizeof(T) == 2) {
    *(device uint4*)(out_ptr) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
  } else {
    *(device vec<T, 4>*)(out_ptr) = o0;
    *(device vec<T, 4>*)(out_ptr + 4u) = o1;
  }
} else {
  out_ptr[0] = o0[0]; out_ptr[1] = o0[1]; out_ptr[2] = o0[2]; out_ptr[3] = o0[3];
  out_ptr[4] = o1[0]; out_ptr[5] = o1[1]; out_ptr[6] = o1[2]; out_ptr[7] = o1[3];
}
#else
const int col = int(thread_position_in_grid.x);
const int tok = int(thread_position_in_grid.y);
const int m_rows = int(Y_PAIRS_shape[0]) / TOPK;
if (col >= K_OUT || tok >= m_rows) return;

float acc = 0.0f;
#if USE_INV_PAIR != 0
const uint pair_base = uint(tok) * uint(TOPK);
{
  #pragma clang fp reassociate(off)
  for (int k = 0; k < TOPK; ++k) {
    const uint row_idx = INV_PAIR[pair_base + uint(k)];
    acc += float(Y_PAIRS[size_t(row_idx) * size_t(K_OUT) + size_t(col)]);
  }
}
#else
const size_t base = size_t(tok) * size_t(TOPK) * size_t(K_OUT) + size_t(col);
{
  #pragma clang fp reassociate(off)
  for (int k = 0; k < TOPK; ++k) {
    acc += float(Y_PAIRS[base + size_t(k) * size_t(K_OUT)]);
  }
}
#endif
OUT[size_t(tok) * size_t(K_OUT) + size_t(col)] = T(acc);
#endif

#elif FUSED_MOE_MODE == 14

// Fused MoE Stage-2 cast + shared sigmoid gate + residual add (vectorized):
// OUT[row, col] = T(float(ROUTED[row, col]) + float(SHARED[row, col]) * sigmoid(float(GATE[row]))).
// Grid: (ceil((K_DIM / VEC_W) / tg_x) * tg_x, M_ROWS, 1), TG: (min(256, K_DIM / VEC_W), 1, 1).
const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(ROUTED_shape[0])) return;

const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
if (c_idx * uint(VEC_W) >= uint(K_DIM)) return;

const size_t base = size_t(row) * size_t(K_DIM) + size_t(c_idx) * size_t(VEC_W);
if constexpr (VEC_W == 8) {
  const vec<RT_T, 4> r0 = *(const device vec<RT_T, 4>*)(ROUTED + base);
  const vec<RT_T, 4> r1 = *(const device vec<RT_T, 4>*)(ROUTED + base + 4u);
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + base);
  const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + base + 4u);
  *(device vec<T, 4>*)(OUT + base) = vec<T, 4>(metal::fma(float4(s0), float4(sg), float4(r0)));
  *(device vec<T, 4>*)(OUT + base + 4u) = vec<T, 4>(metal::fma(float4(s1), float4(sg), float4(r1)));
} else {
  const vec<RT_T, 4> r0 = *(const device vec<RT_T, 4>*)(ROUTED + base);
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + base);
  *(device vec<T, 4>*)(OUT + base) = vec<T, 4>(metal::fma(float4(s0), float4(sg), float4(r0)));
}

#elif FUSED_MOE_MODE == 15

// W8A8 MoE decode B256F GEMV (int8 x int8 -> int32 per 256-block):
// XQ [M, K] int8, XS [M, K/256] f32, W [E, N, K] int8, WS [E, N, K/256] f32, INDS [M*TOPK] -> Y [M*TOPK, N].
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint pair = threadgroup_position_in_grid.y;
const uint ex = uint(INDS[pair]);
const uint x_row = (IS_STAGE1 != 0) ? (pair / uint(K_TOP)) : pair;
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = K / 256;
const int n_pairs = K / 512;

const device int8_t* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K);
const size_t ws_base = (size_t(ex) * size_t(N) + size_t(n)) * size_t(nb);
const device int8_t* x_ptr = XQ + size_t(x_row) * size_t(K);
const size_t xs_base = size_t(x_row) * size_t(nb);

float acc = 0.0f;
for (int step = 0; step < n_pairs; ++step) {
  const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint g = uint(step) * 2u + half_sg;
  const uint4 wq = *(const device uint4*)(w_row + k0);
  const uint4 xq = *(const device uint4*)(x_ptr + k0);
  const char4 wc0 = as_type<char4>(wq.x), wc1 = as_type<char4>(wq.y), wc2 = as_type<char4>(wq.z), wc3 = as_type<char4>(wq.w);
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
    acc = metal::fma(float(d), XS[xs_base + g] * WS[ws_base + g], acc);
  }
}
if ((nb & 1) != 0 && half_sg == 0u) {
  const uint g = uint(n_pairs * 2);
  const uint k0 = g * 256u + sub * 16u;
  const uint4 wq = *(const device uint4*)(w_row + k0);
  const uint4 xq = *(const device uint4*)(x_ptr + k0);
  const char4 wc0 = as_type<char4>(wq.x), wc1 = as_type<char4>(wq.y), wc2 = as_type<char4>(wq.z), wc3 = as_type<char4>(wq.w);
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
    acc = metal::fma(float(d), XS[xs_base + g] * WS[ws_base + g], acc);
  }
}
const float total = acc + simd_shuffle_xor(acc, ushort(16));
if (lane == 0u) {
  Y[size_t(pair) * size_t(N) + size_t(n)] = T(total);
}

#elif FUSED_MOE_MODE == 16

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

// W8A8 MoE decode Stage-2 across topk experts + weighted sum (int8 x int8 -> int32 per 256-block):
// ACT_Q [M*TOPK, INTER] int8, ACT_S [INTER/256, M*TOPK] f32 (from swigluQuantHint8),
// W_DN [E, K_OUT, INTER] int8, WS_DN [E, K_OUT, INTER/256] f32 -> OUT [M, K_OUT].
static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= K_OUT) return;

const int tok = int(threadgroup_position_in_grid.y);
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = INTER / 256;
const int n_pairs256 = INTER / 512;
const int total_pairs = ACT_S_shape[1];

float tok_acc = 0.0f;
for (int t = 0; t < TOPK; ++t) {
  const int pair = tok * TOPK + t;
  const uint ex = uint(INDS[pair]);
  const float w_score = float(SCORES[pair]);
  const device int8_t* w_row = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER);
  const size_t ws_base = (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(nb);
  const device int8_t* x_ptr = ACT_Q + size_t(pair) * size_t(INTER);

  float expert_acc = 0.0f;
  for (int step = 0; step < n_pairs256; ++step) {
    const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
    const uint g = uint(step) * 2u + half_sg;
    const uint4 wq = *(const device uint4*)(w_row + k0);
    const uint4 xq = *(const device uint4*)(x_ptr + k0);
    const char4 wc0 = as_type<char4>(wq.x), wc1 = as_type<char4>(wq.y), wc2 = as_type<char4>(wq.z), wc3 = as_type<char4>(wq.w);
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
      expert_acc = metal::fma(float(d), as_v * WS_DN[ws_base + g], expert_acc);
    }
  }
  if ((nb & 1) != 0 && half_sg == 0u) {
    const uint g = uint(n_pairs256 * 2);
    const uint k0 = g * 256u + sub * 16u;
    const uint4 wq = *(const device uint4*)(w_row + k0);
    const uint4 xq = *(const device uint4*)(x_ptr + k0);
    const char4 wc0 = as_type<char4>(wq.x), wc1 = as_type<char4>(wq.y), wc2 = as_type<char4>(wq.z), wc3 = as_type<char4>(wq.w);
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
      expert_acc = metal::fma(float(d), as_v * WS_DN[ws_base + g], expert_acc);
    }
  }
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

#elif FUSED_MOE_MODE == 17

// Fused MoE prologue (`M = 1..16`):
//   tg_x == 0: RotateBlock(X [M, K] bf16 -> X_ROT [M, K] XT) + shared_expert_gate dot (W_SG [K, 1] bf16 -> SG_LOGIT [M, 1] bf16)
//   tg_x >= 1: Router GEMV (X [M, K] bf16 @ W_R [K, E] bf16 -> R_LOGITS [M, E] bf16, 8 cols per TG).
// Grid: ((1 + E / 8) * 256, M, 1), TG: (256, 1, 1).
static_assert(K >= 256 && (K % 256) == 0 && K <= 4096, "K must be a multiple of 256 up to 4096");
static_assert(E >= 8 && (E % 8) == 0, "E must be a multiple of 8");
constexpr int NSG = 8;
constexpr int NB = K / 256;
constexpr int MAX_C = (NB + NSG - 1) / NSG;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int tg_x = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);

threadgroup bfloat x_tg[K] __attribute__((aligned(16)));
threadgroup float red_r[NSG * 4 * 8];

if (tg_x == 0) {
  const size_t x_row = size_t(m) * size_t(K);
  float sg_acc = 0.0f;
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(X + x_row + k_local);
      const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(X + x_row + k_local + 4u);
      const vec<bfloat, 4> w0 = *(const device vec<bfloat, 4>*)(W_SG + k_local);
      const vec<bfloat, 4> w1 = *(const device vec<bfloat, 4>*)(W_SG + k_local + 4u);
      const uint smask = tnx_sign_mask8(k_local);
      float rot_v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float vx0 = float(x0[r]);
        const float vx1 = float(x1[r]);
        sg_acc = metal::fma(vx0, float(w0[r]), sg_acc);
        sg_acc = metal::fma(vx1, float(w1[r]), sg_acc);
        rot_v[r] = (((smask >> r) & 1u) != 0u) ? -vx0 : vx0;
        rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -vx1 : vx1;
      }
      TNX_FWHT256(rot_v, 0, lane);
      *(device vec<XT, 4>*)(X_ROT + x_row + k_local) = vec<XT, 4>(XT(rot_v[0]), XT(rot_v[1]), XT(rot_v[2]), XT(rot_v[3]));
      *(device vec<XT, 4>*)(X_ROT + x_row + k_local + 4u) = vec<XT, 4>(XT(rot_v[4]), XT(rot_v[5]), XT(rot_v[6]), XT(rot_v[7]));
    }
  }
  const float ss = simd_sum(sg_acc);
  if (lane == 0u) red_r[sgid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_r[g];
    SG_LOGIT[m] = bfloat(tot);
  }
} else {
  const device bfloat* x_row = X + size_t(m) * size_t(K);
  for (int kk = int(tid) * 8; kk < K; kk += 256 * 8) {
    *(threadgroup vec<bfloat, 4>*)(x_tg + kk) = *(const device vec<bfloat, 4>*)(x_row + kk);
    *(threadgroup vec<bfloat, 4>*)(x_tg + kk + 4) = *(const device vec<bfloat, 4>*)(x_row + kk + 4);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int col0 = (tg_x - 1) * 8;
  const uint qtr_sg = lane >> 3;
  const uint col = lane & 7u;
  const uint slot_k = sgid * 4u + qtr_sg;
  constexpr int K_CHUNK = K / (NSG * 4);
  static_assert((K_CHUNK % 4) == 0, "K_CHUNK");
  const int k_start = int(slot_k) * K_CHUNK;
  const int k_end = k_start + K_CHUNK;
  const device bfloat* w_col = W_R + size_t(col0 + int(col));
  float acc = 0.0f;
  for (int k = k_start; k < k_end; k += 4) {
    acc = metal::fma(float(x_tg[k + 0]), float(w_col[size_t(k + 0) * size_t(E)]), acc);
    acc = metal::fma(float(x_tg[k + 1]), float(w_col[size_t(k + 1) * size_t(E)]), acc);
    acc = metal::fma(float(x_tg[k + 2]), float(w_col[size_t(k + 2) * size_t(E)]), acc);
    acc = metal::fma(float(x_tg[k + 3]), float(w_col[size_t(k + 3) * size_t(E)]), acc);
  }
  red_r[int(slot_k) * 8 + int(col)] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u && lane < 8u) {
    float sum = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG * 4; ++g) sum += red_r[g * 8 + int(col)];
    R_LOGITS[size_t(m) * size_t(E) + size_t(col0) + size_t(col)] = bfloat(sum);
  }
}

#elif FUSED_MOE_MODE == 18

// Fused dense Stage-1 HINT8 B256F NAX GEMM + SwiGLU + splitmix64 sign + H=256 FWHT + int8 quant:
//   XQ    [M, K] int8
//   W_GU  [2 * INTER, K] int8
//   XS    [K / 256, M] float
//   WS_GU [K / 256, 2 * INTER] float
// -> ACT_Q [M, INTER] int8, ACT_S [INTER / 256, M] float
// Template ints: K, INTER, BM_T, BN_T, NSG_T, SGB_T.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid dense Stage-1 shapes");
static_assert(BN == 128 || BN == 256, "BN_T must be 128 or 256");

constexpr int SG_B = (KG < SGB_T) ? KG : SGB_T;
constexpr int C_SC = SG_B * (BM + 2 * BN) * 4;
constexpr int OT_ROWS = (NSG < BM) ? NSG : BM;
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int SMEM = C_SC > OT_BYTES ? C_SC : OT_BYTES;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const int M = XQ_shape[0];
const int NB_I = INTER / 256;
const int t_idx = int(threadgroup_position_in_grid.x);
const int tm = t_idx / NB_I;
const int g_inter = t_idx % NB_I;
const int m0 = tm * BM;
const int n_base = g_inter * 256;
const int tile_rows = min(BM, M - m0);
if (m0 >= M || n_base >= INTER || tile_rows <= 0) return;

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
    (device int8_t*)XQ + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, tile_rows),
    array<int32_t, 2>({1, K}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW0(
    (device int8_t*)W_GU + size_t(n_base) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto a0 = tX.template slice<FG, BM>(0, 0);
auto b0 = tW0.template slice<FG, BN>(0, 0);
auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

threadgroup float* sx = (threadgroup float*)smem;
threadgroup float* swg = sx + SG_B * BM;
threadgroup float* swu = swg + SG_B * BN;

if constexpr (BN == 256) {
  float acc_g[CAP];
  float acc_u[CAP];
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) {
    acc_g[i_] = 0.0f;
    acc_u[i_] = 0.0f;
  }
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWu(
      (device int8_t*)W_GU + size_t(INTER + n_base) * size_t(K),
      dextents<int32_t, 2>(K, BN),
      array<int32_t, 2>({1, K}));

  for (int g0 = 0; g0 < KG; g0 += SG_B) {
    if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cnt = min(SG_B, KG - g0);
    for (int idx = int(tid); idx < cnt * BM; idx += NT) {
      const int b = idx / BM;
      const int r = idx % BM;
      sx[b * BM + r] = float(XS[size_t(g0 + b) * size_t(M) + size_t(min(m0 + r, M - 1))]);
    }
    for (int idx = int(tid); idx < cnt * BN; idx += NT) {
      const int b = idx / BN;
      const int col = idx % BN;
      const size_t w_off = size_t(g0 + b) * size_t(2 * INTER) + size_t(n_base + col);
      swg[b * BN + col] = float(WS_GU[w_off]);
      swu[b * BN + col] = float(WS_GU[w_off + size_t(INTER)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < cnt; ++b) {
      const int g = g0 + b;
      auto sA = tX.template slice<FG, BM>(g * FG, 0);
      auto sWg = tW0.template slice<FG, BN>(g * FG, 0);
      op_m.run(sA, sWg, c0);
      const threadgroup float* sxb = sx + b * BM;
      const threadgroup float* swgb = swg + b * BN;
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
          acc_g[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swgb[n_c_], acc_g[i_]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
          acc_g[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swgb[n_c_], acc_g[i_]);
        }
      }
      auto sWu = tWu.template slice<FG, BN>(g * FG, 0);
      op_m.run(sA, sWu, c0);
      const threadgroup float* swub = swu + b * BN;
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
          acc_u[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swub[n_c_], acc_u[i_]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
          acc_u[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swub[n_c_], acc_u[i_]);
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) {
    const float g_val = acc_g[i_];
    acc_g[i_] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_]);
  }
  threadgroup float* ot_ = (threadgroup float*)smem;
  for (int h_ = 0; h_ < BM / OT_ROWS; ++h_) {
    if (OT_ROWS * h_ >= tile_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
        const int r_ = r_c_ - OT_ROWS * h_;
        if (r_ >= 0 && r_ < OT_ROWS) {
          const int c0_ = n_c_;
          ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = acc_g[i_];
        }
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
        const int r_ = r_c_ - OT_ROWS * h_;
        if (r_ >= 0 && r_ < OT_ROWS) {
          const int c0_ = n_c_;
          ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = acc_g[i_];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int lr_ = int(sgid);
    const int row_ = OT_ROWS * h_ + lr_;
    if (row_ < tile_rows) {
      const int k0_ = n_base + int(lane) * 8;
      const uint smask_ = tnx_sign_mask8(size_t(k0_));
      float v_[8];
#pragma clang loop unroll(full)
      for (int r_ = 0; r_ < 8; ++r_) {
        const float raw_ = ot_[lr_ * 256 + r_ * 32 + int(lane)];
        v_[r_] = ((smask_ >> uint(r_)) & 1u) != 0u ? -raw_ : raw_;
      }
      TNX_FWHT256(v_, 0, lane);
      float t_ = 0.0f;
#pragma clang loop unroll(full)
      for (int r_ = 0; r_ < 8; ++r_) t_ = max(t_, abs(v_[r_]));
      const float a_ = simd_max(t_);
      const float sv_ = hover ? TNX_NAN : max(precise::divide(a_, 127.0f), FLOOR_S);
      const float inv_ = precise::divide(1.0f, sv_);
      char4 q0_, q1_;
#pragma clang loop unroll(full)
      for (int r_ = 0; r_ < 4; ++r_) {
        q0_[r_] = char(clamp(rint(v_[r_] * inv_), -127.0f, 127.0f));
        q1_[r_] = char(clamp(rint(v_[4 + r_] * inv_), -127.0f, 127.0f));
      }
      const int out_row_ = m0 + row_;
      *(device uint2*)(ACT_Q + size_t(out_row_) * size_t(INTER) + size_t(k0_)) =
          uint2(as_type<uint>(q0_), as_type<uint>(q1_));
      if (lane == 0u) ACT_S[size_t(g_inter) * size_t(M) + size_t(out_row_)] = sv_;
    }
  }
} else {
  // BN == 128 (two halves)
  float sw0_reg[CAP];
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int col_base = n_base + half_idx * BN;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWg(
        (device int8_t*)W_GU + size_t(col_base) * size_t(K),
        dextents<int32_t, 2>(K, BN),
        array<int32_t, 2>({1, K}));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWu(
        (device int8_t*)W_GU + size_t(INTER + col_base) * size_t(K),
        dextents<int32_t, 2>(K, BN),
        array<int32_t, 2>({1, K}));
    float acc_g[CAP];
    float acc_u[CAP];
#pragma clang loop unroll(full)
    for (short i_ = 0; i_ < CAP; ++i_) {
      acc_g[i_] = 0.0f;
      acc_u[i_] = 0.0f;
    }
    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      if (SG_B < KG || half_idx == 0) {
        for (int idx = int(tid); idx < cnt * BM; idx += NT) {
          const int b = idx / BM;
          const int r = idx % BM;
          sx[b * BM + r] = float(XS[size_t(g0 + b) * size_t(M) + size_t(min(m0 + r, M - 1))]);
        }
      }
      for (int idx = int(tid); idx < cnt * BN; idx += NT) {
        const int b = idx / BN;
        const int col = idx % BN;
        const size_t w_off = size_t(g0 + b) * size_t(2 * INTER) + size_t(col_base + col);
        swg[b * BN + col] = float(WS_GU[w_off]);
        swu[b * BN + col] = float(WS_GU[w_off + size_t(INTER)]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int b = 0; b < cnt; ++b) {
        const int g = g0 + b;
        auto sA = tX.template slice<FG, BM>(g * FG, 0);
        auto sWg = tWg.template slice<FG, BN>(g * FG, 0);
        op_m.run(sA, sWg, c0);
        const threadgroup float* sxb = sx + b * BM;
        const threadgroup float* swgb = swg + b * BN;
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
            acc_g[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swgb[n_c_], acc_g[i_]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
            acc_g[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swgb[n_c_], acc_g[i_]);
          }
        }
        auto sWu = tWu.template slice<FG, BN>(g * FG, 0);
        op_m.run(sA, sWu, c0);
        const threadgroup float* swub = swu + b * BN;
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
            acc_u[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swub[n_c_], acc_u[i_]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
            acc_u[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swub[n_c_], acc_u[i_]);
          }
        }
      }
    }
    if (half_idx == 0) {
#pragma clang loop unroll(full)
      for (short i_ = 0; i_ < CAP; ++i_) {
        const float g_val = acc_g[i_];
        sw0_reg[i_] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      for (short i_ = 0; i_ < CAP; ++i_) {
        const float g_val = acc_g[i_];
        acc_g[i_] = hover ? TNX_NAN : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_]);
      }
      threadgroup float* ot_ = (threadgroup float*)smem;
      for (int h_ = 0; h_ < BM / OT_ROWS; ++h_) {
        if (OT_ROWS * h_ >= tile_rows) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
            const int r_ = r_c_ - OT_ROWS * h_;
            if (r_ >= 0 && r_ < OT_ROWS) {
              const int c0_ = n_c_;
              const int c1_ = 128 + c0_;
              ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = sw0_reg[i_];
              ot_[r_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = acc_g[i_];
            }
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
            const int r_ = r_c_ - OT_ROWS * h_;
            if (r_ >= 0 && r_ < OT_ROWS) {
              const int c0_ = n_c_;
              const int c1_ = 128 + c0_;
              ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = sw0_reg[i_];
              ot_[r_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = acc_g[i_];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int lr_ = int(sgid);
        const int row_ = OT_ROWS * h_ + lr_;
        if (row_ < tile_rows) {
          const int k0_ = n_base + int(lane) * 8;
          const uint smask_ = tnx_sign_mask8(size_t(k0_));
          float v_[8];
#pragma clang loop unroll(full)
          for (int r_ = 0; r_ < 8; ++r_) {
            const float raw_ = ot_[lr_ * 256 + r_ * 32 + int(lane)];
            v_[r_] = ((smask_ >> uint(r_)) & 1u) != 0u ? -raw_ : raw_;
          }
          TNX_FWHT256(v_, 0, lane);
          float t_ = 0.0f;
#pragma clang loop unroll(full)
          for (int r_ = 0; r_ < 8; ++r_) t_ = max(t_, abs(v_[r_]));
          const float a_ = simd_max(t_);
          const float sv_ = hover ? TNX_NAN : max(precise::divide(a_, 127.0f), FLOOR_S);
          const float inv_ = precise::divide(1.0f, sv_);
          char4 q0_, q1_;
#pragma clang loop unroll(full)
          for (int r_ = 0; r_ < 4; ++r_) {
            q0_[r_] = char(clamp(rint(v_[r_] * inv_), -127.0f, 127.0f));
            q1_[r_] = char(clamp(rint(v_[4 + r_] * inv_), -127.0f, 127.0f));
          }
          const int out_row_ = m0 + row_;
          *(device uint2*)(ACT_Q + size_t(out_row_) * size_t(INTER) + size_t(k0_)) =
              uint2(as_type<uint>(q0_), as_type<uint>(q1_));
          if (lane == 0u) ACT_S[size_t(g_inter) * size_t(M) + size_t(out_row_)] = sv_;
        }
      }
    }
  }
}

#elif FUSED_MOE_MODE == 19

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row_base = threadgroup_position_in_grid.x * 8u;
const uint row = row_base + sg;
const uint total_pairs = uint(RMAP_shape[0]);
if (row_base >= total_pairs) return;

threadgroup uint s_src[8];
if (lane == 0u) {
  s_src[sg] = (row < total_pairs) ? uint(RMAP[row]) : 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (row < total_pairs) {
  const uint src_row = s_src[sg];
  const device uint4* src = (const device uint4*)(XQ + size_t(src_row) * size_t(K));
  device uint4* dst = (device uint4*)(XQ_S + size_t(row) * size_t(K));
  const uint k4 = uint(K / 16);
  uint i = lane;
  for (; i + 96u < k4; i += 128u) {
    const uint4 v0 = src[i];
    const uint4 v1 = src[i + 32u];
    const uint4 v2 = src[i + 64u];
    const uint4 v3 = src[i + 96u];
    dst[i] = v0;
    dst[i + 32u] = v1;
    dst[i + 64u] = v2;
    dst[i + 96u] = v3;
  }
  for (; i < k4; i += 32u) {
    dst[i] = src[i];
  }
}
const uint tid = sg * 32u + lane;
for (uint idx = tid; idx < 8u * uint(KG); idx += 256u) {
  const uint r_l = idx & 7u;
  const uint g = idx >> 3u;
  const uint r_g = row_base + r_l;
  if (r_g < total_pairs) {
    XS_S[size_t(g) * size_t(total_pairs) + size_t(r_g)] =
        XS[size_t(g) * size_t(M_ROWS) + size_t(s_src[r_l])];
  }
}

#elif FUSED_MOE_MODE == 20

using namespace mpp::tensor_ops;
constexpr int BM = BM_SUB, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int SG_B = KG < SG_B_MAX ? KG : SG_B_MAX;
constexpr int OT_ROWS = OT_ROWS_T;
constexpr int TILE_PAIR = TILE_PAIR_T;
constexpr int SC_X_MUL = (TILE_PAIR == 2 && BN == 256) ? 2 : 1;
constexpr int GATE_BYTES = (HALF_REG != 0) ? (BM * BN * 2) : 0;
constexpr bool SHARE_SC_AND_GATE = (HALF_REG != 0) && (GATE_BYTES < 32768);
constexpr int SC_BYTES = (HALF_REG != 0)
    ? ((SHARE_SC_AND_GATE ? GATE_BYTES : 0) + SG_B * (BM + BN) * 4)
    : (SG_B * (SC_X_MUL * BM + 2 * BN) * 4);
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int MIN_SCAN_BYTES = (EXPERT_PERSIST != 0) ? ((NT + NSG + 3) * 4) : 0;
constexpr int BODY_BYTES_RAW = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;
constexpr int BODY_BYTES = (HALF_REG != 0 && GATE_BYTES > BODY_BYTES_RAW) ? GATE_BYTES : BODY_BYTES_RAW;
constexpr int SMEM = BODY_BYTES > MIN_SCAN_BYTES ? BODY_BYTES : MIN_SCAN_BYTES;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid Stage-1 pre-gathered shapes");
static_assert(BM == 32 || BM == 64 || BM == 128, "BM_SUB must be 32, 64, or 128");
static_assert(BM_IN == 32 || BM_IN == 64 || BM_IN == 128, "BM_IN must be 32, 64, or 128");
static_assert(BM <= BM_IN && (BM_IN % BM) == 0, "invalid Stage-1 BM_SUB vs BM_IN");
constexpr int SUB_N = BM_IN / BM;
static_assert(BN == 128 || BN == 256, "BN_T must be 128 or 256");
static_assert(NSG == 8 || NSG == 16, "NSG_T must be 8 or 16");
static_assert(OT_ROWS == 8 || OT_ROWS == 16, "OT_ROWS_T must be 8 or 16");
static_assert(TILE_PAIR == 1 || (TILE_PAIR == 2 && BM == 64 && EXPERT_PERSIST == 0), "invalid Stage-1 TILE_PAIR_T");
static_assert(HALF_REG == 0 || (BM <= 64 && TILE_PAIR == 1), "invalid Stage-1 HALF_REG config");
static_assert(SMEM <= ((HALF_REG != 0) ? 32768 : 16384), "Stage-1 SMEM exceeds limit");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint nb_i = uint(INTER / 256);
const uint tile_raw = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint ig = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
if (tc == 0u || ig >= nb_i) return;

uint t_lo = 0u;
uint t_hi = 0u;
if constexpr (EXPERT_PERSIST != 0) {
  TNX_FIND_EXPERT_TILE_RANGE(TILES, tc, tile_raw, tid, sgid, lane, NT, NSG, smem, r_lo, r_hi);
  t_lo = r_lo;
  t_hi = r_hi;
  if (t_lo >= t_hi) return;
} else if constexpr (TILE_PAIR == 2) {
  if (tile_raw >= tc) return;
  t_lo = tile_raw;
  t_hi = tile_raw + 1u;
} else {
  const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
  if (tile >= tc) return;
  t_lo = tile;
  t_hi = tile + 1u;
}

const int n0 = int(ig) * 256;
const size_t total_rows = size_t(XQ_shape[0]);
const size_t xs_rows = size_t(XS_shape[1]);
threadgroup float* sx = (threadgroup float*)smem;
threadgroup float* sw0 = sx + SG_B * (SC_X_MUL * BM);
threadgroup float* sw1 = sw0 + SG_B * BN;

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto c0 = op_m.template get_destination_cooperative_tensor<
    decltype(mat_i8_t((device int8_t*)XQ, dextents<int32_t, 2>(K, BM), array<int32_t, 2>({1, K})).template slice<FG, BM>(0, 0)),
    decltype(mat_i8_t(TNX_S1_W_TYPE_PTR, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K})).template slice<FG, BN>(0, 0)), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

#define TNX_M20_LOAD_WS_1(COL_BASE_, ROW_HALF_OFF_, DST_)                                             \
  if (SG_B == 8 && (KG % 8) == 0 && BN <= NT && cnt == 8) {                                         \
    if (int(tid) < BN) {                                                                              \
      const int col = int(tid);                                                                       \
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col)) * size_t(KG) + size_t(g0); \
      const float4 v0 = *(const device float4*)(WS_GU + ws_off);                                      \
      const float4 v1 = *(const device float4*)(WS_GU + ws_off + 4u);                                 \
      (DST_)[0 * BN + col] = v0.x;                                                                    \
      (DST_)[1 * BN + col] = v0.y;                                                                    \
      (DST_)[2 * BN + col] = v0.z;                                                                    \
      (DST_)[3 * BN + col] = v0.w;                                                                    \
      (DST_)[4 * BN + col] = v1.x;                                                                    \
      (DST_)[5 * BN + col] = v1.y;                                                                    \
      (DST_)[6 * BN + col] = v1.z;                                                                    \
      (DST_)[7 * BN + col] = v1.w;                                                                    \
    }                                                                                                 \
  } else if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && cnt == 4) {                                  \
    if (int(tid) < BN) {                                                                              \
      const int col = int(tid);                                                                       \
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col)) * size_t(KG) + size_t(g0); \
      const float4 v0 = *(const device float4*)(WS_GU + ws_off);                                      \
      (DST_)[0 * BN + col] = v0.x;                                                                    \
      (DST_)[1 * BN + col] = v0.y;                                                                    \
      (DST_)[2 * BN + col] = v0.z;                                                                    \
      (DST_)[3 * BN + col] = v0.w;                                                                    \
    }                                                                                                 \
  } else {                                                                                            \
    for (int i = int(tid); i < cnt * BN; i += NT) {                                                   \
      const int col = i / cnt;                                                                        \
      const int b = i % cnt;                                                                          \
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col)) * size_t(KG) + size_t(g0 + b); \
      (DST_)[b * BN + col] = WS_GU[ws_off];                                                           \
    }                                                                                                 \
  }

#define TNX_M20_LOAD_WS(COL_BASE_)                                                                    \
  if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && cnt == 4) {                                         \
    if (int(tid) < BN) {                                                                              \
      const int col = int(tid);                                                                       \
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col)) * size_t(KG) + size_t(g0); \
      const float4 vg = *(const device float4*)(WS_GU + ws_off);                                      \
      const float4 vu = *(const device float4*)(WS_GU + ws_off + size_t(INTER) * size_t(KG));         \
      sw0[0 * BN + col] = vg.x;                                                                       \
      sw0[1 * BN + col] = vg.y;                                                                       \
      sw0[2 * BN + col] = vg.z;                                                                       \
      sw0[3 * BN + col] = vg.w;                                                                       \
      sw1[0 * BN + col] = vu.x;                                                                       \
      sw1[1 * BN + col] = vu.y;                                                                       \
      sw1[2 * BN + col] = vu.z;                                                                       \
      sw1[3 * BN + col] = vu.w;                                                                       \
    }                                                                                                 \
  } else {                                                                                            \
    for (int i = int(tid); i < cnt * BN; i += NT) {                                                   \
      const int col = i / cnt;                                                                        \
      const int b = i % cnt;                                                                          \
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col)) * size_t(KG) + size_t(g0 + b); \
      sw0[b * BN + col] = WS_GU[ws_off];                                                              \
      sw1[b * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];                                 \
    }                                                                                                 \
  }

#define TNX_M20_FOLD_OP(SA_, SB_, SXB_, SWB_, ACC_)                                                   \
  do {                                                                                                \
    op_m.run((SA_), (SB_), c0);                                                                       \
    if (g == 0) {                                                                                     \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) (ACC_)[i] = float(c0[i]) * ((SXB_)[r_c] * (SWB_)[n_c]); \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) (ACC_)[i] = float(c0[i]) * ((SXB_)[r_c] * (SWB_)[n_c]); \
      }                                                                                               \
    } else {                                                                                          \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) (ACC_)[i] = metal::fma(float(c0[i]), (SXB_)[r_c] * (SWB_)[n_c], (ACC_)[i]); \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) (ACC_)[i] = metal::fma(float(c0[i]), (SXB_)[r_c] * (SWB_)[n_c], (ACC_)[i]); \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M20_EPILOGUE_BN256(ROW_S_, T_ROWS_, ACC_ARR_)                                             \
  do {                                                                                                \
    threadgroup float* s_ot = (threadgroup float*)smem;                                               \
    for (int rb = 0; rb < BM; rb += OT_ROWS) {                                                        \
      if (rb >= (T_ROWS_)) break;                                                                     \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                        \
          const int lr = r_c - rb;                                                                    \
          if (lr >= 0 && lr < OT_ROWS) {                                                              \
            s_ot[lr * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (ACC_ARR_)[i];                         \
          }                                                                                           \
        }                                                                                             \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                   \
          const int lr = r_c - rb;                                                                    \
          if (lr >= 0 && lr < OT_ROWS) {                                                              \
            s_ot[lr * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (ACC_ARR_)[i];                         \
          }                                                                                           \
        }                                                                                             \
      }                                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      constexpr int EP_IT = (OT_ROWS + NSG - 1) / NSG;                                                \
      for (int r_sub = 0; r_sub < EP_IT; ++r_sub) {                                                   \
        const int lr = r_sub * NSG + int(sgid);                                                       \
        if (lr < OT_ROWS) {                                                                           \
          const int row_ = rb + lr;                                                                   \
          if (row_ < (T_ROWS_)) {                                                                     \
            const int r_g = (ROW_S_) + row_;                                                          \
            const int col0 = int(lane) * 8;                                                           \
            const uint smask = tnx_sign_mask8(size_t(n0) + size_t(col0));                             \
            float v[8];                                                                               \
            _Pragma("clang loop unroll(full)")                                                        \
            for (int r = 0; r < 8; ++r) {                                                             \
              const float x = s_ot[lr * 256 + r * 32 + int(lane)];                                    \
              v[r] = ((smask >> uint(r)) & 1u) != 0u ? -x : x;                                        \
            }                                                                                         \
            TNX_FWHT256(v, 0, lane);                                                                 \
            float t = 0.0f;                                                                           \
            _Pragma("clang loop unroll(full)")                                                        \
            for (int r = 0; r < 8; ++r) t = metal::fast::max(t, metal::fast::abs(v[r]));                                        \
            const float a = simd_max(t);                                                              \
            const float sv = hover ? TNX_NAN : metal::fast::max(precise::divide(a, 127.0f), FLOOR_S);              \
            const float inv = precise::divide(1.0f, sv);                                              \
            char4 q0, q1;                                                                             \
            _Pragma("clang loop unroll(full)")                                                        \
            for (int r = 0; r < 4; ++r) {                                                             \
              q0[r] = char(metal::fast::clamp(metal::fast::rint(v[r] * inv), -127.0f, 127.0f));                                 \
              q1[r] = char(metal::fast::clamp(metal::fast::rint(v[4 + r] * inv), -127.0f, 127.0f));                             \
            }                                                                                         \
            *(device uint2*)(ACT_Q + size_t(r_g) * size_t(INTER) + size_t(n0 + col0)) =               \
                uint2(as_type<uint>(q0), as_type<uint>(q1));                                          \
            if (lane == 0u) ACT_S[size_t(ig) * total_rows + size_t(r_g)] = sv;                        \
          }                                                                                           \
        }                                                                                             \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M20_EPILOGUE_BN128(ROW_S_, T_ROWS_, LO_ARR_, HI_ARR_)                                     \
  do {                                                                                                \
    threadgroup float* s_ot = (threadgroup float*)smem;                                               \
    for (int rb = 0; rb < BM; rb += OT_ROWS) {                                                        \
      if (rb >= (T_ROWS_)) break;                                                                     \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                        \
          const int lr = r_c - rb;                                                                    \
          if (lr >= 0 && lr < OT_ROWS) {                                                              \
            const int c1_ = 128 + n_c;                                                                \
            s_ot[lr * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (LO_ARR_)[i];                          \
            s_ot[lr * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = (HI_ARR_)[i];                          \
          }                                                                                           \
        }                                                                                             \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                   \
          const int lr = r_c - rb;                                                                    \
          if (lr >= 0 && lr < OT_ROWS) {                                                              \
            const int c1_ = 128 + n_c;                                                                \
            s_ot[lr * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (LO_ARR_)[i];                          \
            s_ot[lr * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = (HI_ARR_)[i];                          \
          }                                                                                           \
        }                                                                                             \
      }                                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      constexpr int EP_IT = (OT_ROWS + NSG - 1) / NSG;                                                \
      for (int r_sub = 0; r_sub < EP_IT; ++r_sub) {                                                   \
        const int lr = r_sub * NSG + int(sgid);                                                       \
        if (lr < OT_ROWS) {                                                                           \
          const int row_ = rb + lr;                                                                   \
          if (row_ < (T_ROWS_)) {                                                                     \
            const int r_g = (ROW_S_) + row_;                                                          \
            const int col0 = int(lane) * 8;                                                           \
            const uint smask = tnx_sign_mask8(size_t(n0) + size_t(col0));                             \
            float v[8];                                                                               \
            _Pragma("clang loop unroll(full)")                                                        \
            for (int r = 0; r < 8; ++r) {                                                             \
              const float x = s_ot[lr * 256 + r * 32 + int(lane)];                                    \
              v[r] = ((smask >> uint(r)) & 1u) != 0u ? -x : x;                                        \
            }                                                                                         \
            TNX_FWHT256(v, 0, lane);                                                                 \
            float t = 0.0f;                                                                           \
            _Pragma("clang loop unroll(full)")                                                        \
            for (int r = 0; r < 8; ++r) t = metal::fast::max(t, metal::fast::abs(v[r]));                                        \
            const float a = simd_max(t);                                                              \
            const float sv = hover ? TNX_NAN : metal::fast::max(precise::divide(a, 127.0f), FLOOR_S);              \
            const float inv = precise::divide(1.0f, sv);                                              \
            char4 q0, q1;                                                                             \
            _Pragma("clang loop unroll(full)")                                                        \
            for (int r = 0; r < 4; ++r) {                                                             \
              q0[r] = char(metal::fast::clamp(metal::fast::rint(v[r] * inv), -127.0f, 127.0f));                                 \
              q1[r] = char(metal::fast::clamp(metal::fast::rint(v[4 + r] * inv), -127.0f, 127.0f));                             \
            }                                                                                         \
            *(device uint2*)(ACT_Q + size_t(r_g) * size_t(INTER) + size_t(n0 + col0)) =               \
                uint2(as_type<uint>(q0), as_type<uint>(q1));                                          \
            if (lane == 0u) ACT_S[size_t(ig) * total_rows + size_t(r_g)] = sv;                        \
          }                                                                                           \
        }                                                                                             \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

if constexpr (TILE_PAIR == 2) {
  const uint4 td = ((const device uint4*)TILES)[tile_raw];
  const int row_s0 = int(td.x);
  const uint ex = td.y;
  const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
  const int tr0 = int(td.z);
  const int tr1 = int(td.w);
  if constexpr (BN == 256) {
    if (tr0 > 0) {
      const int row_s1 = row_s0 + BM;
      const bool has_t1 = (tr1 > 0);
      mat_i8_t tX0(
          (device int8_t*)XQ + size_t(row_s0) * size_t(K),
          dextents<int32_t, 2>(K, tr0), array<int32_t, 2>({1, K}));
      mat_i8_t tX1(
          (device int8_t*)XQ + size_t(has_t1 ? row_s1 : row_s0) * size_t(K),
          dextents<int32_t, 2>(K, has_t1 ? tr1 : 1), array<int32_t, 2>({1, K}));
      float acc_g0[CAP], acc_u0[CAP], acc_g1[CAP], acc_u1[CAP];
      const size_t wg_off = size_t(n0) * size_t(K);
      const size_t wu_off = size_t(INTER + n0) * size_t(K);
      mat_i8_t tWg0((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      threadgroup float* sx1 = sx + SG_B * BM;

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        for (int i = int(tid); i < cnt * BM; i += NT) {
          const int b = i / BM;
          const int r = i % BM;
          sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_s0 + min(r, tr0 - 1))];
          if (has_t1) sx1[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_s1 + min(r, tr1 - 1))];
        }
        TNX_M20_LOAD_WS(n0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < cnt; ++b) {
          const int g = g0 + b;
          const threadgroup float* sxb0 = sx + b * BM;
          const threadgroup float* sxb1 = sx1 + b * BM;
          const threadgroup float* sw0b = sw0 + b * BN;
          const threadgroup float* sw1b = sw1 + b * BN;
          auto sa0 = tX0.template slice<FG, BM>(g * FG, 0);
          auto sbg = tWg0.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa0, sbg, sxb0, sw0b, acc_g0);
          if (has_t1) {
            auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
            TNX_M20_FOLD_OP(sa1, sbg, sxb1, sw0b, acc_g1);
          }
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa0, sbu, sxb0, sw1b, acc_u0);
          if (has_t1) {
            auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
            TNX_M20_FOLD_OP(sa1, sbu, sxb1, sw1b, acc_u1);
          }
        }
      }
      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const float gv0 = acc_g0[i];
        acc_g0[i] = hover ? TNX_NAN : (metal::fast::divide(gv0, 1.0f + metal::fast::exp(-gv0)) * acc_u0[i]);
        if (has_t1) {
          const float gv1 = acc_g1[i];
          acc_g1[i] = hover ? TNX_NAN : (metal::fast::divide(gv1, 1.0f + metal::fast::exp(-gv1)) * acc_u1[i]);
        }
      }
      TNX_M20_EPILOGUE_BN256(row_s0, tr0, acc_g0);
      if (has_t1) {
        TNX_M20_EPILOGUE_BN256(row_s1, tr1, acc_g1);
      }
    }
  } else {
  const int n_sub = (tr1 > 0) ? 2 : 1;
  for (int p = 0; p < n_sub; ++p) {
    const int row_start = (p == 0) ? row_s0 : (row_s0 + BM);
    const int tile_rows = (p == 0) ? tr0 : tr1;
    if (tile_rows <= 0) continue;
    if (p > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    mat_i8_t tX(
        (device int8_t*)XQ + size_t(row_start) * size_t(K),
        dextents<int32_t, 2>(K, tile_rows), array<int32_t, 2>({1, K}));

    if constexpr (BN == 256) {
      float acc_g[CAP], acc_u[CAP];
      const size_t wg_off = size_t(n0) * size_t(K);
      const size_t wu_off = size_t(INTER + n0) * size_t(K);
      mat_i8_t tWg0((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        for (int i = int(tid); i < cnt * BM; i += NT) {
          const int b = i / BM;
          const int r = i % BM;
          sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
        }
        TNX_M20_LOAD_WS(n0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < cnt; ++b) {
          const int g = g0 + b;
          const threadgroup float* sxb = sx + b * BM;
          const threadgroup float* sw0b = sw0 + b * BN;
          const threadgroup float* sw1b = sw1 + b * BN;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbg = tWg0.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa, sbg, sxb, sw0b, acc_g);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa, sbu, sxb, sw1b, acc_u);
        }
      }
      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const float gv = acc_g[i];
        acc_g[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc_u[i]);
      }
      TNX_M20_EPILOGUE_BN256(row_start, tile_rows, acc_g);
    } else {
      float sw0_reg[CAP];
      #pragma clang loop unroll(full)
      for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int col_base = n0 + half_idx * BN;
        const size_t wg_off = size_t(col_base) * size_t(K);
        const size_t wu_off = size_t(INTER + col_base) * size_t(K);
        mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
        mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
        float acc_g[CAP], acc_u[CAP];

        for (int g0 = 0; g0 < KG; g0 += SG_B) {
          if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          const int cnt = min(SG_B, KG - g0);
          if (SG_B < KG || half_idx == 0) {
            for (int i = int(tid); i < cnt * BM; i += NT) {
              const int b = i / BM;
              const int r = i % BM;
              sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
            }
          }
          TNX_M20_LOAD_WS(col_base);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int b = 0; b < cnt; ++b) {
            const int g = g0 + b;
            const threadgroup float* sxb = sx + b * BM;
            const threadgroup float* sw0b = sw0 + b * BN;
            const threadgroup float* sw1b = sw1 + b * BN;
            auto sa = tX.template slice<FG, BM>(g * FG, 0);
            auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
            TNX_M20_FOLD_OP(sa, sbg, sxb, sw0b, acc_g);
            auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
            TNX_M20_FOLD_OP(sa, sbu, sxb, sw1b, acc_u);
          }
        }

        if (half_idx == 0) {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float gv = acc_g[i];
            sw0_reg[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc_u[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float gv = acc_g[i];
            acc_g[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc_u[i]);
          }
          TNX_M20_EPILOGUE_BN128(row_start, tile_rows, sw0_reg, acc_g);
        }
      }
    }
  }
  }
} else {
for (uint tile_i = t_lo; tile_i < t_hi; ++tile_i) {
  const uint4 td = ((const device uint4*)TILES)[tile_i];
  const uint ex = td.y;
  const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
  const int sub_begin = (EXPERT_PERSIST == 0 && SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
  const int sub_end = (EXPERT_PERSIST == 0 && SUB_N > 1) ? (sub_begin + BM) : ((EXPERT_PERSIST != 0 && BM == 32) ? int(td.z) : 1);
  const int sub_step = (BM == 32) ? 32 : 1;
  for (int sub_off_raw = sub_begin; sub_off_raw < sub_end; sub_off_raw += sub_step) {
    const int sub_off = (SUB_N > 1 || (EXPERT_PERSIST != 0 && BM == 32)) ? sub_off_raw : 0;
    const int row_start = int(td.x) + sub_off;
    const int tile_rows = min(BM, int(td.z) - sub_off);
    if (tile_rows <= 0) continue;
    if (EXPERT_PERSIST != 0 && (tile_i > t_lo || sub_off_raw > sub_begin)) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mat_i8_t tX(
        (device int8_t*)XQ + size_t(row_start) * size_t(K),
        dextents<int32_t, 2>(K, tile_rows), array<int32_t, 2>({1, K}));

if constexpr (HALF_REG != 0) {
  threadgroup bfloat* s_gate = (threadgroup bfloat*)smem;
  threadgroup float* hr_sx = SHARE_SC_AND_GATE ? (threadgroup float*)(smem + GATE_BYTES) : (threadgroup float*)smem;
  threadgroup float* hr_sw = hr_sx + SG_B * BM;
  if constexpr (BN == 256) {
    float acc[CAP];
    const size_t wg_off = size_t(n0) * size_t(K);
    const size_t wu_off = size_t(INTER + n0) * size_t(K);
    mat_i8_t tWg0((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      for (int i = int(tid); i < cnt * BM; i += NT) {
        const int b = i / BM;
        const int r = i % BM;
        hr_sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
      }
      TNX_M20_LOAD_WS_1(n0, 0, hr_sw);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int b = 0; b < cnt; ++b) {
        const int g = g0 + b;
        const threadgroup float* sxb = hr_sx + b * BM;
        const threadgroup float* sw0b = hr_sw + b * BN;
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbg = tWg0.template slice<FG, BN>(g * FG, 0);
        TNX_M20_FOLD_OP(sa, sbg, sxb, sw0b, acc);
      }
    }
    if constexpr (!SHARE_SC_AND_GATE) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (SHARE_SC_AND_GATE) {
      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          for (int i = int(tid); i < cnt * BM; i += NT) {
            const int b = i / BM;
            const int r = i % BM;
            hr_sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
          }
        }
        TNX_M20_LOAD_WS_1(n0, INTER, hr_sw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < cnt; ++b) {
          const int g = g0 + b;
          const threadgroup float* sxb = hr_sx + b * BM;
          const threadgroup float* sw1b = hr_sw + b * BN;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa, sbu, sxb, sw1b, acc);
        }
      }
    } else {
      const size_t wsu_base = (size_t(ex) * size_t(2 * INTER) + size_t(INTER + n0)) * size_t(KG);
      for (int g = 0; g < KG; ++g) {
        const size_t xs_g_off = size_t(g) * xs_rows + size_t(row_start);
        const size_t wsu_g_off = wsu_base + size_t(g);
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa, sbu, c0);
        if (g == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
              const float xs_r = XS[xs_g_off + size_t(min(r_c, tile_rows - 1))];
              const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
              acc[i] = float(c0[i]) * (xs_r * ws_r);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
              const float xs_r = XS[xs_g_off + size_t(min(r_c, tile_rows - 1))];
              const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
              acc[i] = float(c0[i]) * (xs_r * ws_r);
            }
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
              const float xs_r = XS[xs_g_off + size_t(min(r_c, tile_rows - 1))];
              const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
              acc[i] = metal::fma(float(c0[i]), xs_r * ws_r, acc[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
              const float xs_r = XS[xs_g_off + size_t(min(r_c, tile_rows - 1))];
              const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
              acc[i] = metal::fma(float(c0[i]), xs_r * ws_r, acc[i]);
            }
          }
        }
      }
    }

    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
        const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
        acc[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
        const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
        acc[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
      }
    }
    TNX_M20_EPILOGUE_BN256(row_start, tile_rows, acc);
  } else {
    float sw0_reg[CAP];
    float acc[CAP];
    if constexpr (SG_B == KG) {
      for (int i = int(tid); i < KG * BM; i += NT) {
        const int b = i / BM;
        const int r = i % BM;
        hr_sx[b * BM + r] = XS[size_t(b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
      }
    }
    #pragma clang loop unroll(full)
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
      const int col_base = n0 + half_idx * BN;
      const size_t wg_off = size_t(col_base) * size_t(K);
      const size_t wu_off = size_t(INTER + col_base) * size_t(K);
      mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          for (int i = int(tid); i < cnt * BM; i += NT) {
            const int b = i / BM;
            const int r = i % BM;
            hr_sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
          }
        }
        TNX_M20_LOAD_WS_1(col_base, 0, hr_sw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < cnt; ++b) {
          const int g = g0 + b;
          const threadgroup float* sxb = hr_sx + b * BM;
          const threadgroup float* sw0b = hr_sw + b * BN;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa, sbg, sxb, sw0b, acc);
        }
      }
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          for (int i = int(tid); i < cnt * BM; i += NT) {
            const int b = i / BM;
            const int r = i % BM;
            hr_sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
          }
        }
        TNX_M20_LOAD_WS_1(col_base, INTER, hr_sw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < cnt; ++b) {
          const int g = g0 + b;
          const threadgroup float* sxb = hr_sx + b * BM;
          const threadgroup float* sw1b = hr_sw + b * BN;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          TNX_M20_FOLD_OP(sa, sbu, sxb, sw1b, acc);
        }
      }

      if (half_idx == 0) {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
            const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
            sw0_reg[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
            const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
            sw0_reg[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
          }
        }
      } else {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
            const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
            acc[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
            const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
            acc[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
          }
        }
        TNX_M20_EPILOGUE_BN128(row_start, tile_rows, sw0_reg, acc);
      }
    }
  }
} else if constexpr (BN == 256) {
  float acc_g[CAP], acc_u[CAP];
  const size_t wg_off = size_t(n0) * size_t(K);
  const size_t wu_off = size_t(INTER + n0) * size_t(K);
  mat_i8_t tWg0((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
  mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

  for (int g0 = 0; g0 < KG; g0 += SG_B) {
    if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cnt = min(SG_B, KG - g0);
    for (int i = int(tid); i < cnt * BM; i += NT) {
      const int b = i / BM;
      const int r = i % BM;
      sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
    }
    TNX_M20_LOAD_WS(n0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < cnt; ++b) {
      const int g = g0 + b;
      const threadgroup float* sxb = sx + b * BM;
      const threadgroup float* sw0b = sw0 + b * BN;
      const threadgroup float* sw1b = sw1 + b * BN;
      auto sa = tX.template slice<FG, BM>(g * FG, 0);
      auto sbg = tWg0.template slice<FG, BN>(g * FG, 0);
      TNX_M20_FOLD_OP(sa, sbg, sxb, sw0b, acc_g);
      auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
      TNX_M20_FOLD_OP(sa, sbu, sxb, sw1b, acc_u);
    }
  }
  #pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) {
    const float gv = acc_g[i];
    acc_g[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc_u[i]);
  }
  TNX_M20_EPILOGUE_BN256(row_start, tile_rows, acc_g);
} else {
  // BN == 128 (two halves)
  float sw0_reg[CAP];
  #pragma clang loop unroll(full)
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int col_base = n0 + half_idx * BN;
    const size_t wg_off = size_t(col_base) * size_t(K);
    const size_t wu_off = size_t(INTER + col_base) * size_t(K);
    mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    float acc_g[CAP], acc_u[CAP];

    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      if (SG_B < KG || half_idx == 0) {
        for (int i = int(tid); i < cnt * BM; i += NT) {
          const int b = i / BM;
          const int r = i % BM;
          sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
        }
      }
      TNX_M20_LOAD_WS(col_base);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int b = 0; b < cnt; ++b) {
        const int g = g0 + b;
        const threadgroup float* sxb = sx + b * BM;
        const threadgroup float* sw0b = sw0 + b * BN;
        const threadgroup float* sw1b = sw1 + b * BN;
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
        TNX_M20_FOLD_OP(sa, sbg, sxb, sw0b, acc_g);
        auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
        TNX_M20_FOLD_OP(sa, sbu, sxb, sw1b, acc_u);
      }
    }

    if (half_idx == 0) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const float gv = acc_g[i];
        sw0_reg[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc_u[i]);
      }
    } else {
      #pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) {
        const float gv = acc_g[i];
        acc_g[i] = hover ? TNX_NAN : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc_u[i]);
      }
      TNX_M20_EPILOGUE_BN128(row_start, tile_rows, sw0_reg, acc_g);
    }
  }
}
  }
}
}
#undef TNX_M20_LOAD_WS_1
#undef TNX_M20_LOAD_WS
#undef TNX_M20_FOLD_OP
#undef TNX_M20_EPILOGUE_BN256
#undef TNX_M20_EPILOGUE_BN128

#elif FUSED_MOE_MODE == 21

using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K_IN / FG, CAP = (BM * BN) / NT;
constexpr int SG_B = KG < 8 ? KG : 8;
constexpr int N_BLK = (N_OUT + BN - 1) / BN;
constexpr int SMEM = SG_B * (BM + BN) * 4;
static_assert(K_IN >= FG && K_IN % FG == 0, "invalid Stage-2 sorted K_IN");
static_assert(BM == 32 || BM == 64 || BM == 128, "invalid Stage-2 sorted BM_T");
static_assert(SMEM <= 16384, "Stage-2 sorted SMEM exceeds 16 KB");

threadgroup float sx[SG_B][BM];
threadgroup float sw[SG_B][BN];
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint nblk = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if (tile >= tc || nblk >= uint(N_BLK)) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
if (tile_rows <= 0) return;

const int n0 = int(nblk) * BN;
const int n_live = min(BN, N_OUT - n0);
const size_t xs_rows = size_t(ACT_S_shape[1]);

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
    (device int8_t*)ACT_Q + size_t(row_start) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, tile_rows), array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
    (device int8_t*)W_DN + (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, n_live), array<int32_t, 2>({1, K_IN}));
constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto c0 = op_m.template get_destination_cooperative_tensor<
    decltype(tX.template slice<FG, BM>(0, 0)),
    decltype(tW.template slice<FG, BN>(0, 0)), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;

for (int g0 = 0; g0 < KG; g0 += SG_B) {
  if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = min(SG_B, KG - g0);
  for (int i = int(tid); i < cnt * BM; i += NT) {
    const int b = i / BM;
    const int r = i % BM;
    sx[b][r] = ACT_S[size_t(g0 + b) * xs_rows + size_t(row_start + min(r, tile_rows - 1))];
  }
  for (int i = int(tid); i < cnt * BN; i += NT) {
    const int col = i / cnt;
    const int b = i % cnt;
    sw[b][col] = (col < n_live)
        ? WS_DN[(size_t(ex) * size_t(N_OUT) + size_t(n0 + col)) * size_t(KG) + size_t(g0 + b)]
        : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int b = 0; b < cnt; ++b) {
    const int g = g0 + b;
    const threadgroup float* sxb = sx[b];
    const threadgroup float* swb = sw[b];
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op_m.run(sa, sb, c0);
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
        acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
        acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
      }
    }
  }
}

auto dT = op_m.template get_destination_cooperative_tensor<
    decltype(tX.template slice<FG, BM>(0, 0)),
    decltype(tW.template slice<FG, BN>(0, 0)), OUT_T>();
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, i) dT[i] = hover ? OUT_T(TNX_NAN) : OUT_T(acc[i]);
if (tile_rows == BM && n_live == BN) {
  tensor<device OUT_T, dextents<int32_t, 2>, tensor_inline> tY(
      (device OUT_T*)Y_SORTED + size_t(row_start) * N_OUT + n0,
      dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N_OUT}));
  dT.store(tY);
} else {
  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
    if (r_c < tile_rows && n_c < n_live) ((device OUT_T*)Y_SORTED)[size_t(row_start + r_c) * N_OUT + n0 + n_c] = dT[i];
  }
}

#elif FUSED_MOE_MODE == 22

const uint pos = thread_position_in_grid.x;
if (pos >= uint(ORDER_shape[0])) return;
INV_ORD[uint(ORDER[pos])] = pos;

#elif FUSED_MOE_MODE == 23

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

const uint tid = thread_index_in_threadgroup;
const uint tok = threadgroup_position_in_grid.y;
const uint col_blk = threadgroup_position_in_grid.x;
const uint c0 = (col_blk * uint(TG_T) + tid) * uint(VEC_W);

constexpr int CACHE_K = (TOPK <= 16) ? TOPK : 1;
threadgroup uint s_p[CACHE_K];
threadgroup float s_w[CACHE_K];
const size_t base = size_t(tok) * size_t(TOPK);
constexpr bool USE_SMEM_PW = (TOPK <= 16 && TG_T >= TOPK);
if constexpr (USE_SMEM_PW) {
  if (tid < uint(TOPK)) {
    s_p[tid] = uint(INV_ORD[base + tid]);
    s_w[tid] = float(SCORES[base + tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[tok])))) : 0.0f;
const float sg_val = simd_broadcast(sg_lane0, 0);
#endif
if (c0 >= uint(K_OUT)) return;

#define TNX_M23_P(t_) (USE_SMEM_PW ? s_p[(t_)] : uint(INV_ORD[base + size_t(t_)]))
#define TNX_M23_W(t_) (USE_SMEM_PW ? s_w[(t_)] : float(SCORES[base + size_t(t_)]))
const size_t kc = size_t(c0);

if constexpr (VEC_W == 16) {
  float4 a0_lo = float4(0.0f), a0_hi = float4(0.0f);
  float4 a1_lo = float4(0.0f), a1_hi = float4(0.0f);
  if constexpr (TOPK == 8) {
    #pragma clang loop unroll(full)
    for (int t = 0; t < 8; ++t) {
      const size_t off = size_t(TNX_M23_P(t)) * size_t(K_OUT) + kc;
      const vec<OUT_T, 8> x0 = *(const device vec<OUT_T, 8>*)(Y_SORTED + off);
      const vec<OUT_T, 8> x1 = *(const device vec<OUT_T, 8>*)(Y_SORTED + off + 8u);
      const float w = TNX_M23_W(t);
      a0_lo = metal::fma(float4(x0.lo), float4(w), a0_lo);
      a0_hi = metal::fma(float4(x0.hi), float4(w), a0_hi);
      a1_lo = metal::fma(float4(x1.lo), float4(w), a1_lo);
      a1_hi = metal::fma(float4(x1.hi), float4(w), a1_hi);
    }
  } else {
    for (int t = 0; t < TOPK; ++t) {
      const size_t off = size_t(TNX_M23_P(t)) * size_t(K_OUT) + kc;
      const vec<OUT_T, 8> x0 = *(const device vec<OUT_T, 8>*)(Y_SORTED + off);
      const vec<OUT_T, 8> x1 = *(const device vec<OUT_T, 8>*)(Y_SORTED + off + 8u);
      const float w = TNX_M23_W(t);
      a0_lo = metal::fma(float4(x0.lo), float4(w), a0_lo);
      a0_hi = metal::fma(float4(x0.hi), float4(w), a0_hi);
      a1_lo = metal::fma(float4(x1.lo), float4(w), a1_lo);
      a1_hi = metal::fma(float4(x1.hi), float4(w), a1_hi);
    }
  }
#if WITH_SHARED != 0
  const size_t sh_off = size_t(tok) * size_t(K_OUT) + kc;
  const vec<SH_T, 8> sh0 = *(const device vec<SH_T, 8>*)(SHARED + sh_off);
  const vec<SH_T, 8> sh1 = *(const device vec<SH_T, 8>*)(SHARED + sh_off + 8u);
  a0_lo = metal::fma(float4(sh0.lo), float4(sg_val), a0_lo);
  a0_hi = metal::fma(float4(sh0.hi), float4(sg_val), a0_hi);
  a1_lo = metal::fma(float4(sh1.lo), float4(sg_val), a1_lo);
  a1_hi = metal::fma(float4(sh1.hi), float4(sg_val), a1_hi);
#endif
  vec<OUT_T, 8> o0, o1;
  o0.lo = vec<OUT_T, 4>(a0_lo); o0.hi = vec<OUT_T, 4>(a0_hi);
  o1.lo = vec<OUT_T, 4>(a1_lo); o1.hi = vec<OUT_T, 4>(a1_hi);
  const size_t yoff = size_t(tok) * size_t(K_OUT) + kc;
  *(device vec<OUT_T, 8>*)(Y + yoff) = o0;
  *(device vec<OUT_T, 8>*)(Y + yoff + 8u) = o1;
} else if constexpr (VEC_W == 8) {
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  if constexpr (TOPK == 8) {
    const uint p0 = TNX_M23_P(0), p1 = TNX_M23_P(1);
    const uint p2 = TNX_M23_P(2), p3 = TNX_M23_P(3);
    const uint p4 = TNX_M23_P(4), p5 = TNX_M23_P(5);
    const uint p6 = TNX_M23_P(6), p7 = TNX_M23_P(7);
    const float w0 = TNX_M23_W(0), w1 = TNX_M23_W(1);
    const float w2 = TNX_M23_W(2), w3 = TNX_M23_W(3);
    const float w4 = TNX_M23_W(4), w5 = TNX_M23_W(5);
    const float w6 = TNX_M23_W(6), w7 = TNX_M23_W(7);
    const vec<OUT_T, 8> a0 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p0) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a1 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p1) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a2 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p2) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a3 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p3) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a4 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p4) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a5 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p5) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a6 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p6) * size_t(K_OUT) + kc);
    const vec<OUT_T, 8> a7 = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(p7) * size_t(K_OUT) + kc);
    acc0 = metal::fma(float4(a0.lo), float4(w0), acc0); acc1 = metal::fma(float4(a0.hi), float4(w0), acc1);
    acc0 = metal::fma(float4(a1.lo), float4(w1), acc0); acc1 = metal::fma(float4(a1.hi), float4(w1), acc1);
    acc0 = metal::fma(float4(a2.lo), float4(w2), acc0); acc1 = metal::fma(float4(a2.hi), float4(w2), acc1);
    acc0 = metal::fma(float4(a3.lo), float4(w3), acc0); acc1 = metal::fma(float4(a3.hi), float4(w3), acc1);
    acc0 = metal::fma(float4(a4.lo), float4(w4), acc0); acc1 = metal::fma(float4(a4.hi), float4(w4), acc1);
    acc0 = metal::fma(float4(a5.lo), float4(w5), acc0); acc1 = metal::fma(float4(a5.hi), float4(w5), acc1);
    acc0 = metal::fma(float4(a6.lo), float4(w6), acc0); acc1 = metal::fma(float4(a6.hi), float4(w6), acc1);
    acc0 = metal::fma(float4(a7.lo), float4(w7), acc0); acc1 = metal::fma(float4(a7.hi), float4(w7), acc1);
  } else {
    for (int t = 0; t < TOPK; ++t) {
      const vec<OUT_T, 8> a = *(const device vec<OUT_T, 8>*)(Y_SORTED + size_t(TNX_M23_P(t)) * size_t(K_OUT) + kc);
      const float w = TNX_M23_W(t);
      acc0 = metal::fma(float4(a.lo), float4(w), acc0);
      acc1 = metal::fma(float4(a.hi), float4(w), acc1);
    }
  }
#if WITH_SHARED != 0
  const vec<SH_T, 8> sh = *(const device vec<SH_T, 8>*)(SHARED + size_t(tok) * size_t(K_OUT) + kc);
  acc0 = metal::fma(float4(sh.lo), float4(sg_val), acc0);
  acc1 = metal::fma(float4(sh.hi), float4(sg_val), acc1);
#endif
  vec<OUT_T, 8> out8;
  out8.lo = vec<OUT_T, 4>(acc0);
  out8.hi = vec<OUT_T, 4>(acc1);
  *(device vec<OUT_T, 8>*)(Y + size_t(tok) * size_t(K_OUT) + kc) = out8;
} else {
  float4 acc = float4(0.0f);
  if constexpr (TOPK == 8) {
    const uint p0 = TNX_M23_P(0), p1 = TNX_M23_P(1);
    const uint p2 = TNX_M23_P(2), p3 = TNX_M23_P(3);
    const uint p4 = TNX_M23_P(4), p5 = TNX_M23_P(5);
    const uint p6 = TNX_M23_P(6), p7 = TNX_M23_P(7);
    const float w0 = TNX_M23_W(0), w1 = TNX_M23_W(1);
    const float w2 = TNX_M23_W(2), w3 = TNX_M23_W(3);
    const float w4 = TNX_M23_W(4), w5 = TNX_M23_W(5);
    const float w6 = TNX_M23_W(6), w7 = TNX_M23_W(7);
    const vec<OUT_T, 4> a0 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p0) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a1 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p1) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a2 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p2) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a3 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p3) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a4 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p4) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a5 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p5) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a6 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p6) * size_t(K_OUT) + kc);
    const vec<OUT_T, 4> a7 = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(p7) * size_t(K_OUT) + kc);
    acc = metal::fma(float4(a0), float4(w0), acc);
    acc = metal::fma(float4(a1), float4(w1), acc);
    acc = metal::fma(float4(a2), float4(w2), acc);
    acc = metal::fma(float4(a3), float4(w3), acc);
    acc = metal::fma(float4(a4), float4(w4), acc);
    acc = metal::fma(float4(a5), float4(w5), acc);
    acc = metal::fma(float4(a6), float4(w6), acc);
    acc = metal::fma(float4(a7), float4(w7), acc);
  } else {
    for (int t = 0; t < TOPK; ++t) {
      const vec<OUT_T, 4> a = *(const device vec<OUT_T, 4>*)(Y_SORTED + size_t(TNX_M23_P(t)) * size_t(K_OUT) + kc);
      acc = metal::fma(float4(a), float4(TNX_M23_W(t)), acc);
    }
  }
#if WITH_SHARED != 0
  const vec<SH_T, 4> sh = *(const device vec<SH_T, 4>*)(SHARED + size_t(tok) * size_t(K_OUT) + kc);
  acc = metal::fma(float4(sh), float4(sg_val), acc);
#endif
  *(device vec<OUT_T, 4>*)(Y + size_t(tok) * size_t(K_OUT) + kc) = vec<OUT_T, 4>(acc);
}
#undef TNX_M23_P
#undef TNX_M23_W

#elif FUSED_MOE_MODE == 24

#ifndef WITH_SHARED
#define WITH_SHARED 1
#endif

// High-occupancy Stage-1 HINT8 gather-GEMV (with optional inline dense shared gate+up):
//   X_ROT  [M, K] XT
//   W_GU   [E, N_OUT, K] int8
//   WS_GU  [E, N_OUT, K / 256] float
//   INDS   [M * TOPK] IND_T
//   W_SGU  [N_OUT, K] int8         (when WITH_SHARED != 0)
//   WS_SGU [K / 256, N_OUT] float  (when WITH_SHARED != 0)
// -> Y1    [M * (TOPK + (WITH_SHARED != 0 ? 1 : 0)), N_OUT] OT (N_OUT = 2 * INTER)
//
// Template ints: K, N_OUT, TOPK, TOTAL_PAIRS, NSG (4 or 8), ROWS_SG (1 or 2).
// Grid: (ceil(N_OUT / (NSG * ROWS_SG)) * (NSG * 32), M * (TOPK + (WITH_SHARED != 0 ? 1 : 0)), 1)
// TG:   (NSG * 32, 1, 1), 0 B SMEM.

static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");
static_assert(ROWS_SG == 1 || ROWS_SG == 2, "ROWS_SG must be 1 or 2");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint pair = threadgroup_position_in_grid.y;
#if WITH_SHARED != 0
const bool is_shared = (pair >= uint(TOTAL_PAIRS));
const uint x_row = is_shared ? (pair - uint(TOTAL_PAIRS)) : (pair / uint(TOPK));
#else
const uint x_row = pair / uint(TOPK);
#endif
const int nb = K / 256;
const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);

if constexpr (ROWS_SG == 2) {
  const uint row_in_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n = int(threadgroup_position_in_grid.x) * (NSG * 2) + int(sgid) * 2 + int(row_in_sg);
  const bool live_n = n < N_OUT;
  const int n_safe = min(n, N_OUT - 1);

#define TNX_MODE24_LOOP_R2(W_BASE_, WS_LOAD_0_, WS_LOAD_NXT_)                                        \
  do {                                                                                                \
    const device int8_t* w_row_ = (W_BASE_);                                                          \
    uint4 w4_cur_ = *(const device uint4*)(w_row_ + sub * 16u);                                       \
    float ws_cur_ = (WS_LOAD_0_);                                                                     \
    for (int g = 0; g < nb; ++g) {                                                                    \
      uint4 w4_nxt_ = uint4(0);                                                                       \
      float ws_nxt_ = 0.0f;                                                                           \
      if (g + 1 < nb) {                                                                               \
        w4_nxt_ = *(const device uint4*)(w_row_ + uint(g + 1) * 256u + sub * 16u);                    \
        ws_nxt_ = (WS_LOAD_NXT_);                                                                     \
      }                                                                                               \
      const uint k0_ = uint(g) * 256u + sub * 16u;                                                    \
      const char4 c0_ = as_type<char4>(w4_cur_.x);                                                    \
      const char4 c1_ = as_type<char4>(w4_cur_.y);                                                    \
      const char4 c2_ = as_type<char4>(w4_cur_.z);                                                    \
      const char4 c3_ = as_type<char4>(w4_cur_.w);                                                    \
      const float4 w0_ = float4(float(c0_.x), float(c0_.y), float(c0_.z), float(c0_.w));              \
      const float4 w1_ = float4(float(c1_.x), float(c1_.y), float(c1_.z), float(c1_.w));              \
      const float4 w2_ = float4(float(c2_.x), float(c2_.y), float(c2_.z), float(c2_.w));              \
      const float4 w3_ = float4(float(c3_.x), float(c3_.y), float(c3_.z), float(c3_.w));              \
      const device vec<XT, 4>* xp_ = (const device vec<XT, 4>*)(x_ptr + k0_);                         \
      const float dot_val_ = metal::dot(w0_, float4(xp_[0])) + metal::dot(w1_, float4(xp_[1])) +      \
                             metal::dot(w2_, float4(xp_[2])) + metal::dot(w3_, float4(xp_[3]));       \
      acc = metal::fma(dot_val_, ws_cur_, acc);                                                       \
      w4_cur_ = w4_nxt_;                                                                              \
      ws_cur_ = ws_nxt_;                                                                              \
    }                                                                                                 \
  } while (0)

  float acc = 0.0f;
#if WITH_SHARED != 0
  if (is_shared) {
    TNX_MODE24_LOOP_R2(
        W_SGU + size_t(n_safe) * size_t(K),
        WS_SGU[size_t(n_safe)],
        WS_SGU[size_t(g + 1) * size_t(N_OUT) + size_t(n_safe)]);
  } else
#endif
  {
    const uint ex = uint(INDS[pair]);
    const device float* ws_row = WS_GU + (size_t(ex) * size_t(N_OUT) + size_t(n_safe)) * size_t(nb);
    TNX_MODE24_LOOP_R2(
        W_GU + (size_t(ex) * size_t(N_OUT) + size_t(n_safe)) * size_t(K),
        ws_row[0],
        ws_row[g + 1]);
  }
#undef TNX_MODE24_LOOP_R2

  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  acc += simd_shuffle_xor(acc, 8);
  if (sub == 0u && live_n) {
    Y1[size_t(pair) * size_t(N_OUT) + size_t(n_safe)] = OT(acc);
  }
} else {
  const int n = int(threadgroup_position_in_grid.x) * NSG + int(sgid);
  if (n >= N_OUT) return;
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n_pairs256 = K / 512;

#define TNX_MODE24_LOOP_R1(W_BASE_, WS_LOAD_)                                                         \
  do {                                                                                                \
    const device int8_t* w_row_ = (W_BASE_);                                                          \
    for (int step = 0; step < n_pairs256; ++step) {                                                   \
      const uint k0_ = uint(step) * 512u + half_sg * 256u + sub * 16u;                                \
      const uint g = uint(step) * 2u + half_sg;                                                       \
      const uint4 wq_ = *(const device uint4*)(w_row_ + k0_);                                         \
      const device vec<XT, 4>* xp_ = (const device vec<XT, 4>*)(x_ptr + k0_);                         \
      const char4 c0_ = as_type<char4>(wq_.x), c1_ = as_type<char4>(wq_.y);                           \
      const char4 c2_ = as_type<char4>(wq_.z), c3_ = as_type<char4>(wq_.w);                           \
      const float4 w0_ = float4(float(c0_.x), float(c0_.y), float(c0_.z), float(c0_.w));              \
      const float4 w1_ = float4(float(c1_.x), float(c1_.y), float(c1_.z), float(c1_.w));              \
      const float4 w2_ = float4(float(c2_.x), float(c2_.y), float(c2_.z), float(c2_.w));              \
      const float4 w3_ = float4(float(c3_.x), float(c3_.y), float(c3_.z), float(c3_.w));              \
      const float dot_val_ = metal::dot(w0_, float4(xp_[0])) + metal::dot(w1_, float4(xp_[1])) +      \
                             metal::dot(w2_, float4(xp_[2])) + metal::dot(w3_, float4(xp_[3]));       \
      acc = metal::fma(dot_val_, (WS_LOAD_), acc);                                                    \
    }                                                                                                 \
    if ((nb & 1) != 0) {                                                                              \
      const uint g = uint(n_pairs256 * 2);                                                            \
      const uint k0_ = g * 256u + lane * 8u;                                                          \
      const uint2 wq_ = *(const device uint2*)(w_row_ + k0_);                                         \
      const device vec<XT, 4>* xp_ = (const device vec<XT, 4>*)(x_ptr + k0_);                         \
      const char4 c0_ = as_type<char4>(wq_.x), c1_ = as_type<char4>(wq_.y);                           \
      const float4 w0_ = float4(float(c0_.x), float(c0_.y), float(c0_.z), float(c0_.w));              \
      const float4 w1_ = float4(float(c1_.x), float(c1_.y), float(c1_.z), float(c1_.w));              \
      const float dot_val_ = metal::dot(w0_, float4(xp_[0])) + metal::dot(w1_, float4(xp_[1]));       \
      acc = metal::fma(dot_val_, (WS_LOAD_), acc);                                                    \
    }                                                                                                 \
  } while (0)

  float acc = 0.0f;
#if WITH_SHARED != 0
  if (is_shared) {
    TNX_MODE24_LOOP_R1(
        W_SGU + size_t(n) * size_t(K),
        WS_SGU[size_t(g) * size_t(N_OUT) + size_t(n)]);
  } else
#endif
  {
    const uint ex = uint(INDS[pair]);
    const device float* ws_row = WS_GU + (size_t(ex) * size_t(N_OUT) + size_t(n)) * size_t(nb);
    TNX_MODE24_LOOP_R1(
        W_GU + (size_t(ex) * size_t(N_OUT) + size_t(n)) * size_t(K),
        ws_row[g]);
  }
#undef TNX_MODE24_LOOP_R1

  const float total = simd_sum(acc);
  if (lane == 0u) {
    Y1[size_t(pair) * size_t(N_OUT) + size_t(n)] = OT(total);
  }
}

#elif FUSED_MOE_MODE == 25

// Weight-stationary expert-looped Stage-1 HINT8 GEMM + SwiGLU -> ACT_SW [total_pairs, INTER] OUT_T.
// Grid: (n_tiles * NT, grid_exp, 1) when EXPERT_PERSIST != 0; (n_tiles * NT, max_tiles, 1) when 0.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid MODE 25 shapes");
static_assert(BM == 64 || BM == 128, "MODE 25 BM_T must be 64 or 128");
static_assert(BN == 64 || BN == 128, "MODE 25 BN_T must be 64 or 128");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "MODE 25 NSG_T must be 4, 8, or 16");
static_assert(T_BATCH == 1 || (T_BATCH == 2 && BM == 64 && ((BN == 64 && (NSG == 4 || NSG == 8)) || (BN == 128 && NSG == 16))), "invalid MODE 25 T_BATCH");
static_assert(FAST_SILU == 0 || FAST_SILU == 1, "invalid MODE 25 FAST_SILU");

constexpr bool USE_ALL_WS = ((2 * BN + T_BATCH * BM) * KG * 4) <= 12288;
constexpr int SG_B = USE_ALL_WS ? KG : (KG < 4 ? KG : 4);
constexpr int COMP_BYTES = SG_B * (T_BATCH * BM + 2 * BN) * 4;
constexpr int MIN_SCAN_BYTES = (EXPERT_PERSIST != 0) ? ((NT + NSG + 3) * 4) : 0;
constexpr int SMEM = COMP_BYTES > MIN_SCAN_BYTES ? COMP_BYTES : MIN_SCAN_BYTES;
static_assert(SMEM <= 12288, "MODE 25 SMEM exceeds 12 KB");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint n_tiles = uint(INTER / BN);
const uint nblk = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint grid_y = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
if (tc == 0u || nblk >= n_tiles) return;

uint t_lo = 0u;
uint t_hi = 0u;
if constexpr (EXPERT_PERSIST != 0) {
  TNX_FIND_EXPERT_TILE_RANGE(TILES, tc, grid_y, tid, sgid, lane, NT, NSG, smem, r_lo, r_hi);
  t_lo = r_lo;
  t_hi = r_hi;
  if (t_lo >= t_hi) return;
} else {
  if (grid_y >= tc) return;
  t_lo = grid_y;
  t_hi = grid_y + 1u;
}

const uint ex = ((const device uint4*)TILES)[t_lo].y;
const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
const int col_base = int(nblk) * BN;
const size_t xs_rows = size_t(XS_shape[1]);
const size_t wg_off = size_t(col_base) * size_t(K);
const size_t wu_off = size_t(INTER + col_base) * size_t(K);

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto c0 = op_m.template get_destination_cooperative_tensor<
    decltype(mat_i8_t((device int8_t*)XQ, dextents<int32_t, 2>(K, BM), array<int32_t, 2>({1, K})).template slice<FG, BM>(0, 0)),
    decltype(tWg.template slice<FG, BN>(0, 0)), int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

threadgroup float* sw0 = (threadgroup float*)smem;
threadgroup float* sw1 = sw0 + SG_B * BN;
threadgroup float* sx = sw1 + SG_B * BN;

if constexpr (USE_ALL_WS) {
  for (int i = int(tid); i < KG * BN; i += NT) {
    const int col = i / KG;
    const int g_idx = i % KG;
    const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g_idx);
    sw0[g_idx * BN + col] = WS_GU[ws_off];
    sw1[g_idx * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define TNX_MODE25_SILU(gv_)                                                                                   \
  ((FAST_SILU != 0) ? ((gv_) / (1.0f + metal::fast::exp2(-(gv_) * 1.4426950408889634f)))                      \
                    : ((gv_) / (1.0f + metal::exp(-(gv_)))))

#define TNX_MODE25_STORE_TILE(row_s_, t_rows_, ag_, au_)                                                      \
  do {                                                                                                         \
    if ((t_rows_) == BM) {                                                                                     \
      auto dT_ = op_m.template get_destination_cooperative_tensor<                                             \
          decltype(mat_i8_t((device int8_t*)XQ, dextents<int32_t, 2>(K, BM), array<int32_t, 2>({1, K})).template slice<FG, BM>(0, 0)), \
          decltype(tWg.template slice<FG, BN>(0, 0)), OUT_T>();                                                \
      _Pragma("clang loop unroll(full)")                                                                       \
      TNX_FOR_HELD_IN_V(hm, CAP, i_) {                                                                         \
        const float gv_ = (ag_)[i_];                                                                           \
        dT_[i_] = hover ? OUT_T(TNX_NAN) : OUT_T(TNX_MODE25_SILU(gv_) * (au_)[i_]);                            \
      }                                                                                                        \
      tensor<device OUT_T, dextents<int32_t, 2>, tensor_inline> tY_(                                           \
          (device OUT_T*)ACT_SW + size_t(row_s_) * size_t(INTER) + size_t(col_base),                           \
          dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, INTER}));                                        \
      dT_.store(tY_);                                                                                          \
    } else {                                                                                                   \
      if (hfull) {                                                                                             \
        _Pragma("clang loop unroll(full)")                                                                     \
        TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                              \
          if (r_c_ < (t_rows_)) {                                                                              \
            const float gv_ = (ag_)[i_];                                                                       \
            const float sv_ = hover ? TNX_NAN : (TNX_MODE25_SILU(gv_) * (au_)[i_]);                            \
            ((device OUT_T*)ACT_SW)[size_t((row_s_) + r_c_) * size_t(INTER) + size_t(col_base + n_c_)] = OUT_T(sv_); \
          }                                                                                                    \
        }                                                                                                      \
      } else {                                                                                                 \
        _Pragma("clang loop unroll(full)")                                                                     \
        TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                                         \
          if (r_c_ < (t_rows_)) {                                                                              \
            const float gv_ = (ag_)[i_];                                                                       \
            const float sv_ = hover ? TNX_NAN : (TNX_MODE25_SILU(gv_) * (au_)[i_]);                            \
            ((device OUT_T*)ACT_SW)[size_t((row_s_) + r_c_) * size_t(INTER) + size_t(col_base + n_c_)] = OUT_T(sv_); \
          }                                                                                                    \
        }                                                                                                      \
      }                                                                                                        \
    }                                                                                                          \
  } while (0)

for (uint tile_i = t_lo; tile_i < t_hi;) {
  if (tile_i > t_lo) threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (T_BATCH == 2) {
    if (EXPERT_PERSIST == 0 || tile_i + 1u < t_hi) {
      const uint4 td0 = ((const device uint4*)TILES)[tile_i];
      const uint4 td1 = (EXPERT_PERSIST != 0) ? ((const device uint4*)TILES)[tile_i + 1u] : uint4(td0.x + uint(BM), td0.y, td0.w, 0u);
      const int row_s0 = int(td0.x), tr0 = int(td0.z);
      const int row_s1 = int(td1.x), tr1 = int(td1.z);
      const bool has_t1 = (tr1 > 0);
      float acc_g0[CAP], acc_u0[CAP], acc_g1[CAP], acc_u1[CAP];
      mat_i8_t tX0((device int8_t*)XQ + size_t(row_s0) * size_t(K), dextents<int32_t, 2>(K, max(1, tr0)), array<int32_t, 2>({1, K}));
      mat_i8_t tX1((device int8_t*)XQ + size_t(has_t1 ? row_s1 : row_s0) * size_t(K), dextents<int32_t, 2>(K, max(1, tr1)), array<int32_t, 2>({1, K}));
      threadgroup float* sx0 = sx;
      threadgroup float* sx1 = sx + SG_B * BM;

      if constexpr (USE_ALL_WS) {
        for (int i = int(tid); i < KG * BM; i += NT) {
          const int b = i / BM;
          const int r = i % BM;
          sx0[b * BM + r] = XS[size_t(b) * xs_rows + size_t(row_s0 + min(r, max(0, tr0 - 1)))];
          if (has_t1) sx1[b * BM + r] = XS[size_t(b) * xs_rows + size_t(row_s1 + min(r, max(0, tr1 - 1)))];
        }
        if constexpr (P_OVERLAP != 0) {
          auto sa0_0 = tX0.template slice<FG, BM>(0, 0);
          auto sbg_0 = tWg.template slice<FG, BN>(0, 0);
          op_m.run(sa0_0, sbg_0, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int g = 0; g < KG; ++g) {
          const threadgroup float* sx0b = sx0 + g * BM;
          const threadgroup float* sx1b = sx1 + g * BM;
          const threadgroup float* sw0b = sw0 + g * BN;
          const threadgroup float* sw1b = sw1 + g * BN;
          auto sa0 = tX0.template slice<FG, BM>(g * FG, 0);
          auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
          if (P_OVERLAP == 0 || g > 0) op_m.run(sa0, sbg, c0);
          if (g == 0) {
            if (hfull) {
              #pragma clang loop unroll(full)
              TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g0[i] = float(c0[i]) * (sx0b[r_c] * sw0b[n_c]);
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g0[i] = float(c0[i]) * (sx0b[r_c] * sw0b[n_c]);
            }
          } else {
            if (hfull) {
              #pragma clang loop unroll(full)
              TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw0b[n_c], acc_g0[i]);
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw0b[n_c], acc_g0[i]);
            }
          }
          if (has_t1) {
            auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
            op_m.run(sa1, sbg, c0);
            if (g == 0) {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g1[i] = float(c0[i]) * (sx1b[r_c] * sw0b[n_c]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g1[i] = float(c0[i]) * (sx1b[r_c] * sw0b[n_c]);
              }
            } else {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw0b[n_c], acc_g1[i]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw0b[n_c], acc_g1[i]);
              }
            }
          }
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa0, sbu, c0);
          if (g == 0) {
            if (hfull) {
              #pragma clang loop unroll(full)
              TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u0[i] = float(c0[i]) * (sx0b[r_c] * sw1b[n_c]);
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u0[i] = float(c0[i]) * (sx0b[r_c] * sw1b[n_c]);
            }
          } else {
            if (hfull) {
              #pragma clang loop unroll(full)
              TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw1b[n_c], acc_u0[i]);
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw1b[n_c], acc_u0[i]);
            }
          }
          if (has_t1) {
            auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
            op_m.run(sa1, sbu, c0);
            if (g == 0) {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u1[i] = float(c0[i]) * (sx1b[r_c] * sw1b[n_c]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u1[i] = float(c0[i]) * (sx1b[r_c] * sw1b[n_c]);
              }
            } else {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw1b[n_c], acc_u1[i]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw1b[n_c], acc_u1[i]);
              }
            }
          }
        }
      } else {
        for (int g0 = 0; g0 < KG; g0 += SG_B) {
          if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          const int cnt = min(SG_B, KG - g0);
          for (int i = int(tid); i < cnt * BM; i += NT) {
            const int b = i / BM;
            const int r = i % BM;
            sx0[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_s0 + min(r, max(0, tr0 - 1)))];
            if (has_t1) sx1[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_s1 + min(r, max(0, tr1 - 1)))];
          }
          for (int i = int(tid); i < cnt * BN; i += NT) {
            const int col = i / cnt;
            const int b = i % cnt;
            const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g0 + b);
            sw0[b * BN + col] = WS_GU[ws_off];
            sw1[b * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];
          }
          if constexpr (P_OVERLAP != 0) {
            auto sa0_0 = tX0.template slice<FG, BM>(g0 * FG, 0);
            auto sbg_0 = tWg.template slice<FG, BN>(g0 * FG, 0);
            op_m.run(sa0_0, sbg_0, c0);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int b = 0; b < cnt; ++b) {
            const int g = g0 + b;
            const threadgroup float* sx0b = sx0 + b * BM;
            const threadgroup float* sx1b = sx1 + b * BM;
            const threadgroup float* sw0b = sw0 + b * BN;
            const threadgroup float* sw1b = sw1 + b * BN;
            auto sa0 = tX0.template slice<FG, BM>(g * FG, 0);
            auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
            if (P_OVERLAP == 0 || b > 0) op_m.run(sa0, sbg, c0);
            if (g == 0) {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g0[i] = float(c0[i]) * (sx0b[r_c] * sw0b[n_c]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g0[i] = float(c0[i]) * (sx0b[r_c] * sw0b[n_c]);
              }
            } else {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw0b[n_c], acc_g0[i]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw0b[n_c], acc_g0[i]);
              }
            }
            if (has_t1) {
              auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
              op_m.run(sa1, sbg, c0);
              if (g == 0) {
                if (hfull) {
                  #pragma clang loop unroll(full)
                  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g1[i] = float(c0[i]) * (sx1b[r_c] * sw0b[n_c]);
                } else {
                  #pragma clang loop unroll(full)
                  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g1[i] = float(c0[i]) * (sx1b[r_c] * sw0b[n_c]);
                }
              } else {
                if (hfull) {
                  #pragma clang loop unroll(full)
                  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw0b[n_c], acc_g1[i]);
                } else {
                  #pragma clang loop unroll(full)
                  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw0b[n_c], acc_g1[i]);
                }
              }
            }
            auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
            op_m.run(sa0, sbu, c0);
            if (g == 0) {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u0[i] = float(c0[i]) * (sx0b[r_c] * sw1b[n_c]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u0[i] = float(c0[i]) * (sx0b[r_c] * sw1b[n_c]);
              }
            } else {
              if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw1b[n_c], acc_u0[i]);
              } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sx0b[r_c] * sw1b[n_c], acc_u0[i]);
              }
            }
            if (has_t1) {
              auto sa1 = tX1.template slice<FG, BM>(g * FG, 0);
              op_m.run(sa1, sbu, c0);
              if (g == 0) {
                if (hfull) {
                  #pragma clang loop unroll(full)
                  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u1[i] = float(c0[i]) * (sx1b[r_c] * sw1b[n_c]);
                } else {
                  #pragma clang loop unroll(full)
                  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u1[i] = float(c0[i]) * (sx1b[r_c] * sw1b[n_c]);
                }
              } else {
                if (hfull) {
                  #pragma clang loop unroll(full)
                  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw1b[n_c], acc_u1[i]);
                } else {
                  #pragma clang loop unroll(full)
                  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u1[i] = metal::fma(float(c0[i]), sx1b[r_c] * sw1b[n_c], acc_u1[i]);
                }
              }
            }
          }
        }
      }
      if (tr0 > 0) TNX_MODE25_STORE_TILE(row_s0, tr0, acc_g0, acc_u0);
      if (has_t1) TNX_MODE25_STORE_TILE(row_s1, tr1, acc_g1, acc_u1);
      tile_i += (EXPERT_PERSIST != 0) ? 2u : 1u;
      continue;
    }
  }

  const uint4 td0 = ((const device uint4*)TILES)[tile_i];
  const int row_s0 = int(td0.x);
  int tr0 = int(td0.z + td0.w);
  uint step = 1u;
  if constexpr (COALESCE_TILES != 0) {
    if (tile_i + 1u < t_hi) {
      const uint4 td1 = ((const device uint4*)TILES)[tile_i + 1u];
      const int tr1 = int(td1.z);
      if (tr0 > 0 && tr1 > 0 && int(td1.x) == row_s0 + tr0 && (tr0 + tr1) <= BM) {
        tr0 += tr1;
        step = 2u;
      }
    }
  }
  tile_i += step;
  if (tr0 <= 0) continue;

  float acc_g0[CAP], acc_u0[CAP];
  #pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) { acc_g0[i] = 0.0f; acc_u0[i] = 0.0f; }
  mat_i8_t tX0((device int8_t*)XQ + size_t(row_s0) * size_t(K), dextents<int32_t, 2>(K, tr0), array<int32_t, 2>({1, K}));

  if constexpr (USE_ALL_WS) {
    for (int i = int(tid); i < KG * BM; i += NT) {
      const int b = i / BM;
      const int r = i % BM;
      sx[b * BM + r] = XS[size_t(b) * xs_rows + size_t(row_s0 + min(r, tr0 - 1))];
    }
    if constexpr (P_OVERLAP != 0) {
      auto sa0_0 = tX0.template slice<FG, BM>(0, 0);
      auto sbg_0 = tWg.template slice<FG, BN>(0, 0);
      op_m.run(sa0_0, sbg_0, c0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = 0; g < KG; ++g) {
      const threadgroup float* sxb = sx + g * BM;
      const threadgroup float* sw0b = sw0 + g * BN;
      const threadgroup float* sw1b = sw1 + g * BN;
      auto sa0 = tX0.template slice<FG, BM>(g * FG, 0);
      auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
      if (P_OVERLAP == 0 || g > 0) op_m.run(sa0, sbg, c0);
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g0[i]);
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g0[i]);
      }
      auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
      op_m.run(sa0, sbu, c0);
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u0[i]);
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u0[i]);
      }
    }
  } else {
    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      for (int i = int(tid); i < cnt * BM; i += NT) {
        const int b = i / BM;
        const int r = i % BM;
        sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(row_s0 + min(r, tr0 - 1))];
      }
      for (int i = int(tid); i < cnt * BN; i += NT) {
        const int col = i / cnt;
        const int b = i % cnt;
        const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g0 + b);
        sw0[b * BN + col] = WS_GU[ws_off];
        sw1[b * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];
      }
      if constexpr (P_OVERLAP != 0) {
        auto sa0_0 = tX0.template slice<FG, BM>(g0 * FG, 0);
        auto sbg_0 = tWg.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0_0, sbg_0, c0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int b = 0; b < cnt; ++b) {
        const int g = g0 + b;
        const threadgroup float* sxb = sx + b * BM;
        const threadgroup float* sw0b = sw0 + b * BN;
        const threadgroup float* sw1b = sw1 + b * BN;
        auto sa0 = tX0.template slice<FG, BM>(g * FG, 0);
        auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
        if (P_OVERLAP == 0 || b > 0) op_m.run(sa0, sbg, c0);
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g0[i]);
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_g0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g0[i]);
        }
        auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa0, sbu, c0);
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u0[i]);
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc_u0[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u0[i]);
        }
      }
    }
  }
  TNX_MODE25_STORE_TILE(row_s0, tr0, acc_g0, acc_u0);
}
#undef TNX_MODE25_STORE_TILE
#undef TNX_MODE25_SILU

#elif FUSED_MOE_MODE == 26

#ifndef RQ_FAST
#define RQ_FAST 0
#endif

// Multi-warp H=256 sign + FWHT256 + symmetric int8 quantizer: ACT_SW [total_pairs, INTER] -> ACT_Q, ACT_S.
// Baseline Grid: (ceil(total_pairs / 8) * 256, INTER / 256, 1), TG: (256, 1, 1), 0 B SMEM.
// RQ_FAST=1 Grid: (ceil(total_pairs / 32) * 256, INTER / 256, 1), TG: (256, 1, 1), 0 B SMEM.
// RQ_FAST=2 Grid: (ceil(total_pairs / 64) * 256, INTER / 256, 1), TG: (256, 1, 1), 0 B SMEM.
static_assert(INTER >= 256 && (INTER % 256) == 0, "invalid MODE 26 INTER");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint ig = threadgroup_position_in_grid.y;
const uint total_pairs = uint(ACT_SW_shape[0]);

#if RQ_FAST != 0
constexpr uint RQ_RPS = (RQ_FAST == 2) ? 8u : 4u;
const uint row0 = (threadgroup_position_in_grid.x * 8u + sgid) * RQ_RPS;
if (row0 >= total_pairs || ig >= uint(INTER / 256)) return;

const uint n0 = ig * 256u;
const uint col0 = lane * 8u;
const size_t col_off = size_t(n0 + col0);
const uint smask = tnx_sign_mask8(col_off);

if constexpr (sizeof(IN_T) == 2) {
  uint4 cur4 = *(const device uint4*)(ACT_SW + size_t(row0) * size_t(INTER) + col_off);
  for (uint r = 0u; r < RQ_RPS; ++r) {
    const uint row = row0 + r;
    if (row >= total_pairs) break;
    const vec<IN_T, 4> x0 = as_type<vec<IN_T, 4>>(cur4.xy);
    const vec<IN_T, 4> x1 = as_type<vec<IN_T, 4>>(cur4.zw);
    float v[8];
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
      v[c] = ((smask >> uint(c)) & 1u) != 0u ? -float(x0[c]) : float(x0[c]);
      v[4 + c] = ((smask >> uint(4 + c)) & 1u) != 0u ? -float(x1[c]) : float(x1[c]);
    }
    uint4 nxt4 = uint4(0);
    if (r + 1u < RQ_RPS && (row + 1u) < total_pairs) {
      nxt4 = *(const device uint4*)(ACT_SW + size_t(row + 1u) * size_t(INTER) + col_off);
    }
    TNX_FWHT256_UNSCALED(v, 0, lane);
    cur4 = nxt4;
    float t = 0.0f;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 8; ++c) t = max(t, abs(v[c]));
    const float a = simd_max(t) * 0.0625f;
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(0.0625f, sv);
    char4 q0, q1;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
      q0[c] = char(clamp(rint(v[c] * inv), -127.0f, 127.0f));
      q1[c] = char(clamp(rint(v[4 + c] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(ACT_Q + size_t(row) * size_t(INTER) + col_off) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) ACT_S[size_t(ig) * size_t(total_pairs) + size_t(row)] = sv;
  }
} else {
  const device IN_T* src0 = (const device IN_T*)(ACT_SW + size_t(row0) * size_t(INTER) + col_off);
  vec<IN_T, 4> cur0 = *(const device vec<IN_T, 4>*)(src0);
  vec<IN_T, 4> cur1 = *(const device vec<IN_T, 4>*)(src0 + 4u);
  for (uint r = 0u; r < RQ_RPS; ++r) {
    const uint row = row0 + r;
    if (row >= total_pairs) break;
    float v[8];
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
      v[c] = ((smask >> uint(c)) & 1u) != 0u ? -float(cur0[c]) : float(cur0[c]);
      v[4 + c] = ((smask >> uint(4 + c)) & 1u) != 0u ? -float(cur1[c]) : float(cur1[c]);
    }
    vec<IN_T, 4> nxt0 = vec<IN_T, 4>(0);
    vec<IN_T, 4> nxt1 = vec<IN_T, 4>(0);
    if (r + 1u < RQ_RPS && (row + 1u) < total_pairs) {
      const device IN_T* src_n = (const device IN_T*)(ACT_SW + size_t(row + 1u) * size_t(INTER) + col_off);
      nxt0 = *(const device vec<IN_T, 4>*)(src_n);
      nxt1 = *(const device vec<IN_T, 4>*)(src_n + 4u);
    }
    TNX_FWHT256_UNSCALED(v, 0, lane);
    cur0 = nxt0;
    cur1 = nxt1;
    float t = 0.0f;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 8; ++c) t = max(t, abs(v[c]));
    const float a = simd_max(t) * 0.0625f;
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(0.0625f, sv);
    char4 q0, q1;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
      q0[c] = char(clamp(rint(v[c] * inv), -127.0f, 127.0f));
      q1[c] = char(clamp(rint(v[4 + c] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(ACT_Q + size_t(row) * size_t(INTER) + col_off) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) ACT_S[size_t(ig) * size_t(total_pairs) + size_t(row)] = sv;
  }
}
#else
const uint row = threadgroup_position_in_grid.x * 8u + sgid;
if (row >= total_pairs || ig >= uint(INTER / 256)) return;

const uint n0 = ig * 256u;
const uint col0 = lane * 8u;
const device IN_T* src = (const device IN_T*)(ACT_SW + size_t(row) * size_t(INTER) + size_t(n0 + col0));
const vec<IN_T, 4> x0 = *(const device vec<IN_T, 4>*)(src);
const vec<IN_T, 4> x1 = *(const device vec<IN_T, 4>*)(src + 4u);
const uint smask = tnx_sign_mask8(size_t(n0 + col0));
float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  v[r] = ((smask >> uint(r)) & 1u) != 0u ? -float(x0[r]) : float(x0[r]);
  v[4 + r] = ((smask >> uint(4 + r)) & 1u) != 0u ? -float(x1[r]) : float(x1[r]);
}
TNX_FWHT256(v, 0, lane);
float t = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
const float a = simd_max(t);
const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
const float inv = precise::divide(1.0f, sv);
char4 q0, q1;
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
  q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
}
*(device uint2*)(ACT_Q + size_t(row) * size_t(INTER) + size_t(n0 + col0)) =
    uint2(as_type<uint>(q0), as_type<uint>(q1));
if (lane == 0u) ACT_S[size_t(ig) * size_t(total_pairs) + size_t(row)] = sv;
#endif

#elif FUSED_MOE_MODE == 27

// Fused MoE router GEMV + softmax + top-K + normalize + shared_expert_gate dot (1 dispatch):
//   X        [M, K] XT
//   W_R      [K, E] XT  (row-major [K, E])
//   W_SG     [K, 1] XT
// -> INDS     [M * NK] uint
// -> SCORES   [M * NK] TOUT
// -> SG_LOGIT [M] TOUT
// Grid: (TG, M, 1), TG: (TG, 1, 1) where TG = NSG * 32.
static_assert(K >= 1 && E >= NK && E <= 2048 && NK >= 1 && NK <= 32, "invalid MODE 27 dims");
static_assert(NSG == 8 || NSG == 16, "invalid MODE 27 NSG");

constexpr int TG = NSG * 32;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int m = int(threadgroup_position_in_grid.y);

constexpr int RED_COLS = (E <= 256) ? E : 256;
constexpr int X_PAD = (K + 7) & ~7;
constexpr size_t MODE27_SMEM_BYTES = size_t(X_PAD) * sizeof(XT) + size_t(E) * 4u + size_t(NSG * RED_COLS) * 4u + size_t(NSG) * 4u + size_t(NK) * 4u;
static_assert(MODE27_SMEM_BYTES <= 32768u, "MODE 27 SMEM exceeds 32 KB");
threadgroup XT x_tg[X_PAD] __attribute__((aligned(16)));
threadgroup float rk[E];
threadgroup float red_r[NSG * RED_COLS];
threadgroup float sg_part[NSG];
threadgroup uint sel[NK];

const size_t x_row = size_t(m) * size_t(K);
float sg_acc = 0.0f;
if constexpr ((K % 8) == 0) {
  for (int k = int(tid) * 8; k < K; k += TG * 8) {
    const uint4 xv = *(const device uint4*)(X + x_row + size_t(k));
    const uint4 wv = *(const device uint4*)(W_SG + size_t(k));
    *(threadgroup uint4*)(x_tg + k) = xv;
    const vec<XT, 4> x0 = as_type<vec<XT, 4>>(xv.xy);
    const vec<XT, 4> x1 = as_type<vec<XT, 4>>(xv.zw);
    const vec<XT, 4> w0 = as_type<vec<XT, 4>>(wv.xy);
    const vec<XT, 4> w1 = as_type<vec<XT, 4>>(wv.zw);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      sg_acc = metal::fma(float(x0[r]), float(w0[r]), sg_acc);
      sg_acc = metal::fma(float(x1[r]), float(w1[r]), sg_acc);
    }
  }
} else {
  for (int k = int(tid); k < K; k += TG) {
    const XT xv = X[x_row + size_t(k)];
    x_tg[k] = xv;
    sg_acc = metal::fma(float(xv), float(W_SG[size_t(k)]), sg_acc);
  }
}
sg_acc = simd_sum(sg_acc);
if (lane == 0u) sg_part[sgid] = sg_acc;

threadgroup_barrier(mem_flags::mem_threadgroup);

if constexpr ((E % 8) == 0 && E <= 256 && ((32 % (E / 8)) == 0)) {
  constexpr int V4 = E / 8;
  constexpr int R_PER_SG = 32 / V4;
  const int col_blk = int(lane) & (V4 - 1);
  const int k_off = int(lane) / V4;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k_base = int(sgid) * R_PER_SG; k_base < K; k_base += NSG * R_PER_SG) {
    const int k = k_base + k_off;
    if (k < K) {
      const float xv = float(x_tg[k]);
      const uint4 wv = *(const device uint4*)(W_R + size_t(k) * size_t(E) + size_t(col_blk) * 8u);
      const vec<XT, 4> w0 = as_type<vec<XT, 4>>(wv.xy);
      const vec<XT, 4> w1 = as_type<vec<XT, 4>>(wv.zw);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
        acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
      }
    }
  }
  if constexpr (R_PER_SG > 1) {
#pragma clang loop unroll(full)
    for (ushort sh = ushort(V4); sh < 32u; sh <<= 1) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) acc[r] += simd_shuffle_xor(acc[r], sh);
    }
  }
  if (k_off == 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      red_r[int(sgid) * E + col_blk * 8 + r] = acc[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(tid); e < E; e += TG) {
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_r[g * E + e];
    rk[e] = float(XT(tot));
  }
} else {
  for (int e0 = 0; e0 < E; e0 += 256) {
    const int e_cnt = metal::min(256, E - e0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = int(sgid); k < K; k += NSG) {
      const float xv = float(x_tg[k]);
      const device XT* wrow = W_R + size_t(k) * size_t(E) + size_t(e0);
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) {
        const int lc = int(lane) * 8 + r;
        if (lc < e_cnt) acc[r] = metal::fma(xv, float(wrow[lc]), acc[r]);
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const int lc = int(lane) * 8 + r;
      if (lc < e_cnt) red_r[int(sgid) * RED_COLS + lc] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int lc = int(tid); lc < e_cnt; lc += TG) {
      float tot = 0.0f;
#pragma clang loop unroll(full)
      for (int g = 0; g < NSG; ++g) tot += red_r[g * RED_COLS + lc];
      rk[e0 + lc] = float(XT(tot));
    }
    if (e0 + 256 < E) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 32u) {
  if (lane == 0u) {
    float gt = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) gt += sg_part[g];
    SG_LOGIT[m] = TOUT(gt);
  }
  constexpr int VT = (E + 3) / 4;
  constexpr int SIMDS = (VT + 31) / 32;
  float lane_max = -INFINITY;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float mx = -INFINITY;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      if (e < E) mx = metal::max(mx, rk[e]);
    }
    const float mg = simd_max(mx);
    if (int(lane) == g) lane_max = mg;
  }
  const float smax = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float acc_s = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      acc_s += (e < E) ? fast::exp(rk[e] - smax) : 0.0f;
    }
    const float pg = simd_sum(acc_s);
    if (int(lane) == g) lane_sum = pg;
  }
  const float snorm = 1.0f / simd_sum(lane_sum);

  constexpr uint EPL = (E + 31) / 32;
  float mine[EPL];
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    mine[i] = (e < uint(E)) ? float(bfloat(fast::exp(rk[e] - smax) * snorm)) : -INFINITY;
  }
  for (int r = 0; r < NK; ++r) {
    float best = -INFINITY;
    uint bslot = 0xFFFFFFFFu;
    for (uint i = 0; i < EPL; ++i) {
      if (mine[i] >= best) { best = mine[i]; bslot = i; }
    }
    const float gmax = simd_max(best);
    const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0u;
    const uint gidx = metal::min(simd_max(cand), uint(E - 1));
    if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
    if (lane == 0u) sel[r] = gidx;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float w = 0.0f;
  uint myidx = 0u;
  if (int(lane) < NK) {
    myidx = sel[lane];
    w = float(TOUT(fast::exp(rk[myidx] - smax) * snorm));
  }
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));
  w = w / float(TOUT(tot));
  if (int(lane) < NK) {
    INDS[size_t(m) * size_t(NK) + size_t(lane)] = myidx;
    SCORES[size_t(m) * size_t(NK) + size_t(lane)] = TOUT(w);
  }
}

#elif FUSED_MOE_MODE == 28

// Single-TG tile pairer: pairs consecutive BM=64 tiles within the same expert into
// PTILES [out_max_tiles * 4] = uint4(row_s0, ex, tr0, tr1) and PTCOUNT [1].
// Grid: (256, 1, 1), TG: (256, 1, 1).
const uint tid = thread_index_in_threadgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tc = TCOUNT[0];
if (tc == 0u) {
  if (tid == 0u) PTCOUNT[0] = 0u;
  return;
}

threadgroup uint4 s_td[257];
threadgroup uint s_warp_max[8];
threadgroup uint s_warp_emit[9];

uint4 prev_last_td = uint4(0u, 0xFFFFFFFFu, 0u, 0u);
uint cur_exp_start = 0u;
uint out_base = 0u;

for (uint base = 0u; base < tc; base += 256u) {
  if (base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint t = base + tid;
  const bool valid = (t < tc);
  const uint4 td = valid ? ((const device uint4*)TILES)[t] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
  s_td[tid] = td;
  if (tid == 0u) {
    s_td[256] = (base + 256u < tc) ? ((const device uint4*)TILES)[base + 256u] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint4 td_prev = (tid == 0u) ? prev_last_td : s_td[tid - 1u];
  const bool cont_prev = valid && (t > 0u) && (td.y == td_prev.y) && (td_prev.z == 64u) && (td.x == td_prev.x + 64u) && (td.z > 0u);
  uint my_start = (valid && !cont_prev) ? t : 0u;

  for (ushort d = 1; d <= 16; d <<= 1) {
    const uint o = simd_shuffle_up(my_start, d);
    if (lane >= d) my_start = max(my_start, o);
  }
  if (lane == 31u) s_warp_max[sgid] = my_start;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    uint wv = (lane < 8u) ? s_warp_max[lane] : 0u;
    for (ushort d = 1; d <= 4; d <<= 1) {
      const uint o = simd_shuffle_up(wv, d);
      if (lane >= d) wv = max(wv, o);
    }
    if (lane < 8u) s_warp_max[lane] = max(wv, cur_exp_start);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint prefix_before = (sgid == 0u) ? cur_exp_start : s_warp_max[sgid - 1u];
  my_start = max(my_start, prefix_before);
  const uint next_exp_start = s_warp_max[7];
  const uint4 next_last_td = s_td[255];

  const bool is_head = valid && (td.z > 0u) && (((t - my_start) & 1u) == 0u);
  const uint4 td1 = s_td[tid + 1u];
  const bool can_pair = is_head && (t + 1u < tc) && (td1.y == td.y) && (td.z == 64u) && (td1.x == td.x + 64u) && (td1.z > 0u);

  const uint emit = is_head ? 1u : 0u;
  const uint p_sg = simd_prefix_exclusive_sum(emit);
  if (lane == 31u) s_warp_emit[sgid] = p_sg + emit;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    const uint wv = (lane < 8u) ? s_warp_emit[lane] : 0u;
    const uint wp = simd_prefix_exclusive_sum(wv);
    if (lane < 8u) s_warp_emit[lane] = wp;
    if (lane == 7u) s_warp_emit[8] = wp + wv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (is_head) {
    const uint out_idx = out_base + s_warp_emit[sgid] + p_sg;
    ((device uint4*)PTILES)[out_idx] = uint4(td.x, td.y, td.z, can_pair ? td1.z : 0u);
  }

  out_base += s_warp_emit[8];
  cur_exp_start = next_exp_start;
  prev_last_td = next_last_td;
}

if (tid == 0u) PTCOUNT[0] = out_base;

#elif FUSED_MOE_MODE == 29

// High-occupancy Stage-2 prefill NAX GEMM + weighted atomic scatter-reduce (TNX_MOE_S2_FAST=1).
// Features: zero-barrier NB=2 scale preload (SC_SMEM_T=0), non-overlapping SMEM for OT+metadata,
// precomputed ot_mask early-exit bitmask, peeled g=0, and branchless coalesced scatter.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K_IN / FG, CAP = (BM * BN) / NT;
constexpr int OT_ROWS = OT_ROWS_T, OTP = BN + 1, SUB_N = BM_IN / BM;
static_assert(K_IN >= FG && K_IN % FG == 0, "invalid Stage-2 fast K_IN");
static_assert(BM == 32 || BM == 64 || BM == 128, "invalid Stage-2 fast BM_T");
static_assert(BM_IN == 32 || BM_IN == 64 || BM_IN == 128, "invalid Stage-2 fast BM_IN");
static_assert(BM <= BM_IN && (BM_IN % BM) == 0, "invalid Stage-2 fast BM_T vs BM_IN");
static_assert(BN == 64 || BN == 128, "invalid Stage-2 fast BN_T");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "invalid Stage-2 fast NSG_T");
static_assert(OT_ROWS == 16 || OT_ROWS == 32, "invalid Stage-2 fast OT_ROWS_T");
static_assert((BM % OT_ROWS) == 0, "Stage-2 fast BM_T must be a multiple of OT_ROWS_T");
static_assert((NSG < OT_ROWS && (BN % 32) == 0) || (NSG >= OT_ROWS && (NSG % OT_ROWS) == 0 && (BN / (NSG / OT_ROWS)) % 32 == 0), "invalid Stage-2 fast scatter mapping");
static_assert(SC_SMEM_T == 0 || SC_SMEM_T == 1, "invalid Stage-2 fast SC_SMEM_T");
static_assert(SC_SMEM_T != 0 || KG == 2, "zero-barrier SC_SMEM_T=0 requires KG == 2");

constexpr int OT_BYTES = OT_ROWS * OTP * 4;
constexpr int EP_META = BM * 8;
constexpr int C_SC = (SC_SMEM_T != 0) ? ((BM + BN) * KG * 4) : 0;
constexpr bool NONOVERLAP_ALL = (OT_BYTES + EP_META + C_SC) <= 16384;
constexpr int SMEM = NONOVERLAP_ALL ? (OT_BYTES + EP_META + C_SC) : ((OT_BYTES + EP_META) > C_SC ? (OT_BYTES + EP_META) : C_SC);
static_assert(SMEM <= 16384, "Stage-2 fast SMEM exceeds 16 KB");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint tile_raw = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
if (tile >= tc) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
const int row_start = int(td.x) + sub_off;
const uint ex = td.y;
const int tile_rows = min(BM, int(td.z + td.w) - sub_off);
const int n0 = int((TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x) * BN;
if (n0 >= N_OUT || tile_rows <= 0) return;

constexpr bool N_ALIGNED = (N_OUT % BN) == 0;
const int n_live = N_ALIGNED ? BN : min(BN, N_OUT - n0);
const int m_rows = int(ORDER_shape[0]) / TOPK;
const size_t xs_rows = size_t(ACT_S_shape[1]);

threadgroup float* ot = (threadgroup float*)smem;
threadgroup int* tok_t = (threadgroup int*)(smem + OT_BYTES);
threadgroup float* wt_t = (threadgroup float*)(smem + OT_BYTES + BM * 4);
if (SC_SMEM_T == 0 || NONOVERLAP_ALL) {
  if (int(tid) < tile_rows) {
    const int orig_pair = int(ORDER[row_start + int(tid)]);
    tok_t[tid] = orig_pair / TOPK;
    wt_t[tid] = float(SCORES[orig_pair]);
  }
}

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
    (device int8_t*)ACT_Q + size_t(row_start) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, tile_rows),
    array<int32_t, 2>({1, K_IN}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
    (device int8_t*)W_DN + (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(K_IN),
    dextents<int32_t, 2>(K_IN, N_ALIGNED ? BN : n_live),
    array<int32_t, 2>({1, K_IN}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto cT = op_m.template get_destination_cooperative_tensor<decltype(tX.template slice<FG, BM>(0, 0)), decltype(tW.template slice<FG, BN>(0, 0)), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc[CAP];
const size_t ws_base = (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(KG);

if constexpr (SC_SMEM_T == 0) {
  auto sa0 = tX.template slice<FG, BM>(0, 0);
  auto sb0 = tW.template slice<FG, BN>(0, 0);
  op_m.run(sa0, sb0, cT);
  const size_t xs0_off = size_t(row_start);
  if (hfull) {
    #pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
      if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
        const float xs_r = ACT_S[xs0_off + size_t(r_c)];
        const float ws_r = WS_DN[ws_base + size_t(n_c) * 2u];
        acc[i] = float(cT[i]) * (xs_r * ws_r);
      }
    }
  } else {
    #pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
      if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
        const float xs_r = ACT_S[xs0_off + size_t(r_c)];
        const float ws_r = WS_DN[ws_base + size_t(n_c) * 2u];
        acc[i] = float(cT[i]) * (xs_r * ws_r);
      }
    }
  }

  auto sa1 = tX.template slice<FG, BM>(FG, 0);
  auto sb1 = tW.template slice<FG, BN>(FG, 0);
  op_m.run(sa1, sb1, cT);
  const size_t xs1_off = xs_rows + size_t(row_start);
  if (hfull) {
    #pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
      if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
        const float xs_r = ACT_S[xs1_off + size_t(r_c)];
        const float ws_r = WS_DN[ws_base + size_t(n_c) * 2u + 1u];
        acc[i] = metal::fma(float(cT[i]), xs_r * ws_r, acc[i]);
      }
    }
  } else {
    #pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
      if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
        const float xs_r = ACT_S[xs1_off + size_t(r_c)];
        const float ws_r = WS_DN[ws_base + size_t(n_c) * 2u + 1u];
        acc[i] = metal::fma(float(cT[i]), xs_r * ws_r, acc[i]);
      }
    }
  }
} else {
  threadgroup float* xs_t = NONOVERLAP_ALL ? (threadgroup float*)(smem + OT_BYTES + EP_META) : (threadgroup float*)smem;
  threadgroup float* ws_t = xs_t + BM * KG;
  for (uint i = tid; i < uint(BM * KG); i += NT) {
    const int g = int(i) / BM;
    const int xr_raw = int(i) % BM;
    const int xr = min(xr_raw, tile_rows - 1);
    xs_t[g * BM + xr_raw] = ACT_S[size_t(g) * xs_rows + size_t(row_start + xr)];
  }
  if constexpr (KG == 2 && N_ALIGNED && BN <= NT) {
    if (int(tid) < BN) {
      const float2 wv = *(const device float2*)(WS_DN + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 2u);
      ws_t[tid] = wv.x;
      ws_t[BN + tid] = wv.y;
    }
  } else if constexpr (KG == 4 && N_ALIGNED && BN <= NT) {
    if (int(tid) < BN) {
      const float4 wv = *(const device float4*)(WS_DN + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 4u);
      ws_t[tid] = wv.x;
      ws_t[BN + tid] = wv.y;
      ws_t[2 * BN + tid] = wv.z;
      ws_t[3 * BN + tid] = wv.w;
    }
  } else {
    for (uint i = tid; i < uint(BN * KG); i += NT) {
      const int col_local = int(i) / KG;
      const int g_idx = int(i) % KG;
      ws_t[g_idx * BN + col_local] = (N_ALIGNED || col_local < n_live)
          ? WS_DN[(size_t(ex) * size_t(N_OUT) + size_t(n0 + col_local)) * size_t(KG) + size_t(g_idx)]
          : 0.0f;
    }
  }

  auto sa0 = tX.template slice<FG, BM>(0, 0);
  auto sb0 = tW.template slice<FG, BN>(0, 0);
  op_m.run(sa0, sb0, cT);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  {
    const threadgroup float* xsg0 = xs_t;
    const threadgroup float* wsg0 = ws_t;
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
          acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
        }
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
        if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
          acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
        }
      }
    }
  }
  for (int g = 1; g < KG; ++g) {
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op_m.run(sa, sb, cT);
    const threadgroup float* xsg = xs_t + g * BM;
    const threadgroup float* wsg = ws_t + g * BN;
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
          acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
        }
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
        if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
          acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
        }
      }
    }
  }
  if constexpr (!NONOVERLAP_ALL) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < tile_rows) {
      const int orig_pair = int(ORDER[row_start + int(tid)]);
      tok_t[tid] = orig_pair / TOPK;
      wt_t[tid] = float(SCORES[orig_pair]);
    }
  }
}

if (hover) {
  #pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) acc[i] = TNX_NAN;
}

constexpr int N_OT_CH = BM / OT_ROWS;
ulong ot_mask[N_OT_CH];
#pragma clang loop unroll(full)
for (int h = 0; h < N_OT_CH; ++h) ot_mask[h] = 0ul;
if (hfull) {
  #pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
    if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
      ot_mask[r_c / OT_ROWS] |= (1ul << i);
    }
  }
} else {
  #pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
    if (r_c < tile_rows && (N_ALIGNED || n_c < n_live)) {
      ot_mask[r_c / OT_ROWS] |= (1ul << i);
    }
  }
}

#pragma clang loop unroll(full)
for (int h = 0; h < N_OT_CH; ++h) {
  if (OT_ROWS * h >= tile_rows) break;
  if (h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask[h], CAP, cT, i, r_c, n_c) {
    ot[(r_c - OT_ROWS * h) * OTP + n_c] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#ifndef DET_I32_MODE
#define DET_I32_MODE 0
#endif
#ifndef DET5_ROWCHECK
#define DET5_ROWCHECK 0
#endif
#if DET_I32_MODE == 1
#define TNX_M29_Y_PTR_T device atomic_int*
#define TNX_M29_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                    \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = metal::clamp((RAW_VAL_), -1023.99f, 1023.99f);                                           \
      atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 262144.0f)), memory_order_relaxed);                \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 2
#define TNX_M29_Y_PTR_T device atomic_int*
#define TNX_M29_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                    \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = (RAW_VAL_);                                                                              \
      if (metal::abs(fv_) < 32.0f) {                                                                             \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - (const device int*)Y);                            \
        const uint row_idx_ = uint(idx_ / size_t(N_OUT));                                                        \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        atomic_fetch_add_explicit(&Y_HI[idx_], hi_, memory_order_relaxed);                                       \
        atomic_store_explicit(&Y_OVF[0], 1u, memory_order_relaxed);                                              \
        atomic_fetch_or_explicit(&Y_ROW_OVF[row_idx_ >> 5u], 1u << (row_idx_ & 31u), memory_order_relaxed);      \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
#define TNX_M29_Y_PTR_T device atomic_int*
#define TNX_M29_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                    \
  do {                                                                                                           \
    if ((LIVE_) && !(HOVER_)) {                                                                                  \
      const float fv_ = (RAW_VAL_);                                                                              \
      if (metal::abs(fv_) < 32.0f) {                                                                             \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - (const device int*)Y);                            \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        const uint key_ = uint(idx_) + 1u;                                                                       \
        uint slot_ = (key_ * 2654435761u) & (DET4_HT_SIZE - 1u);                                                 \
        bool ok_ = false;                                                                                        \
        for (uint p_ = 0u; p_ < 128u; ++p_) {                                                                    \
          const uint cur_ = atomic_load_explicit(&HT_KEY[slot_], memory_order_relaxed);                        \
          if (cur_ == key_) { ok_ = true; break; }                                                               \
          if (cur_ == 0u) {                                                                                      \
            uint exp_ = 0u;                                                                                      \
            while (!atomic_compare_exchange_weak_explicit(&HT_KEY[slot_], &exp_, key_, memory_order_relaxed, memory_order_relaxed)) { \
              if (exp_ == key_) { ok_ = true; break; }                                                           \
              if (exp_ != 0u) break;                                                                             \
            }                                                                                                    \
            if (exp_ == 0u) { ok_ = true; break; }                                                               \
            if (ok_) break;                                                                                      \
          }                                                                                                      \
          slot_ = (slot_ + 1u) & (DET4_HT_SIZE - 1u);                                                            \
        }                                                                                                        \
        if (ok_) {                                                                                               \
          atomic_fetch_add_explicit(&HT_VAL[slot_], hi_, memory_order_relaxed);                                  \
          atomic_fetch_or_explicit(&OVF_MASK[idx_ >> 11u], 1u << ((idx_ >> 6u) & 31u), memory_order_relaxed);    \
          atomic_fetch_or_explicit(&Y_OVF[0], 1u, memory_order_relaxed);                                         \
        } else {                                                                                                 \
          atomic_fetch_or_explicit(&Y_OVF[0], 2u, memory_order_relaxed);                                         \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
#elif DET_I32_MODE == 5
#define TNX_M29_Y_PTR_T device atomic_int*
#define TNX_M29_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                    \
  do {                                                                                                           \
    const bool tnx_m29_live = (LIVE_);                                                                           \
    const float fv_ = tnx_m29_live ? (RAW_VAL_) : 0.0f;                                                          \
    const bool is_ovf_ = tnx_m29_live && ((HOVER_) || !(metal::abs(fv_) < 32.0f));                               \
    if (!simd_any(is_ovf_)) {                                                                                    \
      if (tnx_m29_live) {                                                                                        \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      }                                                                                                          \
    } else if (tnx_m29_live) {                                                                                   \
      if (!is_ovf_) {                                                                                            \
        atomic_fetch_add_explicit((PTR_), int(metal::rint(fv_ * 4194304.0f)), memory_order_relaxed);             \
      } else if ((HOVER_) || metal::isnan(fv_)) {                                                                \
        atomic_fetch_or_explicit(&OVF_CNT[0], 0x80000000u, memory_order_relaxed);                                \
      } else {                                                                                                   \
        const size_t idx_ = size_t((const device int*)(PTR_) - (const device int*)Y);                            \
        const float fc_ = metal::clamp(fv_, -2147483648.0f, 2147483648.0f);                                      \
        const int hi_ = int(metal::trunc(fc_ * 0.03125f));                                                       \
        const int lo_ = int(metal::rint((fc_ - float(hi_) * 32.0f) * 4194304.0f));                               \
        atomic_fetch_add_explicit((PTR_), lo_, memory_order_relaxed);                                            \
        const uint pos_ = atomic_fetch_add_explicit(&OVF_CNT[0], 1u, memory_order_relaxed);                      \
        if (pos_ < 262144u) {                                                                                    \
          atomic_store_explicit(&OVF_IDX[pos_], uint(idx_), memory_order_relaxed);                               \
          atomic_store_explicit(&OVF_VAL[pos_], hi_, memory_order_relaxed);                                      \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
  } while (0)
#else
#define TNX_M29_Y_PTR_T device atomic_float*
#define TNX_M29_ATOMIC_SCATTER(PTR_, RAW_VAL_, HOVER_, LIVE_)                                                    \
  do {                                                                                                           \
    if (LIVE_) {                                                                                                 \
      const float fv_ = (HOVER_) ? TNX_NAN : (RAW_VAL_);                                                         \
      atomic_fetch_add_explicit((PTR_), fv_, memory_order_relaxed);                                              \
    }                                                                                                            \
  } while (0)
#endif

  if constexpr (NSG >= OT_ROWS) {
    constexpr int SGS_PER_ROW = NSG / OT_ROWS;
    constexpr int COLS_PER_SG = BN / SGS_PER_ROW;
    constexpr int CHUNKS = COLS_PER_SG / 32;
    const int lr = int(sgid) / SGS_PER_ROW;
    const int col_base_sg = (int(sgid) % SGS_PER_ROW) * COLS_PER_SG;
    const int row = OT_ROWS * h + lr;
    if (row < tile_rows) {
      const int tok = tok_t[row];
      if (tok >= 0 && tok < m_rows) {
        const float w_row = wt_t[row];
        const threadgroup float* ot_row = ot + lr * OTP + col_base_sg + int(lane);
        TNX_M29_Y_PTR_T y_ptr = &Y[size_t(tok) * size_t(N_OUT) + size_t(n0 + col_base_sg) + size_t(lane)];
        #pragma clang loop unroll(full)
        for (int chunk = 0; chunk < CHUNKS; ++chunk) {
          const int col_local = col_base_sg + chunk * 32 + int(lane);
          const bool col_live = (N_ALIGNED || col_local < n_live);
          TNX_M29_ATOMIC_SCATTER(
              col_live ? &y_ptr[chunk * 32] : &Y[size_t(tok) * size_t(N_OUT) + size_t(n0)],
              col_live ? (ot_row[chunk * 32] * w_row) : 0.0f,
              hover,
              col_live);
        }
      }
    }
  } else {
    constexpr int ROWS_PER_SG = OT_ROWS / NSG;
    constexpr int CHUNKS = BN / 32;
    const int row_base = int(sgid) * ROWS_PER_SG;
    #pragma clang loop unroll(full)
    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
      const int lr = row_base + r_sub;
      const int row = OT_ROWS * h + lr;
      if (row < tile_rows) {
        const int tok = tok_t[row];
        if (tok >= 0 && tok < m_rows) {
          const float w_row = wt_t[row];
          const threadgroup float* ot_row = ot + lr * OTP + int(lane);
          TNX_M29_Y_PTR_T y_ptr = &Y[size_t(tok) * size_t(N_OUT) + size_t(n0) + size_t(lane)];
          #pragma clang loop unroll(full)
          for (int chunk = 0; chunk < CHUNKS; ++chunk) {
            const int col_local = chunk * 32 + int(lane);
            const bool col_live = (N_ALIGNED || col_local < n_live);
            TNX_M29_ATOMIC_SCATTER(
                col_live ? &y_ptr[chunk * 32] : &Y[size_t(tok) * size_t(N_OUT) + size_t(n0)],
                col_live ? (ot_row[chunk * 32] * w_row) : 0.0f,
                hover,
                col_live);
          }
        }
      }
    }
  }
}

#undef TNX_M29_Y_PTR_T
#undef TNX_M29_ATOMIC_SCATTER

#elif FUSED_MOE_MODE == 30

// High-occupancy Stage-1 prefill NAX GEMM + SwiGLU + splitmix64 + H=256 FWHT + INT8-F quant (TNX_MOE_S1_FAST=1).
// Features: overlapped scale preload behind first op_m.run per K-chunk, peeled g=0,
// full-TG float4 WS_GU loads for BN=128, matched s_gate XOR swizzle, and ot_mask epilogue.
using namespace mpp::tensor_ops;
constexpr int BM = BM_SUB, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int SG_B = KG < SG_B_MAX ? KG : SG_B_MAX;
constexpr int OT_ROWS = OT_ROWS_T, SUB_N = BM_IN / BM;
constexpr int GATE_BYTES = (HALF_REG != 0) ? (BM * BN * 2) : 0;
constexpr bool SHARE_SC_AND_GATE = (HALF_REG != 0) && (GATE_BYTES < 32768);
constexpr int SC_BYTES = (HALF_REG != 0)
    ? ((SHARE_SC_AND_GATE ? GATE_BYTES : 0) + SG_B * (BM + BN) * 4)
    : (SG_B * (BM + 2 * BN) * 4);
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int BODY_BYTES_RAW = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;
constexpr int SMEM = (HALF_REG != 0 && GATE_BYTES > BODY_BYTES_RAW) ? GATE_BYTES : BODY_BYTES_RAW;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid Stage-1 fast shapes");
static_assert(BM == 32 || BM == 64, "Stage-1 fast BM_SUB must be 32 or 64");
static_assert(BM_IN == 32 || BM_IN == 64 || BM_IN == 128, "Stage-1 fast BM_IN invalid");
static_assert(BM <= BM_IN && (BM_IN % BM) == 0, "Stage-1 fast BM_SUB vs BM_IN");
static_assert(BN == 128 || BN == 256, "Stage-1 fast BN_T must be 128 or 256");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "Stage-1 fast NSG_T must be 4, 8, or 16");
static_assert(OT_ROWS == 8 || OT_ROWS == 16, "Stage-1 fast OT_ROWS_T must be 8 or 16");
static_assert((BM % OT_ROWS) == 0, "Stage-1 fast BM_SUB must be a multiple of OT_ROWS_T");
static_assert(SMEM <= ((HALF_REG != 0) ? 32768 : 16384), "Stage-1 fast SMEM exceeds limit");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint nb_i = uint(INTER / 256);
const uint tile_raw = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint ig = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
if (tc == 0u || ig >= nb_i || tile >= tc) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const uint ex = td.y;
const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
const int row_start = int(td.x) + sub_off;
const int tile_rows = min(BM, int(td.z) - sub_off);
if (tile_rows <= 0) return;

const int n0 = int(ig) * 256;
const size_t total_rows = size_t(XQ_shape[0]);
const size_t xs_rows = size_t(XS_shape[1]);

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tX(
    (device int8_t*)XQ + size_t(row_start) * size_t(K),
    dextents<int32_t, 2>(K, tile_rows), array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto c0 = op_m.template get_destination_cooperative_tensor<
    decltype(tX.template slice<FG, BM>(0, 0)),
    decltype(mat_i8_t(TNX_S1_W_TYPE_PTR, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K})).template slice<FG, BN>(0, 0)), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

#define TNX_M30_LOAD_XS(DST_, G0_, CNT_)                                                              \
  for (int i_ = int(tid); i_ < (CNT_) * BM; i_ += NT) {                                              \
    const int b_ = i_ / BM;                                                                           \
    const int r_ = i_ % BM;                                                                           \
    (DST_)[b_ * BM + r_] = XS[size_t((G0_) + b_) * xs_rows + size_t(row_start + min(r_, tile_rows - 1))]; \
  }

#define TNX_M30_LOAD_WS_1(COL_BASE_, ROW_HALF_OFF_, DST_, G0_, CNT_)                                  \
  if (SG_B == 8 && (KG % 8) == 0 && (2 * BN) <= NT && (CNT_) == 8) {                                 \
    if (int(tid) < 2 * BN) {                                                                          \
      const int col_ = int(tid) % BN;                                                                 \
      const int hg_ = int(tid) / BN;                                                                  \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_) + hg_ * 4); \
      const float4 v_ = *(const device float4*)(WS_GU + ws_off_);                                     \
      const int b0_ = hg_ * 4;                                                                        \
      (DST_)[b0_ * BN + col_] = v_.x;                                                                 \
      (DST_)[(b0_ + 1) * BN + col_] = v_.y;                                                           \
      (DST_)[(b0_ + 2) * BN + col_] = v_.z;                                                           \
      (DST_)[(b0_ + 3) * BN + col_] = v_.w;                                                           \
    }                                                                                                 \
  } else if (SG_B == 8 && (KG % 8) == 0 && BN <= NT && (CNT_) == 8) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v0_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      const float4 v1_ = *(const device float4*)(WS_GU + ws_off_ + 4u);                               \
      (DST_)[0 * BN + col_] = v0_.x; (DST_)[1 * BN + col_] = v0_.y;                                   \
      (DST_)[2 * BN + col_] = v0_.z; (DST_)[3 * BN + col_] = v0_.w;                                   \
      (DST_)[4 * BN + col_] = v1_.x; (DST_)[5 * BN + col_] = v1_.y;                                   \
      (DST_)[6 * BN + col_] = v1_.z; (DST_)[7 * BN + col_] = v1_.w;                                   \
    }                                                                                                 \
  } else if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && (CNT_) == 4) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v0_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      (DST_)[0 * BN + col_] = v0_.x; (DST_)[1 * BN + col_] = v0_.y;                                   \
      (DST_)[2 * BN + col_] = v0_.z; (DST_)[3 * BN + col_] = v0_.w;                                   \
    }                                                                                                 \
  } else {                                                                                            \
    for (int i_ = int(tid); i_ < (CNT_) * BN; i_ += NT) {                                             \
      const int col_ = i_ / (CNT_);                                                                   \
      const int b_ = i_ % (CNT_);                                                                     \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_) + b_); \
      (DST_)[b_ * BN + col_] = WS_GU[ws_off_];                                                        \
    }                                                                                                 \
  }

#define TNX_M30_LOAD_WS_PAIR(COL_BASE_, SW0_, SW1_, G0_, CNT_)                                        \
  if (SG_B == 4 && (KG % 4) == 0 && (2 * BN) <= NT && (CNT_) == 4) {                                  \
    if (int(tid) < 2 * BN) {                                                                          \
      const int col_ = int(tid) % BN;                                                                 \
      const int is_up_ = int(tid) / BN;                                                               \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t(is_up_ * INTER + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v_ = *(const device float4*)(WS_GU + ws_off_);                                     \
      threadgroup float* dst_ = (is_up_ != 0) ? (SW1_) : (SW0_);                                      \
      dst_[0 * BN + col_] = v_.x; dst_[1 * BN + col_] = v_.y;                                         \
      dst_[2 * BN + col_] = v_.z; dst_[3 * BN + col_] = v_.w;                                         \
    }                                                                                                 \
  } else if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && (CNT_) == 4) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 vg_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      const float4 vu_ = *(const device float4*)(WS_GU + ws_off_ + size_t(INTER) * size_t(KG));       \
      (SW0_)[0 * BN + col_] = vg_.x; (SW0_)[1 * BN + col_] = vg_.y;                                   \
      (SW0_)[2 * BN + col_] = vg_.z; (SW0_)[3 * BN + col_] = vg_.w;                                   \
      (SW1_)[0 * BN + col_] = vu_.x; (SW1_)[1 * BN + col_] = vu_.y;                                   \
      (SW1_)[2 * BN + col_] = vu_.z; (SW1_)[3 * BN + col_] = vu_.w;                                   \
    }                                                                                                 \
  } else {                                                                                            \
    for (int i_ = int(tid); i_ < (CNT_) * BN; i_ += NT) {                                             \
      const int col_ = i_ / (CNT_);                                                                   \
      const int b_ = i_ % (CNT_);                                                                     \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col_)) * size_t(KG) + size_t((G0_) + b_); \
      (SW0_)[b_ * BN + col_] = WS_GU[ws_off_];                                                        \
      (SW1_)[b_ * BN + col_] = WS_GU[ws_off_ + size_t(INTER) * size_t(KG)];                           \
    }                                                                                                 \
  }

#define TNX_M30_ACC_SET(SXB_, SWB_, ACC_)                                                             \
  do {                                                                                                \
    if (hfull) {                                                                                      \
      _Pragma("clang loop unroll(full)")                                                              \
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                          \
        if (r_c < tile_rows) (ACC_)[i] = float(c0[i]) * ((SXB_)[r_c] * (SWB_)[n_c]);                  \
      }                                                                                               \
    } else {                                                                                          \
      _Pragma("clang loop unroll(full)")                                                              \
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                     \
        if (r_c < tile_rows) (ACC_)[i] = float(c0[i]) * ((SXB_)[r_c] * (SWB_)[n_c]);                  \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M30_ACC_FMA(SXB_, SWB_, ACC_)                                                             \
  do {                                                                                                \
    if (hfull) {                                                                                      \
      _Pragma("clang loop unroll(full)")                                                              \
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                          \
        if (r_c < tile_rows) (ACC_)[i] = metal::fma(float(c0[i]), (SXB_)[r_c] * (SWB_)[n_c], (ACC_)[i]); \
      }                                                                                               \
    } else {                                                                                          \
      _Pragma("clang loop unroll(full)")                                                              \
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                     \
        if (r_c < tile_rows) (ACC_)[i] = metal::fma(float(c0[i]), (SXB_)[r_c] * (SWB_)[n_c], (ACC_)[i]); \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M30_COMPUTE_OT_MASK(MASK_ARR_)                                                            \
  constexpr int N_OT_CH_ = BM / OT_ROWS;                                                              \
  ulong (MASK_ARR_)[N_OT_CH_];                                                                        \
  _Pragma("clang loop unroll(full)")                                                                  \
  for (int h_ = 0; h_ < N_OT_CH_; ++h_) (MASK_ARR_)[h_] = 0ul;                                        \
  if (hfull) {                                                                                        \
    _Pragma("clang loop unroll(full)")                                                                \
    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                            \
      if (r_c < tile_rows) (MASK_ARR_)[r_c / OT_ROWS] |= (1ul << i);                                  \
    }                                                                                                 \
  } else {                                                                                            \
    _Pragma("clang loop unroll(full)")                                                                \
    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                       \
      if (r_c < tile_rows) (MASK_ARR_)[r_c / OT_ROWS] |= (1ul << i);                                  \
    }                                                                                                 \
  }

#define TNX_M30_QUANT_ROW(S_OT_, RB_)                                                                 \
  do {                                                                                                \
    constexpr int EP_IT_ = (OT_ROWS + NSG - 1) / NSG;                                                 \
    for (int r_sub_ = 0; r_sub_ < EP_IT_; ++r_sub_) {                                                 \
      const int lr_ = r_sub_ * NSG + int(sgid);                                                       \
      if (lr_ < OT_ROWS) {                                                                            \
        const int row_ = (RB_) + lr_;                                                                 \
        if (row_ < tile_rows) {                                                                       \
          const int r_g_ = row_start + row_;                                                          \
          const int col0_ = int(lane) * 8;                                                            \
          const uint smask_ = tnx_sign_mask8(size_t(n0) + size_t(col0_));                             \
          float v_[8];                                                                                \
          _Pragma("clang loop unroll(full)")                                                          \
          for (int r_ = 0; r_ < 8; ++r_) {                                                            \
            const float x_ = (S_OT_)[lr_ * 256 + r_ * 32 + int(lane)];                                \
            v_[r_] = ((smask_ >> uint(r_)) & 1u) != 0u ? -x_ : x_;                                    \
          }                                                                                           \
          TNX_FWHT256(v_, 0, lane);                                                                   \
          float t_ = 0.0f;                                                                            \
          _Pragma("clang loop unroll(full)")                                                          \
          for (int r_ = 0; r_ < 8; ++r_) t_ = max(t_, abs(v_[r_]));                                  \
          const float a_ = simd_max(t_);                                                              \
          const float sv_ = hover ? TNX_NAN : max(precise::divide(a_, 127.0f), FLOOR_S);              \
          const float inv_ = precise::divide(1.0f, sv_);                                              \
          char4 q0_, q1_;                                                                             \
          _Pragma("clang loop unroll(full)")                                                          \
          for (int r_ = 0; r_ < 4; ++r_) {                                                            \
            q0_[r_] = char(clamp(rint(v_[r_] * inv_), -127.0f, 127.0f));                              \
            q1_[r_] = char(clamp(rint(v_[4 + r_] * inv_), -127.0f, 127.0f));                          \
          }                                                                                           \
          *(device uint2*)(ACT_Q + size_t(r_g_) * size_t(INTER) + size_t(n0 + col0_)) =               \
              uint2(as_type<uint>(q0_), as_type<uint>(q1_));                                          \
          if (lane == 0u) ACT_S[size_t(ig) * total_rows + size_t(r_g_)] = sv_;                        \
        }                                                                                             \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M30_EPILOGUE_BN256(ACC_ARR_)                                                              \
  do {                                                                                                \
    TNX_M30_COMPUTE_OT_MASK(ot_mask_);                                                                \
    threadgroup float* s_ot_ = (threadgroup float*)smem;                                              \
    for (int h_ = 0; h_ < N_OT_CH_; ++h_) {                                                           \
      const int rb_ = h_ * OT_ROWS;                                                                   \
      if (rb_ >= tile_rows) break;                                                                    \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      _Pragma("clang loop unroll(full)")                                                              \
      TNX_FOR_HELD_IN(ot_mask_[h_], CAP, c0, i, r_c, n_c) {                                           \
        s_ot_[(r_c - rb_) * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (ACC_ARR_)[i];                   \
      }                                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      TNX_M30_QUANT_ROW(s_ot_, rb_);                                                                  \
    }                                                                                                 \
  } while (0)

#define TNX_M30_EPILOGUE_BN128(LO_ARR_, HI_ARR_)                                                      \
  do {                                                                                                \
    TNX_M30_COMPUTE_OT_MASK(ot_mask_);                                                                \
    threadgroup float* s_ot_ = (threadgroup float*)smem;                                              \
    for (int h_ = 0; h_ < N_OT_CH_; ++h_) {                                                           \
      const int rb_ = h_ * OT_ROWS;                                                                   \
      if (rb_ >= tile_rows) break;                                                                    \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      _Pragma("clang loop unroll(full)")                                                              \
      TNX_FOR_HELD_IN(ot_mask_[h_], CAP, c0, i, r_c, n_c) {                                           \
        const int lr_ = r_c - rb_;                                                                    \
        const int c1_ = 128 + n_c;                                                                    \
        s_ot_[lr_ * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (LO_ARR_)[i];                            \
        s_ot_[lr_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = (HI_ARR_)[i];                            \
      }                                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      TNX_M30_QUANT_ROW(s_ot_, rb_);                                                                  \
    }                                                                                                 \
  } while (0)

if constexpr (HALF_REG != 0) {
  threadgroup bfloat* s_gate = (threadgroup bfloat*)smem;
  threadgroup float* hr_sx = SHARE_SC_AND_GATE ? (threadgroup float*)(smem + GATE_BYTES) : (threadgroup float*)smem;
  threadgroup float* hr_sw = hr_sx + SG_B * BM;
  if constexpr (BN == 256) {
    float acc[CAP];
    const size_t wg_off = size_t(n0) * size_t(K);
    const size_t wu_off = size_t(INTER + n0) * size_t(K);
    mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      TNX_M30_LOAD_XS(hr_sx, g0, cnt);
      TNX_M30_LOAD_WS_1(n0, 0, hr_sw, g0, cnt);
      auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
      auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
      op_m.run(sa0, sbg0, c0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (g0 == 0) {
        TNX_M30_ACC_SET(hr_sx, hr_sw, acc);
      } else {
        TNX_M30_ACC_FMA(hr_sx, hr_sw, acc);
      }
      for (int b = 1; b < cnt; ++b) {
        const int g = g0 + b;
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa, sbg, c0);
        TNX_M30_ACC_FMA(hr_sx + b * BM, hr_sw + b * BN, acc);
      }
    }
    if constexpr (!SHARE_SC_AND_GATE) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
        if (r_c < tile_rows) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
        if (r_c < tile_rows) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (SHARE_SC_AND_GATE) {
      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          TNX_M30_LOAD_XS(hr_sx, g0, cnt);
        }
        TNX_M30_LOAD_WS_1(n0, INTER, hr_sw, g0, cnt);
        auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
        auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0, sbu0, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g0 == 0) {
          TNX_M30_ACC_SET(hr_sx, hr_sw, acc);
        } else {
          TNX_M30_ACC_FMA(hr_sx, hr_sw, acc);
        }
        for (int b = 1; b < cnt; ++b) {
          const int g = g0 + b;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbu, c0);
          TNX_M30_ACC_FMA(hr_sx + b * BM, hr_sw + b * BN, acc);
        }
      }
    } else {
      const size_t wsu_base = (size_t(ex) * size_t(2 * INTER) + size_t(INTER + n0)) * size_t(KG);
      for (int g = 0; g < KG; ++g) {
        const size_t xs_g_off = size_t(g) * xs_rows + size_t(row_start);
        const size_t wsu_g_off = wsu_base + size_t(g);
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa, sbu, c0);
        if (g == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
              if (r_c < tile_rows) acc[i] = float(c0[i]) * (XS[xs_g_off + size_t(r_c)] * WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
              if (r_c < tile_rows) acc[i] = float(c0[i]) * (XS[xs_g_off + size_t(r_c)] * WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)]);
            }
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
              if (r_c < tile_rows) acc[i] = metal::fma(float(c0[i]), XS[xs_g_off + size_t(r_c)] * WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)], acc[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
              if (r_c < tile_rows) acc[i] = metal::fma(float(c0[i]), XS[xs_g_off + size_t(r_c)] * WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)], acc[i]);
            }
          }
        }
      }
    }

    if (hfull) {
      #pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
        if (r_c < tile_rows) {
          const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
          acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
        }
      }
    } else {
      #pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
        if (r_c < tile_rows) {
          const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
          acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
        }
      }
    }
    TNX_M30_EPILOGUE_BN256(acc);
  } else {
    // BN == 128, HALF_REG == 1
    float sw0_reg[CAP];
    float acc[CAP];
    if constexpr (SG_B == KG) {
      TNX_M30_LOAD_XS(hr_sx, 0, KG);
    }
    #pragma clang loop unroll(full)
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
      const int col_base = n0 + half_idx * BN;
      const size_t wg_off = size_t(col_base) * size_t(K);
      const size_t wu_off = size_t(INTER + col_base) * size_t(K);
      mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          TNX_M30_LOAD_XS(hr_sx, g0, cnt);
        }
        TNX_M30_LOAD_WS_1(col_base, 0, hr_sw, g0, cnt);
        auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
        auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0, sbg0, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g0 == 0) {
          TNX_M30_ACC_SET(hr_sx, hr_sw, acc);
        } else {
          TNX_M30_ACC_FMA(hr_sx, hr_sw, acc);
        }
        for (int b = 1; b < cnt; ++b) {
          const int g = g0 + b;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbg, c0);
          TNX_M30_ACC_FMA(hr_sx + b * BM, hr_sw + b * BN, acc);
        }
      }
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
          if (r_c < tile_rows) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
          if (r_c < tile_rows) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          TNX_M30_LOAD_XS(hr_sx, g0, cnt);
        }
        TNX_M30_LOAD_WS_1(col_base, INTER, hr_sw, g0, cnt);
        auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
        auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0, sbu0, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g0 == 0) {
          TNX_M30_ACC_SET(hr_sx, hr_sw, acc);
        } else {
          TNX_M30_ACC_FMA(hr_sx, hr_sw, acc);
        }
        for (int b = 1; b < cnt; ++b) {
          const int g = g0 + b;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbu, c0);
          TNX_M30_ACC_FMA(hr_sx + b * BM, hr_sw + b * BN, acc);
        }
      }

      if (half_idx == 0) {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
            if (r_c < tile_rows) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              sw0_reg[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
            if (r_c < tile_rows) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              sw0_reg[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          }
        }
      } else {
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
            if (r_c < tile_rows) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          }
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
            if (r_c < tile_rows) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          }
        }
        TNX_M30_EPILOGUE_BN128(sw0_reg, acc);
      }
    }
  }
} else {
  threadgroup float* sx = (threadgroup float*)smem;
  threadgroup float* sw0 = sx + SG_B * BM;
  threadgroup float* sw1 = sw0 + SG_B * BN;
  if constexpr (BN == 256) {
    float acc_g[CAP], acc_u[CAP];
    const size_t wg_off = size_t(n0) * size_t(K);
    const size_t wu_off = size_t(INTER + n0) * size_t(K);
    mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      TNX_M30_LOAD_XS(sx, g0, cnt);
      TNX_M30_LOAD_WS_PAIR(n0, sw0, sw1, g0, cnt);
      auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
      auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
      op_m.run(sa0, sbg0, c0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (g0 == 0) {
        TNX_M30_ACC_SET(sx, sw0, acc_g);
      } else {
        TNX_M30_ACC_FMA(sx, sw0, acc_g);
      }
      auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
      op_m.run(sa0, sbu0, c0);
      if (g0 == 0) {
        TNX_M30_ACC_SET(sx, sw1, acc_u);
      } else {
        TNX_M30_ACC_FMA(sx, sw1, acc_u);
      }
      for (int b = 1; b < cnt; ++b) {
        const int g = g0 + b;
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa, sbg, c0);
        TNX_M30_ACC_FMA(sx + b * BM, sw0 + b * BN, acc_g);
        auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa, sbu, c0);
        TNX_M30_ACC_FMA(sx + b * BM, sw1 + b * BN, acc_u);
      }
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const float gv = acc_g[i];
      acc_g[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[i]);
    }
    TNX_M30_EPILOGUE_BN256(acc_g);
  } else {
    // BN == 128, HALF_REG == 0
    float sw0_reg[CAP];
    if constexpr (SG_B == KG) {
      TNX_M30_LOAD_XS(sx, 0, KG);
    }
    #pragma clang loop unroll(full)
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
      const int col_base = n0 + half_idx * BN;
      const size_t wg_off = size_t(col_base) * size_t(K);
      const size_t wu_off = size_t(INTER + col_base) * size_t(K);
      mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
      float acc_g[CAP], acc_u[CAP];

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        if (SG_B < KG) {
          TNX_M30_LOAD_XS(sx, g0, cnt);
        }
        TNX_M30_LOAD_WS_PAIR(col_base, sw0, sw1, g0, cnt);
        auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
        auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0, sbg0, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g0 == 0) {
          TNX_M30_ACC_SET(sx, sw0, acc_g);
        } else {
          TNX_M30_ACC_FMA(sx, sw0, acc_g);
        }
        auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0, sbu0, c0);
        if (g0 == 0) {
          TNX_M30_ACC_SET(sx, sw1, acc_u);
        } else {
          TNX_M30_ACC_FMA(sx, sw1, acc_u);
        }
        for (int b = 1; b < cnt; ++b) {
          const int g = g0 + b;
          auto sa = tX.template slice<FG, BM>(g * FG, 0);
          auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbg, c0);
          TNX_M30_ACC_FMA(sx + b * BM, sw0 + b * BN, acc_g);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbu, c0);
          TNX_M30_ACC_FMA(sx + b * BM, sw1 + b * BN, acc_u);
        }
      }

      if (half_idx == 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float gv = acc_g[i];
          sw0_reg[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
          const float gv = acc_g[i];
          acc_g[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[i]);
        }
        TNX_M30_EPILOGUE_BN128(sw0_reg, acc_g);
      }
    }
  }
}
#undef TNX_M30_LOAD_XS
#undef TNX_M30_LOAD_WS_1
#undef TNX_M30_LOAD_WS_PAIR
#undef TNX_M30_ACC_SET
#undef TNX_M30_ACC_FMA
#undef TNX_M30_COMPUTE_OT_MASK
#undef TNX_M30_QUANT_ROW
#undef TNX_M30_EPILOGUE_BN256
#undef TNX_M30_EPILOGUE_BN128

#elif FUSED_MOE_MODE == 31

// Weight-resident multi-tile Stage-1 prefill NAX GEMM + SwiGLU + splitmix64 + H=256 FWHT + INT8-F quant
// (TNX_MOE_S1_RESIDENT=1). Consumes expert-aligned chunks CTILES [max_chunks * 4] = uint4(row0, ex, chunk_rows, 0),
// batching BATCH_T BM_T-row sub-tiles simultaneously in the K-loop so W_GU stays resident in L1/L2 across tiles.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int SG_B = KG < SG_B_MAX ? KG : SG_B_MAX;
constexpr int OT_ROWS = OT_ROWS_T;
constexpr int BATCH = BATCH_T;
constexpr int GATE_BYTES = (HALF_REG != 0) ? (BM * BN * 2) : 0;
constexpr bool SHARE_SC_AND_GATE = (HALF_REG != 0) && (GATE_BYTES < 32768);
constexpr int SC_BYTES = (HALF_REG != 0)
    ? ((SHARE_SC_AND_GATE ? GATE_BYTES : 0) + SG_B * (BM + BN) * 4)
    : (SG_B * (BATCH * BM + 2 * BN) * 4);
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int BODY_BYTES_RAW = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;
constexpr int SMEM = (HALF_REG != 0 && GATE_BYTES > BODY_BYTES_RAW) ? GATE_BYTES : BODY_BYTES_RAW;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid Stage-1 resident shapes");
static_assert(BM == 32 || BM == 64, "Stage-1 resident BM_T must be 32 or 64");
static_assert(BN == 128 || BN == 256, "Stage-1 resident BN_T must be 128 or 256");
static_assert(NSG == 8 || NSG == 16, "Stage-1 resident NSG_T must be 8 or 16");
static_assert(OT_ROWS == 8 || OT_ROWS == 16, "Stage-1 resident OT_ROWS_T must be 8 or 16");
static_assert((BM % OT_ROWS) == 0, "Stage-1 resident BM_T must be a multiple of OT_ROWS_T");
static_assert(BATCH == 1 || (HALF_REG == 0 && ((BATCH == 2 && CAP <= 32) || (BATCH == 4 && CAP <= 16))), "invalid Stage-1 resident BATCH_T");
static_assert(SMEM <= ((HALF_REG != 0) ? 32768 : 16384), "Stage-1 resident SMEM exceeds limit");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint cc = CTCOUNT[0];
const uint nb_i = uint(INTER / 256);
const uint c_idx = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint ig = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
if (cc == 0u || ig >= nb_i || c_idx >= cc) return;

const uint4 cd = ((const device uint4*)CTILES)[c_idx];
const int chunk_row0 = int(cd.x);
const uint ex = cd.y;
const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
const int chunk_rows = int(cd.z);
if (chunk_rows <= 0) return;

const int n0 = int(ig) * 256;
const size_t total_rows = size_t(XQ_shape[0]);
const size_t xs_rows = size_t(XS_shape[1]);

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tX_chunk(
    (device int8_t*)XQ + size_t(chunk_row0) * size_t(K),
    dextents<int32_t, 2>(K, chunk_rows),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto c0 = op_m.template get_destination_cooperative_tensor<
    decltype(tX_chunk.template slice<FG, BM>(0, 0)),
    decltype(mat_i8_t(TNX_S1_W_TYPE_PTR, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K})).template slice<FG, BN>(0, 0)), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

#define TNX_M31_LOAD_XS(DST_, RS_, TR_, G0_, CNT_)                                                    \
  for (int i_ = int(tid); i_ < (CNT_) * BM; i_ += NT) {                                              \
    const int b_ = i_ / BM;                                                                           \
    const int r_ = i_ % BM;                                                                           \
    (DST_)[b_ * BM + r_] = XS[size_t((G0_) + b_) * xs_rows + size_t((RS_) + min(r_, (TR_) - 1))];     \
  }

#define TNX_M31_LOAD_WS_1(COL_BASE_, ROW_HALF_OFF_, DST_, G0_, CNT_)                                  \
  if (SG_B == 8 && (KG % 8) == 0 && (2 * BN) <= NT && (CNT_) == 8) {                                 \
    if (int(tid) < 2 * BN) {                                                                          \
      const int col_ = int(tid) % BN;                                                                 \
      const int hg_ = int(tid) / BN;                                                                  \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_) + hg_ * 4); \
      const float4 v_ = *(const device float4*)(WS_GU + ws_off_);                                     \
      const int b0_ = hg_ * 4;                                                                        \
      (DST_)[b0_ * BN + col_] = v_.x;                                                                 \
      (DST_)[(b0_ + 1) * BN + col_] = v_.y;                                                           \
      (DST_)[(b0_ + 2) * BN + col_] = v_.z;                                                           \
      (DST_)[(b0_ + 3) * BN + col_] = v_.w;                                                           \
    }                                                                                                 \
  } else if (SG_B == 8 && (KG % 8) == 0 && BN <= NT && (CNT_) == 8) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v0_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      const float4 v1_ = *(const device float4*)(WS_GU + ws_off_ + 4u);                               \
      (DST_)[0 * BN + col_] = v0_.x; (DST_)[1 * BN + col_] = v0_.y;                                   \
      (DST_)[2 * BN + col_] = v0_.z; (DST_)[3 * BN + col_] = v0_.w;                                   \
      (DST_)[4 * BN + col_] = v1_.x; (DST_)[5 * BN + col_] = v1_.y;                                   \
      (DST_)[6 * BN + col_] = v1_.z; (DST_)[7 * BN + col_] = v1_.w;                                   \
    }                                                                                                 \
  } else if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && (CNT_) == 4) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v0_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      (DST_)[0 * BN + col_] = v0_.x; (DST_)[1 * BN + col_] = v0_.y;                                   \
      (DST_)[2 * BN + col_] = v0_.z; (DST_)[3 * BN + col_] = v0_.w;                                   \
    }                                                                                                 \
  } else {                                                                                            \
    for (int i_ = int(tid); i_ < (CNT_) * BN; i_ += NT) {                                             \
      const int col_ = i_ / (CNT_);                                                                   \
      const int b_ = i_ % (CNT_);                                                                     \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_) + b_); \
      (DST_)[b_ * BN + col_] = WS_GU[ws_off_];                                                        \
    }                                                                                                 \
  }

#define TNX_M31_LOAD_WS_PAIR(COL_BASE_, SW0_, SW1_, G0_, CNT_)                                        \
  if (SG_B == 8 && (KG % 8) == 0 && (2 * BN) <= NT && (CNT_) == 8) {                                  \
    if (int(tid) < 2 * BN) {                                                                          \
      const int col_ = int(tid) % BN;                                                                 \
      const int is_up_ = int(tid) / BN;                                                               \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t(is_up_ * INTER + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v0_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      const float4 v1_ = *(const device float4*)(WS_GU + ws_off_ + 4u);                               \
      threadgroup float* dst_ = (is_up_ != 0) ? (SW1_) : (SW0_);                                      \
      dst_[0 * BN + col_] = v0_.x; dst_[1 * BN + col_] = v0_.y;                                       \
      dst_[2 * BN + col_] = v0_.z; dst_[3 * BN + col_] = v0_.w;                                       \
      dst_[4 * BN + col_] = v1_.x; dst_[5 * BN + col_] = v1_.y;                                       \
      dst_[6 * BN + col_] = v1_.z; dst_[7 * BN + col_] = v1_.w;                                       \
    }                                                                                                 \
  } else if (SG_B == 8 && (KG % 8) == 0 && BN <= NT && (CNT_) == 8) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 vg0_ = *(const device float4*)(WS_GU + ws_off_);                                   \
      const float4 vg1_ = *(const device float4*)(WS_GU + ws_off_ + 4u);                              \
      const float4 vu0_ = *(const device float4*)(WS_GU + ws_off_ + size_t(INTER) * size_t(KG));      \
      const float4 vu1_ = *(const device float4*)(WS_GU + ws_off_ + size_t(INTER) * size_t(KG) + 4u); \
      (SW0_)[0 * BN + col_] = vg0_.x; (SW0_)[1 * BN + col_] = vg0_.y;                                 \
      (SW0_)[2 * BN + col_] = vg0_.z; (SW0_)[3 * BN + col_] = vg0_.w;                                 \
      (SW0_)[4 * BN + col_] = vg1_.x; (SW0_)[5 * BN + col_] = vg1_.y;                                 \
      (SW0_)[6 * BN + col_] = vg1_.z; (SW0_)[7 * BN + col_] = vg1_.w;                                 \
      (SW1_)[0 * BN + col_] = vu0_.x; (SW1_)[1 * BN + col_] = vu0_.y;                                 \
      (SW1_)[2 * BN + col_] = vu0_.z; (SW1_)[3 * BN + col_] = vu0_.w;                                 \
      (SW1_)[4 * BN + col_] = vu1_.x; (SW1_)[5 * BN + col_] = vu1_.y;                                 \
      (SW1_)[6 * BN + col_] = vu1_.z; (SW1_)[7 * BN + col_] = vu1_.w;                                 \
    }                                                                                                 \
  } else if (SG_B == 4 && (KG % 4) == 0 && (2 * BN) <= NT && (CNT_) == 4) {                           \
    if (int(tid) < 2 * BN) {                                                                          \
      const int col_ = int(tid) % BN;                                                                 \
      const int is_up_ = int(tid) / BN;                                                               \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t(is_up_ * INTER + (COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 v_ = *(const device float4*)(WS_GU + ws_off_);                                     \
      threadgroup float* dst_ = (is_up_ != 0) ? (SW1_) : (SW0_);                                      \
      dst_[0 * BN + col_] = v_.x; dst_[1 * BN + col_] = v_.y;                                         \
      dst_[2 * BN + col_] = v_.z; dst_[3 * BN + col_] = v_.w;                                         \
    }                                                                                                 \
  } else if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && (CNT_) == 4) {                                \
    if (int(tid) < BN) {                                                                              \
      const int col_ = int(tid);                                                                      \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col_)) * size_t(KG) + size_t((G0_)); \
      const float4 vg_ = *(const device float4*)(WS_GU + ws_off_);                                    \
      const float4 vu_ = *(const device float4*)(WS_GU + ws_off_ + size_t(INTER) * size_t(KG));       \
      (SW0_)[0 * BN + col_] = vg_.x; (SW0_)[1 * BN + col_] = vg_.y;                                   \
      (SW0_)[2 * BN + col_] = vg_.z; (SW0_)[3 * BN + col_] = vg_.w;                                   \
      (SW1_)[0 * BN + col_] = vu_.x; (SW1_)[1 * BN + col_] = vu_.y;                                   \
      (SW1_)[2 * BN + col_] = vu_.z; (SW1_)[3 * BN + col_] = vu_.w;                                   \
    }                                                                                                 \
  } else {                                                                                            \
    for (int i_ = int(tid); i_ < (CNT_) * BN; i_ += NT) {                                             \
      const int col_ = i_ / (CNT_);                                                                   \
      const int b_ = i_ % (CNT_);                                                                     \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t((COL_BASE_) + col_)) * size_t(KG) + size_t((G0_) + b_); \
      (SW0_)[b_ * BN + col_] = WS_GU[ws_off_];                                                        \
      (SW1_)[b_ * BN + col_] = WS_GU[ws_off_ + size_t(INTER) * size_t(KG)];                           \
    }                                                                                                 \
  }

#define TNX_M31_ACC_FOLD(IS_FIRST_, SXB_, SWB_, ACC_)                                                 \
  do {                                                                                                \
    if (IS_FIRST_) {                                                                                  \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) (ACC_)[i] = float(c0[i]) * ((SXB_)[r_c] * (SWB_)[n_c]); \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) (ACC_)[i] = float(c0[i]) * ((SXB_)[r_c] * (SWB_)[n_c]); \
      }                                                                                               \
    } else {                                                                                          \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) (ACC_)[i] = metal::fma(float(c0[i]), (SXB_)[r_c] * (SWB_)[n_c], (ACC_)[i]); \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) (ACC_)[i] = metal::fma(float(c0[i]), (SXB_)[r_c] * (SWB_)[n_c], (ACC_)[i]); \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M31_QUANT_ROW(S_OT_, ROW_S_, T_ROWS_, RB_)                                                \
  do {                                                                                                \
    constexpr int EP_IT_ = (OT_ROWS + NSG - 1) / NSG;                                                 \
    for (int r_sub_ = 0; r_sub_ < EP_IT_; ++r_sub_) {                                                 \
      const int lr_ = r_sub_ * NSG + int(sgid);                                                       \
      if (lr_ < OT_ROWS) {                                                                            \
        const int row_ = (RB_) + lr_;                                                                 \
        if (row_ < (T_ROWS_)) {                                                                       \
          const int r_g_ = (ROW_S_) + row_;                                                           \
          const int col0_ = int(lane) * 8;                                                            \
          const uint smask_ = tnx_sign_mask8(size_t(n0) + size_t(col0_));                             \
          float v_[8];                                                                                \
          _Pragma("clang loop unroll(full)")                                                          \
          for (int r_ = 0; r_ < 8; ++r_) {                                                            \
            const float x_ = (S_OT_)[lr_ * 256 + r_ * 32 + int(lane)];                                \
            v_[r_] = ((smask_ >> uint(r_)) & 1u) != 0u ? -x_ : x_;                                    \
          }                                                                                           \
          TNX_FWHT256(v_, 0, lane);                                                                   \
          float t_ = 0.0f;                                                                            \
          _Pragma("clang loop unroll(full)")                                                          \
          for (int r_ = 0; r_ < 8; ++r_) t_ = max(t_, abs(v_[r_]));                                  \
          const float a_ = simd_max(t_);                                                              \
          const float sv_ = hover ? TNX_NAN : max(precise::divide(a_, 127.0f), FLOOR_S);              \
          const float inv_ = precise::divide(1.0f, sv_);                                              \
          char4 q0_, q1_;                                                                             \
          _Pragma("clang loop unroll(full)")                                                          \
          for (int r_ = 0; r_ < 4; ++r_) {                                                            \
            q0_[r_] = char(clamp(rint(v_[r_] * inv_), -127.0f, 127.0f));                              \
            q1_[r_] = char(clamp(rint(v_[4 + r_] * inv_), -127.0f, 127.0f));                          \
          }                                                                                           \
          *(device uint2*)(ACT_Q + size_t(r_g_) * size_t(INTER) + size_t(n0 + col0_)) =               \
              uint2(as_type<uint>(q0_), as_type<uint>(q1_));                                          \
          if (lane == 0u) ACT_S[size_t(ig) * total_rows + size_t(r_g_)] = sv_;                        \
        }                                                                                             \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

#define TNX_M31_EPILOGUE_BN256(ROW_S_, T_ROWS_, ACC_ARR_)                                             \
  do {                                                                                                \
    threadgroup float* s_ot_ = (threadgroup float*)smem;                                              \
    for (int rb_ = 0; rb_ < BM; rb_ += OT_ROWS) {                                                     \
      if (rb_ >= (T_ROWS_)) break;                                                                    \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                        \
          const int lr_ = r_c - rb_;                                                                  \
          if (lr_ >= 0 && lr_ < OT_ROWS) {                                                            \
            s_ot_[lr_ * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (ACC_ARR_)[i];                       \
          }                                                                                           \
        }                                                                                             \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                   \
          const int lr_ = r_c - rb_;                                                                  \
          if (lr_ >= 0 && lr_ < OT_ROWS) {                                                            \
            s_ot_[lr_ * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (ACC_ARR_)[i];                       \
          }                                                                                           \
        }                                                                                             \
      }                                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      TNX_M31_QUANT_ROW(s_ot_, (ROW_S_), (T_ROWS_), rb_);                                             \
    }                                                                                                 \
  } while (0)

#define TNX_M31_EPILOGUE_BN128(ROW_S_, T_ROWS_, LO_ARR_, HI_ARR_)                                     \
  do {                                                                                                \
    threadgroup float* s_ot_ = (threadgroup float*)smem;                                              \
    for (int rb_ = 0; rb_ < BM; rb_ += OT_ROWS) {                                                     \
      if (rb_ >= (T_ROWS_)) break;                                                                    \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      if (hfull) {                                                                                    \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                                                        \
          const int lr_ = r_c - rb_;                                                                  \
          if (lr_ >= 0 && lr_ < OT_ROWS) {                                                            \
            const int c1_ = 128 + n_c;                                                                \
            s_ot_[lr_ * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (LO_ARR_)[i];                        \
            s_ot_[lr_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = (HI_ARR_)[i];                        \
          }                                                                                           \
        }                                                                                             \
      } else {                                                                                        \
        _Pragma("clang loop unroll(full)")                                                            \
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                                                   \
          const int lr_ = r_c - rb_;                                                                  \
          if (lr_ >= 0 && lr_ < OT_ROWS) {                                                            \
            const int c1_ = 128 + n_c;                                                                \
            s_ot_[lr_ * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = (LO_ARR_)[i];                        \
            s_ot_[lr_ * 256 + (((c1_ & 7) << 5) | (c1_ >> 3))] = (HI_ARR_)[i];                        \
          }                                                                                           \
        }                                                                                             \
      }                                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
      TNX_M31_QUANT_ROW(s_ot_, (ROW_S_), (T_ROWS_), rb_);                                             \
    }                                                                                                 \
  } while (0)

if constexpr (HALF_REG != 0) {
  threadgroup bfloat* s_gate = (threadgroup bfloat*)smem;
  threadgroup float* hr_sx = SHARE_SC_AND_GATE ? (threadgroup float*)(smem + GATE_BYTES) : (threadgroup float*)smem;
  threadgroup float* hr_sw = hr_sx + SG_B * BM;
  if constexpr (BN == 256) {
    float acc[CAP];
    const size_t wg_off = size_t(n0) * size_t(K);
    const size_t wu_off = size_t(INTER + n0) * size_t(K);
    mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

    for (int row_off = 0; row_off < chunk_rows; row_off += BM) {
      if (row_off > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int rs = chunk_row0 + row_off;
      const int tr = min(BM, chunk_rows - row_off);

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        TNX_M31_LOAD_XS(hr_sx, rs, tr, g0, cnt);
        TNX_M31_LOAD_WS_1(n0, 0, hr_sw, g0, cnt);
        auto sa0 = tX_chunk.template slice<FG, BM>(g0 * FG, row_off);
        auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
        op_m.run(sa0, sbg0, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TNX_M31_ACC_FOLD(g0 == 0, hr_sx, hr_sw, acc);
        for (int b = 1; b < cnt; ++b) {
          const int g = g0 + b;
          auto sa = tX_chunk.template slice<FG, BM>(g * FG, row_off);
          auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbg, c0);
          TNX_M31_ACC_FOLD(false, hr_sx + b * BM, hr_sw + b * BN, acc);
        }
      }
      if constexpr (!SHARE_SC_AND_GATE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (SHARE_SC_AND_GATE) {
        for (int g0 = 0; g0 < KG; g0 += SG_B) {
          if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          const int cnt = min(SG_B, KG - g0);
          if (SG_B < KG) {
            TNX_M31_LOAD_XS(hr_sx, rs, tr, g0, cnt);
          }
          TNX_M31_LOAD_WS_1(n0, INTER, hr_sw, g0, cnt);
          auto sa0 = tX_chunk.template slice<FG, BM>(g0 * FG, row_off);
          auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
          op_m.run(sa0, sbu0, c0);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          TNX_M31_ACC_FOLD(g0 == 0, hr_sx, hr_sw, acc);
          for (int b = 1; b < cnt; ++b) {
            const int g = g0 + b;
            auto sa = tX_chunk.template slice<FG, BM>(g * FG, row_off);
            auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
            op_m.run(sa, sbu, c0);
            TNX_M31_ACC_FOLD(false, hr_sx + b * BM, hr_sw + b * BN, acc);
          }
        }
      } else {
        const size_t wsu_base = (size_t(ex) * size_t(2 * INTER) + size_t(INTER + n0)) * size_t(KG);
        for (int g = 0; g < KG; ++g) {
          const size_t xs_g_off = size_t(g) * xs_rows + size_t(rs);
          const size_t wsu_g_off = wsu_base + size_t(g);
          auto sa = tX_chunk.template slice<FG, BM>(g * FG, row_off);
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          op_m.run(sa, sbu, c0);
          if (g == 0) {
            if (hfull) {
              #pragma clang loop unroll(full)
              TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                const float xs_r = XS[xs_g_off + size_t(min(r_c, tr - 1))];
                const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
                acc[i] = float(c0[i]) * (xs_r * ws_r);
              }
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                const float xs_r = XS[xs_g_off + size_t(min(r_c, tr - 1))];
                const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
                acc[i] = float(c0[i]) * (xs_r * ws_r);
              }
            }
          } else {
            if (hfull) {
              #pragma clang loop unroll(full)
              TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                const float xs_r = XS[xs_g_off + size_t(min(r_c, tr - 1))];
                const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
                acc[i] = metal::fma(float(c0[i]), xs_r * ws_r, acc[i]);
              }
            } else {
              #pragma clang loop unroll(full)
              TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                const float xs_r = XS[xs_g_off + size_t(min(r_c, tr - 1))];
                const float ws_r = WS_GU[wsu_g_off + size_t(n_c) * size_t(KG)];
                acc[i] = metal::fma(float(c0[i]), xs_r * ws_r, acc[i]);
              }
            }
          }
        }
      }

      if (hfull) {
        #pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
          const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
          acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
        }
      } else {
        #pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
          const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
          acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
        }
      }
      TNX_M31_EPILOGUE_BN256(rs, tr, acc);
    }
  } else {
    // BN == 128, HALF_REG == 1
    float sw0_reg[CAP];
    float acc[CAP];
    for (int row_off = 0; row_off < chunk_rows; row_off += BM) {
      if (row_off > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int rs = chunk_row0 + row_off;
      const int tr = min(BM, chunk_rows - row_off);

      #pragma clang loop unroll(full)
      for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int col_base = n0 + half_idx * BN;
        const size_t wg_off = size_t(col_base) * size_t(K);
        const size_t wu_off = size_t(INTER + col_base) * size_t(K);
        mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
        mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

        for (int g0 = 0; g0 < KG; g0 += SG_B) {
          if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          const int cnt = min(SG_B, KG - g0);
          if (SG_B < KG || half_idx == 0) {
            TNX_M31_LOAD_XS(hr_sx, rs, tr, g0, cnt);
          }
          TNX_M31_LOAD_WS_1(col_base, 0, hr_sw, g0, cnt);
          auto sa0 = tX_chunk.template slice<FG, BM>(g0 * FG, row_off);
          auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
          op_m.run(sa0, sbg0, c0);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          TNX_M31_ACC_FOLD(g0 == 0, hr_sx, hr_sw, acc);
          for (int b = 1; b < cnt; ++b) {
            const int g = g0 + b;
            auto sa = tX_chunk.template slice<FG, BM>(g * FG, row_off);
            auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
            op_m.run(sa, sbg, c0);
            TNX_M31_ACC_FOLD(false, hr_sx + b * BM, hr_sw + b * BN, acc);
          }
        }
        if (hfull) {
          #pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
        } else {
          #pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g0 = 0; g0 < KG; g0 += SG_B) {
          if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          const int cnt = min(SG_B, KG - g0);
          if (SG_B < KG) {
            TNX_M31_LOAD_XS(hr_sx, rs, tr, g0, cnt);
          }
          TNX_M31_LOAD_WS_1(col_base, INTER, hr_sw, g0, cnt);
          auto sa0 = tX_chunk.template slice<FG, BM>(g0 * FG, row_off);
          auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
          op_m.run(sa0, sbu0, c0);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          TNX_M31_ACC_FOLD(g0 == 0, hr_sx, hr_sw, acc);
          for (int b = 1; b < cnt; ++b) {
            const int g = g0 + b;
            auto sa = tX_chunk.template slice<FG, BM>(g * FG, row_off);
            auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
            op_m.run(sa, sbu, c0);
            TNX_M31_ACC_FOLD(false, hr_sx + b * BM, hr_sw + b * BN, acc);
          }
        }

        if (half_idx == 0) {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              sw0_reg[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              sw0_reg[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          }
        } else {
          if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
              const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
              acc[i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i]);
            }
          }
          TNX_M31_EPILOGUE_BN128(rs, tr, sw0_reg, acc);
        }
      }
    }
  }
} else {
  threadgroup float* sx = (threadgroup float*)smem;
  threadgroup float* sw0 = sx + BATCH * SG_B * BM;
  threadgroup float* sw1 = sw0 + SG_B * BN;

  if constexpr (BN == 256) {
    float acc_g[BATCH][CAP];
    float acc_u[BATCH][CAP];
    const size_t wg_off = size_t(n0) * size_t(K);
    const size_t wu_off = size_t(INTER + n0) * size_t(K);
    mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

    for (int row_off = 0; row_off < chunk_rows; row_off += BATCH * BM) {
      if (row_off > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      int b_rows[BATCH];
      #pragma clang loop unroll(full)
      for (int p = 0; p < BATCH; ++p) {
        b_rows[p] = min(BM, max(0, chunk_rows - (row_off + p * BM)));
      }

      for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        #pragma clang loop unroll(full)
        for (int p = 0; p < BATCH; ++p) {
          if (b_rows[p] > 0) {
            TNX_M31_LOAD_XS(sx + p * SG_B * BM, chunk_row0 + row_off + p * BM, b_rows[p], g0, cnt);
          }
        }
        TNX_M31_LOAD_WS_PAIR(n0, sw0, sw1, g0, cnt);
        auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
        {
          auto sa0 = tX_chunk.template slice<FG, BM>(g0 * FG, row_off);
          op_m.run(sa0, sbg0, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TNX_M31_ACC_FOLD(g0 == 0, sx, sw0, acc_g[0]);
        #pragma clang loop unroll(full)
        for (int p = 1; p < BATCH; ++p) {
          if (b_rows[p] > 0) {
            auto sap = tX_chunk.template slice<FG, BM>(g0 * FG, row_off + p * BM);
            op_m.run(sap, sbg0, c0);
            TNX_M31_ACC_FOLD(g0 == 0, sx + p * SG_B * BM, sw0, acc_g[p]);
          }
        }
        auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
        #pragma clang loop unroll(full)
        for (int p = 0; p < BATCH; ++p) {
          if (b_rows[p] > 0) {
            auto sap = tX_chunk.template slice<FG, BM>(g0 * FG, row_off + p * BM);
            op_m.run(sap, sbu0, c0);
            TNX_M31_ACC_FOLD(g0 == 0, sx + p * SG_B * BM, sw1, acc_u[p]);
          }
        }

        for (int b = 1; b < cnt; ++b) {
          const int g = g0 + b;
          auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
          #pragma clang loop unroll(full)
          for (int p = 0; p < BATCH; ++p) {
            if (b_rows[p] > 0) {
              auto sap = tX_chunk.template slice<FG, BM>(g * FG, row_off + p * BM);
              op_m.run(sap, sbg, c0);
              TNX_M31_ACC_FOLD(false, sx + p * SG_B * BM + b * BM, sw0 + b * BN, acc_g[p]);
            }
          }
          auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
          #pragma clang loop unroll(full)
          for (int p = 0; p < BATCH; ++p) {
            if (b_rows[p] > 0) {
              auto sap = tX_chunk.template slice<FG, BM>(g * FG, row_off + p * BM);
              op_m.run(sap, sbu, c0);
              TNX_M31_ACC_FOLD(false, sx + p * SG_B * BM + b * BM, sw1 + b * BN, acc_u[p]);
            }
          }
        }
      }

      #pragma clang loop unroll(full)
      for (int p = 0; p < BATCH; ++p) {
        if (b_rows[p] > 0) {
          #pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            const float gv = acc_g[p][i];
            acc_g[p][i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[p][i]);
          }
          TNX_M31_EPILOGUE_BN256(chunk_row0 + row_off + p * BM, b_rows[p], acc_g[p]);
        }
      }
    }
  } else {
    // BN == 128, HALF_REG == 0
    float sw0_reg[BATCH][CAP];
    float acc_g[BATCH][CAP];
    float acc_u[BATCH][CAP];

    for (int row_off = 0; row_off < chunk_rows; row_off += BATCH * BM) {
      if (row_off > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      int b_rows[BATCH];
      #pragma clang loop unroll(full)
      for (int p = 0; p < BATCH; ++p) {
        b_rows[p] = min(BM, max(0, chunk_rows - (row_off + p * BM)));
      }

      #pragma clang loop unroll(full)
      for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int col_base = n0 + half_idx * BN;
        const size_t wg_off = size_t(col_base) * size_t(K);
        const size_t wu_off = size_t(INTER + col_base) * size_t(K);
        mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
        mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

        for (int g0 = 0; g0 < KG; g0 += SG_B) {
          if (g0 > 0 || half_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          const int cnt = min(SG_B, KG - g0);
          if (SG_B < KG || half_idx == 0) {
            #pragma clang loop unroll(full)
            for (int p = 0; p < BATCH; ++p) {
              if (b_rows[p] > 0) {
                TNX_M31_LOAD_XS(sx + p * SG_B * BM, chunk_row0 + row_off + p * BM, b_rows[p], g0, cnt);
              }
            }
          }
          TNX_M31_LOAD_WS_PAIR(col_base, sw0, sw1, g0, cnt);
          auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
          {
            auto sa0 = tX_chunk.template slice<FG, BM>(g0 * FG, row_off);
            op_m.run(sa0, sbg0, c0);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          TNX_M31_ACC_FOLD(g0 == 0, sx, sw0, acc_g[0]);
          #pragma clang loop unroll(full)
          for (int p = 1; p < BATCH; ++p) {
            if (b_rows[p] > 0) {
              auto sap = tX_chunk.template slice<FG, BM>(g0 * FG, row_off + p * BM);
              op_m.run(sap, sbg0, c0);
              TNX_M31_ACC_FOLD(g0 == 0, sx + p * SG_B * BM, sw0, acc_g[p]);
            }
          }
          auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
          #pragma clang loop unroll(full)
          for (int p = 0; p < BATCH; ++p) {
            if (b_rows[p] > 0) {
              auto sap = tX_chunk.template slice<FG, BM>(g0 * FG, row_off + p * BM);
              op_m.run(sap, sbu0, c0);
              TNX_M31_ACC_FOLD(g0 == 0, sx + p * SG_B * BM, sw1, acc_u[p]);
            }
          }

          for (int b = 1; b < cnt; ++b) {
            const int g = g0 + b;
            auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
            #pragma clang loop unroll(full)
            for (int p = 0; p < BATCH; ++p) {
              if (b_rows[p] > 0) {
                auto sap = tX_chunk.template slice<FG, BM>(g * FG, row_off + p * BM);
                op_m.run(sap, sbg, c0);
                TNX_M31_ACC_FOLD(false, sx + p * SG_B * BM + b * BM, sw0 + b * BN, acc_g[p]);
              }
            }
            auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
            #pragma clang loop unroll(full)
            for (int p = 0; p < BATCH; ++p) {
              if (b_rows[p] > 0) {
                auto sap = tX_chunk.template slice<FG, BM>(g * FG, row_off + p * BM);
                op_m.run(sap, sbu, c0);
                TNX_M31_ACC_FOLD(false, sx + p * SG_B * BM + b * BM, sw1 + b * BN, acc_u[p]);
              }
            }
          }
        }

        if (half_idx == 0) {
          #pragma clang loop unroll(full)
          for (int p = 0; p < BATCH; ++p) {
            if (b_rows[p] > 0) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < CAP; ++i) {
                const float gv = acc_g[p][i];
                sw0_reg[p][i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[p][i]);
              }
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (int p = 0; p < BATCH; ++p) {
            if (b_rows[p] > 0) {
              #pragma clang loop unroll(full)
              for (short i = 0; i < CAP; ++i) {
                const float gv = acc_g[p][i];
                acc_g[p][i] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[p][i]);
              }
              TNX_M31_EPILOGUE_BN128(chunk_row0 + row_off + p * BM, b_rows[p], sw0_reg[p], acc_g[p]);
            }
          }
        }
      }
    }
  }
}
#undef TNX_M31_LOAD_XS
#undef TNX_M31_LOAD_WS_1
#undef TNX_M31_LOAD_WS_PAIR
#undef TNX_M31_ACC_FOLD
#undef TNX_M31_QUANT_ROW
#undef TNX_M31_EPILOGUE_BN256
#undef TNX_M31_EPILOGUE_BN128

#elif FUSED_MOE_MODE == 32

// Single-TG expert-aligned chunker: groups up to RES_TILES consecutive same-expert tiles
// into CTILES [max_chunks * 4] = uint4(row0, ex, chunk_rows, 0) and CTCOUNT [1].
// Grid: (256, 1, 1), TG: (256, 1, 1).
static_assert(RES_TILES >= 1 && RES_TILES <= 16, "RES_TILES must be 1..16");
const uint tid = thread_index_in_threadgroup;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tc = TCOUNT[0];
if (tc == 0u) {
  if (tid == 0u) CTCOUNT[0] = 0u;
  return;
}

threadgroup uint4 s_td[256 + RES_TILES];
threadgroup uint s_warp_max[8];
threadgroup uint s_warp_emit[9];

uint prev_last_ex = 0xFFFFFFFFu;
uint prev_last_end = 0u;
uint cur_exp_start = 0u;
uint out_base = 0u;

for (uint base = 0u; base < tc; base += 256u) {
  if (base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint t = base + tid;
  const bool valid = (t < tc);
  const uint4 td = valid ? ((const device uint4*)TILES)[t] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
  s_td[tid] = td;
  if (tid < uint(RES_TILES)) {
    const uint lt = base + 256u + tid;
    s_td[256u + tid] = (lt < tc) ? ((const device uint4*)TILES)[lt] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint prev_ex = (tid == 0u) ? prev_last_ex : s_td[tid - 1u].y;
  const uint prev_end = (tid == 0u) ? prev_last_end : (s_td[tid - 1u].x + s_td[tid - 1u].z);
  const bool cont_prev = valid && (t > 0u) && (td.y == prev_ex) && (td.x == prev_end) && (td.z > 0u);
  uint my_start = (valid && !cont_prev) ? t : 0u;

  for (ushort d = 1; d <= 16; d <<= 1) {
    const uint o = simd_shuffle_up(my_start, d);
    if (lane >= d) my_start = max(my_start, o);
  }
  if (lane == 31u) s_warp_max[sgid] = my_start;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    uint wv = (lane < 8u) ? s_warp_max[lane] : 0u;
    for (ushort d = 1; d <= 4; d <<= 1) {
      const uint o = simd_shuffle_up(wv, d);
      if (lane >= d) wv = max(wv, o);
    }
    if (lane < 8u) s_warp_max[lane] = max(wv, cur_exp_start);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint prefix_before = (sgid == 0u) ? cur_exp_start : s_warp_max[sgid - 1u];
  my_start = max(my_start, prefix_before);
  const uint next_exp_start = s_warp_max[7];
  const uint next_last_ex = s_td[255].y;
  const uint next_last_end = s_td[255].x + s_td[255].z;

  const bool is_head = valid && (td.z > 0u) && (((t - my_start) % uint(RES_TILES)) == 0u);
  uint chunk_end = td.x + td.z;
  if (is_head) {
    for (uint k = 1u; k < uint(RES_TILES); ++k) {
      if (t + k >= tc) break;
      const uint4 tk = s_td[tid + k];
      if (tk.y != td.y || tk.x != chunk_end || tk.z == 0u) break;
      chunk_end = tk.x + tk.z;
    }
  }

  const uint emit = is_head ? 1u : 0u;
  const uint p_sg = simd_prefix_exclusive_sum(emit);
  if (lane == 31u) s_warp_emit[sgid] = p_sg + emit;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgid == 0u) {
    const uint wv = (lane < 8u) ? s_warp_emit[lane] : 0u;
    const uint wp = simd_prefix_exclusive_sum(wv);
    if (lane < 8u) s_warp_emit[lane] = wp;
    if (lane == 7u) s_warp_emit[8] = wp + wv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (is_head) {
    const uint out_idx = out_base + s_warp_emit[sgid] + p_sg;
    ((device uint4*)CTILES)[out_idx] = uint4(td.x, td.y, chunk_end - td.x, 0u);
  }

  out_base += s_warp_emit[8];
  cur_exp_start = next_exp_start;
  prev_last_ex = next_last_ex;
  prev_last_end = next_last_end;
}

if (tid == 0u) CTCOUNT[0] = out_base;

#elif FUSED_MOE_MODE == 33

// Fast dense Stage-1 HINT8 B256F NAX GEMM + SwiGLU + splitmix64 sign + H=256 FWHT + int8 quant (TNX_DENSE_S1_FAST=1):
//   XQ    [M, K] int8
//   W_GU  [2 * INTER, K] int8
//   XS    [K / 256, M] float
//   WS_GU [K / 256, 2 * INTER] float
// -> ACT_Q [M, INTER] int8, ACT_S [INTER / 256, M] float
// Template ints: K, INTER, BM_T, BN_T, NSG_T, SGB_T, DUAL_T, SWZ_T, OT_ROWS_T.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256, KG = K / FG, CAP = (BM * BN) / NT;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid MODE 33 shapes");
static_assert(BM == 32 || BM == 64 || BM == 128, "MODE 33 BM_T must be 32, 64, or 128");
static_assert(BN == 256, "MODE 33 BN_T must be 256");
static_assert(NSG == 8 || NSG == 16, "MODE 33 NSG_T must be 8 or 16");
static_assert(CAP <= 64, "MODE 33 CAP must be <= 64");
static_assert(DUAL_T != 0 || BM <= 64, "MODE 33 DUAL_T=0 requires BM <= 64");

constexpr int SG_B = (KG < SGB_T) ? KG : SGB_T;
constexpr int OT_ROWS = OT_ROWS_T;
static_assert(OT_ROWS == 8 || OT_ROWS == 16, "MODE 33 OT_ROWS_T must be 8 or 16");
static_assert((BM % OT_ROWS) == 0, "MODE 33 BM must be multiple of OT_ROWS");
constexpr int GATE_BYTES = (DUAL_T == 0) ? (BM * BN * 2) : 0;
constexpr bool SHARE_SC_AND_GATE = (DUAL_T == 0) && (GATE_BYTES < 32768);
constexpr int SC_BYTES = (DUAL_T == 0)
    ? ((SHARE_SC_AND_GATE ? GATE_BYTES : 0) + SG_B * (BM + BN) * 4)
    : (SG_B * (BM + 2 * BN) * 4);
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int BODY_BYTES_RAW = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;
constexpr int SMEM = (DUAL_T == 0 && GATE_BYTES > BODY_BYTES_RAW) ? GATE_BYTES : BODY_BYTES_RAW;
static_assert(SMEM <= ((DUAL_T == 0) ? 32768 : 24576), "MODE 33 SMEM exceeds limit");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const int M = XQ_shape[0];
constexpr int NB_I = INTER / 256;
const int M_tiles = (M + BM - 1) / BM;
const int t_idx = int(threadgroup_position_in_grid.x);
int tm = 0;
int g_inter = 0;
if constexpr (SWZ_T == 0) {
  tm = t_idx / NB_I;
  g_inter = t_idx % NB_I;
} else {
  const int GRP = min(1 << SWZ_T, M_tiles);
  constexpr int GC = (1 << SWZ_T) < NB_I ? (1 << SWZ_T) : NB_I;
  constexpr int BC = (NB_I + GC - 1) / GC;
  const int blk = t_idx / (GRP * GC);
  const int w_ = t_idx % (GRP * GC);
  tm = (blk / BC) * GRP + (w_ % GRP);
  g_inter = (blk % BC) * GC + (w_ / GRP);
}
if (tm >= M_tiles || g_inter >= NB_I) return;

const int m0 = tm * BM;
const int n_base = g_inter * 256;
const int tile_rows = min(BM, M - m0);
if (tile_rows <= 0) return;

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tX(
    (device int8_t*)XQ + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, tile_rows),
    array<int32_t, 2>({1, K}));
mat_i8_t tWg(
    (device int8_t*)W_GU + size_t(n_base) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));
mat_i8_t tWu(
    (device int8_t*)W_GU + size_t(INTER + n_base) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto a0 = tX.template slice<FG, BM>(0, 0);
auto b0 = tWg.template slice<FG, BN>(0, 0);
auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

#define TNX_M33_LOAD_XS(DST_, G0_, CNT_)                                                           \
  for (int idx_ = int(tid); idx_ < (CNT_) * BM; idx_ += NT) {                                      \
    const int b_ = idx_ / BM;                                                                      \
    const int r_ = idx_ % BM;                                                                      \
    (DST_)[b_ * BM + r_] = float(XS[size_t((G0_) + b_) * size_t(M) + size_t(min(m0 + r_, M - 1))]); \
  }

#define TNX_M33_LOAD_WS_1(ROW_HALF_OFF_, DST_, G0_, CNT_)                                          \
  for (int idx_ = int(tid); idx_ < (CNT_) * 64; idx_ += NT) {                                      \
    const int b_ = idx_ / 64;                                                                      \
    const int c4_ = (idx_ % 64) * 4;                                                               \
    const size_t w_off_ = size_t((G0_) + b_) * size_t(2 * INTER) + size_t((ROW_HALF_OFF_) + n_base + c4_); \
    *(threadgroup float4*)((DST_) + b_ * BN + c4_) = *(const device float4*)(WS_GU + w_off_);      \
  }

#define TNX_M33_LOAD_WS_PAIR(DST_G_, DST_U_, G0_, CNT_)                                            \
  for (int idx_ = int(tid); idx_ < (CNT_) * 128; idx_ += NT) {                                     \
    const int is_up_ = idx_ / ((CNT_) * 64);                                                       \
    const int rem_ = idx_ % ((CNT_) * 64);                                                         \
    const int b_ = rem_ / 64;                                                                      \
    const int c4_ = (rem_ % 64) * 4;                                                               \
    const size_t w_off_ = size_t((G0_) + b_) * size_t(2 * INTER) + size_t(is_up_ * INTER + n_base + c4_); \
    threadgroup float* dst_ = (is_up_ != 0) ? (DST_U_) : (DST_G_);                                 \
    *(threadgroup float4*)(dst_ + b_ * BN + c4_) = *(const device float4*)(WS_GU + w_off_);        \
  }

#define TNX_M33_ACC_SET(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < tile_rows) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]);          \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < tile_rows) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]);          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M33_ACC_FMA(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < tile_rows) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < tile_rows) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M33_EPILOGUE_BN256(ACC_ARR_)                                                           \
  do {                                                                                             \
    constexpr int N_OT_CH_ = BM / OT_ROWS;                                                         \
    ulong ot_mask_[N_OT_CH_];                                                                      \
    _Pragma("clang loop unroll(full)")                                                             \
    for (int h_ = 0; h_ < N_OT_CH_; ++h_) ot_mask_[h_] = 0ul;                                      \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < tile_rows) ot_mask_[r_c_ / OT_ROWS] |= (1ul << i_);                             \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < tile_rows) ot_mask_[r_c_ / OT_ROWS] |= (1ul << i_);                             \
      }                                                                                            \
    }                                                                                              \
    threadgroup float* s_ot_ = (threadgroup float*)smem;                                           \
    for (int h_ = 0; h_ < N_OT_CH_; ++h_) {                                                        \
      const int rb_ = h_ * OT_ROWS;                                                                \
      if (rb_ >= tile_rows) break;                                                                 \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(ot_mask_[h_], CAP, c0, i_, r_c_, n_c_) {                                     \
        s_ot_[(r_c_ - rb_) * 256 + (((n_c_ & 7) << 5) | (n_c_ >> 3))] = (ACC_ARR_)[i_];            \
      }                                                                                            \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
      constexpr int EP_IT_ = (OT_ROWS + NSG - 1) / NSG;                                            \
      for (int r_sub_ = 0; r_sub_ < EP_IT_; ++r_sub_) {                                            \
        const int lr_ = r_sub_ * NSG + int(sgid);                                                  \
        if (lr_ < OT_ROWS) {                                                                       \
          const int row_ = rb_ + lr_;                                                              \
          if (row_ < tile_rows) {                                                                  \
            const int k0_ = n_base + int(lane) * 8;                                                \
            const uint smask_ = tnx_sign_mask8(size_t(k0_));                                       \
            float v_[8];                                                                           \
            _Pragma("clang loop unroll(full)")                                                     \
            for (int r_ = 0; r_ < 8; ++r_) {                                                       \
              const float raw_ = s_ot_[lr_ * 256 + r_ * 32 + int(lane)];                           \
              v_[r_] = ((smask_ >> uint(r_)) & 1u) != 0u ? -raw_ : raw_;                           \
            }                                                                                      \
            TNX_FWHT256(v_, 0, lane);                                                              \
            float t_ = 0.0f;                                                                       \
            _Pragma("clang loop unroll(full)")                                                     \
            for (int r_ = 0; r_ < 8; ++r_) t_ = max(t_, abs(v_[r_]));                              \
            const float a_ = simd_max(t_);                                                         \
            const float sv_ = hover ? TNX_NAN : max(precise::divide(a_, 127.0f), FLOOR_S);         \
            const float inv_ = precise::divide(1.0f, sv_);                                         \
            char4 q0_, q1_;                                                                        \
            _Pragma("clang loop unroll(full)")                                                     \
            for (int r_ = 0; r_ < 4; ++r_) {                                                       \
              q0_[r_] = char(clamp(rint(v_[r_] * inv_), -127.0f, 127.0f));                         \
              q1_[r_] = char(clamp(rint(v_[4 + r_] * inv_), -127.0f, 127.0f));                     \
            }                                                                                      \
            const int out_row_ = m0 + row_;                                                        \
            *(device uint2*)(ACT_Q + size_t(out_row_) * size_t(INTER) + size_t(k0_)) =             \
                uint2(as_type<uint>(q0_), as_type<uint>(q1_));                                     \
            if (lane == 0u) ACT_S[size_t(g_inter) * size_t(M) + size_t(out_row_)] = sv_;           \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

if constexpr (DUAL_T != 0) {
  threadgroup float* sx = (threadgroup float*)smem;
  threadgroup float* swg = sx + SG_B * BM;
  threadgroup float* swu = swg + SG_B * BN;
  float acc_g[CAP];
  float acc_u[CAP];

  for (int g0 = 0; g0 < KG; g0 += SG_B) {
    if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cnt = min(SG_B, KG - g0);
    TNX_M33_LOAD_XS(sx, g0, cnt);
    TNX_M33_LOAD_WS_PAIR(swg, swu, g0, cnt);
    auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
    auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
    op_m.run(sa0, sbg0, c0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g0 == 0) {
      TNX_M33_ACC_SET(sx, swg, acc_g);
    } else {
      TNX_M33_ACC_FMA(sx, swg, acc_g);
    }
    auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
    op_m.run(sa0, sbu0, c0);
    if (g0 == 0) {
      TNX_M33_ACC_SET(sx, swu, acc_u);
    } else {
      TNX_M33_ACC_FMA(sx, swu, acc_u);
    }
    for (int b = 1; b < cnt; ++b) {
      const int g = g0 + b;
      auto sa = tX.template slice<FG, BM>(g * FG, 0);
      auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
      op_m.run(sa, sbg, c0);
      TNX_M33_ACC_FMA(sx + b * BM, swg + b * BN, acc_g);
      auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
      op_m.run(sa, sbu, c0);
      TNX_M33_ACC_FMA(sx + b * BM, swu + b * BN, acc_u);
    }
  }
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) {
    const float gv = acc_g[i_];
    acc_g[i_] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc_u[i_]);
  }
  TNX_M33_EPILOGUE_BN256(acc_g);
} else {
  threadgroup bfloat* s_gate = (threadgroup bfloat*)smem;
  threadgroup float* hr_sx = SHARE_SC_AND_GATE ? (threadgroup float*)(smem + GATE_BYTES) : (threadgroup float*)smem;
  threadgroup float* hr_sw = hr_sx + SG_B * BM;
  float acc[CAP];

  for (int g0 = 0; g0 < KG; g0 += SG_B) {
    if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cnt = min(SG_B, KG - g0);
    TNX_M33_LOAD_XS(hr_sx, g0, cnt);
    TNX_M33_LOAD_WS_1(0, hr_sw, g0, cnt);
    auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
    auto sbg0 = tWg.template slice<FG, BN>(g0 * FG, 0);
    op_m.run(sa0, sbg0, c0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g0 == 0) {
      TNX_M33_ACC_SET(hr_sx, hr_sw, acc);
    } else {
      TNX_M33_ACC_FMA(hr_sx, hr_sw, acc);
    }
    for (int b = 1; b < cnt; ++b) {
      const int g = g0 + b;
      auto sa = tX.template slice<FG, BM>(g * FG, 0);
      auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
      op_m.run(sa, sbg, c0);
      TNX_M33_ACC_FMA(hr_sx + b * BM, hr_sw + b * BN, acc);
    }
  }
  if constexpr (!SHARE_SC_AND_GATE) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
      if (r_c_ < tile_rows) s_gate[r_c_ * BN + (n_c_ ^ ((r_c_ & 7) << 3))] = bfloat(acc[i_]);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
      if (r_c_ < tile_rows) s_gate[r_c_ * BN + (n_c_ ^ ((r_c_ & 7) << 3))] = bfloat(acc[i_]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (SHARE_SC_AND_GATE) {
    for (int g0 = 0; g0 < KG; g0 += SG_B) {
      if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int cnt = min(SG_B, KG - g0);
      if (SG_B < KG) {
        TNX_M33_LOAD_XS(hr_sx, g0, cnt);
      }
      TNX_M33_LOAD_WS_1(INTER, hr_sw, g0, cnt);
      auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
      auto sbu0 = tWu.template slice<FG, BN>(g0 * FG, 0);
      op_m.run(sa0, sbu0, c0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (g0 == 0) {
        TNX_M33_ACC_SET(hr_sx, hr_sw, acc);
      } else {
        TNX_M33_ACC_FMA(hr_sx, hr_sw, acc);
      }
      for (int b = 1; b < cnt; ++b) {
        const int g = g0 + b;
        auto sa = tX.template slice<FG, BM>(g * FG, 0);
        auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
        op_m.run(sa, sbu, c0);
        TNX_M33_ACC_FMA(hr_sx + b * BM, hr_sw + b * BN, acc);
      }
    }
  } else {
    for (int g = 0; g < KG; ++g) {
      const size_t xs_g_off = size_t(g) * size_t(M) + size_t(m0);
      const size_t wsu_g_off = size_t(g) * size_t(2 * INTER) + size_t(INTER + n_base);
      auto sa = tX.template slice<FG, BM>(g * FG, 0);
      auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
      op_m.run(sa, sbu, c0);
      if (g == 0) {
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
            if (r_c_ < tile_rows) acc[i_] = float(c0[i_]) * (XS[xs_g_off + size_t(r_c_)] * WS_GU[wsu_g_off + size_t(n_c_)]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
            if (r_c_ < tile_rows) acc[i_] = float(c0[i_]) * (XS[xs_g_off + size_t(r_c_)] * WS_GU[wsu_g_off + size_t(n_c_)]);
          }
        }
      } else {
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
            if (r_c_ < tile_rows) acc[i_] = metal::fma(float(c0[i_]), XS[xs_g_off + size_t(r_c_)] * WS_GU[wsu_g_off + size_t(n_c_)], acc[i_]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
            if (r_c_ < tile_rows) acc[i_] = metal::fma(float(c0[i_]), XS[xs_g_off + size_t(r_c_)] * WS_GU[wsu_g_off + size_t(n_c_)], acc[i_]);
          }
        }
      }
    }
  }

  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
      if (r_c_ < tile_rows) {
        const float gv = float(s_gate[r_c_ * BN + (n_c_ ^ ((r_c_ & 7) << 3))]);
        acc[i_] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i_]);
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
      if (r_c_ < tile_rows) {
        const float gv = float(s_gate[r_c_ * BN + (n_c_ ^ ((r_c_ & 7) << 3))]);
        acc[i_] = hover ? TNX_NAN : ((gv / (1.0f + metal::exp(-gv))) * acc[i_]);
      }
    }
  }
  TNX_M33_EPILOGUE_BN256(acc);
}
#undef TNX_M33_LOAD_XS
#undef TNX_M33_LOAD_WS_1
#undef TNX_M33_LOAD_WS_PAIR
#undef TNX_M33_ACC_SET
#undef TNX_M33_ACC_FMA
#undef TNX_M33_EPILOGUE_BN256

#elif FUSED_MOE_MODE == 34

// Fused prefill MoE router NAX matmul (X[M, K] @ W_R[K, E]) + shared_expert_gate dot (X @ W_SG[K, 1]) +
// exact f32 softmax + top-K + normalize (1 dispatch):
//   X        [M, K] XT
//   W_R      [K, E] XT
//   W_SG     [K, 1] XT
// -> INDS     [M * NK] uint
// -> SCORES   [M, NK] TOUT
// -> SG_LOGIT [M] TOUT
// Template ints: K, E, NK, BM_T, NSG_T, DYN_T.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = 256, BK = 64, NSG = NSG_T, NT = 32 * NSG;
static_assert(K >= BK && (K % BK) == 0 && E >= NK && E <= 256 && NK >= 1 && NK <= 16, "invalid MODE 34 dims");
static_assert(BM == 16 || BM == 32, "MODE 34 BM_T must be 16 or 32");
static_assert(NSG == 8 || NSG == 16, "MODE 34 NSG_T must be 8 or 16");
static_assert(!(BM == 16 && NSG == 16), "MODE 34 BM=16 requires NSG=8");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int M = X_shape[0];
const int tm = int(threadgroup_position_in_grid.x);
const int m0 = tm * BM;
const int rows = min(BM, M - m0);
if (m0 >= M || rows <= 0) return;

// Stage [BM, E] logits in <= 16 KB SMEM (float for BM=16, XT for BM=32).
using logit_t = metal::conditional_t<(BM_T == 16), float, XT>;
threadgroup logit_t s_logits[BM * E] __attribute__((aligned(16)));

tensor<device XT, dextents<int32_t, 2>, tensor_inline> tA(
    (device XT*)X + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, rows),
    array<int32_t, 2>({1, K}));
tensor<device XT, dextents<int32_t, 2>, tensor_inline> tW(
    (device XT*)W_R,
    dextents<int32_t, 2>(E, K),
    array<int32_t, 2>({1, E}));

constexpr int TPR = NT / BM;
constexpr int KPT = BK / TPR;
const int r_sg = int(tid) / TPR;
const int k_sg = (int(tid) % TPR) * KPT;
const bool sg_row_valid = (r_sg < rows);
const size_t x_sg_base = sg_row_valid ? (size_t(m0 + r_sg) * size_t(K) + size_t(k_sg)) : 0u;
float sg_acc = 0.0f;

#define TNX_M34_SG_STEP(KOFF_)                                                                     \
  if (sg_row_valid) {                                                                              \
    const size_t koff_ = size_t(KOFF_);                                                            \
    if constexpr (KPT == 8) {                                                                      \
      const uint4 xv_ = *(const device uint4*)(X + x_sg_base + koff_);                             \
      const uint4 wv_ = *(const device uint4*)(W_SG + koff_ + size_t(k_sg));                       \
      const vec<XT, 4> x0_ = as_type<vec<XT, 4>>(xv_.xy);                                          \
      const vec<XT, 4> x1_ = as_type<vec<XT, 4>>(xv_.zw);                                          \
      const vec<XT, 4> w0_ = as_type<vec<XT, 4>>(wv_.xy);                                          \
      const vec<XT, 4> w1_ = as_type<vec<XT, 4>>(wv_.zw);                                          \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int r_ = 0; r_ < 4; ++r_) {                                                             \
        sg_acc = metal::fma(float(x0_[r_]), float(w0_[r_]), sg_acc);                               \
        sg_acc = metal::fma(float(x1_[r_]), float(w1_[r_]), sg_acc);                               \
      }                                                                                            \
    } else if constexpr (KPT == 4) {                                                               \
      const uint2 xv_ = *(const device uint2*)(X + x_sg_base + koff_);                             \
      const uint2 wv_ = *(const device uint2*)(W_SG + koff_ + size_t(k_sg));                       \
      const vec<XT, 4> x0_ = as_type<vec<XT, 4>>(xv_);                                             \
      const vec<XT, 4> w0_ = as_type<vec<XT, 4>>(wv_);                                             \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int r_ = 0; r_ < 4; ++r_) {                                                             \
        sg_acc = metal::fma(float(x0_[r_]), float(w0_[r_]), sg_acc);                               \
      }                                                                                            \
    } else {                                                                                       \
      const uint xv_ = *(const device uint*)(X + x_sg_base + koff_);                               \
      const uint wv_ = *(const device uint*)(W_SG + koff_ + size_t(k_sg));                         \
      const vec<XT, 2> x0_ = as_type<vec<XT, 2>>(xv_);                                             \
      const vec<XT, 2> w0_ = as_type<vec<XT, 2>>(wv_);                                             \
      sg_acc = metal::fma(float(x0_[0]), float(w0_[0]), sg_acc);                                   \
      sg_acc = metal::fma(float(x0_[1]), float(w0_[1]), sg_acc);                                   \
    }                                                                                              \
  }

if constexpr (DYN_T != 0) {
  for (int kb = 0; kb < K / BK; ++kb) {
    TNX_M34_SG_STEP(kb * BK);
  }
  constexpr auto desc_m = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
  auto c = op_m.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  op_m.run(tA, tW, c);
  TNX_FOR_HELD(c, i, r_c, n_c) {
    if (r_c < rows && n_c < E) {
      s_logits[r_c * E + n_c] = logit_t(XT(c[i]));
    }
  }
} else {
  constexpr auto desc_a = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
  auto a0 = tA.template slice<BK, BM>(0, 0);
  auto b0 = tW.template slice<BN, BK>(0, 0);
  auto c = op_a.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  TNX_FOR_HELD_V(c, i) c[i] = 0.0f;
  for (int kb = 0; kb < K / BK; ++kb) {
    auto sa = tA.template slice<BK, BM>(kb * BK, 0);
    auto sb = tW.template slice<BN, BK>(0, kb * BK);
    op_a.run(sa, sb, c);
    TNX_M34_SG_STEP(kb * BK);
  }
  TNX_FOR_HELD(c, i, r_c, n_c) {
    if (r_c < rows && n_c < E) {
      s_logits[r_c * E + n_c] = logit_t(XT(c[i]));
    }
  }
}
#undef TNX_M34_SG_STEP

#pragma clang loop unroll(full)
for (ushort sh = 1; sh < ushort(TPR); sh <<= 1) {
  sg_acc += simd_shuffle_xor(sg_acc, sh);
}
if ((int(tid) & (TPR - 1)) == 0 && sg_row_valid) {
  SG_LOGIT[m0 + r_sg] = TOUT(sg_acc);
}

threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr int VT = (E + 3) / 4;
constexpr int SIMDS = (VT + 31) / 32;
constexpr uint EPL = (E + 31) / 32;

for (int r = int(sgid); r < rows; r += NSG) {
  const int m_g = m0 + r;
  const threadgroup logit_t* rk = s_logits + r * E;
  float lane_max = -INFINITY;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float mx = -INFINITY;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      if (e < E) mx = metal::max(mx, float(rk[e]));
    }
    const float mg = simd_max(mx);
    if (int(lane) == g) lane_max = mg;
  }
  const float smax = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float acc_s = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      acc_s += (e < E) ? fast::exp(float(rk[e]) - smax) : 0.0f;
    }
    const float pg = simd_sum(acc_s);
    if (int(lane) == g) lane_sum = pg;
  }
  const float snorm = 1.0f / simd_sum(lane_sum);

  float mine[EPL];
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    mine[i] = (e < uint(E)) ? float(bfloat(fast::exp(float(rk[e]) - smax) * snorm)) : -INFINITY;
  }
  uint my_sel_idx = 0u;
  float my_sel_val = 0.0f;
  for (int k_r = 0; k_r < NK; ++k_r) {
    float best = -INFINITY;
    uint bslot = 0xFFFFFFFFu;
    for (uint i = 0; i < EPL; ++i) {
      if (mine[i] >= best) { best = mine[i]; bslot = i; }
    }
    const float gmax = simd_max(best);
    const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0u;
    const uint gidx = metal::min(simd_max(cand), uint(E - 1));
    if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
    if (int(lane) == k_r) {
      my_sel_idx = gidx;
      my_sel_val = float(rk[gidx]);
    }
  }

  float w = 0.0f;
  if (int(lane) < NK) {
    w = metal::exp(my_sel_val - smax) * snorm;
  }
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
  w = w / tot;
  if (int(lane) < NK) {
    const size_t out_off = size_t(m_g) * size_t(NK) + size_t(lane);
    INDS[out_off] = my_sel_idx;
    SCORES[out_off] = TOUT(w);
  }
}

#elif FUSED_MOE_MODE == 35

// HINT8 INT8 NAX fused prefill MoE router (XQ[M, K] @ WR_Q[E, K]^T with B256F scales) +
// rotated shared_expert_gate dot (XQ * XS @ WSG_ROT[K], zero BF16 X reads) +
// chunked 16-row FP32 SMEM staging (<= 16 KB) + exact FP32 softmax + top-K + normalize:
//   XQ      [M, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   XS      [K/256, M] float
//   WR_Q    [E, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   WR_S    [K/256, E] float
//   WSG_ROT [K]        float (H=256 FWHT-rotated shared_expert_gate weights)
// -> INDS     [M * NK] uint
// -> SCORES   [M, NK]  TOUT
// -> SG_LOGIT [M]      TOUT
// Template ints: K, E, NK, BM_T, NSG_T.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = 256, FG = 256, NSG = NSG_T, NT = 32 * NSG, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int SG_B = KG < 8 ? KG : 8;
constexpr int OT_ROWS = 16;
constexpr int SC_BYTES = SG_B * (BM + BN) * 4;
constexpr int OT_BYTES = OT_ROWS * E * 4;
constexpr int SMEM = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;
static_assert(K >= FG && (K % FG) == 0 && E >= NK && E <= 256 && NK >= 1 && NK <= 16, "invalid MODE 35 dims");
static_assert(BM == 16 || BM == 32 || BM == 64, "MODE 35 BM_T must be 16, 32, or 64");
static_assert(NSG == 8, "MODE 35 NSG_T must be 8");
static_assert(SMEM <= 16384, "MODE 35 SMEM exceeds 16384B");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const int M = XQ_shape[0];
const int tm = int(threadgroup_position_in_grid.x);
const int m0 = tm * BM;
const int rows = min(BM, M - m0);
if (m0 >= M || rows <= 0) return;

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tX(
    (device int8_t*)XQ + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, rows),
    array<int32_t, 2>({1, K}));
mat_i8_t tW(
    (device int8_t*)WR_Q,
    dextents<int32_t, 2>(K, E),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto a0 = tX.template slice<FG, BM>(0, 0);
auto b0 = tW.template slice<FG, BN>(0, 0);
auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

constexpr int TPR = NT / BM;
constexpr int KPT = FG / TPR;
const int r_sg = int(tid) / TPR;
const int k_sg = (int(tid) % TPR) * KPT;
const bool sg_row_valid = (r_sg < rows);
const size_t x_sg_base = sg_row_valid ? (size_t(m0 + r_sg) * size_t(K) + size_t(k_sg)) : 0u;
float sg_acc = 0.0f;

#define TNX_M35_LOAD_XS(DST_, G0_, CNT_)                                                           \
  for (int idx_ = int(tid); idx_ < (CNT_) * BM; idx_ += NT) {                                      \
    const int b_ = idx_ / BM;                                                                      \
    const int r_ = idx_ % BM;                                                                      \
    (DST_)[b_ * BM + r_] = float(XS[size_t((G0_) + b_) * size_t(M) + size_t(min(m0 + r_, M - 1))]); \
  }

#define TNX_M35_LOAD_WS(DST_, G0_, CNT_)                                                           \
  if constexpr (E == BN) {                                                                         \
    for (int idx_ = int(tid); idx_ < (CNT_) * 64; idx_ += NT) {                                    \
      const int b_ = idx_ / 64;                                                                    \
      const int c4_ = (idx_ % 64) * 4;                                                             \
      *(threadgroup float4*)((DST_) + b_ * BN + c4_) =                                             \
          *(const device float4*)(WR_S + size_t((G0_) + b_) * size_t(E) + size_t(c4_));            \
    }                                                                                              \
  } else {                                                                                         \
    for (int idx_ = int(tid); idx_ < (CNT_) * BN; idx_ += NT) {                                    \
      const int b_ = idx_ / BN;                                                                    \
      const int c_ = idx_ % BN;                                                                    \
      (DST_)[b_ * BN + c_] = (c_ < E) ? float(WR_S[size_t((G0_) + b_) * size_t(E) + size_t(c_)]) : 0.0f; \
    }                                                                                              \
  }

#define TNX_M35_ACC_SET(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]);   \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]);   \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M35_ACC_FMA(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < rows && n_c_ < E) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M35_SG_DOT_BLK(G_IDX_, OUT_DOT_)                                                       \
  float OUT_DOT_ = 0.0f;                                                                           \
  if (sg_row_valid) {                                                                              \
    const size_t k_off_ = size_t(G_IDX_) * size_t(FG);                                             \
    const device uint4* xp_ = (const device uint4*)(XQ + x_sg_base + k_off_);                      \
    const device float4* wp_ = (const device float4*)(WSG_ROT + k_off_ + size_t(k_sg));            \
    _Pragma("clang loop unroll(full)")                                                             \
    for (int j_ = 0; j_ < KPT / 16; ++j_) {                                                        \
      const uint4 xv_ = xp_[j_];                                                                   \
      _Pragma("clang loop unroll(full)")                                                           \
      for (int c_ = 0; c_ < 4; ++c_) {                                                             \
        const char4 q4_ = as_type<char4>(xv_[c_]);                                                 \
        const float4 w4_ = wp_[j_ * 4 + c_];                                                       \
        OUT_DOT_ = metal::fma(float(q4_.x), w4_.x, OUT_DOT_);                                      \
        OUT_DOT_ = metal::fma(float(q4_.y), w4_.y, OUT_DOT_);                                      \
        OUT_DOT_ = metal::fma(float(q4_.z), w4_.z, OUT_DOT_);                                      \
        OUT_DOT_ = metal::fma(float(q4_.w), w4_.w, OUT_DOT_);                                      \
      }                                                                                            \
    }                                                                                              \
  }

threadgroup float* sx = (threadgroup float*)smem;
threadgroup float* sw = sx + SG_B * BM;
float acc[CAP];

for (int g0 = 0; g0 < KG; g0 += SG_B) {
  if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = min(SG_B, KG - g0);
  TNX_M35_LOAD_XS(sx, g0, cnt);
  TNX_M35_LOAD_WS(sw, g0, cnt);
  auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
  auto sb0 = tW.template slice<FG, BN>(g0 * FG, 0);
  op_m.run(sa0, sb0, c0);
  TNX_M35_SG_DOT_BLK(g0, sg_dot0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_row_valid) sg_acc = metal::fma(sg_dot0, sx[r_sg], sg_acc);
  if (g0 == 0) {
    TNX_M35_ACC_SET(sx, sw, acc);
  } else {
    TNX_M35_ACC_FMA(sx, sw, acc);
  }
  for (int b = 1; b < cnt; ++b) {
    const int g = g0 + b;
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op_m.run(sa, sb, c0);
    TNX_M35_SG_DOT_BLK(g, sg_dot_b);
    if (sg_row_valid) sg_acc = metal::fma(sg_dot_b, sx[b * BM + r_sg], sg_acc);
    TNX_M35_ACC_FMA(sx + b * BM, sw + b * BN, acc);
  }
}

#undef TNX_M35_LOAD_XS
#undef TNX_M35_LOAD_WS
#undef TNX_M35_ACC_SET
#undef TNX_M35_ACC_FMA
#undef TNX_M35_SG_DOT_BLK

#pragma clang loop unroll(full)
for (ushort sh = 1; sh < ushort(TPR); sh <<= 1) {
  sg_acc += simd_shuffle_xor(sg_acc, sh);
}
if ((int(tid) & (TPR - 1)) == 0 && sg_row_valid) {
  SG_LOGIT[m0 + r_sg] = hover ? TOUT(TNX_NAN) : TOUT(sg_acc);
}

constexpr int N_CH = BM / OT_ROWS;
ulong ot_mask[N_CH];
_Pragma("clang loop unroll(full)")
for (int h = 0; h < N_CH; ++h) ot_mask[h] = 0ul;
if (all_held) {
  _Pragma("clang loop unroll(full)")
  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
    if (r_c < rows && n_c < E) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
} else {
  _Pragma("clang loop unroll(full)")
  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
    if (r_c < rows && n_c < E) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
}

threadgroup float* s_logits = (threadgroup float*)smem;
constexpr uint EPL = (E + 31) / 32;

for (int h = 0; h < N_CH; ++h) {
  const int rb = h * OT_ROWS;
  if (rb >= rows) break;
  const int ch_rows = min(OT_ROWS, rows - rb);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)")
  TNX_FOR_HELD_IN(ot_mask[h], CAP, c0, i, r_c, n_c) {
    s_logits[(r_c - rb) * E + n_c] = hover ? TNX_NAN : acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int lr = int(sgid); lr < ch_rows; lr += NSG) {
    const int m_g = m0 + rb + lr;
    const threadgroup float* rk = s_logits + lr * E;
    float mine[EPL];
    float mx = -INFINITY;
    for (uint i = 0; i < EPL; ++i) {
      const uint e = lane + 32u * i;
      const float v = (e < uint(E)) ? rk[e] : -INFINITY;
      mine[i] = v;
      mx = metal::max(mx, v);
    }
    const float smax = simd_max(mx);
    float acc_s = 0.0f;
    for (uint i = 0; i < EPL; ++i) {
      const uint e = lane + 32u * i;
      acc_s += (e < uint(E)) ? fast::exp(mine[i] - smax) : 0.0f;
    }
    const float snorm = 1.0f / simd_sum(acc_s);
    for (uint i = 0; i < EPL; ++i) {
      const uint e = lane + 32u * i;
      mine[i] = (e < uint(E)) ? float(bfloat(fast::exp(mine[i] - smax) * snorm)) : -INFINITY;
    }

    uint my_sel_idx = 0u;
    float my_sel_val = 0.0f;
    for (int k_r = 0; k_r < NK; ++k_r) {
      float best = -INFINITY;
      uint bslot = 0xFFFFFFFFu;
      for (uint i = 0; i < EPL; ++i) {
        if (mine[i] >= best) { best = mine[i]; bslot = i; }
      }
      const float gmax = simd_max(best);
      const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0u;
      const uint gidx = metal::min(simd_max(cand), uint(E - 1));
      if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
      if (int(lane) == k_r) {
        my_sel_idx = gidx;
        my_sel_val = rk[gidx];
      }
    }

    float w = 0.0f;
    if (int(lane) < NK) {
      w = metal::exp(my_sel_val - smax) * snorm;
    }
    float tot = 0.0f;
    for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
    w = w / tot;
    if (int(lane) < NK) {
      const size_t out_off = size_t(m_g) * size_t(NK) + size_t(lane);
      INDS[out_off] = my_sel_idx;
      SCORES[out_off] = TOUT(w);
    }
  }
}

#elif FUSED_MOE_MODE == 36

#ifndef E_RANGE_T
#define E_RANGE_T 0
#endif
#ifndef INPLACE_SW
#define INPLACE_SW 0
#endif
#if INPLACE_SW != 0
#define TNX_M36_ACT_SW ((device OUT_T*)ACT_SW_IN)
#else
#define TNX_M36_ACT_SW ((device OUT_T*)ACT_SW)
#endif

// Direct-gather Stage-1 HINT8 GEMM + SwiGLU -> ACT_SW [total_pairs, INTER] OUT_T.
// Gathers XQ[RMAP[r]] directly into BM x BK threadgroup SMEM buffer
// to eliminate GatherX kernel launches and DRAM churn while keeping XQ [M_ROWS, K] warm in L2.
// PIPE_T:
//   0 = synchronous BK=128 baseline
//   1 = BK=128 register-prefetched XQ (zero extra SMEM)
//   2 = BK=64 double-buffered SMEM (2 * BM * 64 = BM * 128 B, same SMEM, 1 barrier/step)
// Inputs: XQ [M_ROWS, K] int8, W_GU [E, 2*INTER, K] int8, XS [KG, M_ROWS] float,
//         WS_GU [E, 2*INTER, KG] float, TILES, TCOUNT, RMAP [total_pairs] uint.
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, NSG = NSG_T, NT = 32 * NSG, FG = 256;
constexpr int BK = (PIPE_T == 2) ? 64 : 128;
constexpr int HK_PER_G = FG / BK;
constexpr int KG = K / FG, CAP = (BM * BN) / NT;
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid MODE 36 shapes");
static_assert(BM == 64, "MODE 36 BM_T must be 64");
static_assert(BN == 64 || BN == 128, "MODE 36 BN_T must be 64 or 128");
static_assert((BN == 64 && (NSG == 4 || NSG == 8)) || (BN == 128 && NSG == 8), "invalid MODE 36 NSG_T");
static_assert(FAST_SILU == 0 || FAST_SILU == 1, "invalid MODE 36 FAST_SILU");
static_assert(PIPE_T == 0 || PIPE_T == 1 || PIPE_T == 2, "invalid MODE 36 PIPE_T");
static_assert(M36_OVERLAP_T == 0 || M36_OVERLAP_T == 1 || M36_OVERLAP_T == 2, "invalid MODE 36 M36_OVERLAP_T");

constexpr int XA_BYTES = (PIPE_T == 2) ? (2 * BM * BK) : (BM * BK);
constexpr int RMAP_BYTES = BM * 4;
constexpr bool USE_ALL_WS = ((2 * BN + BM) * KG * 4) <= 7680;
constexpr int SG_B = USE_ALL_WS ? KG : (KG < 4 ? KG : 4);
constexpr int SC_BYTES = SG_B * (2 * BN + BM) * 4;
constexpr int SMEM = XA_BYTES + RMAP_BYTES + SC_BYTES;
static_assert(SMEM <= 16384, "MODE 36 SMEM exceeds 16 KB");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint n_tiles = uint(INTER / BN);
const uint nblk = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile_0 = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
#if INPLACE_SW != 0
if (tid == 0u && nblk == 0u && tile_0 == 0u) {
  SYNC_OUT[0] = 0u;
}
#endif
if (tc == 0u || nblk >= n_tiles) return;
#if E_RANGE_T != 0
const uint e_lo = E_RANGE[0];
const uint e_hi = E_RANGE[1];
const uint tile_stride = E_RANGE[2];
const uint t_lo = (e_lo < e_hi) ? EXPERT_TILE_OFF[e_lo] : 0u;
const uint t_hi = (e_lo < e_hi) ? min(tc, EXPERT_TILE_OFF[e_hi]) : 0u;
#else
const uint e_lo = 0u;
const uint tile_stride = 1u;
const uint t_lo = 0u;
const uint t_hi = tc;
#endif
const uint first_tile = t_lo + tile_0;
if (first_tile >= t_hi) return;

const int col_base = int(nblk) * BN;
const size_t xs_rows = size_t(XS_shape[1]);
const size_t wg_off = size_t(col_base) * size_t(K);
const size_t wu_off = size_t(INTER + col_base) * size_t(K);

threadgroup int8_t* xa = (threadgroup int8_t*)smem;
threadgroup uint* rmap_s = (threadgroup uint*)(smem + XA_BYTES);
threadgroup float* sw0 = (threadgroup float*)(smem + XA_BYTES + RMAP_BYTES);
threadgroup float* sw1 = sw0 + SG_B * BN;
threadgroup float* sx = sw1 + SG_B * BN;

constexpr int VEC_PER_ROW = BK / 16;
constexpr int ROWS_PER_PASS = NT / VEC_PER_ROW;
constexpr int N_PASSES = BM / ROWS_PER_PASS;
static_assert(N_PASSES >= 1 && BM % ROWS_PER_PASS == 0, "invalid MODE 36 gather passes");
const int r0_ld = int(tid) / VEC_PER_ROW;
const int k_ld = (int(tid) % VEC_PER_ROW) * 16;

using a_tensor = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>;
using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor sXa(xa, extents<int, BK, BM>(), array<int, 2>({1, BK}));
mat_i8_t tWg_type(TNX_S1_W_TYPE_PTR, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto desc_a = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
auto c0 = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(tWg_type.template slice<BK, BN>(0, 0)), int>();
auto c_u = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(tWg_type.template slice<BK, BN>(0, 0)), int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

for (uint tile_i = first_tile; tile_i < t_hi; tile_i += tile_stride) {
  if constexpr (E_RANGE_T != 0) {
    if (tile_i > first_tile) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint4 td0 = ((const device uint4*)TILES)[tile_i];
  const int row_s0 = int(td0.x);
  const uint ex = td0.y;
  const int tr0 = int(td0.z);
  if (tr0 > 0) {
    const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex - e_lo);
    if (int(tid) < BM) {
      rmap_s[tid] = RMAP[size_t(row_s0) + size_t(min(int(tid), tr0 - 1))];
    }
    if constexpr (USE_ALL_WS) {
      for (int i = int(tid); i < KG * BN; i += NT) {
        const int col = i / KG;
        const int g_idx = i % KG;
        const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g_idx);
        sw0[g_idx * BN + col] = WS_GU[ws_off];
        sw1[g_idx * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    size_t xq_row_off[N_PASSES];
    #pragma clang loop unroll(full)
    for (int p = 0; p < N_PASSES; ++p) {
      const int r = p * ROWS_PER_PASS + r0_ld;
      xq_row_off[p] = size_t(rmap_s[r]) * size_t(K) + size_t(k_ld);
    }

    mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
    mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

    float acc_g[CAP];
    float acc_u[CAP];

#define TNX_M36_LOAD_XA_AT(DST_, K_OFF_)                                                        \
  do {                                                                                          \
    threadgroup int8_t* const dst_ = (DST_);                                                    \
    const size_t ko_ = size_t(K_OFF_);                                                          \
    _Pragma("clang loop unroll(full)")                                                          \
    for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                     \
      const int r_ = p_ * ROWS_PER_PASS + r0_ld;                                                \
      *(threadgroup uint4*)(dst_ + size_t(r_) * size_t(BK) + size_t(k_ld)) =                    \
          *(const device uint4*)(XQ + xq_row_off[p_] + ko_);                                    \
    }                                                                                           \
  } while (0)

#define TNX_M36_LOAD_XA(K_OFF_) TNX_M36_LOAD_XA_AT(xa, K_OFF_)

#define TNX_M36_ACC_STEP(IS_FIRST_, SXB_, SWB_, C_T_, ACC_)                                                \
  do {                                                                                                     \
    if (IS_FIRST_) {                                                                                       \
      if (hfull) {                                                                                         \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) (ACC_)[i_] = float((C_T_)[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]); \
      } else {                                                                                             \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) (ACC_)[i_] = float((C_T_)[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]); \
      }                                                                                                    \
    } else {                                                                                               \
      if (hfull) {                                                                                         \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) (ACC_)[i_] = metal::fma(float((C_T_)[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      } else {                                                                                             \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) (ACC_)[i_] = metal::fma(float((C_T_)[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                                    \
    }                                                                                                      \
  } while (0)

#define TNX_M36_RUN_CHUNK(G0_, CNT_)                                                                       \
  do {                                                                                                     \
    const int g0_ = (G0_);                                                                                 \
    const int cnt_ = (CNT_);                                                                               \
    if constexpr (PIPE_T == 0) {                                                                           \
      for (int b_ = 0; b_ < cnt_; ++b_) {                                                                  \
        const int g_ = g0_ + b_;                                                                           \
        const threadgroup float* sxb = sx + b_ * BM;                                                       \
        const threadgroup float* sw0b = sw0 + b_ * BN;                                                     \
        const threadgroup float* sw1b = sw1 + b_ * BN;                                                     \
        _Pragma("clang loop unroll(full)")                                                                 \
        for (int hk_ = 0; hk_ < 2; ++hk_) {                                                                \
          const int k_off = g_ * FG + hk_ * BK;                                                            \
          if (b_ > 0 || hk_ > 0) {                                                                         \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
            TNX_M36_LOAD_XA(k_off);                                                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
          }                                                                                                \
          auto sbg = tWg.template slice<BK, BN>(k_off, 0);                                                 \
          auto sbu = tWu.template slice<BK, BN>(k_off, 0);                                                 \
          if constexpr (M36_OPA != 0) {                                                                    \
            if (hk_ == 0) {                                                                                \
              op_m.run(sXa, sbg, c0);                                                                      \
              op_m.run(sXa, sbu, c_u);                                                                     \
            } else {                                                                                       \
              op_a.run(sXa, sbg, c0);                                                                      \
              TNX_M36_ACC_STEP(g_ == 0, sxb, sw0b, c0, acc_g);                                             \
              op_a.run(sXa, sbu, c_u);                                                                     \
              TNX_M36_ACC_STEP(g_ == 0, sxb, sw1b, c_u, acc_u);                                            \
            }                                                                                              \
          } else if constexpr (M36_OVERLAP_T != 0) {                                                   \
            op_m.run(sXa, sbg, c0);                                                                        \
            op_m.run(sXa, sbu, c_u);                                                                       \
            TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw0b, c0, acc_g);                                   \
            TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw1b, c_u, acc_u);                                  \
          } else {                                                                                         \
            op_m.run(sXa, sbg, c0);                                                                        \
            TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw0b, c0, acc_g);                                   \
            op_m.run(sXa, sbu, c0);                                                                        \
            TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw1b, c0, acc_u);                                   \
          }                                                                                                \
        }                                                                                                  \
      }                                                                                                    \
    } else if constexpr (PIPE_T == 1) {                                                                    \
      const int chunk_steps_ = cnt_ * HK_PER_G;                                                            \
      const size_t base_k_ = size_t(g0_) * size_t(FG);                                                     \
      for (int step_ = 0; step_ < chunk_steps_; ++step_) {                                                 \
        const int b_ = step_ >> 1;                                                                         \
        const int hk_ = step_ & 1;                                                                         \
        const int g_ = g0_ + b_;                                                                           \
        const int k_off = g_ * FG + hk_ * BK;                                                              \
        const threadgroup float* sxb = sx + b_ * BM;                                                       \
        const threadgroup float* sw0b = sw0 + b_ * BN;                                                     \
        const threadgroup float* sw1b = sw1 + b_ * BN;                                                     \
        uint4 pref_[N_PASSES];                                                                             \
        if constexpr (M36_OVERLAP_T == 1) {                                                                \
          if (step_ + 1 < chunk_steps_) {                                                                  \
            const size_t nko_ = base_k_ + size_t(step_ + 1) * size_t(BK);                                  \
            _Pragma("clang loop unroll(full)")                                                             \
            for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                        \
              pref_[p_] = *(const device uint4*)(XQ + xq_row_off[p_] + nko_);                              \
            }                                                                                              \
          }                                                                                                \
          auto sbg = tWg.template slice<BK, BN>(k_off, 0);                                                 \
          auto sbu = tWu.template slice<BK, BN>(k_off, 0);                                                 \
          op_m.run(sXa, sbg, c0);                                                                          \
          op_m.run(sXa, sbu, c_u);                                                                         \
          TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw0b, c0, acc_g);                                     \
          TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw1b, c_u, acc_u);                                    \
        } else if constexpr (M36_OVERLAP_T == 2) {                                                         \
          auto sbg = tWg.template slice<BK, BN>(k_off, 0);                                                 \
          op_m.run(sXa, sbg, c0);                                                                          \
          if (step_ + 1 < chunk_steps_) {                                                                  \
            const size_t nko_ = base_k_ + size_t(step_ + 1) * size_t(BK);                                  \
            _Pragma("clang loop unroll(full)")                                                             \
            for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                        \
              pref_[p_] = *(const device uint4*)(XQ + xq_row_off[p_] + nko_);                              \
            }                                                                                              \
          }                                                                                                \
          auto sbu = tWu.template slice<BK, BN>(k_off, 0);                                                 \
          op_m.run(sXa, sbu, c_u);                                                                         \
          TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw0b, c0, acc_g);                                     \
          TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw1b, c_u, acc_u);                                    \
        } else {                                                                                           \
          if (step_ + 1 < chunk_steps_) {                                                                  \
            const size_t nko_ = base_k_ + size_t(step_ + 1) * size_t(BK);                                  \
            _Pragma("clang loop unroll(full)")                                                             \
            for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                        \
              pref_[p_] = *(const device uint4*)(XQ + xq_row_off[p_] + nko_);                              \
            }                                                                                              \
          }                                                                                                \
          auto sbg = tWg.template slice<BK, BN>(k_off, 0);                                                 \
          op_m.run(sXa, sbg, c0);                                                                          \
          TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw0b, c0, acc_g);                                     \
          auto sbu = tWu.template slice<BK, BN>(k_off, 0);                                                 \
          op_m.run(sXa, sbu, c0);                                                                          \
          TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw1b, c0, acc_u);                                     \
        }                                                                                                  \
        if (step_ + 1 < chunk_steps_) {                                                                    \
          threadgroup_barrier(mem_flags::mem_threadgroup);                                                  \
          _Pragma("clang loop unroll(full)")                                                               \
          for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                          \
            const int r_ = p_ * ROWS_PER_PASS + r0_ld;                                                     \
            *(threadgroup uint4*)(xa + size_t(r_) * size_t(BK) + size_t(k_ld)) = pref_[p_];                \
          }                                                                                                \
          threadgroup_barrier(mem_flags::mem_threadgroup);                                                  \
        }                                                                                                  \
      }                                                                                                    \
    } else {                                                                                               \
      const int chunk_steps_ = cnt_ * HK_PER_G;                                                            \
      const size_t base_k_ = size_t(g0_) * size_t(FG);                                                     \
      for (int step_ = 0; step_ < chunk_steps_; ++step_) {                                                 \
        const int cur_ = step_ & 1;                                                                        \
        const int nxt_ = cur_ ^ 1;                                                                         \
        const int b_ = step_ / HK_PER_G;                                                                   \
        const int hk_ = step_ % HK_PER_G;                                                                  \
        const int g_ = g0_ + b_;                                                                           \
        const int k_off = g_ * FG + hk_ * BK;                                                              \
        const threadgroup float* sxb = sx + b_ * BM;                                                       \
        const threadgroup float* sw0b = sw0 + b_ * BN;                                                     \
        const threadgroup float* sw1b = sw1 + b_ * BN;                                                     \
        uint4 pref_[N_PASSES];                                                                             \
        if (step_ + 1 < chunk_steps_) {                                                                    \
          const size_t nko_ = base_k_ + size_t(step_ + 1) * size_t(BK);                                    \
          _Pragma("clang loop unroll(full)")                                                               \
          for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                          \
            pref_[p_] = *(const device uint4*)(XQ + xq_row_off[p_] + nko_);                                \
          }                                                                                                \
        }                                                                                                  \
        a_tensor sXa_cur(xa + size_t(cur_) * size_t(BM * BK), extents<int, BK, BM>(), array<int, 2>({1, BK})); \
        auto sbg = tWg.template slice<BK, BN>(k_off, 0);                                                   \
        op_m.run(sXa_cur, sbg, c0);                                                                        \
        TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw0b, c0, acc_g);                                       \
        auto sbu = tWu.template slice<BK, BN>(k_off, 0);                                                   \
        op_m.run(sXa_cur, sbu, c0);                                                                        \
        TNX_M36_ACC_STEP(g_ == 0 && hk_ == 0, sxb, sw1b, c0, acc_u);                                       \
        if (step_ + 1 < chunk_steps_) {                                                                    \
          threadgroup int8_t* const xa_nxt_ = xa + size_t(nxt_) * size_t(BM * BK);                         \
          _Pragma("clang loop unroll(full)")                                                               \
          for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                          \
            const int r_ = p_ * ROWS_PER_PASS + r0_ld;                                                     \
            *(threadgroup uint4*)(xa_nxt_ + size_t(r_) * size_t(BK) + size_t(k_ld)) = pref_[p_];           \
          }                                                                                                \
          threadgroup_barrier(mem_flags::mem_threadgroup);                                                  \
        }                                                                                                  \
      }                                                                                                    \
    }                                                                                                      \
  } while (0)

if constexpr (USE_ALL_WS) {
  for (int i = int(tid); i < KG * BM; i += NT) {
    const int b = i / BM;
    const int r = i % BM;
    sx[b * BM + r] = XS[size_t(b) * xs_rows + size_t(rmap_s[r])];
  }
  TNX_M36_LOAD_XA(0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  TNX_M36_RUN_CHUNK(0, KG);
} else {
  for (int g0 = 0; g0 < KG; g0 += SG_B) {
    if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cnt = min(SG_B, KG - g0);
    for (int i = int(tid); i < cnt * BM; i += NT) {
      const int b = i / BM;
      const int r = i % BM;
      sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(rmap_s[r])];
    }
    for (int i = int(tid); i < cnt * BN; i += NT) {
      const int col = i / cnt;
      const int b = i % cnt;
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g0 + b);
      sw0[b * BN + col] = WS_GU[ws_off];
      sw1[b * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];
    }
    TNX_M36_LOAD_XA(g0 * FG);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TNX_M36_RUN_CHUNK(g0, cnt);
  }
}

#define TNX_M36_SILU(gv_)                                                                                   \
  ((FAST_SILU != 0) ? ((gv_) / (1.0f + metal::fast::exp2(-(gv_) * 1.4426950408889634f)))                   \
                    : ((gv_) / (1.0f + metal::exp(-(gv_)))))

if (tr0 == BM) {
  auto dT = op_m.template get_destination_cooperative_tensor<
      a_tensor,
      decltype(tWg.template slice<BK, BN>(0, 0)), OUT_T>();
  #pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) {
    const float gv = acc_g[i];
    dT[i] = hover ? OUT_T(TNX_NAN) : OUT_T(TNX_M36_SILU(gv) * acc_u[i]);
  }
  tensor<device OUT_T, dextents<int32_t, 2>, tensor_inline> tY(
      TNX_M36_ACT_SW + size_t(row_s0) * size_t(INTER) + size_t(col_base),
      dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, INTER}));
  dT.store(tY);
} else {
  if (hfull) {
    #pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
      if (r_c < tr0) {
        const float gv = acc_g[i];
        const float sv = hover ? TNX_NAN : (TNX_M36_SILU(gv) * acc_u[i]);
        TNX_M36_ACT_SW[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = OUT_T(sv);
      }
    }
  } else {
    #pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
      if (r_c < tr0) {
        const float gv = acc_g[i];
        const float sv = hover ? TNX_NAN : (TNX_M36_SILU(gv) * acc_u[i]);
        TNX_M36_ACT_SW[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = OUT_T(sv);
      }
    }
  }
}
  }
  if constexpr (E_RANGE_T == 0) break;
}

#undef TNX_M36_ACT_SW
#undef TNX_M36_SILU
#undef TNX_M36_RUN_CHUNK
#undef TNX_M36_ACC_STEP
#undef TNX_M36_LOAD_XA
#undef TNX_M36_LOAD_XA_AT

#elif FUSED_MOE_MODE == 37

#ifndef M37_PIPE
#define M37_PIPE 0
#endif

// Direct-gather Stage-1 HINT8 GEMM + Fused SwiGLU + FWHT256 + INT8 Quant -> ACT_Q [total_pairs, INTER], ACT_S [INTER/256, total_pairs].
// Gathers XQ[RMAP[r]] directly into BM x BK(128) SMEM and reuses SMEM for OT_ROWS x 256 float epilogue (<= 16 KB).
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = 256, BK = 128, FG = 256, KG = K / FG, NSG = NSG_T, NT = 32 * NSG, CAP = (BM * BN) / NT;
constexpr int SUB_N = BM_IN / BM;
#if M37_PIPE != 0
static_assert(BM == 32 && NSG == 8 && (KG % 2) == 0, "MODE 37 M37_PIPE requires BM=32, NSG=8, KG even");
constexpr int SG_B_EFF = 2;
constexpr int N_XA_BUF = 2;
#else
constexpr int SG_B = (BM == 32) ? (KG < 4 ? KG : 4) : (KG < 2 ? KG : 2);
constexpr int SG_B_EFF = SG_B;
constexpr int N_XA_BUF = 1;
#endif
static_assert(K >= FG && K % FG == 0 && INTER >= FG && INTER % FG == 0, "invalid MODE 37 shapes");
static_assert(BM == 32 || BM == 64, "MODE 37 BM_T must be 32 or 64");
static_assert(BM_IN == 64, "MODE 37 BM_IN must be 64");
static_assert((BM == 32 && NSG == 8) || (BM == 64 && NSG == 16), "MODE 37 requires NSG=8 for BM=32 or NSG=16 for BM=64");
static_assert(FAST_SILU == 0 || FAST_SILU == 1, "invalid MODE 37 FAST_SILU");

constexpr int XA_BYTES = BM * BK;
constexpr int RMAP_BYTES = BM * 4;
constexpr int SC_BYTES = SG_B_EFF * (BM + 2 * BN) * 4;
constexpr int COMP_BYTES = N_XA_BUF * XA_BYTES + RMAP_BYTES + SC_BYTES;
constexpr int OT_ROWS = NSG;
constexpr int OT_BYTES = OT_ROWS * 256 * 4;
constexpr int SMEM = COMP_BYTES > OT_BYTES ? COMP_BYTES : OT_BYTES;
static_assert(SMEM <= 16384, "MODE 37 SMEM must fit in 16 KB");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const uint tc = TCOUNT[0];
const uint nb_i = uint(INTER / 256);
const uint tile_raw = (TILE_X != 0) ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint ig = (TILE_X != 0) ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
if (tc == 0u || ig >= nb_i || tile >= tc) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
const int row_s0 = int(td.x) + sub_off;
const uint ex = td.y;
const device int8_t* w_ex_ptr = TNX_S1_W_PTR(ex);
const int tr0 = min(BM, int(td.z + td.w) - sub_off);
if (tr0 <= 0) return;

const int col_base = int(ig) * 256;
const size_t xs_rows = size_t(XS_shape[1]);
const size_t total_pairs = size_t(RMAP_shape[0]);
const size_t wg_off = size_t(col_base) * size_t(K);
const size_t wu_off = size_t(INTER + col_base) * size_t(K);

#if M37_PIPE != 0
threadgroup int8_t* xa0 = (threadgroup int8_t*)smem;
threadgroup int8_t* xa1 = xa0 + XA_BYTES;
threadgroup float* sx = (threadgroup float*)(smem + 2 * XA_BYTES);
threadgroup float* sw0 = sx + SG_B_EFF * BM;
threadgroup float* sw1 = sw0 + SG_B_EFF * BN;
threadgroup uint* rmap_s = (threadgroup uint*)(smem + 2 * XA_BYTES + SC_BYTES);
#else
threadgroup int8_t* xa = (threadgroup int8_t*)smem;
threadgroup float* sx = (threadgroup float*)(smem + XA_BYTES);
threadgroup float* sw0 = sx + SG_B_EFF * BM;
threadgroup float* sw1 = sw0 + SG_B_EFF * BN;
threadgroup uint* rmap_s = (threadgroup uint*)(smem + XA_BYTES + SC_BYTES);
#endif

if (int(tid) < BM) {
  rmap_s[tid] = RMAP[size_t(row_s0) + size_t(min(int(tid), tr0 - 1))];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr int VEC_PER_ROW = BK / 16;
constexpr int ROWS_PER_PASS = NT / VEC_PER_ROW;
constexpr int N_PASSES = BM / ROWS_PER_PASS;
static_assert(N_PASSES >= 1 && BM % ROWS_PER_PASS == 0 && (NT % VEC_PER_ROW) == 0, "invalid MODE 37 gather passes");
const int r0_ld = int(tid) / VEC_PER_ROW;
const int k_ld = (int(tid) % VEC_PER_ROW) * 16;
size_t xq_row_off[N_PASSES];
#pragma clang loop unroll(full)
for (int p = 0; p < N_PASSES; ++p) {
  const int r = p * ROWS_PER_PASS + r0_ld;
  xq_row_off[p] = size_t(rmap_s[r]) * size_t(K) + size_t(k_ld);
}

using a_tensor = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>;
using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
#if M37_PIPE == 0
a_tensor sXa(xa, extents<int, BK, BM>(), array<int, 2>({1, BK}));
#endif
mat_i8_t tWg((device int8_t*)w_ex_ptr + wg_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
mat_i8_t tWu((device int8_t*)w_ex_ptr + wu_off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto c0 = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(tWg.template slice<BK, BN>(0, 0)), int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc_g[CAP];
float acc_u[CAP];

#define TNX_M37_LOAD_XA_TO(DST_, K_OFF_)                                                        \
  do {                                                                                          \
    threadgroup int8_t* const dst_ = (DST_);                                                    \
    const size_t ko_ = size_t(K_OFF_);                                                          \
    _Pragma("clang loop unroll(full)")                                                          \
    for (int p_ = 0; p_ < N_PASSES; ++p_) {                                                     \
      const int r_ = p_ * ROWS_PER_PASS + r0_ld;                                                \
      *(threadgroup uint4*)(dst_ + size_t(r_) * size_t(BK) + size_t(k_ld)) =                    \
          *(const device uint4*)(XQ + xq_row_off[p_] + ko_);                                    \
    }                                                                                           \
  } while (0)

#define TNX_M37_ACC_STEP(IS_FIRST_, SXB_, SWB_, ACC_)                                                      \
  do {                                                                                                     \
    if (IS_FIRST_) {                                                                                       \
      if (hfull) {                                                                                         \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]); \
      } else {                                                                                             \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]); \
      }                                                                                                    \
    } else {                                                                                               \
      if (hfull) {                                                                                         \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      } else {                                                                                             \
        _Pragma("clang loop unroll(full)")                                                                 \
        TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                                    \
    }                                                                                                      \
  } while (0)

#if M37_PIPE != 0
#define TNX_M37_LOAD_SCALES(G0_)                                                                \
  do {                                                                                          \
    const int g0_sc_ = (G0_);                                                                   \
    for (int i_ = int(tid); i_ < SG_B_EFF * BM; i_ += NT) {                                     \
      const int b_sc_ = i_ / BM;                                                                \
      const int r_sc_ = i_ % BM;                                                                \
      sx[b_sc_ * BM + r_sc_] = XS[size_t(g0_sc_ + b_sc_) * xs_rows + size_t(rmap_s[r_sc_])];    \
    }                                                                                           \
    if (int(tid) < BN) {                                                                        \
      const int col_ = int(tid);                                                                \
      const size_t ws_off_ = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col_)) * size_t(KG) + size_t(g0_sc_); \
      const float2 vg_ = *(const device float2*)(WS_GU + ws_off_);                              \
      const float2 vu_ = *(const device float2*)(WS_GU + ws_off_ + size_t(INTER) * size_t(KG)); \
      sw0[0 * BN + col_] = vg_.x;                                                               \
      sw0[1 * BN + col_] = vg_.y;                                                               \
      sw1[0 * BN + col_] = vu_.x;                                                               \
      sw1[1 * BN + col_] = vu_.y;                                                               \
    }                                                                                           \
  } while (0)

TNX_M37_LOAD_SCALES(0);
TNX_M37_LOAD_XA_TO(xa0, 0);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int g0 = 0; g0 < KG; g0 += SG_B_EFF) {
  constexpr int CHUNK_STEPS = SG_B_EFF * 2;
  for (int step = 0; step < CHUNK_STEPS; ++step) {
    const int b = step >> 1;
    const int hk = step & 1;
    const int g = g0 + b;
    const int k_off = g * FG + hk * BK;
    const int cur = step & 1;
    const int nxt = 1 - cur;
    const threadgroup float* sxb = sx + b * BM;
    const threadgroup float* sw0b = sw0 + b * BN;
    const threadgroup float* sw1b = sw1 + b * BN;

    if (step + 1 < CHUNK_STEPS) {
      TNX_M37_LOAD_XA_TO((nxt == 0 ? xa0 : xa1), k_off + BK);
    } else if (g0 + SG_B_EFF < KG) {
      TNX_M37_LOAD_XA_TO(xa0, (g0 + SG_B_EFF) * FG);
    }

    a_tensor sXa_cur((cur == 0) ? xa0 : xa1, extents<int, BK, BM>(), array<int, 2>({1, BK}));
    auto sbg = tWg.template slice<BK, BN>(k_off, 0);
    op_m.run(sXa_cur, sbg, c0);
    TNX_M37_ACC_STEP(g == 0 && hk == 0, sxb, sw0b, acc_g);
    auto sbu = tWu.template slice<BK, BN>(k_off, 0);
    op_m.run(sXa_cur, sbu, c0);
    TNX_M37_ACC_STEP(g == 0 && hk == 0, sxb, sw1b, acc_u);

    if (step + 1 < CHUNK_STEPS) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (g0 + SG_B_EFF < KG) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TNX_M37_LOAD_SCALES(g0 + SG_B_EFF);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
#undef TNX_M37_LOAD_SCALES
#else
#define TNX_M37_LOAD_XA(K_OFF_) TNX_M37_LOAD_XA_TO(xa, K_OFF_)
for (int g0 = 0; g0 < KG; g0 += SG_B) {
  if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = min(SG_B, KG - g0);
  for (int i = int(tid); i < cnt * BM; i += NT) {
    const int b = i / BM;
    const int r = i % BM;
    sx[b * BM + r] = XS[size_t(g0 + b) * xs_rows + size_t(rmap_s[r])];
  }
  if (SG_B == 4 && (KG % 4) == 0 && BN <= NT && cnt == 4) {
    if (int(tid) < BN) {
      const int col = int(tid);
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g0);
      const float4 vg = *(const device float4*)(WS_GU + ws_off);
      const float4 vu = *(const device float4*)(WS_GU + ws_off + size_t(INTER) * size_t(KG));
      sw0[0 * BN + col] = vg.x;
      sw0[1 * BN + col] = vg.y;
      sw0[2 * BN + col] = vg.z;
      sw0[3 * BN + col] = vg.w;
      sw1[0 * BN + col] = vu.x;
      sw1[1 * BN + col] = vu.y;
      sw1[2 * BN + col] = vu.z;
      sw1[3 * BN + col] = vu.w;
    }
  } else if (SG_B == 2 && (KG % 2) == 0 && BN <= NT && cnt == 2) {
    if (int(tid) < BN) {
      const int col = int(tid);
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g0);
      const float2 vg = *(const device float2*)(WS_GU + ws_off);
      const float2 vu = *(const device float2*)(WS_GU + ws_off + size_t(INTER) * size_t(KG));
      sw0[0 * BN + col] = vg.x;
      sw0[1 * BN + col] = vg.y;
      sw1[0 * BN + col] = vu.x;
      sw1[1 * BN + col] = vu.y;
    }
  } else {
    for (int i = int(tid); i < cnt * BN; i += NT) {
      const int col = i / cnt;
      const int b = i % cnt;
      const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g0 + b);
      sw0[b * BN + col] = WS_GU[ws_off];
      sw1[b * BN + col] = WS_GU[ws_off + size_t(INTER) * size_t(KG)];
    }
  }
  TNX_M37_LOAD_XA(g0 * FG);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b = 0; b < cnt; ++b) {
    const int g = g0 + b;
    const threadgroup float* sxb = sx + b * BM;
    const threadgroup float* sw0b = sw0 + b * BN;
    const threadgroup float* sw1b = sw1 + b * BN;
    _Pragma("clang loop unroll(full)")
    for (int hk = 0; hk < 2; ++hk) {
      const int k_off = g * FG + hk * BK;
      if (b > 0 || hk > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TNX_M37_LOAD_XA(k_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      auto sbg = tWg.template slice<BK, BN>(k_off, 0);
      op_m.run(sXa, sbg, c0);
      TNX_M37_ACC_STEP(g == 0 && hk == 0, sxb, sw0b, acc_g);
      auto sbu = tWu.template slice<BK, BN>(k_off, 0);
      op_m.run(sXa, sbu, c0);
      TNX_M37_ACC_STEP(g == 0 && hk == 0, sxb, sw1b, acc_u);
    }
  }
}
#undef TNX_M37_LOAD_XA
#endif

#define TNX_M37_SILU(gv_)                                                                                   \
  ((FAST_SILU != 0) ? ((gv_) / (1.0f + metal::fast::exp2(-(gv_) * 1.4426950408889634f)))                   \
                    : ((gv_) / (1.0f + metal::exp(-(gv_)))))

#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) {
  const float gv = acc_g[i];
  acc_g[i] = hover ? TNX_NAN : (TNX_M37_SILU(gv) * acc_u[i]);
}

threadgroup float* ot = (threadgroup float*)smem;
#if M37_PIPE != 0
constexpr int N_OT_CH = BM / OT_ROWS;
ulong ot_mask[N_OT_CH];
#pragma clang loop unroll(full)
for (int h = 0; h < N_OT_CH; ++h) ot_mask[h] = 0ul;
if (hfull) {
  #pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
    if (r_c < tr0) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
} else {
  #pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
    if (r_c < tr0) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
}
for (int h = 0; h < N_OT_CH; ++h) {
  const int r_base = h * OT_ROWS;
  if (r_base >= tr0) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask[h], CAP, c0, i, r_c, n_c) {
    ot[(r_c - r_base) * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc_g[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lr = int(sgid);
  const int row_local = r_base + lr;
  if (row_local < tr0) {
    const int row_out = row_s0 + row_local;
    const int col0 = int(lane) * 8;
    const uint smask = tnx_sign_mask8(size_t(col_base) + size_t(col0));
    float v[8];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      const float x = ot[lr * 256 + r * 32 + int(lane)];
      v[r] = ((smask >> uint(r)) & 1u) != 0u ? -x : x;
    }
    TNX_FWHT256_UNSCALED(v, 0, lane);
    float t = 0.0f;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
    const float a = simd_max(t) * 0.0625f;
    const float sv = hover ? TNX_NAN : max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(0.0625f, sv);
    char4 q0, q1;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(ACT_Q + size_t(row_out) * size_t(INTER) + size_t(col_base + col0)) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) ACT_S[size_t(ig) * total_pairs + size_t(row_out)] = sv;
  }
}
#else
for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
  const int r_base = h * OT_ROWS;
  if (r_base >= tr0) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hfull) {
    _Pragma("clang loop unroll(full)")
    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
      const int lr_s = r_c - r_base;
      if (lr_s >= 0 && lr_s < OT_ROWS) {
        ot[lr_s * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc_g[i];
      }
    }
  } else {
    _Pragma("clang loop unroll(full)")
    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
      const int lr_s = r_c - r_base;
      if (lr_s >= 0 && lr_s < OT_ROWS) {
        ot[lr_s * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc_g[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lr = int(sgid);
  const int row_local = r_base + lr;
  if (row_local < tr0) {
    const int row_out = row_s0 + row_local;
    const int col0 = int(lane) * 8;
    const uint smask = tnx_sign_mask8(size_t(col_base) + size_t(col0));
    float v[8];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 8; ++r) {
      const float x = ot[lr * 256 + r * 32 + int(lane)];
      v[r] = ((smask >> uint(r)) & 1u) != 0u ? -x : x;
    }
    TNX_FWHT256(v, 0, lane);
    float t = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
    const float a = simd_max(t);
    const float sv = hover ? TNX_NAN : max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
    char4 q0, q1;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(ACT_Q + size_t(row_out) * size_t(INTER) + size_t(col_base + col0)) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) ACT_S[size_t(ig) * total_pairs + size_t(row_out)] = sv;
  }
}
#endif

#undef TNX_M37_SILU
#undef TNX_M37_ACC_STEP
#undef TNX_M37_LOAD_XA_TO

#elif FUSED_MOE_MODE == 38

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

// Zero-dispatch deduplicated multi-token Stage-2 HINT8 gather-GEMV + weighted sum (+ optional shared residual):
//   ACT_ROT [TOTAL_PAIRS, INTER] AT
//   W_DN    [E, K_OUT, INTER] int8
//   WS_DN   [E, K_OUT, INTER / 256] float
//   INDS    [TOTAL_PAIRS] IND_T
//   SCORES  [TOTAL_PAIRS] SC_T
//   SHARED  [M_TOK, K_OUT] (when WITH_SHARED != 0)
//   GATE    [M_TOK] (when WITH_SHARED != 0)
// -> OUT    [M_TOK, K_OUT] T
// Grid: (ceil(K_OUT / NSG) * (NSG * 32), 1, 1), TG: (NSG * 32, 1, 1).
static_assert(M_TOK >= 2 && M_TOK <= 8 && TOTAL_PAIRS >= 1 && TOTAL_PAIRS <= 64, "invalid MODE 38 M_TOK/TOTAL_PAIRS");
static_assert(INTER >= 256 && (INTER % 256) == 0, "INTER must be a multiple of 256");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

threadgroup uint tg_inds[TOTAL_PAIRS];
threadgroup float tg_scores[TOTAL_PAIRS];
threadgroup uint u_exp[TOTAL_PAIRS];
threadgroup uint u_off[TOTAL_PAIRS + 1];
threadgroup uint u_pair[TOTAL_PAIRS];
threadgroup uint u_tok[TOTAL_PAIRS];
threadgroup float u_sc[TOTAL_PAIRS];
threadgroup uint u_cnt_tg;

if (tid < uint(TOTAL_PAIRS)) {
  tg_inds[tid] = uint(INDS[tid]);
  tg_scores[tid] = float(SCORES[tid]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  bool seen[TOTAL_PAIRS];
  for (int i = 0; i < TOTAL_PAIRS; ++i) seen[i] = false;
  uint uc = 0u;
  uint pos = 0u;
  for (int i = 0; i < TOTAL_PAIRS; ++i) {
    if (seen[i]) continue;
    const uint ex = tg_inds[i];
    u_exp[uc] = ex;
    u_off[uc] = pos;
    for (int j = i; j < TOTAL_PAIRS; ++j) {
      if (!seen[j] && tg_inds[j] == ex) {
        seen[j] = true;
        u_pair[pos] = uint(j);
        u_tok[pos] = uint(j / TOPK);
        u_sc[pos] = tg_scores[j];
        ++pos;
      }
    }
    ++uc;
  }
  u_off[uc] = pos;
  u_cnt_tg = uc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int n = int(threadgroup_position_in_grid.x) * NSG + int(sgid);
if (n >= K_OUT) return;

const uint u_cnt = u_cnt_tg;
const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int nb = INTER / 256;
const int n_pairs256 = INTER / 512;

float tok_acc[M_TOK];
#pragma clang loop unroll(full)
for (int t = 0; t < M_TOK; ++t) tok_acc[t] = 0.0f;

if constexpr (INTER == 512) {
  const uint k0 = half_sg * 256u + sub * 16u;
  const uint ex0 = u_exp[0];
  uint4 wq_cur = *(const device uint4*)(W_DN + (size_t(ex0) * size_t(K_OUT) + size_t(n)) * 512u + k0);
  float ws_cur = WS_DN[(size_t(ex0) * size_t(K_OUT) + size_t(n)) * 2u + half_sg];

  for (uint u = 0u; u < u_cnt; ++u) {
    uint4 wq_nxt = uint4(0);
    float ws_nxt = 0.0f;
    if (u + 1u < u_cnt) {
      const uint ex_n = u_exp[u + 1u];
      wq_nxt = *(const device uint4*)(W_DN + (size_t(ex_n) * size_t(K_OUT) + size_t(n)) * 512u + k0);
      ws_nxt = WS_DN[(size_t(ex_n) * size_t(K_OUT) + size_t(n)) * 2u + half_sg];
    }
    const char4 c0 = as_type<char4>(wq_cur.x);
    const char4 c1 = as_type<char4>(wq_cur.y);
    const char4 c2 = as_type<char4>(wq_cur.z);
    const char4 c3 = as_type<char4>(wq_cur.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));

    const uint o0 = u_off[u];
    const uint o1 = u_off[u + 1u];
    for (uint idx = o0; idx < o1; ++idx) {
      const device AT* xp = ACT_ROT + size_t(u_pair[idx]) * 512u + k0;
      const float4 x0 = float4(*(const device vec<AT, 4>*)(xp));
      const float4 x1 = float4(*(const device vec<AT, 4>*)(xp + 4u));
      const float4 x2 = float4(*(const device vec<AT, 4>*)(xp + 8u));
      const float4 x3 = float4(*(const device vec<AT, 4>*)(xp + 12u));
      const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
      const float expert_total = simd_sum(dot_val * ws_cur);
      tok_acc[u_tok[idx]] = metal::fma(expert_total, u_sc[idx], tok_acc[u_tok[idx]]);
    }
    wq_cur = wq_nxt;
    ws_cur = ws_nxt;
  }
} else {
  for (uint u = 0u; u < u_cnt; ++u) {
    const uint ex = u_exp[u];
    const device int8_t* w_row = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER);
    const device float* ws_row = WS_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(nb);
    const uint o0 = u_off[u];
    const uint o1 = u_off[u + 1u];
    for (uint base = o0; base < o1; base += uint(M_TOK)) {
      const uint cnt = metal::min(uint(M_TOK), o1 - base);
      float p_acc[M_TOK];
#pragma clang loop unroll(full)
      for (int c = 0; c < M_TOK; ++c) p_acc[c] = 0.0f;
      for (int step = 0; step < n_pairs256; ++step) {
        const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
        const uint g = uint(step) * 2u + half_sg;
        const uint4 wq = *(const device uint4*)(w_row + k0);
        const float ws_v = ws_row[g];
        const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
        const char4 c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
        for (uint c = 0u; c < cnt; ++c) {
          const device AT* xp = ACT_ROT + size_t(u_pair[base + c]) * size_t(INTER) + k0;
          const float4 x0 = float4(*(const device vec<AT, 4>*)(xp));
          const float4 x1 = float4(*(const device vec<AT, 4>*)(xp + 4u));
          const float4 x2 = float4(*(const device vec<AT, 4>*)(xp + 8u));
          const float4 x3 = float4(*(const device vec<AT, 4>*)(xp + 12u));
          const float dv = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
          p_acc[c] = metal::fma(dv, ws_v, p_acc[c]);
        }
      }
      if ((nb & 1) != 0) {
        const uint g = uint(n_pairs256 * 2);
        const uint k0 = g * 256u + lane * 8u;
        const uint2 wq = *(const device uint2*)(w_row + k0);
        const float ws_v = ws_row[g];
        const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        for (uint c = 0u; c < cnt; ++c) {
          const device AT* xp = ACT_ROT + size_t(u_pair[base + c]) * size_t(INTER) + k0;
          const float4 x0 = float4(*(const device vec<AT, 4>*)(xp));
          const float4 x1 = float4(*(const device vec<AT, 4>*)(xp + 4u));
          const float dv = metal::dot(w0, x0) + metal::dot(w1, x1);
          p_acc[c] = metal::fma(dv, ws_v, p_acc[c]);
        }
      }
      for (uint c = 0u; c < cnt; ++c) {
        const float expert_total = simd_sum(p_acc[c]);
        const uint idx = base + c;
        tok_acc[u_tok[idx]] = metal::fma(expert_total, u_sc[idx], tok_acc[u_tok[idx]]);
      }
    }
  }
}

if (lane == 0u) {
#pragma clang loop unroll(full)
  for (int tok = 0; tok < M_TOK; ++tok) {
    float v = tok_acc[tok];
#if WITH_SHARED != 0
    const float sg = 1.0f / (1.0f + metal::exp(-float(GATE[tok])));
    v = metal::fma(float(SHARED[size_t(tok) * size_t(K_OUT) + size_t(n)]), sg, v);
#endif
    OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = T(v);
  }
}

#elif FUSED_MOE_MODE == 39

// Zero-dispatch deduplicated multi-token Stage-1 HINT8 gather-GEMV (`0 B` SMEM):
//   X_ROT  [M_TOK, K] XT
//   W_GU   [E, N_OUT, K] int8
//   WS_GU  [E, N_OUT, K / 256] float
//   INDS   [TOTAL_PAIRS] IND_T
// -> Y1    [TOTAL_PAIRS, N_OUT] OT
// Grid: (ceil(N_OUT / (NSG * ROWS_SG)) * (NSG * 32), TOTAL_PAIRS, 1), TG: (NSG * 32, 1, 1).
static_assert(M_TOK >= 2 && M_TOK <= 8 && TOTAL_PAIRS >= 1 && TOTAL_PAIRS <= 64, "invalid MODE 39 M_TOK/TOTAL_PAIRS");
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");
static_assert(ROWS_SG == 1 || ROWS_SG == 2, "ROWS_SG must be 1 or 2");

const uint pair = threadgroup_position_in_grid.y;
const uint my_ex = uint(INDS[pair]);
uint seen_before = 0u;
for (uint p = 0u; p < pair; ++p) {
  if (uint(INDS[p]) == my_ex) ++seen_before;
}
if ((seen_before % uint(M_TOK)) != 0u) return;

uint plist[M_TOK];
uint xrow[M_TOK];
uint cnt = 0u;
for (uint p = pair; p < uint(TOTAL_PAIRS); ++p) {
  if (uint(INDS[p]) == my_ex) {
    plist[cnt] = p;
    xrow[cnt] = p / uint(TOPK);
    ++cnt;
    if (cnt == uint(M_TOK)) break;
  }
}

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int nb = K / 256;

float acc[M_TOK];
#pragma clang loop unroll(full)
for (int i = 0; i < M_TOK; ++i) acc[i] = 0.0f;

if constexpr (ROWS_SG == 2) {
  const uint row_in_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n = int(threadgroup_position_in_grid.x) * (NSG * 2) + int(sgid) * 2 + int(row_in_sg);
  const bool live_n = n < N_OUT;
  const int n_safe = min(n, N_OUT - 1);
  const device int8_t* w_row = W_GU + (size_t(my_ex) * size_t(N_OUT) + size_t(n_safe)) * size_t(K);
  const device float* ws_row = WS_GU + (size_t(my_ex) * size_t(N_OUT) + size_t(n_safe)) * size_t(nb);

  uint4 w4_cur = *(const device uint4*)(w_row + sub * 16u);
  float ws_cur = ws_row[0];
  for (int g = 0; g < nb; ++g) {
    uint4 w4_nxt = uint4(0);
    float ws_nxt = 0.0f;
    if (g + 1 < nb) {
      w4_nxt = *(const device uint4*)(w_row + uint(g + 1) * 256u + sub * 16u);
      ws_nxt = ws_row[g + 1];
    }
    const uint k0 = uint(g) * 256u + sub * 16u;
    const char4 c0 = as_type<char4>(w4_cur.x), c1 = as_type<char4>(w4_cur.y);
    const char4 c2 = as_type<char4>(w4_cur.z), c3 = as_type<char4>(w4_cur.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    for (uint i = 0u; i < cnt; ++i) {
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(X_ROT + size_t(xrow[i]) * size_t(K) + k0);
      const float dv = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1])) +
                       metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
      acc[i] = metal::fma(dv, ws_cur, acc[i]);
    }
    w4_cur = w4_nxt;
    ws_cur = ws_nxt;
  }
  for (uint i = 0u; i < cnt; ++i) {
    acc[i] += simd_shuffle_xor(acc[i], 1);
    acc[i] += simd_shuffle_xor(acc[i], 2);
    acc[i] += simd_shuffle_xor(acc[i], 4);
    acc[i] += simd_shuffle_xor(acc[i], 8);
    if (sub == 0u && live_n) {
      Y1[size_t(plist[i]) * size_t(N_OUT) + size_t(n_safe)] = OT(acc[i]);
    }
  }
} else {
  const int n = int(threadgroup_position_in_grid.x) * NSG + int(sgid);
  if (n >= N_OUT) return;
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n_pairs256 = K / 512;
  const device int8_t* w_row = W_GU + (size_t(my_ex) * size_t(N_OUT) + size_t(n)) * size_t(K);
  const device float* ws_row = WS_GU + (size_t(my_ex) * size_t(N_OUT) + size_t(n)) * size_t(nb);

  if (n_pairs256 > 0) {
    uint4 w4_cur = *(const device uint4*)(w_row + half_sg * 256u + sub * 16u);
    float ws_cur = ws_row[half_sg];
    for (int step = 0; step < n_pairs256; ++step) {
      const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
      uint4 w4_nxt = uint4(0);
      float ws_nxt = 0.0f;
      if (step + 1 < n_pairs256) {
        w4_nxt = *(const device uint4*)(w_row + uint(step + 1) * 512u + half_sg * 256u + sub * 16u);
        ws_nxt = ws_row[uint(step + 1) * 2u + half_sg];
      }
      const char4 c0 = as_type<char4>(w4_cur.x), c1 = as_type<char4>(w4_cur.y);
      const char4 c2 = as_type<char4>(w4_cur.z), c3 = as_type<char4>(w4_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      for (uint i = 0u; i < cnt; ++i) {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(X_ROT + size_t(xrow[i]) * size_t(K) + k0);
        const float dv = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1])) +
                         metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
        acc[i] = metal::fma(dv, ws_cur, acc[i]);
      }
      w4_cur = w4_nxt;
      ws_cur = ws_nxt;
    }
  }
  if ((nb & 1) != 0) {
    const uint g = uint(n_pairs256 * 2);
    const uint k0 = g * 256u + lane * 8u;
    const uint2 wq = *(const device uint2*)(w_row + k0);
    const float ws_v = ws_row[g];
    const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    for (uint i = 0u; i < cnt; ++i) {
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(X_ROT + size_t(xrow[i]) * size_t(K) + k0);
      const float dv = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1]));
      acc[i] = metal::fma(dv, ws_v, acc[i]);
    }
  }
  for (uint i = 0u; i < cnt; ++i) {
    const float tot = simd_sum(acc[i]);
    if (lane == 0u) {
      Y1[size_t(plist[i]) * size_t(N_OUT) + size_t(n)] = OT(tot);
    }
  }
}

#elif FUSED_MOE_MODE == 40

// Decode Wave 5 Multi-token weight-shared MoE prologue (`M_TOK = 1..7`, K multiple of 256):
//   tg_x < M_TOK:  RotateBlock(X[tg_x]) -> X_ROT[tg_x] + shared_expert_gate dot -> SG_LOGIT[tg_x]
//   tg_x >= M_TOK: Router GEMV reading W_R ONCE across all M_TOK rows -> R_LOGITS[0..M_TOK-1, E]
// Grid: ((M_TOK + E / 8) * 256, 1, 1), TG: (256, 1, 1).
static_assert(M_TOK >= 1 && M_TOK <= 7, "M_TOK must be 1..7");
static_assert(K >= 256 && (K % 256) == 0 && K <= 4096, "K must be a multiple of 256 up to 4096");
static_assert(E >= 8 && (E % 8) == 0, "E must be a multiple of 8");
constexpr int NSG = 8;
constexpr int NB = K / 256;
constexpr int MAX_C = (NB + NSG - 1) / NSG;
constexpr int K_TILE = (M_TOK * K * 2 <= 14336) ? K : (((K % 1024) == 0 && M_TOK * 1024 * 2 <= 14336) ? 1024 : 256);
constexpr int N_K_TILES = K / K_TILE;
constexpr int TK_CHUNK = K_TILE / (NSG * 4);
static_assert((K % K_TILE) == 0 && (TK_CHUNK % 4) == 0, "K_TILE/TK_CHUNK");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int tg_x = int(threadgroup_position_in_grid.x);

threadgroup bfloat x_tg[M_TOK * K_TILE] __attribute__((aligned(16)));
threadgroup float red_r[NSG * 4 * 8];

if (tg_x < M_TOK) {
  const int m = tg_x;
  const size_t x_row = size_t(m) * size_t(K);
  float sg_acc = 0.0f;
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(X + x_row + k_local);
      const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(X + x_row + k_local + 4u);
      const vec<bfloat, 4> w0 = *(const device vec<bfloat, 4>*)(W_SG + k_local);
      const vec<bfloat, 4> w1 = *(const device vec<bfloat, 4>*)(W_SG + k_local + 4u);
      const uint smask = tnx_sign_mask8(k_local);
      float rot_v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float vx0 = float(x0[r]);
        const float vx1 = float(x1[r]);
        sg_acc = metal::fma(vx0, float(w0[r]), sg_acc);
        sg_acc = metal::fma(vx1, float(w1[r]), sg_acc);
        rot_v[r] = (((smask >> r) & 1u) != 0u) ? -vx0 : vx0;
        rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -vx1 : vx1;
      }
      TNX_FWHT256(rot_v, 0, lane);
      *(device vec<XT, 4>*)(X_ROT + x_row + k_local) = vec<XT, 4>(XT(rot_v[0]), XT(rot_v[1]), XT(rot_v[2]), XT(rot_v[3]));
      *(device vec<XT, 4>*)(X_ROT + x_row + k_local + 4u) = vec<XT, 4>(XT(rot_v[4]), XT(rot_v[5]), XT(rot_v[6]), XT(rot_v[7]));
    }
  }
  const float ss = simd_sum(sg_acc);
  if (lane == 0u) red_r[sgid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_r[g];
    SG_LOGIT[m] = bfloat(tot);
  }
} else {
  const int col0 = (tg_x - M_TOK) * 8;
  const uint qtr_sg = lane >> 3;
  const uint col = lane & 7u;
  const uint slot_k = sgid * 4u + qtr_sg;
  const int k_start = int(slot_k) * TK_CHUNK;
  const int k_end = k_start + TK_CHUNK;
  const device bfloat* w_col = W_R + size_t(col0 + int(col));

  float acc[M_TOK];
#pragma clang loop unroll(full)
  for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

  for (int kt = 0; kt < N_K_TILES; ++kt) {
    if (kt > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k_base = kt * K_TILE;
    for (int m = 0; m < M_TOK; ++m) {
      const device bfloat* x_row = X + size_t(m) * size_t(K) + size_t(k_base);
      for (int kk = int(tid) * 8; kk < K_TILE; kk += 256 * 8) {
        *(threadgroup uint4*)(x_tg + size_t(m) * size_t(K_TILE) + size_t(kk)) = *(const device uint4*)(x_row + kk);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = k_start; k < k_end; k += 4) {
      const size_t wk0 = size_t(k_base + k);
      const float w0 = float(w_col[wk0 * size_t(E)]);
      const float w1 = float(w_col[(wk0 + 1u) * size_t(E)]);
      const float w2 = float(w_col[(wk0 + 2u) * size_t(E)]);
      const float w3 = float(w_col[(wk0 + 3u) * size_t(E)]);
#pragma clang loop unroll(full)
      for (int m = 0; m < M_TOK; ++m) {
        const threadgroup bfloat* xp = x_tg + size_t(m) * size_t(K_TILE) + size_t(k);
        acc[m] = metal::fma(float(xp[0]), w0, acc[m]);
        acc[m] = metal::fma(float(xp[1]), w1, acc[m]);
        acc[m] = metal::fma(float(xp[2]), w2, acc[m]);
        acc[m] = metal::fma(float(xp[3]), w3, acc[m]);
      }
    }
  }

  for (int m = 0; m < M_TOK; ++m) {
    if (m > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    red_r[int(slot_k) * 8 + int(col)] = acc[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < 8u) {
      float sum = 0.0f;
#pragma clang loop unroll(full)
      for (int g = 0; g < NSG * 4; ++g) sum += red_r[g * 8 + int(col)];
      R_LOGITS[size_t(m) * size_t(E) + size_t(col0) + size_t(col)] = bfloat(sum);
    }
  }
}

#elif FUSED_MOE_MODE == 41

// Decode Wave 5 Stage-1 HINT8 gather-GEMV with weight-shared dense shared_gate_up across M_TOK (`0 B` SMEM):
// Grid: (ceil(N_OUT / (NSG * ROWS_SG)) * (NSG * 32), TOTAL_PAIRS + 1, 1)
//   pair < TOTAL_PAIRS: routed expert token pair (same as MODE 24)
//   pair == TOTAL_PAIRS: shared expert across all M_TOK rows reading W_SGU/WS_SGU ONCE -> Y1[TOTAL_PAIRS + 0..M_TOK-1, :]
static_assert(M_TOK >= 1 && M_TOK <= 8, "M_TOK must be 1..8");
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");
static_assert(ROWS_SG == 1 || ROWS_SG == 2, "ROWS_SG must be 1 or 2");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint pair = threadgroup_position_in_grid.y;
const bool is_shared = (pair >= uint(TOTAL_PAIRS));
const int nb = K / 256;

if constexpr (ROWS_SG == 2) {
  const uint row_in_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n = int(threadgroup_position_in_grid.x) * (NSG * 2) + int(sgid) * 2 + int(row_in_sg);
  const bool live_n = n < N_OUT;
  const int n_safe = min(n, N_OUT - 1);

  if (is_shared) {
    float acc[M_TOK];
#pragma clang loop unroll(full)
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;
    const device int8_t* w_row = W_SGU + size_t(n_safe) * size_t(K);
    uint4 w4_cur = *(const device uint4*)(w_row + sub * 16u);
    float ws_cur = WS_SGU[size_t(n_safe)];
    for (int g = 0; g < nb; ++g) {
      uint4 w4_nxt = uint4(0);
      float ws_nxt = 0.0f;
      if (g + 1 < nb) {
        w4_nxt = *(const device uint4*)(w_row + uint(g + 1) * 256u + sub * 16u);
        ws_nxt = WS_SGU[size_t(g + 1) * size_t(N_OUT) + size_t(n_safe)];
      }
      const uint k0 = uint(g) * 256u + sub * 16u;
      const char4 c0 = as_type<char4>(w4_cur.x), c1 = as_type<char4>(w4_cur.y);
      const char4 c2 = as_type<char4>(w4_cur.z), c3 = as_type<char4>(w4_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
      for (int m = 0; m < M_TOK; ++m) {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(X_ROT + size_t(m) * size_t(K) + k0);
        const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1])) +
                              metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
        acc[m] = metal::fma(dot_val, ws_cur, acc[m]);
      }
      w4_cur = w4_nxt;
      ws_cur = ws_nxt;
    }
#pragma clang loop unroll(full)
    for (int m = 0; m < M_TOK; ++m) {
      acc[m] += simd_shuffle_xor(acc[m], 1);
      acc[m] += simd_shuffle_xor(acc[m], 2);
      acc[m] += simd_shuffle_xor(acc[m], 4);
      acc[m] += simd_shuffle_xor(acc[m], 8);
      if (sub == 0u && live_n) {
        Y1[size_t(TOTAL_PAIRS + m) * size_t(N_OUT) + size_t(n_safe)] = OT(acc[m]);
      }
    }
  } else {
    const uint x_row = pair / uint(TOPK);
    const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);
    const uint ex = uint(INDS[pair]);
    const device int8_t* w_row = W_GU + (size_t(ex) * size_t(N_OUT) + size_t(n_safe)) * size_t(K);
    const device float* ws_row = WS_GU + (size_t(ex) * size_t(N_OUT) + size_t(n_safe)) * size_t(nb);
    float acc = 0.0f;
    uint4 w4_cur = *(const device uint4*)(w_row + sub * 16u);
    float ws_cur = ws_row[0];
    for (int g = 0; g < nb; ++g) {
      uint4 w4_nxt = uint4(0);
      float ws_nxt = 0.0f;
      if (g + 1 < nb) {
        w4_nxt = *(const device uint4*)(w_row + uint(g + 1) * 256u + sub * 16u);
        ws_nxt = ws_row[g + 1];
      }
      const uint k0 = uint(g) * 256u + sub * 16u;
      const char4 c0 = as_type<char4>(w4_cur.x), c1 = as_type<char4>(w4_cur.y);
      const char4 c2 = as_type<char4>(w4_cur.z), c3 = as_type<char4>(w4_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_ptr + k0);
      const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1])) +
                            metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
      acc = metal::fma(dot_val, ws_cur, acc);
      w4_cur = w4_nxt;
      ws_cur = ws_nxt;
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 8);
    if (sub == 0u && live_n) {
      Y1[size_t(pair) * size_t(N_OUT) + size_t(n_safe)] = OT(acc);
    }
  }
} else {
  const int n = int(threadgroup_position_in_grid.x) * NSG + int(sgid);
  if (n >= N_OUT) return;
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n_pairs256 = K / 512;

  if (is_shared) {
    float acc[M_TOK];
#pragma clang loop unroll(full)
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;
    const device int8_t* w_row = W_SGU + size_t(n) * size_t(K);
    for (int step = 0; step < n_pairs256; ++step) {
      const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
      const uint g = uint(step) * 2u + half_sg;
      const uint4 wq = *(const device uint4*)(w_row + k0);
      const float wsv = WS_SGU[size_t(g) * size_t(N_OUT) + size_t(n)];
      const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
      const char4 c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
      for (int m = 0; m < M_TOK; ++m) {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(X_ROT + size_t(m) * size_t(K) + k0);
        const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1])) +
                              metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
        acc[m] = metal::fma(dot_val, wsv, acc[m]);
      }
    }
    if ((nb & 1) != 0) {
      const uint g = uint(n_pairs256 * 2);
      const uint k0 = g * 256u + lane * 8u;
      const uint2 wq = *(const device uint2*)(w_row + k0);
      const float wsv = WS_SGU[size_t(g) * size_t(N_OUT) + size_t(n)];
      const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
#pragma clang loop unroll(full)
      for (int m = 0; m < M_TOK; ++m) {
        const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(X_ROT + size_t(m) * size_t(K) + k0);
        const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1]));
        acc[m] = metal::fma(dot_val, wsv, acc[m]);
      }
    }
#pragma clang loop unroll(full)
    for (int m = 0; m < M_TOK; ++m) {
      const float tot = simd_sum(acc[m]);
      if (lane == 0u) {
        Y1[size_t(TOTAL_PAIRS + m) * size_t(N_OUT) + size_t(n)] = OT(tot);
      }
    }
  } else {
    const uint x_row = pair / uint(TOPK);
    const device XT* x_ptr = X_ROT + size_t(x_row) * size_t(K);
    const uint ex = uint(INDS[pair]);
    const device int8_t* w_row = W_GU + (size_t(ex) * size_t(N_OUT) + size_t(n)) * size_t(K);
    const device float* ws_row = WS_GU + (size_t(ex) * size_t(N_OUT) + size_t(n)) * size_t(nb);
    float acc = 0.0f;
    for (int step = 0; step < n_pairs256; ++step) {
      const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
      const uint g = uint(step) * 2u + half_sg;
      const uint4 wq = *(const device uint4*)(w_row + k0);
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_ptr + k0);
      const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
      const char4 c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1])) +
                            metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
      acc = metal::fma(dot_val, ws_row[g], acc);
    }
    if ((nb & 1) != 0) {
      const uint g = uint(n_pairs256 * 2);
      const uint k0 = g * 256u + lane * 8u;
      const uint2 wq = *(const device uint2*)(w_row + k0);
      const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_ptr + k0);
      const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1]));
      acc = metal::fma(dot_val, ws_row[g], acc);
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
      Y1[size_t(pair) * size_t(N_OUT) + size_t(n)] = OT(total);
    }
  }
}

#elif FUSED_MOE_MODE == 44

// Deterministic fixed-order reduction of lossless MoE Stage-2 slot outputs [M * TOPK, K_STRIP]
// with optional fused shared-expert sigmoid-gated residual add:
//   Y[row, col] = OUT_T(sum_{s=0..TOPK-1} float(Y_SLOTS[(row * TOPK + s) * K_STRIP + col])
//                       [+ float(SHARED[row * K_FULL + N_OFF + col]) * sigmoid(float(GATE[row]))])
#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(M_ROWS)) return;

#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_STRIP)) return;

const size_t col_off = size_t(c_idx) * size_t(VEC_W);
const size_t k_stride = size_t(K_STRIP);
const size_t row_slot_base = size_t(row) * size_t(TOPK) * k_stride + col_off;

if constexpr (sizeof(SLOT_T) == 2 && sizeof(OUT_T) == 2 && VEC_W == 16) {
  float4 f0 = float4(0.0f);
  float4 f1 = float4(0.0f);
  float4 f2 = float4(0.0f);
  float4 f3 = float4(0.0f);
#pragma clang loop unroll(full)
  for (int s = 0; s < TOPK; ++s) {
    const device SLOT_T* p = Y_SLOTS + row_slot_base + size_t(s) * k_stride;
    const uint4 u0 = *(const device uint4*)(p);
    const uint4 u1 = *(const device uint4*)(p + 8u);
    f0 += float4(as_type<vec<SLOT_T, 4>>(u0.xy));
    f1 += float4(as_type<vec<SLOT_T, 4>>(u0.zw));
    f2 += float4(as_type<vec<SLOT_T, 4>>(u1.xy));
    f3 += float4(as_type<vec<SLOT_T, 4>>(u1.zw));
  }
#if WITH_SHARED != 0
  const size_t sh_base = size_t(row) * size_t(K_FULL) + size_t(N_OFF) + col_off;
  if constexpr (sizeof(SH_T) == 2) {
    const device SH_T* sp = SHARED + sh_base;
    const uint4 su0 = *(const device uint4*)(sp);
    const uint4 su1 = *(const device uint4*)(sp + 8u);
    f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su0.xy)), float4(sg), f0);
    f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su0.zw)), float4(sg), f1);
    f2 = metal::fma(float4(as_type<vec<SH_T, 4>>(su1.xy)), float4(sg), f2);
    f3 = metal::fma(float4(as_type<vec<SH_T, 4>>(su1.zw)), float4(sg), f3);
  } else {
    const device vec<SH_T, 4>* sp = (const device vec<SH_T, 4>*)(SHARED + sh_base);
    f0 = metal::fma(float4(sp[0]), float4(sg), f0);
    f1 = metal::fma(float4(sp[1]), float4(sg), f1);
    f2 = metal::fma(float4(sp[2]), float4(sg), f2);
    f3 = metal::fma(float4(sp[3]), float4(sg), f3);
  }
#endif
  const size_t out_base = size_t(row) * k_stride + col_off;
  *(device uint4*)(Y + out_base) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
  *(device uint4*)(Y + out_base + 8u) = uint4(as_type<uint2>(vec<OUT_T, 4>(f2)), as_type<uint2>(vec<OUT_T, 4>(f3)));
} else {
  float4 f0 = float4(0.0f);
  float4 f1 = float4(0.0f);
#pragma clang loop unroll(full)
  for (int s = 0; s < TOPK; ++s) {
    const device SLOT_T* p = Y_SLOTS + row_slot_base + size_t(s) * k_stride;
    const vec<SLOT_T, 4> v0 = *(const device vec<SLOT_T, 4>*)(p);
    f0 += float4(v0);
    if constexpr (VEC_W == 8) {
      const vec<SLOT_T, 4> v1 = *(const device vec<SLOT_T, 4>*)(p + 4u);
      f1 += float4(v1);
    }
  }

#if WITH_SHARED != 0
  const size_t sh_base = size_t(row) * size_t(K_FULL) + size_t(N_OFF) + col_off;
  if constexpr (sizeof(SH_T) == 2 && VEC_W == 8) {
    const uint4 su = *(const device uint4*)(SHARED + sh_base);
    f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
    f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
  } else {
    const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + sh_base);
    f0 = metal::fma(float4(s0), float4(sg), f0);
    if constexpr (VEC_W == 8) {
      const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + sh_base + 4u);
      f1 = metal::fma(float4(s1), float4(sg), f1);
    }
  }
#endif

  const size_t out_base = size_t(row) * k_stride + col_off;
  if constexpr (sizeof(OUT_T) == 2 && VEC_W == 8) {
    *(device uint4*)(Y + out_base) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
  } else {
    *(device vec<OUT_T, 4>*)(Y + out_base) = vec<OUT_T, 4>(f0);
    if constexpr (VEC_W == 8) {
      *(device vec<OUT_T, 4>*)(Y + out_base + 4u) = vec<OUT_T, 4>(f1);
    }
  }
}

#elif FUSED_MOE_MODE == 45

// Deterministic finalization of carry-free int32 fixed-point atomic MoE Stage-2 accumulators
// (DET_I32_MODE=1: single Q13.18; DET_I32_MODE=2: dual Q31.22 with lazy outlier Y_HI;
//  DET_I32_MODE=4: dual Q31.22 with sparse open-addressed hash overflow HT_KEY/HT_VAL + OVF_MASK;
//  DET_I32_MODE=5: dual Q31.22 with compact overflow log -> MODE 46 hash table HT_KEY/HT_VAL + OVF_BLOOM)
// with optional fused shared-expert sigmoid-gated residual add.
#ifndef DET_I32_MODE
#define DET_I32_MODE 1
#endif
#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif
#ifndef TNX_NAN
#define TNX_NAN as_type<float>(0x7fc00000u)
#endif

const uint c_idx = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (row >= uint(Y_ACC_shape[0])) return;

#if WITH_SHARED != 0
const float sg_lane0 = (thread_index_in_simdgroup == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
const float sg = simd_broadcast(sg_lane0, 0);
#endif
if (c_idx * uint(VEC_W) >= uint(K_OUT)) return;

const size_t col_off = size_t(c_idx) * size_t(VEC_W);
const size_t off = size_t(row) * size_t(K_OUT) + col_off;
#if DET_I32_MODE == 1
constexpr float INV_Q18 = 3.814697265625e-6f; // 2^-18
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q18;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q18;
}
#elif DET_I32_MODE == 4
constexpr uint DET4_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint ovf_flags = Y_OVF[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((ovf_flags & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((ovf_flags & 1u) != 0u) {
  if ((OVF_MASK[off >> 11u] & (1u << ((off >> 6u) & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
      }
    }
    if constexpr (VEC_W == 8) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET4_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET4_HT_SIZE - 1u);
        }
      }
    }
  }
}
#elif DET_I32_MODE == 5
constexpr uint DET5_HT_SIZE = 524288u;
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const uint st = HT_STAT[0];
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if ((st & 2u) != 0u) {
  f0 = float4(TNX_NAN);
  f1 = float4(TNX_NAN);
} else if ((st & 1u) != 0u) {
  const uint b0 = (uint(off) >> 2u) & 131071u;
  if ((OVF_BLOOM[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const uint key = uint(off + size_t(j)) + 1u;
      uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
      for (uint p = 0u; p < 128u; ++p) {
        const uint cur = HT_KEY[slot];
        if (cur == key) {
          f0[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f0[j]);
          break;
        }
        if (cur == 0u) break;
        slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
      }
    }
  }
  if constexpr (VEC_W == 8) {
    const uint b1 = (uint(off + 4u) >> 2u) & 131071u;
    if ((OVF_BLOOM[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const uint key = uint(off + size_t(4 + j)) + 1u;
        uint slot = (key * 2654435761u) & (DET5_HT_SIZE - 1u);
        for (uint p = 0u; p < 128u; ++p) {
          const uint cur = HT_KEY[slot];
          if (cur == key) {
            f1[j] = metal::fma(float(HT_VAL[slot]), 32.0f, f1[j]);
            break;
          }
          if (cur == 0u) break;
          slot = (slot + 1u) & (DET5_HT_SIZE - 1u);
        }
      }
    }
  }
}
#else
constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
const bool has_hi = (Y_OVF[0] != 0u);
const int4 a0 = *(const device int4*)(Y_ACC + off);
float4 f0 = float4(a0) * INV_Q22;
float4 f1 = float4(0.0f);
if constexpr (VEC_W == 8) {
  const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
  f1 = float4(a1) * INV_Q22;
}
if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
  const int4 h0 = *(const device int4*)(Y_HI + off);
  f0 = metal::fma(float4(h0), float4(32.0f), f0);
  if constexpr (VEC_W == 8) {
    const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
    f1 = metal::fma(float4(h1), float4(32.0f), f1);
  }
}
#endif

#if WITH_SHARED != 0
if constexpr (sizeof(SH_T) == 2 && VEC_W == 8) {
  const uint4 su = *(const device uint4*)(SHARED + off);
  f0 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.xy)), float4(sg), f0);
  f1 = metal::fma(float4(as_type<vec<SH_T, 4>>(su.zw)), float4(sg), f1);
} else {
  const vec<SH_T, 4> s0 = *(const device vec<SH_T, 4>*)(SHARED + off);
  f0 = metal::fma(float4(s0), float4(sg), f0);
  if constexpr (VEC_W == 8) {
    const vec<SH_T, 4> s1 = *(const device vec<SH_T, 4>*)(SHARED + off + 4u);
    f1 = metal::fma(float4(s1), float4(sg), f1);
  }
}
#endif

if constexpr (sizeof(OUT_T) == 2 && VEC_W == 8) {
  *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<OUT_T, 4>(f0)), as_type<uint2>(vec<OUT_T, 4>(f1)));
} else {
  *(device vec<OUT_T, 4>*)(Y + off) = vec<OUT_T, 4>(f0);
  if constexpr (VEC_W == 8) {
    *(device vec<OUT_T, 4>*)(Y + off + 4u) = vec<OUT_T, 4>(f1);
  }
}

#elif FUSED_MOE_MODE == 46

// Build 524288-slot open-addressed hash table + 4096-word bloom filter from DET_I32_MODE=5 overflow log.
// Grid: (262144, 1, 1), TG (256, 1, 1). Outputs (HT_KEY, HT_VAL, OVF_BLOOM, HT_STAT) are zero-initialized.
const uint cnt = OVF_CNT[0];
if (cnt == 0u) return;
const uint tid = thread_position_in_grid.x;
if (cnt > 262144u) {
  if (tid == 0u) atomic_fetch_or_explicit(&HT_STAT[0], 2u, memory_order_relaxed);
  return;
}
if (tid == 0u) atomic_fetch_or_explicit(&HT_STAT[0], 1u, memory_order_relaxed);
if (tid >= cnt) return;
const uint idx = OVF_IDX[tid];
const int hi = OVF_VAL[tid];
const uint key = idx + 1u;
uint slot = (key * 2654435761u) & 524287u;
bool ok = false;
for (uint p = 0u; p < 128u; ++p) {
  const uint cur = atomic_load_explicit(&HT_KEY[slot], memory_order_relaxed);
  if (cur == key) { ok = true; break; }
  if (cur == 0u) {
    uint exp = 0u;
    while (!atomic_compare_exchange_weak_explicit(&HT_KEY[slot], &exp, key, memory_order_relaxed, memory_order_relaxed)) {
      if (exp == key) { ok = true; break; }
      if (exp != 0u) break;
    }
    if (exp == 0u) { ok = true; break; }
    if (ok) break;
  }
  slot = (slot + 1u) & 524287u;
}
if (ok) {
  atomic_fetch_add_explicit(&HT_VAL[slot], hi, memory_order_relaxed);
  const uint bbit = (idx >> 2u) & 131071u;
  atomic_fetch_or_explicit(&OVF_BLOOM[bbit >> 5u], 1u << (bbit & 31u), memory_order_relaxed);
} else {
  atomic_fetch_or_explicit(&HT_STAT[0], 2u, memory_order_relaxed);
}

#elif FUSED_MOE_MODE == 47

// Fused MoE decode prologue (`M <= 16, E <= 256, E % 16 == 0, K <= 4096, K % 256 == 0, NK <= 32`):
//   1 TG per token: RotateBlock(X -> X_ROT) + shared_expert_gate dot (W_SG -> S_GATE) +
//   router GEMV (X @ W_R) + softmax + deterministic top-NK + renorm -> (INDS, SCORES).
// Grid: (M * 256, 1, 1), TG: (256, 1, 1).
static_assert(K >= 256 && (K % 256) == 0 && K <= 4096, "MODE 47 K must be 256..4096 multiple of 256");
static_assert(E >= 16 && (E % 16) == 0 && E <= 256, "MODE 47 E must be 16..256 multiple of 16");
static_assert(NK >= 1 && NK <= 32 && NK <= E, "MODE 47 NK must be 1..min(32, E)");
constexpr int NSG = 8;
constexpr int NB = K / 256;
constexpr int MAX_C = (NB + NSG - 1) / NSG;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int m = int(threadgroup_position_in_grid.x);

threadgroup bfloat x_sh[K] __attribute__((aligned(16)));
threadgroup float rk[E];
threadgroup float red_r[NSG * E];
threadgroup float sg_part[NSG];

const size_t x_row = size_t(m) * size_t(K);
float sg_acc = 0.0f;
#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB) {
    const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(X + x_row + k_local);
    const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(X + x_row + k_local + 4u);
    *(threadgroup vec<bfloat, 4>*)(x_sh + k_local) = x0;
    *(threadgroup vec<bfloat, 4>*)(x_sh + k_local + 4u) = x1;
    const vec<bfloat, 4> w0 = *(const device vec<bfloat, 4>*)(W_SG + k_local);
    const vec<bfloat, 4> w1 = *(const device vec<bfloat, 4>*)(W_SG + k_local + 4u);
    const uint smask = tnx_sign_mask8(k_local);
    float rot_v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float vx0 = float(x0[r]);
      const float vx1 = float(x1[r]);
      sg_acc = metal::fma(vx0, float(w0[r]), sg_acc);
      sg_acc = metal::fma(vx1, float(w1[r]), sg_acc);
      rot_v[r] = (((smask >> r) & 1u) != 0u) ? -vx0 : vx0;
      rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -vx1 : vx1;
    }
    TNX_FWHT256(rot_v, 0, lane);
    *(device vec<XT, 4>*)(X_ROT + x_row + k_local) = vec<XT, 4>(XT(rot_v[0]), XT(rot_v[1]), XT(rot_v[2]), XT(rot_v[3]));
    *(device vec<XT, 4>*)(X_ROT + x_row + k_local + 4u) = vec<XT, 4>(XT(rot_v[4]), XT(rot_v[5]), XT(rot_v[6]), XT(rot_v[7]));
  }
}
const float ss = simd_sum(sg_acc);
if (lane == 0u) sg_part[sgid] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);

if constexpr ((32 % (E / 8)) == 0) {
  constexpr int V4 = E / 8;
  constexpr int R_PER_SG = 32 / V4;
  const int col_blk = int(lane) & (V4 - 1);
  const int k_off = int(lane) / V4;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k_base = int(sgid) * R_PER_SG; k_base < K; k_base += NSG * R_PER_SG) {
    const int k = k_base + k_off;
    if (k < K) {
      const float xv = float(x_sh[k]);
      const uint4 wv = *(const device uint4*)(W_R + size_t(k) * size_t(E) + size_t(col_blk) * 8u);
      const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
      const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
        acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
      }
    }
  }
  if constexpr (R_PER_SG > 1) {
#pragma clang loop unroll(full)
    for (ushort sh = ushort(V4); sh < 32u; sh <<= 1) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) acc[r] += simd_shuffle_xor(acc[r], sh);
    }
  }
  if (k_off == 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      red_r[int(sgid) * E + col_blk * 8 + r] = acc[r];
    }
  }
} else {
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (int(lane) * 8 < E) {
    for (int k = int(sgid); k < K; k += NSG) {
      const float xv = float(x_sh[k]);
      const uint4 wv = *(const device uint4*)(W_R + size_t(k) * size_t(E) + size_t(lane) * 8u);
      const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
      const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
        acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      red_r[int(sgid) * E + int(lane) * 8 + r] = acc[r];
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int e = int(tid); e < E; e += 256) {
  float tot = 0.0f;
#pragma clang loop unroll(full)
  for (int g = 0; g < NSG; ++g) tot += red_r[g * E + e];
  rk[e] = float(bfloat(tot));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 32u) {
  if (lane == 0u) {
    float gt = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) gt += sg_part[g];
    S_GATE[m] = TOUT(gt);
  }
  constexpr int VT = (E + 3) / 4;
  constexpr int SIMDS = (VT + 31) / 32;
  float lane_max = -INFINITY;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float mx = -INFINITY;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      if (e < E) mx = metal::max(mx, rk[e]);
    }
    const float mg = simd_max(mx);
    if (int(lane) == g) lane_max = mg;
  }
  const float smax = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int g = 0; g < SIMDS; ++g) {
    const int vt = g * 32 + int(lane);
    float acc_s = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const int e = vt * 4 + i;
      acc_s += (e < E) ? fast::exp(rk[e] - smax) : 0.0f;
    }
    const float pg = simd_sum(acc_s);
    if (int(lane) == g) lane_sum = pg;
  }
  const float snorm = 1.0f / simd_sum(lane_sum);

  constexpr uint EPL = (E + 31) / 32;
  float mine[EPL];
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    mine[i] = (e < uint(E)) ? float(bfloat(fast::exp(rk[e] - smax) * snorm)) : -INFINITY;
  }
  uint my_sel_idx = 0u;
  float my_sel_val = 0.0f;
  for (int r = 0; r < NK; ++r) {
    float best = -INFINITY;
    uint bslot = 0xFFFFFFFFu;
    for (uint i = 0; i < EPL; ++i) {
      if (mine[i] >= best) { best = mine[i]; bslot = i; }
    }
    const float gmax = simd_max(best);
    const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0u;
    const uint gidx = metal::min(simd_max(cand), uint(E - 1));
    if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
    if (int(lane) == r) {
      my_sel_idx = gidx;
      my_sel_val = rk[gidx];
    }
  }

  float w = 0.0f;
  if (int(lane) < NK) {
    w = float(TOUT(fast::exp(my_sel_val - smax) * snorm));
  }
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));
  w = w / float(TOUT(tot));
  if (int(lane) < NK) {
    const size_t out_off = size_t(m) * size_t(NK) + size_t(lane);
    INDS[out_off] = my_sel_idx;
    SCORES[out_off] = TOUT(w);
  }
}

#elif FUSED_MOE_MODE == 48

// Allocation / MLX zero-init stub (1-thread dispatch; MLX allocates and optionally zero-fills outputs).
const uint _tid = thread_position_in_grid.x;
(void)_tid;

#elif FUSED_MOE_MODE == 49

// Double-buffered inline HINT4L (L4G16-H256-B256F) Stage-1 NAX GEMM + SwiGLU -> ACT_SW [total_pairs, INTER] bfloat.
// BM=64, BN=64, BK=64, NSG=8, TILE_X=1, SMEM = 16,384 B exact (2 TGs/core), 0 B LUT SMEM (2-reg simd_shuffle).
// Inputs:  XQ [M_ROWS_OR_PAIRS, K] int8, W_Q [E, 2*INTER, K/2] uint8, W_M [E, 2*INTER, K/256] uint64,
//          XS [KG, M_ROWS_OR_PAIRS] float, WS [E, 2*INTER, KG] float, TILES, TCOUNT, RMAP.
// Output:  ACT_SW [total_pairs, INTER] bfloat.
using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 64, BK = 64, NSG = 8, NT = 32 * NSG, FG = 256;
constexpr int KG = K / FG, NSL = K / BK, CAP = (BM * BN) / NT;
static_assert(K >= FG && (K % FG) == 0 && INTER >= FG && (INTER % FG) == 0, "invalid MODE 49 shapes");
static_assert(FAST_SILU == 0 || FAST_SILU == 1, "invalid MODE 49 FAST_SILU");
static_assert(TILE_PAIR_T == 1 || TILE_PAIR_T == 2, "invalid MODE 49 TILE_PAIR_T");

struct Smem49 {
  int8_t xa[2][64 * 64];   // 8,192 B (rmap_s[128] unioned over xa[1] during prologue)
  int8_t w_tg[2][64 * 64]; // 8,192 B (buf 0 = Gate, buf 1 = Up)
};
static_assert(sizeof(Smem49) == 16384u && sizeof(Smem49) <= 16384u, "MODE 49 SMEM must be <= 16 KB");

threadgroup Smem49 smem __attribute__((aligned(16)));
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

// 2-register simd_shuffle LUT (0 B SMEM) from HINT4_LUT_G16.
const uint lut_neg_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + (lane & 1u)];
const uint lut_pos_lane = ((const constant uint*)HINT4_LUT_G16)[(lane >> 1) * 4u + 2u + (lane & 1u)];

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

threadgroup uint4* wdst0 = (threadgroup uint4*)(smem.w_tg[0] + size_t(r_w) * 64u + size_t(c_w) * 16u);
threadgroup uint4* wdst1 = (threadgroup uint4*)(smem.w_tg[1] + size_t(r_w) * 64u + size_t(c_w) * 16u);

using a_tensor = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>;
using w_tensor = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>;
w_tensor sW0(smem.w_tg[0], extents<int, BK, BN>(), array<int, 2>({1, BK}));
w_tensor sW1(smem.w_tg[1], extents<int, BK, BN>(), array<int, 2>({1, BK}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
// Match MODE 36 PIPE_T=2: scale and fold each BK=64 partial into float.
// Accumulating all four partials in int before scaling changes bf16 SwiGLU rounding.
auto c_g0 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
auto c_u0 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c_g0, hover);
const bool hfull = (hm == TNX_FULL_MASK(CAP));

float acc_g0[CAP];
float acc_u0[CAP];

#define TNX_M49_DECODE_16(PW_, M4_, DST_U4_)                                              \
  do {                                                                                    \
    const uint4 lut_r_ = uint4(                                                           \
        simd_shuffle(lut_neg_lane, ushort((M4_) * 2u)),                                   \
        simd_shuffle(lut_neg_lane, ushort((M4_) * 2u + 1u)),                              \
        simd_shuffle(lut_pos_lane, ushort((M4_) * 2u)),                                   \
        simd_shuffle(lut_pos_lane, ushort((M4_) * 2u + 1u)));                             \
    (DST_U4_) = uint4(                                                                    \
        hint4_lut16_word(lut_r_, (PW_).x),                                                \
        hint4_lut16_word(lut_r_, (PW_).x >> 16),                                          \
        hint4_lut16_word(lut_r_, (PW_).y),                                                \
        hint4_lut16_word(lut_r_, (PW_).y >> 16));                                         \
  } while (0)

#define TNX_M49_ACC_STEP(IS_FIRST_, ROW_S_, TR_, G_, IS_UP_, C_T_, ACC_)                  \
  do {                                                                                    \
    const size_t ws_base_ = size_t(ex) * size_t(2 * INTER) + size_t((IS_UP_) ? INTER : 0) + size_t(col_base); \
    if (IS_FIRST_) {                                                                      \
      if (hfull) {                                                                        \
        _Pragma("clang loop unroll(full)")                                                \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                       \
          const size_t x_idx_ = (MAP != 0)                                                \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])               \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                  \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                          \
          const float ws_v_ = WS[(ws_base_ + size_t(n_c_)) * size_t(KG) + size_t(G_)];    \
          (ACC_)[i_] = float((C_T_)[i_]) * (xs_v_ * ws_v_);                               \
        }                                                                                 \
      } else {                                                                            \
        _Pragma("clang loop unroll(full)")                                                \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                  \
          const size_t x_idx_ = (MAP != 0)                                                \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])               \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                  \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                          \
          const float ws_v_ = WS[(ws_base_ + size_t(n_c_)) * size_t(KG) + size_t(G_)];    \
          (ACC_)[i_] = float((C_T_)[i_]) * (xs_v_ * ws_v_);                               \
        }                                                                                 \
      }                                                                                   \
    } else {                                                                              \
      if (hfull) {                                                                        \
        _Pragma("clang loop unroll(full)")                                                \
        TNX_FOR_ALL_IN(CAP, C_T_, i_, r_c_, n_c_) {                                       \
          const size_t x_idx_ = (MAP != 0)                                                \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])               \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                  \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                          \
          const float ws_v_ = WS[(ws_base_ + size_t(n_c_)) * size_t(KG) + size_t(G_)];    \
          (ACC_)[i_] = metal::fma(float((C_T_)[i_]), xs_v_ * ws_v_, (ACC_)[i_]);          \
        }                                                                                 \
      } else {                                                                            \
        _Pragma("clang loop unroll(full)")                                                \
        TNX_FOR_HELD_IN(hm, CAP, C_T_, i_, r_c_, n_c_) {                                  \
          const size_t x_idx_ = (MAP != 0)                                                \
              ? size_t(RMAP[size_t(ROW_S_) + size_t(min(r_c_, (TR_) - 1))])               \
              : size_t((ROW_S_) + min(r_c_, (TR_) - 1));                                  \
          const float xs_v_ = XS[size_t(G_) * xs_rows + x_idx_];                          \
          const float ws_v_ = WS[(ws_base_ + size_t(n_c_)) * size_t(KG) + size_t(G_)];    \
          (ACC_)[i_] = metal::fma(float((C_T_)[i_]), xs_v_ * ws_v_, (ACC_)[i_]);          \
        }                                                                                 \
      }                                                                                   \
    }                                                                                     \
  } while (0)

#define TNX_M49_SILU(gv_)                                                                 \
  ((FAST_SILU != 0) ? ((gv_) / (1.0f + metal::fast::exp2(-(gv_) * 1.4426950408889634f))) \
                    : ((gv_) / (1.0f + metal::exp(-(gv_)))))

#define TNX_M49_STORE_TILE(ROW_S_, TR_, ACC_G_, ACC_U_)                                   \
  do {                                                                                    \
    if ((TR_) == BM) {                                                                    \
      auto dT = op_m.template get_destination_cooperative_tensor<                         \
          a_tensor, w_tensor, bfloat>();                                                  \
      _Pragma("clang loop unroll(full)")                                                  \
      TNX_FOR_HELD_IN_V(hm, CAP, i_) {                                                    \
        const float gv_ = (ACC_G_)[i_];                                                   \
        dT[i_] = hover ? bfloat(TNX_NAN) : bfloat(TNX_M49_SILU(gv_) * (ACC_U_)[i_]);     \
      }                                                                                   \
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tY(                      \
          ACT_SW + size_t(ROW_S_) * size_t(INTER) + size_t(col_base),                     \
          dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, INTER}));                   \
      dT.store(tY);                                                                       \
    } else {                                                                              \
      if (hfull) {                                                                        \
        _Pragma("clang loop unroll(full)")                                                \
        TNX_FOR_ALL_IN(CAP, c_g0, i_, r_c_, n_c_) {                                       \
          if (r_c_ < (TR_)) {                                                             \
            const float gv_ = (ACC_G_)[i_];                                               \
            const float sv_ = hover ? TNX_NAN : (TNX_M49_SILU(gv_) * (ACC_U_)[i_]);       \
            ACT_SW[size_t((ROW_S_) + r_c_) * size_t(INTER) + size_t(col_base + n_c_)] = bfloat(sv_); \
          }                                                                               \
        }                                                                                 \
      } else {                                                                            \
        _Pragma("clang loop unroll(full)")                                                \
        TNX_FOR_HELD_IN(hm, CAP, c_g0, i_, r_c_, n_c_) {                                  \
          if (r_c_ < (TR_)) {                                                             \
            const float gv_ = (ACC_G_)[i_];                                               \
            const float sv_ = hover ? TNX_NAN : (TNX_M49_SILU(gv_) * (ACC_U_)[i_]);       \
            ACT_SW[size_t((ROW_S_) + r_c_) * size_t(INTER) + size_t(col_base + n_c_)] = bfloat(sv_); \
          }                                                                               \
        }                                                                                 \
      }                                                                                   \
    }                                                                                     \
  } while (0)

if constexpr (TILE_PAIR_T == 1) {
  size_t xq_row_off0;
  if constexpr (MAP != 0) {
    if (tid < 64u) {
      rmap_s[tid] = RMAP[size_t(row_s0) + size_t(min(int(tid), tr0 - 1))];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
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
    TNX_M49_DECODE_16(pw0, m4, wr0);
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
    op_m.run(sXa_cur, sW0, c_g0);
    TNX_M49_ACC_STEP(sl == 0, row_s0, tr0, g, false, c_g0, acc_g0);

    {
      const uint st16 = (uint(hk) << 2) | c_w;
      const uint m4_u = uint((m64_u >> (4u * st16)) & 0xFul);
      uint4 wr_u;
      TNX_M49_DECODE_16(pw_u, m4_u, wr_u);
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

    op_m.run(sXa_cur, sW1, c_u0);
    TNX_M49_ACC_STEP(sl == 0, row_s0, tr0, g, true, c_u0, acc_u0);

    if (sl + 1 < NSL) {
      const uint st16 = (uint(nhk) << 2) | c_w;
      const uint m4_g = uint((m64_g >> (4u * st16)) & 0xFul);
      uint4 wr_g;
      TNX_M49_DECODE_16(pw_g, m4_g, wr_g);
      *wdst0 = wr_g;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  TNX_M49_STORE_TILE(row_s0, tr0, acc_g0, acc_u0);
} else {
  size_t xq_row_off0;
  size_t xq_row_off1 = 0;
  if constexpr (MAP != 0) {
    if (tid < 64u) {
      rmap_s[tid] = RMAP[size_t(row_s0) + size_t(min(int(tid), tr0 - 1))];
    } else if (has_t1 && tid < 128u) {
      rmap_s[tid] = RMAP[size_t(row_s1) + size_t(min(int(tid - 64u), tr1 - 1))];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
    if (has_t1) {
      xq_row_off1 = size_t(rmap_s[64 + r0_ld]) * size_t(K) + size_t(k_ld);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    xq_row_off0 = size_t(row_s0 + min(r0_ld, tr0 - 1)) * size_t(K) + size_t(k_ld);
    if (has_t1) {
      xq_row_off1 = size_t(row_s1 + min(r0_ld, tr1 - 1)) * size_t(K) + size_t(k_ld);
    }
  }

  *(threadgroup uint4*)(smem.xa[0] + size_t(r0_ld) * 64u + size_t(k_ld)) =
      *(const device uint4*)(XQ + xq_row_off0);
  if (has_t1) {
    *(threadgroup uint4*)(smem.xa[1] + size_t(r0_ld) * 64u + size_t(k_ld)) =
        *(const device uint4*)(XQ + xq_row_off1);
  }
  ulong m64_g = wm_g[0];
  ulong m64_u = wm_u[0];
  {
    const uint2 pw0 = wsrc_g[0];
    const uint m4 = uint((m64_g >> (4u * c_w)) & 0xFul);
    uint4 wr0;
    TNX_M49_DECODE_16(pw0, m4, wr0);
    *wdst0 = wr0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto c_g1 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
  auto c_u1 = op_m.template get_destination_cooperative_tensor<a_tensor, w_tensor, int>();
  float acc_g1[CAP];
  float acc_u1[CAP];
  a_tensor sXa0(smem.xa[0], extents<int, BK, BM>(), array<int, 2>({1, BK}));
  a_tensor sXa1(smem.xa[1], extents<int, BK, BM>(), array<int, 2>({1, BK}));

  for (int sl = 0; sl < NSL; ++sl) {
    const int g = sl >> 2;
    const int hk = sl & 3;
    if (hk == 0 && sl > 0) m64_u = wm_u[size_t(g)];
    const uint2 pw_u = wsrc_u[size_t(sl) * 4u];
    uint4 x_pref0 = uint4(0);
    uint4 x_pref1 = uint4(0);
    if (sl + 1 < NSL) {
      x_pref0 = *(const device uint4*)(XQ + xq_row_off0 + size_t(sl + 1) * 64u);
      if (has_t1) {
        x_pref1 = *(const device uint4*)(XQ + xq_row_off1 + size_t(sl + 1) * 64u);
      }
    }

    op_m.run(sXa0, sW0, c_g0);
    if (has_t1) op_m.run(sXa1, sW0, c_g1);
    TNX_M49_ACC_STEP(sl == 0, row_s0, tr0, g, false, c_g0, acc_g0);
    if (has_t1) TNX_M49_ACC_STEP(sl == 0, row_s1, tr1, g, false, c_g1, acc_g1);

    {
      const uint st16 = (uint(hk) << 2) | c_w;
      const uint m4_u = uint((m64_u >> (4u * st16)) & 0xFul);
      uint4 wr_u;
      TNX_M49_DECODE_16(pw_u, m4_u, wr_u);
      *wdst1 = wr_u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 pw_g = uint2(0);
    int ng = 0, nhk = 0;
    if (sl + 1 < NSL) {
      ng = (sl + 1) >> 2;
      nhk = (sl + 1) & 3;
      if (nhk == 0) m64_g = wm_g[size_t(ng)];
      pw_g = wsrc_g[size_t(sl + 1) * 4u];
    }

    op_m.run(sXa0, sW1, c_u0);
    if (has_t1) op_m.run(sXa1, sW1, c_u1);
    TNX_M49_ACC_STEP(sl == 0, row_s0, tr0, g, true, c_u0, acc_u0);
    if (has_t1) TNX_M49_ACC_STEP(sl == 0, row_s1, tr1, g, true, c_u1, acc_u1);

    if (sl + 1 < NSL) {
      const uint st16 = (uint(nhk) << 2) | c_w;
      const uint m4_g = uint((m64_g >> (4u * st16)) & 0xFul);
      uint4 wr_g;
      TNX_M49_DECODE_16(pw_g, m4_g, wr_g);
      *wdst0 = wr_g;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      *(threadgroup uint4*)(smem.xa[0] + size_t(r0_ld) * 64u + size_t(k_ld)) = x_pref0;
      if (has_t1) {
        *(threadgroup uint4*)(smem.xa[1] + size_t(r0_ld) * 64u + size_t(k_ld)) = x_pref1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  TNX_M49_STORE_TILE(row_s0, tr0, acc_g0, acc_u0);
  if (has_t1) {
    TNX_M49_STORE_TILE(row_s1, tr1, acc_g1, acc_u1);
  }
}

#undef TNX_M49_STORE_TILE
#undef TNX_M49_SILU
#undef TNX_M49_ACC_STEP
#undef TNX_M49_DECODE_16

#elif FUSED_MOE_MODE == 50

// High-occupancy 1-TG-per-token Small-M HINT8 INT8 router (M TGs, 8 SGs/TG = 256 threads):
//   XQ      [M, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   XS      [K/256, M] float
//   WR_Q    [E, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   WR_S    [K/256, E] float
//   WSG_ROT [K]        float (H=256 FWHT-rotated shared_expert_gate weights)
// -> INDS     [M * NK] uint
// -> SCORES   [M, NK]  TOUT
// -> SG_LOGIT [M]      TOUT
// Template ints: K, E, NK. Template dtype: TOUT.
// Grid: (M * 256, 1, 1), TG: (256, 1, 1).
constexpr int FG = 256;
constexpr int KG = K / FG;
static_assert(K >= FG && (K % FG) == 0 && K <= 8192 && E >= NK && E <= 256 && NK >= 1 && NK <= 16, "invalid MODE 50 dims");

threadgroup int8_t s_xq[K] __attribute__((aligned(16)));
threadgroup float s_xs[KG] __attribute__((aligned(16)));
threadgroup float s_logits[256] __attribute__((aligned(16)));
threadgroup float s_sg[8] __attribute__((aligned(16)));

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const int M = XQ_shape[0];
const int tok = int(threadgroup_position_in_grid.x);
if (tok >= M) return;

{
  const device uint4* xq_u4 = (const device uint4*)(XQ + size_t(tok) * size_t(K));
  threadgroup uint4* sxq_u4 = (threadgroup uint4*)s_xq;
  constexpr int N_U4 = K / 16;
  for (int i = int(tid); i < N_U4; i += 256) {
    sxq_u4[i] = xq_u4[i];
  }
  if (int(tid) < KG) {
    s_xs[tid] = float(XS[size_t(tid) * size_t(M) + size_t(tok)]);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

{
  float sg_blk_acc = 0.0f;
  for (int g = int(sgid); g < KG; g += 8) {
    const int k_off = g * FG + int(lane) * 8;
    const uint2 xv = *(const threadgroup uint2*)(s_xq + k_off);
    const char4 q0 = as_type<char4>(xv.x);
    const char4 q1 = as_type<char4>(xv.y);
    const float4 w0 = *(const device float4*)(WSG_ROT + k_off);
    const float4 w1 = *(const device float4*)(WSG_ROT + k_off + 4);
    float d = metal::dot(float4(q0), w0) + metal::dot(float4(q1), w1);
    d = simd_sum(d);
    if (lane == 0u) sg_blk_acc = metal::fma(d, s_xs[g], sg_blk_acc);
  }
  if (lane == 0u) s_sg[sgid] = sg_blk_acc;
}

#define TNX_M50_DOT16_I32(X0_, X1_, X2_, X3_, WV_, OUT_)                                                                        \
  do {                                                                                                                          \
    const short4 w0_ = short4(as_type<char4>((WV_).x));                                                                         \
    const short4 w1_ = short4(as_type<char4>((WV_).y));                                                                         \
    const short4 w2_ = short4(as_type<char4>((WV_).z));                                                                         \
    const short4 w3_ = short4(as_type<char4>((WV_).w));                                                                         \
    int d_ = int((X0_).x) * int(w0_.x) + int((X0_).y) * int(w0_.y) + int((X0_).z) * int(w0_.z) + int((X0_).w) * int(w0_.w);     \
    d_ += int((X1_).x) * int(w1_.x) + int((X1_).y) * int(w1_.y) + int((X1_).z) * int(w1_.z) + int((X1_).w) * int(w1_.w);        \
    d_ += int((X2_).x) * int(w2_.x) + int((X2_).y) * int(w2_.y) + int((X2_).z) * int(w2_.z) + int((X2_).w) * int(w2_.w);        \
    d_ += int((X3_).x) * int(w3_.x) + int((X3_).y) * int(w3_.y) + int((X3_).z) * int(w3_.z) + int((X3_).w) * int(w3_.w);        \
    (OUT_) = d_;                                                                                                                \
  } while (0)

const uint half_sg = lane >> 4;
const uint lk = lane & 15u;
const uint hsg = sgid * 2u + half_sg;

for (int b_e = 0; b_e < 4; ++b_e) {
  if (b_e * 64 >= E) break;
  const int e_base = b_e * 64 + int(hsg) * 4;
  int e_row[4];
  int e_safe[4];
  size_t w_off[4];
  float acc[4];
  _Pragma("clang loop unroll(full)")
  for (int r = 0; r < 4; ++r) {
    e_row[r] = e_base + r;
    e_safe[r] = metal::min(e_row[r], E - 1);
    w_off[r] = size_t(e_safe[r]) * size_t(K) + size_t(lk) * 16u;
    acc[r] = 0.0f;
  }

  uint4 w_cur[4];
  _Pragma("clang loop unroll(full)")
  for (int r = 0; r < 4; ++r) {
    w_cur[r] = *(const device uint4*)(WR_Q + w_off[r]);
  }

  for (int g = 0; g < KG; ++g) {
    uint4 w_nxt[4];
    if (g + 1 < KG) {
      const size_t nxt_off = size_t(g + 1) * size_t(FG);
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < 4; ++r) {
        w_nxt[r] = *(const device uint4*)(WR_Q + w_off[r] + nxt_off);
      }
    }
    const uint4 xv = *(const threadgroup uint4*)(s_xq + g * FG + int(lk) * 16);
    const short4 x0 = short4(as_type<char4>(xv.x));
    const short4 x1 = short4(as_type<char4>(xv.y));
    const short4 x2 = short4(as_type<char4>(xv.z));
    const short4 x3 = short4(as_type<char4>(xv.w));
    const float xs_g = s_xs[g];
    const size_t ws_g_off = size_t(g) * size_t(E);

    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; ++r) {
      int d;
      TNX_M50_DOT16_I32(x0, x1, x2, x3, w_cur[r], d);
      d += simd_shuffle_xor(d, ushort(8));
      d += simd_shuffle_xor(d, ushort(4));
      d += simd_shuffle_xor(d, ushort(2));
      d += simd_shuffle_xor(d, ushort(1));
      if (lk == 0u) {
        const float sc = xs_g * float(WR_S[ws_g_off + size_t(e_safe[r])]);
        if (g == 0) {
          acc[r] = float(d) * sc;
        } else {
          acc[r] = metal::fma(float(d), sc, acc[r]);
        }
      }
    }
    if (g + 1 < KG) {
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < 4; ++r) w_cur[r] = w_nxt[r];
    }
  }

  if (lk == 0u) {
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; ++r) {
      if (e_row[r] < E) s_logits[e_row[r]] = acc[r];
    }
  }
}

#undef TNX_M50_DOT16_I32

threadgroup_barrier(mem_flags::mem_threadgroup);

if (sgid == 0u) {
  if (lane == 0u) {
    float sg_tot = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; ++i) sg_tot += s_sg[i];
    SG_LOGIT[tok] = TOUT(sg_tot);
  }

  constexpr uint EPL = (E + 31) / 32;
  float mine[EPL];
  float mx = -INFINITY;
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    const float v = (e < uint(E)) ? s_logits[e] : -INFINITY;
    mine[i] = v;
    mx = metal::max(mx, v);
  }
  const float smax = simd_max(mx);
  float acc_s = 0.0f;
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    acc_s += (e < uint(E)) ? fast::exp(mine[i] - smax) : 0.0f;
  }
  const float snorm = 1.0f / simd_sum(acc_s);
  for (uint i = 0; i < EPL; ++i) {
    const uint e = lane + 32u * i;
    mine[i] = (e < uint(E)) ? float(bfloat(fast::exp(mine[i] - smax) * snorm)) : -INFINITY;
  }

  uint my_sel_idx = 0u;
  float my_sel_val = 0.0f;
  for (int k_r = 0; k_r < NK; ++k_r) {
    float best = -INFINITY;
    uint bslot = 0xFFFFFFFFu;
    for (uint i = 0; i < EPL; ++i) {
      if (mine[i] >= best) { best = mine[i]; bslot = i; }
    }
    const float gmax = simd_max(best);
    const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0u;
    const uint gidx = metal::min(simd_max(cand), uint(E - 1));
    if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
    if (int(lane) == k_r) {
      my_sel_idx = gidx;
      my_sel_val = s_logits[gidx];
    }
  }

  float w = 0.0f;
  if (int(lane) < NK) {
    w = metal::exp(my_sel_val - smax) * snorm;
  }
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
  w = w / tot;
  if (int(lane) < NK) {
    const size_t out_off = size_t(tok) * size_t(NK) + size_t(lane);
    INDS[out_off] = my_sel_idx;
    SCORES[out_off] = TOUT(w);
  }
}

#elif FUSED_MOE_MODE == 51

// NAX Split-N / Split-K Small-M Router Launch 1: INT8 NAX GEMM split across N tiles (BN=64 or BN=32) and
// optionally K slices (SPLIT_K in {1, 2, 4, 8}; default 1 = unchanged single-K path).
// Keeps BM=32 NAX weight sharing (1x WR_Q read per 32 tokens) and emits L2-resident FP32 LOGITS
// ([M, E] when SPLIT_K == 1, or [SPLIT_K, M, E] when SPLIT_K > 1).
//   XQ   [M, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   XS   [K/256, M] float
//   WR_Q [E, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   WR_S [K/256, E] float
// -> LOGITS [M, E] or [SPLIT_K, M, E] float
// Template ints: K, E, BM_T, BN_T, NSG_T, SPLIT_K.
// Grid: ((E / BN) * NT, ceil(M / BM), SPLIT_K), TG: (NT, 1, 1).
using namespace mpp::tensor_ops;
constexpr int BM = BM_T, BN = BN_T, FG = 256, NSG = NSG_T, NT = 32 * NSG, KG = K / FG, CAP = (BM * BN) / NT;
constexpr int KG_PER_SK = KG / SPLIT_K;
constexpr int SG_B = KG_PER_SK < 8 ? KG_PER_SK : 8;
constexpr int SMEM = SG_B * (BM + BN) * 4;
static_assert(K >= FG && (K % FG) == 0 && E >= 1 && E <= 256, "invalid MODE 51 dims");
static_assert(SPLIT_K >= 1 && SPLIT_K <= KG && (KG % SPLIT_K) == 0, "MODE 51 SPLIT_K must divide KG");
static_assert(BM == 32, "MODE 51 BM_T must be 32");
static_assert(BN == 32 || BN == 64, "MODE 51 BN_T must be 32 or 64");
static_assert(NSG == 2 || NSG == 4, "MODE 51 NSG_T must be 2 or 4");
static_assert(SMEM <= 16384, "MODE 51 SMEM exceeds 16384B");

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const int M = XQ_shape[0];
const int tn = int(threadgroup_position_in_grid.x);
const int tm = int(threadgroup_position_in_grid.y);
const int sk = (SPLIT_K > 1) ? int(threadgroup_position_in_grid.z) : 0;
const int n0 = tn * BN;
const int m0 = tm * BM;
const int rows = metal::min(BM, M - m0);
const int cols = metal::min(BN, E - n0);
if (m0 >= M || n0 >= E || rows <= 0 || cols <= 0 || sk >= SPLIT_K) return;

using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
mat_i8_t tX(
    (device int8_t*)XQ + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, rows),
    array<int32_t, 2>({1, K}));
mat_i8_t tW(
    (device int8_t*)WR_Q + size_t(n0) * size_t(K),
    dextents<int32_t, 2>(K, cols),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto a0 = tX.template slice<FG, BM>(0, 0);
auto b0 = tW.template slice<FG, BN>(0, 0);
auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(c0, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

#define TNX_M51_LOAD_XS(DST_, G0_, CNT_)                                                                 \
  for (int idx_ = int(tid); idx_ < (CNT_) * BM; idx_ += NT) {                                            \
    const int b_ = idx_ / BM;                                                                            \
    const int r_ = idx_ % BM;                                                                            \
    (DST_)[b_ * BM + r_] = float(XS[size_t((G0_) + b_) * size_t(M) + size_t(metal::min(m0 + r_, M - 1))]); \
  }

#define TNX_M51_LOAD_WS(DST_, G0_, CNT_)                                                                      \
  if constexpr ((E % 4) == 0) {                                                                               \
    constexpr int BN4_ = BN / 4;                                                                              \
    for (int idx_ = int(tid); idx_ < (CNT_) * BN4_; idx_ += NT) {                                             \
      const int b_ = idx_ / BN4_;                                                                             \
      const int c4_ = (idx_ % BN4_) * 4;                                                                      \
      if (n0 + c4_ + 4 <= E) {                                                                                \
        *(threadgroup float4*)((DST_) + b_ * BN + c4_) =                                                      \
            *(const device float4*)(WR_S + size_t((G0_) + b_) * size_t(E) + size_t(n0 + c4_));                \
      } else {                                                                                                \
        for (int u_ = 0; u_ < 4; ++u_) {                                                                      \
          const int gc_ = n0 + c4_ + u_;                                                                      \
          (DST_)[b_ * BN + c4_ + u_] = (gc_ < E) ? float(WR_S[size_t((G0_) + b_) * size_t(E) + size_t(gc_)]) : 0.0f; \
        }                                                                                                     \
      }                                                                                                       \
    }                                                                                                         \
  } else {                                                                                                    \
    for (int idx_ = int(tid); idx_ < (CNT_) * BN; idx_ += NT) {                                               \
      const int b_ = idx_ / BN;                                                                               \
      const int c_ = idx_ % BN;                                                                               \
      const int gc_ = n0 + c_;                                                                                \
      (DST_)[b_ * BN + c_] = (gc_ < E) ? float(WR_S[size_t((G0_) + b_) * size_t(E) + size_t(gc_)]) : 0.0f;   \
    }                                                                                                         \
  }

#define TNX_M51_ACC_SET(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < rows && n_c_ < cols) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]); \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < rows && n_c_ < cols) (ACC_)[i_] = float(c0[i_]) * ((SXB_)[r_c_] * (SWB_)[n_c_]); \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define TNX_M51_ACC_FMA(SXB_, SWB_, ACC_)                                                          \
  do {                                                                                             \
    if (all_held) {                                                                                \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {                                                    \
        if (r_c_ < rows && n_c_ < cols) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)")                                                           \
      TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {                                               \
        if (r_c_ < rows && n_c_ < cols) (ACC_)[i_] = metal::fma(float(c0[i_]), (SXB_)[r_c_] * (SWB_)[n_c_], (ACC_)[i_]); \
      }                                                                                            \
    }                                                                                              \
  } while (0)

threadgroup float* sx = (threadgroup float*)smem;
threadgroup float* sw = sx + SG_B * BM;
float acc[CAP];

const int g_begin = (SPLIT_K > 1) ? (sk * KG_PER_SK) : 0;
const int g_end = g_begin + KG_PER_SK;

for (int g0 = g_begin; g0 < g_end; g0 += SG_B) {
  if (g0 > g_begin) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = metal::min(SG_B, g_end - g0);
  TNX_M51_LOAD_XS(sx, g0, cnt);
  TNX_M51_LOAD_WS(sw, g0, cnt);
  auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
  auto sb0 = tW.template slice<FG, BN>(g0 * FG, 0);
  op_m.run(sa0, sb0, c0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (g0 == g_begin) {
    TNX_M51_ACC_SET(sx, sw, acc);
  } else {
    TNX_M51_ACC_FMA(sx, sw, acc);
  }
  for (int b = 1; b < cnt; ++b) {
    const int g = g0 + b;
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op_m.run(sa, sb, c0);
    TNX_M51_ACC_FMA(sx + b * BM, sw + b * BN, acc);
  }
}

#undef TNX_M51_LOAD_XS
#undef TNX_M51_LOAD_WS
#undef TNX_M51_ACC_SET
#undef TNX_M51_ACC_FMA

const size_t sk_row_base = (SPLIT_K > 1) ? (size_t(sk) * size_t(M)) : size_t(0);
if (hover) {
  TNX_FOR_HELD(c0, i, r_c, n_c) {
    if (r_c < rows && n_c < cols) {
      LOGITS[(sk_row_base + size_t(m0 + r_c)) * size_t(E) + size_t(n0 + n_c)] = TNX_NAN;
    }
  }
} else if (all_held) {
  _Pragma("clang loop unroll(full)")
  TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
    if (r_c < rows && n_c < cols) {
      LOGITS[(sk_row_base + size_t(m0 + r_c)) * size_t(E) + size_t(n0 + n_c)] = acc[i];
    }
  }
} else {
  _Pragma("clang loop unroll(full)")
  TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
    if (r_c < rows && n_c < cols) {
      LOGITS[(sk_row_base + size_t(m0 + r_c)) * size_t(E) + size_t(n0 + n_c)] = acc[i];
    }
  }
}

#elif FUSED_MOE_MODE == 52

// NAX Split-N / Split-K Small-M Router Launch 2: M-TG (1 SG/TG = 32 threads) optional fixed-order SPLIT_K fold
// + exact FP32 softmax + top-K + renorm + SG_LOGIT.
//   LOGITS  [M, E] (SPLIT_K == 1) or [SPLIT_K, M, E] (SPLIT_K > 1) float (L2-resident output of MODE 51)
//   XQ      [M, K]     int8  (H=256 FWHT-rotated + B256F quantized)
//   XS      [K/256, M] float
//   WSG_ROT [K]        float (H=256 FWHT-rotated shared_expert_gate weights)
// -> INDS     [M * NK] uint
// -> SCORES   [M, NK]  TOUT
// -> SG_LOGIT [M]      TOUT
// Template ints: K, E, NK, SPLIT_K. Template dtype: TOUT.
// Grid: (M * 32, 1, 1), TG: (32, 1, 1).
constexpr int FG = 256;
constexpr int KG = K / FG;
static_assert(K >= FG && (K % FG) == 0 && E >= NK && E <= 256 && NK >= 1 && NK <= 16, "invalid MODE 52 dims");
static_assert(SPLIT_K >= 1 && SPLIT_K <= KG && (KG % SPLIT_K) == 0, "MODE 52 SPLIT_K must divide KG");

const int M = XQ_shape[0];
const int tok = int(threadgroup_position_in_grid.x);
if (tok >= M) return;

const uint lane = thread_index_in_simdgroup;

// 1. Shared-expert gate logit: SG_LOGIT[tok] = sum_g XS[g, tok] * dot(XQ[tok, g*256..], WSG_ROT[g*256..])
{
  const device int8_t* xq_tok = XQ + size_t(tok) * size_t(K);
  float sg_acc = 0.0f;
  for (int g = 0; g < KG; ++g) {
    const int k_off = g * FG + int(lane) * 8;
    const uint2 xv = *(const device uint2*)(xq_tok + k_off);
    const char4 q0 = as_type<char4>(xv.x);
    const char4 q1 = as_type<char4>(xv.y);
    const float4 w0 = *(const device float4*)(WSG_ROT + k_off);
    const float4 w1 = *(const device float4*)(WSG_ROT + k_off + 4);
    float d = metal::dot(float4(q0), w0) + metal::dot(float4(q1), w1);
    d = simd_sum(d);
    if (lane == 0u) {
      sg_acc = metal::fma(d, float(XS[size_t(g) * size_t(M) + size_t(tok)]), sg_acc);
    }
  }
  if (lane == 0u) {
    SG_LOGIT[tok] = TOUT(sg_acc);
  }
}

// 2. Optional fixed-order SPLIT_K fold + exact FP32 softmax + top-K + renorm (identical math to MODE 35)
constexpr uint EPL = (E + 31) / 32;
const device float* rk = LOGITS + size_t(tok) * size_t(E);
const size_t stride_sk = size_t(M) * size_t(E);
(void)stride_sk;
float mine[EPL];
float mx = -INFINITY;
for (uint i = 0; i < EPL; ++i) {
  const uint e = lane + 32u * i;
  float v = -INFINITY;
  if (e < uint(E)) {
    if constexpr (SPLIT_K > 1) {
      v = rk[e];
      _Pragma("clang loop unroll(full)")
      for (int sk = 1; sk < SPLIT_K; ++sk) {
        v += rk[size_t(sk) * stride_sk + size_t(e)];
      }
    } else {
      v = rk[e];
    }
  }
  mine[i] = v;
  mx = metal::max(mx, v);
}
const float smax = simd_max(mx);
float acc_s = 0.0f;
for (uint i = 0; i < EPL; ++i) {
  const uint e = lane + 32u * i;
  acc_s += (e < uint(E)) ? fast::exp(mine[i] - smax) : 0.0f;
}
const float snorm = 1.0f / simd_sum(acc_s);
float prob[EPL];
for (uint i = 0; i < EPL; ++i) {
  const uint e = lane + 32u * i;
  prob[i] = (e < uint(E)) ? float(bfloat(fast::exp(mine[i] - smax) * snorm)) : -INFINITY;
}

uint my_sel_idx = 0u;
float my_sel_val = 0.0f;
for (int k_r = 0; k_r < NK; ++k_r) {
  float best = -INFINITY;
  uint bslot = 0xFFFFFFFFu;
  for (uint i = 0; i < EPL; ++i) {
    if (prob[i] >= best) { best = prob[i]; bslot = i; }
  }
  const float gmax = simd_max(best);
  const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0u;
  const uint gidx = metal::min(simd_max(cand), uint(E - 1));
  float sel_val = 0.0f;
  (void)sel_val;
  if constexpr (SPLIT_K > 1) {
    const float owner_val = ((gidx % 32u) == lane) ? mine[gidx / 32u] : 0.0f;
    sel_val = simd_shuffle(owner_val, ushort(gidx % 32u));
  }
  if ((gidx % 32u) == lane) prob[gidx / 32u] = -INFINITY;
  if (int(lane) == k_r) {
    my_sel_idx = gidx;
    if constexpr (SPLIT_K > 1) {
      my_sel_val = sel_val;
    } else {
      my_sel_val = rk[gidx];
    }
  }
}

float w = 0.0f;
if (int(lane) < NK) {
  w = metal::exp(my_sel_val - smax) * snorm;
}
float tot = 0.0f;
for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
w = w / tot;
if (int(lane) < NK) {
  const size_t out_off = size_t(tok) * size_t(NK) + size_t(lane);
  INDS[out_off] = my_sel_idx;
  SCORES[out_off] = TOUT(w);
}

#elif FUSED_MOE_MODE == 53

// Fused Split-K Reduce (+ optional B/R ws[n] scale + optional exact BF16 boundary) + SwiGLU +
// splitmix64 sign + FWHT256 + B256F int8 quantizer:
//   PARTIALS [SK * M, 2 * INTER] IN_T (f32 native Split-K output, or bf16/f16; reshaped from [SK, M, 2 * INTER])
//   WS       [2 * INTER]         float (only when WROW == 1, for B/R format)
// -> ACT_Q    [M, INTER]         int8
// -> ACT_S    [INTER / 256, M]   float
// Template ints: INTER, SK, NSG, ROUND_BF16. Template dtype: IN_T.
// Grid: (M * NSG * 32, 1, 1), TG: (NSG * 32, 1, 1) where NSG = min(INTER / 256, 8).
//   - For Qwen4 shared_gate_up (INTER=512): NSG=2 (64 threads/TG), 1 row/TG -> M=128 launches 128 TGs (100% 80-core fill).
//   - Fixed sequential s=0..SK-1 FP32 sum matching turbonax/src/kernels/reduce.metal, zero atomics, zero SMEM/barriers:
//     * ROUND_BF16 == 0: 0-ULP bit-for-bit match vs reduce(partials -> f32) -> swigluQuantHint8.
//     * ROUND_BF16 == 1: applies optional ws[n] and rounds both gate and up via float(bfloat(val)) to reproduce
//       the exact BF16 boundary of gemmI8Block(..., .bfloat16) -> swigluQuantHint8 (0-ULP on q bytes and s bits).
#ifndef WROW
#define WROW 0
#endif

static_assert(INTER >= 256 && (INTER % 256) == 0, "MODE 53 requires INTER >= 256 and INTER % 256 == 0");
static_assert(SK >= 1 && SK <= 16, "MODE 53 requires SK in 1..16");
static_assert(NSG >= 1 && NSG <= 8, "MODE 53 requires NSG in 1..8");
static_assert(ROUND_BF16 == 0 || ROUND_BF16 == 1, "MODE 53 requires ROUND_BF16 in {0, 1}");

constexpr int NSEG = INTER / 256;
constexpr int SPG = (NSEG + NSG - 1) / NSG;

const size_t total_rows = size_t(PARTIALS_shape[0]) / size_t(SK);
const int m = int(threadgroup_position_in_grid.x);
if (size_t(m) >= total_rows) return;

const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t row_stride = size_t(2 * INTER);
const size_t slice_stride = total_rows * row_stride;
const size_t in_row = size_t(m) * row_stride;
const size_t out_row = size_t(m) * size_t(INTER);

#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG;
  if (seg >= NSEG) break;
  const int k0 = seg * 256 + int(lane) * 8;

  float4 g0, g1, u0, u1;
  if constexpr (sizeof(IN_T) == 2) {
    const uint4 g_u4 = *(const device uint4*)(PARTIALS + in_row + size_t(k0));
    const uint4 u_u4 = *(const device uint4*)(PARTIALS + in_row + size_t(INTER) + size_t(k0));
    g0 = float4(as_type<vec<IN_T, 4>>(g_u4.xy));
    g1 = float4(as_type<vec<IN_T, 4>>(g_u4.zw));
    u0 = float4(as_type<vec<IN_T, 4>>(u_u4.xy));
    u1 = float4(as_type<vec<IN_T, 4>>(u_u4.zw));
#pragma clang loop unroll(full)
    for (int s = 1; s < SK; ++s) {
      const size_t s_row = size_t(s) * slice_stride + in_row;
      const uint4 gs_u4 = *(const device uint4*)(PARTIALS + s_row + size_t(k0));
      const uint4 us_u4 = *(const device uint4*)(PARTIALS + s_row + size_t(INTER) + size_t(k0));
      g0 += float4(as_type<vec<IN_T, 4>>(gs_u4.xy));
      g1 += float4(as_type<vec<IN_T, 4>>(gs_u4.zw));
      u0 += float4(as_type<vec<IN_T, 4>>(us_u4.xy));
      u1 += float4(as_type<vec<IN_T, 4>>(us_u4.zw));
    }
  } else {
    g0 = float4(*(const device vec<IN_T, 4>*)(PARTIALS + in_row + size_t(k0)));
    g1 = float4(*(const device vec<IN_T, 4>*)(PARTIALS + in_row + size_t(k0) + 4u));
    u0 = float4(*(const device vec<IN_T, 4>*)(PARTIALS + in_row + size_t(INTER) + size_t(k0)));
    u1 = float4(*(const device vec<IN_T, 4>*)(PARTIALS + in_row + size_t(INTER) + size_t(k0) + 4u));
#pragma clang loop unroll(full)
    for (int s = 1; s < SK; ++s) {
      const size_t s_row = size_t(s) * slice_stride + in_row;
      g0 += float4(*(const device vec<IN_T, 4>*)(PARTIALS + s_row + size_t(k0)));
      g1 += float4(*(const device vec<IN_T, 4>*)(PARTIALS + s_row + size_t(k0) + 4u));
      u0 += float4(*(const device vec<IN_T, 4>*)(PARTIALS + s_row + size_t(INTER) + size_t(k0)));
      u1 += float4(*(const device vec<IN_T, 4>*)(PARTIALS + s_row + size_t(INTER) + size_t(k0) + 4u));
    }
  }

#if WROW != 0
  g0 *= *(const device float4*)(WS + size_t(k0));
  g1 *= *(const device float4*)(WS + size_t(k0) + 4u);
  u0 *= *(const device float4*)(WS + size_t(INTER) + size_t(k0));
  u1 *= *(const device float4*)(WS + size_t(INTER) + size_t(k0) + 4u);
#endif

  if constexpr (ROUND_BF16 != 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      g0[r] = float(bfloat(g0[r]));
      g1[r] = float(bfloat(g1[r]));
      u0[r] = float(bfloat(u0[r]));
      u1[r] = float(bfloat(u1[r]));
    }
  }

  const uint smask = tnx_sign_mask8(size_t(k0));
  float v[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float gv0 = g0[r];
    const float sw0 = (gv0 / (1.0f + metal::exp(-gv0))) * u0[r];
    v[r] = ((smask >> uint(r)) & 1u) != 0u ? -sw0 : sw0;
    const float gv1 = g1[r];
    const float sw1 = (gv1 / (1.0f + metal::exp(-gv1))) * u1[r];
    v[4 + r] = ((smask >> uint(4 + r)) & 1u) != 0u ? -sw1 : sw1;
  }

  TNX_FWHT256(v, 0, lane);

  float t = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
  const float a = simd_max(t);
  const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
  const float inv = precise::divide(1.0f, sv);
  char4 q0, q1;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
    q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
  }
  *(device uint2*)(ACT_Q + out_row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
  if (lane == 0u) {
    ACT_S[size_t(seg) * total_rows + size_t(m)] = sv;
  }
}

#undef WROW

#endif

#if FUSED_MOE_MODE == 1 || FUSED_MOE_MODE == 3 || FUSED_MOE_MODE == 4 || FUSED_MOE_MODE == 6 || FUSED_MOE_MODE == 17 || FUSED_MOE_MODE == 18 || FUSED_MOE_MODE == 20 || FUSED_MOE_MODE == 25 || FUSED_MOE_MODE == 26 || FUSED_MOE_MODE == 30 || FUSED_MOE_MODE == 31 || FUSED_MOE_MODE == 33 || FUSED_MOE_MODE == 36 || FUSED_MOE_MODE == 37 || FUSED_MOE_MODE == 40 || FUSED_MOE_MODE == 47 || FUSED_MOE_MODE == 53
#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#undef TNX_FWHT256_UNSCALED
#endif
