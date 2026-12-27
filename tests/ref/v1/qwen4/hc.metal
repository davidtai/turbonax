// turbonax_hint8_hc: Fused Hyper-Connection kernels for HINT8:
//   HC_MODE == 1: hcNormRotWrite (optional deferred hcWrite + per-stream RMSNorm * norm_w + inj)
//   HC_MODE == 2: hcInject2Sig   (n4 [M, HC*HIDDEN] @ inj_w [HC*HIDDEN, HC] -> 2 * sigmoid -> [M, HC, 1] bf16)
//   HC_MODE == 3: hcSiluRotUpMix (SiLU(down) + FWHT256 + up INT8-RF GEMV + sigmoid * n4 + mean_hc -> mixed)
//   HC_MODE == 4: hcNormQuantPrefill (DROP_N4=0: writes n4; DROP_N4=1: writes inv_rms [M, HC] f32, skips n4)
//   HC_MODE == 5: hcSiluQuantRf
//   HC_MODE == 6: hcUpMixPrefill (NAX up GEMM + sigmoid * n4 + mean_hc -> mixed [1, M, HIDDEN] bf16; FROM_H=1 recomputes n4 in registers from h_cur, norm_w, inv_rms)
//   HC_MODE == 7: hcNormQuantDecode (parallel (HC, M) TG grid: optional hcWrite + norm + n4 + rot + i8/f32 quant + partial inj)
//   HC_MODE == 8: hcNormRotDown (2-launch HC Launch 1: optional hcWrite + norm + n4 + rot in TG + down HINT8 GEMV partials + partial inj)
//   HC_MODE == 14: hcDownSiluQuantRfPrefill (NAX down B256F GEMM + SiLU + splitmix64 + H256 FWHT + INT8-RF quant -> act_q, act_s)
//   HC_MODE == 15: hcNormWriteDownSiluQuantRfPrefill (fused hcWrite + RMSNorm + inv_rms + norm_w + FWHT256 + INT8 quant in SMEM + NAX down + SiLU + FWHT256 + INT8-RF quant + optional inj)
//   HC_MODE == 16: hcFullSitePrefill (single-dispatch full-site HC prefill: Phase 1 1-pass hcWrite + norm + inj + FWHT256 + INT8 quant + NAX down + SiLU + FWHT256 + INT8-RF quant in SMEM; Phase 2 NAX up + sigmoid * norm + mean -> mixed)
//   HC_MODE == 17: hcSiluRotUpMixU2v (Wave 4B L2 zero-TG-reduce vectorized decode: 4 lanes/output, 4x uint4 pre-issued before act_tg+barrier, BM=M for M=1..8)
//   HC_MODE == 18: hcNormRotDownFast (Wave 4B L1 load-first RPS=1 KSPLIT=1 high-BW decode: all 4 uint4 down_q + down_s + norm_w pre-issued before RMSNorm+FWHT256, BM=M for M=1..8; FAST3=1 eliminates 4-TG tail)
//   HC_MODE == 19: hcMixedRot256 (Wave 4B-1b 0-barrier 0-SMEM block-256 SplitMix64 sign + FWHT256 on mixed [1, M, HIDDEN] bf16 -> mixed_rot [M, HIDDEN] ROT_T)
//   HC_MODE == 20: hcRouterPartsReduceTopKGate (deterministic reduction of r_part[M, L2_NTG, E] + sg_part[M, L2_NTG] -> inds_u32, scores, sg_logit)
//   HC_MODE == 21: hcSmallMNormQuant (parallel (HC, M) TG grid for M=16..128: 1-pass optional hcWrite + per-stream RMSNorm -> inv_rms + norm_w + SplitMix64 + FWHT256 + INT8-B256F quant -> xq, xs + optional inj_part; ZERO M-templated PSOs)
//   HC_MODE == 22: hcSmallMDownSplitK (small-M NAX down GEMM with BN=64 x SPLIT_K=16 -> 64 TGs, BM in {32,64,128} so W_down [256, 8192] is read ONCE across all M rows; ZERO M-templated PSOs)
//   HC_MODE == 23: hcSmallMSiluQuantRf (M-TG 1-SG/row deterministic down_part reduction + SiLU + SplitMix64 + FWHT256 + INT8-RF quant -> act_q, act_s + optional inj_part reduction -> inj)
//   HC_MODE == 24: hcSmallMSiluUpMixFromDownPart (Wave 9A 3-launch fusion of HC_MODE 23 + HC_MODE 6: reduces down_part -> act_q/act_s in SMEM + optional inj on tg_x==0, then NAX up-mix FROM_H=1 -> mixed; 0-ULP vs 23+6)
//   HC_MODE == 25: hcSmallMNormDownFused (Wave 9B 2-launch fusion of HC_MODE 21 + HC_MODE 22: 1 split per HC stream s=0..HC-1, optional hcWrite + RMSNorm + FWHT256 + INT8 quant in SMEM + NAX down GEMM -> down_part [HC, M, 256], zero xq/xs DRAM traffic)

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

#define TNX_HC_REDUCE_INJ(inj_part_, inj_dim2_, inj_, m_base_, bm_, hc_, nsg_, sgid_, lane_) \
  do {                                                                                       \
    if ((inj_dim2_) == (hc_) * 8) {                                                          \
      for (int idx_ = int(sgid_); idx_ < (bm_) * (hc_); idx_ += (nsg_)) {                    \
        const int m_row_ = (m_base_) + idx_ / (hc_);                                         \
        const int o_ = idx_ % (hc_);                                                         \
        float p_ = 0.0f;                                                                     \
        for (uint k_ = (lane_); k_ < uint((hc_) * 8); k_ += 32u) {                           \
          p_ += (inj_part_)[(size_t(m_row_) * size_t(hc_) + size_t(o_)) * size_t((hc_) * 8) + size_t(k_)]; \
        }                                                                                    \
        const float tot_ = simd_sum(p_);                                                     \
        if ((lane_) == 0u) {                                                                 \
          const float raw_bf_ = float(bfloat(tot_));                                         \
          (inj_)[size_t(m_row_) * size_t(hc_) + size_t(o_)] =                                \
              bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf_)));                            \
        }                                                                                    \
      }                                                                                      \
    } else {                                                                                 \
      const uint tid_inj_ = (sgid_) * 32u + (lane_);                                         \
      if (tid_inj_ < uint((bm_) * (hc_))) {                                                  \
        const int m_i_ = int(tid_inj_) / (hc_);                                              \
        const int o_ = int(tid_inj_) % (hc_);                                                \
        const int m_row_ = (m_base_) + m_i_;                                                 \
        float tot_ = 0.0f;                                                                   \
        _Pragma("clang loop unroll(full)")                                                   \
        for (int s_idx_ = 0; s_idx_ < (hc_); ++s_idx_) {                                     \
          tot_ += (inj_part_)[(size_t(m_row_) * size_t(hc_) + size_t(s_idx_)) * size_t(hc_) + size_t(o_)]; \
        }                                                                                    \
        const float raw_bf_ = float(bfloat(tot_));                                           \
        (inj_)[size_t(m_row_) * size_t(hc_) + size_t(o_)] =                                  \
            bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf_)));                              \
      }                                                                                      \
    }                                                                                        \
  } while (0)

#if HC_MODE == 1

#ifndef HC_PAR_STREAM
#define HC_PAR_STREAM 0
#endif

static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 16384, "HIDDEN must be a multiple of 256 up to 16384");
static_assert(HC >= 1 && HC <= 16, "HC");
constexpr int NSG = 8;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;

const int m_idx = int(threadgroup_position_in_grid.y);
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

#if HC_WITH_WRITE != 0
const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
#endif

threadgroup float red[NSG];
float inj_acc[HC];
#pragma clang loop unroll(full)
for (int o = 0; o < HC; ++o) inj_acc[o] = 0.0f;

#if HC_PAR_STREAM != 0
const int s_idx = int(threadgroup_position_in_grid.x);
if (s_idx >= HC) return;
{
#else
for (int s_idx = 0; s_idx < HC; ++s_idx) {
  if (s_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
  const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
  const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
#endif

  float x_reg[MAX_C * 8];
  float sum_sq = 0.0f;

#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB_STREAM) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> h0 = *(const device vec<bfloat, 4>*)(h_in + stream_off + k_local);
      const vec<bfloat, 4> h1 = *(const device vec<bfloat, 4>*)(h_in + stream_off + k_local + 4u);
#if HC_WITH_WRITE != 0
      const vec<bfloat, 4> p0 = *(const device vec<bfloat, 4>*)(prev_out + out_off + k_local);
      const vec<bfloat, 4> p1 = *(const device vec<bfloat, 4>*)(prev_out + out_off + k_local + 4u);
      vec<bfloat, 4> w0;
      vec<bfloat, 4> w1;
      for (int r = 0; r < 4; ++r) {
        const float v0 = float(h0[r]) + float(p0[r]) * inj_s;
        const float v1 = float(h1[r]) + float(p1[r]) * inj_s;
        const bfloat bf0 = bfloat(v0);
        const bfloat bf1 = bfloat(v1);
        w0[r] = bf0;
        w1[r] = bf1;
        x_reg[c * 8 + r] = float(bf0);
        x_reg[c * 8 + 4 + r] = float(bf1);
        sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
        sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
      }
      *(device vec<bfloat, 4>*)(h_next + stream_off + k_local) = w0;
      *(device vec<bfloat, 4>*)(h_next + stream_off + k_local + 4u) = w1;
#else
      for (int r = 0; r < 4; ++r) {
        const float v0 = float(h0[r]);
        const float v1 = float(h1[r]);
        x_reg[c * 8 + r] = v0;
        x_reg[c * 8 + 4 + r] = v1;
        sum_sq = metal::fma(v0, v0, sum_sq);
        sum_sq = metal::fma(v1, v1, sum_sq);
      }
#endif
    }
  }

  sum_sq = simd_sum(sum_sq);
  if (lane == 0u) red[sgid] = sum_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) total_sq += red[i];
  const float eps = as_type<float>(uint(EPS_BITS));
  const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB_STREAM) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> nw0 = *(const device vec<bfloat, 4>*)(norm_w + nw_off + k_local);
      const vec<bfloat, 4> nw1 = *(const device vec<bfloat, 4>*)(norm_w + nw_off + k_local + 4u);
      vec<bfloat, 4> out0;
      vec<bfloat, 4> out1;
      float rot_v[8];
      for (int r = 0; r < 4; ++r) {
        const float n0 = float(bfloat(x_reg[c * 8 + r] * inv_rms)) * float(nw0[r]);
        const float n1 = float(bfloat(x_reg[c * 8 + 4 + r] * inv_rms)) * float(nw1[r]);
        const bfloat bf0 = bfloat(n0);
        const bfloat bf1 = bfloat(n1);
        out0[r] = bf0;
        out1[r] = bf1;
        float s0, s1;
        TNX_SPLITMIX_SIGN(nw_off + k_local + size_t(r), s0);
        TNX_SPLITMIX_SIGN(nw_off + k_local + 4u + size_t(r), s1);
        rot_v[r] = float(bf0) * s0;
        rot_v[4 + r] = float(bf1) * s1;
        if (WITH_INJ != 0) {
          const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
          const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
          if constexpr (HC == 4) {
            const vec<bfloat, 4> wr0 = *(const device vec<bfloat, 4>*)(inj_w + w0_row);
            const vec<bfloat, 4> wr1 = *(const device vec<bfloat, 4>*)(inj_w + w1_row);
#pragma clang loop unroll(full)
            for (int o = 0; o < 4; ++o) {
              inj_acc[o] = metal::fma(float(bf0), float(wr0[o]), inj_acc[o]);
              inj_acc[o] = metal::fma(float(bf1), float(wr1[o]), inj_acc[o]);
            }
          } else {
            for (int o = 0; o < HC; ++o) {
              inj_acc[o] = metal::fma(float(bf0), float(inj_w[w0_row + size_t(o)]), inj_acc[o]);
              inj_acc[o] = metal::fma(float(bf1), float(inj_w[w1_row + size_t(o)]), inj_acc[o]);
            }
          }
        }
      }
      *(device vec<bfloat, 4>*)(n4 + stream_off + k_local) = out0;
      *(device vec<bfloat, 4>*)(n4 + stream_off + k_local + 4u) = out1;

      TNX_FWHT256(rot_v, 0, lane);
      *(device vec<ROT_T, 4>*)(n_rot + stream_off + k_local) = vec<ROT_T, 4>(ROT_T(rot_v[0]), ROT_T(rot_v[1]), ROT_T(rot_v[2]), ROT_T(rot_v[3]));
      *(device vec<ROT_T, 4>*)(n_rot + stream_off + k_local + 4u) = vec<ROT_T, 4>(ROT_T(rot_v[4]), ROT_T(rot_v[5]), ROT_T(rot_v[6]), ROT_T(rot_v[7]));
    }
  }
#if HC_PAR_STREAM != 0
}

if (WITH_INJ != 0) {
  threadgroup float red_inj[NSG * HC];
#pragma clang loop unroll(full)
  for (int o = 0; o < HC; ++o) {
    const float ss = simd_sum(inj_acc[o]);
    if (lane == 0u) red_inj[int(sgid) * HC + o] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(HC)) {
    const int o = int(tid);
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_inj[g * HC + o];
    inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)] = tot;
  }
} else if (tid < uint(HC)) {
  inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + tid] = 0.0f;
}
#else
}

if (WITH_INJ != 0) {
  threadgroup float red_inj[NSG * HC];
#pragma clang loop unroll(full)
  for (int o = 0; o < HC; ++o) {
    const float ss = simd_sum(inj_acc[o]);
    if (lane == 0u) red_inj[int(sgid) * HC + o] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(HC)) {
    const int o = int(tid);
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_inj[g * HC + o];
    const float raw_bf = float(bfloat(tot));
    const float val = 2.0f / (1.0f + metal::exp(-raw_bf));
    inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(val);
  }
} else if (tid < uint(HC)) {
  inj[size_t(m_idx) * size_t(HC) + tid] = bfloat(0.0f);
}
#endif

#elif HC_MODE == 2

static_assert(HC >= 1 && HC <= 8, "HC");
static_assert((K_W % 256) == 0, "K_W must be a multiple of 256");

const int m_idx = int(threadgroup_position_in_grid.y);
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;

const size_t x_row = size_t(m_idx) * size_t(K_W);
float acc[HC];
#pragma clang loop unroll(full)
for (int s = 0; s < HC; ++s) acc[s] = 0.0f;

for (int k = int(tid); k < K_W; k += 256) {
  const float xv = float(n4[x_row + size_t(k)]);
  const device bfloat* wr = inj_w + size_t(k) * size_t(HC);
#pragma clang loop unroll(full)
  for (int s = 0; s < HC; ++s) {
    acc[s] = metal::fma(xv, float(wr[s]), acc[s]);
  }
}

threadgroup float red[8 * HC];
#pragma clang loop unroll(full)
for (int s = 0; s < HC; ++s) {
  const float ss = simd_sum(acc[s]);
  if (lane == 0u) red[int(sgid) * HC + s] = ss;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(HC)) {
  const int s = int(tid);
  float tot = 0.0f;
#pragma clang loop unroll(full)
  for (int g = 0; g < 8; ++g) tot += red[g * HC + s];
  const float raw_bf = float(bfloat(tot));
  const float val = 2.0f / (1.0f + metal::exp(-raw_bf));
  inj[size_t(m_idx) * size_t(HC) + size_t(s)] = bfloat(val);
}

#elif HC_MODE == 3

#ifndef HC_WITH_INJ_REDUCE
#define HC_WITH_INJ_REDUCE 0
#endif
#ifndef HC_SUM_PARTIALS
#define HC_SUM_PARTIALS 0
#endif
#ifndef HC_WITH_ROT_OUT
#define HC_WITH_ROT_OUT 0
#endif
#ifndef HC_WITH_ROUTER_PARTS
#define HC_WITH_ROUTER_PARTS 0
#endif

static_assert(HC >= 1 && HC <= 8, "HC");
#if HC_WITH_ROT_OUT == 1
static_assert((HIDDEN % 256) == 0, "HIDDEN must be a multiple of 256 when HC_WITH_ROT_OUT != 0");
static_assert(BM >= 1 && BM <= 4, "BM must be 1..4");

const int m_base = int(threadgroup_position_in_grid.y) * BM;
const uint lane = thread_index_in_simdgroup;
const uint sgid = simdgroup_index_in_threadgroup;

float act[BM][8];
#pragma clang loop unroll(full)
for (int m_i = 0; m_i < BM; ++m_i) {
  const int m_row = m_base + m_i;
#if HC_SUM_PARTIALS != 0
  float4 dp0 = float4(0.0f);
  float4 dp1 = float4(0.0f);
  const int n_parts = down_part_shape[1];
  for (int s_i = 0; s_i < n_parts; ++s_i) {
    const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
    dp0 += *(const device float4*)(down_part + dp_off);
    dp1 += *(const device float4*)(down_part + dp_off + 4u);
  }
  const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
  const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
  const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
  const vec<bfloat, 4> d0_v = *(const device vec<bfloat, 4>*)(down_out + down_off);
  const vec<bfloat, 4> d1_v = *(const device vec<bfloat, 4>*)(down_out + down_off + 4u);
#endif
  for (int r = 0; r < 4; ++r) {
    const float a0 = float(d0_v[r]);
    const float a1 = float(d1_v[r]);
    const float sw0 = a0 / (1.0f + metal::exp(-a0));
    const float sw1 = a1 / (1.0f + metal::exp(-a1));
    float s0, s1;
    TNX_SPLITMIX_SIGN(size_t(lane) * 8u + size_t(r), s0);
    TNX_SPLITMIX_SIGN(size_t(lane) * 8u + 4u + size_t(r), s1);
    act[m_i][r] = sw0 * s0;
    act[m_i][4 + r] = sw1 * s1;
  }
  TNX_FWHT256(act[m_i], 0, lane);
}

threadgroup float mix_tg[BM * 256];
for (int sub = 0; sub < 4; ++sub) {
  const int d0 = int(threadgroup_position_in_grid.x) * 256 + int(sgid) * 32 + sub * 8;

  float acc_lane[BM];
#pragma clang loop unroll(full)
  for (int m_i = 0; m_i < BM; ++m_i) acc_lane[m_i] = 0.0f;

  for (int s = 0; s < HC; ++s) {
    const size_t up_base = size_t(s) * size_t(HIDDEN) + size_t(d0);
    float p[BM][8];
#pragma clang loop unroll(full)
    for (int c = 0; c < 8; ++c) {
      const size_t up_row = up_base + size_t(c);
      const uint2 wq = *(const device uint2*)(up_q + up_row * 256u + size_t(lane) * 8u);
      const char4 c0 = as_type<char4>(wq.x);
      const char4 c1 = as_type<char4>(wq.y);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
#pragma clang loop unroll(full)
      for (int m_i = 0; m_i < BM; ++m_i) {
        const float4 a0 = float4(act[m_i][0], act[m_i][1], act[m_i][2], act[m_i][3]);
        const float4 a1 = float4(act[m_i][4], act[m_i][5], act[m_i][6], act[m_i][7]);
        p[m_i][c] = metal::dot(w0, a0) + metal::dot(w1, a1);
      }
    }
    const float up_s_val = (lane < 8u) ? float(up_s[up_base + size_t(lane)]) : 0.0f;
#pragma clang loop unroll(full)
    for (int m_i = 0; m_i < BM; ++m_i) {
      const int m_row = m_base + m_i;
      const size_t n4_base = (size_t(m_row) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(d0);
      float q[4];
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const float keep0 = (lane & 1u) ? p[m_i][2 * i + 1] : p[m_i][2 * i];
        const float send0 = (lane & 1u) ? p[m_i][2 * i] : p[m_i][2 * i + 1];
        q[i] = keep0 + simd_shuffle_xor(send0, ushort(1));
      }
      float r[2];
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
        const float keep1 = (lane & 2u) ? q[2 * i + 1] : q[2 * i];
        const float send1 = (lane & 2u) ? q[2 * i] : q[2 * i + 1];
        r[i] = keep1 + simd_shuffle_xor(send1, ushort(2));
      }
      const float keep2 = (lane & 4u) ? r[1] : r[0];
      const float send2 = (lane & 4u) ? r[0] : r[1];
      float my_dot = keep2 + simd_shuffle_xor(send2, ushort(4));
      my_dot += simd_shuffle_xor(my_dot, ushort(8));
      my_dot += simd_shuffle_xor(my_dot, ushort(16));

      if (lane < 8u) {
        const float u_dot = my_dot * up_s_val;
        const float sig = 1.0f / (1.0f + metal::exp(-u_dot));
        const float n_elem = float(n4[n4_base + size_t(lane)]);
        acc_lane[m_i] = metal::fma(sig, n_elem, acc_lane[m_i]);
      }
    }
  }

  if (lane < 8u) {
    const float inv_hc = 1.0f / float(HC);
    const uint local_col = sgid * 32u + uint(sub) * 8u + lane;
    float msgn;
    TNX_SPLITMIX_SIGN(size_t(d0) + size_t(lane), msgn);
#pragma clang loop unroll(full)
    for (int m_i = 0; m_i < BM; ++m_i) {
      const int m_row = m_base + m_i;
      const size_t out_off = size_t(m_row) * size_t(HIDDEN) + size_t(d0);
      const bfloat mv = bfloat(acc_lane[m_i] * inv_hc);
      mixed[out_off + size_t(lane)] = mv;
      mix_tg[m_i * 256 + int(local_col)] = float(mv) * msgn;
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
for (int m_i = int(sgid); m_i < BM; m_i += 8) {
  const int m_row = m_base + m_i;
  const uint k_off = lane * 8u;
  float mr[8];
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    mr[r] = mix_tg[m_i * 256 + int(k_off) + r];
  }
  TNX_FWHT256(mr, 0, lane);
  const size_t rot_off = size_t(m_row) * size_t(HIDDEN) + size_t(threadgroup_position_in_grid.x) * 256u + size_t(k_off);
  *(device vec<ROT_T, 4>*)(mixed_rot + rot_off) = vec<ROT_T, 4>(ROT_T(mr[0]), ROT_T(mr[1]), ROT_T(mr[2]), ROT_T(mr[3]));
  *(device vec<ROT_T, 4>*)(mixed_rot + rot_off + 4u) = vec<ROT_T, 4>(ROT_T(mr[4]), ROT_T(mr[5]), ROT_T(mr[6]), ROT_T(mr[7]));
}
#elif HC_WITH_ROT_OUT == 2
static_assert(HC == 4 && UP_JHS != 0 && (HIDDEN % 256) == 0 && NSG == 16, "HC_WITH_ROT_OUT==2 requires HC==4, UP_JHS!=0, HIDDEN%256==0, NSG==16");

const int m_row = int(threadgroup_position_in_grid.y);
const int blk = int(threadgroup_position_in_grid.x);
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint part = lane & 7u;
const uint h = lane >> 3;
const uint j_base = uint(blk) * 256u + sgid * 16u;

threadgroup bfloat act_tg[256] __attribute__((aligned(16)));
threadgroup float mix_tg[256] __attribute__((aligned(16)));

// Pre-issue first weight loads for cs = 0 before barrier to overlap with SG 0 SiLU + FWHT256.
const size_t wrow0 = size_t(j_base) * 4u + size_t(h);
const device uint4* wq4_0 = (const device uint4*)(up_q + wrow0 * 256u);
uint4 wv_cur0 = wq4_0[part];
uint4 wv_cur1 = wq4_0[8u + part];

if (sgid == 0u) {
  float act[8];
#if HC_SUM_PARTIALS != 0
  float4 dp0 = float4(0.0f);
  float4 dp1 = float4(0.0f);
  const int n_parts = down_part_shape[1];
  for (int s_i = 0; s_i < n_parts; ++s_i) {
    const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
    dp0 += *(const device float4*)(down_part + dp_off);
    dp1 += *(const device float4*)(down_part + dp_off + 4u);
  }
  const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
  const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
  const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
  const uint4 du = *(const device uint4*)(down_out + down_off);
  const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
  const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
  const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
  for (int r = 0; r < 4; ++r) {
    const float a0 = float(d0_v[r]);
    const float a1 = float(d1_v[r]);
    const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
    const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
    act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
    act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
  }
  TNX_FWHT256(act, 0, lane);
  const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
  const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
  *(threadgroup uint4*)(act_tg + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
}
#if HC_WITH_INJ_REDUCE != 0
if (blk == 0 && sgid >= 1u && sgid <= 4u) {
  TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_row, 1, 4, 4, sgid - 1u, lane);
}
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint cs = 0u; cs < 16u; ++cs) {
  uint4 wv_nxt0 = uint4(0);
  uint4 wv_nxt1 = uint4(0);
  if (cs + 1u < 16u) {
    const uint j_nxt = j_base + cs + 1u;
    const size_t wrow_nxt = size_t(j_nxt) * 4u + size_t(h);
    const device uint4* wq4_nxt = (const device uint4*)(up_q + wrow_nxt * 256u);
    wv_nxt0 = wq4_nxt[part];
    wv_nxt1 = wq4_nxt[8u + part];
  }
  const uint j_cur = j_base + cs;
  const size_t wrow_cur = size_t(j_cur) * 4u + size_t(h);
  const float up_sc = (part == 0u) ? float(up_s[wrow_cur]) : 0.0f;

  float acc = 0.0f;
  {
    const char4 c0 = as_type<char4>(wv_cur0.x), c1 = as_type<char4>(wv_cur0.y);
    const char4 c2 = as_type<char4>(wv_cur0.z), c3 = as_type<char4>(wv_cur0.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const uint k0 = part * 16u;
    const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + k0);
    const uint4 av0 = ap4[0], av1 = ap4[1];
    acc += metal::dot(w0, float4(as_type<vec<bfloat, 4>>(av0.xy))) +
           metal::dot(w1, float4(as_type<vec<bfloat, 4>>(av0.zw))) +
           metal::dot(w2, float4(as_type<vec<bfloat, 4>>(av1.xy))) +
           metal::dot(w3, float4(as_type<vec<bfloat, 4>>(av1.zw)));
  }
  {
    const char4 c0 = as_type<char4>(wv_cur1.x), c1 = as_type<char4>(wv_cur1.y);
    const char4 c2 = as_type<char4>(wv_cur1.z), c3 = as_type<char4>(wv_cur1.w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
    const uint k0 = 128u + part * 16u;
    const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + k0);
    const uint4 av0 = ap4[0], av1 = ap4[1];
    acc += metal::dot(w0, float4(as_type<vec<bfloat, 4>>(av0.xy))) +
           metal::dot(w1, float4(as_type<vec<bfloat, 4>>(av0.zw))) +
           metal::dot(w2, float4(as_type<vec<bfloat, 4>>(av1.xy))) +
           metal::dot(w3, float4(as_type<vec<bfloat, 4>>(av1.zw)));
  }

  acc += simd_shuffle_xor(acc, ushort(1));
  acc += simd_shuffle_xor(acc, ushort(2));
  acc += simd_shuffle_xor(acc, ushort(4));
  float mv = 0.0f;
  if (part == 0u) {
    const float sig = 1.0f / (1.0f + metal::fast::exp(-(acc * up_sc)));
    const float xn = float(n4[(size_t(m_row) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j_cur)]);
    mv = sig * xn;
  }
  mv += simd_shuffle_xor(mv, ushort(8));
  mv += simd_shuffle_xor(mv, ushort(16));
  if (lane == 0u) {
    const bfloat mvb = bfloat(mv * 0.25f);
    mixed[size_t(m_row) * size_t(HIDDEN) + size_t(j_cur)] = mvb;
    float msgn;
    TNX_SPLITMIX_SIGN(size_t(j_cur), msgn);
    mix_tg[sgid * 16u + cs] = float(mvb) * msgn;
  }
  wv_cur0 = wv_nxt0;
  wv_cur1 = wv_nxt1;
}

threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgid == 0u) {
  const uint k_off = lane * 8u;
  float mr[8];
  const threadgroup float4* mp4 = (const threadgroup float4*)(mix_tg + k_off);
  const float4 m0 = mp4[0];
  const float4 m1 = mp4[1];
  mr[0] = m0.x; mr[1] = m0.y; mr[2] = m0.z; mr[3] = m0.w;
  mr[4] = m1.x; mr[5] = m1.y; mr[6] = m1.z; mr[7] = m1.w;
  TNX_FWHT256(mr, 0, lane);
  const size_t rot_off = size_t(m_row) * size_t(HIDDEN) + size_t(blk) * 256u + size_t(k_off);
  *(device vec<ROT_T, 4>*)(mixed_rot + rot_off) = vec<ROT_T, 4>(ROT_T(mr[0]), ROT_T(mr[1]), ROT_T(mr[2]), ROT_T(mr[3]));
  *(device vec<ROT_T, 4>*)(mixed_rot + rot_off + 4u) = vec<ROT_T, 4>(ROT_T(mr[4]), ROT_T(mr[5]), ROT_T(mr[6]), ROT_T(mr[7]));
}
#else
static_assert((HIDDEN % 8) == 0, "HIDDEN must be a multiple of 8");
static_assert(BM >= 1 && BM <= 8, "BM must be 1..8");
static_assert(UP_VEC != 0 || BM <= 4, "non-UP_VEC requires BM <= 4");
static_assert(L2_NTG == 0 || L2_NTG == 80 || L2_NTG == 160, "L2_NTG must be 0, 80, or 160");

const int m_base = int(threadgroup_position_in_grid.y) * BM;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid_up = sgid * 32u + lane;
#if HC_WITH_ROUTER_PARTS != 0
static_assert(L2_NTG != 0 && UP_VEC != 0 && UP_JHS != 0 && DEC_V2 != 0 && HC == 4, "HC_WITH_ROUTER_PARTS requires L2_NTG!=0, UP_VEC, UP_JHS, DEC_V2, HC==4");
static_assert(E >= 1 && E <= 256, "HC_WITH_ROUTER_PARTS requires 1 <= E <= 256");
constexpr int MAX_J_TG = (HIDDEN + L2_NTG - 1) / L2_NTG;
threadgroup union {
  bfloat act_tg[BM * 256];
  float red_r[NSG * E];
} smem_rp __attribute__((aligned(16)));
threadgroup bfloat* act_tg = smem_rp.act_tg;
threadgroup bfloat mix_tg[BM * MAX_J_TG] __attribute__((aligned(16)));
#else
threadgroup bfloat act_tg[BM * 256] __attribute__((aligned(16)));
#endif

if constexpr (UP_VEC != 0) {
  static_assert(HC == 4 && (HIDDEN % 16) == 0, "UP_VEC requires HC==4 and HIDDEN divisible by 16");
  static_assert(NSG == 2 || NSG == 4 || NSG == 8, "NSG must be 2, 4, or 8");
  static_assert(COL_SG == 1 || COL_SG == 2 || COL_SG == 4 || COL_SG == 8, "COL_SG must be 1, 2, 4, or 8");
  static_assert(DEC_V2 != 0 || BM <= NSG, "legacy UP_VEC requires BM <= NSG");

  if constexpr (DEC_V2 != 0) {
    if constexpr (L2_NTG != 0 || COL_SG == 4 || COL_SG == 8) {
      const uint tg_x = threadgroup_position_in_grid.x;
      if constexpr (L2_NTG == 0) {
        static_assert((HIDDEN % (NSG * COL_SG)) == 0, "HIDDEN must be a multiple of NSG * COL_SG");
      } else {
        if (tg_x >= uint(L2_NTG)) return;
      }
      const uint part = lane & 7u;
      const uint h = lane >> 3;
      const uint j_lo = (L2_NTG != 0) ? ((tg_x * uint(HIDDEN)) / uint(L2_NTG)) : ((tg_x * uint(NSG) + sgid) * uint(COL_SG));
      const uint j_hi = (L2_NTG != 0) ? (((tg_x + 1u) * uint(HIDDEN)) / uint(L2_NTG)) : (j_lo + uint(COL_SG));
      const uint j0 = (L2_NTG != 0) ? (j_lo + sgid) : j_lo;
      const uint j_step = (L2_NTG != 0) ? uint(NSG) : 1u;
      uint4 wv_cur0 = uint4(0);
      uint4 wv_cur1 = uint4(0);
      if (j0 < j_hi) {
        const size_t wrow0 = (UP_JHS != 0) ? (size_t(j0) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j0));
        const device uint4* wq4_0 = (const device uint4*)(up_q + wrow0 * 256u);
        wv_cur0 = wq4_0[part];
        wv_cur1 = wq4_0[8 + part];
      }

      for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
        const int m_row = m_base + m_i;
        float act[8];
#if HC_SUM_PARTIALS != 0
        float4 dp0 = float4(0.0f);
        float4 dp1 = float4(0.0f);
        const int n_parts = down_part_shape[1];
        for (int s_i = 0; s_i < n_parts; ++s_i) {
          const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
          dp0 += *(const device float4*)(down_part + dp_off);
          dp1 += *(const device float4*)(down_part + dp_off + 4u);
        }
        const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
        const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
        const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
        const uint4 du = *(const device uint4*)(down_out + down_off);
        const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
        const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
        const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
        for (int r = 0; r < 4; ++r) {
          const float a0 = float(d0_v[r]);
          const float a1 = float(d1_v[r]);
          const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
          const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
          act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
          act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
        }
        TNX_FWHT256(act, 0, lane);
        const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
        const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
        *(threadgroup uint4*)(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
      }
#if HC_WITH_INJ_REDUCE != 0
      if (threadgroup_position_in_grid.x == 0u) {
        TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, 4, NSG, sgid, lane);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint j_cur = j0; j_cur < j_hi; j_cur += j_step) {
        uint4 wv_nxt0 = uint4(0);
        uint4 wv_nxt1 = uint4(0);
        const uint j_nxt = j_cur + j_step;
        if (j_nxt < j_hi) {
          const size_t wrow_nxt = (UP_JHS != 0) ? (size_t(j_nxt) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j_nxt));
          const device uint4* wq4_nxt = (const device uint4*)(up_q + wrow_nxt * 256u);
          wv_nxt0 = wq4_nxt[part];
          wv_nxt1 = wq4_nxt[8 + part];
        }
        const size_t wrow_cur = (UP_JHS != 0) ? (size_t(j_cur) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j_cur));
        const float up_sc = (part == 0u) ? float(up_s[wrow_cur]) : 0.0f;

        float acc_v[BM];
#pragma clang loop unroll(full)
        for (int r = 0; r < BM; ++r) acc_v[r] = 0.0f;

        {
          const char4 c0 = as_type<char4>(wv_cur0.x), c1 = as_type<char4>(wv_cur0.y);
          const char4 c2 = as_type<char4>(wv_cur0.z), c3 = as_type<char4>(wv_cur0.w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
          const uint k0 = part * 16u;
#pragma clang loop unroll(full)
          for (int r = 0; r < BM; ++r) {
            const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + size_t(r) * 256u + k0);
            const uint4 av0 = ap4[0], av1 = ap4[1];
            acc_v[r] += metal::dot(w0, float4(as_type<vec<bfloat, 4>>(av0.xy))) +
                        metal::dot(w1, float4(as_type<vec<bfloat, 4>>(av0.zw))) +
                        metal::dot(w2, float4(as_type<vec<bfloat, 4>>(av1.xy))) +
                        metal::dot(w3, float4(as_type<vec<bfloat, 4>>(av1.zw)));
          }
        }
        {
          const char4 c0 = as_type<char4>(wv_cur1.x), c1 = as_type<char4>(wv_cur1.y);
          const char4 c2 = as_type<char4>(wv_cur1.z), c3 = as_type<char4>(wv_cur1.w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
          const uint k0 = 128u + part * 16u;
#pragma clang loop unroll(full)
          for (int r = 0; r < BM; ++r) {
            const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + size_t(r) * 256u + k0);
            const uint4 av0 = ap4[0], av1 = ap4[1];
            acc_v[r] += metal::dot(w0, float4(as_type<vec<bfloat, 4>>(av0.xy))) +
                        metal::dot(w1, float4(as_type<vec<bfloat, 4>>(av0.zw))) +
                        metal::dot(w2, float4(as_type<vec<bfloat, 4>>(av1.xy))) +
                        metal::dot(w3, float4(as_type<vec<bfloat, 4>>(av1.zw)));
          }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < BM; ++r) {
          float a = acc_v[r];
          a += simd_shuffle_xor(a, ushort(1));
          a += simd_shuffle_xor(a, ushort(2));
          a += simd_shuffle_xor(a, ushort(4));
          float mv = 0.0f;
          if (part == 0u) {
            const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
            const float xn = float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j_cur)]);
            mv = sig * xn;
          }
          mv += simd_shuffle_xor(mv, ushort(8));
          mv += simd_shuffle_xor(mv, ushort(16));
          if (lane == 0u) {
            const bfloat mv_bf = bfloat(mv * 0.25f);
            mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j_cur)] = mv_bf;
#if HC_WITH_ROUTER_PARTS != 0
            mix_tg[r * MAX_J_TG + int(j_cur - j_lo)] = mv_bf;
#endif
          }
        }
        wv_cur0 = wv_nxt0;
        wv_cur1 = wv_nxt1;
      }
#if HC_WITH_ROUTER_PARTS != 0
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        const uint j_cnt = j_hi - j_lo;
        for (int r = int(sgid); r < BM; r += NSG) {
          float sg_acc = 0.0f;
          for (uint jl = lane; jl < j_cnt; jl += 32u) {
            const float xv = float(mix_tg[r * MAX_J_TG + int(jl)]);
            const float wv = float(w_sg[size_t(j_lo + jl)]);
            sg_acc = metal::fma(xv, wv, sg_acc);
          }
          const float sg_tot = simd_sum(sg_acc);
          if (lane == 0u) {
            sg_part[size_t(m_base + r) * size_t(L2_NTG) + tg_x] = sg_tot;
          }
        }

        for (int m_sub = 0; m_sub < BM; m_sub += 4) {
          const int m_cnt = metal::min(4, BM - m_sub);
          if constexpr ((E % 8) == 0) {
            float r_acc[4][8];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
#pragma clang loop unroll(full)
              for (int k = 0; k < 8; ++k) r_acc[r][k] = 0.0f;
            }
            const uint e_blks = uint(E / 8);
            for (uint jl = sgid; jl < j_cnt; jl += uint(NSG)) {
              float xv[4];
#pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                xv[r] = (r < m_cnt) ? float(mix_tg[(m_sub + r) * MAX_J_TG + int(jl)]) : 0.0f;
              }
              if (lane < e_blks) {
                const uint4 wv = *(const device uint4*)(w_r + size_t(j_lo + jl) * size_t(E) + size_t(lane) * 8u);
                const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
                const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
#pragma clang loop unroll(full)
                  for (int k = 0; k < 4; ++k) {
                    r_acc[r][k] = metal::fma(xv[r], float(w0[k]), r_acc[r][k]);
                    r_acc[r][4 + k] = metal::fma(xv[r], float(w1[k]), r_acc[r][4 + k]);
                  }
                }
              }
            }
            for (int r = 0; r < m_cnt; ++r) {
              if (r > 0 || m_sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
              if (lane < e_blks) {
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                  smem_rp.red_r[int(sgid) * E + int(lane) * 8 + k] = r_acc[r][k];
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              for (int e = int(tid_up); e < E; e += NSG * 32) {
                float tot = 0.0f;
#pragma clang loop unroll(full)
                for (int g = 0; g < NSG; ++g) tot += smem_rp.red_r[g * E + e];
                r_part[(size_t(m_base + m_sub + r) * size_t(L2_NTG) + tg_x) * size_t(E) + size_t(e)] = tot;
              }
            }
          } else {
            for (int r = 0; r < m_cnt; ++r) {
              for (int e = int(tid_up); e < E; e += NSG * 32) {
                float tot = 0.0f;
                for (uint jl = 0; jl < j_cnt; ++jl) {
                  const float xv = float(mix_tg[(m_sub + r) * MAX_J_TG + int(jl)]);
                  tot = metal::fma(xv, float(w_r[size_t(j_lo + jl) * size_t(E) + size_t(e)]), tot);
                }
                r_part[(size_t(m_base + m_sub + r) * size_t(L2_NTG) + tg_x) * size_t(E) + size_t(e)] = tot;
              }
            }
          }
        }
      }
#endif
      return;
    } else if constexpr (COL_SG == 1) {
      const uint part = lane & 7u;
      const uint h = lane >> 3;
      const uint j = threadgroup_position_in_grid.x * uint(NSG) + sgid;
      const size_t wrow = (UP_JHS != 0) ? (size_t(j) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j));
      const device uint4* wq4 = (const device uint4*)(up_q + wrow * 256u);
      uint4 wv[2];
      wv[0] = wq4[0 * 8 + part];
      wv[1] = wq4[1 * 8 + part];
      const float up_sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
      float xnv[BM];
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        xnv[r] = (part == 0u) ? float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j)]) : 0.0f;
      }

      for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
        const int m_row = m_base + m_i;
        float act[8];
#if HC_SUM_PARTIALS != 0
        float4 dp0 = float4(0.0f);
        float4 dp1 = float4(0.0f);
        const int n_parts = down_part_shape[1];
        for (int s_i = 0; s_i < n_parts; ++s_i) {
          const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
          dp0 += *(const device float4*)(down_part + dp_off);
          dp1 += *(const device float4*)(down_part + dp_off + 4u);
        }
        const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
        const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
        const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
        const uint4 du = *(const device uint4*)(down_out + down_off);
        const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
        const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
        const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
        for (int r = 0; r < 4; ++r) {
          const float a0 = float(d0_v[r]);
          const float a1 = float(d1_v[r]);
          const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
          const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
          act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
          act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
        }
        TNX_FWHT256(act, 0, lane);
        const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
        const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
        *(threadgroup uint4*)(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
      }
#if HC_WITH_INJ_REDUCE != 0
      if (threadgroup_position_in_grid.x == 0u) {
        TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, 4, NSG, sgid, lane);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float acc_v[BM];
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        acc_v[r] = 0.0f;
      }
      for (int i = 0; i < 2; ++i) {
        const uint k0 = uint(i) * 128u + part * 16u;
        const char4 c0 = as_type<char4>(wv[i].x);
        const char4 c1 = as_type<char4>(wv[i].y);
        const char4 c2 = as_type<char4>(wv[i].z);
        const char4 c3 = as_type<char4>(wv[i].w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
        for (int r = 0; r < BM; ++r) {
          const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + size_t(r) * 256u + k0);
          const uint4 av0 = ap4[0];
          const uint4 av1 = ap4[1];
          const float4 a0 = float4(as_type<vec<bfloat, 4>>(av0.xy));
          const float4 a1 = float4(as_type<vec<bfloat, 4>>(av0.zw));
          const float4 a2 = float4(as_type<vec<bfloat, 4>>(av1.xy));
          const float4 a3 = float4(as_type<vec<bfloat, 4>>(av1.zw));
          acc_v[r] += metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
        }
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        float a = acc_v[r];
        a += simd_shuffle_xor(a, ushort(1));
        a += simd_shuffle_xor(a, ushort(2));
        a += simd_shuffle_xor(a, ushort(4));
        float mv = 0.0f;
        if (part == 0u) {
          const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
          mv = sig * xnv[r];
        }
        mv += simd_shuffle_xor(mv, ushort(8));
        mv += simd_shuffle_xor(mv, ushort(16));
        if (lane == 0u) {
          mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mv * 0.25f);
        }
      }
      return;
    } else {
      const uint part = lane & 3u;
      const uint h = (lane >> 2) & 3u;
      const uint cl = lane >> 4;
      const uint j = threadgroup_position_in_grid.x * uint(NSG * 2) + sgid * 2u + cl;
      const size_t wrow = (UP_JHS != 0) ? (size_t(j) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j));
      const device uint4* wq4 = (const device uint4*)(up_q + wrow * 256u);
      uint4 wv_cur = wq4[part];
      const float up_sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
      float xnv[BM];
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        xnv[r] = (part == 0u) ? float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j)]) : 0.0f;
      }

      for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
        const int m_row = m_base + m_i;
        float act[8];
#if HC_SUM_PARTIALS != 0
        float4 dp0 = float4(0.0f);
        float4 dp1 = float4(0.0f);
        const int n_parts = down_part_shape[1];
        for (int s_i = 0; s_i < n_parts; ++s_i) {
          const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
          dp0 += *(const device float4*)(down_part + dp_off);
          dp1 += *(const device float4*)(down_part + dp_off + 4u);
        }
        const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
        const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
        const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
        const uint4 du = *(const device uint4*)(down_out + down_off);
        const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
        const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
        const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
        for (int r = 0; r < 4; ++r) {
          const float a0 = float(d0_v[r]);
          const float a1 = float(d1_v[r]);
          const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
          const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
          act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
          act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
        }
        TNX_FWHT256(act, 0, lane);
        const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
        const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
        *(threadgroup uint4*)(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
      }
#if HC_WITH_INJ_REDUCE != 0
      if (threadgroup_position_in_grid.x == 0u) {
        TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, 4, NSG, sgid, lane);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float acc_v[BM];
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        acc_v[r] = 0.0f;
      }
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const uint4 wv_nxt = (i + 1 < 4) ? wq4[(i + 1) * 4 + part] : uint4(0);
        const uint k0 = uint(i) * 64u + part * 16u;
        const char4 c0 = as_type<char4>(wv_cur.x);
        const char4 c1 = as_type<char4>(wv_cur.y);
        const char4 c2 = as_type<char4>(wv_cur.z);
        const char4 c3 = as_type<char4>(wv_cur.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
        for (int r = 0; r < BM; ++r) {
          const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + size_t(r) * 256u + k0);
          const uint4 av0 = ap4[0];
          const uint4 av1 = ap4[1];
          const float4 a0 = float4(as_type<vec<bfloat, 4>>(av0.xy));
          const float4 a1 = float4(as_type<vec<bfloat, 4>>(av0.zw));
          const float4 a2 = float4(as_type<vec<bfloat, 4>>(av1.xy));
          const float4 a3 = float4(as_type<vec<bfloat, 4>>(av1.zw));
          acc_v[r] += metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
        }
        wv_cur = wv_nxt;
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        float a = acc_v[r];
        a += simd_shuffle_xor(a, ushort(1));
        a += simd_shuffle_xor(a, ushort(2));
        float mv = 0.0f;
        if (part == 0u) {
          const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
          mv = sig * xnv[r];
        }
        mv += simd_shuffle_xor(mv, ushort(4));
        mv += simd_shuffle_xor(mv, ushort(8));
        if ((lane & 15u) == 0u) {
          mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mv * 0.25f);
        }
      }
      return;
    }
  }

  const uint part = lane & 3u;
  const uint h = (lane >> 2) & 3u;
  const uint cl = lane >> 4;
  const uint j = threadgroup_position_in_grid.x * uint(NSG * 2) + sgid * 2u + cl;
  const size_t wrow = (UP_JHS != 0) ? (size_t(j) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j));

  // Issue all 4 uint4 weight loads + up_s + n4 before reducing act_tg (hides DRAM latency).
  const device uint4* wq4 = (const device uint4*)(up_q + wrow * 256u);
  uint4 wv[4];
  wv[0] = wq4[0 * 4 + part];
  wv[1] = wq4[1 * 4 + part];
  wv[2] = wq4[2 * 4 + part];
  wv[3] = wq4[3 * 4 + part];
  const float up_sc = float(up_s[wrow]);
  float xnv[BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    xnv[r] = float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j)]);
  }

  if (int(sgid) < BM) {
    const int m_row = m_base + int(sgid);
    float act[8];
#if HC_SUM_PARTIALS != 0
    float4 dp0 = float4(0.0f);
    float4 dp1 = float4(0.0f);
    const int n_parts = down_part_shape[1];
    for (int s_i = 0; s_i < n_parts; ++s_i) {
      const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
      dp0 += *(const device float4*)(down_part + dp_off);
      dp1 += *(const device float4*)(down_part + dp_off + 4u);
    }
    const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
    const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
    const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> d0_v = *(const device vec<bfloat, 4>*)(down_out + down_off);
    const vec<bfloat, 4> d1_v = *(const device vec<bfloat, 4>*)(down_out + down_off + 4u);
#endif
    const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
    for (int r = 0; r < 4; ++r) {
      const float a0 = float(d0_v[r]);
      const float a1 = float(d1_v[r]);
      const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
      const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
      act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
      act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
    }
    TNX_FWHT256(act, 0, lane);
    threadgroup vec<bfloat, 4>* dst_act = (threadgroup vec<bfloat, 4>*)(act_tg + size_t(sgid) * 256u + size_t(lane) * 8u);
    dst_act[0] = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
    dst_act[1] = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
  }
#if HC_WITH_INJ_REDUCE != 0
  if (threadgroup_position_in_grid.x == 0u) {
    TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, 4, NSG, sgid, lane);
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc_v[BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    acc_v[r] = 0.0f;
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const uint k0 = uint(i) * 64u + part * 16u;
    const char4 c0 = as_type<char4>(wv[i].x);
    const char4 c1 = as_type<char4>(wv[i].y);
    const char4 c2 = as_type<char4>(wv[i].z);
    const char4 c3 = as_type<char4>(wv[i].w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
    for (int r = 0; r < BM; ++r) {
      const threadgroup vec<bfloat, 4>* ap = (const threadgroup vec<bfloat, 4>*)(act_tg + size_t(r) * 256u + k0);
      const float4 a0 = float4(ap[0]);
      const float4 a1 = float4(ap[1]);
      const float4 a2 = float4(ap[2]);
      const float4 a3 = float4(ap[3]);
      acc_v[r] += metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
    }
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    float a = acc_v[r];
    a += simd_shuffle_xor(a, ushort(1));
    a += simd_shuffle_xor(a, ushort(2));
    const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
    float mv = sig * xnv[r];
    mv += simd_shuffle_xor(mv, ushort(4));
    mv += simd_shuffle_xor(mv, ushort(8));
    if ((lane & 15u) == 0u) {
      mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mv * 0.25f);
    }
  }
  return;
}

if (int(sgid) < BM) {
  const int m_row = m_base + int(sgid);
  float act[8];
#if HC_SUM_PARTIALS != 0
  float4 dp0 = float4(0.0f);
  float4 dp1 = float4(0.0f);
  const int n_parts = down_part_shape[1];
  for (int s_i = 0; s_i < n_parts; ++s_i) {
    const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
    dp0 += *(const device float4*)(down_part + dp_off);
    dp1 += *(const device float4*)(down_part + dp_off + 4u);
  }
  const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
  const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
  const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
  const vec<bfloat, 4> d0_v = *(const device vec<bfloat, 4>*)(down_out + down_off);
  const vec<bfloat, 4> d1_v = *(const device vec<bfloat, 4>*)(down_out + down_off + 4u);
#endif
  for (int r = 0; r < 4; ++r) {
    const float a0 = float(d0_v[r]);
    const float a1 = float(d1_v[r]);
    const float sw0 = a0 / (1.0f + metal::exp(-a0));
    const float sw1 = a1 / (1.0f + metal::exp(-a1));
    float s0, s1;
    TNX_SPLITMIX_SIGN(size_t(lane) * 8u + size_t(r), s0);
    TNX_SPLITMIX_SIGN(size_t(lane) * 8u + 4u + size_t(r), s1);
    act[r] = sw0 * s0;
    act[4 + r] = sw1 * s1;
  }
  TNX_FWHT256(act, 0, lane);
  threadgroup vec<bfloat, 4>* dst_act = (threadgroup vec<bfloat, 4>*)(act_tg + size_t(sgid) * 256u + size_t(lane) * 8u);
  dst_act[0] = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
  dst_act[1] = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const int col = int(threadgroup_position_in_grid.x) * 8 + int(sgid) * 2 + int(half_sg);
float acc_lane[BM];
#pragma clang loop unroll(full)
for (int m_i = 0; m_i < BM; ++m_i) acc_lane[m_i] = 0.0f;

uint4 wq_cur = *(const device uint4*)(up_q + size_t(col) * 256u + size_t(sub) * 16u);
for (int s = 0; s < HC; ++s) {
  uint4 wq_nxt = uint4(0);
  if (s + 1 < HC) {
    wq_nxt = *(const device uint4*)(up_q + (size_t(s + 1) * size_t(HIDDEN) + size_t(col)) * 256u + size_t(sub) * 16u);
  }
  const char4 c0 = as_type<char4>(wq_cur.x);
  const char4 c1 = as_type<char4>(wq_cur.y);
  const char4 c2 = as_type<char4>(wq_cur.z);
  const char4 c3 = as_type<char4>(wq_cur.w);
  const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
  const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
  const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
  const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
  const size_t up_row = size_t(s) * size_t(HIDDEN) + size_t(col);
  const float up_s_val = (sub == 0u) ? float(up_s[up_row]) : 0.0f;
#pragma clang loop unroll(full)
  for (int m_i = 0; m_i < BM; ++m_i) {
    const threadgroup vec<bfloat, 4>* ap = (const threadgroup vec<bfloat, 4>*)(act_tg + size_t(m_i) * 256u + size_t(sub) * 16u);
    float d =
        metal::dot(w0, float4(ap[0])) + metal::dot(w1, float4(ap[1])) +
        metal::dot(w2, float4(ap[2])) + metal::dot(w3, float4(ap[3]));
    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(2));
    d += simd_shuffle_xor(d, ushort(4));
    d += simd_shuffle_xor(d, ushort(8));
    if (sub == 0u) {
      const int m_row = m_base + m_i;
      const float u_dot = d * up_s_val;
      const float sig = 1.0f / (1.0f + metal::exp(-u_dot));
      const float n_elem = float(n4[(size_t(m_row) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(col)]);
      acc_lane[m_i] = metal::fma(sig, n_elem, acc_lane[m_i]);
    }
  }
  wq_cur = wq_nxt;
}

if (sub == 0u) {
  const float inv_hc = 1.0f / float(HC);
#pragma clang loop unroll(full)
  for (int m_i = 0; m_i < BM; ++m_i) {
    mixed[size_t(m_base + m_i) * size_t(HIDDEN) + size_t(col)] = bfloat(acc_lane[m_i] * inv_hc);
  }
}
#endif

#if HC_WITH_INJ_REDUCE != 0 && HC_WITH_ROT_OUT != 2
if (threadgroup_position_in_grid.x == 0u) {
#if HC_WITH_ROT_OUT == 1
  constexpr int INJ_NSG = 8;
#else
  constexpr int INJ_NSG = NSG;
#endif
  TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, HC, INJ_NSG, sgid, lane);
}
#endif

#elif HC_MODE == 4

#ifndef DROP_N4
#define DROP_N4 0
#endif

// Prefill fused: optional deferred hcWrite (prev_out hoisted once across streams)
// + per-stream RMSNorm * norm_w -> n4 [1, M, HC, HIDDEN] bf16 (or inv_rms [M, HC] f32 when DROP_N4 != 0)
// + splitmix64 sign + H=256 FWHT + per-256-block INT8 quant -> (xq [M, HC*HIDDEN] int8, xs [NB_TOT, M] f32)
// + fused inj = 2 * sigmoid(n4 @ inj_w) -> [1, M, HC, 1] bf16.
// Grid: (NT, ceil(M / BM_R), 1), TG: (NT, 1, 1) (loops s_idx=0..HC-1).
// h_in is passed as 2D [M, HC*HIDDEN] so h_in_shape[0] == M.
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 16384, "HIDDEN must be a multiple of 256 up to 16384");
static_assert(HC >= 1 && HC <= 16, "HC");
static_assert(BM_R == 1 || BM_R == 2 || BM_R == 4, "BM_R must be 1, 2, or 4");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");
constexpr int NT = 32 * NSG;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;
constexpr float FLOOR_S = 1e-20f;
constexpr bool USE_NQ_V3 = (NQ_V3 != 0) && (BM_R == 1) && (HC <= 4) && (MAX_C == 1);
constexpr int MT_STEPS = (NQ_MT > 1 && (HC * NB_STREAM) <= 64 && (BM_R * NQ_MT) <= 32) ? NQ_MT : 1;
constexpr bool BATCH_INJ = USE_NQ_V3 ? (MT_STEPS > 1) : ((MT_STEPS > 1) && (HC <= 4) && ((BM_R * MT_STEPS * NSG * HC) <= 512));
constexpr bool PINGPONG_RED = USE_NQ_V3 || (BATCH_INJ && HC == 1);
constexpr int SMEM_RED_FLOATS = PINGPONG_RED ? (2 * HC * BM_R * NSG) : (HC * BM_R * NSG);
constexpr int SMEM_INJ_FLOATS = BATCH_INJ ? (BM_R * MT_STEPS * NSG * HC) : (BM_R * NSG * HC);
constexpr int SMEM_XS_FLOATS = (MT_STEPS > 1) ? (HC * NB_STREAM * BM_R * MT_STEPS) : 1;
static_assert((SMEM_RED_FLOATS + SMEM_INJ_FLOATS + SMEM_XS_FLOATS) * 4 <= 16384, "TG shared memory exceeds 16 KB");

const int tg_m_base = int(threadgroup_position_in_grid.y) * (BM_R * MT_STEPS);
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int m_tot = h_in_shape[0];
if (tg_m_base >= m_tot) return;

const float eps = as_type<float>(uint(EPS_BITS));
const float inv_hidden = 1.0f / float(HIDDEN);

threadgroup float smem_red[SMEM_RED_FLOATS];
threadgroup float smem_inj[SMEM_INJ_FLOATS];
threadgroup float smem_xs[SMEM_XS_FLOATS];

if constexpr (USE_NQ_V3) {
  const bool active = (int(sgid) < NB_STREAM);
  const size_t k_local = size_t(sgid) * 256u + size_t(lane) * 8u;
  uint4 buf_s[HC];
  uint4 nw_buf[HC];
  uint smask4 = 0u;
  if (active) {
#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
      smask4 |= (tnx_sign_mask8(nw_off + k_local) & 0xFFu) << (uint(s_idx) * 8u);
      nw_buf[s_idx] = *(const device uint4*)(norm_w + nw_off + k_local);
    }
  }
#if HC_WITH_WRITE != 0
  uint4 pu_cur = uint4(0);
  uint2 pinj_u = uint2(0);
  float pinj_f[(HC == 4) ? 1 : HC];
  if (active) {
    pu_cur = *(const device uint4*)(prev_out + size_t(tg_m_base) * size_t(HIDDEN) + k_local);
  }
  if constexpr (HC == 4) {
    pinj_u = *(const device uint2*)(prev_inj + size_t(tg_m_base) * 4u);
  } else {
#pragma clang loop unroll(full)
    for (int s_i = 0; s_i < HC; ++s_i) {
      pinj_f[s_i] = float(prev_inj[size_t(tg_m_base) * size_t(HC) + size_t(s_i)]);
    }
  }
#endif
  if (active) {
#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      const size_t stream_off = (size_t(tg_m_base) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
      buf_s[s_idx] = *(const device uint4*)(h_in + stream_off + k_local);
    }
  }

  for (int mt = 0; mt < MT_STEPS; ++mt) {
    const int m_idx = tg_m_base + mt;
    if (m_idx >= m_tot) break;
    const bool has_nxt = (mt + 1 < MT_STEPS) && (m_idx + 1 < m_tot);
    threadgroup float* red_slot = smem_red + (mt & 1) * HC * NSG;

    float sum_sq[HC];
#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      float ssq = 0.0f;
      if (active) {
        const uint4 hu = buf_s[s_idx];
        const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
        const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
        const float inj_s = (HC == 4) ? float(as_type<vec<bfloat, 4>>(pinj_u)[s_idx]) : pinj_f[s_idx];
        const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu_cur.xy);
        const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu_cur.zw);
        const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(float4(p0), float4(inj_s), float4(h0)));
        const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(float4(p1), float4(inj_s), float4(h1)));
        const float4 f0 = float4(w0);
        const float4 f1 = float4(w1);
        ssq = metal::dot(f0, f0) + metal::dot(f1, f1);
        const uint4 wu = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        *(device uint4*)(h_next + stream_off + k_local) = wu;
        buf_s[s_idx] = wu;
#else
        const float4 f0 = float4(h0);
        const float4 f1 = float4(h1);
        ssq = metal::dot(f0, f0) + metal::dot(f1, f1);
#endif
      }
      sum_sq[s_idx] = ssq;
    }

#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      const float ss = simd_sum(sum_sq[s_idx]);
      if (lane == 0u) red_slot[s_idx * NSG + int(sgid)] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      float total_sq = 0.0f;
#pragma clang loop unroll(full)
      for (int i = 0; i < NSG; ++i) total_sq += red_slot[s_idx * NSG + i];
      sum_sq[s_idx] = metal::rsqrt(total_sq * inv_hidden + eps);
    }
#if DROP_N4 != 0
    if constexpr (HC == 4) {
      if (tid == 0u) {
        *(device float4*)(inv_rms + size_t(m_idx) * 4u) = float4(sum_sq[0], sum_sq[1], sum_sq[2], sum_sq[3]);
      }
    } else {
      if (tid < uint(HC)) {
        inv_rms[size_t(m_idx) * size_t(HC) + tid] = sum_sq[tid];
      }
    }
#endif

    float inj_acc[HC];
#pragma clang loop unroll(full)
    for (int o = 0; o < HC; ++o) inj_acc[o] = 0.0f;

#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      if (active) {
        const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        const float ir = sum_sq[s_idx];
        vec<bfloat, 4> out0, out1;
        {
          const uint4 xu = buf_s[s_idx];
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
          const uint4 nwu = nw_buf[s_idx];
          const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
          const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
#pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            out0[r] = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
            out1[r] = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
          }
        }
#if DROP_N4 == 0
        *(device uint4*)(n4 + stream_off + k_local) = uint4(as_type<uint2>(out0), as_type<uint2>(out1));
#endif
        if (has_nxt) {
          buf_s[s_idx] = *(const device uint4*)(h_in + (size_t(m_idx + 1) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN) + k_local);
#if HC_WITH_WRITE != 0
          if (s_idx + 1 == HC) {
            pu_cur = *(const device uint4*)(prev_out + size_t(m_idx + 1) * size_t(HIDDEN) + k_local);
            if constexpr (HC == 4) {
              pinj_u = *(const device uint2*)(prev_inj + size_t(m_idx + 1) * 4u);
            } else {
#pragma clang loop unroll(full)
              for (int s_i = 0; s_i < HC; ++s_i) {
                pinj_f[s_i] = float(prev_inj[size_t(m_idx + 1) * size_t(HC) + size_t(s_i)]);
              }
            }
          }
#endif
        }
        const uint smask = (smask4 >> (uint(s_idx) * 8u)) & 0xFFu;
        float rot_v[8];
        {
          const float4 f0v = float4(float(out0[0]), float(out0[1]), float(out0[2]), float(out0[3]));
          const float4 f1v = float4(float(out1[0]), float(out1[1]), float(out1[2]), float(out1[3]));
          if (WITH_INJ != 0) {
            if constexpr (HC == 4) {
              const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
              float4 ia = float4(inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3]);
              {
                const uint4 iw0 = iw_ptr[0];
                ia = metal::fma(float4(f0v[0]), float4(as_type<vec<bfloat, 4>>(iw0.xy)), ia);
                ia = metal::fma(float4(f0v[1]), float4(as_type<vec<bfloat, 4>>(iw0.zw)), ia);
              }
              {
                const uint4 iw1 = iw_ptr[1];
                ia = metal::fma(float4(f0v[2]), float4(as_type<vec<bfloat, 4>>(iw1.xy)), ia);
                ia = metal::fma(float4(f0v[3]), float4(as_type<vec<bfloat, 4>>(iw1.zw)), ia);
              }
              {
                const uint4 iw2 = iw_ptr[2];
                ia = metal::fma(float4(f1v[0]), float4(as_type<vec<bfloat, 4>>(iw2.xy)), ia);
                ia = metal::fma(float4(f1v[1]), float4(as_type<vec<bfloat, 4>>(iw2.zw)), ia);
              }
              {
                const uint4 iw3 = iw_ptr[3];
                ia = metal::fma(float4(f1v[2]), float4(as_type<vec<bfloat, 4>>(iw3.xy)), ia);
                ia = metal::fma(float4(f1v[3]), float4(as_type<vec<bfloat, 4>>(iw3.zw)), ia);
              }
              inj_acc[0] = ia[0];
              inj_acc[1] = ia[1];
              inj_acc[2] = ia[2];
              inj_acc[3] = ia[3];
            } else {
#pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
                const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
                for (int o = 0; o < HC; ++o) {
                  inj_acc[o] = metal::fma(f0v[r], float(inj_w[w0_row + size_t(o)]), inj_acc[o]);
                  inj_acc[o] = metal::fma(f1v[r], float(inj_w[w1_row + size_t(o)]), inj_acc[o]);
                }
              }
            }
          }
#pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            rot_v[r] = (((smask >> r) & 1u) != 0u) ? -f0v[r] : f0v[r];
            rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -f1v[r] : f1v[r];
          }
        }
        TNX_FWHT256(rot_v, 0, lane);
        float t = 0.0f;
#pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(rot_v[r]));
        const float a = simd_max(t);
        const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);
        const float inv = precise::divide(1.0f, sv);
        char4 q0, q1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          q0[r] = char(clamp(rint(rot_v[r] * inv), -127.0f, 127.0f));
          q1[r] = char(clamp(rint(rot_v[4 + r] * inv), -127.0f, 127.0f));
        }
        *(device uint2*)(xq + stream_off + k_local) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) {
          const int g = s_idx * NB_STREAM + int(sgid);
          if constexpr (MT_STEPS > 1) {
            smem_xs[g * MT_STEPS + mt] = sv;
          } else {
            xs[size_t(g) * size_t(m_tot) + size_t(m_idx)] = sv;
          }
        }
      }
    }

    if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
      for (int o = 0; o < HC; ++o) {
        const float ss = simd_sum(active ? inj_acc[o] : 0.0f);
        if constexpr (MT_STEPS > 1) {
          if (lane == 0u) smem_inj[(mt * NSG + int(sgid)) * HC + o] = ss;
        } else {
          if (lane == 0u) smem_inj[int(sgid) * HC + o] = ss;
        }
      }
      if constexpr (MT_STEPS == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(HC)) {
          const int o = int(tid);
          float tot = 0.0f;
#pragma clang loop unroll(full)
          for (int g = 0; g < NSG; ++g) tot += smem_inj[g * HC + o];
          const float raw_bf = float(bfloat(tot));
          const float val = 2.0f / (1.0f + metal::fast::exp(-raw_bf));
          inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(val);
        }
      }
    } else if constexpr (MT_STEPS == 1) {
      if (tid < uint(HC)) {
        inj[size_t(m_idx) * size_t(HC) + tid] = bfloat(0.0f);
      }
    }
  }
  if constexpr (MT_STEPS > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tile_live = min(MT_STEPS, m_tot - tg_m_base);
    if (WITH_INJ != 0) {
      for (int idx = int(tid); idx < tile_live * HC; idx += NT) {
        const int mt_i = idx / HC;
        const int o = idx % HC;
        float tot = 0.0f;
#pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) tot += smem_inj[(mt_i * NSG + g) * HC + o];
        const float raw_bf = float(bfloat(tot));
        const float val = 2.0f / (1.0f + metal::fast::exp(-raw_bf));
        inj[size_t(tg_m_base + mt_i) * size_t(HC) + size_t(o)] = bfloat(val);
      }
    } else {
      for (int idx = int(tid); idx < tile_live * HC; idx += NT) {
        const int mt_i = idx / HC;
        const int o = idx % HC;
        inj[size_t(tg_m_base + mt_i) * size_t(HC) + size_t(o)] = bfloat(0.0f);
      }
    }
    const int n_g = HC * NB_STREAM;
    if (tile_live == MT_STEPS && (m_tot & 3) == 0 && (tg_m_base & 3) == 0 && (MT_STEPS & 3) == 0) {
      const int q_cnt = MT_STEPS / 4;
      const int tot_q = n_g * q_cnt;
      for (int idx = int(tid); idx < tot_q; idx += NT) {
        const int g = idx / q_cnt;
        const int q = idx % q_cnt;
        const int xs_off = g * MT_STEPS + q * 4;
        const size_t dst = size_t(g) * size_t(m_tot) + size_t(tg_m_base) + size_t(q * 4);
        *(device float4*)(xs + dst) = float4(
            smem_xs[xs_off + 0],
            smem_xs[xs_off + 1],
            smem_xs[xs_off + 2],
            smem_xs[xs_off + 3]);
      }
    } else {
      for (int g = int(sgid); g < n_g; g += NSG) {
        if (int(lane) < tile_live) {
          xs[size_t(g) * size_t(m_tot) + size_t(tg_m_base) + size_t(lane)] = smem_xs[g * MT_STEPS + int(lane)];
        }
      }
    }
  }
} else {
constexpr bool CACHE_PU = (NQ_V2 == 0) || (BM_R <= 2);
constexpr bool HOIST_IW = (NQ_HIW != 0) && (HC == 4) && (BM_R >= 2) && ((NQ_V2 == 0) || (MAX_C == 1));
#if HC_WITH_WRITE != 0
constexpr int PU_LEN = CACHE_PU ? BM_R : 1;
constexpr int PU_C = CACHE_PU ? MAX_C : 1;
uint4 pu_arr[PU_LEN][PU_C];
uint2 prev_inj_u[BM_R];
float prev_inj_reg[BM_R][(HC == 4) ? 1 : HC];
{
  const int m0_live = min(BM_R, m_tot - tg_m_base);
#pragma clang loop unroll(full)
  for (int r_m = 0; r_m < BM_R; ++r_m) {
    if (r_m < m0_live) {
      const int m_idx = tg_m_base + r_m;
      if constexpr (CACHE_PU) {
        const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
#pragma clang loop unroll(full)
        for (int c = 0; c < MAX_C; ++c) {
          const int b = c * NSG + int(sgid);
          if (b < NB_STREAM) {
            const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
            pu_arr[r_m][c] = *(const device uint4*)(prev_out + out_off + k_local);
          }
        }
      }
      if constexpr (HC == 4) {
        prev_inj_u[r_m] = *(const device uint2*)(prev_inj + size_t(m_idx) * 4u);
      } else {
#pragma clang loop unroll(full)
        for (int s_i = 0; s_i < HC; ++s_i) {
          prev_inj_reg[r_m][s_i] = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_i)]);
        }
      }
    }
  }
}
#endif

// Prefetch stream 0 of h_in into packed uint4 buffer (overlaps prev_out load when HC_WITH_WRITE != 0).
uint4 buf[BM_R][MAX_C];
{
  const int m0_live = min(BM_R, m_tot - tg_m_base);
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB_STREAM) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
      for (int r_m = 0; r_m < BM_R; ++r_m) {
        if (r_m < m0_live) {
          const int m_idx = tg_m_base + r_m;
          const size_t stream_off = (size_t(m_idx) * size_t(HC)) * size_t(HIDDEN);
          buf[r_m][c] = *(const device uint4*)(h_in + stream_off + k_local);
        }
      }
    }
  }
}

for (int mt = 0; mt < MT_STEPS; ++mt) {
  if constexpr (!BATCH_INJ) {
    if (mt > 0 && (NQ_V2 == 0 || WITH_INJ == 0)) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int m_base = tg_m_base + mt * BM_R;
  const int m_live = min(BM_R, m_tot - m_base);
  if (m_live <= 0) break;
  const int m_nxt_base = m_base + BM_R;
  const int m_nxt_live = (mt + 1 < MT_STEPS) ? min(BM_R, m_tot - m_nxt_base) : 0;

float inj_acc[BM_R][HC];
#pragma clang loop unroll(full)
for (int r_m = 0; r_m < BM_R; ++r_m) {
#pragma clang loop unroll(full)
  for (int o = 0; o < HC; ++o) inj_acc[r_m][o] = 0.0f;
}

#if HC_WITH_WRITE != 0
if constexpr (!CACHE_PU) {
#pragma clang loop unroll(full)
  for (int r_m = 0; r_m < BM_R; ++r_m) {
    if (r_m < m_live) {
      const int m_idx = m_base + r_m;
      if constexpr (HC == 4) {
        prev_inj_u[r_m] = *(const device uint2*)(prev_inj + size_t(m_idx) * 4u);
      } else {
#pragma clang loop unroll(full)
        for (int s_i = 0; s_i < HC; ++s_i) {
          prev_inj_reg[r_m][s_i] = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_i)]);
        }
      }
    }
  }
}
#endif

for (int s_idx = 0; s_idx < HC; ++s_idx) {
  const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
  threadgroup float* red = smem_red + (PINGPONG_RED ? ((mt & 1) * HC + s_idx) : s_idx) * BM_R * NSG;

  float sum_sq[BM_R];
#pragma clang loop unroll(full)
  for (int r_m = 0; r_m < BM_R; ++r_m) sum_sq[r_m] = 0.0f;

#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB_STREAM) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
      for (int r_m = 0; r_m < BM_R; ++r_m) {
        if (r_m < m_live) {
          const int m_idx = m_base + r_m;
          const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
          const uint4 hu = buf[r_m][c];
          const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
          const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
          const float inj_s = (HC == 4)
              ? float(as_type<vec<bfloat, 4>>(prev_inj_u[r_m])[s_idx])
              : prev_inj_reg[r_m][s_idx];
          uint4 pu;
          if constexpr (CACHE_PU) {
            pu = pu_arr[r_m][c];
          } else {
            pu = *(const device uint4*)(prev_out + size_t(m_idx) * size_t(HIDDEN) + k_local);
          }
          const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
          const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
          const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(float4(p0), float4(inj_s), float4(h0)));
          const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(float4(p1), float4(inj_s), float4(h1)));
          const float4 f0 = float4(w0);
          const float4 f1 = float4(w1);
          sum_sq[r_m] += metal::dot(f0, f0) + metal::dot(f1, f1);
          const uint4 wu = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
          *(device uint4*)(h_next + stream_off + k_local) = wu;
          buf[r_m][c] = wu;
#else
#pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            const float v0 = float(h0[r]);
            const float v1 = float(h1[r]);
            sum_sq[r_m] = metal::fma(v0, v0, sum_sq[r_m]);
            sum_sq[r_m] = metal::fma(v1, v1, sum_sq[r_m]);
          }
#endif
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (int r_m = 0; r_m < BM_R; ++r_m) {
    const float ss = simd_sum(sum_sq[r_m]);
    if (lane == 0u) red[r_m * NSG + int(sgid)] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float inv_rms_val[BM_R];
#pragma clang loop unroll(full)
  for (int r_m = 0; r_m < BM_R; ++r_m) {
    float total_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < NSG; ++i) total_sq += red[r_m * NSG + i];
    inv_rms_val[r_m] = metal::rsqrt(total_sq * inv_hidden + eps);
  }
#if DROP_N4 != 0
  if (tid < uint(m_live)) {
    inv_rms[size_t(m_base + int(tid)) * size_t(HC) + size_t(s_idx)] = inv_rms_val[tid];
  }
#endif

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);
        const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
        const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
        const uint smask = tnx_sign_mask8(nw_off + k_local);
        constexpr int IW_LEN = HOIST_IW ? 4 : 1;
        vec<bfloat, 4> iwa[IW_LEN];
        vec<bfloat, 4> iwb[IW_LEN];
        if constexpr (HOIST_IW) {
          if (WITH_INJ != 0 && BM_R >= 2) {
            if constexpr (HC == 4) {
              const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
              const uint4 iw00 = iw_ptr[0];
              const uint4 iw01 = iw_ptr[1];
              const uint4 iw10 = iw_ptr[2];
              const uint4 iw11 = iw_ptr[3];
              iwa[0] = as_type<vec<bfloat, 4>>(iw00.xy);
              iwa[1] = as_type<vec<bfloat, 4>>(iw00.zw);
              iwa[2] = as_type<vec<bfloat, 4>>(iw01.xy);
              iwa[3] = as_type<vec<bfloat, 4>>(iw01.zw);
              iwb[0] = as_type<vec<bfloat, 4>>(iw10.xy);
              iwb[1] = as_type<vec<bfloat, 4>>(iw10.zw);
              iwb[2] = as_type<vec<bfloat, 4>>(iw11.xy);
              iwb[3] = as_type<vec<bfloat, 4>>(iw11.zw);
            }
          }
        }
#if HC_WITH_WRITE != 0
        if (s_idx + 1 == HC && m_nxt_live > 0) {
          if constexpr (CACHE_PU) {
#pragma clang loop unroll(full)
            for (int r_m = 0; r_m < BM_R; ++r_m) {
              if (r_m < m_nxt_live) {
                const int nxt_idx = m_nxt_base + r_m;
                pu_arr[r_m][c] = *(const device uint4*)(prev_out + size_t(nxt_idx) * size_t(HIDDEN) + k_local);
                if (c == 0) {
                  if constexpr (HC == 4) {
                    prev_inj_u[r_m] = *(const device uint2*)(prev_inj + size_t(nxt_idx) * 4u);
                  } else {
#pragma clang loop unroll(full)
                    for (int s_i = 0; s_i < HC; ++s_i) {
                      prev_inj_reg[r_m][s_i] = float(prev_inj[size_t(nxt_idx) * size_t(HC) + size_t(s_i)]);
                    }
                  }
                }
              }
            }
          }
        }
#endif

      float sv_arr[BM_R];
#pragma clang loop unroll(full)
      for (int r_m = 0; r_m < BM_R; ++r_m) {
        if (r_m < m_live) {
          const int m_idx = m_base + r_m;
          const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
          const uint4 xu = buf[r_m][c];
          if (s_idx + 1 < HC) {
            const size_t next_stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx + 1)) * size_t(HIDDEN);
            buf[r_m][c] = *(const device uint4*)(h_in + next_stream_off + k_local);
          } else if (r_m < m_nxt_live) {
            const size_t next_row_off = (size_t(m_nxt_base + r_m) * size_t(HC)) * size_t(HIDDEN);
            buf[r_m][c] = *(const device uint4*)(h_in + next_row_off + k_local);
          }
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
          const float ir = inv_rms_val[r_m];
#if DROP_N4 == 0
          vec<bfloat, 4> out0;
          vec<bfloat, 4> out1;
#endif
          float rot_v[8];
#pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
            const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
#if DROP_N4 == 0
            out0[r] = bf0;
            out1[r] = bf1;
#endif
            const float f0 = float(bf0);
            const float f1 = float(bf1);
            if constexpr (HOIST_IW) {
              rot_v[r] = (((smask >> r) & 1u) != 0u) ? -f0 : f0;
              rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -f1 : f1;
              if (WITH_INJ != 0 && BM_R >= 2) {
                float4 ia = float4(inj_acc[r_m][0], inj_acc[r_m][1], inj_acc[r_m][2], inj_acc[r_m][3]);
                ia = metal::fma(float4(f0), float4(iwa[r]), ia);
                ia = metal::fma(float4(f1), float4(iwb[r]), ia);
                inj_acc[r_m][0] = ia[0];
                inj_acc[r_m][1] = ia[1];
                inj_acc[r_m][2] = ia[2];
                inj_acc[r_m][3] = ia[3];
              }
            } else {
              rot_v[r] = f0;
              rot_v[4 + r] = f1;
            }
          }
#if DROP_N4 == 0
          *(device uint4*)(n4 + stream_off + k_local) = uint4(as_type<uint2>(out0), as_type<uint2>(out1));
#endif
          if constexpr (!HOIST_IW) {
            if (WITH_INJ != 0) {
              if constexpr (HC == 4) {
                const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
                float4 ia = float4(inj_acc[r_m][0], inj_acc[r_m][1], inj_acc[r_m][2], inj_acc[r_m][3]);
                {
                  const uint4 iw0 = iw_ptr[0];
                  ia = metal::fma(float4(rot_v[0]), float4(as_type<vec<bfloat, 4>>(iw0.xy)), ia);
                  ia = metal::fma(float4(rot_v[1]), float4(as_type<vec<bfloat, 4>>(iw0.zw)), ia);
                }
                {
                  const uint4 iw1 = iw_ptr[1];
                  ia = metal::fma(float4(rot_v[2]), float4(as_type<vec<bfloat, 4>>(iw1.xy)), ia);
                  ia = metal::fma(float4(rot_v[3]), float4(as_type<vec<bfloat, 4>>(iw1.zw)), ia);
                }
                {
                  const uint4 iw2 = iw_ptr[2];
                  ia = metal::fma(float4(rot_v[4]), float4(as_type<vec<bfloat, 4>>(iw2.xy)), ia);
                  ia = metal::fma(float4(rot_v[5]), float4(as_type<vec<bfloat, 4>>(iw2.zw)), ia);
                }
                {
                  const uint4 iw3 = iw_ptr[3];
                  ia = metal::fma(float4(rot_v[6]), float4(as_type<vec<bfloat, 4>>(iw3.xy)), ia);
                  ia = metal::fma(float4(rot_v[7]), float4(as_type<vec<bfloat, 4>>(iw3.zw)), ia);
                }
                inj_acc[r_m][0] = ia[0];
                inj_acc[r_m][1] = ia[1];
                inj_acc[r_m][2] = ia[2];
                inj_acc[r_m][3] = ia[3];
              } else {
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                  const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
                  const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
                  for (int o = 0; o < HC; ++o) {
                    inj_acc[r_m][o] = metal::fma(rot_v[r], float(inj_w[w0_row + size_t(o)]), inj_acc[r_m][o]);
                    inj_acc[r_m][o] = metal::fma(rot_v[4 + r], float(inj_w[w1_row + size_t(o)]), inj_acc[r_m][o]);
                  }
                }
              }
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
              rot_v[r] = (((smask >> r) & 1u) != 0u) ? -rot_v[r] : rot_v[r];
            }
          }

          TNX_FWHT256(rot_v, 0, lane);
          float t = 0.0f;
#pragma clang loop unroll(full)
          for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(rot_v[r]));
          const float a = simd_max(t);
          const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);
          const float inv = precise::divide(1.0f, sv);
          char4 q0, q1;
#pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            q0[r] = char(clamp(rint(rot_v[r] * inv), -127.0f, 127.0f));
            q1[r] = char(clamp(rint(rot_v[4 + r] * inv), -127.0f, 127.0f));
          }
          *(device uint2*)(xq + stream_off + k_local) = uint2(as_type<uint>(q0), as_type<uint>(q1));
          sv_arr[r_m] = sv;
        }
      }
      if (lane == 0u) {
        const int g = s_idx * NB_STREAM + b;
        if constexpr (MT_STEPS > 1) {
          const int xs_off = g * (BM_R * MT_STEPS) + mt * BM_R;
          for (int r_m = 0; r_m < m_live; ++r_m) smem_xs[xs_off + r_m] = sv_arr[r_m];
        } else {
          const size_t xs_base = size_t(g) * size_t(m_tot) + size_t(m_base);
          if (BM_R == 4 && m_live == 4 && (xs_base & 3u) == 0u) {
            *(device float4*)(xs + xs_base) = float4(sv_arr[0], sv_arr[1], sv_arr[2], sv_arr[3]);
          } else if (BM_R >= 2 && m_live >= 2 && (xs_base & 1u) == 0u) {
            *(device float2*)(xs + xs_base) = float2(sv_arr[0], sv_arr[1]);
            if (m_live > 2) {
              for (int r_m = 2; r_m < m_live; ++r_m) {
                xs[xs_base + size_t(r_m)] = sv_arr[r_m];
              }
            }
          } else {
            for (int r_m = 0; r_m < m_live; ++r_m) {
              xs[xs_base + size_t(r_m)] = sv_arr[r_m];
            }
          }
        }
      }
    }
  }
}

if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
  for (int r_m = 0; r_m < BM_R; ++r_m) {
#pragma clang loop unroll(full)
    for (int o = 0; o < HC; ++o) {
      const float ss = simd_sum(inj_acc[r_m][o]);
      if constexpr (BATCH_INJ) {
        if (lane == 0u) smem_inj[((mt * BM_R + r_m) * NSG + int(sgid)) * HC + o] = ss;
      } else {
        if (lane == 0u) smem_inj[(r_m * NSG + int(sgid)) * HC + o] = ss;
      }
    }
  }
  if constexpr (!BATCH_INJ) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(m_live * HC)) {
      const int r_m = int(tid) / HC;
      const int o = int(tid) % HC;
      float tot = 0.0f;
#pragma clang loop unroll(full)
      for (int g = 0; g < NSG; ++g) tot += smem_inj[(r_m * NSG + g) * HC + o];
      const float raw_bf = float(bfloat(tot));
      const float val = 2.0f / (1.0f + metal::fast::exp(-raw_bf));
      inj[size_t(m_base + r_m) * size_t(HC) + size_t(o)] = bfloat(val);
    }
  }
} else if (!BATCH_INJ && tid < uint(m_live * HC)) {
  const int r_m = int(tid) / HC;
  const int o = int(tid) % HC;
  inj[size_t(m_base + r_m) * size_t(HC) + size_t(o)] = bfloat(0.0f);
}
}
if constexpr (BATCH_INJ) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tile_live = min(BM_R * MT_STEPS, m_tot - tg_m_base);
  if (WITH_INJ != 0) {
    for (int idx = int(tid); idx < tile_live * HC; idx += NT) {
      const int row_i = idx / HC;
      const int o = idx % HC;
      float tot = 0.0f;
#pragma clang loop unroll(full)
      for (int g = 0; g < NSG; ++g) tot += smem_inj[(row_i * NSG + g) * HC + o];
      const float raw_bf = float(bfloat(tot));
      const float val = 2.0f / (1.0f + metal::fast::exp(-raw_bf));
      inj[size_t(tg_m_base + row_i) * size_t(HC) + size_t(o)] = bfloat(val);
    }
  } else {
    for (int idx = int(tid); idx < tile_live * HC; idx += NT) {
      const int row_i = idx / HC;
      const int o = idx % HC;
      inj[size_t(tg_m_base + row_i) * size_t(HC) + size_t(o)] = bfloat(0.0f);
    }
  }
}
}
if constexpr (MT_STEPS > 1) {
  if constexpr (!BATCH_INJ) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tile_live = min(BM_R * MT_STEPS, m_tot - tg_m_base);
  const int n_g = HC * NB_STREAM;
  if (tile_live == BM_R * MT_STEPS && (m_tot & 3) == 0 && (tg_m_base & 3) == 0) {
    const int q_cnt = (BM_R * MT_STEPS) / 4;
    const int tot_q = n_g * q_cnt;
    for (int idx = int(tid); idx < tot_q; idx += NT) {
      const int g = idx / q_cnt;
      const int q = idx % q_cnt;
      const int xs_off = g * (BM_R * MT_STEPS) + q * 4;
      const size_t dst = size_t(g) * size_t(m_tot) + size_t(tg_m_base) + size_t(q * 4);
      *(device float4*)(xs + dst) = float4(
          smem_xs[xs_off + 0],
          smem_xs[xs_off + 1],
          smem_xs[xs_off + 2],
          smem_xs[xs_off + 3]);
    }
  } else {
    for (int g = int(sgid); g < n_g; g += NSG) {
      if (int(lane) < tile_live) {
        xs[size_t(g) * size_t(m_tot) + size_t(tg_m_base) + size_t(lane)] = smem_xs[g * (BM_R * MT_STEPS) + int(lane)];
      }
    }
  }
}

#elif HC_MODE == 5

// Fused SiLU(down_out [M, 256] bf16 or down_part [SPLIT_K, M, 256] f32) + splitmix64 sign + H=256 FWHT + INT8-RF quant -> (act_q [M, 256] int8, act_s [M] f32).
// When HC_SUM_PARTIALS != 0 && HC_WITH_INJ_PART != 0, also reduces inj_part [SPLIT_K, M, HC] f32 -> inj [1, M, HC, 1] bf16.
// Baseline Grid: (((M + 3) / 4) * 128, 1, 1), TG: (128, 1, 1) (4 rows/TG, 1 simdgroup/row).
// HC5_FAST Grid: (((M + 15) / 16) * 128, 1, 1), TG: (128, 1, 1) (16 rows/TG, 4 rows/simdgroup).
#ifndef HC_SUM_PARTIALS
#define HC_SUM_PARTIALS 0
#endif
#ifndef HC_WITH_INJ_PART
#define HC_WITH_INJ_PART 0
#endif
#ifndef PART_F16
#define PART_F16 0
#endif
#ifndef HC15_DB2
#define HC15_DB2 0
#endif
#ifndef HC5_FAST
#define HC5_FAST 0
#endif

constexpr float FLOOR_S = 1e-20f;
#if HC_SUM_PARTIALS != 0
const int M = int(down_part_shape[1]);
const int sk_cnt = int(down_part_shape[0]);
const size_t m_stride = size_t(M) * 256u;
#if HC_WITH_INJ_PART != 0
const int hc_n = int(inj_part_shape[2]);
const size_t inj_m_stride = size_t(M) * size_t(hc_n);
#endif
#else
const int M = int(down_out_shape[0]);
#endif
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

#if HC5_FAST != 0
constexpr int HC5_RPS = 4;
const int m_base = (int(threadgroup_position_in_grid.x) * 4 + int(sgid)) * HC5_RPS;
if (m_base >= M) return;
const size_t col_off = size_t(lane) * 8u;
const uint smask = tnx_sign_mask8(col_off);
for (int row_i = 0; row_i < HC5_RPS; ++row_i) {
  const int m_idx = m_base + row_i;
  if (m_idx >= M) break;
  const size_t base = size_t(m_idx) * 256u + col_off;
#else
const int m_idx = int(threadgroup_position_in_grid.x) * 4 + int(sgid);
if (m_idx >= M) return;
const size_t base = size_t(m_idx) * 256u + size_t(lane) * 8u;
{
#endif

  float v[8];
#if HC_SUM_PARTIALS != 0
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  if (sk_cnt == 4) {
#if PART_F16 != 0
    const uint4 u0 = *(const device uint4*)(down_part + base);
    const uint4 u1 = *(const device uint4*)(down_part + m_stride + base);
    const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride + base);
    const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride + base);
    d0 = (float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
         (float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)));
    d1 = (float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
         (float4(as_type<half4>(u2.zw)) + float4(as_type<half4>(u3.zw)));
#else
    const device float4* dp0 = (const device float4*)(down_part + base);
    const device float4* dp1 = (const device float4*)(down_part + m_stride + base);
    const device float4* dp2 = (const device float4*)(down_part + 2u * m_stride + base);
    const device float4* dp3 = (const device float4*)(down_part + 3u * m_stride + base);
    d0 = (dp0[0] + dp1[0]) + (dp2[0] + dp3[0]);
    d1 = (dp0[1] + dp1[1]) + (dp2[1] + dp3[1]);
#endif
  } else if (sk_cnt == 2) {
#if PART_F16 != 0
    const uint4 u0 = *(const device uint4*)(down_part + base);
    const uint4 u1 = *(const device uint4*)(down_part + m_stride + base);
    d0 = float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy));
    d1 = float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw));
#else
    const device float4* dp0 = (const device float4*)(down_part + base);
    const device float4* dp1 = (const device float4*)(down_part + m_stride + base);
    d0 = dp0[0] + dp1[0];
    d1 = dp0[1] + dp1[1];
#endif
  } else {
    for (int sk = 0; sk < sk_cnt; ++sk) {
#if PART_F16 != 0
      const uint4 u = *(const device uint4*)(down_part + size_t(sk) * m_stride + base);
      d0 += float4(as_type<half4>(u.xy));
      d1 += float4(as_type<half4>(u.zw));
#else
      const device float4* dp = (const device float4*)(down_part + size_t(sk) * m_stride + base);
      d0 += dp[0];
      d1 += dp[1];
#endif
    }
  }
#else
  const uint4 du = *(const device uint4*)(down_out + base);
  const float4 d0 = float4(as_type<vec<bfloat, 4>>(du.xy));
  const float4 d1 = float4(as_type<vec<bfloat, 4>>(du.zw));
#endif
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float a0 = d0[r];
    const float a1 = d1[r];
#if HC_SUM_PARTIALS != 0
    const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
    const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
#else
    const float sw0 = a0 / (1.0f + metal::exp(-a0));
    const float sw1 = a1 / (1.0f + metal::exp(-a1));
#endif
#if HC5_FAST != 0
    v[r] = ((smask >> uint(r)) & 1u) != 0u ? -sw0 : sw0;
    v[4 + r] = ((smask >> uint(4 + r)) & 1u) != 0u ? -sw1 : sw1;
#else
    float s0, s1;
    TNX_SPLITMIX_SIGN(size_t(lane) * 8u + size_t(r), s0);
    TNX_SPLITMIX_SIGN(size_t(lane) * 8u + 4u + size_t(r), s1);
    v[r] = sw0 * s0;
    v[4 + r] = sw1 * s1;
#endif
  }
#if HC5_FAST != 0
  TNX_FWHT256_UNSCALED(v, 0, lane);
#else
  TNX_FWHT256(v, 0, lane);
#endif

  float t = 0.0f;
  #pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
#if HC5_FAST != 0
  const float a = simd_max(t) * 0.0625f;
  const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);
  const float inv = precise::divide(0.0625f, sv);
#else
  const float a = simd_max(t);
  const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);
  const float inv = precise::divide(1.0f, sv);
#endif
  char4 q0, q1;
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
    q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
  }
  *(device uint2*)(act_q + base) = uint2(as_type<uint>(q0), as_type<uint>(q1));
  if (lane == 0u) act_s[m_idx] = sv;
#if HC_SUM_PARTIALS != 0 && HC_WITH_INJ_PART != 0
  if (int(lane) < hc_n) {
    const int o = int(lane);
    float tot = 0.0f;
    for (int sk = 0; sk < sk_cnt; ++sk) {
      tot += inj_part[size_t(sk) * inj_m_stride + size_t(m_idx) * size_t(hc_n) + size_t(o)];
    }
    const float raw_bf = float(bfloat(tot));
    inj[size_t(m_idx) * size_t(hc_n) + size_t(o)] = bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf)));
  }
#endif
}

#elif HC_MODE == 6

#ifndef FROM_H
#define FROM_H 0
#endif
#ifndef QUANT_OUT
#define QUANT_OUT 0
#endif
#ifndef WRITE_MIXED
#define WRITE_MIXED 1
#endif
#ifndef HC6_DB_MT1
#define HC6_DB_MT1 0
#endif

// Prefill fused up-GEMM (act_q [M, 256], act_s [M] @ up_q [HC*HIDDEN, 256], up_s [HC*HIDDEN])
// + sigmoid(up) * n4 + mean_hc -> mixed [1, M, HIDDEN] bf16.
// FROM_H == 0: reads n4 [1, M, HC, HIDDEN] bf16 directly into registers.
// FROM_H != 0: reads h_cur [M, HC, HIDDEN] bf16 directly into registers before NAX compute,
//   then recomputes bfloat(float(bfloat(h_cur * inv_rms)) * float(norm_w)) in registers.
// QUANT_OUT != 0: BN=256, simultaneously outputs xq [M, HIDDEN] int8 and xs [HIDDEN/256, M] f32
//   via SplitMix64 + FWHT256 + row-block-256 symmetric int8 quant matching quantizeI8.
// Grid: ((HIDDEN / BN) * NT, (M + BM - 1) / BM, 1), TG: (NT, 1, 1). M read dynamically from act_q_shape[0].
using namespace mpp::tensor_ops;
static_assert(HC >= 1 && HC <= 16, "HC");
#if QUANT_OUT != 0
static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64 when QUANT_OUT != 0");
static_assert(BN == 256, "BN must be 256 when QUANT_OUT != 0");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8 when QUANT_OUT != 0");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0, "HIDDEN must be a multiple of 256 when QUANT_OUT != 0");
static_assert(Q_USE_HTILE == 0 || Q_USE_HTILE == 1, "Q_USE_HTILE must be 0 or 1");
static_assert(Q_HT_ROWS == 8 || Q_HT_ROWS == 16, "Q_HT_ROWS must be 8 or 16");
static_assert(Q_OT_ROWS == 8 || Q_OT_ROWS == 16, "Q_OT_ROWS must be 8 or 16");
#else
static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128, "BM must be 16, 32, 64, or 128");
static_assert(BN == 32 || BN == 64 || BN == 128 || BN == 256, "BN must be 32, 64, 128, or 256");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "NSG must be 4, 8, or 16");
static_assert(HIDDEN >= BN && (HIDDEN % BN) == 0, "HIDDEN must be a multiple of BN");
constexpr int Q_HT_ROWS = 16;
#endif
static_assert(MT_UP >= 1 && MT_UP <= 16, "MT_UP must be 1..16");
constexpr int NT = 32 * NSG;
constexpr int AK = 256;
constexpr int CAP = (BM * BN) / NT;
static_assert(((BM * BN) % NT) == 0 && CAP >= 8 && CAP <= 64, "CAP must be 8..64 (NAX SG tile >= 8)");
constexpr int CHUNKS_PER_ROW = BN / 16;
constexpr int ROWS_PASS = NT / CHUNKS_PER_ROW;
static_assert((NT % CHUNKS_PER_ROW) == 0, "tile load geometry");
constexpr int H_VEC_PER_ROW = BN / 8;
constexpr int H_ROWS_PASS = NT / H_VEC_PER_ROW;
static_assert((NT % H_VEC_PER_ROW) == 0, "h_tile thread geometry");
constexpr bool Q_STREAM_SC = (QUANT_OUT != 0) && (FROM_H != 0) && (Q_USE_HTILE != 0) && (BM == 32);
constexpr int NW_BYTES = (UP_EXP2 != 0) ? 4 : 2;
constexpr int C_SC = Q_STREAM_SC ? ((BM + HC * BM + BN) * 4 + BN * NW_BYTES) : ((FROM_H != 0) ? ((BM + HC * BM + HC * BN) * 4 + (HC * BN) * NW_BYTES) : ((BM + HC * BN) * 4));
constexpr int HTP = BN + 8;
constexpr int HT_ROWS_BASE = (QUANT_OUT != 0) ? Q_HT_ROWS : ((UP_FAST != 0) ? ((BM >= 32) ? 16 : ((UP_EXP2 != 0 && FROM_H != 0 && (C_SC + BM * HTP * 2) > 16384) ? 8 : BM)) : ((BM == 64 && BN == 64) ? 64 : ((BM < 32) ? BM : 32)));
constexpr int HT_ROWS = (UP_VEC4 != 0 && QUANT_OUT == 0 && UP_FAST == 0 && (C_SC + HT_ROWS_BASE * HTP * 2) > 16384)
    ? ((BM >= 16 && (16 % H_ROWS_PASS) == 0 && (C_SC + 16 * HTP * 2) <= 16384)
        ? 16
        : ((BM >= 8 && (8 % H_ROWS_PASS) == 0 && (C_SC + 8 * HTP * 2) <= 16384) ? 8 : HT_ROWS_BASE))
    : HT_ROWS_BASE;
constexpr int N_HT_CHUNKS = BM / HT_ROWS;
constexpr int HT_BYTES = HT_ROWS * HTP * 2;
constexpr int OT_ROWS = (QUANT_OUT != 0) ? ((UP_V2 == 0) ? 16 : ((Q_OT_ROWS <= BM) ? Q_OT_ROWS : BM)) : ((UP_FAST != 0) ? HT_ROWS : ((UP_V2 != 0 && Q_USE_HTILE == 0 && (Q_OT_ROWS == 16 || Q_OT_ROWS == 32) && Q_OT_ROWS <= BM) ? Q_OT_ROWS : 32));
constexpr int OTP = BN + 8;
constexpr int N_OT_CHUNKS = BM / OT_ROWS;
constexpr int OT_N_PASS = (OT_ROWS + ROWS_PASS - 1) / ROWS_PASS;
constexpr bool DIRECT_H_LOAD = (UP_V2 != 0) && (QUANT_OUT == 0 || BM >= 32);
constexpr bool DIRECT_OUT_IO = (QUANT_OUT == 0) && (UP_V2 != 0) && (UP_FAST == 0);
constexpr bool DIRECT_TENSOR_IO = DIRECT_OUT_IO && (Q_USE_HTILE == 0);
constexpr int OT_BYTES = DIRECT_OUT_IO ? 0 : ((UP_FAST != 0 && QUANT_OUT == 0) ? (C_SC + HT_BYTES) : (OT_ROWS * OTP * 2 + ((QUANT_OUT != 0) ? (BM * 4) : 0)));
constexpr bool USE_H_TILE = ((Q_USE_HTILE != 0) || (UP_VEC4 != 0)) && ((C_SC + HT_BYTES) <= 16384);
constexpr bool USE_H_DB = USE_H_TILE && (N_HT_CHUNKS == 1) && ((C_SC + 2 * HT_BYTES) <= 16384);
constexpr int COMP_BYTES = USE_H_TILE ? (C_SC + (USE_H_DB ? 2 : 1) * HT_BYTES) : C_SC;
constexpr int SMEM = COMP_BYTES > OT_BYTES ? COMP_BYTES : OT_BYTES;
static_assert(SMEM <= 16384, "TG shared memory exceeds 16 KB");

const int M = int(act_q_shape[0]);
constexpr int HC6_TN = HIDDEN / BN;
const int HC6_TM = (M + (BM * MT_UP) - 1) / (BM * MT_UP);
constexpr int HC6_SWZ_W_BASE = (HC6_SWZ_W_OVR > 0) ? HC6_SWZ_W_OVR : 8;
constexpr int HC6_SWZ_W = (HC6_TN >= HC6_SWZ_W_BASE) ? HC6_SWZ_W_BASE : HC6_TN;
int d0, m_tg_base;
if (HC6_SWZ != 0) {
  const int hc6_tg = int(threadgroup_position_in_grid.x);
  const int hc6_blk_n = hc6_tg / (HC6_TM * HC6_SWZ_W);
  const int hc6_rem = hc6_tg % (HC6_TM * HC6_SWZ_W);
  const int hc6_tn = hc6_blk_n * HC6_SWZ_W + (hc6_rem % HC6_SWZ_W);
  const int hc6_tm = hc6_rem / HC6_SWZ_W;
  if (hc6_tn >= HC6_TN || hc6_tm >= HC6_TM) return;
  d0 = hc6_tn * BN;
  m_tg_base = hc6_tm * (BM * MT_UP);
} else {
  d0 = int(threadgroup_position_in_grid.x) * BN;
  m_tg_base = int(threadgroup_position_in_grid.y) * (BM * MT_UP);
}
if (m_tg_base >= M || d0 >= HIDDEN) return;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
threadgroup float* xs_t = (threadgroup float*)smem;
threadgroup float* ws_t = xs_t + BM;
#if FROM_H != 0
threadgroup float* ir_t = ws_t + (Q_STREAM_SC ? BN : (HC * BN));
threadgroup bfloat* nw_t = (threadgroup bfloat*)(ir_t + HC * BM);
threadgroup float* nw_t_f = (threadgroup float*)(ir_t + HC * BM);
#endif
threadgroup bfloat* h_tile = (threadgroup bfloat*)(smem + C_SC);

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

#if FROM_H != 0
const device bfloat* h_src_base = h_cur;
#else
const device bfloat* h_src_base = n4;
#endif
const bool h_aligned16 = ((reinterpret_cast<ulong>(h_src_base) & 15ul) == 0ul) && (((size_t(HC) * size_t(HIDDEN)) & 7u) == 0u);
#define TNX_HC6_LOAD_H_VEC4(dst_, ptr_expr_)                                                               \
  do {                                                                                                     \
    const device bfloat* p_ = (ptr_expr_);                                                                 \
    (dst_) = h_aligned16                                                                                   \
                 ? *(const device uint4*)p_                                                                \
                 : uint4(                                                                                  \
                       as_type<uint2>(vec<bfloat, 4>(p_[0], p_[1], p_[2], p_[3])),                         \
                       as_type<uint2>(vec<bfloat, 4>(p_[4], p_[5], p_[6], p_[7])));                        \
  } while (0)
static_assert(!(USE_H_TILE || (UP_FAST != 0 && QUANT_OUT == 0)) || ((HT_ROWS % H_ROWS_PASS) == 0), "h_tile pass geometry");
constexpr int H_PREF_CNT = ((HT_ROWS >= H_ROWS_PASS) && ((HT_ROWS % H_ROWS_PASS) == 0)) ? (HT_ROWS / H_ROWS_PASS) : 1;
const int hr0 = int(tid / uint(H_VEC_PER_ROW));
const int hc0 = int(tid % uint(H_VEC_PER_ROW)) * 8;

if constexpr (UP_FAST != 0 && QUANT_OUT == 0) {
  {
    constexpr uint WS_VECS = uint(HC * BN) / 4u;
    constexpr uint WS_VECS_PER_S = uint(BN) / 4u;
    for (uint vi = tid; vi < WS_VECS; vi += uint(NT)) {
      const uint ws_s = vi / WS_VECS_PER_S;
      const uint ws_c = (vi % WS_VECS_PER_S) * 4u;
      *(threadgroup float4*)(ws_t + vi * 4u) = *(const device float4*)(up_s + size_t(ws_s) * size_t(HIDDEN) + size_t(d0) + size_t(ws_c));
    }
  }
#if FROM_H != 0
  {
    constexpr uint NW_VECS = uint(HC * BN) / 8u;
    constexpr uint NW_VECS_PER_S = uint(BN) / 8u;
    for (uint vi = tid; vi < NW_VECS; vi += uint(NT)) {
      const uint nw_s = vi / NW_VECS_PER_S;
      const uint nw_c = (vi % NW_VECS_PER_S) * 8u;
      const uint4 nwu = *(const device uint4*)(norm_w + size_t(nw_s) * size_t(HIDDEN) + size_t(d0) + size_t(nw_c));
      if constexpr (UP_EXP2 != 0) {
        *(threadgroup float4*)(nw_t_f + vi * 8u) = float4(as_type<vec<bfloat, 4>>(nwu.xy));
        *(threadgroup float4*)(nw_t_f + vi * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nwu.zw));
      } else {
        *(threadgroup uint4*)(nw_t + vi * 8u) = nwu;
      }
    }
  }
#endif

  constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
  using a_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  a_tensor tX0(
      (device int8_t*)act_q + size_t(m_tg_base) * 256u,
      dextents<int32_t, 2>(256, min(BM, M - m_tg_base)),
      array<int32_t, 2>({1, 256}));
  auto sX0 = tX0.template slice<AK, BM>(0, 0);
  w_tensor tW0(
      (device int8_t*)up_q + size_t(d0) * 256u,
      dextents<int32_t, 2>(256, BN),
      array<int32_t, 2>({1, 256}));
  auto sW0 = tW0.template slice<AK, BN>(0, 0);
  auto cT = op_m.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW0), int>();

  bool hover = false;
  const ulong hm = tnx_held_mask<CAP>(cT, hover);
  const bool all_held = (hm == TNX_FULL_MASK(CAP));
  const float inv_hc = 1.0f / float(HC);

#if FROM_H != 0
#define TNX_HC6_FAST_MIX(h_val_expr, r_idx, col_idx, idx_i)                                  \
  do {                                                                                        \
    const bfloat h_val = (h_val_expr);                                                        \
    if constexpr (UP_EXP2 != 0) {                                                             \
      const float u_log2 = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];                \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp2(u_log2));          \
      const float n_v = float(h_val) * ir_s_ptr[r_idx] * nw_s_ptr_f[col_idx];                 \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                  \
    } else {                                                                                  \
      const float u_val = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];                 \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));           \
      const float n_norm = float(bfloat(float(h_val) * ir_s_ptr[r_idx]));                     \
      const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_idx])));                     \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                  \
    }                                                                                         \
  } while (0)
#else
#define TNX_HC6_FAST_MIX(h_val_expr, r_idx, col_idx, idx_i)                                  \
  do {                                                                                        \
    if constexpr (UP_EXP2 != 0) {                                                             \
      const float u_log2 = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];                \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp2(u_log2));          \
      const float n_v = float(h_val_expr);                                                    \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                  \
    } else {                                                                                  \
      const float u_val = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];                 \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));           \
      const float n_v = float(h_val_expr);                                                    \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                  \
    }                                                                                         \
  } while (0)
#endif

  for (int mt = 0; mt < MT_UP; ++mt) {
    const int m0 = m_tg_base + mt * BM;
    const int m_live = min(BM, M - m0);
    if (m_live <= 0) break;
    if (mt > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BM)) {
      const int xr = min(int(tid), m_live - 1);
      xs_t[tid] = (UP_EXP2 != 0) ? (act_s[m0 + xr] * (-1.44269504f)) : act_s[m0 + xr];
    }
#if FROM_H != 0
    for (uint ii = tid; ii < uint(HC * BM); ii += uint(NT)) {
      const int ir_s = int(ii / uint(BM));
      const int ir_r = min(int(ii % uint(BM)), m_live - 1);
      const float ir_v = inv_rms[size_t(m0 + ir_r) * size_t(HC) + size_t(ir_s)];
      ir_t[ii] = (UP_EXP2 != 0) ? (ir_v * inv_hc) : ir_v;
    }
#endif
    uint4 h_pref[H_PREF_CNT];
    if constexpr (N_HT_CHUNKS == 1) {
      const device bfloat* h_s0_base = h_src_base + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
      for (int p = 0; p < H_PREF_CNT; ++p) {
        const int r_bm = p * H_ROWS_PASS + hr0;
        uint4 hv_ = uint4(0);
        if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(hv_, h_s0_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
        *(threadgroup uint4*)(h_tile + r_bm * HTP + hc0) = hv_;
      }
    } else {
      const device bfloat* h_s0_base = h_src_base + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
      for (int p = 0; p < H_PREF_CNT; ++p) {
        const int r_bm = p * H_ROWS_PASS + hr0;
        h_pref[p] = uint4(0);
        if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_s0_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    a_tensor tX(
        (device int8_t*)act_q + size_t(m0) * 256u,
        dextents<int32_t, 2>(256, m_live),
        array<int32_t, 2>({1, 256}));
    auto sX = tX.template slice<AK, BM>(0, 0);

    const bool all_live = all_held && (m_live == BM);
    ulong live_mask = 0ul;
    ulong cmask0 = 0ul;
    ulong cmask1 = 0ul;
    if (!all_live) {
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
          if (r_c < m_live) {
            live_mask |= (1ul << i);
            if constexpr (N_HT_CHUNKS == 2) {
              if (r_c < HT_ROWS) cmask0 |= (1ul << i);
              else cmask1 |= (1ul << i);
            }
          }
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
          if (r_c < m_live) {
            live_mask |= (1ul << i);
            if constexpr (N_HT_CHUNKS == 2) {
              if (r_c < HT_ROWS) cmask0 |= (1ul << i);
              else cmask1 |= (1ul << i);
            }
          }
        }
      }
    } else if constexpr (N_HT_CHUNKS == 2) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
        if (r_c < HT_ROWS) cmask0 |= (1ul << i);
        else cmask1 |= (1ul << i);
      }
    }

    float mix_acc[CAP];
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) mix_acc[i] = 0.0f;

    for (int s = 0; s < HC; ++s) {
      const device bfloat* h_s_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(d0);
      if constexpr (USE_H_DB) {
        const int cur_b = s & 1;
        const int nxt_b = 1 - cur_b;
        threadgroup bfloat* h_cur_tile = h_tile + cur_b * (HT_ROWS * HTP);
        if (s + 1 < HC) {
          threadgroup bfloat* h_nxt_tile = h_tile + nxt_b * (HT_ROWS * HTP);
          const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = p * H_ROWS_PASS + hr0;
            uint4 hv_ = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(hv_, h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
            *(threadgroup uint4*)(h_nxt_tile + r_bm * HTP + hc0) = hv_;
          }
        }

        w_tensor tW(
            (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
            dextents<int32_t, 2>(256, BN),
            array<int32_t, 2>({1, 256}));
        auto sW = tW.template slice<AK, BN>(0, 0);
        op_m.run(sX, sW, cT);

        const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
        const threadgroup float* ir_s_ptr = ir_t + s * BM;
        const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
        const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif
        if (all_live) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
            TNX_HC6_FAST_MIX(h_cur_tile[r * HTP + col], r, col, i);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
            TNX_HC6_FAST_MIX(h_cur_tile[r * HTP + col], r, col, i);
          }
        }
        if (s + 1 < HC) threadgroup_barrier(mem_flags::mem_threadgroup);
      } else if constexpr (N_HT_CHUNKS == 1) {
        if (s + 1 < HC) {
          const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = p * H_ROWS_PASS + hr0;
            h_pref[p] = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          }
        }
        w_tensor tW(
            (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
            dextents<int32_t, 2>(256, BN),
            array<int32_t, 2>({1, 256}));
        auto sW = tW.template slice<AK, BN>(0, 0);
        op_m.run(sX, sW, cT);

        const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
        const threadgroup float* ir_s_ptr = ir_t + s * BM;
        const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
        const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif
        if (all_live) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
            TNX_HC6_FAST_MIX(h_tile[r * HTP + col], r, col, i);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
            TNX_HC6_FAST_MIX(h_tile[r * HTP + col], r, col, i);
          }
        }
        if (s + 1 < HC) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_ht = p * H_ROWS_PASS + hr0;
            *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref[p];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      } else {
        if (s > 0) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_ht = p * H_ROWS_PASS + hr0;
          *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref[p];
        }
        uint4 h_pref_1[H_PREF_CNT];
        if (HT_ROWS < m_live) {
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = HT_ROWS + p * H_ROWS_PASS + hr0;
            h_pref_1[p] = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref_1[p], h_s_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          }
        }
        w_tensor tW(
            (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
            dextents<int32_t, 2>(256, BN),
            array<int32_t, 2>({1, 256}));
        auto sW = tW.template slice<AK, BN>(0, 0);
        op_m.run(sX, sW, cT);

        const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
        const threadgroup float* ir_s_ptr = ir_t + s * BM;
        const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
        const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HT_ROWS >= m_live && s + 1 < HC) {
          const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = p * H_ROWS_PASS + hr0;
            h_pref[p] = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          }
        }
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(cmask0, CAP, cT, i, r, col) {
          TNX_HC6_FAST_MIX(h_tile[r * HTP + col], r, col, i);
        }
        if (HT_ROWS < m_live) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_ht = p * H_ROWS_PASS + hr0;
            *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref_1[p];
          }
          if (s + 1 < HC) {
            const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
            for (int p = 0; p < H_PREF_CNT; ++p) {
              const int r_bm = p * H_ROWS_PASS + hr0;
              h_pref[p] = uint4(0);
              if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(cmask1, CAP, cT, i, r, col) {
            TNX_HC6_FAST_MIX(h_tile[(r - HT_ROWS) * HTP + col], r, col, i);
          }
        }
      }
    }

    if (hover) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) mix_acc[i] = TNX_NAN;
    } else if constexpr (UP_EXP2 == 0 || FROM_H == 0) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) mix_acc[i] *= inv_hc;
    }

    if constexpr (N_HT_CHUNKS == 1) {
      constexpr int ot_slot = USE_H_DB ? (1 - ((HC - 1) & 1)) : 0;
      threadgroup bfloat* ot_ptr = h_tile + ot_slot * (HT_ROWS * HTP);
      if constexpr (!USE_H_DB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (all_live) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
          ot_ptr[r_c * HTP + n_c] = bfloat(mix_acc[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r_c, n_c) {
          ot_ptr[r_c * HTP + n_c] = bfloat(mix_acc[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
      for (int p = 0; p < H_PREF_CNT; ++p) {
        const int r_bm = p * H_ROWS_PASS + hr0;
#if WRITE_MIXED != 0
        if (r_bm < m_live) {
          *(device uint4*)(mixed + size_t(m0 + r_bm) * size_t(HIDDEN) + size_t(d0) + size_t(hc0)) =
              *(const threadgroup uint4*)(ot_ptr + r_bm * HTP + hc0);
        }
#endif
      }
    } else {
      for (int ch = 0; ch < N_OT_CHUNKS; ++ch) {
        const int row_base = ch * HT_ROWS;
        if (row_base >= m_live) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong cmask = (ch == 0) ? cmask0 : cmask1;
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(cmask, CAP, cT, i, r_c, n_c) {
          h_tile[(r_c - row_base) * HTP + n_c] = bfloat(mix_acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_ht = p * H_ROWS_PASS + hr0;
          const int r_bm = row_base + r_ht;
#if WRITE_MIXED != 0
          if (r_bm < m_live) {
            *(device uint4*)(mixed + size_t(m0 + r_bm) * size_t(HIDDEN) + size_t(d0) + size_t(hc0)) =
                *(const threadgroup uint4*)(h_tile + r_ht * HTP + hc0);
          }
#endif
        }
      }
    }
  }
#undef TNX_HC6_FAST_MIX
} else {
if constexpr (DIRECT_OUT_IO && !Q_STREAM_SC) {
  constexpr uint WS_VECS = uint(HC * BN) / 4u;
  constexpr uint WS_VECS_PER_S = uint(BN) / 4u;
  for (uint vi = tid; vi < WS_VECS; vi += uint(NT)) {
    const uint ws_s = vi / WS_VECS_PER_S;
    const uint ws_c = (vi % WS_VECS_PER_S) * 4u;
    *(threadgroup float4*)(ws_t + vi * 4u) = *(const device float4*)(up_s + size_t(ws_s) * size_t(HIDDEN) + size_t(d0) + size_t(ws_c));
  }
#if FROM_H != 0
  constexpr uint NW_VECS = uint(HC * BN) / 8u;
  constexpr uint NW_VECS_PER_S = uint(BN) / 8u;
  for (uint vi = tid; vi < NW_VECS; vi += uint(NT)) {
    const uint nw_s = vi / NW_VECS_PER_S;
    const uint nw_c = (vi % NW_VECS_PER_S) * 8u;
    const uint4 nwu = *(const device uint4*)(norm_w + size_t(nw_s) * size_t(HIDDEN) + size_t(d0) + size_t(nw_c));
    if constexpr (UP_EXP2 != 0) {
      *(threadgroup float4*)(nw_t_f + vi * 8u) = float4(as_type<vec<bfloat, 4>>(nwu.xy));
      *(threadgroup float4*)(nw_t_f + vi * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nwu.zw));
    } else {
      *(threadgroup uint4*)(nw_t + vi * 8u) = nwu;
    }
  }
#endif
}

constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
using a_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor tX0(
    (device int8_t*)act_q + size_t(m_tg_base) * 256u,
    dextents<int32_t, 2>(256, min(BM, M - m_tg_base)),
    array<int32_t, 2>({1, 256}));
auto sX0 = tX0.template slice<AK, BM>(0, 0);
w_tensor tW0(
    (device int8_t*)up_q + size_t(d0) * 256u,
    dextents<int32_t, 2>(256, BN),
    array<int32_t, 2>({1, 256}));
auto sW0 = tW0.template slice<AK, BN>(0, 0);
auto cT = op_m.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW0), int>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

#if FROM_H != 0
#define TNX_HC6_MIX_BODY(h_val_expr, r_idx, col_idx, idx_i)                                \
  do {                                                                                      \
    const bfloat h_val = (h_val_expr);                                                      \
    if constexpr (UP_EXP2 != 0) {                                                           \
      const float u_log2 = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];              \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp2(u_log2));        \
      const float n_v = float(h_val) * ir_s_ptr[r_idx] * nw_s_ptr_f[col_idx];               \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                \
    } else {                                                                                \
      const float u_val = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];               \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));         \
      const float n_norm = float(bfloat(float(h_val) * ir_s_ptr[r_idx]));                   \
      const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_idx])));                   \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                \
    }                                                                                       \
  } while (0)
#else
#define TNX_HC6_MIX_BODY(h_val_expr, r_idx, col_idx, idx_i)                                \
  do {                                                                                      \
    if constexpr (UP_EXP2 != 0) {                                                           \
      const float u_log2 = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];              \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp2(u_log2));        \
      const float n_v = float(h_val_expr);                                                  \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                \
    } else {                                                                                \
      const float u_val = float(cT[idx_i]) * xs_t[r_idx] * ws_s_ptr[col_idx];               \
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));         \
      const float n_v = float(h_val_expr);                                                  \
      mix_acc[idx_i] = metal::fma(sig, n_v, mix_acc[idx_i]);                                \
    }                                                                                       \
  } while (0)
#endif

for (int mt = 0; mt < MT_UP; ++mt) {
const int m0 = m_tg_base + mt * BM;
const int m_live = min(BM, M - m0);
if (m_live <= 0) break;
if (mt > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(BM)) {
  const int xr = min(int(tid), m_live - 1);
  xs_t[tid] = (UP_EXP2 != 0) ? (act_s[m0 + xr] * (-1.44269504f)) : act_s[m0 + xr];
}
if constexpr (!(DIRECT_OUT_IO && !Q_STREAM_SC)) {
if constexpr (Q_STREAM_SC) {
  if (tid < uint(BN / 4)) {
    *(threadgroup float4*)(ws_t + tid * 4u) = *(const device float4*)(up_s + size_t(d0) + size_t(tid) * 4u);
  }
} else {
  constexpr uint WS_VECS = uint(HC * BN) / 4u;
  constexpr uint WS_VECS_PER_S = uint(BN) / 4u;
  for (uint vi = tid; vi < WS_VECS; vi += uint(NT)) {
    const uint ws_s = vi / WS_VECS_PER_S;
    const uint ws_c = (vi % WS_VECS_PER_S) * 4u;
    *(threadgroup float4*)(ws_t + vi * 4u) = *(const device float4*)(up_s + size_t(ws_s) * size_t(HIDDEN) + size_t(d0) + size_t(ws_c));
  }
}
}
#if FROM_H != 0
for (uint ii = tid; ii < uint(HC * BM); ii += uint(NT)) {
  const int ir_s = int(ii / uint(BM));
  const int ir_r = min(int(ii % uint(BM)), m_live - 1);
  const float ir_v = inv_rms[size_t(m0 + ir_r) * size_t(HC) + size_t(ir_s)];
  ir_t[ii] = (UP_EXP2 != 0) ? (ir_v * (1.0f / float(HC))) : ir_v;
}
if constexpr (!(DIRECT_OUT_IO && !Q_STREAM_SC)) {
if constexpr (Q_STREAM_SC) {
  if (tid < uint(BN / 8)) {
    const uint4 nwu = *(const device uint4*)(norm_w + size_t(d0) + size_t(tid) * 8u);
    if constexpr (UP_EXP2 != 0) {
      *(threadgroup float4*)(nw_t_f + tid * 8u) = float4(as_type<vec<bfloat, 4>>(nwu.xy));
      *(threadgroup float4*)(nw_t_f + tid * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nwu.zw));
    } else {
      *(threadgroup uint4*)(nw_t + tid * 8u) = nwu;
    }
  }
} else {
  constexpr uint NW_VECS = uint(HC * BN) / 8u;
  constexpr uint NW_VECS_PER_S = uint(BN) / 8u;
  for (uint vi = tid; vi < NW_VECS; vi += uint(NT)) {
    const uint nw_s = vi / NW_VECS_PER_S;
    const uint nw_c = (vi % NW_VECS_PER_S) * 8u;
    const uint4 nwu = *(const device uint4*)(norm_w + size_t(nw_s) * size_t(HIDDEN) + size_t(d0) + size_t(nw_c));
    if constexpr (UP_EXP2 != 0) {
      *(threadgroup float4*)(nw_t_f + vi * 8u) = float4(as_type<vec<bfloat, 4>>(nwu.xy));
      *(threadgroup float4*)(nw_t_f + vi * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nwu.zw));
    } else {
      *(threadgroup uint4*)(nw_t + vi * 8u) = nwu;
    }
  }
}
}
#endif
if constexpr (USE_H_TILE && N_HT_CHUNKS == 1) {
  const device bfloat* h_s0_base = h_src_base + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
  for (int p = 0; p < H_PREF_CNT; ++p) {
    const int r_bm = p * H_ROWS_PASS + hr0;
    uint4 hv_ = uint4(0);
    if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(hv_, h_s0_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
    *(threadgroup uint4*)(h_tile + r_bm * HTP + hc0) = hv_;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

a_tensor tX(
    (device int8_t*)act_q + size_t(m0) * 256u,
    dextents<int32_t, 2>(256, m_live),
    array<int32_t, 2>({1, 256}));
auto sX = tX.template slice<AK, BM>(0, 0);
const bool all_live = all_held && (m_live == BM);

float mix_acc[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) mix_acc[i] = 0.0f;

if constexpr (UP_V2 == 0 || UP_V2 != 0) {
ulong live_mask = 0ul;
ulong cmask0 = 0ul;
ulong cmask1 = 0ul;
if (!all_live) {
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
      if (r_c < m_live) {
        live_mask |= (1ul << i);
        if constexpr (USE_H_TILE && N_HT_CHUNKS == 2) {
          if (r_c < HT_ROWS) cmask0 |= (1ul << i);
          else cmask1 |= (1ul << i);
        }
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
      if (r_c < m_live) {
        live_mask |= (1ul << i);
        if constexpr (USE_H_TILE && N_HT_CHUNKS == 2) {
          if (r_c < HT_ROWS) cmask0 |= (1ul << i);
          else cmask1 |= (1ul << i);
        }
      }
    }
  }
} else if constexpr (USE_H_TILE && N_HT_CHUNKS == 2) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
    if (r_c < HT_ROWS) cmask0 |= (1ul << i);
    else cmask1 |= (1ul << i);
  }
}

uint4 h_pref[H_PREF_CNT];
if constexpr (USE_H_TILE && N_HT_CHUNKS > 1) {
  const device bfloat* h_s0_base = h_src_base + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
  for (int p = 0; p < H_PREF_CNT; ++p) {
    const int r_bm = p * H_ROWS_PASS + hr0;
    h_pref[p] = uint4(0);
    if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_s0_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
  }
}

float4 ws_pref = float4(0.0f);
uint4 nw_pref = uint4(0);
if constexpr (!USE_H_TILE && DIRECT_H_LOAD && ((MT_UP > 1) || ((HC6_DB_MT1 != 0) && (FROM_H != 0))) && (CAP <= 32)) {
  if (m_live == BM) {
    auto hT_0 = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
    auto hT_1 = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
    {
      const device bfloat* h_s0_base = h_src_base + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH0(
          (device bfloat*)h_s0_base,
          dextents<int32_t, 2>(BN, BM),
          array<int32_t, 2>({1, HC * HIDDEN}));
      hT_0.load(tH0);
    }
#if FROM_H != 0
#define TNX_HC6_DIRECT_DB_FROMH_PTRS                                                                \
    const threadgroup float* ir_s_ptr = ir_t + s * BM;                                              \
    const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;                                             \
    const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#else
#define TNX_HC6_DIRECT_DB_FROMH_PTRS
#endif
#define TNX_HC6_DIRECT_DB_STEP(h_cur_, h_nxt_)                                                      \
  do {                                                                                              \
    if (s + 1 < HC) {                                                                               \
      const device bfloat* h_nxt_base =                                                             \
          h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);     \
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH_nxt(                            \
          (device bfloat*)h_nxt_base,                                                               \
          dextents<int32_t, 2>(BN, BM),                                                             \
          array<int32_t, 2>({1, HC * HIDDEN}));                                                     \
      (h_nxt_).load(tH_nxt);                                                                        \
    }                                                                                               \
    w_tensor tW(                                                                                    \
        (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,                    \
        dextents<int32_t, 2>(256, BN),                                                              \
        array<int32_t, 2>({1, 256}));                                                               \
    auto sW = tW.template slice<AK, BN>(0, 0);                                                      \
    op_m.run(sX, sW, cT);                                                                           \
    const threadgroup float* ws_s_ptr = ws_t + s * BN;                                              \
    TNX_HC6_DIRECT_DB_FROMH_PTRS                                                                    \
    if (all_held) {                                                                                 \
      _Pragma("clang loop unroll(full)")                                                            \
      TNX_FOR_ALL_IN(CAP, cT, i, r, col) {                                                          \
        TNX_HC6_MIX_BODY((h_cur_)[i], r, col, i);                                                   \
      }                                                                                             \
    } else {                                                                                        \
      _Pragma("clang loop unroll(full)")                                                            \
      TNX_FOR_HELD_IN(hm, CAP, cT, i, r, col) {                                                     \
        TNX_HC6_MIX_BODY((h_cur_)[i], r, col, i);                                                   \
      }                                                                                             \
    }                                                                                               \
  } while (0)
    for (int s = 0; s < HC; ++s) {
      if ((s & 1) == 0) {
        TNX_HC6_DIRECT_DB_STEP(hT_0, hT_1);
      } else {
        TNX_HC6_DIRECT_DB_STEP(hT_1, hT_0);
      }
    }
#undef TNX_HC6_DIRECT_DB_FROMH_PTRS
#undef TNX_HC6_DIRECT_DB_STEP
  } else {
    for (int s = 0; s < HC; ++s) {
      const device bfloat* h_s_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(d0);
      bfloat h_reg[CAP];
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
        h_reg[i] = h_s_base[size_t(r) * size_t(HC * HIDDEN) + size_t(col)];
      }
      w_tensor tW(
          (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW = tW.template slice<AK, BN>(0, 0);
      op_m.run(sX, sW, cT);
      const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
      const threadgroup float* ir_s_ptr = ir_t + s * BM;
      const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
      const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
        TNX_HC6_MIX_BODY(h_reg[i], r, col, i);
      }
    }
  }
} else {
for (int s = 0; s < HC; ++s) {
  const device bfloat* h_s_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(d0);
  if constexpr (USE_H_TILE) {
    if constexpr (N_HT_CHUNKS == 2) {
      if (s > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (Q_STREAM_SC) {
        if (s > 0) {
          if (tid < uint(BN / 4)) *(threadgroup float4*)(ws_t + tid * 4u) = ws_pref;
#if FROM_H != 0
          if (tid < uint(BN / 8)) {
            if constexpr (UP_EXP2 != 0) {
              *(threadgroup float4*)(nw_t_f + tid * 8u) = float4(as_type<vec<bfloat, 4>>(nw_pref.xy));
              *(threadgroup float4*)(nw_t_f + tid * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nw_pref.zw));
            } else {
              *(threadgroup uint4*)(nw_t + tid * 8u) = nw_pref;
            }
          }
#endif
        }
      }
#pragma clang loop unroll(full)
      for (int p = 0; p < H_PREF_CNT; ++p) {
        const int r_ht = p * H_ROWS_PASS + hr0;
        *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref[p];
      }
      uint4 h_pref_1[H_PREF_CNT];
      if (HT_ROWS < m_live) {
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_bm = HT_ROWS + p * H_ROWS_PASS + hr0;
          h_pref_1[p] = uint4(0);
          if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref_1[p], h_s_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
        }
      }
      w_tensor tW(
          (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW = tW.template slice<AK, BN>(0, 0);
      op_m.run(sX, sW, cT);

      const threadgroup float* ws_s_ptr = Q_STREAM_SC ? ws_t : (ws_t + s * BN);
#if FROM_H != 0
      const threadgroup float* ir_s_ptr = ir_t + s * BM;
      const threadgroup bfloat* nw_s_ptr = Q_STREAM_SC ? nw_t : (nw_t + s * BN);
      const threadgroup float* nw_s_ptr_f = Q_STREAM_SC ? nw_t_f : (nw_t_f + s * BN);
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (HT_ROWS >= m_live && s + 1 < HC) {
        const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_bm = p * H_ROWS_PASS + hr0;
          h_pref[p] = uint4(0);
          if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
        }
        if constexpr (Q_STREAM_SC) {
          if (tid < uint(BN / 4)) ws_pref = *(const device float4*)(up_s + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 4u);
#if FROM_H != 0
          if (tid < uint(BN / 8)) nw_pref = *(const device uint4*)(norm_w + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 8u);
#endif
        }
      }
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(cmask0, CAP, cT, i, r, col) {
        TNX_HC6_MIX_BODY(h_tile[r * HTP + col], r, col, i);
      }
      if (HT_ROWS < m_live) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_ht = p * H_ROWS_PASS + hr0;
          *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref_1[p];
        }
        if (s + 1 < HC) {
          const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = p * H_ROWS_PASS + hr0;
            h_pref[p] = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          }
          if constexpr (Q_STREAM_SC) {
            if (tid < uint(BN / 4)) ws_pref = *(const device float4*)(up_s + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 4u);
#if FROM_H != 0
            if (tid < uint(BN / 8)) nw_pref = *(const device uint4*)(norm_w + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 8u);
#endif
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(cmask1, CAP, cT, i, r, col) {
          TNX_HC6_MIX_BODY(h_tile[(r - HT_ROWS) * HTP + col], r, col, i);
        }
      }
    } else if constexpr (USE_H_DB) {
      const int cur_b = s & 1;
      const int nxt_b = 1 - cur_b;
      threadgroup bfloat* h_cur_tile = h_tile + cur_b * (HT_ROWS * HTP);
      if (s + 1 < HC) {
        threadgroup bfloat* h_nxt_tile = h_tile + nxt_b * (HT_ROWS * HTP);
        const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_bm = p * H_ROWS_PASS + hr0;
          uint4 hv_ = uint4(0);
          if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(hv_, h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          *(threadgroup uint4*)(h_nxt_tile + r_bm * HTP + hc0) = hv_;
        }
      }

      w_tensor tW(
          (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW = tW.template slice<AK, BN>(0, 0);
      op_m.run(sX, sW, cT);

      const threadgroup float* ws_s_ptr = Q_STREAM_SC ? ws_t : (ws_t + s * BN);
#if FROM_H != 0
      const threadgroup float* ir_s_ptr = ir_t + s * BM;
      const threadgroup bfloat* nw_s_ptr = Q_STREAM_SC ? nw_t : (nw_t + s * BN);
      const threadgroup float* nw_s_ptr_f = Q_STREAM_SC ? nw_t_f : (nw_t_f + s * BN);
#endif
      if (all_live) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
          TNX_HC6_MIX_BODY(h_cur_tile[r * HTP + col], r, col, i);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
          TNX_HC6_MIX_BODY(h_cur_tile[r * HTP + col], r, col, i);
        }
      }
      if (s + 1 < HC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      if constexpr (N_HT_CHUNKS == 1) {
        if (s + 1 < HC) {
          const device bfloat* h_nxt_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = p * H_ROWS_PASS + hr0;
            h_pref[p] = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          }
          if constexpr (Q_STREAM_SC) {
            if (tid < uint(BN / 4)) ws_pref = *(const device float4*)(up_s + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 4u);
#if FROM_H != 0
            if (tid < uint(BN / 8)) nw_pref = *(const device uint4*)(norm_w + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 8u);
#endif
          }
        }
      } else {
        if (s > 0) {
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_bm = p * H_ROWS_PASS + hr0;
            h_pref[p] = uint4(0);
            if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_s_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
          }
        }
      }

      w_tensor tW(
          (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW = tW.template slice<AK, BN>(0, 0);
      op_m.run(sX, sW, cT);

      const threadgroup float* ws_s_ptr = Q_STREAM_SC ? ws_t : (ws_t + s * BN);
#if FROM_H != 0
      const threadgroup float* ir_s_ptr = ir_t + s * BM;
      const threadgroup bfloat* nw_s_ptr = Q_STREAM_SC ? nw_t : (nw_t + s * BN);
      const threadgroup float* nw_s_ptr_f = Q_STREAM_SC ? nw_t_f : (nw_t_f + s * BN);
#endif

      for (int hch = 0; hch < N_HT_CHUNKS; ++hch) {
        const int row_base = hch * HT_ROWS;
        if (row_base >= m_live) break;
        if constexpr (N_HT_CHUNKS == 1) {
          if (s > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        } else {
          if (s > 0 || hch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          if constexpr (Q_STREAM_SC) {
            if (hch == 0 && s > 0) {
              if (tid < uint(BN / 4)) *(threadgroup float4*)(ws_t + tid * 4u) = ws_pref;
#if FROM_H != 0
              if (tid < uint(BN / 8)) {
                if constexpr (UP_EXP2 != 0) {
                  *(threadgroup float4*)(nw_t_f + tid * 8u) = float4(as_type<vec<bfloat, 4>>(nw_pref.xy));
                  *(threadgroup float4*)(nw_t_f + tid * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nw_pref.zw));
                } else {
                  *(threadgroup uint4*)(nw_t + tid * 8u) = nw_pref;
                }
              }
#endif
            }
          }
#pragma clang loop unroll(full)
          for (int p = 0; p < H_PREF_CNT; ++p) {
            const int r_ht = p * H_ROWS_PASS + hr0;
            *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref[p];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if constexpr (N_HT_CHUNKS > 1) {
          if (hch + 1 < N_HT_CHUNKS) {
            const int nxt_base = (hch + 1) * HT_ROWS;
            if (nxt_base < m_live) {
#pragma clang loop unroll(full)
              for (int p = 0; p < H_PREF_CNT; ++p) {
                const int r_bm = nxt_base + p * H_ROWS_PASS + hr0;
                h_pref[p] = uint4(0);
                if (r_bm < m_live) TNX_HC6_LOAD_H_VEC4(h_pref[p], h_s_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0));
              }
            }
            if constexpr (Q_STREAM_SC) {
              if (hch == 0 && s + 1 < HC) {
                if (tid < uint(BN / 4)) ws_pref = *(const device float4*)(up_s + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 4u);
#if FROM_H != 0
                if (tid < uint(BN / 8)) nw_pref = *(const device uint4*)(norm_w + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 8u);
#endif
              }
            }
          }
        }

        if constexpr (N_HT_CHUNKS == 1) {
          if (all_live) {
#pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
              TNX_HC6_MIX_BODY(h_tile[r * HTP + col], r, col, i);
            }
          } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
              TNX_HC6_MIX_BODY(h_tile[r * HTP + col], r, col, i);
            }
          }
          if (s + 1 < HC) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (Q_STREAM_SC) {
              if (tid < uint(BN / 4)) *(threadgroup float4*)(ws_t + tid * 4u) = ws_pref;
#if FROM_H != 0
              if (tid < uint(BN / 8)) {
                if constexpr (UP_EXP2 != 0) {
                  *(threadgroup float4*)(nw_t_f + tid * 8u) = float4(as_type<vec<bfloat, 4>>(nw_pref.xy));
                  *(threadgroup float4*)(nw_t_f + tid * 8u + 4u) = float4(as_type<vec<bfloat, 4>>(nw_pref.zw));
                } else {
                  *(threadgroup uint4*)(nw_t + tid * 8u) = nw_pref;
                }
              }
#endif
            }
#pragma clang loop unroll(full)
            for (int p = 0; p < H_PREF_CNT; ++p) {
              const int r_ht = p * H_ROWS_PASS + hr0;
              *(threadgroup uint4*)(h_tile + r_ht * HTP + hc0) = h_pref[p];
            }
          }
        } else {
          if (all_live) {
#pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
              const int r_ht = r - row_base;
              if (r_ht >= 0 && r_ht < HT_ROWS) {
                TNX_HC6_MIX_BODY(h_tile[r_ht * HTP + col], r, col, i);
              }
            }
          } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
              const int r_ht = r - row_base;
              if (r_ht >= 0 && r_ht < HT_ROWS) {
                TNX_HC6_MIX_BODY(h_tile[r_ht * HTP + col], r, col, i);
              }
            }
          }
        }
      }
    }
  } else {
    if constexpr (DIRECT_H_LOAD) {
      if (m_live == BM) {
        auto hT = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH(
            (device bfloat*)h_s_base,
            dextents<int32_t, 2>(BN, BM),
            array<int32_t, 2>({1, HC * HIDDEN}));
        hT.load(tH);

        w_tensor tW(
            (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
            dextents<int32_t, 2>(256, BN),
            array<int32_t, 2>({1, 256}));
        auto sW = tW.template slice<AK, BN>(0, 0);
        op_m.run(sX, sW, cT);

        const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
        const threadgroup float* ir_s_ptr = ir_t + s * BM;
        const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
        const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
            TNX_HC6_MIX_BODY(hT[i], r, col, i);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i, r, col) {
            TNX_HC6_MIX_BODY(hT[i], r, col, i);
          }
        }
      } else {
        bfloat h_reg[CAP];
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
          h_reg[i] = h_s_base[size_t(r) * size_t(HC * HIDDEN) + size_t(col)];
        }
        w_tensor tW(
            (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
            dextents<int32_t, 2>(256, BN),
            array<int32_t, 2>({1, 256}));
        auto sW = tW.template slice<AK, BN>(0, 0);
        op_m.run(sX, sW, cT);
        const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
        const threadgroup float* ir_s_ptr = ir_t + s * BM;
        const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
        const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
          TNX_HC6_MIX_BODY(h_reg[i], r, col, i);
        }
      }
    } else {
    bfloat h_reg[CAP];
    if (all_live) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
        h_reg[i] = h_s_base[size_t(r) * size_t(HC * HIDDEN) + size_t(col)];
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
        h_reg[i] = h_s_base[size_t(r) * size_t(HC * HIDDEN) + size_t(col)];
      }
    }

    w_tensor tW(
        (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
        dextents<int32_t, 2>(256, BN),
        array<int32_t, 2>({1, 256}));
    auto sW = tW.template slice<AK, BN>(0, 0);
    op_m.run(sX, sW, cT);

    const threadgroup float* ws_s_ptr = ws_t + s * BN;
#if FROM_H != 0
    const threadgroup float* ir_s_ptr = ir_t + s * BM;
    const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
    const threadgroup float* nw_s_ptr_f = nw_t_f + s * BN;
#endif

    if (all_live) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
        TNX_HC6_MIX_BODY(h_reg[i], r, col, i);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
        TNX_HC6_MIX_BODY(h_reg[i], r, col, i);
      }
    }
    }
  }
}
}
}

const float inv_hc = 1.0f / float(HC);
if (hover) {
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) mix_acc[i] = TNX_NAN;
} else if constexpr (UP_EXP2 == 0 || FROM_H == 0) {
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) mix_acc[i] *= inv_hc;
}

const int nr0 = int(tid / uint(CHUNKS_PER_ROW));
const int nc = int(tid % uint(CHUNKS_PER_ROW)) * 16;
threadgroup bfloat* ot = (threadgroup bfloat*)smem;
#if QUANT_OUT != 0
constexpr float FLOOR_S = 1e-20f;
threadgroup float* xs_ot = (threadgroup float*)(ot + OT_ROWS * OTP);
ulong ot_mask[N_OT_CHUNKS];
#pragma clang loop unroll(full)
for (int ch = 0; ch < N_OT_CHUNKS; ++ch) ot_mask[ch] = 0ul;
if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
    if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
    if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i);
  }
}
for (int ch = 0; ch < N_OT_CHUNKS; ++ch) {
  const int row_base = ch * OT_ROWS;
  if (row_base >= m_live) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask[ch], CAP, cT, i, r_c, n_c) {
    ot[(r_c - row_base) * OTP + n_c] = bfloat(mix_acc[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int lr = int(sgid); lr < OT_ROWS; lr += NSG) {
    const int row = row_base + lr;
    if (row < m_live) {
      const size_t k_off = size_t(lane) * 8u;
      const uint4 mu = *(const threadgroup uint4*)(ot + lr * OTP + int(k_off));
      const int m_out = m0 + row;
#if WRITE_MIXED != 0
      *(device uint4*)(mixed + size_t(m_out) * size_t(HIDDEN) + size_t(d0) + k_off) = mu;
#endif

      const vec<bfloat, 4> m_v0 = as_type<vec<bfloat, 4>>(mu.xy);
      const vec<bfloat, 4> m_v1 = as_type<vec<bfloat, 4>>(mu.zw);
      const uint smask = tnx_sign_mask8(size_t(d0) + k_off);
      float v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float f0 = float(m_v0[r]);
        const float f1 = float(m_v1[r]);
        v[r] = (((smask >> r) & 1u) != 0u) ? -f0 : f0;
        v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -f1 : f1;
      }
      TNX_FWHT256(v, 0, lane);

      float t = 0.0f;
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
      const float a = simd_max(t);
      const float sv = hover ? TNX_NAN : metal::max(precise::divide(a, 127.0f), FLOOR_S);
      const float inv = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
        q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
      }
      *(device uint2*)(xq + size_t(m_out) * size_t(HIDDEN) + size_t(d0) + k_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) {
        xs_ot[row] = sv;
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
{
  const int block_256 = d0 >> 8;
  const size_t xs_base = size_t(block_256) * size_t(M) + size_t(m0);
  if (m_live == BM && (M & 3) == 0 && (m0 & 3) == 0) {
    if (tid < uint(BM / 4)) {
      const int r4 = int(tid) * 4;
      *(device float4*)(xs + xs_base + size_t(r4)) = float4(
          xs_ot[r4 + 0], xs_ot[r4 + 1], xs_ot[r4 + 2], xs_ot[r4 + 3]);
    }
  } else {
    if (tid < uint(m_live)) {
      xs[xs_base + size_t(tid)] = xs_ot[tid];
    }
  }
}
#else
if constexpr (DIRECT_OUT_IO) {
  auto dT = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
  if (all_held) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) dT[i] = bfloat(mix_acc[i]);
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, i) dT[i] = bfloat(mix_acc[i]);
  }
  if (hover) TNX_FOR_HELD_V(dT, i) dT[i] = bfloat(TNX_NAN);
#if WRITE_MIXED != 0
  if (m_live == BM) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
        (device bfloat*)mixed + size_t(m0) * size_t(HIDDEN) + size_t(d0),
        dextents<int32_t, 2>(BN, BM),
        array<int32_t, 2>({1, HIDDEN}));
    dT.store(tC);
  } else {
    TNX_FOR_HELD(dT, i, r_c, n_c) {
      if (r_c < m_live) mixed[size_t(m0 + r_c) * size_t(HIDDEN) + size_t(d0 + n_c)] = dT[i];
    }
  }
#endif
} else {
for (int ch = 0; ch < N_OT_CHUNKS; ++ch) {
  const int row_base = ch * OT_ROWS;
  if (row_base >= m_live) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
      const int r = r_c - row_base;
      if (r >= 0 && r < OT_ROWS) {
        ot[r * OTP + n_c] = bfloat(mix_acc[i]);
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
      const int r = r_c - row_base;
      if (r >= 0 && r < OT_ROWS) {
        ot[r * OTP + n_c] = bfloat(mix_acc[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int p = 0; p < OT_N_PASS; ++p) {
    const int nr = p * ROWS_PASS + nr0;
#if WRITE_MIXED != 0
    if (nr < OT_ROWS && (row_base + nr) < m_live) {
      const threadgroup uint4* osrc = (const threadgroup uint4*)(ot + nr * OTP + nc);
      device uint4* odst = (device uint4*)(mixed + size_t(m0 + row_base + nr) * size_t(HIDDEN) + size_t(d0 + nc));
      odst[0] = osrc[0];
      odst[1] = osrc[1];
    }
#endif
  }
}
}
#endif
}
#undef TNX_HC6_MIX_BODY
}
#undef TNX_HC6_LOAD_H_VEC4

#elif HC_MODE == 7

// Parallel decode: one TG per (stream s_idx, row m_idx), Grid (HC*256, M, 1), TG (256, 1, 1).
// Performs optional deferred hcWrite + per-stream RMSNorm * norm_w -> n4 [1, M, HC, HIDDEN] bf16
// + H=256 FWHT + per-256-block INT8 quant -> (xq [M, HC*HIDDEN] int8, xs [M, HC*(HIDDEN/256)] f32)
// + partial inj dot products -> inj_part [M, HC, HC] f32 (reduced in HC_MODE == 3 with HC_WITH_INJ_REDUCE == 1).
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 16384, "HIDDEN must be a multiple of 256 up to 16384");
static_assert(HC >= 1 && HC <= 16, "HC");
constexpr int NSG = 8;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;
constexpr float FLOOR_S = 1e-20f;

const int s_idx = int(threadgroup_position_in_grid.x);
const int m_idx = int(threadgroup_position_in_grid.y);
if (s_idx >= HC) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
#endif

threadgroup float red[NSG];
float x_reg[MAX_C * 8];
float sum_sq = 0.0f;

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> h0 = *(const device vec<bfloat, 4>*)(h_in + stream_off + k_local);
    const vec<bfloat, 4> h1 = *(const device vec<bfloat, 4>*)(h_in + stream_off + k_local + 4u);
#if HC_WITH_WRITE != 0
    const vec<bfloat, 4> p0 = *(const device vec<bfloat, 4>*)(prev_out + out_off + k_local);
    const vec<bfloat, 4> p1 = *(const device vec<bfloat, 4>*)(prev_out + out_off + k_local + 4u);
    vec<bfloat, 4> w0;
    vec<bfloat, 4> w1;
    for (int r = 0; r < 4; ++r) {
      const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
      const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
      w0[r] = bf0;
      w1[r] = bf1;
      x_reg[c * 8 + r] = float(bf0);
      x_reg[c * 8 + 4 + r] = float(bf1);
      sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
      sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
    }
    *(device vec<bfloat, 4>*)(h_next + stream_off + k_local) = w0;
    *(device vec<bfloat, 4>*)(h_next + stream_off + k_local + 4u) = w1;
#else
    for (int r = 0; r < 4; ++r) {
      const float v0 = float(h0[r]);
      const float v1 = float(h1[r]);
      x_reg[c * 8 + r] = v0;
      x_reg[c * 8 + 4 + r] = v1;
      sum_sq = metal::fma(v0, v0, sum_sq);
      sum_sq = metal::fma(v1, v1, sum_sq);
    }
#endif
  }
}

sum_sq = simd_sum(sum_sq);
if (lane == 0u) red[sgid] = sum_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total_sq = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) total_sq += red[i];
const float eps = as_type<float>(uint(EPS_BITS));
const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

float inj_acc[HC];
#pragma clang loop unroll(full)
for (int o = 0; o < HC; ++o) inj_acc[o] = 0.0f;

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> nw0 = *(const device vec<bfloat, 4>*)(norm_w + nw_off + k_local);
    const vec<bfloat, 4> nw1 = *(const device vec<bfloat, 4>*)(norm_w + nw_off + k_local + 4u);
    vec<bfloat, 4> out0;
    vec<bfloat, 4> out1;
    float rot_v[8];
    for (int r = 0; r < 4; ++r) {
      const bfloat bf0 = bfloat(float(bfloat(x_reg[c * 8 + r] * inv_rms)) * float(nw0[r]));
      const bfloat bf1 = bfloat(float(bfloat(x_reg[c * 8 + 4 + r] * inv_rms)) * float(nw1[r]));
      out0[r] = bf0;
      out1[r] = bf1;
      float s0, s1;
      TNX_SPLITMIX_SIGN(nw_off + k_local + size_t(r), s0);
      TNX_SPLITMIX_SIGN(nw_off + k_local + 4u + size_t(r), s1);
      rot_v[r] = float(bf0) * s0;
      rot_v[4 + r] = float(bf1) * s1;
      if (WITH_INJ != 0) {
        const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
        const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
        if constexpr (HC == 4) {
          const vec<bfloat, 4> wr0 = *(const device vec<bfloat, 4>*)(inj_w + w0_row);
          const vec<bfloat, 4> wr1 = *(const device vec<bfloat, 4>*)(inj_w + w1_row);
#pragma clang loop unroll(full)
          for (int o = 0; o < 4; ++o) {
            inj_acc[o] = metal::fma(float(bf0), float(wr0[o]), inj_acc[o]);
            inj_acc[o] = metal::fma(float(bf1), float(wr1[o]), inj_acc[o]);
          }
        } else {
          for (int o = 0; o < HC; ++o) {
            inj_acc[o] = metal::fma(float(bf0), float(inj_w[w0_row + size_t(o)]), inj_acc[o]);
            inj_acc[o] = metal::fma(float(bf1), float(inj_w[w1_row + size_t(o)]), inj_acc[o]);
          }
        }
      }
    }
    *(device vec<bfloat, 4>*)(n4 + stream_off + k_local) = out0;
    *(device vec<bfloat, 4>*)(n4 + stream_off + k_local + 4u) = out1;

    TNX_FWHT256(rot_v, 0, lane);
    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(rot_v[r]));
    const float a = simd_max(t);
    const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(rot_v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(rot_v[4 + r] * inv), -127.0f, 127.0f));
    }
    *(device uint2*)(xq + stream_off + k_local) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) {
      const int g = s_idx * NB_STREAM + b;
      xs[size_t(m_idx) * size_t(HC * NB_STREAM) + size_t(g)] = sv;
    }
  }
}

if (WITH_INJ != 0) {
  threadgroup float red_inj[NSG * HC];
#pragma clang loop unroll(full)
  for (int o = 0; o < HC; ++o) {
    const float ss = simd_sum(inj_acc[o]);
    if (lane == 0u) red_inj[int(sgid) * HC + o] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(HC)) {
    const int o = int(tid);
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_inj[g * HC + o];
    inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)] = tot;
  }
} else if (tid < uint(HC)) {
  inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + tid] = 0.0f;
}

#elif HC_MODE == 8

// Two-launch HC Launch 1 (`hc_decode2_nd` architecture with optional Split-K across blocks):
//   is_down: computes per-stream RMSNorm + FWHT -> rot_s (for its KSPLIT slice) -> down_part [M, HC * KSPLIT, N_DOWN].
//   !is_down: dedicated 1 TG/stream for h_in -> RMSNorm -> n4, inj_part [M, HC, HC]; stores h_next/n4 LAST.
// Grid: (((N_DOWN / (NSG * ROWS_SG)) * KSPLIT + 1) * HC * (NSG * 32), M / BM, 1), TG: (NSG * 32, 1, 1).
static_assert(NSG == 1 || NSG == 2 || NSG == 4 || NSG == 8, "NSG must be 1, 2, 4, or 8");
static_assert(BM >= 1 && BM <= 8, "BM must be 1..8");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HIDDEN must be a multiple of 256 up to 4096");
static_assert(HC >= 1 && HC <= 16, "HC");
static_assert(ROWS_SG == 1 || ROWS_SG == 2 || ROWS_SG == 4, "ROWS_SG must be 1, 2, or 4");
static_assert(KSPLIT == 1 || KSPLIT == 2 || KSPLIT == 4, "KSPLIT must be 1, 2, or 4");
constexpr int NB_STREAM = HIDDEN / 256;
static_assert((NB_STREAM % KSPLIT) == 0, "NB_STREAM must be divisible by KSPLIT");
constexpr int NB_PART = NB_STREAM / KSPLIT;
constexpr int HIDDEN_PART = NB_PART * 256;
static_assert((L1_V3 != 0 || L1_NTG != 0) || BM <= 4 || ((NB_PART % 2) == 0 && (NB_PART * ROWS_SG) <= 8), "BM > 4 requires preload path");
constexpr int BN_DOWN = NSG * ROWS_SG;
static_assert(L1_NTG != 0 || ((N_DOWN % BN_DOWN) == 0 && N_DOWN >= BN_DOWN), "N_DOWN must be a multiple of BN_DOWN");
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;
constexpr int MAX_C_PART = (NB_PART + NSG - 1) / NSG;
constexpr bool USE_L1_V3 = ((L1_V3 != 0 || L1_NTG != 0) && DEC_V2 != 0 && (NB_PART % 2) == 0 && MAX_C <= 2);
static_assert(L1_NTG == 0 || USE_L1_V3, "L1_NTG requires L1_V3 compatible geometry");

const int tg_x = int(threadgroup_position_in_grid.x);
const int m_base = int(threadgroup_position_in_grid.y) * BM;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const float eps = as_type<float>(uint(EPS_BITS));

if constexpr (USE_L1_V3) {
  static_assert(L1_NTG == 0 || L1_NTG == 80 || L1_NTG == 160, "L1_NTG must be 0, 80, or 160");
  static_assert(L1_NTG == 0 || (KSPLIT == 1 && (L1_NTG % HC) == 0 && (L1_NTG / HC) >= 2), "L1_NTG requires KSPLIT==1 and >=2 TGs per stream");
  constexpr int N_RG = N_DOWN / BN_DOWN;
  if constexpr (L1_NTG != 0) {
    if (tg_x >= L1_NTG) return;
  } else {
    if (tg_x >= HC * (N_RG * KSPLIT + 1)) return;
  }
  constexpr int V3_TGS_PER_STREAM = (L1_NTG != 0) ? (L1_NTG / HC) : (N_RG * KSPLIT + 1);
  constexpr int V3_N_DOWN_TGS = (L1_NTG != 0) ? (V3_TGS_PER_STREAM - 1) : N_RG;
  const int v3_s_idx = (L1_NTG != 0) ? (tg_x / V3_TGS_PER_STREAM) : ((tg_x >= HC) ? ((tg_x - HC) / (N_RG * KSPLIT)) : tg_x);
  const bool v3_is_down = (L1_NTG != 0) ? ((tg_x % V3_TGS_PER_STREAM) > 0) : (tg_x >= HC);
  const int v3_d_rem = (L1_NTG != 0) ? ((tg_x % V3_TGS_PER_STREAM) - 1) : (v3_is_down ? ((tg_x - HC) % (N_RG * KSPLIT)) : 0);
  const int v3_k_part = (L1_NTG != 0) ? 0 : (v3_is_down ? (v3_d_rem / N_RG) : 0);
  const int v3_d_rg = (L1_NTG != 0) ? v3_d_rem : (v3_is_down ? (v3_d_rem % N_RG) : N_RG);
  const int n_lo = v3_is_down ? ((L1_NTG != 0) ? ((v3_d_rg * N_DOWN) / V3_N_DOWN_TGS) : (v3_d_rg * BN_DOWN)) : 0;
  const int n_hi = v3_is_down ? ((L1_NTG != 0) ? (((v3_d_rg + 1) * N_DOWN) / V3_N_DOWN_TGS) : (n_lo + BN_DOWN)) : 0;
  const size_t v3_nw_off = size_t(v3_s_idx) * size_t(HIDDEN);

  constexpr int V3_MAX_HB = 8192 / (BM * 512);
  constexpr int V3_HALF_BLKS = (NB_PART <= V3_MAX_HB) ? NB_PART : (((NB_PART % 4) == 0 && 4 <= V3_MAX_HB) ? 4 : 2);
  static_assert(V3_HALF_BLKS >= 2 && (NB_PART % V3_HALF_BLKS) == 0, "HC_MODE 8 V3 requires NB_PART divisible by V3_HALF_BLKS");
  constexpr int V3_N_HCH = NB_PART / V3_HALF_BLKS;
  constexpr int V3_HCH_ELEMS = V3_HALF_BLKS * 256;
  constexpr int V3_HCH_PAIRS = V3_HALF_BLKS / 2;
  constexpr int V3_BS = (BM <= 4) ? BM : 4;
  threadgroup union {
    float red[BM * NSG];
    bfloat rot_s[BM * V3_HCH_ELEMS];
    struct {
      float red[V3_BS * NSG];
      float red_inj[V3_BS * NSG * HC];
    } inj;
  } smem __attribute__((aligned(16)));
  static_assert(sizeof(smem) <= 8192, "HC_MODE 8 V3 SMEM exceeds 8 KB");

  if (v3_is_down) {
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const int b_start = v3_k_part * NB_PART;
    const size_t ds_base = size_t(v3_s_idx) * size_t(NB_STREAM);
    const size_t dp_stride = size_t(HC * KSPLIT);
    const size_t dp_slot = size_t(v3_s_idx * KSPLIT + v3_k_part);
    const size_t row_stride = size_t(HC * HIDDEN);
    const device int8_t* w_stream_base = down_q + size_t(v3_s_idx) * size_t(HIDDEN);

    // Pre-issue first down_q + down_s pair BEFORE RMSNorm/FWHT/barriers.
    const int n_a0 = n_lo + int(sgid);
    const int n_b0 = n_a0 + NSG;
    const bool has_a0 = (n_a0 < n_hi);
    const bool has_b0 = (n_b0 < n_hi);
    const uint g_init0 = uint(b_start) + half_sg;
    const uint k_init0 = g_init0 * 256u + sub * 16u;
    uint4 wqa_init = uint4(0);
    uint4 wqb_init = uint4(0);
    float dsa_init = 0.0f;
    float dsb_init = 0.0f;
    if (has_a0) {
      wqa_init = *(const device uint4*)(w_stream_base + size_t(n_a0) * row_stride + k_init0);
      dsa_init = down_s[(ds_base + size_t(g_init0)) * size_t(N_DOWN) + size_t(n_a0)];
    }
    if (has_b0) {
      wqb_init = *(const device uint4*)(w_stream_base + size_t(n_b0) * row_stride + k_init0);
      dsb_init = down_s[(ds_base + size_t(g_init0)) * size_t(N_DOWN) + size_t(n_b0)];
    }

    uint4 x_bf[BM][MAX_C];
    float sum_sq[BM];
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) sum_sq[bm_i] = 0.0f;

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const int m_idx = m_base + bm_i;
          const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(v3_s_idx)) * size_t(HIDDEN);
          const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
          const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
          const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
          const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
          const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(v3_s_idx)]);
          const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
          const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
          const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
          vec<bfloat, 4> w0, w1;
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
            const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
            w0[r] = bf0;
            w1[r] = bf1;
            sum_sq[bm_i] = metal::fma(float(bf0), float(bf0), sum_sq[bm_i]);
            sum_sq[bm_i] = metal::fma(float(bf1), float(bf1), sum_sq[bm_i]);
          }
          x_bf[bm_i][c] = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
#else
          for (int r = 0; r < 4; ++r) {
            const float v0 = float(h0[r]);
            const float v1 = float(h1[r]);
            sum_sq[bm_i] = metal::fma(v0, v0, sum_sq[bm_i]);
            sum_sq[bm_i] = metal::fma(v1, v1, sum_sq[bm_i]);
          }
          x_bf[bm_i][c] = hu;
#endif
        }
      }
    }

#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      const float ss = simd_sum(sum_sq[bm_i]);
      if constexpr (NSG > 1) {
        if (lane == 0u) smem.red[bm_i * NSG + int(sgid)] = ss;
      } else {
        sum_sq[bm_i] = ss;
      }
    }
    if constexpr (NSG > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms_v[BM];
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      float total_sq = sum_sq[bm_i];
      if constexpr (NSG > 1) {
        total_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) total_sq += smem.red[bm_i * NSG + i];
      }
      inv_rms_v[bm_i] = metal::rsqrt(total_sq / float(HIDDEN) + eps);
    }
    if constexpr (NSG > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b >= b_start && b < b_start + NB_PART) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 nwu = *(const device uint4*)(norm_w + v3_nw_off + k_local);
        const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
        const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
        const uint smask = tnx_sign_mask8(v3_nw_off + k_local);
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const uint4 xu = x_bf[bm_i][c];
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
          const float ir = inv_rms_v[bm_i];
          float rot_v[8];
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
            const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
            rot_v[r] = (((smask >> r) & 1u) != 0u) ? -float(bf0) : float(bf0);
            rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -float(bf1) : float(bf1);
          }
          TNX_FWHT256(rot_v, 0, lane);
          vec<bfloat, 4> rb0, rb1;
          for (int r = 0; r < 4; ++r) {
            rb0[r] = bfloat(rot_v[r]);
            rb1[r] = bfloat(rot_v[4 + r]);
          }
          x_bf[bm_i][c] = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));
        }
      }
    }

    if constexpr (V3_N_HCH == 1) {
#pragma clang loop unroll(full)
      for (int c = 0; c < MAX_C; ++c) {
        const int b = c * NSG + int(sgid);
        if (b >= b_start && b < b_start + NB_PART) {
          const size_t k_rot = size_t(b - b_start) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            *(threadgroup uint4*)(smem.rot_s + size_t(bm_i) * size_t(V3_HCH_ELEMS) + k_rot) = x_bf[bm_i][c];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_r_blks_tg = (n_hi - n_lo + 2 * NSG - 1) / (2 * NSG);
    for (int r_blk = 0; r_blk < n_r_blks_tg; ++r_blk) {
      const int n_a = n_lo + r_blk * (2 * NSG) + int(sgid);
      const int n_b = n_a + NSG;
      const bool has_a = (n_a < n_hi);
      const bool has_b = (n_b < n_hi);
      const device int8_t* w_row_a = has_a ? (w_stream_base + size_t(n_a) * row_stride) : w_stream_base;
      const device int8_t* w_row_b = has_b ? (w_stream_base + size_t(n_b) * row_stride) : w_stream_base;
      float acc_a[BM];
      float acc_b[BM];
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        acc_a[bm_i] = 0.0f;
        acc_b[bm_i] = 0.0f;
      }

      for (int ch = 0; ch < V3_N_HCH; ++ch) {
        const int b_ch0 = b_start + ch * V3_HALF_BLKS;
        if constexpr (V3_N_HCH > 1) {
          if (r_blk > 0 || ch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
          for (int c = 0; c < MAX_C; ++c) {
            const int b = c * NSG + int(sgid);
            if (b >= b_ch0 && b < b_ch0 + V3_HALF_BLKS) {
              const size_t k_rot = size_t(b - b_ch0) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
              for (int bm_i = 0; bm_i < BM; ++bm_i) {
                *(threadgroup uint4*)(smem.rot_s + size_t(bm_i) * size_t(V3_HCH_ELEMS) + k_rot) = x_bf[bm_i][c];
              }
            }
          }
        }
        uint4 wqa_cur = uint4(0);
        uint4 wqb_cur = uint4(0);
        float dsa_cur = 0.0f;
        float dsb_cur = 0.0f;
        if (has_a) {
          if (r_blk == 0 && ch == 0) {
            wqa_cur = wqa_init;
            wqb_cur = wqb_init;
            dsa_cur = dsa_init;
            dsb_cur = dsb_init;
          } else {
            const uint g_init = uint(b_ch0) + half_sg;
            const uint k_init = g_init * 256u + sub * 16u;
            wqa_cur = *(const device uint4*)(w_row_a + k_init);
            dsa_cur = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_a)];
            if (has_b) {
              wqb_cur = *(const device uint4*)(w_row_b + k_init);
              dsb_cur = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_b)];
            }
          }
        }
        if constexpr (V3_N_HCH > 1) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (has_a) {
          for (int p = 0; p < V3_HCH_PAIRS; ++p) {
            uint4 wqa_nxt = uint4(0);
            uint4 wqb_nxt = uint4(0);
            float dsa_nxt = 0.0f;
            float dsb_nxt = 0.0f;
            if (p + 1 < V3_HCH_PAIRS) {
              const uint g_nxt = uint(b_ch0) + uint(p + 1) * 2u + half_sg;
              const uint k_nxt = g_nxt * 256u + sub * 16u;
              wqa_nxt = *(const device uint4*)(w_row_a + k_nxt);
              dsa_nxt = down_s[(ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n_a)];
              if (has_b) {
                wqb_nxt = *(const device uint4*)(w_row_b + k_nxt);
                dsb_nxt = down_s[(ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n_b)];
              }
            }
            const uint k_rot = (uint(p) * 2u + half_sg) * 256u + sub * 16u;
            const char4 ca0 = as_type<char4>(wqa_cur.x), ca1 = as_type<char4>(wqa_cur.y), ca2 = as_type<char4>(wqa_cur.z), ca3 = as_type<char4>(wqa_cur.w);
            const float4 wa0 = float4(float(ca0.x), float(ca0.y), float(ca0.z), float(ca0.w));
            const float4 wa1 = float4(float(ca1.x), float(ca1.y), float(ca1.z), float(ca1.w));
            const float4 wa2 = float4(float(ca2.x), float(ca2.y), float(ca2.z), float(ca2.w));
            const float4 wa3 = float4(float(ca3.x), float(ca3.y), float(ca3.z), float(ca3.w));
            float4 wb0 = float4(0.0f), wb1 = float4(0.0f), wb2 = float4(0.0f), wb3 = float4(0.0f);
            if (has_b) {
              const char4 cb0 = as_type<char4>(wqb_cur.x), cb1 = as_type<char4>(wqb_cur.y), cb2 = as_type<char4>(wqb_cur.z), cb3 = as_type<char4>(wqb_cur.w);
              wb0 = float4(float(cb0.x), float(cb0.y), float(cb0.z), float(cb0.w));
              wb1 = float4(float(cb1.x), float(cb1.y), float(cb1.z), float(cb1.w));
              wb2 = float4(float(cb2.x), float(cb2.y), float(cb2.z), float(cb2.w));
              wb3 = float4(float(cb3.x), float(cb3.y), float(cb3.z), float(cb3.w));
            }
#pragma clang loop unroll(full)
            for (int bm_i = 0; bm_i < BM; ++bm_i) {
              const threadgroup uint4* rp4 = (const threadgroup uint4*)(smem.rot_s + size_t(bm_i) * size_t(V3_HCH_ELEMS) + k_rot);
              const uint4 rv0 = rp4[0];
              const uint4 rv1 = rp4[1];
              const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
              const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
              const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
              const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
              const float da = metal::dot(wa0, r0) + metal::dot(wa1, r1) + metal::dot(wa2, r2) + metal::dot(wa3, r3);
              acc_a[bm_i] = metal::fma(da, dsa_cur, acc_a[bm_i]);
              if (has_b) {
                const float db = metal::dot(wb0, r0) + metal::dot(wb1, r1) + metal::dot(wb2, r2) + metal::dot(wb3, r3);
                acc_b[bm_i] = metal::fma(db, dsb_cur, acc_b[bm_i]);
              }
            }
            wqa_cur = wqa_nxt;
            wqb_cur = wqb_nxt;
            dsa_cur = dsa_nxt;
            dsb_cur = dsb_nxt;
          }
        }
      }

      if (has_a) {
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const float tota = simd_sum(acc_a[bm_i]);
          if (lane == 0u) {
            down_part[(size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_a)] = tota;
          }
          if (has_b) {
            const float totb = simd_sum(acc_b[bm_i]);
            if (lane == 0u) {
              down_part[(size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_b)] = totb;
            }
          }
        }
      }
    }
  } else {
    for (int mb = 0; mb < BM; mb += V3_BS) {
      if (mb > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int bs_live = min(V3_BS, BM - mb);
      uint4 x_bf[V3_BS][MAX_C];
      float sum_sq[V3_BS];
#pragma clang loop unroll(full)
      for (int bi = 0; bi < V3_BS; ++bi) sum_sq[bi] = 0.0f;

#pragma clang loop unroll(full)
      for (int c = 0; c < MAX_C; ++c) {
        const int b = c * NSG + int(sgid);
        if (b < NB_STREAM) {
          const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
          for (int bi = 0; bi < V3_BS; ++bi) {
            if (bi < bs_live) {
              const int m_idx = m_base + mb + bi;
              const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(v3_s_idx)) * size_t(HIDDEN);
              const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
              const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
              const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
              const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
              const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(v3_s_idx)]);
              const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
              const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
              const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
              vec<bfloat, 4> w0, w1;
              for (int r = 0; r < 4; ++r) {
                const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
                const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
                w0[r] = bf0;
                w1[r] = bf1;
                sum_sq[bi] = metal::fma(float(bf0), float(bf0), sum_sq[bi]);
                sum_sq[bi] = metal::fma(float(bf1), float(bf1), sum_sq[bi]);
              }
              const uint4 wu = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
              *(device uint4*)(h_next + stream_off + k_local) = wu;
              x_bf[bi][c] = wu;
#else
              for (int r = 0; r < 4; ++r) {
                const float v0 = float(h0[r]);
                const float v1 = float(h1[r]);
                sum_sq[bi] = metal::fma(v0, v0, sum_sq[bi]);
                sum_sq[bi] = metal::fma(v1, v1, sum_sq[bi]);
              }
              x_bf[bi][c] = hu;
#endif
            }
          }
        }
      }
#pragma clang loop unroll(full)
      for (int bi = 0; bi < V3_BS; ++bi) {
        const float ss = simd_sum(sum_sq[bi]);
        if (lane == 0u) smem.inj.red[bi * NSG + int(sgid)] = ss;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float inv_rms_v[V3_BS];
#pragma clang loop unroll(full)
      for (int bi = 0; bi < V3_BS; ++bi) {
        float total_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) total_sq += smem.inj.red[bi * NSG + i];
        inv_rms_v[bi] = metal::rsqrt(total_sq / float(HIDDEN) + eps);
      }

      float inj_acc[V3_BS][HC];
#pragma clang loop unroll(full)
      for (int bi = 0; bi < V3_BS; ++bi) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) inj_acc[bi][o] = 0.0f;
      }

#pragma clang loop unroll(full)
      for (int c = 0; c < MAX_C; ++c) {
        const int b = c * NSG + int(sgid);
        if (b < NB_STREAM) {
          const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
          const uint4 nwu = *(const device uint4*)(norm_w + v3_nw_off + k_local);
          const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
          const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
          vec<bfloat, 4> wr0[4], wr1[4];
          if (WITH_INJ != 0 && HC == 4) {
            const device uint4* iw4 = (const device uint4*)(inj_w + (v3_nw_off + k_local) * 4u);
            const uint4 iv0 = iw4[0];
            const uint4 iv1 = iw4[1];
            const uint4 iv2 = iw4[2];
            const uint4 iv3 = iw4[3];
            wr0[0] = as_type<vec<bfloat, 4>>(iv0.xy);
            wr0[1] = as_type<vec<bfloat, 4>>(iv0.zw);
            wr0[2] = as_type<vec<bfloat, 4>>(iv1.xy);
            wr0[3] = as_type<vec<bfloat, 4>>(iv1.zw);
            wr1[0] = as_type<vec<bfloat, 4>>(iv2.xy);
            wr1[1] = as_type<vec<bfloat, 4>>(iv2.zw);
            wr1[2] = as_type<vec<bfloat, 4>>(iv3.xy);
            wr1[3] = as_type<vec<bfloat, 4>>(iv3.zw);
          }
#pragma clang loop unroll(full)
          for (int bi = 0; bi < V3_BS; ++bi) {
            if (bi < bs_live) {
              const int m_idx = m_base + mb + bi;
              const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(v3_s_idx)) * size_t(HIDDEN);
              const uint4 xu = x_bf[bi][c];
              const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
              const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
              const float ir = inv_rms_v[bi];
              vec<bfloat, 4> out0, out1;
              for (int r = 0; r < 4; ++r) {
                const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
                const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
                out0[r] = bf0;
                out1[r] = bf1;
                if (WITH_INJ != 0) {
                  if constexpr (HC == 4) {
                    float4 ia = float4(inj_acc[bi][0], inj_acc[bi][1], inj_acc[bi][2], inj_acc[bi][3]);
                    ia = metal::fma(float4(float(bf0)), float4(wr0[r]), ia);
                    ia = metal::fma(float4(float(bf1)), float4(wr1[r]), ia);
                    inj_acc[bi][0] = ia[0];
                    inj_acc[bi][1] = ia[1];
                    inj_acc[bi][2] = ia[2];
                    inj_acc[bi][3] = ia[3];
                  } else {
                    const size_t w0_row = (v3_nw_off + k_local + size_t(r)) * size_t(HC);
                    const size_t w1_row = (v3_nw_off + k_local + 4u + size_t(r)) * size_t(HC);
                    for (int o = 0; o < HC; ++o) {
                      inj_acc[bi][o] = metal::fma(float(bf0), float(inj_w[w0_row + size_t(o)]), inj_acc[bi][o]);
                      inj_acc[bi][o] = metal::fma(float(bf1), float(inj_w[w1_row + size_t(o)]), inj_acc[bi][o]);
                    }
                  }
                }
              }
              *(device uint4*)(n4 + stream_off + k_local) = uint4(as_type<uint2>(out0), as_type<uint2>(out1));
            }
          }
        }
      }

      if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
        for (int bi = 0; bi < V3_BS; ++bi) {
#pragma clang loop unroll(full)
          for (int o = 0; o < HC; ++o) {
            const float ss = simd_sum(inj_acc[bi][o]);
            if (lane == 0u) smem.inj.red_inj[(bi * NSG + int(sgid)) * HC + o] = ss;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(bs_live * HC)) {
          const int bi = int(tid) / HC;
          const int o = int(tid) % HC;
          float tot = 0.0f;
#pragma clang loop unroll(full)
          for (int g = 0; g < NSG; ++g) tot += smem.inj.red_inj[(bi * NSG + g) * HC + o];
          inj_part[(size_t(m_base + mb + bi) * size_t(HC) + size_t(v3_s_idx)) * size_t(HC) + size_t(o)] = tot;
        }
      } else if (tid < uint(bs_live * HC)) {
        const int bi = int(tid) / HC;
        const int o = int(tid) % HC;
        inj_part[(size_t(m_base + mb + bi) * size_t(HC) + size_t(v3_s_idx)) * size_t(HC) + size_t(o)] = 0.0f;
      }
    }
  }
} else {

const int n_rg = N_DOWN / BN_DOWN;
const int sk_tot = n_rg * KSPLIT;
if (tg_x >= HC * (sk_tot + 1)) return;
const bool is_down = (tg_x >= HC);
const int d_idx = tg_x - HC;
const int s_idx = is_down ? (d_idx / sk_tot) : tg_x;
const int d_rem = is_down ? (d_idx % sk_tot) : 0;
const int k_part = is_down ? (d_rem / n_rg) : 0;
const int rg = is_down ? (d_rem % n_rg) : n_rg;

const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);

// One partial sum a row of the tile a SIMD group: every reduction below indexes red[row * NSG + sg] with row < BM (the
// down path's bm_i, the norm path's bi < BS <= BM), DEC_V2 or not.
threadgroup float red[BM * NSG];

if (is_down) {
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int b_start = k_part * NB_PART;
  const int n_pairs = NB_PART / 2;
  const size_t ds_base = size_t(s_idx) * size_t(NB_STREAM);
  const size_t dp_stride = size_t(HC * KSPLIT);
  const size_t dp_slot = size_t(s_idx * KSPLIT + k_part);

  if constexpr (((DEC_V2 != 0) ? (BM == 1 || (BM * HIDDEN_PART) > 4096) : (BM == 1 || BM > 3 || (ROWS_SG == 2 && NB_PART <= 4))) && (NB_PART % 2) == 0 && (NB_PART * ROWS_SG) <= 8) {
    constexpr int N_PAIRS_PRE = NB_PART / 2;
    const int n_base = rg * (NSG * ROWS_SG) + int(sgid) * ROWS_SG;
    uint4 wq_pre[ROWS_SG][N_PAIRS_PRE];
    float ds_pre[ROWS_SG][N_PAIRS_PRE];
#pragma clang loop unroll(full)
    for (int rs = 0; rs < ROWS_SG; ++rs) {
      const int n = n_base + rs;
      const device int8_t* w_row = down_q + size_t(n) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
#pragma clang loop unroll(full)
      for (int step = 0; step < N_PAIRS_PRE; ++step) {
        const uint g_loc = uint(b_start) + uint(step) * 2u + half_sg;
        const uint k_loc = g_loc * 256u + sub * 16u;
        wq_pre[rs][step] = *(const device uint4*)(w_row + k_loc);
        ds_pre[rs][step] = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n)];
      }
    }

    threadgroup bfloat rot_s[HIDDEN_PART] __attribute__((aligned(16)));
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      if (bm_i > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      const int m_idx = m_base + bm_i;
      const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
      const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
      const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
#endif
      float sum_sq = 0.0f;
#pragma clang loop unroll(full)
      for (int c = 0; c < MAX_C; ++c) {
        const int b = c * NSG + int(sgid);
        if (b < NB_STREAM) {
          const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
          const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
          const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
          const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
          const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
          const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
          const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
          vec<bfloat, 4> w0, w1;
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
            const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
            w0[r] = bf0;
            w1[r] = bf1;
            sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
            sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
          }
          if (b >= b_start && b < b_start + NB_PART) {
            const size_t k_rot = size_t(b - b_start) * 256u + size_t(lane) * 8u;
            *(threadgroup uint4*)(rot_s + k_rot) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
          }
#else
          for (int r = 0; r < 4; ++r) {
            const float v0 = float(h0[r]);
            const float v1 = float(h1[r]);
            sum_sq = metal::fma(v0, v0, sum_sq);
            sum_sq = metal::fma(v1, v1, sum_sq);
          }
          if (b >= b_start && b < b_start + NB_PART) {
            const size_t k_rot = size_t(b - b_start) * 256u + size_t(lane) * 8u;
            *(threadgroup uint4*)(rot_s + k_rot) = hu;
          }
#endif
        }
      }
      sum_sq = simd_sum(sum_sq);
      float total_sq = sum_sq;
      if constexpr (NSG > 1) {
        if (lane == 0u) red[sgid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) total_sq += red[i];
      }
      const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

#pragma clang loop unroll(full)
      for (int c = 0; c < MAX_C_PART; ++c) {
        const int b_loc = c * NSG + int(sgid);
        if (b_loc < NB_PART) {
          const size_t k_local = size_t(b_start + b_loc) * 256u + size_t(lane) * 8u;
          const size_t k_rot = size_t(b_loc) * 256u + size_t(lane) * 8u;
          const uint4 xu = *(const threadgroup uint4*)(rot_s + k_rot);
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
          const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);
          const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
          const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
          const uint smask = tnx_sign_mask8(nw_off + k_local);
          float rot_v[8];
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * inv_rms)) * float(nw0[r]));
            const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * inv_rms)) * float(nw1[r]));
            rot_v[r] = (((smask >> r) & 1u) != 0u) ? -float(bf0) : float(bf0);
            rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -float(bf1) : float(bf1);
          }
          TNX_FWHT256(rot_v, 0, lane);
          vec<bfloat, 4> rb0, rb1;
          for (int r = 0; r < 4; ++r) {
            rb0[r] = bfloat(rot_v[r]);
            rb1[r] = bfloat(rot_v[4 + r]);
          }
          *(threadgroup uint4*)(rot_s + k_rot) = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));
        }
      }
      if constexpr (NSG == 1) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      float acc[ROWS_SG];
#pragma clang loop unroll(full)
      for (int rs = 0; rs < ROWS_SG; ++rs) acc[rs] = 0.0f;
#pragma clang loop unroll(full)
      for (int step = 0; step < N_PAIRS_PRE; ++step) {
        const uint k_rot = (uint(step) * 2u + half_sg) * 256u + sub * 16u;
        const threadgroup vec<bfloat, 4>* rp = (const threadgroup vec<bfloat, 4>*)(rot_s + k_rot);
        const float4 r0 = float4(rp[0]);
        const float4 r1 = float4(rp[1]);
        const float4 r2 = float4(rp[2]);
        const float4 r3 = float4(rp[3]);
#pragma clang loop unroll(full)
        for (int rs = 0; rs < ROWS_SG; ++rs) {
          const char4 c0 = as_type<char4>(wq_pre[rs][step].x), c1 = as_type<char4>(wq_pre[rs][step].y);
          const char4 c2 = as_type<char4>(wq_pre[rs][step].z), c3 = as_type<char4>(wq_pre[rs][step].w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
          const float d = metal::dot(w0, r0) + metal::dot(w1, r1) + metal::dot(w2, r2) + metal::dot(w3, r3);
          acc[rs] = metal::fma(d, ds_pre[rs][step], acc[rs]);
        }
      }
#pragma clang loop unroll(full)
      for (int rs = 0; rs < ROWS_SG; ++rs) {
        const float total = simd_sum(acc[rs]);
        if (lane == 0u) {
          down_part[(size_t(m_idx) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_base + rs)] = total;
        }
      }
    }
  } else if constexpr (DEC_V2 != 0 && MAX_C == 1 && (NB_PART % 2) == 0 && BM >= 2 && BM <= 4) {
    constexpr int MAX_HB = (8192 - BM * NSG * 4) / (BM * 512);
    constexpr int HALF_BLKS = (NB_PART <= MAX_HB) ? NB_PART : (((NB_PART % 4) == 0 && 4 <= MAX_HB) ? 4 : 2);
    constexpr int N_HCH = NB_PART / HALF_BLKS;
    constexpr int HCH_ELEMS = HALF_BLKS * 256;
    constexpr int HCH_PAIRS = HALF_BLKS / 2;
    threadgroup bfloat rot_s[BM * HCH_ELEMS] __attribute__((aligned(16)));

    uint4 x_bf[BM];
    float sum_sq[BM];
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) sum_sq[bm_i] = 0.0f;

    const int b_sg = int(sgid);
    if (b_sg < NB_STREAM) {
      const size_t k_local = size_t(b_sg) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        const int m_idx = m_base + bm_i;
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
        const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
        const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
        const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
        const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
        const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
        const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
        const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
        vec<bfloat, 4> w0, w1;
        for (int r = 0; r < 4; ++r) {
          const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
          const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
          w0[r] = bf0;
          w1[r] = bf1;
          sum_sq[bm_i] = metal::fma(float(bf0), float(bf0), sum_sq[bm_i]);
          sum_sq[bm_i] = metal::fma(float(bf1), float(bf1), sum_sq[bm_i]);
        }
        x_bf[bm_i] = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
#else
        for (int r = 0; r < 4; ++r) {
          const float v0 = float(h0[r]);
          const float v1 = float(h1[r]);
          sum_sq[bm_i] = metal::fma(v0, v0, sum_sq[bm_i]);
          sum_sq[bm_i] = metal::fma(v1, v1, sum_sq[bm_i]);
        }
        x_bf[bm_i] = hu;
#endif
      }
    }

#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      const float ss = simd_sum(sum_sq[bm_i]);
      if constexpr (NSG > 1) {
        if (lane == 0u) red[bm_i * NSG + int(sgid)] = ss;
      } else {
        sum_sq[bm_i] = ss;
      }
    }
    if constexpr (NSG > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms_v[BM];
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      float total_sq = sum_sq[bm_i];
      if constexpr (NSG > 1) {
        total_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) total_sq += red[bm_i * NSG + i];
      }
      inv_rms_v[bm_i] = metal::rsqrt(total_sq / float(HIDDEN) + eps);
    }

    if (b_sg >= b_start && b_sg < b_start + NB_PART) {
      const size_t k_local = size_t(b_sg) * 256u + size_t(lane) * 8u;
      const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);
      const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
      const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
      const uint smask = tnx_sign_mask8(nw_off + k_local);
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        const uint4 xu = x_bf[bm_i];
        const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
        const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
        const float ir = inv_rms_v[bm_i];
        float rot_v[8];
        for (int r = 0; r < 4; ++r) {
          const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
          const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
          rot_v[r] = (((smask >> r) & 1u) != 0u) ? -float(bf0) : float(bf0);
          rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -float(bf1) : float(bf1);
        }
        TNX_FWHT256(rot_v, 0, lane);
        vec<bfloat, 4> rb0, rb1;
        for (int r = 0; r < 4; ++r) {
          rb0[r] = bfloat(rot_v[r]);
          rb1[r] = bfloat(rot_v[4 + r]);
        }
        x_bf[bm_i] = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));
      }
    }

    if constexpr (ROWS_SG == 2) {
      const int n_a = rg * (2 * NSG) + int(sgid) * 2;
      const int n_b = n_a + 1;
      const device int8_t* w_row_a = down_q + size_t(n_a) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
      const device int8_t* w_row_b = w_row_a + size_t(HC * HIDDEN);
      float acc_a[BM];
      float acc_b[BM];
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        acc_a[bm_i] = 0.0f;
        acc_b[bm_i] = 0.0f;
      }
      for (int ch = 0; ch < N_HCH; ++ch) {
        if (ch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int b_ch0 = b_start + ch * HALF_BLKS;
        if (b_sg >= b_ch0 && b_sg < b_ch0 + HALF_BLKS) {
          const size_t k_rot = size_t(b_sg - b_ch0) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            *(threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot) = x_bf[bm_i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g_init = uint(b_ch0) + half_sg;
        const uint k_init = g_init * 256u + sub * 16u;
        uint4 wqa_cur = *(const device uint4*)(w_row_a + k_init);
        uint4 wqb_cur = *(const device uint4*)(w_row_b + k_init);
        float dsa_cur = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_a)];
        float dsb_cur = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_b)];
        for (int p = 0; p < HCH_PAIRS; ++p) {
          uint4 wqa_nxt = uint4(0);
          uint4 wqb_nxt = uint4(0);
          float dsa_nxt = 0.0f;
          float dsb_nxt = 0.0f;
          if (p + 1 < HCH_PAIRS) {
            const uint g_nxt = uint(b_ch0) + uint(p + 1) * 2u + half_sg;
            const uint k_nxt = g_nxt * 256u + sub * 16u;
            wqa_nxt = *(const device uint4*)(w_row_a + k_nxt);
            wqb_nxt = *(const device uint4*)(w_row_b + k_nxt);
            const size_t ds_off = (ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n_a);
            dsa_nxt = down_s[ds_off];
            dsb_nxt = down_s[ds_off + 1u];
          }
          const uint k_rot = (uint(p) * 2u + half_sg) * 256u + sub * 16u;
          {
            const char4 ca0 = as_type<char4>(wqa_cur.x), ca1 = as_type<char4>(wqa_cur.y), ca2 = as_type<char4>(wqa_cur.z), ca3 = as_type<char4>(wqa_cur.w);
            const float4 wa0 = float4(float(ca0.x), float(ca0.y), float(ca0.z), float(ca0.w));
            const float4 wa1 = float4(float(ca1.x), float(ca1.y), float(ca1.z), float(ca1.w));
            const float4 wa2 = float4(float(ca2.x), float(ca2.y), float(ca2.z), float(ca2.w));
            const float4 wa3 = float4(float(ca3.x), float(ca3.y), float(ca3.z), float(ca3.w));
#pragma clang loop unroll(full)
            for (int bm_i = 0; bm_i < BM; ++bm_i) {
              const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot);
              const uint4 rv0 = rp4[0];
              const uint4 rv1 = rp4[1];
              const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
              const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
              const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
              const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
              const float da = metal::dot(wa0, r0) + metal::dot(wa1, r1) + metal::dot(wa2, r2) + metal::dot(wa3, r3);
              acc_a[bm_i] = metal::fma(da, dsa_cur, acc_a[bm_i]);
            }
          }
          {
            const char4 cb0 = as_type<char4>(wqb_cur.x), cb1 = as_type<char4>(wqb_cur.y), cb2 = as_type<char4>(wqb_cur.z), cb3 = as_type<char4>(wqb_cur.w);
            const float4 wb0 = float4(float(cb0.x), float(cb0.y), float(cb0.z), float(cb0.w));
            const float4 wb1 = float4(float(cb1.x), float(cb1.y), float(cb1.z), float(cb1.w));
            const float4 wb2 = float4(float(cb2.x), float(cb2.y), float(cb2.z), float(cb2.w));
            const float4 wb3 = float4(float(cb3.x), float(cb3.y), float(cb3.z), float(cb3.w));
#pragma clang loop unroll(full)
            for (int bm_i = 0; bm_i < BM; ++bm_i) {
              const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot);
              const uint4 rv0 = rp4[0];
              const uint4 rv1 = rp4[1];
              const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
              const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
              const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
              const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
              const float db = metal::dot(wb0, r0) + metal::dot(wb1, r1) + metal::dot(wb2, r2) + metal::dot(wb3, r3);
              acc_b[bm_i] = metal::fma(db, dsb_cur, acc_b[bm_i]);
            }
          }
          wqa_cur = wqa_nxt;
          wqb_cur = wqb_nxt;
          dsa_cur = dsa_nxt;
          dsb_cur = dsb_nxt;
        }
      }
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        const float tota = simd_sum(acc_a[bm_i]);
        const float totb = simd_sum(acc_b[bm_i]);
        if (lane == 0u) {
          const size_t dp_off = (size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_a);
          down_part[dp_off] = tota;
          down_part[dp_off + 1u] = totb;
        }
      }
    } else if constexpr (ROWS_SG == 4) {
      const int n_base = rg * (4 * NSG) + int(sgid) * 4;
      const device int8_t* w_base = down_q + size_t(n_base) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
      const size_t row_stride = size_t(HC * HIDDEN);
      float acc[4][BM];
#pragma clang loop unroll(full)
      for (int rs = 0; rs < 4; ++rs) {
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) acc[rs][bm_i] = 0.0f;
      }
      for (int ch = 0; ch < N_HCH; ++ch) {
        if (ch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int b_ch0 = b_start + ch * HALF_BLKS;
        if (b_sg >= b_ch0 && b_sg < b_ch0 + HALF_BLKS) {
          const size_t k_rot = size_t(b_sg - b_ch0) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            *(threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot) = x_bf[bm_i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = 0; p < HCH_PAIRS; ++p) {
          const uint g_loc = uint(b_ch0) + uint(p) * 2u + half_sg;
          const uint k_loc = g_loc * 256u + sub * 16u;
          const uint k_rot = (uint(p) * 2u + half_sg) * 256u + sub * 16u;
          uint4 wq_cur = *(const device uint4*)(w_base + k_loc);
          float ds_cur = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n_base)];
#pragma clang loop unroll(full)
          for (int rs = 0; rs < 4; ++rs) {
            uint4 wq_nxt = uint4(0);
            float ds_nxt = 0.0f;
            if (rs + 1 < 4) {
              wq_nxt = *(const device uint4*)(w_base + size_t(rs + 1) * row_stride + k_loc);
              ds_nxt = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n_base + rs + 1)];
            }
            const char4 c0 = as_type<char4>(wq_cur.x), c1 = as_type<char4>(wq_cur.y), c2 = as_type<char4>(wq_cur.z), c3 = as_type<char4>(wq_cur.w);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
            const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
            const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
            const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
            for (int bm_i = 0; bm_i < BM; ++bm_i) {
              const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot);
              const uint4 rv0 = rp4[0];
              const uint4 rv1 = rp4[1];
              const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
              const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
              const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
              const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
              const float d = metal::dot(w0, r0) + metal::dot(w1, r1) + metal::dot(w2, r2) + metal::dot(w3, r3);
              acc[rs][bm_i] = metal::fma(d, ds_cur, acc[rs][bm_i]);
            }
            wq_cur = wq_nxt;
            ds_cur = ds_nxt;
          }
        }
      }
#pragma clang loop unroll(full)
      for (int rs = 0; rs < 4; ++rs) {
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const float tot = simd_sum(acc[rs][bm_i]);
          if (lane == 0u) {
            down_part[(size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_base + rs)] = tot;
          }
        }
      }
    } else {
      const int n = rg * NSG + int(sgid);
      const device int8_t* w_row = down_q + size_t(n) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
      float acc[BM];
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) acc[bm_i] = 0.0f;
      for (int ch = 0; ch < N_HCH; ++ch) {
        if (ch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int b_ch0 = b_start + ch * HALF_BLKS;
        if (b_sg >= b_ch0 && b_sg < b_ch0 + HALF_BLKS) {
          const size_t k_rot = size_t(b_sg - b_ch0) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            *(threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot) = x_bf[bm_i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g_init = uint(b_ch0) + half_sg;
        const uint k_init = g_init * 256u + sub * 16u;
        uint4 wq_cur = *(const device uint4*)(w_row + k_init);
        float ds_cur = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n)];
        for (int p = 0; p < HCH_PAIRS; ++p) {
          uint4 wq_nxt = uint4(0);
          float ds_nxt = 0.0f;
          if (p + 1 < HCH_PAIRS) {
            const uint g_nxt = uint(b_ch0) + uint(p + 1) * 2u + half_sg;
            const uint k_nxt = g_nxt * 256u + sub * 16u;
            wq_nxt = *(const device uint4*)(w_row + k_nxt);
            ds_nxt = down_s[(ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n)];
          }
          const uint k_rot = (uint(p) * 2u + half_sg) * 256u + sub * 16u;
          const char4 c0 = as_type<char4>(wq_cur.x), c1 = as_type<char4>(wq_cur.y), c2 = as_type<char4>(wq_cur.z), c3 = as_type<char4>(wq_cur.w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HCH_ELEMS) + k_rot);
            const uint4 rv0 = rp4[0];
            const uint4 rv1 = rp4[1];
            const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
            const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
            const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
            const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
            const float d = metal::dot(w0, r0) + metal::dot(w1, r1) + metal::dot(w2, r2) + metal::dot(w3, r3);
            acc[bm_i] = metal::fma(d, ds_cur, acc[bm_i]);
          }
          wq_cur = wq_nxt;
          ds_cur = ds_nxt;
        }
      }
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        const float total = simd_sum(acc[bm_i]);
        if (lane == 0u) {
          down_part[(size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n)] = total;
        }
      }
    }
  } else {
    uint4 wqa_init = uint4(0);
    uint4 wqb_init = uint4(0);
    float dsa_init = 0.0f;
    float dsb_init = 0.0f;
    const int n_a_pre = rg * (ROWS_SG * NSG) + int(sgid) * ROWS_SG;
    const device int8_t* w_row_a_pre = down_q + size_t(n_a_pre) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
    if (DEC_V2 != 0 && n_pairs > 0 && ROWS_SG <= 2) {
      const uint g_init = uint(b_start) + half_sg;
      const uint k_init = g_init * 256u + sub * 16u;
      wqa_init = *(const device uint4*)(w_row_a_pre + k_init);
      dsa_init = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_a_pre)];
      if constexpr (ROWS_SG == 2) {
        wqb_init = *(const device uint4*)(w_row_a_pre + size_t(HC * HIDDEN) + k_init);
        dsb_init = down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_a_pre + 1)];
      }
    }
    threadgroup bfloat rot_s[BM * HIDDEN_PART] __attribute__((aligned(16)));
    float sum_sq[BM];
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) sum_sq[bm_i] = 0.0f;

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const int m_idx = m_base + bm_i;
          const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
          const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
          const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
          const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
          const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
          const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
          const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
          const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
          const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
          vec<bfloat, 4> w0, w1;
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
            const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
            w0[r] = bf0;
            w1[r] = bf1;
            sum_sq[bm_i] = metal::fma(float(bf0), float(bf0), sum_sq[bm_i]);
            sum_sq[bm_i] = metal::fma(float(bf1), float(bf1), sum_sq[bm_i]);
          }
          if (b >= b_start && b < b_start + NB_PART) {
            const size_t k_rot = size_t(b - b_start) * 256u + size_t(lane) * 8u;
            *(threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
          }
#else
          for (int r = 0; r < 4; ++r) {
            const float v0 = float(h0[r]);
            const float v1 = float(h1[r]);
            sum_sq[bm_i] = metal::fma(v0, v0, sum_sq[bm_i]);
            sum_sq[bm_i] = metal::fma(v1, v1, sum_sq[bm_i]);
          }
          if (b >= b_start && b < b_start + NB_PART) {
            const size_t k_rot = size_t(b - b_start) * 256u + size_t(lane) * 8u;
            *(threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot) = hu;
          }
#endif
        }
      }
    }

#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      const float ss = simd_sum(sum_sq[bm_i]);
      if constexpr (NSG > 1) {
        if (lane == 0u) red[bm_i * NSG + int(sgid)] = ss;
      } else {
        sum_sq[bm_i] = ss;
      }
    }
    if constexpr (NSG > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms_v[BM];
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      float total_sq = sum_sq[bm_i];
      if constexpr (NSG > 1) {
        total_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) total_sq += red[bm_i * NSG + i];
      }
      inv_rms_v[bm_i] = metal::rsqrt(total_sq / float(HIDDEN) + eps);
    }

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C_PART; ++c) {
      const int b_loc = c * NSG + int(sgid);
      if (b_loc < NB_PART) {
        const size_t k_local = size_t(b_start + b_loc) * 256u + size_t(lane) * 8u;
        const size_t k_rot = size_t(b_loc) * 256u + size_t(lane) * 8u;
        const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);
        const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
        const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
        const uint smask = tnx_sign_mask8(nw_off + k_local);
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const uint4 xu = *(const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
          const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
          const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
          const float ir = inv_rms_v[bm_i];
          float rot_v[8];
          for (int r = 0; r < 4; ++r) {
            const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
            const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
            rot_v[r] = (((smask >> r) & 1u) != 0u) ? -float(bf0) : float(bf0);
            rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -float(bf1) : float(bf1);
          }
          TNX_FWHT256(rot_v, 0, lane);
          vec<bfloat, 4> rb0, rb1;
          for (int r = 0; r < 4; ++r) {
            rb0[r] = bfloat(rot_v[r]);
            rb1[r] = bfloat(rot_v[4 + r]);
          }
          *(threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot) = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));
        }
      }
    }
    if constexpr (NSG == 1) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (ROWS_SG == 2) {
      const int n_a = rg * (2 * NSG) + int(sgid) * 2;
      const int n_b = n_a + 1;
      const device int8_t* w_row_a = down_q + size_t(n_a) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
      const device int8_t* w_row_b = w_row_a + size_t(HC * HIDDEN);

      float acc_a[BM];
      float acc_b[BM];
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        acc_a[bm_i] = 0.0f;
        acc_b[bm_i] = 0.0f;
      }

      if (n_pairs > 0) {
        const uint g_init = uint(b_start) + half_sg;
        const uint k_init = g_init * 256u + sub * 16u;
        uint4 wqa_cur = (DEC_V2 != 0) ? wqa_init : *(const device uint4*)(w_row_a + k_init);
        uint4 wqb_cur = (DEC_V2 != 0) ? wqb_init : *(const device uint4*)(w_row_b + k_init);
        float dsa_cur = (DEC_V2 != 0) ? dsa_init : down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_a)];
        float dsb_cur = (DEC_V2 != 0) ? dsb_init : down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n_b)];
        for (int step = 0; step < n_pairs; ++step) {
          uint4 wqa_nxt = uint4(0);
          uint4 wqb_nxt = uint4(0);
          float dsa_nxt = 0.0f;
          float dsb_nxt = 0.0f;
          if (step + 1 < n_pairs) {
            const uint g_nxt = uint(b_start) + uint(step + 1) * 2u + half_sg;
            const uint k_nxt = g_nxt * 256u + sub * 16u;
            wqa_nxt = *(const device uint4*)(w_row_a + k_nxt);
            wqb_nxt = *(const device uint4*)(w_row_b + k_nxt);
            const size_t ds_off = (ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n_a);
            dsa_nxt = down_s[ds_off];
            dsb_nxt = down_s[ds_off + 1u];
          }
          const uint k_rot = (uint(step) * 2u + half_sg) * 256u + sub * 16u;
          if constexpr (BM >= 4) {
            {
              const char4 ca0 = as_type<char4>(wqa_cur.x), ca1 = as_type<char4>(wqa_cur.y), ca2 = as_type<char4>(wqa_cur.z), ca3 = as_type<char4>(wqa_cur.w);
              const float4 wa0 = float4(float(ca0.x), float(ca0.y), float(ca0.z), float(ca0.w));
              const float4 wa1 = float4(float(ca1.x), float(ca1.y), float(ca1.z), float(ca1.w));
              const float4 wa2 = float4(float(ca2.x), float(ca2.y), float(ca2.z), float(ca2.w));
              const float4 wa3 = float4(float(ca3.x), float(ca3.y), float(ca3.z), float(ca3.w));
#pragma clang loop unroll(full)
              for (int bm_i = 0; bm_i < BM; ++bm_i) {
                const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
                const uint4 rv0 = rp4[0];
                const uint4 rv1 = rp4[1];
                const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
                const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
                const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
                const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
                const float da = metal::dot(wa0, r0) + metal::dot(wa1, r1) + metal::dot(wa2, r2) + metal::dot(wa3, r3);
                acc_a[bm_i] = metal::fma(da, dsa_cur, acc_a[bm_i]);
              }
            }
            {
              const char4 cb0 = as_type<char4>(wqb_cur.x), cb1 = as_type<char4>(wqb_cur.y), cb2 = as_type<char4>(wqb_cur.z), cb3 = as_type<char4>(wqb_cur.w);
              const float4 wb0 = float4(float(cb0.x), float(cb0.y), float(cb0.z), float(cb0.w));
              const float4 wb1 = float4(float(cb1.x), float(cb1.y), float(cb1.z), float(cb1.w));
              const float4 wb2 = float4(float(cb2.x), float(cb2.y), float(cb2.z), float(cb2.w));
              const float4 wb3 = float4(float(cb3.x), float(cb3.y), float(cb3.z), float(cb3.w));
#pragma clang loop unroll(full)
              for (int bm_i = 0; bm_i < BM; ++bm_i) {
                const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
                const uint4 rv0 = rp4[0];
                const uint4 rv1 = rp4[1];
                const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
                const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
                const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
                const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
                const float db = metal::dot(wb0, r0) + metal::dot(wb1, r1) + metal::dot(wb2, r2) + metal::dot(wb3, r3);
                acc_b[bm_i] = metal::fma(db, dsb_cur, acc_b[bm_i]);
              }
            }
          } else {
            const char4 ca0 = as_type<char4>(wqa_cur.x), ca1 = as_type<char4>(wqa_cur.y), ca2 = as_type<char4>(wqa_cur.z), ca3 = as_type<char4>(wqa_cur.w);
            const char4 cb0 = as_type<char4>(wqb_cur.x), cb1 = as_type<char4>(wqb_cur.y), cb2 = as_type<char4>(wqb_cur.z), cb3 = as_type<char4>(wqb_cur.w);
            const float4 wa0 = float4(float(ca0.x), float(ca0.y), float(ca0.z), float(ca0.w));
            const float4 wa1 = float4(float(ca1.x), float(ca1.y), float(ca1.z), float(ca1.w));
            const float4 wa2 = float4(float(ca2.x), float(ca2.y), float(ca2.z), float(ca2.w));
            const float4 wa3 = float4(float(ca3.x), float(ca3.y), float(ca3.z), float(ca3.w));
            const float4 wb0 = float4(float(cb0.x), float(cb0.y), float(cb0.z), float(cb0.w));
            const float4 wb1 = float4(float(cb1.x), float(cb1.y), float(cb1.z), float(cb1.w));
            const float4 wb2 = float4(float(cb2.x), float(cb2.y), float(cb2.z), float(cb2.w));
            const float4 wb3 = float4(float(cb3.x), float(cb3.y), float(cb3.z), float(cb3.w));
#pragma clang loop unroll(full)
            for (int bm_i = 0; bm_i < BM; ++bm_i) {
              const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
              const uint4 rv0 = rp4[0];
              const uint4 rv1 = rp4[1];
              const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
              const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
              const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
              const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
              const float da = metal::dot(wa0, r0) + metal::dot(wa1, r1) + metal::dot(wa2, r2) + metal::dot(wa3, r3);
              const float db = metal::dot(wb0, r0) + metal::dot(wb1, r1) + metal::dot(wb2, r2) + metal::dot(wb3, r3);
              acc_a[bm_i] = metal::fma(da, dsa_cur, acc_a[bm_i]);
              acc_b[bm_i] = metal::fma(db, dsb_cur, acc_b[bm_i]);
            }
          }
          wqa_cur = wqa_nxt;
          wqb_cur = wqb_nxt;
          dsa_cur = dsa_nxt;
          dsb_cur = dsb_nxt;
        }
      }
      if ((NB_PART & 1) != 0 && half_sg == 0u) {
        const uint g_loc = uint(b_start + n_pairs * 2);
        const uint k_loc = g_loc * 256u + sub * 16u;
        const uint k_rot = uint(n_pairs * 2) * 256u + sub * 16u;
        const uint4 wqa = *(const device uint4*)(w_row_a + k_loc);
        const uint4 wqb = *(const device uint4*)(w_row_b + k_loc);
        const char4 ca0 = as_type<char4>(wqa.x), ca1 = as_type<char4>(wqa.y), ca2 = as_type<char4>(wqa.z), ca3 = as_type<char4>(wqa.w);
        const char4 cb0 = as_type<char4>(wqb.x), cb1 = as_type<char4>(wqb.y), cb2 = as_type<char4>(wqb.z), cb3 = as_type<char4>(wqb.w);
        const float4 wa0 = float4(float(ca0.x), float(ca0.y), float(ca0.z), float(ca0.w));
        const float4 wa1 = float4(float(ca1.x), float(ca1.y), float(ca1.z), float(ca1.w));
        const float4 wa2 = float4(float(ca2.x), float(ca2.y), float(ca2.z), float(ca2.w));
        const float4 wa3 = float4(float(ca3.x), float(ca3.y), float(ca3.z), float(ca3.w));
        const float4 wb0 = float4(float(cb0.x), float(cb0.y), float(cb0.z), float(cb0.w));
        const float4 wb1 = float4(float(cb1.x), float(cb1.y), float(cb1.z), float(cb1.w));
        const float4 wb2 = float4(float(cb2.x), float(cb2.y), float(cb2.z), float(cb2.w));
        const float4 wb3 = float4(float(cb3.x), float(cb3.y), float(cb3.z), float(cb3.w));
        const size_t ds_off = (ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n_a);
        const float dsa = down_s[ds_off];
        const float dsb = down_s[ds_off + 1u];
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const threadgroup vec<bfloat, 4>* rp = (const threadgroup vec<bfloat, 4>*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
          const float4 r0 = float4(rp[0]);
          const float4 r1 = float4(rp[1]);
          const float4 r2 = float4(rp[2]);
          const float4 r3 = float4(rp[3]);
          const float da = metal::dot(wa0, r0) + metal::dot(wa1, r1) + metal::dot(wa2, r2) + metal::dot(wa3, r3);
          const float db = metal::dot(wb0, r0) + metal::dot(wb1, r1) + metal::dot(wb2, r2) + metal::dot(wb3, r3);
          acc_a[bm_i] = metal::fma(da, dsa, acc_a[bm_i]);
          acc_b[bm_i] = metal::fma(db, dsb, acc_b[bm_i]);
        }
      }
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        const float tota = simd_sum(acc_a[bm_i]);
        const float totb = simd_sum(acc_b[bm_i]);
        if (lane == 0u) {
          const size_t dp_off = (size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_a);
          down_part[dp_off] = tota;
          down_part[dp_off + 1u] = totb;
        }
      }
    } else if constexpr (ROWS_SG == 4) {
      const int n_base = rg * (4 * NSG) + int(sgid) * 4;
      const device int8_t* w_base = down_q + size_t(n_base) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);
      const size_t row_stride = size_t(HC * HIDDEN);
      float acc[4][BM];
#pragma clang loop unroll(full)
      for (int rs = 0; rs < 4; ++rs) {
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) acc[rs][bm_i] = 0.0f;
      }
      for (int step = 0; step < n_pairs; ++step) {
        const uint g_loc = uint(b_start) + uint(step) * 2u + half_sg;
        const uint k_loc = g_loc * 256u + sub * 16u;
        const uint k_rot = (uint(step) * 2u + half_sg) * 256u + sub * 16u;
        uint4 wq_r[4];
        float ds_r[4];
#pragma clang loop unroll(full)
        for (int rs = 0; rs < 4; ++rs) {
          wq_r[rs] = *(const device uint4*)(w_base + size_t(rs) * row_stride + k_loc);
          ds_r[rs] = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n_base + rs)];
        }
#pragma clang loop unroll(full)
        for (int rs = 0; rs < 4; ++rs) {
          const char4 c0 = as_type<char4>(wq_r[rs].x), c1 = as_type<char4>(wq_r[rs].y), c2 = as_type<char4>(wq_r[rs].z), c3 = as_type<char4>(wq_r[rs].w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
            const uint4 rv0 = rp4[0];
            const uint4 rv1 = rp4[1];
            const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
            const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
            const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
            const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
            const float d = metal::dot(w0, r0) + metal::dot(w1, r1) + metal::dot(w2, r2) + metal::dot(w3, r3);
            acc[rs][bm_i] = metal::fma(d, ds_r[rs], acc[rs][bm_i]);
          }
        }
      }
      if ((NB_PART & 1) != 0 && half_sg == 0u) {
        const uint g_loc = uint(b_start + n_pairs * 2);
        const uint k_loc = g_loc * 256u + sub * 16u;
        const uint k_rot = uint(n_pairs * 2) * 256u + sub * 16u;
        for (int rs = 0; rs < 4; ++rs) {
          const uint4 wq = *(const device uint4*)(w_base + size_t(rs) * row_stride + k_loc);
          const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y), c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
          const float ds = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n_base + rs)];
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            const threadgroup vec<bfloat, 4>* rp = (const threadgroup vec<bfloat, 4>*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
            const float d = metal::dot(w0, float4(rp[0])) + metal::dot(w1, float4(rp[1])) + metal::dot(w2, float4(rp[2])) + metal::dot(w3, float4(rp[3]));
            acc[rs][bm_i] = metal::fma(d, ds, acc[rs][bm_i]);
          }
        }
      }
#pragma clang loop unroll(full)
      for (int rs = 0; rs < 4; ++rs) {
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const float tot = simd_sum(acc[rs][bm_i]);
          if (lane == 0u) {
            down_part[(size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n_base + rs)] = tot;
          }
        }
      }
    } else {
      const int n = rg * NSG + int(sgid);
      const device int8_t* w_row = down_q + size_t(n) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);

      float acc[BM];
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) acc[bm_i] = 0.0f;

      if (n_pairs > 0) {
        const uint g_init = uint(b_start) + half_sg;
        const uint k_init = g_init * 256u + sub * 16u;
        uint4 wq_cur = (DEC_V2 != 0) ? wqa_init : *(const device uint4*)(w_row + k_init);
        float ds_cur = (DEC_V2 != 0) ? dsa_init : down_s[(ds_base + size_t(g_init)) * size_t(N_DOWN) + size_t(n)];
        for (int step = 0; step < n_pairs; ++step) {
          uint4 wq_nxt = uint4(0);
          float ds_nxt = 0.0f;
          if (step + 1 < n_pairs) {
            const uint g_nxt = uint(b_start) + uint(step + 1) * 2u + half_sg;
            const uint k_nxt = g_nxt * 256u + sub * 16u;
            wq_nxt = *(const device uint4*)(w_row + k_nxt);
            ds_nxt = down_s[(ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n)];
          }
          const uint k_rot = (uint(step) * 2u + half_sg) * 256u + sub * 16u;
          const char4 c0 = as_type<char4>(wq_cur.x), c1 = as_type<char4>(wq_cur.y), c2 = as_type<char4>(wq_cur.z), c3 = as_type<char4>(wq_cur.w);
          const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
          const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
          const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
          const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
          for (int bm_i = 0; bm_i < BM; ++bm_i) {
            const threadgroup uint4* rp4 = (const threadgroup uint4*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
            const uint4 rv0 = rp4[0];
            const uint4 rv1 = rp4[1];
            const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
            const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
            const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
            const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
            const float d = metal::dot(w0, r0) + metal::dot(w1, r1) + metal::dot(w2, r2) + metal::dot(w3, r3);
            acc[bm_i] = metal::fma(d, ds_cur, acc[bm_i]);
          }
          wq_cur = wq_nxt;
          ds_cur = ds_nxt;
        }
      }
      if ((NB_PART & 1) != 0 && half_sg == 0u) {
        const uint g_loc = uint(b_start + n_pairs * 2);
        const uint k_loc = g_loc * 256u + sub * 16u;
        const uint k_rot = uint(n_pairs * 2) * 256u + sub * 16u;
        const uint4 wq = *(const device uint4*)(w_row + k_loc);
        const char4 c0 = as_type<char4>(wq.x), c1 = as_type<char4>(wq.y), c2 = as_type<char4>(wq.z), c3 = as_type<char4>(wq.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
        const float ds = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n)];
#pragma clang loop unroll(full)
        for (int bm_i = 0; bm_i < BM; ++bm_i) {
          const threadgroup vec<bfloat, 4>* rp = (const threadgroup vec<bfloat, 4>*)(rot_s + size_t(bm_i) * size_t(HIDDEN_PART) + k_rot);
          const float d =
              metal::dot(w0, float4(rp[0])) + metal::dot(w1, float4(rp[1])) +
              metal::dot(w2, float4(rp[2])) + metal::dot(w3, float4(rp[3]));
          acc[bm_i] = metal::fma(d, ds, acc[bm_i]);
        }
      }
#pragma clang loop unroll(full)
      for (int bm_i = 0; bm_i < BM; ++bm_i) {
        const float total = simd_sum(acc[bm_i]);
        if (lane == 0u) {
          down_part[(size_t(m_base + bm_i) * dp_stride + dp_slot) * size_t(N_DOWN) + size_t(n)] = total;
        }
      }
    }
  }
} else {
  // Dedicated 1 TG per stream for h_next, n4, and inj_part (packed bfloat registers, low-register batched path).
  constexpr int BS = (BM <= 4) ? BM : 4;
  threadgroup float red_inj[BS * NSG * HC];
  for (int mb = 0; mb < BM; mb += BS) {
    if (mb > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int bs_live = min(BS, BM - mb);
    uint4 x_bf[BS][MAX_C];
    float sum_sq[BS];
#pragma clang loop unroll(full)
    for (int bi = 0; bi < BS; ++bi) sum_sq[bi] = 0.0f;

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#pragma clang loop unroll(full)
        for (int bi = 0; bi < BS; ++bi) {
          if (bi < bs_live) {
            const int m_idx = m_base + mb + bi;
            const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
            const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
            const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
            const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
            const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
            const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
            const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
            const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
            const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
            vec<bfloat, 4> w0, w1;
            for (int r = 0; r < 4; ++r) {
              const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
              const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
              w0[r] = bf0;
              w1[r] = bf1;
              sum_sq[bi] = metal::fma(float(bf0), float(bf0), sum_sq[bi]);
              sum_sq[bi] = metal::fma(float(bf1), float(bf1), sum_sq[bi]);
            }
            const uint4 wu = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
            *(device uint4*)(h_next + stream_off + k_local) = wu;
            x_bf[bi][c] = wu;
#else
            for (int r = 0; r < 4; ++r) {
              const float v0 = float(h0[r]);
              const float v1 = float(h1[r]);
              sum_sq[bi] = metal::fma(v0, v0, sum_sq[bi]);
              sum_sq[bi] = metal::fma(v1, v1, sum_sq[bi]);
            }
            x_bf[bi][c] = hu;
#endif
          }
        }
      }
    }
#pragma clang loop unroll(full)
    for (int bi = 0; bi < BS; ++bi) {
      const float ss = simd_sum(sum_sq[bi]);
      if (lane == 0u) red[bi * NSG + int(sgid)] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms_v[BS];
#pragma clang loop unroll(full)
    for (int bi = 0; bi < BS; ++bi) {
      float total_sq = 0.0f;
#pragma clang loop unroll(full)
      for (int i = 0; i < NSG; ++i) total_sq += red[bi * NSG + i];
      inv_rms_v[bi] = metal::rsqrt(total_sq / float(HIDDEN) + eps);
    }

    float inj_acc[BS][HC];
#pragma clang loop unroll(full)
    for (int bi = 0; bi < BS; ++bi) {
#pragma clang loop unroll(full)
      for (int o = 0; o < HC; ++o) inj_acc[bi][o] = 0.0f;
    }

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);
        const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
        const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
        vec<bfloat, 4> wr0[4], wr1[4];
        if (WITH_INJ != 0 && HC == 4) {
          const device uint4* iw4 = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
          const uint4 iv0 = iw4[0];
          const uint4 iv1 = iw4[1];
          const uint4 iv2 = iw4[2];
          const uint4 iv3 = iw4[3];
          wr0[0] = as_type<vec<bfloat, 4>>(iv0.xy);
          wr0[1] = as_type<vec<bfloat, 4>>(iv0.zw);
          wr0[2] = as_type<vec<bfloat, 4>>(iv1.xy);
          wr0[3] = as_type<vec<bfloat, 4>>(iv1.zw);
          wr1[0] = as_type<vec<bfloat, 4>>(iv2.xy);
          wr1[1] = as_type<vec<bfloat, 4>>(iv2.zw);
          wr1[2] = as_type<vec<bfloat, 4>>(iv3.xy);
          wr1[3] = as_type<vec<bfloat, 4>>(iv3.zw);
        }
#pragma clang loop unroll(full)
        for (int bi = 0; bi < BS; ++bi) {
          if (bi < bs_live) {
            const int m_idx = m_base + mb + bi;
            const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
            const uint4 xu = x_bf[bi][c];
            const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
            const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
            const float ir = inv_rms_v[bi];
            vec<bfloat, 4> out0, out1;
            for (int r = 0; r < 4; ++r) {
              const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * ir)) * float(nw0[r]));
              const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * ir)) * float(nw1[r]));
              out0[r] = bf0;
              out1[r] = bf1;
              if (WITH_INJ != 0) {
                if constexpr (HC == 4) {
                  float4 ia = float4(inj_acc[bi][0], inj_acc[bi][1], inj_acc[bi][2], inj_acc[bi][3]);
                  ia = metal::fma(float4(float(bf0)), float4(wr0[r]), ia);
                  ia = metal::fma(float4(float(bf1)), float4(wr1[r]), ia);
                  inj_acc[bi][0] = ia[0];
                  inj_acc[bi][1] = ia[1];
                  inj_acc[bi][2] = ia[2];
                  inj_acc[bi][3] = ia[3];
                } else {
                  const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
                  const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
                  for (int o = 0; o < HC; ++o) {
                    inj_acc[bi][o] = metal::fma(float(bf0), float(inj_w[w0_row + size_t(o)]), inj_acc[bi][o]);
                    inj_acc[bi][o] = metal::fma(float(bf1), float(inj_w[w1_row + size_t(o)]), inj_acc[bi][o]);
                  }
                }
              }
            }
            *(device uint4*)(n4 + stream_off + k_local) = uint4(as_type<uint2>(out0), as_type<uint2>(out1));
          }
        }
      }
    }

    if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
      for (int bi = 0; bi < BS; ++bi) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) {
          const float ss = simd_sum(inj_acc[bi][o]);
          if (lane == 0u) red_inj[(bi * NSG + int(sgid)) * HC + o] = ss;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(bs_live * HC)) {
        const int bi = int(tid) / HC;
        const int o = int(tid) % HC;
        float tot = 0.0f;
#pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) tot += red_inj[(bi * NSG + g) * HC + o];
        inj_part[(size_t(m_base + mb + bi) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)] = tot;
      }
    } else if (tid < uint(bs_live * HC)) {
      const int bi = int(tid) / HC;
      const int o = int(tid) % HC;
      inj_part[(size_t(m_base + mb + bi) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)] = 0.0f;
    }
  }
}
}

#elif HC_MODE == 9

// 2-Launch BF16 HC Launch 1: optional deferred hcWrite + per-stream RMSNorm * norm_w
// + down_w [HC*HIDDEN, N_DOWN] bf16 matmul partials -> down_part [M, HC, N_DOWN] f32 + inj_part [M, HC, HC] f32.
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HIDDEN must be 256..4096 multiple of 256");
static_assert(HC >= 1 && HC <= 8, "HC");
static_assert(N_DOWN >= 16 && (N_DOWN % 16) == 0, "N_DOWN");

constexpr int NSG = 8;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int K_PER_HALF = HIDDEN / (NSG * 2);
static_assert((K_PER_HALF % 4) == 0, "K_PER_HALF");

const int n_blocks = N_DOWN / 16;
const int g_x = int(threadgroup_position_in_grid.x);
const int s_idx = g_x / n_blocks;
const int n_blk = g_x % n_blocks;
if (s_idx >= HC) return;

const int n0 = n_blk * 16;
const int m_idx = int(threadgroup_position_in_grid.y);
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const float eps = as_type<float>(uint(EPS_BITS));

const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
#endif

threadgroup bfloat n4_tg[HIDDEN];
threadgroup float red[NSG];
threadgroup float red_inj[NSG * HC];
threadgroup float sg_part[NSG * 2 * 16];

float x_reg[NB_STREAM * 8];
float sum_sq = 0.0f;
#pragma clang loop unroll(full)
for (int c = 0; c < NB_STREAM; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> h0 = *(const device vec<bfloat, 4>*)(h_in + stream_off + k_local);
    const vec<bfloat, 4> h1 = *(const device vec<bfloat, 4>*)(h_in + stream_off + k_local + 4u);
#if HC_WITH_WRITE != 0
    const vec<bfloat, 4> p0 = *(const device vec<bfloat, 4>*)(prev_out + out_off + k_local);
    const vec<bfloat, 4> p1 = *(const device vec<bfloat, 4>*)(prev_out + out_off + k_local + 4u);
    vec<bfloat, 4> w0, w1;
    for (int r = 0; r < 4; ++r) {
      const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
      const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
      w0[r] = bf0;
      w1[r] = bf1;
      x_reg[c * 8 + r] = float(bf0);
      x_reg[c * 8 + 4 + r] = float(bf1);
      sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
      sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
    }
    if (n_blk == 0) {
      *(device vec<bfloat, 4>*)(h_next + stream_off + k_local) = w0;
      *(device vec<bfloat, 4>*)(h_next + stream_off + k_local + 4u) = w1;
    }
#else
    for (int r = 0; r < 4; ++r) {
      const float v0 = float(h0[r]);
      const float v1 = float(h1[r]);
      x_reg[c * 8 + r] = v0;
      x_reg[c * 8 + 4 + r] = v1;
      sum_sq = metal::fma(v0, v0, sum_sq);
      sum_sq = metal::fma(v1, v1, sum_sq);
    }
#endif
  }
}

const float s_sq = simd_sum(sum_sq);
if (lane == 0u) red[sgid] = s_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_sq = 0.0f;
#pragma clang loop unroll(full)
for (int g = 0; g < NSG; ++g) tot_sq += red[g];
const float inv_rms = metal::rsqrt(tot_sq / float(HIDDEN) + eps);

float inj_acc[HC];
#pragma clang loop unroll(full)
for (int o = 0; o < HC; ++o) inj_acc[o] = 0.0f;

#pragma clang loop unroll(full)
for (int c = 0; c < NB_STREAM; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> nw0 = *(const device vec<bfloat, 4>*)(norm_w + nw_off + k_local);
    const vec<bfloat, 4> nw1 = *(const device vec<bfloat, 4>*)(norm_w + nw_off + k_local + 4u);
    vec<bfloat, 4> out0, out1;
    for (int r = 0; r < 4; ++r) {
      const bfloat bf0 = bfloat(float(bfloat(x_reg[c * 8 + r] * inv_rms)) * float(nw0[r]));
      const bfloat bf1 = bfloat(float(bfloat(x_reg[c * 8 + 4 + r] * inv_rms)) * float(nw1[r]));
      out0[r] = bf0;
      out1[r] = bf1;
      n4_tg[k_local + size_t(r)] = bf0;
      n4_tg[k_local + 4u + size_t(r)] = bf1;
      if (WITH_INJ != 0 && n_blk == 0) {
        const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
        const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
        for (int o = 0; o < HC; ++o) {
          inj_acc[o] = metal::fma(float(bf0), float(inj_w[w0_row + size_t(o)]), inj_acc[o]);
          inj_acc[o] = metal::fma(float(bf1), float(inj_w[w1_row + size_t(o)]), inj_acc[o]);
        }
      }
    }
    if (n_blk == 0) {
      *(device vec<bfloat, 4>*)(n4 + stream_off + k_local) = out0;
      *(device vec<bfloat, 4>*)(n4 + stream_off + k_local + 4u) = out1;
    }
  }
}

if (WITH_INJ != 0 && n_blk == 0) {
#pragma clang loop unroll(full)
  for (int o = 0; o < HC; ++o) {
    const float ss = simd_sum(inj_acc[o]);
    if (lane == 0u) red_inj[int(sgid) * HC + o] = ss;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (n_blk == 0 && tid < uint(HC)) {
  if (WITH_INJ != 0) {
    const int o = int(tid);
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) tot += red_inj[g * HC + o];
    inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)] = tot;
  } else {
    inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + tid] = 0.0f;
  }
}

const uint half_sg = lane >> 4;
const uint col16 = lane & 15u;
const uint slot_k = sgid * 2u + half_sg;
const int n = n0 + int(col16);
const device bfloat* dw_col = down_w + size_t(s_idx) * size_t(HIDDEN) * size_t(N_DOWN) + size_t(n);
const int k_start = int(slot_k) * K_PER_HALF;
const int k_end = k_start + K_PER_HALF;
float acc = 0.0f;
for (int k = k_start; k < k_end; k += 4) {
  const float d0 = float(dw_col[size_t(k) * size_t(N_DOWN)]);
  const float d1 = float(dw_col[size_t(k + 1) * size_t(N_DOWN)]);
  const float d2 = float(dw_col[size_t(k + 2) * size_t(N_DOWN)]);
  const float d3 = float(dw_col[size_t(k + 3) * size_t(N_DOWN)]);
  acc = metal::fma(float(n4_tg[k + 0]), d0, acc);
  acc = metal::fma(float(n4_tg[k + 1]), d1, acc);
  acc = metal::fma(float(n4_tg[k + 2]), d2, acc);
  acc = metal::fma(float(n4_tg[k + 3]), d3, acc);
}
sg_part[int(slot_k) * 16 + int(col16)] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sgid == 0u && lane < 16u) {
  float sum = 0.0f;
#pragma clang loop unroll(full)
  for (int g = 0; g < NSG * 2; ++g) sum += sg_part[g * 16 + int(col16)];
  down_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(N_DOWN) + size_t(n)] = sum;
}

#elif HC_MODE == 10

// 2-Launch BF16 HC Launch 2: reduce down_part -> SiLU(act) -> up_w [N_DOWN, HC*HIDDEN] bf16 -> sigmoid*n4 + mean_hc.
static_assert(HC >= 1 && HC <= 8 && (N_DOWN % 4) == 0 && (HIDDEN % 32) == 0, "invalid bf16HcSiluUpMix dims");

const uint tid = thread_position_in_threadgroup.x;
const int m_idx = int(threadgroup_position_in_grid.y);
const int col0 = int(threadgroup_position_in_grid.x) * 32;

threadgroup float act_tg[N_DOWN];
threadgroup float mix_tg[4 * 32];

for (int i = int(tid); i < N_DOWN; i += 128) {
  float sum = 0.0f;
#pragma clang loop unroll(full)
  for (int s = 0; s < HC; ++s) {
    sum += down_part[(size_t(m_idx) * size_t(HC) + size_t(s)) * size_t(N_DOWN) + size_t(i)];
  }
  const float v = float(bfloat(sum));
  act_tg[i] = float(bfloat(v / (1.0f + metal::exp(-v))));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint c = tid & 31u;
const uint sg_row = tid >> 5;
const int col = col0 + int(c);
const size_t stride_k = size_t(HC * HIDDEN);

float s_acc = 0.0f;
for (int s = int(sg_row); s < HC; s += 4) {
  const size_t uw_s_off = size_t(s) * size_t(HIDDEN) + size_t(col);
  float acc = 0.0f;
  for (int k = 0; k < N_DOWN; k += 4) {
    acc = metal::fma(act_tg[k + 0], float(up_w[size_t(k + 0) * stride_k + uw_s_off]), acc);
    acc = metal::fma(act_tg[k + 1], float(up_w[size_t(k + 1) * stride_k + uw_s_off]), acc);
    acc = metal::fma(act_tg[k + 2], float(up_w[size_t(k + 2) * stride_k + uw_s_off]), acc);
    acc = metal::fma(act_tg[k + 3], float(up_w[size_t(k + 3) * stride_k + uw_s_off]), acc);
  }
  const float sig = 1.0f / (1.0f + metal::exp(-acc));
  const float n_elem = float(n4[(size_t(m_idx) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(col)]);
  s_acc = metal::fma(sig, n_elem, s_acc);
}
mix_tg[int(sg_row) * 32 + int(c)] = s_acc;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 32u) {
  const float tot = mix_tg[int(c)] + mix_tg[32 + int(c)] + mix_tg[64 + int(c)] + mix_tg[96 + int(c)];
  mixed[size_t(m_idx) * size_t(HIDDEN) + size_t(col)] = bfloat(tot / float(HC));
}

#if HC_WITH_INJ_REDUCE != 0
if (threadgroup_position_in_grid.x == 0u && tid < uint(HC)) {
  const int o = int(tid);
  float tot = 0.0f;
#pragma clang loop unroll(full)
  for (int s_idx = 0; s_idx < HC; ++s_idx) {
    tot += inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)];
  }
  const float raw_bf = float(bfloat(tot));
  inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(2.0f / (1.0f + metal::exp(-raw_bf)));
}
#endif

#elif HC_MODE == 11

// Split HC L2 Stage 1 (1-TG, 0-barrier): sum optional down_part + SiLU + H=256 FWHT -> act_rot [M, 256] bf16
// + optional inj_part -> inj [1, M, HC, 1] bf16.
#ifndef HC_WITH_INJ_REDUCE
#define HC_WITH_INJ_REDUCE 0
#endif
#ifndef HC_SUM_PARTIALS
#define HC_SUM_PARTIALS 0
#endif
static_assert(HC >= 1 && HC <= 8, "HC");
static_assert(M_ROWS >= 1 && M_ROWS <= 64, "M_ROWS must be 1..64");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

for (int m_row = int(sgid); m_row < M_ROWS; m_row += 8) {
  float act[8];
#if HC_SUM_PARTIALS != 0
  float4 dp0 = float4(0.0f);
  float4 dp1 = float4(0.0f);
  const int n_parts = down_part_shape[1];
  for (int s_i = 0; s_i < n_parts; ++s_i) {
    const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
    dp0 += *(const device float4*)(down_part + dp_off);
    dp1 += *(const device float4*)(down_part + dp_off + 4u);
  }
  const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
  const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
  const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
  const uint4 du = *(const device uint4*)(down_out + down_off);
  const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
  const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
  const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
  for (int r = 0; r < 4; ++r) {
    const float a0 = float(d0_v[r]);
    const float a1 = float(d1_v[r]);
    const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
    const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
    act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
    act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
  }
  TNX_FWHT256(act, 0, lane);
  const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
  const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
  *(device uint4*)(act_rot + size_t(m_row) * 256u + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
}

#if HC_WITH_INJ_REDUCE != 0
for (uint idx = tid; idx < uint(M_ROWS * HC); idx += 256u) {
  const int m_row = int(idx) / HC;
  const int o = int(idx) % HC;
  float tot = 0.0f;
#pragma clang loop unroll(full)
  for (int s_idx = 0; s_idx < HC; ++s_idx) {
    tot += inj_part[(size_t(m_row) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)];
  }
  const float raw_bf = float(bfloat(tot));
  inj[size_t(m_row) * size_t(HC) + size_t(o)] = bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf)));
}
#endif

#elif HC_MODE == 12

// Split HC L2 Stage 2 (0-barrier, 0-TG-SRAM coalesced GEMV):
// Reads act_rot [M, 256] bf16 (L1-cached across all TGs) + contiguous up_q [HIDDEN, 4, 256] (when UP_JHS != 0)
// + up_s + n4 -> mixed [1, M, HIDDEN] bf16.
static_assert(HC == 4 && (HIDDEN % 16) == 0, "HC_MODE 12 requires HC==4 and HIDDEN divisible by 16");
static_assert(NSG == 2 || NSG == 4 || NSG == 8, "NSG must be 2, 4, or 8");
static_assert(COL_SG == 1 || COL_SG == 2, "COL_SG must be 1 or 2");
static_assert(BM >= 1 && BM <= 8, "BM must be 1..8");

const int m_base = int(threadgroup_position_in_grid.y) * BM;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

if constexpr (DEC_V2 != 0 && COL_SG == 1) {
  const uint part = lane & 7u;
  const uint h = lane >> 3;
  const uint j = threadgroup_position_in_grid.x * uint(NSG) + sgid;
  const size_t wrow = (UP_JHS != 0) ? (size_t(j) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j));
  const device uint4* wq4 = (const device uint4*)(up_q + wrow * 256u);
  uint4 wv[2];
  wv[0] = wq4[0 * 8 + part];
  wv[1] = wq4[1 * 8 + part];

  float acc_v[BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) acc_v[r] = 0.0f;

#pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i) {
    const uint k0 = uint(i) * 128u + part * 16u;
    const char4 c0 = as_type<char4>(wv[i].x);
    const char4 c1 = as_type<char4>(wv[i].y);
    const char4 c2 = as_type<char4>(wv[i].z);
    const char4 c3 = as_type<char4>(wv[i].w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
    for (int r = 0; r < BM; ++r) {
      const device uint4* ap4 = (const device uint4*)(act_rot + size_t(m_base + r) * 256u + k0);
      const uint4 av0 = ap4[0];
      const uint4 av1 = ap4[1];
      const float4 a0 = float4(as_type<vec<bfloat, 4>>(av0.xy));
      const float4 a1 = float4(as_type<vec<bfloat, 4>>(av0.zw));
      const float4 a2 = float4(as_type<vec<bfloat, 4>>(av1.xy));
      const float4 a3 = float4(as_type<vec<bfloat, 4>>(av1.zw));
      acc_v[r] += metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
    }
  }

  const float up_sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    float a = acc_v[r];
    a += simd_shuffle_xor(a, ushort(1));
    a += simd_shuffle_xor(a, ushort(2));
    a += simd_shuffle_xor(a, ushort(4));
    float mv = 0.0f;
    if (part == 0u) {
      const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
      const float xnv_r = float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j)]);
      mv = sig * xnv_r;
    }
    mv += simd_shuffle_xor(mv, ushort(8));
    mv += simd_shuffle_xor(mv, ushort(16));
    if (lane == 0u) {
      mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mv * 0.25f);
    }
  }
  return;
}

const uint part = lane & 3u;
const uint h = (lane >> 2) & 3u;
const uint cl = lane >> 4;
const uint j = threadgroup_position_in_grid.x * uint(NSG * 2) + sgid * 2u + cl;
const size_t wrow = (UP_JHS != 0) ? (size_t(j) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j));

const device uint4* wq4 = (const device uint4*)(up_q + wrow * 256u);
uint4 wv[4];
wv[0] = wq4[0 * 4 + part];
wv[1] = wq4[1 * 4 + part];
wv[2] = wq4[2 * 4 + part];
wv[3] = wq4[3 * 4 + part];
const float up_sc = float(up_s[wrow]);
float xnv[BM];
#pragma clang loop unroll(full)
for (int r = 0; r < BM; ++r) {
  xnv[r] = float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j)]);
}

float acc_v[BM];
#pragma clang loop unroll(full)
for (int r = 0; r < BM; ++r) acc_v[r] = 0.0f;

#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
  const uint k0 = uint(i) * 64u + part * 16u;
  const char4 c0 = as_type<char4>(wv[i].x);
  const char4 c1 = as_type<char4>(wv[i].y);
  const char4 c2 = as_type<char4>(wv[i].z);
  const char4 c3 = as_type<char4>(wv[i].w);
  const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
  const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
  const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
  const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    const device vec<bfloat, 4>* ap = (const device vec<bfloat, 4>*)(act_rot + size_t(m_base + r) * 256u + k0);
    const float4 a0 = float4(ap[0]);
    const float4 a1 = float4(ap[1]);
    const float4 a2 = float4(ap[2]);
    const float4 a3 = float4(ap[3]);
    acc_v[r] += metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
  }
}

#pragma clang loop unroll(full)
for (int r = 0; r < BM; ++r) {
  float a = acc_v[r];
  a += simd_shuffle_xor(a, ushort(1));
  a += simd_shuffle_xor(a, ushort(2));
  const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
  float mv = sig * xnv[r];
  mv += simd_shuffle_xor(mv, ushort(4));
  mv += simd_shuffle_xor(mv, ushort(8));
  if ((lane & 15u) == 0u) {
    mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mv * 0.25f);
  }
}

#elif HC_MODE == 13

// Split HC L1 Stage 2 (NSG=4/8, coalesced 16B uint4 weight loads, BM=1..4 register reuse):
// Reads n_rot [M, K] (K = HC * HIDDEN) + down_q [N_DOWN, K] i8 + down_s [K / 256, N_DOWN] f32
// -> down_out [M, N_DOWN] bf16.
// Grid: (ceil(N_DOWN / (NSG / SK)) * (NSG * 32), M / BM, 1), TG: (NSG * 32, 1, 1).
static_assert((K_TOT % 256) == 0, "K_TOT must be a multiple of 256");
static_assert((N_DOWN % 2) == 0, "N_DOWN must be even");
static_assert(BM >= 1 && BM <= 8, "BM must be 1..8");
static_assert(NSG == 2 || NSG == 4 || NSG == 8, "NSG must be 2, 4, or 8");
static_assert(SK >= 1 && SK <= NSG && (NSG % SK) == 0, "SK must divide NSG");
constexpr int NB = K_TOT / 256;
constexpr int ROWS_PER_TG = NSG / SK;
constexpr int B_STEP = SK * 2;
constexpr bool EVEN_NB = (NB % B_STEP) == 0;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int row_local = int(sgid) / SK;
const int k_sg = int(sgid) % SK;
const int n = int(threadgroup_position_in_grid.x) * ROWS_PER_TG + row_local;
const int m_base = int(threadgroup_position_in_grid.y) * BM;
const bool live_n = n < N_DOWN;

float acc[BM];
#pragma clang loop unroll(full)
for (int r = 0; r < BM; ++r) acc[r] = 0.0f;

if (live_n) {
  const device int8_t* w_row = down_q + size_t(n) * size_t(K_TOT);
  const int lane_b = k_sg * 2 + int(lane >> 4);
  const uint lane_k = (lane & 15u) * 16u;

  uint4 wq_cur = uint4(0);
  float ds_cur = 0.0f;
  if (EVEN_NB || lane_b < NB) {
    wq_cur = *(const device uint4*)(w_row + size_t(lane_b) * 256u + size_t(lane_k));
    ds_cur = down_s[size_t(lane_b) * size_t(N_DOWN) + size_t(n)];
  }
  for (int b = 0; b < NB; b += B_STEP) {
    const int b_cur = b + lane_b;
    const int b_nxt = b + B_STEP + lane_b;
    uint4 wq_nxt = uint4(0);
    float ds_nxt = 0.0f;
    if (b + B_STEP < NB && (EVEN_NB || b_nxt < NB)) {
      wq_nxt = *(const device uint4*)(w_row + size_t(b_nxt) * 256u + size_t(lane_k));
      ds_nxt = down_s[size_t(b_nxt) * size_t(N_DOWN) + size_t(n)];
    }
    if (EVEN_NB || b_cur < NB) {
      const char4 c0 = as_type<char4>(wq_cur.x);
      const char4 c1 = as_type<char4>(wq_cur.y);
      const char4 c2 = as_type<char4>(wq_cur.z);
      const char4 c3 = as_type<char4>(wq_cur.w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const size_t k_off = size_t(b_cur) * 256u + size_t(lane_k);
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        if constexpr (sizeof(XT) == 2) {
          const device uint4* xp4 = (const device uint4*)(n_rot + size_t(m_base + r) * size_t(K_TOT) + k_off);
          const uint4 xv0 = xp4[0];
          const uint4 xv1 = xp4[1];
          const float4 a0 = float4(as_type<vec<bfloat, 4>>(xv0.xy));
          const float4 a1 = float4(as_type<vec<bfloat, 4>>(xv0.zw));
          const float4 a2 = float4(as_type<vec<bfloat, 4>>(xv1.xy));
          const float4 a3 = float4(as_type<vec<bfloat, 4>>(xv1.zw));
          const float d = metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
          acc[r] = metal::fma(d, ds_cur, acc[r]);
        } else {
          const device float4* xp4 = (const device float4*)(n_rot + size_t(m_base + r) * size_t(K_TOT) + k_off);
          const float4 a0 = xp4[0];
          const float4 a1 = xp4[1];
          const float4 a2 = xp4[2];
          const float4 a3 = xp4[3];
          const float d = metal::dot(w0, a0) + metal::dot(w1, a1) + metal::dot(w2, a2) + metal::dot(w3, a3);
          acc[r] = metal::fma(d, ds_cur, acc[r]);
        }
      }
    }
    wq_cur = wq_nxt;
    ds_cur = ds_nxt;
  }
}

if constexpr (SK == 1) {
  if (live_n) {
#pragma clang loop unroll(full)
    for (int r = 0; r < BM; ++r) {
      const float tot = simd_sum(acc[r]);
      if (lane == 0u) {
        down_out[size_t(m_base + r) * size_t(N_DOWN) + size_t(n)] = bfloat(tot);
      }
    }
  }
} else {
  constexpr int RED_FLOATS = ROWS_PER_TG * SK * BM;
  static_assert(RED_FLOATS * 4 <= 8192, "HC_MODE 13 SMEM exceeds 8 KB");
  threadgroup float red[RED_FLOATS];
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    const float tot = simd_sum(acc[r]);
    if (lane == 0u) {
      red[(row_local * SK + k_sg) * BM + r] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live_n && k_sg == 0 && lane < uint(BM)) {
    const int r = int(lane);
    float sum = 0.0f;
#pragma clang loop unroll(full)
    for (int ks = 0; ks < SK; ++ks) {
      sum += red[(row_local * SK + ks) * BM + r];
    }
    down_out[size_t(m_base + r) * size_t(N_DOWN) + size_t(n)] = bfloat(sum);
  }
}

#elif HC_MODE == 14

#ifndef SPLIT_K_PART
#define SPLIT_K_PART 0
#endif

// Prefill fused NAX HC down (B256F) + SiLU + splitmix64 + H=256 FWHT + INT8-RF quant:
//   xq [M, K] int8, xs [K/256, M] f32 @ down_q [256, K] int8, down_s [K/256, 256] f32
//   -> act_q [M, 256] int8, act_s [M] f32 (or down_part [SPLIT_K, M, 256] f32 when SPLIT_K_PART != 0).
// Grid: (NT, (M + BM - 1) / BM, SPLIT_K_PART ? SPLIT_K : 1), TG: (NT, 1, 1). M read dynamically from xq_shape[0].
using namespace mpp::tensor_ops;
static_assert(K >= 256 && (K % 256) == 0, "K must be a multiple of 256");
static_assert(BM == 32 || BM == 64 || BM == 128, "BM must be 32, 64, or 128");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "NSG must be 4, 8, or 16");
#if SPLIT_K_PART != 0
static_assert(SPLIT_K >= 2 && SPLIT_K <= (K / 256), "SPLIT_K out of range");
#endif
constexpr int BN = 256;
constexpr int NT = 32 * NSG;
constexpr int FB = 256;
constexpr int NB = K / FB;
constexpr int CAP = (BM * BN) / NT;
static_assert(CAP <= 64, "CAP must fit in ulong");
constexpr float FLOOR_S = 1e-20f;
constexpr bool USE_DB = (DOWN_V2 != 0) && (DOWN_DB != 0) && (NB > 4);
constexpr int SG_B = (DOWN_V2 == 0) ? (NB <= 16 ? NB : 8) : (USE_DB ? 4 : ((BM == 128) ? (NB <= 4 ? NB : 4) : (NB <= 8 ? NB : 8)));
constexpr int N_BUF = USE_DB ? 2 : 1;
constexpr int XS_SLOT = SG_B * BM;
constexpr int WS_SLOT = SG_B * BN;
constexpr int C_SC = N_BUF * (XS_SLOT + WS_SLOT) * 4;
constexpr int OT_ROWS = 8;
constexpr int OTP = (DOWN_V2 == 0) ? 256 : 260;
constexpr int OT_BYTES = OT_ROWS * OTP * 4;
constexpr int SMEM = C_SC > OT_BYTES ? C_SC : OT_BYTES;
static_assert(SMEM <= ((DOWN_V2 != 0) ? 12288 : 16384), "HC_MODE 14 TG shared memory exceeds limit");

const int M = int(xq_shape[0]);
const int m0 = int(threadgroup_position_in_grid.y) * BM;
const int m_live = min(BM, M - m0);
if (m_live <= 0) return;
#if SPLIT_K_PART != 0
const int sk_idx = int(threadgroup_position_in_grid.z);
if (sk_idx >= SPLIT_K) return;
const int g_begin = (NB * sk_idx) / SPLIT_K;
const int g_end = (NB * (sk_idx + 1)) / SPLIT_K;
#else
const int g_begin = 0;
const int g_end = NB;
#endif

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

using a_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor tX(
    (device int8_t*)xq + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, m_live),
    array<int32_t, 2>({1, K}));
w_tensor tW(
    (device int8_t*)down_q,
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto a0 = tX.template slice<FB, BM>(0, 0);
auto b0 = tW.template slice<FB, BN>(0, 0);
auto cT = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

float acc[CAP];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = 0.0f;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
threadgroup float* xs_t = (threadgroup float*)smem;
threadgroup float* ws_t = xs_t + N_BUF * XS_SLOT;

#if SPLIT_K_PART == 0
if constexpr (DOWN_V2 == 0) {
for (int g0 = 0; g0 < NB; g0 += SG_B) {
  if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt = min(SG_B, NB - g0);
  for (int idx = int(tid); idx < cnt * BM; idx += NT) {
    const int b = idx / BM;
    const int r = idx % BM;
    xs_t[b * BM + r] = float(xs[size_t(g0 + b) * size_t(M) + size_t(min(m0 + r, M - 1))]);
  }
  for (int idx = int(tid); idx < cnt * BN; idx += NT) {
    const int b = idx / BN;
    const int col = idx % BN;
    ws_t[b * BN + col] = float(down_s[size_t(g0 + b) * size_t(BN) + size_t(col)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b = 0; b < cnt; ++b) {
    const int g = g0 + b;
    auto sa = tX.template slice<FB, BM>(g * FB, 0);
    auto sb = tW.template slice<FB, BN>(g * FB, 0);
    op_m.run(sa, sb, cT);
    const threadgroup float* xsb = xs_t + b * BM;
    const threadgroup float* wsb = ws_t + b * BN;
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
        acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
        acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
      }
    }
  }
}

if (hover) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
}

threadgroup float* ot = (threadgroup float*)smem;
for (int h = 0; h < BM / 8; ++h) {
  const int row_base = h * 8;
  if (row_base >= m_live) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
      const int r = r_c - row_base;
      if (r >= 0 && r < 8) {
        ot[r * 256 + n_c] = acc[i_];
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
      const int r = r_c - row_base;
      if (r >= 0 && r < 8) {
        ot[r * 256 + n_c] = acc[i_];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int lr = int(sgid); lr < OT_ROWS; lr += NSG) {
    const int row = row_base + lr;
    if (row < m_live) {
      const size_t k_off = size_t(lane) * 8u;
      const threadgroup float4* op = (const threadgroup float4*)(ot + lr * 256 + int(k_off));
      const float4 d0 = op[0];
      const float4 d1 = op[1];
      const uint smask = tnx_sign_mask8(k_off);
      float v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float a0 = d0[r];
        const float a1 = d1[r];
        const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
        const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
        v[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
        v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
      }
      TNX_FWHT256(v, 0, lane);

      float t = 0.0f;
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
      const float a = simd_max(t);
      const float sv = hover ? TNX_NAN : metal::max(precise::divide(a, 127.0f), FLOOR_S);
      const float inv = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
        q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
      }
      const int m_out = m0 + row;
      *(device uint2*)(act_q + size_t(m_out) * 256u + k_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) act_s[m_out] = sv;
    }
  }
}
} else {
#else
{
#endif
const bool xs_vec4 = ((M & 3) == 0) && ((m0 & 3) == 0) && (m0 + BM <= M);
#define TNX_HC14_LOAD_SC(g_base, cnt, x_dst, w_dst)                                                     \
  do {                                                                                                   \
    if (xs_vec4) {                                                                                       \
      constexpr int XM4 = BM / 4;                                                                        \
      for (int idx = int(tid); idx < (cnt) * XM4; idx += NT) {                                           \
        const int b = idx / XM4;                                                                         \
        const int r4 = idx % XM4;                                                                        \
        *(threadgroup float4*)((x_dst) + b * BM + r4 * 4) =                                              \
            *(const device float4*)(xs + size_t((g_base) + b) * size_t(M) + size_t(m0 + r4 * 4));        \
      }                                                                                                  \
    } else {                                                                                             \
      for (int idx = int(tid); idx < (cnt) * BM; idx += NT) {                                            \
        const int b = idx / BM;                                                                          \
        const int r = idx % BM;                                                                          \
        (x_dst)[b * BM + r] = float(xs[size_t((g_base) + b) * size_t(M) + size_t(min(m0 + r, M - 1))]);  \
      }                                                                                                  \
    }                                                                                                    \
    constexpr int WN4 = BN / 4;                                                                          \
    for (int idx = int(tid); idx < (cnt) * WN4; idx += NT) {                                             \
      const int b = idx / WN4;                                                                           \
      const int c4 = idx % WN4;                                                                          \
      *(threadgroup float4*)((w_dst) + b * BN + c4 * 4) =                                                \
          *(const device float4*)(down_s + size_t((g_base) + b) * size_t(BN) + size_t(c4 * 4));          \
    }                                                                                                    \
  } while (0)

if constexpr (USE_DB) {
  int cur = 0;
  TNX_HC14_LOAD_SC(g_begin, min(SG_B, g_end - g_begin), xs_t, ws_t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int g0 = g_begin; g0 < g_end; g0 += SG_B) {
    const int cnt = min(SG_B, g_end - g0);
    const int nxt_g0 = g0 + SG_B;
    const int nxt = 1 - cur;
    if (nxt_g0 < g_end) {
      TNX_HC14_LOAD_SC(nxt_g0, min(SG_B, g_end - nxt_g0), xs_t + nxt * XS_SLOT, ws_t + nxt * WS_SLOT);
    }
    const threadgroup float* xs_cur = xs_t + cur * XS_SLOT;
    const threadgroup float* ws_cur = ws_t + cur * WS_SLOT;
    for (int b = 0; b < cnt; ++b) {
      const int g = g0 + b;
      auto sa = tX.template slice<FB, BM>(g * FB, 0);
      auto sb = tW.template slice<FB, BN>(g * FB, 0);
      op_m.run(sa, sb, cT);
      const threadgroup float* xsb = xs_cur + b * BM;
      const threadgroup float* wsb = ws_cur + b * BN;
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
          acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
          acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
        }
      }
    }
    if (nxt_g0 < g_end) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur = nxt;
    }
  }
} else {
  for (int g0 = g_begin; g0 < g_end; g0 += SG_B) {
    if (g0 > g_begin) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cnt = min(SG_B, g_end - g0);
    TNX_HC14_LOAD_SC(g0, cnt, xs_t, ws_t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < cnt; ++b) {
      const int g = g0 + b;
      auto sa = tX.template slice<FB, BM>(g * FB, 0);
      auto sb = tW.template slice<FB, BN>(g * FB, 0);
      op_m.run(sa, sb, cT);
      const threadgroup float* xsb = xs_t + b * BM;
      const threadgroup float* wsb = ws_t + b * BN;
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
          acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
          acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
        }
      }
    }
  }
}
#undef TNX_HC14_LOAD_SC

if (hover) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
}

threadgroup float* ot = (threadgroup float*)smem;
constexpr int N_OT_CH = BM / OT_ROWS;
ulong ot_mask[(BM <= 64) ? N_OT_CH : 1];
if constexpr (BM <= 64) {
#pragma clang loop unroll(full)
  for (int h = 0; h < N_OT_CH; ++h) ot_mask[h] = 0ul;
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i_);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i_);
    }
  }
}
for (int h = 0; h < N_OT_CH; ++h) {
  const int row_base = h * OT_ROWS;
  if (row_base >= m_live) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (BM <= 64) {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(ot_mask[h], CAP, cT, i_, r_c, n_c) {
      ot[(r_c - row_base) * OTP + n_c] = acc[i_];
    }
  } else {
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
        const int r = r_c - row_base;
        if (r >= 0 && r < OT_ROWS) {
          ot[r * OTP + n_c] = acc[i_];
        }
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
        const int r = r_c - row_base;
        if (r >= 0 && r < OT_ROWS) {
          ot[r * OTP + n_c] = acc[i_];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int lr = int(sgid); lr < OT_ROWS; lr += NSG) {
    const int row = row_base + lr;
    if (row < m_live) {
      const size_t k_off = size_t(lane) * 8u;
      const threadgroup float4* op = (const threadgroup float4*)(ot + lr * OTP + int(k_off));
      const float4 d0 = op[0];
      const float4 d1 = op[1];
      const int m_out = m0 + row;
#if SPLIT_K_PART != 0
      device float4* dp = (device float4*)(down_part + (size_t(sk_idx) * size_t(M) + size_t(m_out)) * 256u + k_off);
      dp[0] = d0;
      dp[1] = d1;
#else
      const uint smask = tnx_sign_mask8(k_off);
      float v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float a0 = d0[r];
        const float a1 = d1[r];
        const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
        const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
        v[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
        v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
      }
      TNX_FWHT256(v, 0, lane);

      float t = 0.0f;
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
      const float a = simd_max(t);
      const float sv = hover ? TNX_NAN : metal::max(precise::divide(a, 127.0f), FLOOR_S);
      const float inv = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
        q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
      }
      *(device uint2*)(act_q + size_t(m_out) * 256u + k_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) act_s[m_out] = sv;
#endif
    }
  }
}
}

#elif HC_MODE == 15

#ifndef HC15_XQ_PAD
#define HC15_XQ_PAD 16
#endif
#ifndef SPLIT_K_PART
#define SPLIT_K_PART 0
#endif
#ifndef HC_WITH_INJ
#define HC_WITH_INJ 1
#endif
#ifndef PART_F16
#define PART_F16 0
#endif
#ifndef HC15_DB2
#define HC15_DB2 0
#endif

// Prefill mega-fused: optional deferred hcWrite + per-stream RMSNorm (inv_rms [M, HC] f32)
// + norm_w + splitmix64 sign + H=256 FWHT + INT8-B256F quant into TG SMEM
// + NAX down (B256F) GEMM against down_q [256, K] + SiLU + splitmix64 + H=256 FWHT
// + INT8-RF quant -> (act_q [M, 256] int8, act_s [M] f32) + optional inj -> [1, M, HC, 1] bf16.
// Eliminates the intermediate xq [M, HC*HIDDEN] and xs [NB, M] DRAM round-trip.
// Grid: (NT, (M + BM - 1) / BM, 1) (or (NT, SPLIT_K, (M + BM - 1) / BM) when SPLIT_K_PART != 0; or (gy * SPLIT_K * NT, 1, 1) when MEGA_SWZ_SK != 0), TG: (NT, 1, 1).
using namespace mpp::tensor_ops;
static_assert(HC >= 1 && HC <= 8, "HC must be 1..8");
static_assert(MT_DOWN >= 1 && MT_DOWN <= 16, "MT_DOWN must be 1..16");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 16384, "HIDDEN must be a multiple of 256");
static_assert(BM == 16 || BM == 32 || (BM == 64 && NSG == 16 && MEGA_1PASS != 0 && SPLIT_K_PART != 0), "BM must be 16, 32, or 64 (with NSG=16, MEGA_1PASS, SPLIT_K_PART)");
static_assert(NSG == 4 || NSG == 8 || ((BM == 16 || BM == 64) && NSG == 16), "NSG must be 4, 8, or 16 (with BM=16 or BM=64)");
static_assert((BM % NSG) == 0 && (BM / NSG) <= 4, "BM / NSG must be <= 4");
#if SPLIT_K_PART != 0
static_assert(SPLIT_K >= 2 && SPLIT_K <= HC && (HC % SPLIT_K) == 0, "SPLIT_K must divide HC");
constexpr int S_PER_SK = HC / SPLIT_K;
#else
constexpr int S_PER_SK = HC;
#endif
#if HC_WITH_WRITE == 2 || HC_WITH_WRITE == 3
static_assert(MEGA_FAST != 0 && MEGA_1PASS != 0 && SPLIT_K_PART != 0, "HC_WITH_WRITE == 2 or 3 requires MEGA_FAST, MEGA_1PASS, SPLIT_K_PART");
#endif
#if MEGA_REGH != 0
static_assert(MEGA_FAST != 0 && SPLIT_K_PART != 0 && S_PER_SK == 1 && HC == 4 && HIDDEN == 2048, "MEGA_REGH requires MEGA_FAST, SPLIT_K_PART, S_PER_SK==1, HC==4, HIDDEN==2048");
#endif
constexpr int K = HC * HIDDEN;
constexpr int BN = 256;
constexpr int FB = 256;
constexpr int XQ_PAD_EFF = (BM == 64) ? 0 : HC15_XQ_PAD;
constexpr int XQ_STRIDE = FB + XQ_PAD_EFF;
constexpr int NT = 32 * NSG;
constexpr int NB_STREAM = HIDDEN / FB;
constexpr int ROWS_SG = BM / NSG;
constexpr int CAP = (BM * BN) / NT;
static_assert(CAP <= 64, "CAP must fit in ulong");
constexpr float FLOOR_S = 1e-20f;
constexpr int XQ_BYTES = BM * XQ_STRIDE;
constexpr int XS_FLOATS = BM;
constexpr int WS_FLOATS = BN;
constexpr int IR_FLOATS = (MEGA_1PASS != 0) ? BM : ((HC_WITH_WRITE != 0 && MEGA_REGH == 0) ? (BM * S_PER_SK) : 0);
constexpr int INJ_FLOATS = (WITH_INJ != 0 && !(SPLIT_K_PART != 0 && MEGA_FAST != 0 && S_PER_SK == 1)) ? (BM * HC) : 0;
constexpr int DB_MAX_BYTES = (BM == 32 && HC15_DB2 != 0) ? 20480 : 16384;
constexpr int DB_NBUF = ((BM == 16 || (BM == 32 && HC15_DB2 != 0)) && (2 * (XQ_BYTES + (XS_FLOATS + WS_FLOATS) * 4) + (IR_FLOATS + INJ_FLOATS) * 4) <= DB_MAX_BYTES) ? 2 : 1;
constexpr int COMP_BYTES = DB_NBUF * (XQ_BYTES + (XS_FLOATS + WS_FLOATS) * 4) + (IR_FLOATS + INJ_FLOATS) * 4;
constexpr int OT_ROWS = (NSG == 16) ? 8 : ((MEGA_FAST != 0 && BM == 16 && NSG == 4) ? 8 : NSG);
constexpr int OTP = 260;
constexpr int OT_BYTES = (SPLIT_K_PART != 0) ? 0 : (OT_ROWS * OTP * 4);
constexpr int SMEM = COMP_BYTES > OT_BYTES ? COMP_BYTES : OT_BYTES;
static_assert(SMEM <= ((BM == 64 || (BM == 32 && HC15_DB2 != 0)) ? 20480 : 16384), "HC_MODE 15 TG shared memory exceeds limit");

const int M = int(h_in_shape[0]);
#if SPLIT_K_PART != 0
const int tg_x = int(threadgroup_position_in_grid.x);
const int sk_idx = (MEGA_SWZ_SK != 0) ? (tg_x % SPLIT_K) : int(threadgroup_position_in_grid.y);
if (sk_idx >= SPLIT_K) return;
const int m_tg_base = ((MEGA_SWZ_SK != 0) ? (tg_x / SPLIT_K) : int(threadgroup_position_in_grid.z)) * (BM * MT_DOWN);
#else
const int sk_idx = 0;
const int m_tg_base = int(threadgroup_position_in_grid.y) * (BM * MT_DOWN);
#endif
const int s_begin = sk_idx * S_PER_SK;
const int s_end = s_begin + S_PER_SK;
if (m_tg_base >= M) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const float eps = as_type<float>(uint(EPS_BITS));
const float inv_hidden = 1.0f / float(HIDDEN);
const int sg_row0 = int(sgid) * ROWS_SG;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
threadgroup int8_t* xq_t_base = (threadgroup int8_t*)smem;
threadgroup float* xs_t_base = (threadgroup float*)(smem + DB_NBUF * XQ_BYTES);
threadgroup float* ws_t_base = xs_t_base + DB_NBUF * XS_FLOATS;
threadgroup float* inj_t = ws_t_base + DB_NBUF * WS_FLOATS;
threadgroup float* ir_t = inj_t + INJ_FLOATS;

using a_tensor = tensor<threadgroup int8_t, extents<int, FB, BM>, tensor_inline>;
using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor sA0(xq_t_base, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
w_tensor tW(
    (device int8_t*)down_q,
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto b0 = tW.template slice<FB, BN>(0, 0);
auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), int32_t>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

#if HC_WITH_WRITE == 3
const uint det5_st = det5_stat[0];
#endif

for (int mt = 0; mt < MT_DOWN; ++mt) {
const int m0 = m_tg_base + mt * BM;
const int m_live = min(BM, M - m0);
if (m_live <= 0) break;
if (mt > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

float acc[CAP];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = 0.0f;

if (INJ_FLOATS > 0) {
  for (int idx = int(tid); idx < INJ_FLOATS; idx += NT) inj_t[idx] = 0.0f;
}

#if PART_F16 != 0
#define TNX_HC15_COMBINE_STREAM_F16(si_var_, n_s_, acc_pair_, val_expr_) \
  do {                                                                     \
    if (all_held) {                                                        \
      _Pragma("clang loop unroll(full)")                                   \
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {                              \
        const float hv_ = float(half((val_expr_)));                        \
        if constexpr ((n_s_) == 4) {                                       \
          if ((si_var_) == 0) acc[i_] = hv_;                               \
          else if ((si_var_) == 1) acc[i_] += hv_;                         \
          else if ((si_var_) == 2) (acc_pair_)[i_] = hv_;                  \
          else acc[i_] += ((acc_pair_)[i_] + hv_);                         \
        } else {                                                           \
          if ((si_var_) == 0) acc[i_] = hv_;                               \
          else acc[i_] += hv_;                                             \
        }                                                                  \
      }                                                                    \
    } else {                                                               \
      _Pragma("clang loop unroll(full)")                                   \
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {                         \
        const float hv_ = float(half((val_expr_)));                        \
        if constexpr ((n_s_) == 4) {                                       \
          if ((si_var_) == 0) acc[i_] = hv_;                               \
          else if ((si_var_) == 1) acc[i_] += hv_;                         \
          else if ((si_var_) == 2) (acc_pair_)[i_] = hv_;                  \
          else acc[i_] += ((acc_pair_)[i_] + hv_);                         \
        } else {                                                           \
          if ((si_var_) == 0) acc[i_] = hv_;                               \
          else acc[i_] += hv_;                                             \
        }                                                                  \
      }                                                                    \
    }                                                                      \
  } while (0)
#define TNX_HC15_ACCUM_TILE(dst_, xs_ptr_, ws_ptr_)                                                  \
  do {                                                                                               \
    if (all_held) {                                                                                  \
      _Pragma("clang loop unroll(full)")                                                             \
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {                                                        \
        (dst_)[i_] = metal::fma(float(cT[i_]), (xs_ptr_)[r_c] * (ws_ptr_)[n_c], (dst_)[i_]);         \
      }                                                                                              \
    } else {                                                                                         \
      _Pragma("clang loop unroll(full)")                                                             \
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {                                                   \
        (dst_)[i_] = metal::fma(float(cT[i_]), (xs_ptr_)[r_c] * (ws_ptr_)[n_c], (dst_)[i_]);         \
      }                                                                                              \
    }                                                                                                \
  } while (0)
#endif

if constexpr (MEGA_FAST != 0) {
if constexpr (MEGA_1PASS != 0) {
#if HC_WITH_WRITE == 1
#define TNX_HC15_LOAD_F_1PASS(r_, m_idx_, stream_off_, k_local_, f0_, f1_)                           \
  do {                                                                                               \
    const uint4 hu_ = *(const device uint4*)(h_in + (stream_off_) + (k_local_));                     \
    const uint4 pu_ = *(const device uint4*)(prev_out + size_t(m_idx_) * size_t(HIDDEN) + (k_local_)); \
    const float4 p0_ = float4(as_type<vec<bfloat, 4>>(pu_.xy));                                      \
    const float4 p1_ = float4(as_type<vec<bfloat, 4>>(pu_.zw));                                      \
    const float4 h0_ = float4(as_type<vec<bfloat, 4>>(hu_.xy));                                      \
    const float4 h1_ = float4(as_type<vec<bfloat, 4>>(hu_.zw));                                      \
    const vec<bfloat, 4> w0_ = vec<bfloat, 4>(metal::fma(p0_, float4(pinj_reg[(r_)]), h0_));         \
    const vec<bfloat, 4> w1_ = vec<bfloat, 4>(metal::fma(p1_, float4(pinj_reg[(r_)]), h1_));         \
    *(device uint4*)(h_next + (stream_off_) + (k_local_)) = uint4(as_type<uint2>(w0_), as_type<uint2>(w1_)); \
    (f0_) = float4(w0_);                                                                             \
    (f1_) = float4(w1_);                                                                             \
  } while (0)
#elif HC_WITH_WRITE == 2
#define TNX_HC15_LOAD_F_1PASS(r_, m_idx_, stream_off_, k_local_, f0_, f1_)                           \
  do {                                                                                               \
    const uint4 hu_ = *(const device uint4*)(h_in + (stream_off_) + (k_local_));                     \
    const size_t p_off_ = size_t(m_idx_) * size_t(HIDDEN) + (k_local_);                              \
    const float4 r0_ = *(const device float4*)(prev_routed + p_off_);                                \
    const float4 r1_ = *(const device float4*)(prev_routed + p_off_ + 4u);                           \
    const uint4 su_ = *(const device uint4*)(prev_shared + p_off_);                                  \
    const float4 s0_ = float4(as_type<vec<bfloat, 4>>(su_.xy));                                      \
    const float4 s1_ = float4(as_type<vec<bfloat, 4>>(su_.zw));                                      \
    const float4 p0_ = float4(vec<bfloat, 4>(metal::fma(s0_, float4(sg_sig_reg[(r_)]), r0_)));       \
    const float4 p1_ = float4(vec<bfloat, 4>(metal::fma(s1_, float4(sg_sig_reg[(r_)]), r1_)));       \
    const float4 h0_ = float4(as_type<vec<bfloat, 4>>(hu_.xy));                                      \
    const float4 h1_ = float4(as_type<vec<bfloat, 4>>(hu_.zw));                                      \
    const vec<bfloat, 4> w0_ = vec<bfloat, 4>(metal::fma(p0_, float4(pinj_reg[(r_)]), h0_));         \
    const vec<bfloat, 4> w1_ = vec<bfloat, 4>(metal::fma(p1_, float4(pinj_reg[(r_)]), h1_));         \
    *(device uint4*)(h_next + (stream_off_) + (k_local_)) = uint4(as_type<uint2>(w0_), as_type<uint2>(w1_)); \
    (f0_) = float4(w0_);                                                                             \
    (f1_) = float4(w1_);                                                                             \
  } while (0)
#elif HC_WITH_WRITE == 3
#define TNX_HC15_LOAD_F_1PASS(r_, m_idx_, stream_off_, k_local_, f0_, f1_)                           \
  do {                                                                                               \
    const uint4 hu_ = *(const device uint4*)(h_in + (stream_off_) + (k_local_));                     \
    const size_t p_off_ = size_t(m_idx_) * size_t(HIDDEN) + (k_local_);                              \
    constexpr float INV_Q22_ = 2.384185791015625e-7f;                                                \
    const int4 a0_ = *(const device int4*)(det5_yacc + p_off_);                                      \
    const int4 a1_ = *(const device int4*)(det5_yacc + p_off_ + 4u);                                 \
    float4 r0_ = float4(a0_) * INV_Q22_;                                                             \
    float4 r1_ = float4(a1_) * INV_Q22_;                                                             \
    if ((det5_st & 2u) != 0u) {                                                                      \
      r0_ = float4(as_type<float>(0x7fc00000u));                                                     \
      r1_ = float4(as_type<float>(0x7fc00000u));                                                     \
    } else if ((det5_st & 1u) != 0u) {                                                               \
      constexpr uint DET5_HT_SIZE_ = 524288u;                                                        \
      const uint b0_ = (uint(p_off_) >> 2u) & 131071u;                                               \
      if ((det5_bloom[b0_ >> 5u] & (1u << (b0_ & 31u))) != 0u) {                                     \
        _Pragma("clang loop unroll(full)")                                                           \
        for (int j_ = 0; j_ < 4; ++j_) {                                                             \
          const uint key_ = uint(p_off_ + size_t(j_)) + 1u;                                          \
          uint slot_ = (key_ * 2654435761u) & (DET5_HT_SIZE_ - 1u);                                  \
          for (uint p_ = 0u; p_ < 128u; ++p_) {                                                      \
            const uint cur_ = det5_htk[slot_];                                                       \
            if (cur_ == key_) {                                                                      \
              r0_[j_] = metal::fma(float(det5_htv[slot_]), 32.0f, r0_[j_]);                          \
              break;                                                                                 \
            }                                                                                        \
            if (cur_ == 0u) break;                                                                   \
            slot_ = (slot_ + 1u) & (DET5_HT_SIZE_ - 1u);                                             \
          }                                                                                          \
        }                                                                                            \
      }                                                                                              \
      const uint b1_ = (uint(p_off_ + 4u) >> 2u) & 131071u;                                          \
      if ((det5_bloom[b1_ >> 5u] & (1u << (b1_ & 31u))) != 0u) {                                     \
        _Pragma("clang loop unroll(full)")                                                           \
        for (int j_ = 0; j_ < 4; ++j_) {                                                             \
          const uint key_ = uint(p_off_ + size_t(4 + j_)) + 1u;                                      \
          uint slot_ = (key_ * 2654435761u) & (DET5_HT_SIZE_ - 1u);                                  \
          for (uint p_ = 0u; p_ < 128u; ++p_) {                                                      \
            const uint cur_ = det5_htk[slot_];                                                       \
            if (cur_ == key_) {                                                                      \
              r1_[j_] = metal::fma(float(det5_htv[slot_]), 32.0f, r1_[j_]);                          \
              break;                                                                                 \
            }                                                                                        \
            if (cur_ == 0u) break;                                                                   \
            slot_ = (slot_ + 1u) & (DET5_HT_SIZE_ - 1u);                                             \
          }                                                                                          \
        }                                                                                            \
      }                                                                                              \
    }                                                                                                \
    const uint4 su_ = *(const device uint4*)(prev_shared + p_off_);                                  \
    const float4 s0_ = float4(as_type<vec<bfloat, 4>>(su_.xy));                                      \
    const float4 s1_ = float4(as_type<vec<bfloat, 4>>(su_.zw));                                      \
    const float4 p0_ = float4(vec<bfloat, 4>(metal::fma(s0_, float4(sg_sig_reg[(r_)]), r0_)));       \
    const float4 p1_ = float4(vec<bfloat, 4>(metal::fma(s1_, float4(sg_sig_reg[(r_)]), r1_)));       \
    const float4 h0_ = float4(as_type<vec<bfloat, 4>>(hu_.xy));                                      \
    const float4 h1_ = float4(as_type<vec<bfloat, 4>>(hu_.zw));                                      \
    const vec<bfloat, 4> w0_ = vec<bfloat, 4>(metal::fma(p0_, float4(pinj_reg[(r_)]), h0_));         \
    const vec<bfloat, 4> w1_ = vec<bfloat, 4>(metal::fma(p1_, float4(pinj_reg[(r_)]), h1_));         \
    *(device uint4*)(h_next + (stream_off_) + (k_local_)) = uint4(as_type<uint2>(w0_), as_type<uint2>(w1_)); \
    (f0_) = float4(w0_);                                                                             \
    (f1_) = float4(w1_);                                                                             \
  } while (0)
#else
#define TNX_HC15_LOAD_F_1PASS(r_, m_idx_, stream_off_, k_local_, f0_, f1_)                           \
  do {                                                                                               \
    const uint4 hu_ = *(const device uint4*)(h_in + (stream_off_) + (k_local_));                     \
    (f0_) = float4(as_type<vec<bfloat, 4>>(hu_.xy));                                                 \
    (f1_) = float4(as_type<vec<bfloat, 4>>(hu_.zw));                                                 \
  } while (0)
#endif

#define TNX_HC15_QUANT_BLOCK_1PASS(b_val_, slot_idx_)                                                \
  do {                                                                                               \
    const int b_cur_ = (b_val_);                                                                     \
    const int g_cur_ = s_idx * NB_STREAM + b_cur_;                                                   \
    threadgroup int8_t* xq_t = xq_t_base + (slot_idx_) * XQ_BYTES;                                   \
    threadgroup float* xs_t = xs_t_base + (slot_idx_) * XS_FLOATS;                                   \
    threadgroup float* ws_t = ws_t_base + (slot_idx_) * WS_FLOATS;                                   \
    const size_t k_local = size_t(b_cur_) * 256u + size_t(lane) * 8u;                                \
    const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);                             \
    const float4 nw0 = float4(as_type<vec<bfloat, 4>>(nwu.xy));                                      \
    const float4 nw1 = float4(as_type<vec<bfloat, 4>>(nwu.zw));                                      \
    const uint smask = tnx_sign_mask8(nw_off + k_local);                                             \
    vec<bfloat, 4> iwa[4];                                                                           \
    vec<bfloat, 4> iwb[4];                                                                           \
    if (WITH_INJ != 0 && HC == 4) {                                                                  \
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);           \
      const uint4 iw00 = iw_ptr[0];                                                                  \
      const uint4 iw01 = iw_ptr[1];                                                                  \
      const uint4 iw10 = iw_ptr[2];                                                                  \
      const uint4 iw11 = iw_ptr[3];                                                                  \
      iwa[0] = as_type<vec<bfloat, 4>>(iw00.xy);                                                     \
      iwa[1] = as_type<vec<bfloat, 4>>(iw00.zw);                                                     \
      iwa[2] = as_type<vec<bfloat, 4>>(iw01.xy);                                                     \
      iwa[3] = as_type<vec<bfloat, 4>>(iw01.zw);                                                     \
      iwb[0] = as_type<vec<bfloat, 4>>(iw10.xy);                                                     \
      iwb[1] = as_type<vec<bfloat, 4>>(iw10.zw);                                                     \
      iwb[2] = as_type<vec<bfloat, 4>>(iw11.xy);                                                     \
      iwb[3] = as_type<vec<bfloat, 4>>(iw11.zw);                                                     \
    }                                                                                                \
    if (tid < 64u) {                                                                                 \
      *(threadgroup float4*)(ws_t + tid * 4u) =                                                      \
          *(const device float4*)(down_s + size_t(g_cur_) * size_t(BN) + tid * 4u);                  \
    }                                                                                                \
    _Pragma("clang loop unroll(full)")                                                               \
    for (int r = 0; r < ROWS_SG; ++r) {                                                              \
      const int row = sg_row0 + r;                                                                   \
      if (row < m_live) {                                                                            \
        const int m_idx = m0 + row;                                                                  \
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);     \
        float4 f0_w, f1_w;                                                                           \
        TNX_HC15_LOAD_F_1PASS(r, m_idx, stream_off, k_local, f0_w, f1_w);                            \
        ssq[r] += metal::dot(f0_w, f0_w) + metal::dot(f1_w, f1_w);                                   \
        const float4 v0_n = f0_w * nw0;                                                              \
        const float4 v1_n = f1_w * nw1;                                                              \
        float rot_v[8];                                                                              \
        _Pragma("clang loop unroll(full)")                                                           \
        for (int i = 0; i < 4; ++i) {                                                                \
          rot_v[i] = (((smask >> i) & 1u) != 0u) ? -v0_n[i] : v0_n[i];                               \
          rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -v1_n[i] : v1_n[i];                     \
        }                                                                                            \
        if (WITH_INJ != 0) {                                                                         \
          if constexpr (HC == 4) {                                                                   \
            float4 ia = float4(inj_s[r][0], inj_s[r][1], inj_s[r][2], inj_s[r][3]);                  \
            _Pragma("clang loop unroll(full)")                                                       \
            for (int i = 0; i < 4; ++i) {                                                            \
              ia = metal::fma(float4(v0_n[i]), float4(iwa[i]), ia);                                  \
              ia = metal::fma(float4(v1_n[i]), float4(iwb[i]), ia);                                  \
            }                                                                                        \
            inj_s[r][0] = ia[0];                                                                     \
            inj_s[r][1] = ia[1];                                                                     \
            inj_s[r][2] = ia[2];                                                                     \
            inj_s[r][3] = ia[3];                                                                     \
          } else {                                                                                   \
            _Pragma("clang loop unroll(full)")                                                       \
            for (int i = 0; i < 4; ++i) {                                                            \
              const size_t w0_row = (nw_off + k_local + size_t(i)) * size_t(HC);                     \
              const size_t w1_row = (nw_off + k_local + 4u + size_t(i)) * size_t(HC);                \
              for (int o = 0; o < HC; ++o) {                                                         \
                inj_s[r][o] = metal::fma(v0_n[i], float(inj_w[w0_row + size_t(o)]), inj_s[r][o]);    \
                inj_s[r][o] = metal::fma(v1_n[i], float(inj_w[w1_row + size_t(o)]), inj_s[r][o]);    \
              }                                                                                      \
            }                                                                                        \
          }                                                                                          \
        }                                                                                            \
        TNX_FWHT256(rot_v, 0, lane);                                                                 \
        float t = 0.0f;                                                                              \
        _Pragma("clang loop unroll(full)")                                                           \
        for (int i = 0; i < 8; ++i) t = metal::max(t, metal::abs(rot_v[i]));                         \
        const float a = simd_max(t);                                                                 \
        constexpr float INV_127 = 1.0f / 127.0f;                                                     \
        const float sv = metal::max(a * INV_127, FLOOR_S);                                           \
        const float inv = metal::fast::divide(1.0f, sv);                                             \
        char4 q0, q1;                                                                                \
        _Pragma("clang loop unroll(full)")                                                           \
        for (int i = 0; i < 4; ++i) {                                                                \
          q0[i] = char(clamp(rint(rot_v[i] * inv), -127.0f, 127.0f));                                \
          q1[i] = char(clamp(rint(rot_v[4 + i] * inv), -127.0f, 127.0f));                            \
        }                                                                                            \
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =          \
            uint2(as_type<uint>(q0), as_type<uint>(q1));                                             \
        if (lane == 0u) xs_t[row] = sv;                                                              \
      } else {                                                                                       \
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =          \
            uint2(0u, 0u);                                                                           \
        if (lane == 0u) xs_t[row] = 1.0f;                                                            \
      }                                                                                              \
    }                                                                                                \
  } while (0)

#if PART_F16 != 0
  float acc_pair[(S_PER_SK == 4) ? CAP : 1];
#endif
  for (int si = 0; si < S_PER_SK; ++si) {
    const int s_idx = s_begin + si;
    const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
    float ssq[ROWS_SG];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) ssq[r] = 0.0f;
#if HC_WITH_WRITE != 0
    float pinj_reg[ROWS_SG];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      pinj_reg[r] = (row < m_live) ? float(prev_inj[size_t(m0 + row) * size_t(HC) + size_t(s_idx)]) : 0.0f;
    }
#if HC_WITH_WRITE == 2 || HC_WITH_WRITE == 3
    float sg_sig_reg[ROWS_SG];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      sg_sig_reg[r] = (row < m_live) ? (1.0f / (1.0f + metal::exp(-float(prev_sg[m0 + row])))) : 0.0f;
    }
#endif
#endif
    float inj_s[ROWS_SG][HC];
    if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS_SG; ++r) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) inj_s[r][o] = 0.0f;
      }
    }

#define TNX_HC15_RUN_1PASS(dst_acc_)                                                                 \
  do {                                                                                               \
    if constexpr (DB_NBUF == 2) {                                                                    \
      if (si > 0) threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
      TNX_HC15_QUANT_BLOCK_1PASS(0, 0);                                                              \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
      for (int b = 0; b < NB_STREAM; ++b) {                                                          \
        const int g = s_idx * NB_STREAM + b;                                                         \
        const int cur = b & 1;                                                                       \
        const int nxt = 1 - cur;                                                                     \
        if (b + 1 < NB_STREAM) {                                                                     \
          TNX_HC15_QUANT_BLOCK_1PASS((b + 1 < NB_STREAM) ? (b + 1) : 0, nxt);                        \
        }                                                                                            \
        threadgroup int8_t* xq_cur = xq_t_base + cur * XQ_BYTES;                                     \
        threadgroup float* xs_cur = xs_t_base + cur * XS_FLOATS;                                     \
        threadgroup float* ws_cur = ws_t_base + cur * WS_FLOATS;                                     \
        a_tensor sA(xq_cur, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));                  \
        auto sW = tW.template slice<FB, BN>(g * FB, 0);                                              \
        op_m.run(sA, sW, cT);                                                                        \
        if (all_held) {                                                                              \
          _Pragma("clang loop unroll(full)")                                                         \
          TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {                                                    \
            (dst_acc_)[i_] = metal::fma(float(cT[i_]), xs_cur[r_c] * ws_cur[n_c], (dst_acc_)[i_]);   \
          }                                                                                          \
        } else {                                                                                     \
          _Pragma("clang loop unroll(full)")                                                         \
          TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {                                               \
            (dst_acc_)[i_] = metal::fma(float(cT[i_]), xs_cur[r_c] * ws_cur[n_c], (dst_acc_)[i_]);   \
          }                                                                                          \
        }                                                                                            \
        if (b + 1 < NB_STREAM) {                                                                     \
          threadgroup_barrier(mem_flags::mem_threadgroup);                                           \
        }                                                                                            \
      }                                                                                              \
    } else {                                                                                         \
      for (int b = 0; b < NB_STREAM; ++b) {                                                          \
        const int g = s_idx * NB_STREAM + b;                                                         \
        if (si > 0 || b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);                        \
        TNX_HC15_QUANT_BLOCK_1PASS(b, 0);                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
        a_tensor sA(xq_t_base, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));               \
        auto sW = tW.template slice<FB, BN>(g * FB, 0);                                              \
        op_m.run(sA, sW, cT);                                                                        \
        if (all_held) {                                                                              \
          _Pragma("clang loop unroll(full)")                                                         \
          TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {                                                    \
            (dst_acc_)[i_] = metal::fma(float(cT[i_]), xs_t_base[r_c] * ws_t_base[n_c], (dst_acc_)[i_]); \
          }                                                                                          \
        } else {                                                                                     \
          _Pragma("clang loop unroll(full)")                                                         \
          TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {                                               \
            (dst_acc_)[i_] = metal::fma(float(cT[i_]), xs_t_base[r_c] * ws_t_base[n_c], (dst_acc_)[i_]); \
          }                                                                                          \
        }                                                                                            \
      }                                                                                              \
    }                                                                                                \
    _Pragma("clang loop unroll(full)")                                                               \
    for (int r = 0; r < ROWS_SG; ++r) {                                                              \
      const int row = sg_row0 + r;                                                                   \
      if (row < m_live) {                                                                            \
        const float total_sq = simd_sum(ssq[r]);                                                     \
        const float ir = metal::rsqrt(total_sq * inv_hidden + eps);                                  \
        ir_reg[r] = ir;                                                                              \
        if (lane == 0u) {                                                                            \
          inv_rms[size_t(m0 + row) * size_t(HC) + size_t(s_idx)] = ir;                               \
          ir_t[row] = ir;                                                                            \
        }                                                                                            \
      } else {                                                                                       \
        ir_reg[r] = 0.0f;                                                                            \
        if (lane == 0u && row < BM) ir_t[row] = 0.0f;                                                \
      }                                                                                              \
    }                                                                                                \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
  } while (0)

    float ir_reg[ROWS_SG];
    if constexpr (S_PER_SK == 1) {
      TNX_HC15_RUN_1PASS(acc);
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
          acc[i_] *= ir_t[r_c];
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
          acc[i_] *= ir_t[r_c];
        }
      }
    } else {
      float acc_s[CAP];
#pragma clang loop unroll(full)
      for (short i_ = 0; i_ < CAP; ++i_) acc_s[i_] = 0.0f;
      TNX_HC15_RUN_1PASS(acc_s);
#if PART_F16 != 0
      TNX_HC15_COMBINE_STREAM_F16(si, S_PER_SK, acc_pair, acc_s[i_] * ir_t[r_c]);
#else
      if (all_held) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
          acc[i_] = metal::fma(acc_s[i_], ir_t[r_c], acc[i_]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
          acc[i_] = metal::fma(acc_s[i_], ir_t[r_c], acc[i_]);
        }
      }
#endif
    }
#undef TNX_HC15_RUN_1PASS

    if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS_SG; ++r) {
        const int row = sg_row0 + r;
        if (row < m_live) {
#pragma clang loop unroll(full)
          for (int o = 0; o < HC; ++o) {
            const float ss = simd_sum(inj_s[r][o]) * ir_reg[r];
            if (lane == 0u) {
              if constexpr (SPLIT_K_PART != 0 && S_PER_SK == 1) {
#if SPLIT_K_PART != 0 && HC_WITH_INJ != 0
                inj_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + row)) * size_t(HC) + size_t(o)] = ss;
#endif
              } else {
                inj_t[row * HC + o] += ss;
              }
            }
          }
        }
      }
    }
  }
#undef TNX_HC15_QUANT_BLOCK_1PASS
#undef TNX_HC15_LOAD_F_1PASS
} else {
#if MEGA_REGH != 0
  uint4 h_reg[ROWS_SG][NB_STREAM];
  float inv_rms_reg_h[ROWS_SG];
#endif
#if HC_WITH_WRITE == 1
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS_SG; ++r) {
    const int row = sg_row0 + r;
    if (row < m_live) {
      const int m_idx = m0 + row;
      float ssq[S_PER_SK];
#pragma clang loop unroll(full)
      for (int si = 0; si < S_PER_SK; ++si) ssq[si] = 0.0f;
      uint2 pinj_u = uint2(0);
      float pinj_f[S_PER_SK];
      if constexpr (HC == 4) {
        pinj_u = *(const device uint2*)(prev_inj + size_t(m_idx) * 4u);
      } else {
#pragma clang loop unroll(full)
        for (int si = 0; si < S_PER_SK; ++si) {
          pinj_f[si] = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_begin + si)]);
        }
      }
      const size_t po_off = size_t(m_idx) * size_t(HIDDEN);
#if MEGA_REGH != 0
#pragma clang loop unroll(full)
#endif
      for (int b = 0; b < NB_STREAM; ++b) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 pu = *(const device uint4*)(prev_out + po_off + k_local);
        const float4 p0 = float4(as_type<vec<bfloat, 4>>(pu.xy));
        const float4 p1 = float4(as_type<vec<bfloat, 4>>(pu.zw));
#pragma clang loop unroll(full)
        for (int si = 0; si < S_PER_SK; ++si) {
          const int s_idx = s_begin + si;
          const float inj_s = (HC == 4) ? float(as_type<vec<bfloat, 4>>(pinj_u)[s_idx]) : pinj_f[si];
          const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
          const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
          const float4 h0 = float4(as_type<vec<bfloat, 4>>(hu.xy));
          const float4 h1 = float4(as_type<vec<bfloat, 4>>(hu.zw));
          const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(p0, float4(inj_s), h0));
          const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(p1, float4(inj_s), h1));
          const float4 f0 = float4(w0);
          const float4 f1 = float4(w1);
          ssq[si] += metal::dot(f0, f0) + metal::dot(f1, f1);
          const uint4 w_u = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
          *(device uint4*)(h_next + stream_off + k_local) = w_u;
#if MEGA_REGH != 0
          if (si == 0) h_reg[r][b] = w_u;
#endif
        }
      }
#pragma clang loop unroll(full)
      for (int si = 0; si < S_PER_SK; ++si) {
        const int s_idx = s_begin + si;
        const float total_sq = simd_sum(ssq[si]);
        const float ir = metal::rsqrt(total_sq * inv_hidden + eps);
        if (lane == 0u) {
          inv_rms[size_t(m_idx) * size_t(HC) + size_t(s_idx)] = ir;
#if MEGA_REGH == 0
          ir_t[row * S_PER_SK + si] = ir;
#endif
        }
#if MEGA_REGH != 0
        if (si == 0) inv_rms_reg_h[r] = ir;
#endif
      }
    } else {
#if MEGA_REGH != 0
      inv_rms_reg_h[r] = 0.0f;
#endif
    }
  }
#if MEGA_REGH == 0
  const device bfloat* h_cur = h_next;
#endif
#else
#if MEGA_REGH == 0
  const device bfloat* h_cur = h_in;
#endif
#endif

#if MEGA_REGH != 0
#define TNX_HC15_LOAD_XU(r_, b_cur_, row_, s_idx_, k_local_) h_reg[(r_)][(b_cur_)]
#else
#define TNX_HC15_LOAD_XU(r_, b_cur_, row_, s_idx_, k_local_) \
  (*(const device uint4*)(h_cur + (size_t(m0 + (row_)) * size_t(HC) + size_t(s_idx_)) * size_t(HIDDEN) + (k_local_)))
#endif

#define TNX_HC15_QUANT_BLOCK(b_val_, slot_idx_)                                                    \
  do {                                                                                             \
    const int b_cur_ = (b_val_);                                                                   \
    const int g_cur_ = s_idx * NB_STREAM + b_cur_;                                                 \
    threadgroup int8_t* xq_t = xq_t_base + (slot_idx_) * XQ_BYTES;                                 \
    threadgroup float* xs_t = xs_t_base + (slot_idx_) * XS_FLOATS;                                 \
    threadgroup float* ws_t = ws_t_base + (slot_idx_) * WS_FLOATS;                                 \
    const size_t k_local = size_t(b_cur_) * 256u + size_t(lane) * 8u;                              \
    const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);                           \
    const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);                                    \
    const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);                                    \
    const uint smask = tnx_sign_mask8(nw_off + k_local);                                           \
    vec<bfloat, 4> iwa[4];                                                                         \
    vec<bfloat, 4> iwb[4];                                                                         \
    if (WITH_INJ != 0 && HC == 4) {                                                                \
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);         \
      const uint4 iw00 = iw_ptr[0];                                                                \
      const uint4 iw01 = iw_ptr[1];                                                                \
      const uint4 iw10 = iw_ptr[2];                                                                \
      const uint4 iw11 = iw_ptr[3];                                                                \
      iwa[0] = as_type<vec<bfloat, 4>>(iw00.xy);                                                   \
      iwa[1] = as_type<vec<bfloat, 4>>(iw00.zw);                                                   \
      iwa[2] = as_type<vec<bfloat, 4>>(iw01.xy);                                                   \
      iwa[3] = as_type<vec<bfloat, 4>>(iw01.zw);                                                   \
      iwb[0] = as_type<vec<bfloat, 4>>(iw10.xy);                                                   \
      iwb[1] = as_type<vec<bfloat, 4>>(iw10.zw);                                                   \
      iwb[2] = as_type<vec<bfloat, 4>>(iw11.xy);                                                   \
      iwb[3] = as_type<vec<bfloat, 4>>(iw11.zw);                                                   \
    }                                                                                              \
    if (tid < 64u) {                                                                               \
      *(threadgroup float4*)(ws_t + tid * 4u) =                                                    \
          *(const device float4*)(down_s + size_t(g_cur_) * size_t(BN) + tid * 4u);                \
    }                                                                                              \
    _Pragma("clang loop unroll(full)")                                                             \
    for (int r = 0; r < ROWS_SG; ++r) {                                                            \
      const int row = sg_row0 + r;                                                                 \
      if (row < m_live) {                                                                          \
        const uint4 xu = TNX_HC15_LOAD_XU(r, b_cur_, row, s_idx, k_local);                         \
        const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);                                  \
        const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);                                  \
        const float ir = inv_rms_reg[r];                                                           \
        float rot_v[8];                                                                            \
        if (WITH_INJ != 0) {                                                                       \
          if constexpr (HC == 4) {                                                                 \
            float4 ia = float4(inj_s[r][0], inj_s[r][1], inj_s[r][2], inj_s[r][3]);                \
            _Pragma("clang loop unroll(full)")                                                     \
            for (int i = 0; i < 4; ++i) {                                                          \
              const bfloat bf0 = bfloat(float(bfloat(float(x0[i]) * ir)) * float(nw0[i]));         \
              const bfloat bf1 = bfloat(float(bfloat(float(x1[i]) * ir)) * float(nw1[i]));         \
              const float f0 = float(bf0);                                                         \
              const float f1 = float(bf1);                                                         \
              rot_v[i] = (((smask >> i) & 1u) != 0u) ? -f0 : f0;                                   \
              rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -f1 : f1;                         \
              ia = metal::fma(float4(f0), float4(iwa[i]), ia);                                     \
              ia = metal::fma(float4(f1), float4(iwb[i]), ia);                                     \
            }                                                                                      \
            inj_s[r][0] = ia[0];                                                                   \
            inj_s[r][1] = ia[1];                                                                   \
            inj_s[r][2] = ia[2];                                                                   \
            inj_s[r][3] = ia[3];                                                                   \
          } else {                                                                                 \
            _Pragma("clang loop unroll(full)")                                                     \
            for (int i = 0; i < 4; ++i) {                                                          \
              const bfloat bf0 = bfloat(float(bfloat(float(x0[i]) * ir)) * float(nw0[i]));         \
              const bfloat bf1 = bfloat(float(bfloat(float(x1[i]) * ir)) * float(nw1[i]));         \
              const float f0 = float(bf0);                                                         \
              const float f1 = float(bf1);                                                         \
              rot_v[i] = (((smask >> i) & 1u) != 0u) ? -f0 : f0;                                   \
              rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -f1 : f1;                         \
              const size_t w0_row = (nw_off + k_local + size_t(i)) * size_t(HC);                   \
              const size_t w1_row = (nw_off + k_local + 4u + size_t(i)) * size_t(HC);              \
              for (int o = 0; o < HC; ++o) {                                                       \
                inj_s[r][o] = metal::fma(f0, float(inj_w[w0_row + size_t(o)]), inj_s[r][o]);       \
                inj_s[r][o] = metal::fma(f1, float(inj_w[w1_row + size_t(o)]), inj_s[r][o]);       \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          _Pragma("clang loop unroll(full)")                                                       \
          for (int i = 0; i < 4; ++i) {                                                            \
            const bfloat bf0 = bfloat(float(bfloat(float(x0[i]) * ir)) * float(nw0[i]));           \
            const bfloat bf1 = bfloat(float(bfloat(float(x1[i]) * ir)) * float(nw1[i]));           \
            const float f0 = float(bf0);                                                           \
            const float f1 = float(bf1);                                                           \
            rot_v[i] = (((smask >> i) & 1u) != 0u) ? -f0 : f0;                                     \
            rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -f1 : f1;                           \
          }                                                                                        \
        }                                                                                          \
        TNX_FWHT256(rot_v, 0, lane);                                                               \
        float t = 0.0f;                                                                            \
        _Pragma("clang loop unroll(full)")                                                         \
        for (int i = 0; i < 8; ++i) t = metal::max(t, metal::abs(rot_v[i]));                       \
        const float a = simd_max(t);                                                               \
        const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);                          \
        const float inv = precise::divide(1.0f, sv);                                               \
        char4 q0, q1;                                                                              \
        _Pragma("clang loop unroll(full)")                                                         \
        for (int i = 0; i < 4; ++i) {                                                              \
          q0[i] = char(clamp(rint(rot_v[i] * inv), -127.0f, 127.0f));                              \
          q1[i] = char(clamp(rint(rot_v[4 + i] * inv), -127.0f, 127.0f));                          \
        }                                                                                          \
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =        \
            uint2(as_type<uint>(q0), as_type<uint>(q1));                                           \
        if (lane == 0u) xs_t[row] = sv;                                                            \
      } else {                                                                                     \
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =        \
            uint2(0u, 0u);                                                                         \
        if (lane == 0u) xs_t[row] = 1.0f;                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#if PART_F16 != 0
  float acc_pair[(S_PER_SK == 4) ? CAP : 1];
#endif
  for (int si = 0; si < S_PER_SK; ++si) {
    const int s_idx = s_begin + si;
    const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
    float inv_rms_reg[ROWS_SG];
#if PART_F16 != 0
    float acc_s[(S_PER_SK > 1) ? CAP : 1];
    if constexpr (S_PER_SK > 1) {
#pragma clang loop unroll(full)
      for (short i_ = 0; i_ < CAP; ++i_) acc_s[i_] = 0.0f;
    }
#endif
    float inj_s[ROWS_SG][HC];
    if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS_SG; ++r) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) inj_s[r][o] = 0.0f;
      }
    }
#if HC_WITH_WRITE == 1
#if MEGA_REGH != 0
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      inv_rms_reg[r] = inv_rms_reg_h[r];
    }
#else
    if (si == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      inv_rms_reg[r] = (row < m_live) ? ir_t[row * S_PER_SK + si] : 0.0f;
    }
#endif
#else
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      if (row < m_live) {
        const int m_idx = m0 + row;
        float ssq = 0.0f;
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
#if MEGA_REGH != 0
#pragma clang loop unroll(full)
#endif
        for (int b = 0; b < NB_STREAM; ++b) {
          const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
          const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
#if MEGA_REGH != 0
          h_reg[r][b] = hu;
#endif
          const float4 h0 = float4(as_type<vec<bfloat, 4>>(hu.xy));
          const float4 h1 = float4(as_type<vec<bfloat, 4>>(hu.zw));
          ssq += metal::dot(h0, h0) + metal::dot(h1, h1);
        }
        const float total_sq = simd_sum(ssq);
        const float ir = metal::rsqrt(total_sq * inv_hidden + eps);
        inv_rms_reg[r] = ir;
        if (lane == 0u) inv_rms[size_t(m_idx) * size_t(HC) + size_t(s_idx)] = ir;
      } else {
        inv_rms_reg[r] = 0.0f;
      }
    }
#endif

    if constexpr (DB_NBUF == 2) {
      if (si > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      TNX_HC15_QUANT_BLOCK(0, 0);
      threadgroup_barrier(mem_flags::mem_threadgroup);

#if MEGA_REGH != 0
#pragma clang loop unroll(full)
#endif
      for (int b = 0; b < NB_STREAM; ++b) {
        const int g = s_idx * NB_STREAM + b;
        const int cur = b & 1;
        const int nxt = 1 - cur;
        if (b + 1 < NB_STREAM) {
          TNX_HC15_QUANT_BLOCK((b + 1 < NB_STREAM) ? (b + 1) : 0, nxt);
        }
        threadgroup int8_t* xq_cur = xq_t_base + cur * XQ_BYTES;
        threadgroup float* xs_cur = xs_t_base + cur * XS_FLOATS;
        threadgroup float* ws_cur = ws_t_base + cur * WS_FLOATS;
        a_tensor sA(xq_cur, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
        auto sW = tW.template slice<FB, BN>(g * FB, 0);
        op_m.run(sA, sW, cT);
#if PART_F16 != 0
        if constexpr (S_PER_SK > 1) {
          TNX_HC15_ACCUM_TILE(acc_s, xs_cur, ws_cur);
        } else {
          TNX_HC15_ACCUM_TILE(acc, xs_cur, ws_cur);
        }
#else
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
            acc[i_] = metal::fma(float(cT[i_]), xs_cur[r_c] * ws_cur[n_c], acc[i_]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
            acc[i_] = metal::fma(float(cT[i_]), xs_cur[r_c] * ws_cur[n_c], acc[i_]);
          }
        }
#endif
        if (b + 1 < NB_STREAM) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
#if MEGA_REGH != 0
#pragma clang loop unroll(full)
#endif
      for (int b = 0; b < NB_STREAM; ++b) {
        const int g = s_idx * NB_STREAM + b;
        if (si > 0 || b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        TNX_HC15_QUANT_BLOCK(b, 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        a_tensor sA(xq_t_base, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
        auto sW = tW.template slice<FB, BN>(g * FB, 0);
        op_m.run(sA, sW, cT);
#if PART_F16 != 0
        if constexpr (S_PER_SK > 1) {
          TNX_HC15_ACCUM_TILE(acc_s, xs_t_base, ws_t_base);
        } else {
          TNX_HC15_ACCUM_TILE(acc, xs_t_base, ws_t_base);
        }
#else
        if (all_held) {
#pragma clang loop unroll(full)
          TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
            acc[i_] = metal::fma(float(cT[i_]), xs_t_base[r_c] * ws_t_base[n_c], acc[i_]);
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
            acc[i_] = metal::fma(float(cT[i_]), xs_t_base[r_c] * ws_t_base[n_c], acc[i_]);
          }
        }
#endif
      }
    }
#if PART_F16 != 0
    if constexpr (S_PER_SK > 1) {
      TNX_HC15_COMBINE_STREAM_F16(si, S_PER_SK, acc_pair, acc_s[i_]);
    }
#endif

    if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS_SG; ++r) {
        const int row = sg_row0 + r;
        if (row < m_live) {
#pragma clang loop unroll(full)
          for (int o = 0; o < HC; ++o) {
            const float ss = simd_sum(inj_s[r][o]);
            if (lane == 0u) {
              if constexpr (SPLIT_K_PART != 0 && S_PER_SK == 1) {
#if SPLIT_K_PART != 0 && HC_WITH_INJ != 0
                inj_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + row)) * size_t(HC) + size_t(o)] = ss;
#endif
              } else {
                inj_t[row * HC + o] += ss;
              }
            }
          }
        }
      }
    }
  }
#undef TNX_HC15_QUANT_BLOCK
#undef TNX_HC15_LOAD_XU
}
} else {
#if HC_WITH_WRITE == 1
// Fused Pass 1 across all streams: read prev_out ONCE, write h_next ONCE, compute inv_rms for all streams.
#pragma clang loop unroll(full)
for (int r = 0; r < ROWS_SG; ++r) {
  const int row = sg_row0 + r;
  if (row < m_live) {
    const int m_idx = m0 + row;
    float ssq[HC];
#pragma clang loop unroll(full)
    for (int s_i = 0; s_i < HC; ++s_i) ssq[s_i] = 0.0f;
    uint2 pinj_u = uint2(0);
    float pinj_f[HC];
    if constexpr (HC == 4) {
      pinj_u = *(const device uint2*)(prev_inj + size_t(m_idx) * 4u);
    } else {
#pragma clang loop unroll(full)
      for (int s_i = 0; s_i < HC; ++s_i) {
        pinj_f[s_i] = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_i)]);
      }
    }
    const size_t po_off = size_t(m_idx) * size_t(HIDDEN);
    for (int b = 0; b < NB_STREAM; ++b) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      const uint4 pu = *(const device uint4*)(prev_out + po_off + k_local);
      const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
      const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
#pragma clang loop unroll(full)
      for (int s_idx = 0; s_idx < HC; ++s_idx) {
        const float inj_s = (HC == 4) ? float(as_type<vec<bfloat, 4>>(pinj_u)[s_idx]) : pinj_f[s_idx];
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
        const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
        const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
        vec<bfloat, 4> w0, w1;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          const bfloat bf0 = bfloat(float(h0[i]) + float(p0[i]) * inj_s);
          const bfloat bf1 = bfloat(float(h1[i]) + float(p1[i]) * inj_s);
          w0[i] = bf0;
          w1[i] = bf1;
          const float f0 = float(bf0);
          const float f1 = float(bf1);
          ssq[s_idx] = metal::fma(f0, f0, ssq[s_idx]);
          ssq[s_idx] = metal::fma(f1, f1, ssq[s_idx]);
        }
        *(device uint4*)(h_next + stream_off + k_local) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
      }
    }
#pragma clang loop unroll(full)
    for (int s_idx = 0; s_idx < HC; ++s_idx) {
      const float total_sq = simd_sum(ssq[s_idx]);
      const float ir = metal::rsqrt(total_sq * inv_hidden + eps);
      if (lane == 0u) {
        inv_rms[size_t(m_idx) * size_t(HC) + size_t(s_idx)] = ir;
        ir_t[row * HC + s_idx] = ir;
      }
    }
  }
}
const device bfloat* h_cur = h_next;
#else
const device bfloat* h_cur = h_in;
#endif

#if PART_F16 != 0
float acc_pair[(HC == 4) ? CAP : 1];
#endif
for (int s_idx = 0; s_idx < HC; ++s_idx) {
#if PART_F16 != 0
  float acc_s[(HC > 1) ? CAP : 1];
  if constexpr (HC > 1) {
#pragma clang loop unroll(full)
    for (short i_ = 0; i_ < CAP; ++i_) acc_s[i_] = 0.0f;
  }
#endif
  const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
  float inv_rms_reg[ROWS_SG];
  float inj_s[ROWS_SG][HC];
  if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
#pragma clang loop unroll(full)
      for (int o = 0; o < HC; ++o) inj_s[r][o] = 0.0f;
    }
  }
#if HC_WITH_WRITE == 1
  if (s_idx == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS_SG; ++r) {
    const int row = sg_row0 + r;
    inv_rms_reg[r] = (row < m_live) ? ir_t[row * HC + s_idx] : 0.0f;
  }
#else
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS_SG; ++r) {
    const int row = sg_row0 + r;
    if (row < m_live) {
      const int m_idx = m0 + row;
      float ssq = 0.0f;
      const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
      for (int b = 0; b < NB_STREAM; ++b) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
        const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
        const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          const float v0 = float(h0[i]);
          const float v1 = float(h1[i]);
          ssq = metal::fma(v0, v0, ssq);
          ssq = metal::fma(v1, v1, ssq);
        }
      }
      const float total_sq = simd_sum(ssq);
      const float ir = metal::rsqrt(total_sq * inv_hidden + eps);
      inv_rms_reg[r] = ir;
      if (lane == 0u) inv_rms[size_t(m_idx) * size_t(HC) + size_t(s_idx)] = ir;
    } else {
      inv_rms_reg[r] = 0.0f;
    }
  }
#endif

  for (int b = 0; b < NB_STREAM; ++b) {
    const int g = s_idx * NB_STREAM + b;
    const int db_slot = (DB_NBUF > 1) ? (g & 1) : 0;
    if constexpr (DB_NBUF == 1) {
      if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup int8_t* xq_t = xq_t_base + db_slot * XQ_BYTES;
    threadgroup float* xs_t = xs_t_base + db_slot * XS_FLOATS;
    threadgroup float* ws_t = ws_t_base + db_slot * WS_FLOATS;

    const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
    const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);
    const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
    const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
    const uint smask = tnx_sign_mask8(nw_off + k_local);

    vec<bfloat, 4> iwa[4];
    vec<bfloat, 4> iwb[4];
    if (WITH_INJ != 0 && HC == 4) {
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
      const uint4 iw00 = iw_ptr[0];
      const uint4 iw01 = iw_ptr[1];
      const uint4 iw10 = iw_ptr[2];
      const uint4 iw11 = iw_ptr[3];
      iwa[0] = as_type<vec<bfloat, 4>>(iw00.xy);
      iwa[1] = as_type<vec<bfloat, 4>>(iw00.zw);
      iwa[2] = as_type<vec<bfloat, 4>>(iw01.xy);
      iwa[3] = as_type<vec<bfloat, 4>>(iw01.zw);
      iwb[0] = as_type<vec<bfloat, 4>>(iw10.xy);
      iwb[1] = as_type<vec<bfloat, 4>>(iw10.zw);
      iwb[2] = as_type<vec<bfloat, 4>>(iw11.xy);
      iwb[3] = as_type<vec<bfloat, 4>>(iw11.zw);
    }

    if (tid < 64u) {
      *(threadgroup float4*)(ws_t + tid * 4u) = *(const device float4*)(down_s + size_t(g) * size_t(BN) + tid * 4u);
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      if (row < m_live) {
        const int m_idx = m0 + row;
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        const uint4 xu = *(const device uint4*)(h_cur + stream_off + k_local);
        const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
        const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
        const float ir = inv_rms_reg[r];
        float rot_v[8];
        if (WITH_INJ != 0) {
          if constexpr (HC == 4) {
            float4 ia = float4(inj_s[r][0], inj_s[r][1], inj_s[r][2], inj_s[r][3]);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              const bfloat bf0 = bfloat(float(bfloat(float(x0[i]) * ir)) * float(nw0[i]));
              const bfloat bf1 = bfloat(float(bfloat(float(x1[i]) * ir)) * float(nw1[i]));
              const float f0 = float(bf0);
              const float f1 = float(bf1);
              rot_v[i] = (((smask >> i) & 1u) != 0u) ? -f0 : f0;
              rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -f1 : f1;
              ia = metal::fma(float4(f0), float4(iwa[i]), ia);
              ia = metal::fma(float4(f1), float4(iwb[i]), ia);
            }
            inj_s[r][0] = ia[0];
            inj_s[r][1] = ia[1];
            inj_s[r][2] = ia[2];
            inj_s[r][3] = ia[3];
          } else {
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
              const bfloat bf0 = bfloat(float(bfloat(float(x0[i]) * ir)) * float(nw0[i]));
              const bfloat bf1 = bfloat(float(bfloat(float(x1[i]) * ir)) * float(nw1[i]));
              const float f0 = float(bf0);
              const float f1 = float(bf1);
              rot_v[i] = (((smask >> i) & 1u) != 0u) ? -f0 : f0;
              rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -f1 : f1;
              const size_t w0_row = (nw_off + k_local + size_t(i)) * size_t(HC);
              const size_t w1_row = (nw_off + k_local + 4u + size_t(i)) * size_t(HC);
              for (int o = 0; o < HC; ++o) {
                inj_s[r][o] = metal::fma(f0, float(inj_w[w0_row + size_t(o)]), inj_s[r][o]);
                inj_s[r][o] = metal::fma(f1, float(inj_w[w1_row + size_t(o)]), inj_s[r][o]);
              }
            }
          }
        } else {
#pragma clang loop unroll(full)
          for (int i = 0; i < 4; ++i) {
            const bfloat bf0 = bfloat(float(bfloat(float(x0[i]) * ir)) * float(nw0[i]));
            const bfloat bf1 = bfloat(float(bfloat(float(x1[i]) * ir)) * float(nw1[i]));
            const float f0 = float(bf0);
            const float f1 = float(bf1);
            rot_v[i] = (((smask >> i) & 1u) != 0u) ? -f0 : f0;
            rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -f1 : f1;
          }
        }
        TNX_FWHT256(rot_v, 0, lane);
        float t = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) t = metal::max(t, metal::abs(rot_v[i]));
        const float a = simd_max(t);
        const float sv = metal::max(precise::divide(a, 127.0f), FLOOR_S);
        const float inv = precise::divide(1.0f, sv);
        char4 q0, q1;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
          q0[i] = char(clamp(rint(rot_v[i] * inv), -127.0f, 127.0f));
          q1[i] = char(clamp(rint(rot_v[4 + i] * inv), -127.0f, 127.0f));
        }
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) xs_t[row] = sv;
      } else {
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) = uint2(0u, 0u);
        if (lane == 0u) xs_t[row] = 1.0f;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    a_tensor sA(xq_t, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
    auto sW = tW.template slice<FB, BN>(g * FB, 0);
    op_m.run(sA, sW, cT);
#if PART_F16 != 0
    if constexpr (HC > 1) {
      TNX_HC15_ACCUM_TILE(acc_s, xs_t, ws_t);
    } else {
      TNX_HC15_ACCUM_TILE(acc, xs_t, ws_t);
    }
#else
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
        acc[i_] = metal::fma(float(cT[i_]), xs_t[r_c] * ws_t[n_c], acc[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
        acc[i_] = metal::fma(float(cT[i_]), xs_t[r_c] * ws_t[n_c], acc[i_]);
      }
    }
#endif
  }
#if PART_F16 != 0
  if constexpr (HC > 1) {
    TNX_HC15_COMBINE_STREAM_F16(s_idx, HC, acc_pair, acc_s[i_]);
  }
#endif
  if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      if (row < m_live) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) {
          const float ss = simd_sum(inj_s[r][o]);
          if (lane == 0u) inj_t[row * HC + o] += ss;
        }
      }
    }
  }
}
}
#if PART_F16 != 0
#undef TNX_HC15_COMBINE_STREAM_F16
#undef TNX_HC15_ACCUM_TILE
#endif

#if SPLIT_K_PART != 0
if (INJ_FLOATS > 0 && WITH_INJ != 0) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < m_live * HC; idx += NT) {
    const int row = idx / HC;
    const int o = idx % HC;
    const int m_idx = m0 + row;
#if HC_WITH_INJ != 0
    inj_part[(size_t(sk_idx) * size_t(M) + size_t(m_idx)) * size_t(HC) + size_t(o)] = inj_t[row * HC + o];
#endif
  }
}
if (hover) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
}
#if PART_F16 != 0
auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), half>();
if (all_held) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) dT[i_] = half(acc[i_]);
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i_) dT[i_] = half(acc[i_]);
}
if (m_live == BM) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(
      (device half*)down_part + (size_t(sk_idx) * size_t(M) + size_t(m0)) * 256u,
      dextents<int32_t, 2>(256, BM),
      array<int32_t, 2>({1, 256}));
  dT.store(tC);
} else {
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) {
        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = half(acc[i_]);
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) {
        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = half(acc[i_]);
      }
    }
  }
}
#else
auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), float>();
if (all_held) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) dT[i_] = acc[i_];
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i_) dT[i_] = acc[i_];
}
if (m_live == BM) {
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
      (device float*)down_part + (size_t(sk_idx) * size_t(M) + size_t(m0)) * 256u,
      dextents<int32_t, 2>(256, BM),
      array<int32_t, 2>({1, 256}));
  dT.store(tC);
} else {
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) {
        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = acc[i_];
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) {
        down_part[(size_t(sk_idx) * size_t(M) + size_t(m0 + r_c)) * 256u + size_t(n_c)] = acc[i_];
      }
    }
  }
}
#endif
#else
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int idx = int(tid); idx < m_live * HC; idx += NT) {
  const int row = idx / HC;
  const int o = idx % HC;
  const int m_idx = m0 + row;
  if (WITH_INJ != 0) {
    const float raw_bf = float(bfloat(inj_t[row * HC + o]));
    inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf)));
  } else {
    inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(0.0f);
  }
}

if (hover) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
}

threadgroup float* ot = (threadgroup float*)smem;
constexpr int N_OT_CH = BM / OT_ROWS;
ulong ot_mask[(BM <= 64) ? N_OT_CH : 1];
if constexpr (BM <= 64) {
#pragma clang loop unroll(full)
  for (int h = 0; h < N_OT_CH; ++h) ot_mask[h] = 0ul;
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i_);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
      if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i_);
    }
  }
}
for (int h = 0; h < N_OT_CH; ++h) {
  const int row_base = h * OT_ROWS;
  if (row_base >= m_live) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (BM <= 64) {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(ot_mask[h], CAP, cT, i_, r_c, n_c) {
      ot[(r_c - row_base) * OTP + n_c] = acc[i_];
    }
  } else {
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
        const int r = r_c - row_base;
        if (r >= 0 && r < OT_ROWS) {
          ot[r * OTP + n_c] = acc[i_];
        }
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
        const int r = r_c - row_base;
        if (r >= 0 && r < OT_ROWS) {
          ot[r * OTP + n_c] = acc[i_];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int lr = int(sgid); lr < OT_ROWS; lr += NSG) {
    const int row = row_base + lr;
    if (row < m_live) {
      const size_t k_off = size_t(lane) * 8u;
      const threadgroup float4* op = (const threadgroup float4*)(ot + lr * OTP + int(k_off));
      const float4 d0 = op[0];
      const float4 d1 = op[1];
      const int m_out = m0 + row;
      const uint smask = tnx_sign_mask8(k_off);
      float v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float a0 = d0[r];
        const float a1 = d1[r];
        const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
        const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
        v[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
        v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
      }
      TNX_FWHT256(v, 0, lane);

      float t = 0.0f;
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
      const float a = simd_max(t);
      const float sv = hover ? TNX_NAN : metal::max(precise::divide(a, 127.0f), FLOOR_S);
      const float inv = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
        q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
      }
      *(device uint2*)(act_q + size_t(m_out) * 256u + k_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) act_s[m_out] = sv;
    }
  }
}
#endif
}

#elif HC_MODE == 16

// Single-dispatch full-site HC prefill (HC == 4, R == 256, NSG == 4 or 8, BM == 8 or 16):
//   Phase 1: 1-pass optional hcWrite (h_in + prev_out * prev_inj -> h_next) + RMSNorm + inj_w
//            + norm_w + splitmix64 + FWHT256 + INT8 quant in SMEM + NAX down (down_q [256, K], down_s [K/256, 256])
//            + inj output + SiLU + FWHT256 + INT8-RF quant -> act_q_t, act_s_t, ir_t in SMEM.
//   Phase 2: same TG loops d_blk = 0..NB_STREAM-1 (BN=256): NAX up (act_q_t @ up_q^T)
//            + sigmoid(up) * norm(h_cur) + mean_hc -> mixed [1, M, HIDDEN] bf16.
// Grid: (NT, (M + BM - 1) / BM, 1), TG: (NT, 1, 1). M read dynamically from h_in_shape[0].
using namespace mpp::tensor_ops;
static_assert(HC == 4, "HC_MODE 16 requires HC == 4");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 16384, "HIDDEN must be a multiple of 256");
static_assert(BM == 8 || BM == 16, "HC_MODE 16 BM must be 8 or 16");
static_assert(NSG == 4 || NSG == 8, "HC_MODE 16 NSG must be 4 or 8");
static_assert((BM % NSG) == 0, "HC_MODE 16 BM must be divisible by NSG");

constexpr int K = HC * HIDDEN;
constexpr int BN = 256;
constexpr int FB = 256;
constexpr int AK = 256;
constexpr int XQ_STRIDE = FB + 16;
constexpr int ACT_Q_STRIDE = AK + 16;
constexpr int NT = 32 * NSG;
constexpr int NB_STREAM = HIDDEN / FB;
constexpr int ROWS_SG = BM / NSG;
// Hardware NAX tiles pad M < 16 up to at least 16 rows (and potentially 32x32 per SG for BM=8),
// so size CAP >= 32 when BM == 8 so tnx_held_mask<CAP>(cT, hover) never sets hover=true.
constexpr int CAP = (BM == 8) ? 32 : ((BM * BN) / NT);
static_assert(CAP <= 64, "CAP must fit in ulong");
constexpr float FLOOR_S = 1e-20f;

// Persistent SMEM across Phase 1 -> Phase 2: ir_t [HC, BM], act_s_t [BM], act_q_t [BM, ACT_Q_STRIDE].
constexpr int IR_FLOATS = HC * BM;
constexpr int IR_BYTES = IR_FLOATS * 4;
constexpr int ACT_S_BYTES = BM * 4;
constexpr int ACT_Q_BYTES = BM * ACT_Q_STRIDE;
constexpr int PERSIST_BYTES = IR_BYTES + ACT_S_BYTES + ACT_Q_BYTES;

// Phase 1 GEMM loop SMEM (after IR_BYTES; aliases act_s_t + act_q_t + Phase 2 scratch):
constexpr int INJ_FLOATS = BM * HC;
constexpr int XQ_BYTES = BM * XQ_STRIDE;
constexpr int XS_FLOATS = BM;
constexpr int WS_FLOATS = BN;
constexpr int PHASE1_LOOP_BYTES = IR_BYTES + INJ_FLOATS * 4 + 2 * (XQ_BYTES + (XS_FLOATS + WS_FLOATS) * 4);

// Phase 1 epilogue SMEM (after PERSIST_BYTES):
constexpr int OT_ROWS = 8;
constexpr int OTP = 260;
constexpr int N_OT_CH = BM / OT_ROWS;
constexpr int PHASE1_EPI_BYTES = PERSIST_BYTES + OT_ROWS * OTP * 4;

// Phase 2 SMEM (after PERSIST_BYTES):
constexpr int UP_DB = (BM == 8) ? 2 : 1;
constexpr int HTP = BN + 8;
constexpr int H_TILE_ELEMS = BM * HTP;
constexpr int PHASE2_BYTES = PERSIST_BYTES + UP_DB * (BN * 4 + BN * 2 + H_TILE_ELEMS * 2);

constexpr int SMEM_1 = PHASE1_LOOP_BYTES > PHASE1_EPI_BYTES ? PHASE1_LOOP_BYTES : PHASE1_EPI_BYTES;
constexpr int SMEM = SMEM_1 > PHASE2_BYTES ? SMEM_1 : PHASE2_BYTES;
static_assert(SMEM <= 16384, "HC_MODE 16 TG shared memory exceeds 16 KB");

const int M = int(h_in_shape[0]);
const int m0 = int(threadgroup_position_in_grid.y) * BM;
const int m_live = min(BM, M - m0);
if (m_live <= 0) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const float eps = as_type<float>(uint(EPS_BITS));
const float inv_hidden = 1.0f / float(HIDDEN);
const int sg_row0 = int(sgid) * ROWS_SG;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
threadgroup float* ir_t = (threadgroup float*)smem;
// Phase 1 GEMM loop pointers:
threadgroup float* inj_t = ir_t + IR_FLOATS;
threadgroup int8_t* xq_t_base = (threadgroup int8_t*)(inj_t + INJ_FLOATS);
threadgroup float* xs_t_base = (threadgroup float*)(smem + IR_BYTES + INJ_FLOATS * 4 + 2 * XQ_BYTES);
threadgroup float* ws_t_base = xs_t_base + 2 * XS_FLOATS;
// Persistent Phase 1 -> Phase 2 pointers:
threadgroup float* act_s_t = ir_t + IR_FLOATS;
threadgroup int8_t* act_q_t = (threadgroup int8_t*)(act_s_t + BM);
// Phase 1 epilogue scratch:
threadgroup float* ot = (threadgroup float*)(smem + PERSIST_BYTES);
// Phase 2 scratch:
threadgroup float* ws_up_base = (threadgroup float*)(smem + PERSIST_BYTES);
threadgroup bfloat* nw_up_base = (threadgroup bfloat*)(ws_up_base + UP_DB * BN);
threadgroup bfloat* h_tile_base = nw_up_base + UP_DB * BN;

using a_tensor = tensor<threadgroup int8_t, extents<int, FB, BM>, tensor_inline>;
using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor sA0(xq_t_base, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
w_tensor tW(
    (device int8_t*)down_q,
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
auto b0 = tW.template slice<FB, BN>(0, 0);
auto cT = op_m.template get_destination_cooperative_tensor<a_tensor, decltype(b0), int32_t>();

bool hover = false;
const ulong hm = tnx_held_mask<CAP>(cT, hover);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

// ── Phase 1: 1-pass write/norm/inj/down -> inj + SMEM (act_q_t, act_s_t, ir_t) ──
float acc[CAP];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = 0.0f;

for (int idx = int(tid); idx < INJ_FLOATS; idx += NT) inj_t[idx] = 0.0f;

#if HC_WITH_WRITE != 0
#define TNX_HC16_LOAD_F(r_, m_idx_, stream_off_, k_local_, f0_, f1_)                                   \
  do {                                                                                                 \
    const uint4 hu_ = *(const device uint4*)(h_in + (stream_off_) + (k_local_));                       \
    const uint4 pu_ = *(const device uint4*)(prev_out + size_t(m_idx_) * size_t(HIDDEN) + (k_local_)); \
    const float4 p0_ = float4(as_type<vec<bfloat, 4>>(pu_.xy));                                        \
    const float4 p1_ = float4(as_type<vec<bfloat, 4>>(pu_.zw));                                        \
    const float4 h0_ = float4(as_type<vec<bfloat, 4>>(hu_.xy));                                        \
    const float4 h1_ = float4(as_type<vec<bfloat, 4>>(hu_.zw));                                        \
    const vec<bfloat, 4> w0_ = vec<bfloat, 4>(metal::fma(p0_, float4(pinj_reg[(r_)]), h0_));           \
    const vec<bfloat, 4> w1_ = vec<bfloat, 4>(metal::fma(p1_, float4(pinj_reg[(r_)]), h1_));           \
    *(device uint4*)(h_next + (stream_off_) + (k_local_)) = uint4(as_type<uint2>(w0_), as_type<uint2>(w1_)); \
    (f0_) = float4(w0_);                                                                               \
    (f1_) = float4(w1_);                                                                               \
  } while (0)
#else
#define TNX_HC16_LOAD_F(r_, m_idx_, stream_off_, k_local_, f0_, f1_)                                   \
  do {                                                                                                 \
    const uint4 hu_ = *(const device uint4*)(h_in + (stream_off_) + (k_local_));                       \
    (f0_) = float4(as_type<vec<bfloat, 4>>(hu_.xy));                                                   \
    (f1_) = float4(as_type<vec<bfloat, 4>>(hu_.zw));                                                   \
  } while (0)
#endif

#define TNX_HC16_QUANT_BLOCK(b_val_, slot_idx_)                                                        \
  do {                                                                                                 \
    const int b_cur_ = (b_val_);                                                                       \
    const int g_cur_ = s_idx * NB_STREAM + b_cur_;                                                     \
    threadgroup int8_t* xq_t = xq_t_base + (slot_idx_) * XQ_BYTES;                                     \
    threadgroup float* xs_t = xs_t_base + (slot_idx_) * XS_FLOATS;                                     \
    threadgroup float* ws_t = ws_t_base + (slot_idx_) * WS_FLOATS;                                     \
    const size_t k_local = size_t(b_cur_) * 256u + size_t(lane) * 8u;                                  \
    const uint4 nwu = *(const device uint4*)(norm_w + nw_off + k_local);                               \
    const float4 nw0 = float4(as_type<vec<bfloat, 4>>(nwu.xy));                                        \
    const float4 nw1 = float4(as_type<vec<bfloat, 4>>(nwu.zw));                                        \
    const uint smask = tnx_sign_mask8(nw_off + k_local);                                               \
    vec<bfloat, 4> iwa[4];                                                                             \
    vec<bfloat, 4> iwb[4];                                                                             \
    if (WITH_INJ != 0) {                                                                               \
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);             \
      const uint4 iw00 = iw_ptr[0];                                                                    \
      const uint4 iw01 = iw_ptr[1];                                                                    \
      const uint4 iw10 = iw_ptr[2];                                                                    \
      const uint4 iw11 = iw_ptr[3];                                                                    \
      iwa[0] = as_type<vec<bfloat, 4>>(iw00.xy);                                                       \
      iwa[1] = as_type<vec<bfloat, 4>>(iw00.zw);                                                       \
      iwa[2] = as_type<vec<bfloat, 4>>(iw01.xy);                                                       \
      iwa[3] = as_type<vec<bfloat, 4>>(iw01.zw);                                                       \
      iwb[0] = as_type<vec<bfloat, 4>>(iw10.xy);                                                       \
      iwb[1] = as_type<vec<bfloat, 4>>(iw10.zw);                                                       \
      iwb[2] = as_type<vec<bfloat, 4>>(iw11.xy);                                                       \
      iwb[3] = as_type<vec<bfloat, 4>>(iw11.zw);                                                       \
    }                                                                                                  \
    if (tid < 64u) {                                                                                   \
      *(threadgroup float4*)(ws_t + tid * 4u) =                                                        \
          *(const device float4*)(down_s + size_t(g_cur_) * size_t(BN) + tid * 4u);                    \
    }                                                                                                  \
    _Pragma("clang loop unroll(full)")                                                                 \
    for (int r = 0; r < ROWS_SG; ++r) {                                                                \
      const int row = sg_row0 + r;                                                                     \
      if (row < m_live) {                                                                              \
        const int m_idx = m0 + row;                                                                    \
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);       \
        float4 f0_w, f1_w;                                                                             \
        TNX_HC16_LOAD_F(r, m_idx, stream_off, k_local, f0_w, f1_w);                                    \
        ssq[r] += metal::dot(f0_w, f0_w) + metal::dot(f1_w, f1_w);                                     \
        const float4 v0_n = f0_w * nw0;                                                                \
        const float4 v1_n = f1_w * nw1;                                                                \
        float rot_v[8];                                                                                \
        _Pragma("clang loop unroll(full)")                                                             \
        for (int i = 0; i < 4; ++i) {                                                                  \
          rot_v[i] = (((smask >> i) & 1u) != 0u) ? -v0_n[i] : v0_n[i];                                 \
          rot_v[4 + i] = (((smask >> (4 + i)) & 1u) != 0u) ? -v1_n[i] : v1_n[i];                       \
        }                                                                                              \
        if (WITH_INJ != 0) {                                                                           \
          float4 ia = float4(inj_s[r][0], inj_s[r][1], inj_s[r][2], inj_s[r][3]);                      \
          _Pragma("clang loop unroll(full)")                                                           \
          for (int i = 0; i < 4; ++i) {                                                                \
            ia = metal::fma(float4(v0_n[i]), float4(iwa[i]), ia);                                      \
            ia = metal::fma(float4(v1_n[i]), float4(iwb[i]), ia);                                      \
          }                                                                                            \
          inj_s[r][0] = ia[0];                                                                         \
          inj_s[r][1] = ia[1];                                                                         \
          inj_s[r][2] = ia[2];                                                                         \
          inj_s[r][3] = ia[3];                                                                         \
        }                                                                                              \
        TNX_FWHT256(rot_v, 0, lane);                                                                   \
        float t = 0.0f;                                                                                \
        _Pragma("clang loop unroll(full)")                                                             \
        for (int i = 0; i < 8; ++i) t = metal::max(t, metal::abs(rot_v[i]));                           \
        const float a = simd_max(t);                                                                   \
        constexpr float INV_127 = 1.0f / 127.0f;                                                       \
        const float sv = metal::max(a * INV_127, FLOOR_S);                                             \
        const float inv = metal::fast::divide(1.0f, sv);                                               \
        char4 q0, q1;                                                                                  \
        _Pragma("clang loop unroll(full)")                                                             \
        for (int i = 0; i < 4; ++i) {                                                                  \
          q0[i] = char(clamp(rint(rot_v[i] * inv), -127.0f, 127.0f));                                  \
          q1[i] = char(clamp(rint(rot_v[4 + i] * inv), -127.0f, 127.0f));                              \
        }                                                                                              \
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =            \
            uint2(as_type<uint>(q0), as_type<uint>(q1));                                               \
        if (lane == 0u) xs_t[row] = sv;                                                                \
      } else {                                                                                         \
        *(threadgroup uint2*)(xq_t + size_t(row) * size_t(XQ_STRIDE) + size_t(lane) * 8u) =            \
            uint2(0u, 0u);                                                                             \
        if (lane == 0u) xs_t[row] = 1.0f;                                                              \
      }                                                                                                \
    }                                                                                                  \
  } while (0)

for (int s_idx = 0; s_idx < HC; ++s_idx) {
  const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
  float ssq[ROWS_SG];
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS_SG; ++r) ssq[r] = 0.0f;
#if HC_WITH_WRITE != 0
  float pinj_reg[ROWS_SG];
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS_SG; ++r) {
    const int row = sg_row0 + r;
    pinj_reg[r] = (row < m_live) ? float(prev_inj[size_t(m0 + row) * size_t(HC) + size_t(s_idx)]) : 0.0f;
  }
#endif
  float inj_s[ROWS_SG][HC];
  if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
#pragma clang loop unroll(full)
      for (int o = 0; o < HC; ++o) inj_s[r][o] = 0.0f;
    }
  }
  float acc_s[CAP];
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) acc_s[i_] = 0.0f;

  if (s_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  TNX_HC16_QUANT_BLOCK(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b = 0; b < NB_STREAM; ++b) {
    const int g = s_idx * NB_STREAM + b;
    const int cur = b & 1;
    const int nxt = 1 - cur;
    if (b + 1 < NB_STREAM) {
      TNX_HC16_QUANT_BLOCK(b + 1, nxt);
    }
    threadgroup int8_t* xq_cur = xq_t_base + cur * XQ_BYTES;
    threadgroup float* xs_cur = xs_t_base + cur * XS_FLOATS;
    threadgroup float* ws_cur = ws_t_base + cur * WS_FLOATS;
    a_tensor sA(xq_cur, extents<int, FB, BM>(), array<int, 2>({1, XQ_STRIDE}));
    auto sW = tW.template slice<FB, BN>(g * FB, 0);
    op_m.run(sA, sW, cT);
    if (all_held) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
        acc_s[i_] = metal::fma(float(cT[i_]), xs_cur[r_c] * ws_cur[n_c], acc_s[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
        acc_s[i_] = metal::fma(float(cT[i_]), xs_cur[r_c] * ws_cur[n_c], acc_s[i_]);
      }
    }
    if (b + 1 < NB_STREAM) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  float ir_reg[ROWS_SG];
  threadgroup float* ir_cur = ir_t + s_idx * BM;
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS_SG; ++r) {
    const int row = sg_row0 + r;
    if (row < m_live) {
      const float total_sq = simd_sum(ssq[r]);
      const float ir = metal::rsqrt(total_sq * inv_hidden + eps);
      ir_reg[r] = ir;
      if (lane == 0u) ir_cur[row] = ir;
    } else {
      ir_reg[r] = 0.0f;
      if (lane == 0u && row < BM) ir_cur[row] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
      acc[i_] = metal::fma(acc_s[i_], ir_cur[r_c], acc[i_]);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
      acc[i_] = metal::fma(acc_s[i_], ir_cur[r_c], acc[i_]);
    }
  }

  if (WITH_INJ != 0) {
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS_SG; ++r) {
      const int row = sg_row0 + r;
      if (row < m_live) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) {
          const float ss = simd_sum(inj_s[r][o]) * ir_reg[r];
          if (lane == 0u) inj_t[row * HC + o] += ss;
        }
      }
    }
  }
}
#undef TNX_HC16_QUANT_BLOCK
#undef TNX_HC16_LOAD_F

threadgroup_barrier(mem_flags::mem_threadgroup);
for (int idx = int(tid); idx < m_live * HC; idx += NT) {
  const int row = idx / HC;
  const int o = idx % HC;
  const int m_idx = m0 + row;
  if (WITH_INJ != 0) {
    const float raw_bf = float(bfloat(inj_t[row * HC + o]));
    inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf)));
  } else {
    inj[size_t(m_idx) * size_t(HC) + size_t(o)] = bfloat(0.0f);
  }
}
// Wait for inj_t reads before overwriting that SMEM with act_s_t / act_q_t.
threadgroup_barrier(mem_flags::mem_threadgroup);

if (m_live < BM) {
  for (int r = m_live + int(sgid); r < BM; r += NSG) {
    *(threadgroup uint2*)(act_q_t + size_t(r) * size_t(ACT_Q_STRIDE) + size_t(lane) * 8u) = uint2(0u, 0u);
    if (lane == 0u) act_s_t[r] = 1.0f;
  }
}

if (hover) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
}

ulong ot_mask[N_OT_CH];
#pragma clang loop unroll(full)
for (int h = 0; h < N_OT_CH; ++h) ot_mask[h] = 0ul;
if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
    if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i_);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
    if (r_c < m_live) ot_mask[r_c / OT_ROWS] |= (1ul << i_);
  }
}
for (int h = 0; h < N_OT_CH; ++h) {
  const int row_base = h * OT_ROWS;
  if (row_base >= m_live) break;
  if (h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask[h], CAP, cT, i_, r_c, n_c) {
    ot[(r_c - row_base) * OTP + n_c] = acc[i_];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  static_assert((OT_ROWS % NSG) == 0, "HC_MODE 16 OT_ROWS must be divisible by NSG");
  for (int r_e = 0; r_e < OT_ROWS / NSG; ++r_e) {
    const int lr = r_e * NSG + int(sgid);
    const int row = row_base + lr;
    if (row < m_live) {
      const size_t k_off = size_t(lane) * 8u;
      const threadgroup float4* op = (const threadgroup float4*)(ot + lr * OTP + int(k_off));
      const float4 d0 = op[0];
      const float4 d1 = op[1];
      const uint smask = tnx_sign_mask8(k_off);
      float v[8];
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float a0 = d0[r];
        const float a1 = d1[r];
        const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
        const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
        v[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
        v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
      }
      TNX_FWHT256(v, 0, lane);

      float t = 0.0f;
#pragma clang loop unroll(full)
      for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
      const float a = simd_max(t);
      const float sv = hover ? TNX_NAN : metal::max(precise::divide(a, 127.0f), FLOOR_S);
      const float inv = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
        q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
      }
      *(threadgroup uint2*)(act_q_t + size_t(row) * size_t(ACT_Q_STRIDE) + k_off) =
          uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane == 0u) act_s_t[row] = sv;
    }
  }
}

// Phase 1 -> Phase 2: ensure TG's h_next writes and SMEM act_q_t / act_s_t / ir_t are visible.
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

// ── Phase 2: NAX up + sigmoid(up) * norm(h_cur) + mean_hc -> mixed ──
#if HC_WITH_WRITE != 0
const device bfloat* h_cur = h_next;
#else
const device bfloat* h_cur = h_in;
#endif
a_tensor sAct(act_q_t, extents<int, AK, BM>(), array<int, 2>({1, ACT_Q_STRIDE}));

const bool all_live = all_held && (m_live == BM);
ulong live_mask = 0ul;
if (!all_live) {
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
      if (r_c < m_live) live_mask |= (1ul << i);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
      if (r_c < m_live) live_mask |= (1ul << i);
    }
  }
}

constexpr int H_VEC_PER_ROW = BN / 8;
constexpr int H_ROWS_PASS = NT / H_VEC_PER_ROW;
static_assert((NT % H_VEC_PER_ROW) == 0, "HC_MODE 16 h_tile thread geometry");
static_assert((BM % H_ROWS_PASS) == 0, "HC_MODE 16 h_tile pass geometry");
constexpr int H_PREF_CNT = BM / H_ROWS_PASS;
const int hr0 = int(tid / uint(H_VEC_PER_ROW));
const int hc0 = int(tid % uint(H_VEC_PER_ROW)) * 8;
const float inv_hc = 1.0f / float(HC);

for (int d_blk = 0; d_blk < NB_STREAM; ++d_blk) {
  const int d0 = d_blk * BN;
  if (d_blk > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 64u) {
    *(threadgroup float4*)(ws_up_base + tid * 4u) =
        *(const device float4*)(up_s + size_t(d0) + tid * 4u);
  }
  if (tid < 32u) {
    *(threadgroup uint4*)(nw_up_base + tid * 8u) =
        *(const device uint4*)(norm_w + size_t(d0) + tid * 8u);
  }
  {
    const device bfloat* h_s0_base = h_cur + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
    for (int p = 0; p < H_PREF_CNT; ++p) {
      const int r_bm = p * H_ROWS_PASS + hr0;
      *(threadgroup uint4*)(h_tile_base + r_bm * HTP + hc0) = (r_bm < m_live)
          ? *(const device uint4*)(h_s0_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0))
          : uint4(0);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float mix_acc[CAP];
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) mix_acc[i] = 0.0f;

  for (int s = 0; s < HC; ++s) {
    if constexpr (UP_DB == 2) {
      const int cur_b = s & 1;
      const int nxt_b = 1 - cur_b;
      const threadgroup float* ws_s_ptr = ws_up_base + cur_b * BN;
      const threadgroup bfloat* nw_s_ptr = nw_up_base + cur_b * BN;
      const threadgroup bfloat* h_cur_tile = h_tile_base + cur_b * H_TILE_ELEMS;

      if (s + 1 < HC) {
        threadgroup float* ws_nxt = ws_up_base + nxt_b * BN;
        threadgroup bfloat* nw_nxt = nw_up_base + nxt_b * BN;
        threadgroup bfloat* h_nxt_tile = h_tile_base + nxt_b * H_TILE_ELEMS;
        if (tid < 64u) {
          *(threadgroup float4*)(ws_nxt + tid * 4u) =
              *(const device float4*)(up_s + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + tid * 4u);
        }
        if (tid < 32u) {
          *(threadgroup uint4*)(nw_nxt + tid * 8u) =
              *(const device uint4*)(norm_w + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + tid * 8u);
        }
        const device bfloat* h_nxt_base = h_cur + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_bm = p * H_ROWS_PASS + hr0;
          *(threadgroup uint4*)(h_nxt_tile + r_bm * HTP + hc0) = (r_bm < m_live)
              ? *(const device uint4*)(h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0))
              : uint4(0);
        }
      }

      w_tensor tW_up(
          (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW_up = tW_up.template slice<AK, BN>(0, 0);
      op_m.run(sAct, sW_up, cT);

      const threadgroup float* ir_s_ptr = ir_t + s * BM;
      if (all_live) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
          const float u_val = float(cT[i]) * act_s_t[r] * ws_s_ptr[col];
          const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
          const float n_norm = float(bfloat(float(h_cur_tile[r * HTP + col]) * ir_s_ptr[r]));
          const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col])));
          mix_acc[i] = metal::fma(sig, n_v, mix_acc[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
          const float u_val = float(cT[i]) * act_s_t[r] * ws_s_ptr[col];
          const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
          const float n_norm = float(bfloat(float(h_cur_tile[r * HTP + col]) * ir_s_ptr[r]));
          const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col])));
          mix_acc[i] = metal::fma(sig, n_v, mix_acc[i]);
        }
      }
      if (s + 1 < HC) threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      constexpr int WS_PREF_CNT = BN / NT;
      static_assert((BN % NT) == 0, "HC_MODE 16 ws_pref geometry");
      float ws_pref[WS_PREF_CNT];
      uint4 nw_pref = uint4(0);
      uint4 h_pref[H_PREF_CNT];
      if (s + 1 < HC) {
#pragma clang loop unroll(full)
        for (int wp = 0; wp < WS_PREF_CNT; ++wp) {
          ws_pref[wp] = up_s[size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(wp * NT) + size_t(tid)];
        }
        if (tid < 32u) {
          nw_pref = *(const device uint4*)(norm_w + size_t(s + 1) * size_t(HIDDEN) + size_t(d0) + size_t(tid) * 8u);
        }
        const device bfloat* h_nxt_base = h_cur + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0);
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_bm = p * H_ROWS_PASS + hr0;
          h_pref[p] = (r_bm < m_live)
              ? *(const device uint4*)(h_nxt_base + size_t(r_bm) * size_t(HC * HIDDEN) + size_t(hc0))
              : uint4(0);
        }
      }

      w_tensor tW_up(
          (device int8_t*)up_q + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW_up = tW_up.template slice<AK, BN>(0, 0);
      op_m.run(sAct, sW_up, cT);

      const threadgroup float* ir_s_ptr = ir_t + s * BM;
      if (all_live) {
#pragma clang loop unroll(full)
        TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
          const float u_val = float(cT[i]) * act_s_t[r] * ws_up_base[col];
          const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
          const float n_norm = float(bfloat(float(h_tile_base[r * HTP + col]) * ir_s_ptr[r]));
          const float n_v = float(bfloat(n_norm * float(nw_up_base[col])));
          mix_acc[i] = metal::fma(sig, n_v, mix_acc[i]);
        }
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
          const float u_val = float(cT[i]) * act_s_t[r] * ws_up_base[col];
          const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
          const float n_norm = float(bfloat(float(h_tile_base[r * HTP + col]) * ir_s_ptr[r]));
          const float n_v = float(bfloat(n_norm * float(nw_up_base[col])));
          mix_acc[i] = metal::fma(sig, n_v, mix_acc[i]);
        }
      }
      if (s + 1 < HC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int wp = 0; wp < WS_PREF_CNT; ++wp) {
          ws_up_base[wp * NT + int(tid)] = ws_pref[wp];
        }
        if (tid < 32u) {
          *(threadgroup uint4*)(nw_up_base + tid * 8u) = nw_pref;
        }
#pragma clang loop unroll(full)
        for (int p = 0; p < H_PREF_CNT; ++p) {
          const int r_ht = p * H_ROWS_PASS + hr0;
          *(threadgroup uint4*)(h_tile_base + r_ht * HTP + hc0) = h_pref[p];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (hover) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) mix_acc[i] = TNX_NAN;
  } else {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) mix_acc[i] *= inv_hc;
  }

  constexpr int ot_slot = (UP_DB == 2) ? (1 - ((HC - 1) & 1)) : 0;
  threadgroup bfloat* ot_mix = h_tile_base + ot_slot * H_TILE_ELEMS;
  if constexpr (UP_DB == 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (all_live) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
      ot_mix[r_c * HTP + n_c] = bfloat(mix_acc[i]);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r_c, n_c) {
      ot_mix[r_c * HTP + n_c] = bfloat(mix_acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int p = 0; p < H_PREF_CNT; ++p) {
    const int r_bm = p * H_ROWS_PASS + hr0;
    if (r_bm < m_live) {
      *(device uint4*)(mixed + size_t(m0 + r_bm) * size_t(HIDDEN) + size_t(d0) + size_t(hc0)) =
          *(const threadgroup uint4*)(ot_mix + r_bm * HTP + hc0);
    }
  }
}

#elif HC_MODE == 17

#ifndef HC_WITH_INJ_REDUCE
#define HC_WITH_INJ_REDUCE 0
#endif
#ifndef HC_SUM_PARTIALS
#define HC_SUM_PARTIALS 0
#endif

// Wave 4B HC L2 Zero-TG-Reduce Vectorized Decode (`TNX_HC_L2_U2V=1|2|3`):
//   - 4 lanes per output element, each lane reading 64 contiguous int8 weights via 4x 16B uint4 loads,
//     with ZERO threadgroup-memory reduction (only simd_shuffle_xor ^1 and ^2).
//   - Pre-issues uint4 weight loads BEFORE down_part sum + SiLU + FWHT256 + single threadgroup_barrier.
//   - U2V_MODE == 1: col = lane >> 2 (8 cols/SG), sub = lane & 3u, NSG=4 (32 cols/TG, fixed grid), pipelined s=0..HC-1.
//   - U2V_MODE == 2: col = lane >> 2 (8 cols/SG), sub = lane & 3u, NSG=4 on persistent 80-TG grid (1 wave on 80 cores).
//   - U2V_MODE == 3: stock u2v exact (part = lane & 3u, h = (lane >> 2) & 3u, cl = lane >> 4, NSG=8, 100% pre-issued before barrier).
static_assert(HC >= 1 && HC <= 8, "HC");
static_assert(BM >= 1 && BM <= 8, "BM must be 1..8");
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");
static_assert(U2V_MODE == 1 || U2V_MODE == 2 || U2V_MODE == 3, "U2V_MODE must be 1, 2, or 3");
static_assert((HIDDEN % 8) == 0, "HIDDEN must be a multiple of 8");
static_assert(U2V_MODE != 1 || (HIDDEN % (NSG * 8)) == 0, "U2V_MODE==1 requires HIDDEN divisible by NSG*8");
static_assert(U2V_MODE != 3 || (HC == 4 && (HIDDEN % (NSG * 2)) == 0), "U2V_MODE==3 requires HC==4 and HIDDEN divisible by NSG*2");

const uint tg_x = threadgroup_position_in_grid.x;
const int m_base = int(threadgroup_position_in_grid.y) * BM;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

threadgroup bfloat act_tg[BM * 256] __attribute__((aligned(16)));

if constexpr (U2V_MODE == 3) {
  const uint part = lane & 3u;
  const uint h = (lane >> 2) & 3u;
  const uint cl = lane >> 4;
  const uint j = tg_x * uint(NSG * 2) + sgid * 2u + cl;
  const size_t wrow = (UP_JHS != 0) ? (size_t(j) * 4u + size_t(h)) : (size_t(h) * size_t(HIDDEN) + size_t(j));

  // Pre-issue all 4 contiguous uint4 weight loads (64 int8/lane) + up_s + n4 before act_tg computation.
  const device uint4* wq4 = (const device uint4*)(up_q + wrow * 256u) + part * 4u;
  uint4 wv[4];
  wv[0] = wq4[0];
  wv[1] = wq4[1];
  wv[2] = wq4[2];
  wv[3] = wq4[3];
  const float up_sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
  float xnv[BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    xnv[r] = (part == 0u) ? float(n4[(size_t(m_base + r) * 4u + size_t(h)) * size_t(HIDDEN) + size_t(j)]) : 0.0f;
  }

  for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
    const int m_row = m_base + m_i;
    float act[8];
#if HC_SUM_PARTIALS != 0
    float4 dp0 = float4(0.0f);
    float4 dp1 = float4(0.0f);
    const int n_parts = down_part_shape[1];
    for (int s_i = 0; s_i < n_parts; ++s_i) {
      const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
      dp0 += *(const device float4*)(down_part + dp_off);
      dp1 += *(const device float4*)(down_part + dp_off + 4u);
    }
    const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
    const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
    const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
    const uint4 du = *(const device uint4*)(down_out + down_off);
    const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
    const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
    const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float a0 = float(d0_v[r]);
      const float a1 = float(d1_v[r]);
      const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
      const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
      act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
      act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
    }
    TNX_FWHT256(act, 0, lane);
    const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
    const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
    *(threadgroup uint4*)(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
  }
#if HC_WITH_INJ_REDUCE != 0
  if (tg_x == 0u) {
    TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, HC, NSG, sgid, lane);
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc_v[BM];
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) acc_v[r] = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const uint k0 = part * 64u + uint(i) * 16u;
    const char4 c0 = as_type<char4>(wv[i].x);
    const char4 c1 = as_type<char4>(wv[i].y);
    const char4 c2 = as_type<char4>(wv[i].z);
    const char4 c3 = as_type<char4>(wv[i].w);
    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
    for (int r = 0; r < BM; ++r) {
      const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + size_t(r) * 256u + k0);
      const uint4 av0 = ap4[0];
      const uint4 av1 = ap4[1];
      acc_v[r] += metal::dot(w0, float4(as_type<vec<bfloat, 4>>(av0.xy))) +
                  metal::dot(w1, float4(as_type<vec<bfloat, 4>>(av0.zw))) +
                  metal::dot(w2, float4(as_type<vec<bfloat, 4>>(av1.xy))) +
                  metal::dot(w3, float4(as_type<vec<bfloat, 4>>(av1.zw)));
    }
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < BM; ++r) {
    float a = acc_v[r];
    a += simd_shuffle_xor(a, ushort(1));
    a += simd_shuffle_xor(a, ushort(2));
    float mv = 0.0f;
    if (part == 0u) {
      const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc)));
      mv = sig * xnv[r];
    }
    mv += simd_shuffle_xor(mv, ushort(4));
    mv += simd_shuffle_xor(mv, ushort(8));
    if ((lane & 15u) == 0u) {
      mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mv * 0.25f);
    }
  }
} else {
  constexpr uint N_TILES = uint(HIDDEN / 8);
  constexpr uint NTG_P = 80u;
  if constexpr (U2V_MODE == 2) {
    if (tg_x >= NTG_P) return;
  }
  const uint tile_lo = (U2V_MODE == 2) ? ((tg_x * N_TILES) / NTG_P) : (tg_x * uint(NSG));
  const uint tile_hi = (U2V_MODE == 2) ? (((tg_x + 1u) * N_TILES) / NTG_P) : (tile_lo + uint(NSG));
  const uint col = lane >> 2;
  const uint sub = lane & 3u;
  const uint tile0 = tile_lo + sgid;
  const bool has_tile0 = (tile0 < tile_hi);

  // Pre-issue all 4 contiguous uint4 weight loads + up_s for stream 0 BEFORE act_tg + barrier.
  uint4 wv_init[4] = { uint4(0), uint4(0), uint4(0), uint4(0) };
  float up_s_init = 0.0f;
  if (has_tile0) {
    const uint j0 = tile0 * 8u + col;
    const size_t wrow0 = (UP_JHS != 0) ? (size_t(j0) * size_t(HC)) : size_t(j0);
    const device uint4* wq4_0 = (const device uint4*)(up_q + wrow0 * 256u) + sub * 4u;
    wv_init[0] = wq4_0[0];
    wv_init[1] = wq4_0[1];
    wv_init[2] = wq4_0[2];
    wv_init[3] = wq4_0[3];
    up_s_init = (sub == 0u) ? float(up_s[wrow0]) : 0.0f;
  }

  for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
    const int m_row = m_base + m_i;
    float act[8];
#if HC_SUM_PARTIALS != 0
    float4 dp0 = float4(0.0f);
    float4 dp1 = float4(0.0f);
    const int n_parts = down_part_shape[1];
    for (int s_i = 0; s_i < n_parts; ++s_i) {
      const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
      dp0 += *(const device float4*)(down_part + dp_off);
      dp1 += *(const device float4*)(down_part + dp_off + 4u);
    }
    const vec<bfloat, 4> d0_v = vec<bfloat, 4>(bfloat(dp0[0]), bfloat(dp0[1]), bfloat(dp0[2]), bfloat(dp0[3]));
    const vec<bfloat, 4> d1_v = vec<bfloat, 4>(bfloat(dp1[0]), bfloat(dp1[1]), bfloat(dp1[2]), bfloat(dp1[3]));
#else
    const size_t down_off = size_t(m_row) * 256u + size_t(lane) * 8u;
    const uint4 du = *(const device uint4*)(down_out + down_off);
    const vec<bfloat, 4> d0_v = as_type<vec<bfloat, 4>>(du.xy);
    const vec<bfloat, 4> d1_v = as_type<vec<bfloat, 4>>(du.zw);
#endif
    const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float a0 = float(d0_v[r]);
      const float a1 = float(d1_v[r]);
      const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
      const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
      act[r] = (((smask >> r) & 1u) != 0u) ? -sw0 : sw0;
      act[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -sw1 : sw1;
    }
    TNX_FWHT256(act, 0, lane);
    const vec<bfloat, 4> ab0 = vec<bfloat, 4>(bfloat(act[0]), bfloat(act[1]), bfloat(act[2]), bfloat(act[3]));
    const vec<bfloat, 4> ab1 = vec<bfloat, 4>(bfloat(act[4]), bfloat(act[5]), bfloat(act[6]), bfloat(act[7]));
    *(threadgroup uint4*)(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) = uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
  }
#if HC_WITH_INJ_REDUCE != 0
  if (tg_x == 0u) {
    TNX_HC_REDUCE_INJ(inj_part, int(inj_part_shape[2]), inj, m_base, BM, HC, NSG, sgid, lane);
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint tile_id = tile0; tile_id < tile_hi; tile_id += uint(NSG)) {
    const uint j = tile_id * 8u + col;
    float mix_acc[BM];
#pragma clang loop unroll(full)
    for (int r = 0; r < BM; ++r) mix_acc[r] = 0.0f;

    uint4 wv_cur[4];
    float up_sc_cur;
    if (tile_id == tile0) {
      wv_cur[0] = wv_init[0];
      wv_cur[1] = wv_init[1];
      wv_cur[2] = wv_init[2];
      wv_cur[3] = wv_init[3];
      up_sc_cur = up_s_init;
    } else {
      const size_t wrow_s0 = (UP_JHS != 0) ? (size_t(j) * size_t(HC)) : size_t(j);
      const device uint4* wq4_s0 = (const device uint4*)(up_q + wrow_s0 * 256u) + sub * 4u;
      wv_cur[0] = wq4_s0[0];
      wv_cur[1] = wq4_s0[1];
      wv_cur[2] = wq4_s0[2];
      wv_cur[3] = wq4_s0[3];
      up_sc_cur = (sub == 0u) ? float(up_s[wrow_s0]) : 0.0f;
    }

    for (int s = 0; s < HC; ++s) {
      uint4 wv_nxt[4] = { uint4(0), uint4(0), uint4(0), uint4(0) };
      float up_sc_nxt = 0.0f;
      if (s + 1 < HC) {
        const size_t wrow_n = (UP_JHS != 0)
            ? (size_t(j) * size_t(HC) + size_t(s + 1))
            : (size_t(s + 1) * size_t(HIDDEN) + size_t(j));
        const device uint4* wq4_n = (const device uint4*)(up_q + wrow_n * 256u) + sub * 4u;
        wv_nxt[0] = wq4_n[0];
        wv_nxt[1] = wq4_n[1];
        wv_nxt[2] = wq4_n[2];
        wv_nxt[3] = wq4_n[3];
        up_sc_nxt = (sub == 0u) ? float(up_s[wrow_n]) : 0.0f;
      }

      float acc[BM];
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) acc[r] = 0.0f;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const uint k0 = sub * 64u + uint(i) * 16u;
        const char4 c0 = as_type<char4>(wv_cur[i].x);
        const char4 c1 = as_type<char4>(wv_cur[i].y);
        const char4 c2 = as_type<char4>(wv_cur[i].z);
        const char4 c3 = as_type<char4>(wv_cur[i].w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
        for (int r = 0; r < BM; ++r) {
          const threadgroup uint4* ap4 = (const threadgroup uint4*)(act_tg + size_t(r) * 256u + k0);
          const uint4 av0 = ap4[0];
          const uint4 av1 = ap4[1];
          acc[r] += metal::dot(w0, float4(as_type<vec<bfloat, 4>>(av0.xy))) +
                    metal::dot(w1, float4(as_type<vec<bfloat, 4>>(av0.zw))) +
                    metal::dot(w2, float4(as_type<vec<bfloat, 4>>(av1.xy))) +
                    metal::dot(w3, float4(as_type<vec<bfloat, 4>>(av1.zw)));
        }
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        float a = acc[r];
        a += simd_shuffle_xor(a, ushort(1));
        a += simd_shuffle_xor(a, ushort(2));
        if (sub == 0u) {
          const float sig = 1.0f / (1.0f + metal::fast::exp(-(a * up_sc_cur)));
          const float xn = float(n4[(size_t(m_base + r) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(j)]);
          mix_acc[r] = metal::fma(sig, xn, mix_acc[r]);
        }
      }
      wv_cur[0] = wv_nxt[0];
      wv_cur[1] = wv_nxt[1];
      wv_cur[2] = wv_nxt[2];
      wv_cur[3] = wv_nxt[3];
      up_sc_cur = up_sc_nxt;
    }

    if (sub == 0u) {
      const float inv_hc = 1.0f / float(HC);
#pragma clang loop unroll(full)
      for (int r = 0; r < BM; ++r) {
        mixed[size_t(m_base + r) * size_t(HIDDEN) + size_t(j)] = bfloat(mix_acc[r] * inv_hc);
      }
    }
  }
}

#elif HC_MODE == 18

// Wave 4B HC L1 Load-First RPS=1 KSPLIT=1 High-BW Decode (`TNX_HC_L1_FAST=1|2|3`):
//   - Forces KSPLIT=1 (down_part is [M, HC, N_DOWN], halving partials), ROWS_SG=1, NSG=8 (132 TGs, or 128 TGs with FAST3=1) or NSG=4 (260 TGs).
//   - Pre-issues ALL down_q (4x uint4/lane) + down_s (4x f32/lane) + norm_w BEFORE RMSNorm/FWHT256 and reuses across BM=M (M=1..8).
//   - Holds x in uint4 registers across RMSNorm (no SMEM roundtrip), 4 KB SMEM (rot_s[HIDDEN]), 2 barriers/row, deferred device stores.
//   - When FAST3=1: eliminates the 4-TG !is_down tail; rg=0..7 (8 of N_RG is_down TGs/stream) write h_next, n4, and inj_part[M, HC, 8*HC] directly from registers.
static_assert(NSG == 4 || NSG == 8, "HC_MODE 18 requires NSG == 4 or 8");
static_assert(BM >= 1 && BM <= 8, "HC_MODE 18 requires BM 1..8");
static_assert(HIDDEN >= 512 && HIDDEN <= 2048 && (HIDDEN % 512) == 0, "HC_MODE 18 requires HIDDEN multiple of 512 up to 2048");
static_assert(HC >= 1 && HC <= 16, "HC");
static_assert((N_DOWN % NSG) == 0 && N_DOWN >= NSG, "N_DOWN must be a multiple of NSG");

constexpr int NB_STREAM = HIDDEN / 256;
constexpr int N_PAIRS = NB_STREAM / 2;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;
constexpr int N_RG = N_DOWN / NSG;
static_assert(FAST3 == 0 || N_RG >= 8, "HC_MODE 18 FAST3 requires N_DOWN / NSG >= 8");
static_assert(ROW_PAR == 0 || BM == 1 || BM == 2, "HC_MODE 18 ROW_PAR requires BM == 1 or 2");

// Dual-die row-parallel layout (#1751, ROW_PAR != 0): grid.x = ceil(M/BM) row groups (fastest-varying to keep
// each down_q weight tile hot across all M tokens), grid.y = total_tgs with injection TGs first.
const int tg_x = (ROW_PAR != 0) ? int(threadgroup_position_in_grid.y) : int(threadgroup_position_in_grid.x);
const int m_base = (ROW_PAR != 0) ? (int(threadgroup_position_in_grid.x) * BM) : (int(threadgroup_position_in_grid.y) * BM);
size_t h_elems_18 = 1u;
for (int d_i = 0; d_i < int(h_in_ndim); ++d_i) h_elems_18 *= size_t(h_in_shape[d_i]);
const int m_tot = int(h_elems_18 / size_t(HC * HIDDEN));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const float eps = as_type<float>(uint(EPS_BITS));

if constexpr (FAST3 != 0) {
  if (tg_x >= HC * N_RG) return;
} else {
  if (tg_x >= HC * (N_RG + 1)) return;
}
const bool is_down = (FAST3 != 0) ? true : (tg_x >= HC);
const int d_idx = (FAST3 != 0) ? tg_x : (tg_x - HC);
// Stream-interleaved down TG order (like stock hc_decode2_nd): 4 TGs for (rg, s=0..3) read contiguous down_q rows.
const int s_idx = is_down ? (d_idx % HC) : tg_x;
const int rg = is_down ? (d_idx / HC) : 0;
const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);

threadgroup float red[2 * NSG];
threadgroup union {
  bfloat rot_s[HIDDEN];
  float red_inj[2 * NSG * HC];
} smem __attribute__((aligned(16)));

if (is_down) {
  const uint half_sg = lane >> 4;
  const uint sub = lane & 15u;
  const int n = rg * NSG + int(sgid);
  const size_t ds_base = size_t(s_idx) * size_t(NB_STREAM);
  const device int8_t* w_row = down_q + size_t(n) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN);

  // Pre-issue ALL down_q uint4 + down_s loads BEFORE RMSNorm/FWHT256 and reuse across all BM rows.
  uint4 wq_pre[N_PAIRS];
  float ds_pre[N_PAIRS];
#pragma clang loop unroll(full)
  for (int step = 0; step < N_PAIRS; ++step) {
    const uint g_loc = uint(step) * 2u + half_sg;
    const uint k_loc = g_loc * 256u + sub * 16u;
    wq_pre[step] = *(const device uint4*)(w_row + k_loc);
    ds_pre[step] = down_s[(ds_base + size_t(g_loc)) * size_t(N_DOWN) + size_t(n)];
  }

  // Pre-load norm_w and sign masks once for all BM rows.
  uint4 nw_pre[MAX_C];
  uint smask_pre[MAX_C];
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB_STREAM) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      nw_pre[c] = *(const device uint4*)(norm_w + nw_off + k_local);
      smask_pre[c] = tnx_sign_mask8(nw_off + k_local);
    } else {
      nw_pre[c] = uint4(0);
      smask_pre[c] = 0u;
    }
  }

  uint4 iw_fast3[4] = { uint4(0), uint4(0), uint4(0), uint4(0) };
  if constexpr (FAST3 != 0 && WITH_INJ != 0 && HC == 4) {
    if (rg < 8 && rg < NB_STREAM && int(sgid) == (rg % NSG)) {
      const size_t k_local = size_t(rg) * 256u + size_t(lane) * 8u;
      const device uint4* iw4 = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
      iw_fast3[0] = iw4[0];
      iw_fast3[1] = iw4[1];
      iw_fast3[2] = iw4[2];
      iw_fast3[3] = iw4[3];
    }
  }

  float out_dp[BM];
#pragma clang loop unroll(full)
  for (int bm_i = 0; bm_i < BM; ++bm_i) out_dp[bm_i] = 0.0f;
  for (int bm_i = 0; bm_i < BM; ++bm_i) {
    const int m_idx = m_base + bm_i;
    if (m_idx >= m_tot) break;
    const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
    const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
    const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
#endif
    uint4 x_reg[MAX_C];
    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
        const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
        const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
        const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
        const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
        const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
        vec<bfloat, 4> w0, w1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
          const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
          w0[r] = bf0;
          w1[r] = bf1;
          sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
          sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
        }
        x_reg[c] = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
#else
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float v0 = float(h0[r]);
          const float v1 = float(h1[r]);
          sum_sq = metal::fma(v0, v0, sum_sq);
          sum_sq = metal::fma(v1, v1, sum_sq);
        }
        x_reg[c] = hu;
#endif
      } else {
        x_reg[c] = uint4(0);
      }
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float* red_cur = red + (bm_i & 1) * NSG;
    if (lane == 0u) red_cur[sgid] = sum_sq;
    // Barrier 1: synchronizes red_cur AND guarantees all threads finished reading rot_s from bm_i - 1.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < NSG; ++i) total_sq += red_cur[i];
    const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_rot = size_t(b) * 256u + size_t(lane) * 8u;
        const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(x_reg[c].xy);
        const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(x_reg[c].zw);
        const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nw_pre[c].xy);
        const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nw_pre[c].zw);
        const uint smask = smask_pre[c];
        float rot_v[8];
        vec<bfloat, 4> n4_0, n4_1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const bfloat bf0 = bfloat(float(bfloat(float(x0[r]) * inv_rms)) * float(nw0[r]));
          const bfloat bf1 = bfloat(float(bfloat(float(x1[r]) * inv_rms)) * float(nw1[r]));
          n4_0[r] = bf0;
          n4_1[r] = bf1;
          rot_v[r] = (((smask >> r) & 1u) != 0u) ? -float(bf0) : float(bf0);
          rot_v[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -float(bf1) : float(bf1);
        }
        TNX_FWHT256(rot_v, 0, lane);
        const vec<bfloat, 4> rb0 = vec<bfloat, 4>(bfloat(rot_v[0]), bfloat(rot_v[1]), bfloat(rot_v[2]), bfloat(rot_v[3]));
        const vec<bfloat, 4> rb1 = vec<bfloat, 4>(bfloat(rot_v[4]), bfloat(rot_v[5]), bfloat(rot_v[6]), bfloat(rot_v[7]));
        *(threadgroup uint4*)(smem.rot_s + k_rot) = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));
        if constexpr (FAST3 != 0) {
          if (rg < 8 && b == rg) {
#if HC_WITH_WRITE != 0
            *(device uint4*)(h_next + stream_off + k_rot) = x_reg[c];
#endif
            *(device uint4*)(n4 + stream_off + k_rot) = uint4(as_type<uint2>(n4_0), as_type<uint2>(n4_1));
            if constexpr (WITH_INJ != 0) {
              float inj_acc[HC];
#pragma clang loop unroll(full)
              for (int o = 0; o < HC; ++o) inj_acc[o] = 0.0f;
              if constexpr (HC == 4) {
                float4 ia = float4(0.0f);
                ia = metal::fma(float4(float(n4_0[0])), float4(as_type<vec<bfloat, 4>>(iw_fast3[0].xy)), ia);
                ia = metal::fma(float4(float(n4_0[1])), float4(as_type<vec<bfloat, 4>>(iw_fast3[0].zw)), ia);
                ia = metal::fma(float4(float(n4_0[2])), float4(as_type<vec<bfloat, 4>>(iw_fast3[1].xy)), ia);
                ia = metal::fma(float4(float(n4_0[3])), float4(as_type<vec<bfloat, 4>>(iw_fast3[1].zw)), ia);
                ia = metal::fma(float4(float(n4_1[0])), float4(as_type<vec<bfloat, 4>>(iw_fast3[2].xy)), ia);
                ia = metal::fma(float4(float(n4_1[1])), float4(as_type<vec<bfloat, 4>>(iw_fast3[2].zw)), ia);
                ia = metal::fma(float4(float(n4_1[2])), float4(as_type<vec<bfloat, 4>>(iw_fast3[3].xy)), ia);
                ia = metal::fma(float4(float(n4_1[3])), float4(as_type<vec<bfloat, 4>>(iw_fast3[3].zw)), ia);
                inj_acc[0] = ia[0];
                inj_acc[1] = ia[1];
                inj_acc[2] = ia[2];
                inj_acc[3] = ia[3];
              } else {
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                  const size_t w0_row = (nw_off + k_rot + size_t(r)) * size_t(HC);
                  const size_t w1_row = (nw_off + k_rot + 4u + size_t(r)) * size_t(HC);
                  for (int o = 0; o < HC; ++o) {
                    inj_acc[o] = metal::fma(float(n4_0[r]), float(inj_w[w0_row + size_t(o)]), inj_acc[o]);
                    inj_acc[o] = metal::fma(float(n4_1[r]), float(inj_w[w1_row + size_t(o)]), inj_acc[o]);
                  }
                }
              }
#pragma clang loop unroll(full)
              for (int o = 0; o < HC; ++o) {
                const float ss = simd_sum(inj_acc[o]);
                if (lane == 0u) {
                  inj_part[(size_t(m_idx) * size_t(HC) + size_t(o)) * size_t(HC * 8) + size_t(s_idx * 8 + rg)] = ss;
                }
              }
            } else if (lane == 0u) {
#pragma clang loop unroll(full)
              for (int o = 0; o < HC; ++o) {
                inj_part[(size_t(m_idx) * size_t(HC) + size_t(o)) * size_t(HC * 8) + size_t(s_idx * 8 + rg)] = 0.0f;
              }
            }
          }
        }
      }
    }
    if constexpr (FAST3 != 0) {
      if (rg < 8 && rg >= NB_STREAM && sgid == 0u && lane == 0u) {
#pragma clang loop unroll(full)
        for (int o = 0; o < HC; ++o) {
          inj_part[(size_t(m_idx) * size_t(HC) + size_t(o)) * size_t(HC * 8) + size_t(s_idx * 8 + rg)] = 0.0f;
        }
      }
    }
    // Barrier 2: all blocks written to smem.rot_s.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
#pragma clang loop unroll(full)
    for (int step = 0; step < N_PAIRS; ++step) {
      const uint k_rot = (uint(step) * 2u + half_sg) * 256u + sub * 16u;
      const threadgroup uint4* rp4 = (const threadgroup uint4*)(smem.rot_s + k_rot);
      const uint4 rv0 = rp4[0];
      const uint4 rv1 = rp4[1];
      const float4 r0 = float4(as_type<vec<bfloat, 4>>(rv0.xy));
      const float4 r1 = float4(as_type<vec<bfloat, 4>>(rv0.zw));
      const float4 r2 = float4(as_type<vec<bfloat, 4>>(rv1.xy));
      const float4 r3 = float4(as_type<vec<bfloat, 4>>(rv1.zw));
      const char4 c0 = as_type<char4>(wq_pre[step].x);
      const char4 c1 = as_type<char4>(wq_pre[step].y);
      const char4 c2 = as_type<char4>(wq_pre[step].z);
      const char4 c3 = as_type<char4>(wq_pre[step].w);
      const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
      const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
      const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
      const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
      const float d = metal::dot(w0, r0) + metal::dot(w1, r1) + metal::dot(w2, r2) + metal::dot(w3, r3);
      acc = metal::fma(d, ds_pre[step], acc);
    }
    out_dp[bm_i] = simd_sum(acc);
  }

  // Device stores come last so no subsequent device load waits on an aliasing store.
  if (lane == 0u) {
#pragma clang loop unroll(full)
    for (int bm_i = 0; bm_i < BM; ++bm_i) {
      const int m_idx = m_base + bm_i;
      if (m_idx < m_tot) {
        down_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(N_DOWN) + size_t(n)] = out_dp[bm_i];
      }
    }
  }
} else {
  // Dedicated 1 TG per stream for h_next, n4, and inj_part (norm_w and HC==4 inj_w pre-loaded once across BM rows).
  uint4 nw_pre[MAX_C];
  uint4 iw_pre[MAX_C][(WITH_INJ != 0 && HC == 4) ? 4 : 1];
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int b = c * NSG + int(sgid);
    if (b < NB_STREAM) {
      const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
      nw_pre[c] = *(const device uint4*)(norm_w + nw_off + k_local);
      if constexpr (WITH_INJ != 0 && HC == 4) {
        const device uint4* iw4 = (const device uint4*)(inj_w + (nw_off + k_local) * 4u);
        iw_pre[c][0] = iw4[0];
        iw_pre[c][1] = iw4[1];
        iw_pre[c][2] = iw4[2];
        iw_pre[c][3] = iw4[3];
      }
    } else {
      nw_pre[c] = uint4(0);
    }
  }

  for (int bm_i = 0; bm_i < BM; ++bm_i) {
    const int m_idx = m_base + bm_i;
    if (m_idx >= m_tot) break;
    const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
    const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
    const float inj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
#endif
    uint4 x_reg[MAX_C];
    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const uint4 hu = *(const device uint4*)(h_in + stream_off + k_local);
        const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
        const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
        const uint4 pu = *(const device uint4*)(prev_out + out_off + k_local);
        const vec<bfloat, 4> p0 = as_type<vec<bfloat, 4>>(pu.xy);
        const vec<bfloat, 4> p1 = as_type<vec<bfloat, 4>>(pu.zw);
        vec<bfloat, 4> w0, w1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
          const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
          w0[r] = bf0;
          w1[r] = bf1;
          sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
          sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
        }
        x_reg[c] = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
#else
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float v0 = float(h0[r]);
          const float v1 = float(h1[r]);
          sum_sq = metal::fma(v0, v0, sum_sq);
          sum_sq = metal::fma(v1, v1, sum_sq);
        }
        x_reg[c] = hu;
#endif
      } else {
        x_reg[c] = uint4(0);
      }
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float* red_cur = red + (bm_i & 1) * NSG;
    if (lane == 0u) red_cur[sgid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < NSG; ++i) total_sq += red_cur[i];
    const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

    float inj_acc[HC];
#pragma clang loop unroll(full)
    for (int o = 0; o < HC; ++o) inj_acc[o] = 0.0f;

    uint4 n4_reg[MAX_C];
#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
        const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(x_reg[c].xy);
        const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(x_reg[c].zw);
        const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nw_pre[c].xy);
        const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nw_pre[c].zw);
        vec<bfloat, 4> out0, out1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          out0[r] = bfloat(float(bfloat(float(x0[r]) * inv_rms)) * float(nw0[r]));
          out1[r] = bfloat(float(bfloat(float(x1[r]) * inv_rms)) * float(nw1[r]));
        }
        n4_reg[c] = uint4(as_type<uint2>(out0), as_type<uint2>(out1));
        if constexpr (WITH_INJ != 0) {
          if constexpr (HC == 4) {
            float4 ia = float4(inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3]);
            ia = metal::fma(float4(float(out0[0])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][0].xy)), ia);
            ia = metal::fma(float4(float(out0[1])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][0].zw)), ia);
            ia = metal::fma(float4(float(out0[2])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][1].xy)), ia);
            ia = metal::fma(float4(float(out0[3])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][1].zw)), ia);
            ia = metal::fma(float4(float(out1[0])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][2].xy)), ia);
            ia = metal::fma(float4(float(out1[1])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][2].zw)), ia);
            ia = metal::fma(float4(float(out1[2])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][3].xy)), ia);
            ia = metal::fma(float4(float(out1[3])), float4(as_type<vec<bfloat, 4>>(iw_pre[c][3].zw)), ia);
            inj_acc[0] = ia[0];
            inj_acc[1] = ia[1];
            inj_acc[2] = ia[2];
            inj_acc[3] = ia[3];
          } else {
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              const size_t w0_row = (nw_off + k_local + size_t(r)) * size_t(HC);
              const size_t w1_row = (nw_off + k_local + 4u + size_t(r)) * size_t(HC);
              for (int o = 0; o < HC; ++o) {
                inj_acc[o] = metal::fma(float(out0[r]), float(inj_w[w0_row + size_t(o)]), inj_acc[o]);
                inj_acc[o] = metal::fma(float(out1[r]), float(inj_w[w1_row + size_t(o)]), inj_acc[o]);
              }
            }
          }
        }
      } else {
        n4_reg[c] = uint4(0);
      }
    }

    if (WITH_INJ != 0) {
      threadgroup float* red_inj_cur = smem.red_inj + (bm_i & 1) * (NSG * HC);
#pragma clang loop unroll(full)
      for (int o = 0; o < HC; ++o) {
        const float ss = simd_sum(inj_acc[o]);
        if (lane == 0u) red_inj_cur[int(sgid) * HC + o] = ss;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < uint(HC)) {
        const int o = int(tid);
        float tot = 0.0f;
#pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) tot += red_inj_cur[g * HC + o];
        inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o)] = tot;
      }
    } else if (tid < uint(HC)) {
      inj_part[(size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HC) + tid] = 0.0f;
    }

    // Device stores come last for each row.
#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int b = c * NSG + int(sgid);
      if (b < NB_STREAM) {
        const size_t k_local = size_t(b) * 256u + size_t(lane) * 8u;
#if HC_WITH_WRITE != 0
        *(device uint4*)(h_next + stream_off + k_local) = x_reg[c];
#endif
        *(device uint4*)(n4 + stream_off + k_local) = n4_reg[c];
      }
    }
  }
}

#elif HC_MODE == 19

// Wave 4B-1b lightweight 0-barrier, 0-SMEM block-256 SplitMix64 sign + FWHT256 on mixed [1, M, HIDDEN] bf16 -> mixed_rot [M, HIDDEN] ROT_T.
// Companion to HC_MODE == 17 (U2V) when rot_out_mode != 0 so up_q runs at full 80-core bandwidth (64/80/128 TGs) instead of 8 TGs.
// Grid: ((HIDDEN / 256) * 32, M, 1), TG: (32, 1, 1) -> 1 SIMD group per 256-elem block.
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0, "HC_MODE 19 requires HIDDEN multiple of 256");

const int blk = int(threadgroup_position_in_grid.x);
const int m_row = int(threadgroup_position_in_grid.y);
const uint lane = thread_index_in_simdgroup;
const size_t k_base = size_t(blk) * 256u + size_t(lane) * 8u;
const size_t off = size_t(m_row) * size_t(HIDDEN) + k_base;

const uint4 mu = *(const device uint4*)(mixed + off);
const vec<bfloat, 4> m0 = as_type<vec<bfloat, 4>>(mu.xy);
const vec<bfloat, 4> m1 = as_type<vec<bfloat, 4>>(mu.zw);
const uint smask = tnx_sign_mask8(k_base);

float mr[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const float f0 = float(m0[r]);
  const float f1 = float(m1[r]);
  mr[r] = (((smask >> r) & 1u) != 0u) ? -f0 : f0;
  mr[4 + r] = (((smask >> (4 + r)) & 1u) != 0u) ? -f1 : f1;
}
TNX_FWHT256(mr, 0, lane);

*(device vec<ROT_T, 4>*)(mixed_rot + off) = vec<ROT_T, 4>(ROT_T(mr[0]), ROT_T(mr[1]), ROT_T(mr[2]), ROT_T(mr[3]));
*(device vec<ROT_T, 4>*)(mixed_rot + off + 4u) = vec<ROT_T, 4>(ROT_T(mr[4]), ROT_T(mr[5]), ROT_T(mr[6]), ROT_T(mr[7]));

#elif HC_MODE == 20

// Deterministic reduction of HC L2 router partials:
//   r_part  [M, L2_NTG, E] f32
//   sg_part [M, L2_NTG]    f32
// -> inds_u32 [M * NK] uint
// -> scores   [M * NK] TOUT
// -> sg_logit [M]      TOUT
// Grid: (256, M, 1), TG: (256, 1, 1).
static_assert(L2_NTG >= 1 && E >= NK && E <= 256 && NK >= 1 && NK <= 32, "invalid HC_MODE 20 dims");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int m = int(threadgroup_position_in_grid.y);

threadgroup float rk[E];
threadgroup uint sel[NK];

for (int e = int(tid); e < E; e += 256) {
  float tot = 0.0f;
  for (int t = 0; t < L2_NTG; ++t) {
    tot += r_part[(size_t(m) * size_t(L2_NTG) + size_t(t)) * size_t(E) + size_t(e)];
  }
  rk[e] = float(bfloat(tot));
}
if (sgid == 0u) {
  float sg_acc = 0.0f;
  for (int t = int(lane); t < L2_NTG; t += 32) {
    sg_acc += sg_part[size_t(m) * size_t(L2_NTG) + size_t(t)];
  }
  const float sg_tot = simd_sum(sg_acc);
  if (lane == 0u) sg_logit[m] = TOUT(sg_tot);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 32u) {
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
      acc_s += (e < E) ? metal::fast::exp(rk[e] - smax) : 0.0f;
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
    w = float(TOUT(metal::fast::exp(rk[myidx] - smax) * snorm));
  }
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));
  w = w / float(TOUT(tot));
  if (int(lane) < NK) {
    inds_u32[size_t(m) * size_t(NK) + size_t(lane)] = myidx;
    scores[size_t(m) * size_t(NK) + size_t(lane)] = TOUT(w);
  }
}

#elif HC_MODE == 21

// Small-M parallel (HC, M) 1-pass optional hcWrite + per-stream RMSNorm (inv_rms [M, HC] f32)
// + norm_w + SplitMix64 + H=256 FWHT + INT8-B256F quant -> (xq [M, HC*HIDDEN] int8, xs [NB_TOT, M] f32)
// + optional inj_part [HC, M, HC] f32.
// Grid: (HC * 256, M, 1), TG: (256, 1, 1) (NSG == 8). M read dynamically from h_in_shape[0].
#ifndef HC_WITH_INJ_OUT
#define HC_WITH_INJ_OUT 0
#endif

static_assert(HC >= 1 && HC <= 8, "HC_MODE 21 requires HC in 1..8");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HC_MODE 21 requires HIDDEN multiple of 256 up to 4096");
constexpr int NSG_21 = 8;
constexpr int NB_STREAM_21 = HIDDEN / 256;
constexpr int MAX_C_21 = (NB_STREAM_21 + NSG_21 - 1) / NSG_21;
constexpr float FLOOR_S_21 = 1e-20f;

const int M_21 = int(h_in_shape[0]);
const int s_idx_21 = int(threadgroup_position_in_grid.x);
const int m_idx_21 = int(threadgroup_position_in_grid.y);
if (s_idx_21 >= HC || m_idx_21 >= M_21) return;

const uint sgid_21 = simdgroup_index_in_threadgroup;
const uint lane_21 = thread_index_in_simdgroup;
const uint tid_21 = sgid_21 * 32u + lane_21;

const size_t stream_off_21 = (size_t(m_idx_21) * size_t(HC) + size_t(s_idx_21)) * size_t(HIDDEN);
const size_t nw_off_21 = size_t(s_idx_21) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
const size_t out_off_21 = size_t(m_idx_21) * size_t(HIDDEN);
const float inj_s_21 = float(prev_inj[size_t(m_idx_21) * size_t(HC) + size_t(s_idx_21)]);
#endif

float x_reg_21[MAX_C_21 * 8];
float sum_sq_21 = 0.0f;

#pragma clang loop unroll(full)
for (int c_i = 0; c_i < MAX_C_21; ++c_i) {
  const int b_i = c_i * NSG_21 + int(sgid_21);
  if (b_i < NB_STREAM_21) {
    const size_t k_loc = size_t(b_i) * 256u + size_t(lane_21) * 8u;
    const uint4 hu = *(const device uint4*)(h_in + stream_off_21 + k_loc);
    const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
    const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
    const uint4 pu = *(const device uint4*)(prev_out + out_off_21 + k_loc);
    const float4 p0 = float4(as_type<vec<bfloat, 4>>(pu.xy));
    const float4 p1 = float4(as_type<vec<bfloat, 4>>(pu.zw));
    const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(p0, float4(inj_s_21), float4(h0)));
    const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(p1, float4(inj_s_21), float4(h1)));
    *(device uint4*)(h_next + stream_off_21 + k_loc) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
    const float4 f0 = float4(w0);
    const float4 f1 = float4(w1);
#else
    const float4 f0 = float4(h0);
    const float4 f1 = float4(h1);
#endif
    x_reg_21[c_i * 8 + 0] = f0[0];
    x_reg_21[c_i * 8 + 1] = f0[1];
    x_reg_21[c_i * 8 + 2] = f0[2];
    x_reg_21[c_i * 8 + 3] = f0[3];
    x_reg_21[c_i * 8 + 4] = f1[0];
    x_reg_21[c_i * 8 + 5] = f1[1];
    x_reg_21[c_i * 8 + 6] = f1[2];
    x_reg_21[c_i * 8 + 7] = f1[3];
    sum_sq_21 += metal::dot(f0, f0) + metal::dot(f1, f1);
  }
}

threadgroup float red_21[NSG_21];
const float ss_sg_21 = simd_sum(sum_sq_21);
if (lane_21 == 0u) red_21[sgid_21] = ss_sg_21;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total_sq_21 = 0.0f;
#pragma clang loop unroll(full)
for (int g_i = 0; g_i < NSG_21; ++g_i) total_sq_21 += red_21[g_i];
const float eps_21 = as_type<float>(uint(EPS_BITS));
const float inv_rms_21 = metal::fast::rsqrt(metal::fma(total_sq_21, 1.0f / float(HIDDEN), eps_21));
if (tid_21 == 0u) inv_rms[size_t(m_idx_21) * size_t(HC) + size_t(s_idx_21)] = inv_rms_21;

#if HC_WITH_INJ_OUT != 0
float inj_acc_21[HC];
#pragma clang loop unroll(full)
for (int o_i = 0; o_i < HC; ++o_i) inj_acc_21[o_i] = 0.0f;
#endif

#pragma clang loop unroll(full)
for (int c_i = 0; c_i < MAX_C_21; ++c_i) {
  const int b_i = c_i * NSG_21 + int(sgid_21);
  if (b_i < NB_STREAM_21) {
    const size_t k_loc = size_t(b_i) * 256u + size_t(lane_21) * 8u;
    const uint4 nwu = *(const device uint4*)(norm_w + nw_off_21 + k_loc);
    const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
    const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
    const uint smask_21 = tnx_sign_mask8(nw_off_21 + k_loc);
    float rot_v[8];
    bfloat n4_0[4];
    bfloat n4_1[4];
#pragma clang loop unroll(full)
    for (int r_i = 0; r_i < 4; ++r_i) {
      const bfloat bf0 = bfloat(float(bfloat(x_reg_21[c_i * 8 + r_i] * inv_rms_21)) * float(nw0[r_i]));
      const bfloat bf1 = bfloat(float(bfloat(x_reg_21[c_i * 8 + 4 + r_i] * inv_rms_21)) * float(nw1[r_i]));
      n4_0[r_i] = bf0;
      n4_1[r_i] = bf1;
      rot_v[r_i] = (((smask_21 >> uint(r_i)) & 1u) != 0u) ? -float(bf0) : float(bf0);
      rot_v[4 + r_i] = (((smask_21 >> uint(4 + r_i)) & 1u) != 0u) ? -float(bf1) : float(bf1);
    }
#if HC_WITH_INJ_OUT != 0
    if constexpr (HC == 4) {
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off_21 + k_loc) * 4u);
      const uint4 iw0 = iw_ptr[0];
      const uint4 iw1 = iw_ptr[1];
      const uint4 iw2 = iw_ptr[2];
      const uint4 iw3 = iw_ptr[3];
      float4 ia = float4(inj_acc_21[0], inj_acc_21[1], inj_acc_21[2], inj_acc_21[3]);
      ia = metal::fma(float4(float(n4_0[0])), float4(as_type<vec<bfloat, 4>>(iw0.xy)), ia);
      ia = metal::fma(float4(float(n4_0[1])), float4(as_type<vec<bfloat, 4>>(iw0.zw)), ia);
      ia = metal::fma(float4(float(n4_0[2])), float4(as_type<vec<bfloat, 4>>(iw1.xy)), ia);
      ia = metal::fma(float4(float(n4_0[3])), float4(as_type<vec<bfloat, 4>>(iw1.zw)), ia);
      ia = metal::fma(float4(float(n4_1[0])), float4(as_type<vec<bfloat, 4>>(iw2.xy)), ia);
      ia = metal::fma(float4(float(n4_1[1])), float4(as_type<vec<bfloat, 4>>(iw2.zw)), ia);
      ia = metal::fma(float4(float(n4_1[2])), float4(as_type<vec<bfloat, 4>>(iw3.xy)), ia);
      ia = metal::fma(float4(float(n4_1[3])), float4(as_type<vec<bfloat, 4>>(iw3.zw)), ia);
      inj_acc_21[0] = ia[0];
      inj_acc_21[1] = ia[1];
      inj_acc_21[2] = ia[2];
      inj_acc_21[3] = ia[3];
    } else {
      for (int r_i = 0; r_i < 4; ++r_i) {
        const size_t w0_row = (nw_off_21 + k_loc + size_t(r_i)) * size_t(HC);
        const size_t w1_row = (nw_off_21 + k_loc + 4u + size_t(r_i)) * size_t(HC);
        for (int o_i = 0; o_i < HC; ++o_i) {
          inj_acc_21[o_i] = metal::fma(float(n4_0[r_i]), float(inj_w[w0_row + size_t(o_i)]), inj_acc_21[o_i]);
          inj_acc_21[o_i] = metal::fma(float(n4_1[r_i]), float(inj_w[w1_row + size_t(o_i)]), inj_acc_21[o_i]);
        }
      }
    }
#endif
    TNX_FWHT256(rot_v, 0, lane_21);
    float t_max = 0.0f;
#pragma clang loop unroll(full)
    for (int r_i = 0; r_i < 8; ++r_i) t_max = metal::fast::max(t_max, metal::fast::abs(rot_v[r_i]));
    const float a_max = simd_max(t_max);
    const float sv = metal::fast::max(precise::divide(a_max, 127.0f), FLOOR_S_21);
    const float inv_s = precise::divide(1.0f, sv);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r_i = 0; r_i < 4; ++r_i) {
      q0[r_i] = char(metal::fast::clamp(metal::fast::rint(rot_v[r_i] * inv_s), -127.0f, 127.0f));
      q1[r_i] = char(metal::fast::clamp(metal::fast::rint(rot_v[4 + r_i] * inv_s), -127.0f, 127.0f));
    }
    *(device uint2*)(xq + stream_off_21 + k_loc) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane_21 == 0u) {
      xs[size_t(s_idx_21 * NB_STREAM_21 + b_i) * size_t(M_21) + size_t(m_idx_21)] = sv;
    }
  }
}

#if HC_WITH_INJ_OUT != 0
threadgroup float red_inj_21[NSG_21 * HC];
#pragma clang loop unroll(full)
for (int o_i = 0; o_i < HC; ++o_i) {
  const float ss_i = simd_sum(inj_acc_21[o_i]);
  if (lane_21 == 0u) red_inj_21[int(sgid_21) * HC + o_i] = ss_i;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid_21 < uint(HC)) {
  const int o_i = int(tid_21);
  float tot_inj = 0.0f;
#pragma clang loop unroll(full)
  for (int g_i = 0; g_i < NSG_21; ++g_i) tot_inj += red_inj_21[g_i * HC + o_i];
  inj_part[(size_t(s_idx_21) * size_t(M_21) + size_t(m_idx_21)) * size_t(HC) + size_t(o_i)] = tot_inj;
}
#endif

#elif HC_MODE == 22

// Small-M NAX down GEMM (B256F) tiled over N (BN=64 -> 4 N-tiles; BN=32 -> 8 N-tiles; BN=16 -> 16 N-tiles) x SPLIT_K (16, 8, or 4):
//   xq [M, K] int8, xs [K/256, M] f32 @ down_q [256, K] int8, down_s [K/256, 256] f32
//   -> down_part [SPLIT_K, M, 256] f32 (or f16 when PART_F16 != 0).
// BM in {32, 64, 128} so grid_y == 1 for all M <= 128 (W_down read ONCE, ZERO M-templated PSOs).
// Grid: ((256 / BN) * NT, (M + BM - 1) / BM, SPLIT_K), TG: (NT, 1, 1). M read dynamically from xq_shape[0].
#ifndef PART_F16
#define PART_F16 0
#endif
using namespace mpp::tensor_ops;
static_assert(K >= 256 && (K % 256) == 0, "HC_MODE 22 requires K multiple of 256");
static_assert(BM == 32 || BM == 64 || BM == 128, "HC_MODE 22 requires BM in {32, 64, 128}");
static_assert(BN == 16 || BN == 32 || BN == 64, "HC_MODE 22 requires BN in {16, 32, 64}");
static_assert(NSG == 4 || NSG == 8, "HC_MODE 22 requires NSG in {4, 8}");
static_assert(SPLIT_K >= 1 && SPLIT_K <= (K / 256), "HC_MODE 22 SPLIT_K out of range");

constexpr int FB_22 = 256;
constexpr int NB_22 = K / FB_22;
constexpr int NT_22 = 32 * NSG;
constexpr int CAP_22 = (BM * BN) / NT_22;
static_assert(CAP_22 <= 64, "HC_MODE 22 CAP must fit in ulong");
constexpr int MAX_SG_B_22 = 4;
constexpr int XS_SLOT_22 = MAX_SG_B_22 * BM;
constexpr int WS_SLOT_22 = MAX_SG_B_22 * BN;
constexpr int C_SC_22 = (XS_SLOT_22 + WS_SLOT_22) * 4;
#if PART_F16 != 0
constexpr int SMEM_22 = C_SC_22;
#else
constexpr int OT_ROWS_22 = 16;
constexpr int OTP_22 = BN + 4;
constexpr int OT_BYTES_22 = OT_ROWS_22 * OTP_22 * 4;
constexpr int SMEM_22 = C_SC_22 > OT_BYTES_22 ? C_SC_22 : OT_BYTES_22;
#endif
static_assert(SMEM_22 <= 8192, "HC_MODE 22 SMEM exceeds 8 KB");

const int M_22 = int(xq_shape[0]);
const int n0_22 = int(threadgroup_position_in_grid.x) * BN;
const int m0_22 = int(threadgroup_position_in_grid.y) * BM;
const int sk_idx_22 = int(threadgroup_position_in_grid.z);
const int m_live_22 = min(BM, M_22 - m0_22);
if (m_live_22 <= 0 || n0_22 >= 256 || sk_idx_22 >= SPLIT_K) return;

const int g_begin_22 = (NB_22 * sk_idx_22) / SPLIT_K;
const int g_end_22 = (NB_22 * (sk_idx_22 + 1)) / SPLIT_K;

const uint sgid_22 = simdgroup_index_in_threadgroup;
const uint lane_22 = thread_index_in_simdgroup;
const uint tid_22 = sgid_22 * 32u + lane_22;

using a_tensor_22 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using w_tensor_22 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor_22 tX_22(
    (device int8_t*)xq + size_t(m0_22) * size_t(K),
    dextents<int32_t, 2>(K, m_live_22),
    array<int32_t, 2>({1, K}));
w_tensor_22 tW_22(
    (device int8_t*)down_q + size_t(n0_22) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc_m_22 = matmul2d_descriptor(BM, BN, FB_22, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m_22, execution_simdgroups<NSG>> op_m_22;
auto a0_22 = tX_22.template slice<FB_22, BM>(0, 0);
auto b0_22 = tW_22.template slice<FB_22, BN>(0, 0);
auto cT_22 = op_m_22.template get_destination_cooperative_tensor<decltype(a0_22), decltype(b0_22), int32_t>();

bool hover_22 = false;
const ulong hm_22 = tnx_held_mask<CAP_22>(cT_22, hover_22);
const bool all_held_22 = (hm_22 == TNX_FULL_MASK(CAP_22));

float acc_22[CAP_22];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP_22; ++i_) acc_22[i_] = 0.0f;

threadgroup uchar smem_22[SMEM_22] __attribute__((aligned(16)));
threadgroup float* xs_t_22 = (threadgroup float*)smem_22;
threadgroup float* ws_t_22 = xs_t_22 + XS_SLOT_22;

const bool xs_vec4_22 = ((M_22 & 3) == 0) && ((m0_22 & 3) == 0) && (m0_22 + BM <= M_22);
for (int g0_22 = g_begin_22; g0_22 < g_end_22; g0_22 += MAX_SG_B_22) {
  if (g0_22 > g_begin_22) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int cnt_22 = min(MAX_SG_B_22, g_end_22 - g0_22);
  if (xs_vec4_22) {
    constexpr int XM4_22 = BM / 4;
    for (int idx = int(tid_22); idx < cnt_22 * XM4_22; idx += NT_22) {
      const int b_l = idx / XM4_22;
      const int r4_l = idx % XM4_22;
      *(threadgroup float4*)(xs_t_22 + b_l * BM + r4_l * 4) =
          *(const device float4*)(xs + size_t(g0_22 + b_l) * size_t(M_22) + size_t(m0_22 + r4_l * 4));
    }
  } else {
    for (int idx = int(tid_22); idx < cnt_22 * BM; idx += NT_22) {
      const int b_l = idx / BM;
      const int r_l = idx % BM;
      xs_t_22[b_l * BM + r_l] = float(xs[size_t(g0_22 + b_l) * size_t(M_22) + size_t(min(m0_22 + r_l, M_22 - 1))]);
    }
  }
  constexpr int WN4_22 = BN / 4;
  for (int idx = int(tid_22); idx < cnt_22 * WN4_22; idx += NT_22) {
    const int b_l = idx / WN4_22;
    const int c4_l = idx % WN4_22;
    *(threadgroup float4*)(ws_t_22 + b_l * BN + c4_l * 4) =
        *(const device float4*)(down_s + size_t(g0_22 + b_l) * 256u + size_t(n0_22) + size_t(c4_l * 4));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b_l = 0; b_l < cnt_22; ++b_l) {
    const int g_cur = g0_22 + b_l;
    auto sa_22 = tX_22.template slice<FB_22, BM>(g_cur * FB_22, 0);
    auto sb_22 = tW_22.template slice<FB_22, BN>(g_cur * FB_22, 0);
    op_m_22.run(sa_22, sb_22, cT_22);
    const threadgroup float* xsb_22 = xs_t_22 + b_l * BM;
    const threadgroup float* wsb_22 = ws_t_22 + b_l * BN;
    if (all_held_22) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP_22, cT_22, i_, r_c, n_c) {
        acc_22[i_] = metal::fma(float(cT_22[i_]), xsb_22[r_c] * wsb_22[n_c], acc_22[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm_22, CAP_22, cT_22, i_, r_c, n_c) {
        acc_22[i_] = metal::fma(float(cT_22[i_]), xsb_22[r_c] * wsb_22[n_c], acc_22[i_]);
      }
    }
  }
}

if (hover_22) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_22; ++i_) acc_22[i_] = TNX_NAN;
}

#if PART_F16 != 0
auto dT_22 = op_m_22.template get_destination_cooperative_tensor<decltype(a0_22), decltype(b0_22), half>();
if (all_held_22) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_22; ++i_) dT_22[i_] = half(acc_22[i_]);
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm_22, CAP_22, i_) dT_22[i_] = half(acc_22[i_]);
}
if (hover_22) TNX_FOR_HELD_V(dT_22, i_) dT_22[i_] = half(TNX_NAN);
if (m_live_22 == BM) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tC_22(
      (device half*)down_part + (size_t(sk_idx_22) * size_t(M_22) + size_t(m0_22)) * 256u + size_t(n0_22),
      dextents<int32_t, 2>(BN, BM),
      array<int32_t, 2>({1, 256}));
  dT_22.store(tC_22);
} else {
  if (all_held_22) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP_22, cT_22, i_, r_c, n_c) {
      if (r_c < m_live_22) {
        down_part[(size_t(sk_idx_22) * size_t(M_22) + size_t(m0_22 + r_c)) * 256u + size_t(n0_22 + n_c)] = half(acc_22[i_]);
      }
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm_22, CAP_22, cT_22, i_, r_c, n_c) {
      if (r_c < m_live_22) {
        down_part[(size_t(sk_idx_22) * size_t(M_22) + size_t(m0_22 + r_c)) * 256u + size_t(n0_22 + n_c)] = half(acc_22[i_]);
      }
    }
  }
}
#else
threadgroup float* ot_22 = (threadgroup float*)smem_22;
constexpr int N_OT_CH_22 = BM / OT_ROWS_22;
ulong ot_mask_22[N_OT_CH_22];
#pragma clang loop unroll(full)
for (int ch_i = 0; ch_i < N_OT_CH_22; ++ch_i) ot_mask_22[ch_i] = 0ul;
if (all_held_22) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP_22, cT_22, i_, r_c, n_c) {
    if (r_c < m_live_22) ot_mask_22[r_c / OT_ROWS_22] |= (1ul << i_);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm_22, CAP_22, cT_22, i_, r_c, n_c) {
    if (r_c < m_live_22) ot_mask_22[r_c / OT_ROWS_22] |= (1ul << i_);
  }
}

constexpr int VN4_22 = BN / 4;
for (int ch_i = 0; ch_i < N_OT_CH_22; ++ch_i) {
  const int row_base = ch_i * OT_ROWS_22;
  if (row_base >= m_live_22) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask_22[ch_i], CAP_22, cT_22, i_, r_c, n_c) {
    ot_22[(r_c - row_base) * OTP_22 + n_c] = acc_22[i_];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid_22); idx < OT_ROWS_22 * VN4_22; idx += NT_22) {
    const int lr = idx / VN4_22;
    const int c4 = idx % VN4_22;
    const int row = row_base + lr;
    if (row < m_live_22) {
      *(device float4*)(down_part + (size_t(sk_idx_22) * size_t(M_22) + size_t(m0_22 + row)) * 256u + size_t(n0_22) + size_t(c4 * 4)) =
          *(const threadgroup float4*)(ot_22 + lr * OTP_22 + c4 * 4);
    }
  }
}
#endif

#elif HC_MODE == 23

// Small-M deterministic 1-SG/TG reduction of down_part [SPLIT_K, M, 256] f32 (or f16 when PART_F16 != 0)
// + SiLU + SplitMix64 + H=256 FWHT + INT8-RF quant -> (act_q [M, 256] int8, act_s [M] f32)
// + optional deterministic reduction of inj_part [HC, M, HC] f32 -> inj [1, M, HC, 1] bf16.
// Grid: (M * 32, 1, 1), TG: (32, 1, 1). Zero M-templated PSOs, zero barriers, zero SMEM.
#ifndef HC_WITH_INJ_PART
#define HC_WITH_INJ_PART 0
#endif
#ifndef PART_F16
#define PART_F16 0
#endif

constexpr float FLOOR_S_23 = 1e-20f;
const int sk_cnt_23 = int(down_part_shape[0]);
const int M_23 = int(down_part_shape[1]);
const int m_idx_23 = int(threadgroup_position_in_grid.x);
if (m_idx_23 >= M_23) return;

const uint lane_23 = thread_index_in_simdgroup;
const size_t col_off_23 = size_t(lane_23) * 8u;
const size_t m_stride_23 = size_t(M_23) * 256u;
const size_t base_23 = size_t(m_idx_23) * 256u + col_off_23;

float4 d0_23 = float4(0.0f);
float4 d1_23 = float4(0.0f);
if (sk_cnt_23 == 16) {
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float4 b0 = float4(0.0f), b1 = float4(0.0f);
  float4 c0 = float4(0.0f), c1 = float4(0.0f);
  float4 e0 = float4(0.0f), e1 = float4(0.0f);
#pragma clang loop unroll(full)
  for (int k_i = 0; k_i < 4; ++k_i) {
#if PART_F16 != 0
    const uint4 u0 = *(const device uint4*)(down_part + size_t(k_i * 4 + 0) * m_stride_23 + base_23);
    const uint4 u1 = *(const device uint4*)(down_part + size_t(k_i * 4 + 1) * m_stride_23 + base_23);
    const uint4 u2 = *(const device uint4*)(down_part + size_t(k_i * 4 + 2) * m_stride_23 + base_23);
    const uint4 u3 = *(const device uint4*)(down_part + size_t(k_i * 4 + 3) * m_stride_23 + base_23);
    a0 += float4(as_type<half4>(u0.xy)); a1 += float4(as_type<half4>(u0.zw));
    b0 += float4(as_type<half4>(u1.xy)); b1 += float4(as_type<half4>(u1.zw));
    c0 += float4(as_type<half4>(u2.xy)); c1 += float4(as_type<half4>(u2.zw));
    e0 += float4(as_type<half4>(u3.xy)); e1 += float4(as_type<half4>(u3.zw));
#else
    const device float4* p0 = (const device float4*)(down_part + size_t(k_i * 4 + 0) * m_stride_23 + base_23);
    const device float4* p1 = (const device float4*)(down_part + size_t(k_i * 4 + 1) * m_stride_23 + base_23);
    const device float4* p2 = (const device float4*)(down_part + size_t(k_i * 4 + 2) * m_stride_23 + base_23);
    const device float4* p3 = (const device float4*)(down_part + size_t(k_i * 4 + 3) * m_stride_23 + base_23);
    a0 += p0[0]; a1 += p0[1];
    b0 += p1[0]; b1 += p1[1];
    c0 += p2[0]; c1 += p2[1];
    e0 += p3[0]; e1 += p3[1];
#endif
  }
  d0_23 = (a0 + b0) + (c0 + e0);
  d1_23 = (a1 + b1) + (c1 + e1);
} else if (sk_cnt_23 == 8) {
#if PART_F16 != 0
  const uint4 u0 = *(const device uint4*)(down_part + 0u * m_stride_23 + base_23);
  const uint4 u1 = *(const device uint4*)(down_part + 1u * m_stride_23 + base_23);
  const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride_23 + base_23);
  const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride_23 + base_23);
  const uint4 u4 = *(const device uint4*)(down_part + 4u * m_stride_23 + base_23);
  const uint4 u5 = *(const device uint4*)(down_part + 5u * m_stride_23 + base_23);
  const uint4 u6 = *(const device uint4*)(down_part + 6u * m_stride_23 + base_23);
  const uint4 u7 = *(const device uint4*)(down_part + 7u * m_stride_23 + base_23);
  d0_23 = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
           (float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)))) +
          ((float4(as_type<half4>(u4.xy)) + float4(as_type<half4>(u5.xy))) +
           (float4(as_type<half4>(u6.xy)) + float4(as_type<half4>(u7.xy))));
  d1_23 = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
           (float4(as_type<half4>(u2.zw)) + float4(as_type<half4>(u3.zw)))) +
          ((float4(as_type<half4>(u4.zw)) + float4(as_type<half4>(u5.zw))) +
           (float4(as_type<half4>(u6.zw)) + float4(as_type<half4>(u7.zw))));
#else
  const device float4* p0 = (const device float4*)(down_part + 0u * m_stride_23 + base_23);
  const device float4* p1 = (const device float4*)(down_part + 1u * m_stride_23 + base_23);
  const device float4* p2 = (const device float4*)(down_part + 2u * m_stride_23 + base_23);
  const device float4* p3 = (const device float4*)(down_part + 3u * m_stride_23 + base_23);
  const device float4* p4 = (const device float4*)(down_part + 4u * m_stride_23 + base_23);
  const device float4* p5 = (const device float4*)(down_part + 5u * m_stride_23 + base_23);
  const device float4* p6 = (const device float4*)(down_part + 6u * m_stride_23 + base_23);
  const device float4* p7 = (const device float4*)(down_part + 7u * m_stride_23 + base_23);
  d0_23 = ((p0[0] + p1[0]) + (p2[0] + p3[0])) + ((p4[0] + p5[0]) + (p6[0] + p7[0]));
  d1_23 = ((p0[1] + p1[1]) + (p2[1] + p3[1])) + ((p4[1] + p5[1]) + (p6[1] + p7[1]));
#endif
} else if (sk_cnt_23 == 4) {
#if PART_F16 != 0
  const uint4 u0 = *(const device uint4*)(down_part + 0u * m_stride_23 + base_23);
  const uint4 u1 = *(const device uint4*)(down_part + 1u * m_stride_23 + base_23);
  const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride_23 + base_23);
  const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride_23 + base_23);
  d0_23 = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
           float4(as_type<half4>(u2.xy))) + float4(as_type<half4>(u3.xy));
  d1_23 = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
           float4(as_type<half4>(u2.zw))) + float4(as_type<half4>(u3.zw));
#else
  const device float4* p0 = (const device float4*)(down_part + 0u * m_stride_23 + base_23);
  const device float4* p1 = (const device float4*)(down_part + 1u * m_stride_23 + base_23);
  const device float4* p2 = (const device float4*)(down_part + 2u * m_stride_23 + base_23);
  const device float4* p3 = (const device float4*)(down_part + 3u * m_stride_23 + base_23);
  d0_23 = ((p0[0] + p1[0]) + p2[0]) + p3[0];
  d1_23 = ((p0[1] + p1[1]) + p2[1]) + p3[1];
#endif
} else {
  for (int sk_i = 0; sk_i < sk_cnt_23; ++sk_i) {
#if PART_F16 != 0
    const uint4 u = *(const device uint4*)(down_part + size_t(sk_i) * m_stride_23 + base_23);
    d0_23 += float4(as_type<half4>(u.xy));
    d1_23 += float4(as_type<half4>(u.zw));
#else
    const device float4* dp = (const device float4*)(down_part + size_t(sk_i) * m_stride_23 + base_23);
    d0_23 += dp[0];
    d1_23 += dp[1];
#endif
  }
}

const uint smask_23 = tnx_sign_mask8(col_off_23);
float v_23[8];
#pragma clang loop unroll(full)
for (int r_i = 0; r_i < 4; ++r_i) {
  const float a0 = d0_23[r_i];
  const float a1 = d1_23[r_i];
  const float sw0 = metal::fast::divide(a0, 1.0f + metal::fast::exp(-a0));
  const float sw1 = metal::fast::divide(a1, 1.0f + metal::fast::exp(-a1));
  v_23[r_i] = (((smask_23 >> uint(r_i)) & 1u) != 0u) ? -sw0 : sw0;
  v_23[4 + r_i] = (((smask_23 >> uint(4 + r_i)) & 1u) != 0u) ? -sw1 : sw1;
}
TNX_FWHT256(v_23, 0, lane_23);

float t_23 = 0.0f;
#pragma clang loop unroll(full)
for (int r_i = 0; r_i < 8; ++r_i) t_23 = metal::fast::max(t_23, metal::fast::abs(v_23[r_i]));
const float a_23 = simd_max(t_23);
const float sv_23 = metal::fast::max(precise::divide(a_23, 127.0f), FLOOR_S_23);
const float inv_23 = precise::divide(1.0f, sv_23);
char4 q0_23, q1_23;
#pragma clang loop unroll(full)
for (int r_i = 0; r_i < 4; ++r_i) {
  q0_23[r_i] = char(metal::fast::clamp(metal::fast::rint(v_23[r_i] * inv_23), -127.0f, 127.0f));
  q1_23[r_i] = char(metal::fast::clamp(metal::fast::rint(v_23[4 + r_i] * inv_23), -127.0f, 127.0f));
}
*(device uint2*)(act_q + base_23) = uint2(as_type<uint>(q0_23), as_type<uint>(q1_23));
if (lane_23 == 0u) act_s[m_idx_23] = sv_23;

#if HC_WITH_INJ_PART != 0
const int hc_n_23 = int(inj_part_shape[0]);
const size_t inj_m_stride_23 = size_t(M_23) * size_t(hc_n_23);
if (int(lane_23) < hc_n_23) {
  const int o_i = int(lane_23);
  float tot_i = 0.0f;
  for (int s_i = 0; s_i < hc_n_23; ++s_i) {
    tot_i += inj_part[size_t(s_i) * inj_m_stride_23 + size_t(m_idx_23) * size_t(hc_n_23) + size_t(o_i)];
  }
  const float raw_bf_23 = float(bfloat(tot_i));
  inj[size_t(m_idx_23) * size_t(hc_n_23) + size_t(o_i)] = bfloat(metal::fast::divide(2.0f, 1.0f + metal::fast::exp(-raw_bf_23)));
}
#endif

#elif HC_MODE == 24

// Wave 9A (3-launch HC): Fused Launch 3 + Launch 4 (`HC_MODE == 23` prologue + `HC_MODE == 6` FROM_H=1 NAX up-mix).
// Reduces down_part [SK, M, 256] f32 (or f16 when PART_F16 != 0) -> SiLU + SplitMix64 + FWHT256 + INT8-RF quant directly into SMEM
// (act_q_t [BM, 272] int8, act_s_t [BM] f32), optionally reduces inj_part [HC, M, HC] -> inj [1, M, HC, 1] bf16
// on tg_x == 0 (1 TG per M-tile, zero atomics, zero overlap), then runs exact HC_MODE == 6 FROM_H=1 NAX up-mix -> mixed.
// Grid: ((HIDDEN / BN) * NT, (M + BM - 1) / BM, 1), TG: (NT, 1, 1). Zero M-templated PSOs; M read dynamically from down_part_shape[1].
#ifndef HC_WITH_INJ_PART
#define HC_WITH_INJ_PART 0
#endif
#ifndef PART_F16
#define PART_F16 0
#endif

using namespace mpp::tensor_ops;
static_assert(HC >= 1 && HC <= 8, "HC_MODE 24 requires HC in 1..8");
static_assert(BM == 16 || BM == 32 || BM == 64, "HC_MODE 24 requires BM in {16, 32, 64}");
static_assert(BN == 64 || BN == 128, "HC_MODE 24 requires BN in {64, 128}");
static_assert(NSG == 4, "HC_MODE 24 requires NSG == 4");
static_assert(HIDDEN >= BN && (HIDDEN % BN) == 0, "HC_MODE 24 requires HIDDEN multiple of BN");

constexpr int NT_24 = 32 * NSG;
constexpr int AK_24 = 256;
constexpr int CAP_24 = (BM * BN) / NT_24;
static_assert(CAP_24 <= 64, "HC_MODE 24 CAP must fit in ulong");
constexpr float FLOOR_S_24 = 1e-20f;
constexpr int ACT_Q_STRIDE_24 = AK_24 + 16;
constexpr int ACT_Q_BYTES_24 = BM * ACT_Q_STRIDE_24;
constexpr int ACT_S_BYTES_24 = BM * 4;
constexpr int WS_BYTES_24 = HC * BN * 4;
constexpr int IR_BYTES_24 = HC * BM * 4;
constexpr int NW_BYTES_24 = HC * BN * 2;
constexpr int SMEM_24 = ACT_Q_BYTES_24 + ACT_S_BYTES_24 + WS_BYTES_24 + IR_BYTES_24 + NW_BYTES_24;
static_assert(SMEM_24 <= ((BM == 64) ? ((HC <= 4) ? 20480 : 24576) : 16384), "HC_MODE 24 SMEM exceeds limit");

const int sk_cnt_24 = int(down_part_shape[0]);
const int M_24 = int(down_part_shape[1]);
constexpr int HC24_TN = HIDDEN / BN;
const int HC24_TM = (M_24 + BM - 1) / BM;
constexpr int HC24_SWZ_W = (HC24_TN >= 8) ? 8 : HC24_TN;
int n_tile_24, m_tile_24;
if (HC6_SWZ != 0) {
  const int swz_tg_24 = int(threadgroup_position_in_grid.x);
  const int blk_n_24 = swz_tg_24 / (HC24_TM * HC24_SWZ_W);
  const int rem_24 = swz_tg_24 % (HC24_TM * HC24_SWZ_W);
  n_tile_24 = blk_n_24 * HC24_SWZ_W + (rem_24 % HC24_SWZ_W);
  m_tile_24 = rem_24 / HC24_SWZ_W;
  if (n_tile_24 >= HC24_TN || m_tile_24 >= HC24_TM) return;
} else {
  n_tile_24 = int(threadgroup_position_in_grid.x);
  m_tile_24 = int(threadgroup_position_in_grid.y);
}
const int d0_24 = n_tile_24 * BN;
const int m0_24 = m_tile_24 * BM;
const int m_live_24 = min(BM, M_24 - m0_24);
if (m_live_24 <= 0 || d0_24 >= HIDDEN) return;

const uint sgid_24 = simdgroup_index_in_threadgroup;
const uint lane_24 = thread_index_in_simdgroup;
const uint tid_24 = sgid_24 * 32u + lane_24;

threadgroup uchar smem_24[SMEM_24] __attribute__((aligned(16)));
threadgroup int8_t* act_q_t_24 = (threadgroup int8_t*)smem_24;
threadgroup float* act_s_t_24 = (threadgroup float*)(smem_24 + ACT_Q_BYTES_24);
threadgroup float* ws_t_24 = act_s_t_24 + BM;
threadgroup float* ir_t_24 = ws_t_24 + HC * BN;
threadgroup bfloat* nw_t_24 = (threadgroup bfloat*)(ir_t_24 + HC * BM);

// Load up_s, norm_w, and inv_rms into SMEM (all share the single prologue barrier with act_q_t/act_s_t).
{
  constexpr uint WS_VECS_24 = uint(HC * BN) / 4u;
  constexpr uint WS_VECS_PER_S_24 = uint(BN) / 4u;
  for (uint vi = tid_24; vi < WS_VECS_24; vi += uint(NT_24)) {
    const uint ws_s = vi / WS_VECS_PER_S_24;
    const uint ws_c = (vi % WS_VECS_PER_S_24) * 4u;
    *(threadgroup float4*)(ws_t_24 + vi * 4u) =
        *(const device float4*)(up_s + size_t(ws_s) * size_t(HIDDEN) + size_t(d0_24) + size_t(ws_c));
  }
  constexpr uint NW_VECS_24 = uint(HC * BN) / 8u;
  constexpr uint NW_VECS_PER_S_24 = uint(BN) / 8u;
  for (uint vi = tid_24; vi < NW_VECS_24; vi += uint(NT_24)) {
    const uint nw_s = vi / NW_VECS_PER_S_24;
    const uint nw_c = (vi % NW_VECS_PER_S_24) * 8u;
    *(threadgroup uint4*)(nw_t_24 + vi * 8u) =
        *(const device uint4*)(norm_w + size_t(nw_s) * size_t(HIDDEN) + size_t(d0_24) + size_t(nw_c));
  }
  for (uint ii = tid_24; ii < uint(HC * BM); ii += uint(NT_24)) {
    const int ir_s = int(ii / uint(BM));
    const int ir_r = min(int(ii % uint(BM)), m_live_24 - 1);
    ir_t_24[ii] = inv_rms[size_t(m0_24 + ir_r) * size_t(HC) + size_t(ir_s)];
  }
}

// Prologue: exact HC_MODE == 23 deterministic down_part reduction + SiLU + FWHT256 + INT8-RF quant into SMEM.
{
  const size_t col_off_24 = size_t(lane_24) * 8u;
  const size_t m_stride_24 = size_t(M_24) * 256u;
  const uint smask_24 = tnx_sign_mask8(col_off_24);
#if HC_WITH_INJ_PART != 0
  const size_t inj_m_stride_24 = size_t(M_24) * size_t(HC);
#endif

  for (int r_loc = int(sgid_24); r_loc < BM; r_loc += NSG) {
    if (r_loc < m_live_24) {
      const int m_row = m0_24 + r_loc;
      const size_t base_24 = size_t(m_row) * 256u + col_off_24;
      float4 d0_v = float4(0.0f);
      float4 d1_v = float4(0.0f);
      if (sk_cnt_24 == 16) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        float4 b0 = float4(0.0f), b1 = float4(0.0f);
        float4 c0 = float4(0.0f), c1 = float4(0.0f);
        float4 e0 = float4(0.0f), e1 = float4(0.0f);
#pragma clang loop unroll(full)
        for (int k_i = 0; k_i < 4; ++k_i) {
#if PART_F16 != 0
          const uint4 u0 = *(const device uint4*)(down_part + size_t(k_i * 4 + 0) * m_stride_24 + base_24);
          const uint4 u1 = *(const device uint4*)(down_part + size_t(k_i * 4 + 1) * m_stride_24 + base_24);
          const uint4 u2 = *(const device uint4*)(down_part + size_t(k_i * 4 + 2) * m_stride_24 + base_24);
          const uint4 u3 = *(const device uint4*)(down_part + size_t(k_i * 4 + 3) * m_stride_24 + base_24);
          a0 += float4(as_type<half4>(u0.xy)); a1 += float4(as_type<half4>(u0.zw));
          b0 += float4(as_type<half4>(u1.xy)); b1 += float4(as_type<half4>(u1.zw));
          c0 += float4(as_type<half4>(u2.xy)); c1 += float4(as_type<half4>(u2.zw));
          e0 += float4(as_type<half4>(u3.xy)); e1 += float4(as_type<half4>(u3.zw));
#else
          const device float4* p0 = (const device float4*)(down_part + size_t(k_i * 4 + 0) * m_stride_24 + base_24);
          const device float4* p1 = (const device float4*)(down_part + size_t(k_i * 4 + 1) * m_stride_24 + base_24);
          const device float4* p2 = (const device float4*)(down_part + size_t(k_i * 4 + 2) * m_stride_24 + base_24);
          const device float4* p3 = (const device float4*)(down_part + size_t(k_i * 4 + 3) * m_stride_24 + base_24);
          a0 += p0[0]; a1 += p0[1];
          b0 += p1[0]; b1 += p1[1];
          c0 += p2[0]; c1 += p2[1];
          e0 += p3[0]; e1 += p3[1];
#endif
        }
        d0_v = (a0 + b0) + (c0 + e0);
        d1_v = (a1 + b1) + (c1 + e1);
      } else if (sk_cnt_24 == 8) {
#if PART_F16 != 0
        const uint4 u0 = *(const device uint4*)(down_part + 0u * m_stride_24 + base_24);
        const uint4 u1 = *(const device uint4*)(down_part + 1u * m_stride_24 + base_24);
        const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride_24 + base_24);
        const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride_24 + base_24);
        const uint4 u4 = *(const device uint4*)(down_part + 4u * m_stride_24 + base_24);
        const uint4 u5 = *(const device uint4*)(down_part + 5u * m_stride_24 + base_24);
        const uint4 u6 = *(const device uint4*)(down_part + 6u * m_stride_24 + base_24);
        const uint4 u7 = *(const device uint4*)(down_part + 7u * m_stride_24 + base_24);
        d0_v = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                (float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)))) +
               ((float4(as_type<half4>(u4.xy)) + float4(as_type<half4>(u5.xy))) +
                (float4(as_type<half4>(u6.xy)) + float4(as_type<half4>(u7.xy))));
        d1_v = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                (float4(as_type<half4>(u2.zw)) + float4(as_type<half4>(u3.zw)))) +
               ((float4(as_type<half4>(u4.zw)) + float4(as_type<half4>(u5.zw))) +
                (float4(as_type<half4>(u6.zw)) + float4(as_type<half4>(u7.zw))));
#else
        const device float4* p0 = (const device float4*)(down_part + 0u * m_stride_24 + base_24);
        const device float4* p1 = (const device float4*)(down_part + 1u * m_stride_24 + base_24);
        const device float4* p2 = (const device float4*)(down_part + 2u * m_stride_24 + base_24);
        const device float4* p3 = (const device float4*)(down_part + 3u * m_stride_24 + base_24);
        const device float4* p4 = (const device float4*)(down_part + 4u * m_stride_24 + base_24);
        const device float4* p5 = (const device float4*)(down_part + 5u * m_stride_24 + base_24);
        const device float4* p6 = (const device float4*)(down_part + 6u * m_stride_24 + base_24);
        const device float4* p7 = (const device float4*)(down_part + 7u * m_stride_24 + base_24);
        d0_v = ((p0[0] + p1[0]) + (p2[0] + p3[0])) + ((p4[0] + p5[0]) + (p6[0] + p7[0]));
        d1_v = ((p0[1] + p1[1]) + (p2[1] + p3[1])) + ((p4[1] + p5[1]) + (p6[1] + p7[1]));
#endif
      } else if (sk_cnt_24 == 4) {
#if PART_F16 != 0
        const uint4 u0 = *(const device uint4*)(down_part + 0u * m_stride_24 + base_24);
        const uint4 u1 = *(const device uint4*)(down_part + 1u * m_stride_24 + base_24);
        const uint4 u2 = *(const device uint4*)(down_part + 2u * m_stride_24 + base_24);
        const uint4 u3 = *(const device uint4*)(down_part + 3u * m_stride_24 + base_24);
        d0_v = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                float4(as_type<half4>(u2.xy))) + float4(as_type<half4>(u3.xy));
        d1_v = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                float4(as_type<half4>(u2.zw))) + float4(as_type<half4>(u3.zw));
#else
        const device float4* p0 = (const device float4*)(down_part + 0u * m_stride_24 + base_24);
        const device float4* p1 = (const device float4*)(down_part + 1u * m_stride_24 + base_24);
        const device float4* p2 = (const device float4*)(down_part + 2u * m_stride_24 + base_24);
        const device float4* p3 = (const device float4*)(down_part + 3u * m_stride_24 + base_24);
        d0_v = ((p0[0] + p1[0]) + p2[0]) + p3[0];
        d1_v = ((p0[1] + p1[1]) + p2[1]) + p3[1];
#endif
      } else {
        for (int sk_i = 0; sk_i < sk_cnt_24; ++sk_i) {
#if PART_F16 != 0
          const uint4 u = *(const device uint4*)(down_part + size_t(sk_i) * m_stride_24 + base_24);
          d0_v += float4(as_type<half4>(u.xy));
          d1_v += float4(as_type<half4>(u.zw));
#else
          const device float4* dp = (const device float4*)(down_part + size_t(sk_i) * m_stride_24 + base_24);
          d0_v += dp[0];
          d1_v += dp[1];
#endif
        }
      }

      float v_24[8];
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        const float a0 = d0_v[r_i];
        const float a1 = d1_v[r_i];
        const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
        const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
        v_24[r_i] = (((smask_24 >> uint(r_i)) & 1u) != 0u) ? -sw0 : sw0;
        v_24[4 + r_i] = (((smask_24 >> uint(4 + r_i)) & 1u) != 0u) ? -sw1 : sw1;
      }
      TNX_FWHT256(v_24, 0, lane_24);

      float t_24 = 0.0f;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 8; ++r_i) t_24 = metal::max(t_24, metal::abs(v_24[r_i]));
      const float a_24 = simd_max(t_24);
      const float sv_24 = metal::max(precise::divide(a_24, 127.0f), FLOOR_S_24);
      const float inv_24 = precise::divide(1.0f, sv_24);
      char4 q0_24, q1_24;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        q0_24[r_i] = char(clamp(rint(v_24[r_i] * inv_24), -127.0f, 127.0f));
        q1_24[r_i] = char(clamp(rint(v_24[4 + r_i] * inv_24), -127.0f, 127.0f));
      }
      *(threadgroup uint2*)(act_q_t_24 + size_t(r_loc) * size_t(ACT_Q_STRIDE_24) + col_off_24) =
          uint2(as_type<uint>(q0_24), as_type<uint>(q1_24));
      if (lane_24 == 0u) act_s_t_24[r_loc] = sv_24;

#if HC_WITH_INJ_PART != 0
      if (n_tile_24 == 0 && int(lane_24) < HC) {
        const int o_i = int(lane_24);
        float tot_i = 0.0f;
#pragma clang loop unroll(full)
        for (int s_i = 0; s_i < HC; ++s_i) {
          tot_i += inj_part[size_t(s_i) * inj_m_stride_24 + size_t(m_row) * size_t(HC) + size_t(o_i)];
        }
        const float raw_bf_24 = float(bfloat(tot_i));
        inj[size_t(m_row) * size_t(HC) + size_t(o_i)] = bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf_24)));
      }
#endif
    } else {
      *(threadgroup uint2*)(act_q_t_24 + size_t(r_loc) * size_t(ACT_Q_STRIDE_24) + col_off_24) = uint2(0u, 0u);
      if (lane_24 == 0u) act_s_t_24[r_loc] = 0.0f;
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

// Body: exact HC_MODE == 6 (FROM_H=1, UP_V2=1, Q_USE_HTILE=0, UP_FAST=0, UP_EXP2=0) NAX up-mix.
using a_tensor_24 = tensor<threadgroup int8_t, extents<int, AK_24, BM>, tensor_inline>;
using w_tensor_24 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor_24 sAct_24(act_q_t_24, extents<int, AK_24, BM>(), array<int, 2>({1, ACT_Q_STRIDE_24}));
w_tensor_24 tW0_24(
    (device int8_t*)up_q + size_t(d0_24) * 256u,
    dextents<int32_t, 2>(256, BN),
    array<int32_t, 2>({1, 256}));
auto sW0_24 = tW0_24.template slice<AK_24, BN>(0, 0);

constexpr auto desc_m_24 = matmul2d_descriptor(BM, BN, AK_24, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m_24, execution_simdgroups<NSG>> op_m_24;
auto cT_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), int>();

bool hover_24 = false;
const ulong hm_24 = tnx_held_mask<CAP_24>(cT_24, hover_24);
const bool all_held_24 = (hm_24 == TNX_FULL_MASK(CAP_24));
const bool all_live_24 = all_held_24 && (m_live_24 == BM);

ulong live_mask_24 = 0ul;
if (!all_live_24) {
  if (all_held_24) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP_24, cT_24, i_, r_c, n_c) {
      if (r_c < m_live_24) live_mask_24 |= (1ul << i_);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm_24, CAP_24, cT_24, i_, r_c, n_c) {
      if (r_c < m_live_24) live_mask_24 |= (1ul << i_);
    }
  }
}

float mix_acc_24[CAP_24];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP_24; ++i_) mix_acc_24[i_] = 0.0f;

if constexpr ((BM == 32 || BM == 64) && CAP_24 <= 32) {
  if (m_live_24 == BM) {
    auto hT_0_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
    auto hT_1_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
    {
      const device bfloat* h_s0_base = h_cur + size_t(m0_24) * size_t(HC) * size_t(HIDDEN) + size_t(d0_24);
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH0_24(
          (device bfloat*)h_s0_base,
          dextents<int32_t, 2>(BN, BM),
          array<int32_t, 2>({1, HC * HIDDEN}));
      hT_0_24.load(tH0_24);
    }
#define TNX_HC24_DB_STEP(h_cur_t_, h_nxt_t_)                                                                    \
  do {                                                                                                          \
    if (s_i + 1 < HC) {                                                                                         \
      const device bfloat* h_nxt_base =                                                                         \
          h_cur + (size_t(m0_24) * size_t(HC) + size_t(s_i + 1)) * size_t(HIDDEN) + size_t(d0_24);              \
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH_nxt_24(                                     \
          (device bfloat*)h_nxt_base,                                                                           \
          dextents<int32_t, 2>(BN, BM),                                                                         \
          array<int32_t, 2>({1, HC * HIDDEN}));                                                                 \
      (h_nxt_t_).load(tH_nxt_24);                                                                               \
    }                                                                                                           \
    w_tensor_24 tW_24(                                                                                          \
        (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,                           \
        dextents<int32_t, 2>(256, BN),                                                                          \
        array<int32_t, 2>({1, 256}));                                                                           \
    auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);                                                         \
    op_m_24.run(sAct_24, sW_24, cT_24);                                                                         \
    const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;                                                     \
    const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;                                                     \
    const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;                                                    \
    if (all_held_24) {                                                                                          \
      _Pragma("clang loop unroll(full)")                                                                        \
      TNX_FOR_ALL_IN(CAP_24, cT_24, i_, r_c, col_c) {                                                           \
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];                               \
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));                           \
        const float n_norm = float(bfloat(float((h_cur_t_)[i_]) * ir_s_ptr[r_c]));                              \
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));                                       \
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);                                                  \
      }                                                                                                         \
    } else {                                                                                                    \
      _Pragma("clang loop unroll(full)")                                                                        \
      TNX_FOR_HELD_IN(hm_24, CAP_24, cT_24, i_, r_c, col_c) {                                                   \
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];                               \
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));                           \
        const float n_norm = float(bfloat(float((h_cur_t_)[i_]) * ir_s_ptr[r_c]));                              \
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));                                       \
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);                                                  \
      }                                                                                                         \
    }                                                                                                           \
  } while (0)
    for (int s_i = 0; s_i < HC; ++s_i) {
      if ((s_i & 1) == 0) {
        TNX_HC24_DB_STEP(hT_0_24, hT_1_24);
      } else {
        TNX_HC24_DB_STEP(hT_1_24, hT_0_24);
      }
    }
#undef TNX_HC24_DB_STEP
  } else {
    for (int s_i = 0; s_i < HC; ++s_i) {
      const device bfloat* h_s_base = h_cur + (size_t(m0_24) * size_t(HC) + size_t(s_i)) * size_t(HIDDEN) + size_t(d0_24);
      bfloat h_reg_24[CAP_24];
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
        h_reg_24[i_] = h_s_base[size_t(r_c) * size_t(HC * HIDDEN) + size_t(col_c)];
      }

      w_tensor_24 tW_24(
          (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,
          dextents<int32_t, 2>(256, BN),
          array<int32_t, 2>({1, 256}));
      auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);
      op_m_24.run(sAct_24, sW_24, cT_24);

      const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;
      const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;
      const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
        const float n_norm = float(bfloat(float(h_reg_24[i_]) * ir_s_ptr[r_c]));
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
      }
    }
  }
} else {
for (int s_i = 0; s_i < HC; ++s_i) {
  const device bfloat* h_s_base = h_cur + (size_t(m0_24) * size_t(HC) + size_t(s_i)) * size_t(HIDDEN) + size_t(d0_24);
  if (m_live_24 == BM) {
    auto hT_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH_24(
        (device bfloat*)h_s_base,
        dextents<int32_t, 2>(BN, BM),
        array<int32_t, 2>({1, HC * HIDDEN}));
    hT_24.load(tH_24);

    w_tensor_24 tW_24(
        (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,
        dextents<int32_t, 2>(256, BN),
        array<int32_t, 2>({1, 256}));
    auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);
    op_m_24.run(sAct_24, sW_24, cT_24);

    const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;
    const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;
    const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;
    if (all_held_24) {
#pragma clang loop unroll(full)
      TNX_FOR_ALL_IN(CAP_24, cT_24, i_, r_c, col_c) {
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
        const float n_norm = float(bfloat(float(hT_24[i_]) * ir_s_ptr[r_c]));
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
      }
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN(hm_24, CAP_24, cT_24, i_, r_c, col_c) {
        const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
        const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
        const float n_norm = float(bfloat(float(hT_24[i_]) * ir_s_ptr[r_c]));
        const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
        mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
      }
    }
  } else {
    bfloat h_reg_24[CAP_24];
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
      h_reg_24[i_] = h_s_base[size_t(r_c) * size_t(HC * HIDDEN) + size_t(col_c)];
    }

    w_tensor_24 tW_24(
        (device int8_t*)up_q + (size_t(s_i) * size_t(HIDDEN) + size_t(d0_24)) * 256u,
        dextents<int32_t, 2>(256, BN),
        array<int32_t, 2>({1, 256}));
    auto sW_24 = tW_24.template slice<AK_24, BN>(0, 0);
    op_m_24.run(sAct_24, sW_24, cT_24);

    const threadgroup float* ws_s_ptr = ws_t_24 + s_i * BN;
    const threadgroup float* ir_s_ptr = ir_t_24 + s_i * BM;
    const threadgroup bfloat* nw_s_ptr = nw_t_24 + s_i * BN;
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(live_mask_24, CAP_24, cT_24, i_, r_c, col_c) {
      const float u_val = float(cT_24[i_]) * act_s_t_24[r_c] * ws_s_ptr[col_c];
      const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val));
      const float n_norm = float(bfloat(float(h_reg_24[i_]) * ir_s_ptr[r_c]));
      const float n_v = float(bfloat(n_norm * float(nw_s_ptr[col_c])));
      mix_acc_24[i_] = metal::fma(sig, n_v, mix_acc_24[i_]);
    }
  }
}
}

const float inv_hc_24 = 1.0f / float(HC);
if (hover_24) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_24; ++i_) mix_acc_24[i_] = TNX_NAN;
} else {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_24; ++i_) mix_acc_24[i_] *= inv_hc_24;
}

auto dT_24 = op_m_24.template get_destination_cooperative_tensor<a_tensor_24, decltype(sW0_24), bfloat>();
if (all_held_24) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_24; ++i_) dT_24[i_] = bfloat(mix_acc_24[i_]);
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm_24, CAP_24, i_) dT_24[i_] = bfloat(mix_acc_24[i_]);
}
if (hover_24) TNX_FOR_HELD_V(dT_24, i_) dT_24[i_] = bfloat(TNX_NAN);

if (m_live_24 == BM) {
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC_24(
      (device bfloat*)mixed + size_t(m0_24) * size_t(HIDDEN) + size_t(d0_24),
      dextents<int32_t, 2>(BN, BM),
      array<int32_t, 2>({1, HIDDEN}));
  dT_24.store(tC_24);
} else {
  TNX_FOR_HELD(dT_24, i_, r_c, n_c) {
    if (r_c < m_live_24) mixed[size_t(m0_24 + r_c) * size_t(HIDDEN) + size_t(d0_24 + n_c)] = dT_24[i_];
  }
}

#elif HC_MODE == 25

// Wave 9B (2-launch HC): Fused Launch 1 + Launch 2 (`HC_MODE == 21` + `HC_MODE == 22` with SPLIT_K = HC = 1 split per stream).
// Each TG owns (n_tile, m_tile, stream s_idx in 0..HC-1).
//   Pass 1: Per-row optional hcWrite + RMSNorm sum_sq across stream s_idx (0-ULP identical to HC_MODE 21 for HIDDEN=2048).
//           Only n_tile == 0 writes h_next and inv_rms (exact 1x write, zero atomics, zero overlap).
//   Pass 2: Loops b = 0..HIDDEN/256-1, quantizes xq_blk [BM, 256] + xs_blk [BM] into SMEM (plus optional inj_part on n_tile == 0),
//           then runs NAX matmul2d(BM, BN, 256) against down_q -> down_part [HC, M, 256] f32.
// Eliminates xq [M, 8192] + xs [32, M] DRAM traffic completely and shrinks down_part 4x ([16, M, 256] -> [4, M, 256]).
// Grid: ((256 / BN) * NT, (M + BM - 1) / BM, HC), TG: (NT, 1, 1). Zero M-templated PSOs; M read dynamically from h_in_shape[0].
#ifndef HC_WITH_INJ_OUT
#define HC_WITH_INJ_OUT 0
#endif

using namespace mpp::tensor_ops;
static_assert(HC >= 1 && HC <= 8, "HC_MODE 25 requires HC in 1..8");
static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HC_MODE 25 requires HIDDEN multiple of 256 up to 4096");
static_assert(BM == 16 || BM == 32, "HC_MODE 25 requires BM in {16, 32}");
static_assert(BN == 32, "HC_MODE 25 requires BN == 32");
static_assert((BM == 16 && NSG == 2) || (BM == 32 && NSG == 4), "HC_MODE 25 requires (BM=16,NSG=2) or (BM=32,NSG=4)");

constexpr int FB_25 = 256;
constexpr int NB_STREAM_25 = HIDDEN / FB_25;
constexpr int K_25 = HC * HIDDEN;
constexpr int NT_25 = 32 * NSG;
constexpr int ROWS_SG_25 = BM / NSG;
constexpr int CAP_25 = (BM * BN) / NT_25;
static_assert(CAP_25 <= 64, "HC_MODE 25 CAP must fit in ulong");
constexpr float FLOOR_S_25 = 1e-20f;

constexpr int XQ_STRIDE_25 = FB_25 + 16;
constexpr int XQ_BYTES_25 = BM * XQ_STRIDE_25;
constexpr int XS_BYTES_25 = BM * 4;
constexpr int WS_BYTES_25 = BN * 4;
constexpr int IR_BYTES_25 = BM * 4;
#if HC_WITH_WRITE != 0
constexpr int PINJ_BYTES_25 = BM * 4;
#else
constexpr int PINJ_BYTES_25 = 0;
#endif
#if HC_WITH_INJ_OUT != 0
constexpr int INJ_TOT_BYTES_25 = BM * HC * 4;
#else
constexpr int INJ_TOT_BYTES_25 = 0;
#endif
constexpr int COMP_BYTES_25 = XQ_BYTES_25 + XS_BYTES_25 + WS_BYTES_25 + IR_BYTES_25 + PINJ_BYTES_25 + INJ_TOT_BYTES_25;
constexpr int OT_ROWS_25 = 16;
constexpr int OTP_25 = BN + 4;
constexpr int OT_BYTES_25 = OT_ROWS_25 * OTP_25 * 4;
constexpr int SMEM_25 = COMP_BYTES_25 > OT_BYTES_25 ? COMP_BYTES_25 : OT_BYTES_25;
static_assert(SMEM_25 <= 16384, "HC_MODE 25 SMEM exceeds 16 KB");

const int M_25 = int(h_in_shape[0]);
const int n_tile_25 = int(threadgroup_position_in_grid.x);
const int n0_25 = n_tile_25 * BN;
const int m0_25 = int(threadgroup_position_in_grid.y) * BM;
const int s_idx_25 = int(threadgroup_position_in_grid.z);
const int m_live_25 = min(BM, M_25 - m0_25);
if (m_live_25 <= 0 || n0_25 >= 256 || s_idx_25 >= HC) return;

const uint sgid_25 = simdgroup_index_in_threadgroup;
const uint lane_25 = thread_index_in_simdgroup;
const uint tid_25 = sgid_25 * 32u + lane_25;
const float eps_25 = as_type<float>(uint(EPS_BITS));
const size_t nw_off_25 = size_t(s_idx_25) * size_t(HIDDEN);

threadgroup uchar smem_25[SMEM_25] __attribute__((aligned(16)));
threadgroup int8_t* xq_t_25 = (threadgroup int8_t*)smem_25;
threadgroup float* xs_t_25 = (threadgroup float*)(smem_25 + XQ_BYTES_25);
threadgroup float* ws_t_25 = xs_t_25 + BM;
threadgroup float* ir_t_25 = ws_t_25 + BN;
#if HC_WITH_WRITE != 0
threadgroup float* pinj_t_25 = ir_t_25 + BM;
#if HC_WITH_INJ_OUT != 0
threadgroup float* inj_tot_25 = pinj_t_25 + BM;
#endif
#else
#if HC_WITH_INJ_OUT != 0
threadgroup float* inj_tot_25 = ir_t_25 + BM;
#endif
#endif

// Pass 1: per-row optional hcWrite + RMSNorm inv_rms over stream s_idx_25.
// Each SG owns ROWS_SG_25 rows; per-block simd_sum summed over b=0..NB_STREAM-1 is 0-ULP vs HC_MODE 21 (HIDDEN=2048).
for (int ri = 0; ri < ROWS_SG_25; ++ri) {
  const int r_loc = int(sgid_25) * ROWS_SG_25 + ri;
  if (r_loc < m_live_25) {
    const int m_row = m0_25 + r_loc;
    const size_t stream_off = (size_t(m_row) * size_t(HC) + size_t(s_idx_25)) * size_t(HIDDEN);
#if HC_WITH_WRITE != 0
    const size_t out_off = size_t(m_row) * size_t(HIDDEN);
    const float inj_s = float(prev_inj[size_t(m_row) * size_t(HC) + size_t(s_idx_25)]);
    if (lane_25 == 0u) pinj_t_25[r_loc] = inj_s;
#endif
    float total_sq = 0.0f;
    for (int b_i = 0; b_i < NB_STREAM_25; ++b_i) {
      const size_t k_loc = size_t(b_i) * 256u + size_t(lane_25) * 8u;
      const uint4 hu = *(const device uint4*)(h_in + stream_off + k_loc);
      const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
      const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
      const uint4 pu = *(const device uint4*)(prev_out + out_off + k_loc);
      const float4 p0 = float4(as_type<vec<bfloat, 4>>(pu.xy));
      const float4 p1 = float4(as_type<vec<bfloat, 4>>(pu.zw));
      const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(p0, float4(inj_s), float4(h0)));
      const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(p1, float4(inj_s), float4(h1)));
      if (n_tile_25 == 0) {
        *(device uint4*)(h_next + stream_off + k_loc) = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
      }
      const float4 f0 = float4(w0);
      const float4 f1 = float4(w1);
#else
      const float4 f0 = float4(h0);
      const float4 f1 = float4(h1);
#endif
      const float blk_sq = simd_sum(metal::dot(f0, f0) + metal::dot(f1, f1));
      total_sq += blk_sq;
    }
    const float inv_rms_r = metal::rsqrt(total_sq / float(HIDDEN) + eps_25);
    if (lane_25 == 0u) {
      ir_t_25[r_loc] = inv_rms_r;
      if (n_tile_25 == 0) {
        inv_rms[size_t(m_row) * size_t(HC) + size_t(s_idx_25)] = inv_rms_r;
      }
    }
  } else {
    if (lane_25 == 0u) {
      ir_t_25[r_loc] = 0.0f;
#if HC_WITH_WRITE != 0
      pinj_t_25[r_loc] = 0.0f;
#endif
    }
  }
}

#if HC_WITH_INJ_OUT != 0
if (n_tile_25 == 0) {
  for (uint idx = tid_25; idx < uint(BM * HC); idx += uint(NT_25)) {
    inj_tot_25[idx] = 0.0f;
  }
}
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);

// NAX matmul2d setup (SMEM xq_t_25 [BM, 256] x device down_q [BN, 256]^T).
using a_tensor_25 = tensor<threadgroup int8_t, extents<int, FB_25, BM>, tensor_inline>;
using w_tensor_25 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
a_tensor_25 sA_25(xq_t_25, extents<int, FB_25, BM>(), array<int, 2>({1, XQ_STRIDE_25}));
w_tensor_25 tW_25(
    (device int8_t*)down_q + size_t(n0_25) * size_t(K_25),
    dextents<int32_t, 2>(K_25, BN),
    array<int32_t, 2>({1, K_25}));

constexpr auto desc_m_25 = matmul2d_descriptor(BM, BN, FB_25, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc_m_25, execution_simdgroups<NSG>> op_m_25;
auto b0_25 = tW_25.template slice<FB_25, BN>(0, 0);
auto cT_25 = op_m_25.template get_destination_cooperative_tensor<a_tensor_25, decltype(b0_25), int32_t>();

bool hover_25 = false;
const ulong hm_25 = tnx_held_mask<CAP_25>(cT_25, hover_25);
const bool all_held_25 = (hm_25 == TNX_FULL_MASK(CAP_25));

float acc_25[CAP_25];
#pragma clang loop unroll(full)
for (short i_ = 0; i_ < CAP_25; ++i_) acc_25[i_] = 0.0f;

// Pass 2: block-by-block quantize into SMEM + NAX down GEMM across stream s_idx_25.
for (int b_i = 0; b_i < NB_STREAM_25; ++b_i) {
  if (b_i > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  const int g_cur = s_idx_25 * NB_STREAM_25 + b_i;

  if (tid_25 < uint(BN / 4)) {
    *(threadgroup float4*)(ws_t_25 + tid_25 * 4u) =
        *(const device float4*)(down_s + size_t(g_cur) * 256u + size_t(n0_25) + size_t(tid_25 * 4u));
  }

  const size_t k_loc = size_t(b_i) * 256u + size_t(lane_25) * 8u;
  const uint4 nwu = *(const device uint4*)(norm_w + nw_off_25 + k_loc);
  const vec<bfloat, 4> nw0 = as_type<vec<bfloat, 4>>(nwu.xy);
  const vec<bfloat, 4> nw1 = as_type<vec<bfloat, 4>>(nwu.zw);
  const uint smask_25 = tnx_sign_mask8(nw_off_25 + k_loc);

#if HC_WITH_INJ_OUT != 0
  uint4 iw0_25 = uint4(0), iw1_25 = uint4(0), iw2_25 = uint4(0), iw3_25 = uint4(0);
  if (n_tile_25 == 0) {
    if constexpr (HC == 4) {
      const device uint4* iw_ptr = (const device uint4*)(inj_w + (nw_off_25 + k_loc) * 4u);
      iw0_25 = iw_ptr[0];
      iw1_25 = iw_ptr[1];
      iw2_25 = iw_ptr[2];
      iw3_25 = iw_ptr[3];
    }
  }
#endif

  for (int ri = 0; ri < ROWS_SG_25; ++ri) {
    const int r_loc = int(sgid_25) * ROWS_SG_25 + ri;
    if (r_loc < m_live_25) {
      const int m_row = m0_25 + r_loc;
      const size_t stream_off = (size_t(m_row) * size_t(HC) + size_t(s_idx_25)) * size_t(HIDDEN);
      const uint4 hu = *(const device uint4*)(h_in + stream_off + k_loc);
      const vec<bfloat, 4> h0 = as_type<vec<bfloat, 4>>(hu.xy);
      const vec<bfloat, 4> h1 = as_type<vec<bfloat, 4>>(hu.zw);
#if HC_WITH_WRITE != 0
      const size_t out_off = size_t(m_row) * size_t(HIDDEN);
      const float inj_s = pinj_t_25[r_loc];
      const uint4 pu = *(const device uint4*)(prev_out + out_off + k_loc);
      const float4 p0 = float4(as_type<vec<bfloat, 4>>(pu.xy));
      const float4 p1 = float4(as_type<vec<bfloat, 4>>(pu.zw));
      const vec<bfloat, 4> w0 = vec<bfloat, 4>(metal::fma(p0, float4(inj_s), float4(h0)));
      const vec<bfloat, 4> w1 = vec<bfloat, 4>(metal::fma(p1, float4(inj_s), float4(h1)));
      const float4 f0 = float4(w0);
      const float4 f1 = float4(w1);
#else
      const float4 f0 = float4(h0);
      const float4 f1 = float4(h1);
#endif
      const float inv_rms_r = ir_t_25[r_loc];
      float rot_v[8];
      bfloat n4_0[4];
      bfloat n4_1[4];
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        const bfloat bf0 = bfloat(float(bfloat(f0[r_i] * inv_rms_r)) * float(nw0[r_i]));
        const bfloat bf1 = bfloat(float(bfloat(f1[r_i] * inv_rms_r)) * float(nw1[r_i]));
        n4_0[r_i] = bf0;
        n4_1[r_i] = bf1;
        rot_v[r_i] = (((smask_25 >> uint(r_i)) & 1u) != 0u) ? -float(bf0) : float(bf0);
        rot_v[4 + r_i] = (((smask_25 >> uint(4 + r_i)) & 1u) != 0u) ? -float(bf1) : float(bf1);
      }

#if HC_WITH_INJ_OUT != 0
      if (n_tile_25 == 0) {
        if constexpr (HC == 4) {
          float4 ia = float4(0.0f);
          ia = metal::fma(float4(float(n4_0[0])), float4(as_type<vec<bfloat, 4>>(iw0_25.xy)), ia);
          ia = metal::fma(float4(float(n4_0[1])), float4(as_type<vec<bfloat, 4>>(iw0_25.zw)), ia);
          ia = metal::fma(float4(float(n4_0[2])), float4(as_type<vec<bfloat, 4>>(iw1_25.xy)), ia);
          ia = metal::fma(float4(float(n4_0[3])), float4(as_type<vec<bfloat, 4>>(iw1_25.zw)), ia);
          ia = metal::fma(float4(float(n4_1[0])), float4(as_type<vec<bfloat, 4>>(iw2_25.xy)), ia);
          ia = metal::fma(float4(float(n4_1[1])), float4(as_type<vec<bfloat, 4>>(iw2_25.zw)), ia);
          ia = metal::fma(float4(float(n4_1[2])), float4(as_type<vec<bfloat, 4>>(iw3_25.xy)), ia);
          ia = metal::fma(float4(float(n4_1[3])), float4(as_type<vec<bfloat, 4>>(iw3_25.zw)), ia);
          const float s0 = simd_sum(ia[0]);
          const float s1 = simd_sum(ia[1]);
          const float s2 = simd_sum(ia[2]);
          const float s3 = simd_sum(ia[3]);
          if (lane_25 == 0u) {
            inj_tot_25[r_loc * 4 + 0] += s0;
            inj_tot_25[r_loc * 4 + 1] += s1;
            inj_tot_25[r_loc * 4 + 2] += s2;
            inj_tot_25[r_loc * 4 + 3] += s3;
          }
        } else {
          float ia_g[HC];
#pragma clang loop unroll(full)
          for (int o_i = 0; o_i < HC; ++o_i) ia_g[o_i] = 0.0f;
          for (int r_i = 0; r_i < 4; ++r_i) {
            const size_t w0_row = (nw_off_25 + k_loc + size_t(r_i)) * size_t(HC);
            const size_t w1_row = (nw_off_25 + k_loc + 4u + size_t(r_i)) * size_t(HC);
            for (int o_i = 0; o_i < HC; ++o_i) {
              ia_g[o_i] = metal::fma(float(n4_0[r_i]), float(inj_w[w0_row + size_t(o_i)]), ia_g[o_i]);
              ia_g[o_i] = metal::fma(float(n4_1[r_i]), float(inj_w[w1_row + size_t(o_i)]), ia_g[o_i]);
            }
          }
#pragma clang loop unroll(full)
          for (int o_i = 0; o_i < HC; ++o_i) {
            const float ss_o = simd_sum(ia_g[o_i]);
            if (lane_25 == 0u) inj_tot_25[r_loc * HC + o_i] += ss_o;
          }
        }
      }
#endif

      TNX_FWHT256(rot_v, 0, lane_25);
      float t_max = 0.0f;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 8; ++r_i) t_max = metal::max(t_max, metal::abs(rot_v[r_i]));
      const float a_max = simd_max(t_max);
      const float sv = metal::max(precise::divide(a_max, 127.0f), FLOOR_S_25);
      const float inv_s = precise::divide(1.0f, sv);
      char4 q0, q1;
#pragma clang loop unroll(full)
      for (int r_i = 0; r_i < 4; ++r_i) {
        q0[r_i] = char(clamp(rint(rot_v[r_i] * inv_s), -127.0f, 127.0f));
        q1[r_i] = char(clamp(rint(rot_v[4 + r_i] * inv_s), -127.0f, 127.0f));
      }
      *(threadgroup uint2*)(xq_t_25 + size_t(r_loc) * size_t(XQ_STRIDE_25) + size_t(lane_25) * 8u) =
          uint2(as_type<uint>(q0), as_type<uint>(q1));
      if (lane_25 == 0u) xs_t_25[r_loc] = sv;
    } else {
      *(threadgroup uint2*)(xq_t_25 + size_t(r_loc) * size_t(XQ_STRIDE_25) + size_t(lane_25) * 8u) = uint2(0u, 0u);
      if (lane_25 == 0u) xs_t_25[r_loc] = 0.0f;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto sb_25 = tW_25.template slice<FB_25, BN>(g_cur * FB_25, 0);
  op_m_25.run(sA_25, sb_25, cT_25);

  if (all_held_25) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP_25, cT_25, i_, r_c, n_c) {
      acc_25[i_] = metal::fma(float(cT_25[i_]), xs_t_25[r_c] * ws_t_25[n_c], acc_25[i_]);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm_25, CAP_25, cT_25, i_, r_c, n_c) {
      acc_25[i_] = metal::fma(float(cT_25[i_]), xs_t_25[r_c] * ws_t_25[n_c], acc_25[i_]);
    }
  }
}

#if HC_WITH_INJ_OUT != 0
// Flush inj_part before the epilogue barrier lets ot_25 alias smem_25.
if (n_tile_25 == 0) {
  for (int ri = 0; ri < ROWS_SG_25; ++ri) {
    const int r_loc = int(sgid_25) * ROWS_SG_25 + ri;
    if (r_loc < m_live_25 && lane_25 == 0u) {
      const size_t inj_base = (size_t(s_idx_25) * size_t(M_25) + size_t(m0_25 + r_loc)) * size_t(HC);
#pragma clang loop unroll(full)
      for (int o_i = 0; o_i < HC; ++o_i) {
        inj_part[inj_base + size_t(o_i)] = inj_tot_25[r_loc * HC + o_i];
      }
    }
  }
}
#endif

if (hover_25) {
#pragma clang loop unroll(full)
  for (short i_ = 0; i_ < CAP_25; ++i_) acc_25[i_] = TNX_NAN;
}

// Epilogue: coalesced float4 write of down_part [HC, M, 256] f32.
threadgroup float* ot_25 = (threadgroup float*)smem_25;
constexpr int N_OT_CH_25 = BM / OT_ROWS_25;
ulong ot_mask_25[N_OT_CH_25];
#pragma clang loop unroll(full)
for (int ch_i = 0; ch_i < N_OT_CH_25; ++ch_i) ot_mask_25[ch_i] = 0ul;
if (all_held_25) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP_25, cT_25, i_, r_c, n_c) {
    if (r_c < m_live_25) ot_mask_25[r_c / OT_ROWS_25] |= (1ul << i_);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm_25, CAP_25, cT_25, i_, r_c, n_c) {
    if (r_c < m_live_25) ot_mask_25[r_c / OT_ROWS_25] |= (1ul << i_);
  }
}

constexpr int VN4_25 = BN / 4;
for (int ch_i = 0; ch_i < N_OT_CH_25; ++ch_i) {
  const int row_base = ch_i * OT_ROWS_25;
  if (row_base >= m_live_25) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(ot_mask_25[ch_i], CAP_25, cT_25, i_, r_c, n_c) {
    ot_25[(r_c - row_base) * OTP_25 + n_c] = acc_25[i_];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid_25); idx < OT_ROWS_25 * VN4_25; idx += NT_25) {
    const int lr = idx / VN4_25;
    const int c4 = idx % VN4_25;
    const int row = row_base + lr;
    if (row < m_live_25) {
      *(device float4*)(down_part + (size_t(s_idx_25) * size_t(M_25) + size_t(m0_25 + row)) * 256u + size_t(n0_25) + size_t(c4 * 4)) =
          *(const threadgroup float4*)(ot_25 + lr * OTP_25 + c4 * 4);
    }
  }
}

#endif

#undef TNX_HC_REDUCE_INJ
#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#undef TNX_FWHT256_UNSCALED
