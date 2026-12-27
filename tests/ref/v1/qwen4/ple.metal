// turbonax_qwen4_ple: Fused Per-Layer Embedding (PLE) GPU tail kernels:
//   PLE_MODE == 1: tnx_ple_gate_norm
//     Fuses 3x hcGroupNorm + kq dot + inv_sqrt_h + signed-sqrt-abs + sigmoid + gate*value + norm_conv
//     (and optional joined_kv slicing when HAS_JOINED != 0) into ONE dispatch.
//     Grid: (HC * 256, M_ROWS, 1), TG: (256, 1, 1).
//   PLE_MODE == 2: tnx_ple_dilated_conv_add
//     Fuses concat(prev_state, gvn) + causal depthwise dilated conv1d + SiLU + gv + stream residual add
//     + next_state tail slice into ONE dispatch.
//     Grid: (ceil(C_TOT / (4 * 256)) * 256, max(S_LEN, STATE_LEN), B_CNT), TG: (256, 1, 1).
//   PLE_MODE == 3: tnx_ple_gate_norm_v2
//     Optional Layer-0 hcWrite (HAS_WRITE != 0) + GateNorm + pre-add stream_gv = bf16(stream_cur + gv).
//     Grid: (HC * 256, M_ROWS, 1), TG: (256, 1, 1).
//   PLE_MODE == 4: tnx_ple_dilated_conv_add_v2
//     T_TILE=32 sliding-window dilated conv1d + SiLU + stream_gv residual add + next_state tail slice.
//     Grid: (ceil(C_TOT / (4 * 256)) * 256, DILATION * ceil(S_LEN / (T_TILE * DILATION)), B_CNT), TG: (256, 1, 1).
//   PLE_MODE == 5: tnx_ple_gate_norm_conv_add_v2
//     Fused V2 (optional Layer-0 hcWrite + GateNorm) + T_TILE=32 register-windowed dilated conv1d
//     + SiLU + stream_gv residual add + next_state tail slice in ONE dispatch (no gvn/stream_gv DRAM round-trip).
//     Grid: (HC * 256, DILATION * ceil(S_LEN / (T_TILE * DILATION)), B_CNT), TG: (256, 1, 1).

#if PLE_MODE == 1

static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HIDDEN must be a multiple of 256 up to 4096");
static_assert(HC >= 1 && HC <= 8, "HC must be 1..8");
constexpr int NSG = 8;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;

const int s_idx = int(threadgroup_position_in_grid.x);
const int m_idx = int(threadgroup_position_in_grid.y);
if (s_idx >= HC) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
#if HAS_JOINED != 0
const size_t j_row = size_t(m_idx) * size_t((HC + 1) * HIDDEN);
const size_t key_off = j_row + size_t(s_idx) * size_t(HIDDEN);
const size_t val_off = j_row + size_t(HC) * size_t(HIDDEN);
#else
const size_t key_off = stream_off;
const size_t val_off = size_t(m_idx) * size_t(HIDDEN);
#endif

threadgroup float red_k[NSG];
threadgroup float red_q[NSG];
threadgroup float red_dot[NSG];
threadgroup float red_gv[NSG];

float k_reg[MAX_C * 8];
float q_reg[MAX_C * 8];
float sum_sq_k = 0.0f;
float sum_sq_q = 0.0f;

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
#if HAS_JOINED != 0
    const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(j_out + key_off + k_loc);
    const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(j_out + key_off + k_loc + 4u);
#else
    const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(key_in + key_off + k_loc);
    const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(key_in + key_off + k_loc + 4u);
#endif
    const vec<bfloat, 4> s0 = *(const device vec<bfloat, 4>*)(stream_in + stream_off + k_loc);
    const vec<bfloat, 4> s1 = *(const device vec<bfloat, 4>*)(stream_in + stream_off + k_loc + 4u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float kf0 = float(k0[r]);
      const float kf1 = float(k1[r]);
      const float sf0 = float(s0[r]);
      const float sf1 = float(s1[r]);
      k_reg[c * 8 + r] = kf0;
      k_reg[c * 8 + 4 + r] = kf1;
      q_reg[c * 8 + r] = sf0;
      q_reg[c * 8 + 4 + r] = sf1;
      sum_sq_k = metal::fma(kf0, kf0, sum_sq_k);
      sum_sq_k = metal::fma(kf1, kf1, sum_sq_k);
      sum_sq_q = metal::fma(sf0, sf0, sum_sq_q);
      sum_sq_q = metal::fma(sf1, sf1, sum_sq_q);
    }
  }
}

sum_sq_k = simd_sum(sum_sq_k);
sum_sq_q = simd_sum(sum_sq_q);
if (lane == 0u) {
  red_k[sgid] = sum_sq_k;
  red_q[sgid] = sum_sq_q;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_k = 0.0f;
float tot_q = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) {
  tot_k += red_k[i];
  tot_q += red_q[i];
}
const float eps = as_type<float>(uint(EPS_BITS));
const float inv_rms_k = metal::rsqrt(tot_k / float(HIDDEN) + eps);
const float inv_rms_q = metal::rsqrt(tot_q / float(HIDDEN) + eps);

float kq_dot = 0.0f;
#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> nkw0 = *(const device vec<bfloat, 4>*)(norm_key + nw_off + k_loc);
    const vec<bfloat, 4> nkw1 = *(const device vec<bfloat, 4>*)(norm_key + nw_off + k_loc + 4u);
    const vec<bfloat, 4> nqw0 = *(const device vec<bfloat, 4>*)(norm_query + nw_off + k_loc);
    const vec<bfloat, 4> nqw1 = *(const device vec<bfloat, 4>*)(norm_query + nw_off + k_loc + 4u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const bfloat kk0 = bfloat(float(bfloat(k_reg[c * 8 + r] * inv_rms_k)) * float(nkw0[r]));
      const bfloat kk1 = bfloat(float(bfloat(k_reg[c * 8 + 4 + r] * inv_rms_k)) * float(nkw1[r]));
      const bfloat qq0 = bfloat(float(bfloat(q_reg[c * 8 + r] * inv_rms_q)) * float(nqw0[r]));
      const bfloat qq1 = bfloat(float(bfloat(q_reg[c * 8 + 4 + r] * inv_rms_q)) * float(nqw1[r]));
      kq_dot += float(bfloat(float(kk0) * float(qq0)));
      kq_dot += float(bfloat(float(kk1) * float(qq1)));
    }
  }
}

kq_dot = simd_sum(kq_dot);
if (lane == 0u) red_dot[sgid] = kq_dot;
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_dot = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) tot_dot += red_dot[i];

const float gate_sc = float(bfloat(tot_dot)) * (1.0f / metal::sqrt(float(HIDDEN)));
const float g_abs = metal::max(metal::abs(gate_sc), 1e-6f);
const float g_sgn = (gate_sc > 0.0f) ? 1.0f : ((gate_sc < 0.0f) ? -1.0f : 0.0f);
const float g_signed = metal::sqrt(g_abs) * g_sgn;
const float g_sig = float(bfloat(1.0f / (1.0f + metal::exp(-g_signed))));

float gv_reg[MAX_C * 8];
float sum_sq_gv = 0.0f;
#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
#if HAS_JOINED != 0
    const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(j_out + val_off + k_loc);
    const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(j_out + val_off + k_loc + 4u);
#else
    const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(val_in + val_off + k_loc);
    const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(val_in + val_off + k_loc + 4u);
#endif
    vec<bfloat, 4> gv0, gv1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const bfloat b0 = bfloat(g_sig * float(v0[r]));
      const bfloat b1 = bfloat(g_sig * float(v1[r]));
      gv0[r] = b0;
      gv1[r] = b1;
      gv_reg[c * 8 + r] = float(b0);
      gv_reg[c * 8 + 4 + r] = float(b1);
      sum_sq_gv = metal::fma(float(b0), float(b0), sum_sq_gv);
      sum_sq_gv = metal::fma(float(b1), float(b1), sum_sq_gv);
    }
    *(device vec<bfloat, 4>*)(gv + stream_off + k_loc) = gv0;
    *(device vec<bfloat, 4>*)(gv + stream_off + k_loc + 4u) = gv1;
  }
}

sum_sq_gv = simd_sum(sum_sq_gv);
if (lane == 0u) red_gv[sgid] = sum_sq_gv;
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_gv = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) tot_gv += red_gv[i];
const float inv_rms_gv = metal::rsqrt(tot_gv / float(HIDDEN) + eps);

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> ncw0 = *(const device vec<bfloat, 4>*)(norm_conv + nw_off + k_loc);
    const vec<bfloat, 4> ncw1 = *(const device vec<bfloat, 4>*)(norm_conv + nw_off + k_loc + 4u);
    vec<bfloat, 4> out0, out1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      out0[r] = bfloat(float(bfloat(gv_reg[c * 8 + r] * inv_rms_gv)) * float(ncw0[r]));
      out1[r] = bfloat(float(bfloat(gv_reg[c * 8 + 4 + r] * inv_rms_gv)) * float(ncw1[r]));
    }
    *(device vec<bfloat, 4>*)(gvn + stream_off + k_loc) = out0;
    *(device vec<bfloat, 4>*)(gvn + stream_off + k_loc + 4u) = out1;
  }
}

#elif PLE_MODE == 2

#ifndef ROW_MAP
#define ROW_MAP 0
#endif
#ifndef SKIP_NEW_STATE
#define SKIP_NEW_STATE 0
#endif
#ifndef FORK_TREE
#define FORK_TREE 0
#endif
#if FORK_TREE != 0
static_assert(SKIP_NEW_STATE != 0, "PLE_MODE 2 FORK_TREE requires SKIP_NEW_STATE != 0");
#endif

static_assert((C_TOT % 4) == 0, "C_TOT must be a multiple of 4");
static_assert(K_SIZE >= 1 && K_SIZE <= 8, "K_SIZE must be 1..8");
static_assert(STATE_LEN == (K_SIZE - 1) * DILATION, "STATE_LEN mismatch");

const int c0 = (int(threadgroup_position_in_grid.x) * 256 + int(thread_position_in_threadgroup.x)) * 4;
if (c0 >= C_TOT) return;

const int t = int(threadgroup_position_in_grid.y);
const int b = int(threadgroup_position_in_grid.z);
#if ROW_MAP != 0
const int s_row = int(row_map[b]);
#else
const int s_row = b;
#endif
const int s_len = gvn_shape[1];

float cw[4][K_SIZE];
if (t < s_len) {
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const device bfloat* cwp = conv_w + size_t(c0 + r) * size_t(K_SIZE);
#pragma clang loop unroll(full)
    for (int k = 0; k < K_SIZE; ++k) cw[r][k] = float(cwp[k]);
  }
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#if FORK_TREE != 0
  const int raw_mode = int(lane_modes[b]);
  const int lane_mode = (raw_mode == 1 || raw_mode == 2) ? raw_mode : 0;
  const int dr = (t == 0) ? 0 : ((t == 1) ? 1 : ((t == 2) ? ((lane_mode == 2) ? 1 : 2) : ((lane_mode == 0) ? 3 : 1)));
#endif
#pragma clang loop unroll(full)
  for (int k = 0; k < K_SIZE; ++k) {
    vec<bfloat, 4> xv;
#if FORK_TREE != 0
    if (k == K_SIZE - 1) {
      xv = *(const device vec<bfloat, 4>*)(gvn + (size_t(b) * size_t(s_len) + size_t(t)) * size_t(C_TOT) + size_t(c0));
    } else {
      const int idx = dr + k * DILATION;
      if (idx < STATE_LEN) {
        if (HAS_PREV != 0) {
          xv = *(const device vec<bfloat, 4>*)(prev_state + (size_t(s_row) * size_t(STATE_LEN) + size_t(idx)) * size_t(C_TOT) + size_t(c0));
        } else {
          xv = vec<bfloat, 4>(bfloat(0.0f));
        }
      } else {
        const int g_t = idx - STATE_LEN;
        xv = *(const device vec<bfloat, 4>*)(gvn + (size_t(b) * size_t(s_len) + size_t(g_t)) * size_t(C_TOT) + size_t(c0));
      }
    }
#else
    const int idx = t + k * DILATION;
    if (idx < STATE_LEN) {
      if (HAS_PREV != 0) {
        xv = *(const device vec<bfloat, 4>*)(prev_state + (size_t(s_row) * size_t(STATE_LEN) + size_t(idx)) * size_t(C_TOT) + size_t(c0));
      } else {
        xv = vec<bfloat, 4>(bfloat(0.0f));
      }
    } else {
      const int g_t = idx - STATE_LEN;
      xv = *(const device vec<bfloat, 4>*)(gvn + (size_t(b) * size_t(s_len) + size_t(g_t)) * size_t(C_TOT) + size_t(c0));
    }
#endif
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      acc[r] = metal::fma(float(xv[r]), cw[r][k], acc[r]);
    }
  }
  const size_t row_off = (size_t(b) * size_t(s_len) + size_t(t)) * size_t(C_TOT) + size_t(c0);
  const vec<bfloat, 4> gv4 = *(const device vec<bfloat, 4>*)(gv + row_off);
  const vec<bfloat, 4> st4 = *(const device vec<bfloat, 4>*)(stream_in + row_off);
  vec<bfloat, 4> res4;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float c_f = float(bfloat(acc[r]));
    const bfloat sig_bf = bfloat(1.0f / (1.0f + metal::exp(-c_f)));
    const bfloat c_act = bfloat(c_f * float(sig_bf));
    const bfloat addend = bfloat(float(gv4[r]) + float(c_act));
    res4[r] = bfloat(float(st4[r]) + float(addend));
  }
  *(device vec<bfloat, 4>*)(out + row_off) = res4;
}

#if SKIP_NEW_STATE == 0
if (t < STATE_LEN) {
  const int src_idx = s_len + t;
  vec<bfloat, 4> sv;
  if (src_idx < STATE_LEN) {
    if (HAS_PREV != 0) {
      sv = *(const device vec<bfloat, 4>*)(prev_state + (size_t(s_row) * size_t(STATE_LEN) + size_t(src_idx)) * size_t(C_TOT) + size_t(c0));
    } else {
      sv = vec<bfloat, 4>(bfloat(0.0f));
    }
  } else {
    const int g_t = src_idx - STATE_LEN;
    sv = *(const device vec<bfloat, 4>*)(gvn + (size_t(b) * size_t(s_len) + size_t(g_t)) * size_t(C_TOT) + size_t(c0));
  }
  *(device vec<bfloat, 4>*)(new_state + (size_t(b) * size_t(STATE_LEN) + size_t(t)) * size_t(C_TOT) + size_t(c0)) = sv;
}
#endif

#elif PLE_MODE == 3

static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HIDDEN must be a multiple of 256 up to 4096");
static_assert(HC >= 1 && HC <= 8, "HC must be 1..8");
constexpr int NSG = 8;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;

const int s_idx = int(threadgroup_position_in_grid.x);
const int m_idx = int(threadgroup_position_in_grid.y);
if (s_idx >= HC) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
#if HAS_JOINED != 0
const size_t j_row = size_t(m_idx) * size_t((HC + 1) * HIDDEN);
const size_t key_off = j_row + size_t(s_idx) * size_t(HIDDEN);
const size_t val_off = j_row + size_t(HC) * size_t(HIDDEN);
#else
const size_t key_off = stream_off;
const size_t val_off = size_t(m_idx) * size_t(HIDDEN);
#endif
#if HAS_WRITE != 0
const float pinj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
const size_t po_off = size_t(m_idx) * size_t(HIDDEN);
#endif

threadgroup float red_k[NSG];
threadgroup float red_q[NSG];
threadgroup float red_dot[NSG];
threadgroup float red_gv[NSG];

float k_reg[MAX_C * 8];
float q_reg[MAX_C * 8];
float sum_sq_k = 0.0f;
float sum_sq_q = 0.0f;

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
#if HAS_JOINED != 0
    const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(j_out + key_off + k_loc);
    const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(j_out + key_off + k_loc + 4u);
#else
    const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(key_in + key_off + k_loc);
    const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(key_in + key_off + k_loc + 4u);
#endif
    const vec<bfloat, 4> s0 = *(const device vec<bfloat, 4>*)(stream_in + stream_off + k_loc);
    const vec<bfloat, 4> s1 = *(const device vec<bfloat, 4>*)(stream_in + stream_off + k_loc + 4u);
#if HAS_WRITE != 0
    const vec<bfloat, 4> po0 = *(const device vec<bfloat, 4>*)(prev_out + po_off + k_loc);
    const vec<bfloat, 4> po1 = *(const device vec<bfloat, 4>*)(prev_out + po_off + k_loc + 4u);
    const vec<bfloat, 4> cur0 = vec<bfloat, 4>(metal::fma(float4(po0), float4(pinj_s), float4(s0)));
    const vec<bfloat, 4> cur1 = vec<bfloat, 4>(metal::fma(float4(po1), float4(pinj_s), float4(s1)));
#else
    const vec<bfloat, 4> cur0 = s0;
    const vec<bfloat, 4> cur1 = s1;
#endif
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const float kf0 = float(k0[r]);
      const float kf1 = float(k1[r]);
      const float sf0 = float(cur0[r]);
      const float sf1 = float(cur1[r]);
      k_reg[c * 8 + r] = kf0;
      k_reg[c * 8 + 4 + r] = kf1;
      q_reg[c * 8 + r] = sf0;
      q_reg[c * 8 + 4 + r] = sf1;
      sum_sq_k = metal::fma(kf0, kf0, sum_sq_k);
      sum_sq_k = metal::fma(kf1, kf1, sum_sq_k);
      sum_sq_q = metal::fma(sf0, sf0, sum_sq_q);
      sum_sq_q = metal::fma(sf1, sf1, sum_sq_q);
    }
  }
}

sum_sq_k = simd_sum(sum_sq_k);
sum_sq_q = simd_sum(sum_sq_q);
if (lane == 0u) {
  red_k[sgid] = sum_sq_k;
  red_q[sgid] = sum_sq_q;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_k = 0.0f;
float tot_q = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) {
  tot_k += red_k[i];
  tot_q += red_q[i];
}
const float eps = as_type<float>(uint(EPS_BITS));
const float inv_rms_k = metal::rsqrt(tot_k / float(HIDDEN) + eps);
const float inv_rms_q = metal::rsqrt(tot_q / float(HIDDEN) + eps);

float kq_dot = 0.0f;
#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> nkw0 = *(const device vec<bfloat, 4>*)(norm_key + nw_off + k_loc);
    const vec<bfloat, 4> nkw1 = *(const device vec<bfloat, 4>*)(norm_key + nw_off + k_loc + 4u);
    const vec<bfloat, 4> nqw0 = *(const device vec<bfloat, 4>*)(norm_query + nw_off + k_loc);
    const vec<bfloat, 4> nqw1 = *(const device vec<bfloat, 4>*)(norm_query + nw_off + k_loc + 4u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const bfloat kk0 = bfloat(float(bfloat(k_reg[c * 8 + r] * inv_rms_k)) * float(nkw0[r]));
      const bfloat kk1 = bfloat(float(bfloat(k_reg[c * 8 + 4 + r] * inv_rms_k)) * float(nkw1[r]));
      const bfloat qq0 = bfloat(float(bfloat(q_reg[c * 8 + r] * inv_rms_q)) * float(nqw0[r]));
      const bfloat qq1 = bfloat(float(bfloat(q_reg[c * 8 + 4 + r] * inv_rms_q)) * float(nqw1[r]));
      kq_dot += float(bfloat(float(kk0) * float(qq0)));
      kq_dot += float(bfloat(float(kk1) * float(qq1)));
    }
  }
}

kq_dot = simd_sum(kq_dot);
if (lane == 0u) red_dot[sgid] = kq_dot;
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_dot = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) tot_dot += red_dot[i];

const float gate_sc = float(bfloat(tot_dot)) * (1.0f / metal::sqrt(float(HIDDEN)));
const float g_abs = metal::max(metal::abs(gate_sc), 1e-6f);
const float g_sgn = (gate_sc > 0.0f) ? 1.0f : ((gate_sc < 0.0f) ? -1.0f : 0.0f);
const float g_signed = metal::sqrt(g_abs) * g_sgn;
const float g_sig = float(bfloat(1.0f / (1.0f + metal::exp(-g_signed))));

float gv_reg[MAX_C * 8];
float sum_sq_gv = 0.0f;
#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
#if HAS_JOINED != 0
    const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(j_out + val_off + k_loc);
    const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(j_out + val_off + k_loc + 4u);
#else
    const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(val_in + val_off + k_loc);
    const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(val_in + val_off + k_loc + 4u);
#endif
    vec<bfloat, 4> gv0, gv1, sgv0, sgv1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      gv0[r] = bfloat(g_sig * float(v0[r]));
      gv1[r] = bfloat(g_sig * float(v1[r]));
      sgv0[r] = bfloat(q_reg[c * 8 + r] + float(gv0[r]));
      sgv1[r] = bfloat(q_reg[c * 8 + 4 + r] + float(gv1[r]));
      gv_reg[c * 8 + r] = float(gv0[r]);
      gv_reg[c * 8 + 4 + r] = float(gv1[r]);
      sum_sq_gv = metal::fma(float(gv0[r]), float(gv0[r]), sum_sq_gv);
      sum_sq_gv = metal::fma(float(gv1[r]), float(gv1[r]), sum_sq_gv);
    }
    *(device vec<bfloat, 4>*)(stream_gv + stream_off + k_loc) = sgv0;
    *(device vec<bfloat, 4>*)(stream_gv + stream_off + k_loc + 4u) = sgv1;
  }
}

sum_sq_gv = simd_sum(sum_sq_gv);
if (lane == 0u) red_gv[sgid] = sum_sq_gv;
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot_gv = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG; ++i) tot_gv += red_gv[i];
const float inv_rms_gv = metal::rsqrt(tot_gv / float(HIDDEN) + eps);

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int b = c * NSG + int(sgid);
  if (b < NB_STREAM) {
    const size_t k_loc = size_t(b) * 256u + size_t(lane) * 8u;
    const vec<bfloat, 4> ncw0 = *(const device vec<bfloat, 4>*)(norm_conv + nw_off + k_loc);
    const vec<bfloat, 4> ncw1 = *(const device vec<bfloat, 4>*)(norm_conv + nw_off + k_loc + 4u);
    vec<bfloat, 4> out0, out1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      out0[r] = bfloat(float(bfloat(gv_reg[c * 8 + r] * inv_rms_gv)) * float(ncw0[r]));
      out1[r] = bfloat(float(bfloat(gv_reg[c * 8 + 4 + r] * inv_rms_gv)) * float(ncw1[r]));
    }
    *(device vec<bfloat, 4>*)(gvn + stream_off + k_loc) = out0;
    *(device vec<bfloat, 4>*)(gvn + stream_off + k_loc + 4u) = out1;
  }
}

#elif PLE_MODE == 4

static_assert((C_TOT % 4) == 0, "C_TOT must be a multiple of 4");
static_assert(K_SIZE >= 2 && K_SIZE <= 8, "K_SIZE must be 2..8");
static_assert(DILATION >= 1, "DILATION must be >= 1");
static_assert(STATE_LEN == (K_SIZE - 1) * DILATION, "STATE_LEN mismatch");
constexpr int T_TILE = 32;

const int c0 = (int(threadgroup_position_in_grid.x) * 256 + int(thread_position_in_threadgroup.x)) * 4;
if (c0 >= C_TOT) return;

const int gy = int(threadgroup_position_in_grid.y);
const int d_rem = gy % DILATION;
const int blk = gy / DILATION;
const int t_start = blk * (T_TILE * DILATION) + d_rem;
const int b = int(threadgroup_position_in_grid.z);
const int s_len = gvn_shape[1];
if (t_start >= s_len) return;

float cw[4][K_SIZE];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  const device bfloat* cwp = conv_w + size_t(c0 + r) * size_t(K_SIZE);
#pragma clang loop unroll(full)
  for (int k = 0; k < K_SIZE; ++k) cw[r][k] = float(cwp[k]);
}

vec<bfloat, 4> win[K_SIZE - 1];
#pragma clang loop unroll(full)
for (int k = 0; k < K_SIZE - 1; ++k) {
  const int idx = t_start + k * DILATION;
  if (idx < STATE_LEN) {
    if (HAS_PREV != 0) {
      win[k] = *(const device vec<bfloat, 4>*)(prev_state + (size_t(b) * size_t(STATE_LEN) + size_t(idx)) * size_t(C_TOT) + size_t(c0));
    } else {
      win[k] = vec<bfloat, 4>(bfloat(0.0f));
    }
  } else {
    const int g_t = idx - STATE_LEN;
    win[k] = *(const device vec<bfloat, 4>*)(gvn + (size_t(b) * size_t(s_len) + size_t(g_t)) * size_t(C_TOT) + size_t(c0));
  }
}

for (int step = 0; step < T_TILE; ++step) {
  const int t = t_start + step * DILATION;
  if (t >= s_len) break;
  const size_t row_off = (size_t(b) * size_t(s_len) + size_t(t)) * size_t(C_TOT) + size_t(c0);
  const vec<bfloat, 4> cur = *(const device vec<bfloat, 4>*)(gvn + row_off);
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma clang loop unroll(full)
  for (int k = 0; k < K_SIZE - 1; ++k) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      acc[r] = metal::fma(float(win[k][r]), cw[r][k], acc[r]);
    }
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    acc[r] = metal::fma(float(cur[r]), cw[r][K_SIZE - 1], acc[r]);
  }
  const vec<bfloat, 4> sgv4 = *(const device vec<bfloat, 4>*)(stream_gv + row_off);
  vec<bfloat, 4> res4;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const float c_f = float(bfloat(acc[r]));
    const bfloat sig_bf = bfloat(1.0f / (1.0f + metal::exp(-c_f)));
    const bfloat c_act = bfloat(c_f * float(sig_bf));
    res4[r] = bfloat(float(sgv4[r]) + float(c_act));
  }
  *(device vec<bfloat, 4>*)(out + row_off) = res4;
  if (t >= s_len - STATE_LEN) {
    *(device vec<bfloat, 4>*)(new_state + (size_t(b) * size_t(STATE_LEN) + size_t(t - (s_len - STATE_LEN))) * size_t(C_TOT) + size_t(c0)) = cur;
  }
#pragma clang loop unroll(full)
  for (int k = 0; k < K_SIZE - 2; ++k) {
    win[k] = win[k + 1];
  }
  win[K_SIZE - 2] = cur;
}

#elif PLE_MODE == 5

static_assert(HIDDEN >= 256 && (HIDDEN % 256) == 0 && HIDDEN <= 4096, "HIDDEN must be a multiple of 256 up to 4096");
static_assert(HC >= 1 && HC <= 8, "HC must be 1..8");
static_assert(K_SIZE >= 2 && K_SIZE <= 8, "K_SIZE must be 2..8");
static_assert(DILATION >= 1, "DILATION must be >= 1");
static_assert(STATE_LEN == (K_SIZE - 1) * DILATION, "STATE_LEN mismatch");

constexpr int NSG = 8;
constexpr int NB_STREAM = HIDDEN / 256;
constexpr int MAX_C = (NB_STREAM + NSG - 1) / NSG;
constexpr int T_TILE = 32;
constexpr int C_TOT = HC * HIDDEN;

const int s_idx = int(threadgroup_position_in_grid.x);
if (s_idx >= HC) return;

const int gy = int(threadgroup_position_in_grid.y);
const int d_rem = gy % DILATION;
const int blk = gy / DILATION;
const int t_start = blk * (T_TILE * DILATION) + d_rem;
const int b = int(threadgroup_position_in_grid.z);
const int s_len = stream_in_shape[1];
if (t_start >= s_len) return;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const float eps = as_type<float>(uint(EPS_BITS));
const float inv_sqrt_h = 1.0f / metal::sqrt(float(HIDDEN));
const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
const size_t st_base = size_t(b) * size_t(STATE_LEN) * size_t(C_TOT) + size_t(s_idx) * size_t(HIDDEN);

threadgroup float red_k[NSG];
threadgroup float red_q[NSG];
threadgroup float red_dot[NSG];
threadgroup float red_gv[NSG];

vec<bfloat, 4> nkw0[MAX_C], nkw1[MAX_C];
vec<bfloat, 4> nqw0[MAX_C], nqw1[MAX_C];
vec<bfloat, 4> ncw0[MAX_C], ncw1[MAX_C];
float cw0[MAX_C][4][K_SIZE];
float cw1[MAX_C][4][K_SIZE];

#pragma clang loop unroll(full)
for (int c = 0; c < MAX_C; ++c) {
  const int tb = c * NSG + int(sgid);
  if (tb < NB_STREAM) {
    const size_t k_loc = size_t(tb) * 256u + size_t(lane) * 8u;
    nkw0[c] = *(const device vec<bfloat, 4>*)(norm_key + nw_off + k_loc);
    nkw1[c] = *(const device vec<bfloat, 4>*)(norm_key + nw_off + k_loc + 4u);
    nqw0[c] = *(const device vec<bfloat, 4>*)(norm_query + nw_off + k_loc);
    nqw1[c] = *(const device vec<bfloat, 4>*)(norm_query + nw_off + k_loc + 4u);
    ncw0[c] = *(const device vec<bfloat, 4>*)(norm_conv + nw_off + k_loc);
    ncw1[c] = *(const device vec<bfloat, 4>*)(norm_conv + nw_off + k_loc + 4u);
    const size_t c_base = nw_off + k_loc;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      const device bfloat* cwp0 = conv_w + (c_base + size_t(r)) * size_t(K_SIZE);
      const device bfloat* cwp1 = conv_w + (c_base + 4u + size_t(r)) * size_t(K_SIZE);
      if constexpr (K_SIZE == 4) {
        const vec<bfloat, 4> w0v = *(const device vec<bfloat, 4>*)cwp0;
        const vec<bfloat, 4> w1v = *(const device vec<bfloat, 4>*)cwp1;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
          cw0[c][r][k] = float(w0v[k]);
          cw1[c][r][k] = float(w1v[k]);
        }
      } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < K_SIZE; ++k) {
          cw0[c][r][k] = float(cwp0[k]);
          cw1[c][r][k] = float(cwp1[k]);
        }
      }
    }
  }
}

vec<bfloat, 4> win0[MAX_C][K_SIZE - 1];
vec<bfloat, 4> win1[MAX_C][K_SIZE - 1];

for (int u = 0; u < (K_SIZE - 1) + T_TILE; ++u) {
  const int idx = t_start + u * DILATION;
  const bool is_warmup = (u < (K_SIZE - 1));
  if (is_warmup && idx < STATE_LEN) {
#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int tb = c * NSG + int(sgid);
      if (tb < NB_STREAM) {
        if (HAS_PREV != 0) {
          const size_t k_loc = size_t(tb) * 256u + size_t(lane) * 8u;
          const size_t p_off = st_base + size_t(idx) * size_t(C_TOT) + k_loc;
          win0[c][u] = *(const device vec<bfloat, 4>*)(prev_state + p_off);
          win1[c][u] = *(const device vec<bfloat, 4>*)(prev_state + p_off + 4u);
        } else {
          win0[c][u] = vec<bfloat, 4>(bfloat(0.0f));
          win1[c][u] = vec<bfloat, 4>(bfloat(0.0f));
        }
      }
    }
    continue;
  }

  const int t_row = idx - STATE_LEN;
  if (t_row >= s_len) break;

  const int m_idx = b * s_len + t_row;
  const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
  const size_t j_row = size_t(m_idx) * size_t((HC + 1) * HIDDEN);
  const size_t key_off = j_row + size_t(s_idx) * size_t(HIDDEN);
  const size_t val_off = j_row + size_t(HC) * size_t(HIDDEN);
#if HAS_WRITE != 0
  const float pinj_s = float(prev_inj[size_t(m_idx) * size_t(HC) + size_t(s_idx)]);
  const size_t po_off = size_t(m_idx) * size_t(HIDDEN);
#endif

  float k_reg[MAX_C * 8];
  float q_reg[MAX_C * 8];
  float sum_sq_k = 0.0f;
  float sum_sq_q = 0.0f;

#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int tb = c * NSG + int(sgid);
    if (tb < NB_STREAM) {
      const size_t k_loc = size_t(tb) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(j_out + key_off + k_loc);
      const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(j_out + key_off + k_loc + 4u);
      const vec<bfloat, 4> s0 = *(const device vec<bfloat, 4>*)(stream_in + stream_off + k_loc);
      const vec<bfloat, 4> s1 = *(const device vec<bfloat, 4>*)(stream_in + stream_off + k_loc + 4u);
#if HAS_WRITE != 0
      const vec<bfloat, 4> po0 = *(const device vec<bfloat, 4>*)(prev_out + po_off + k_loc);
      const vec<bfloat, 4> po1 = *(const device vec<bfloat, 4>*)(prev_out + po_off + k_loc + 4u);
      const vec<bfloat, 4> cur_s0 = vec<bfloat, 4>(metal::fma(float4(po0), float4(pinj_s), float4(s0)));
      const vec<bfloat, 4> cur_s1 = vec<bfloat, 4>(metal::fma(float4(po1), float4(pinj_s), float4(s1)));
#else
      const vec<bfloat, 4> cur_s0 = s0;
      const vec<bfloat, 4> cur_s1 = s1;
#endif
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float kf0 = float(k0[r]);
        const float kf1 = float(k1[r]);
        const float sf0 = float(cur_s0[r]);
        const float sf1 = float(cur_s1[r]);
        k_reg[c * 8 + r] = kf0;
        k_reg[c * 8 + 4 + r] = kf1;
        q_reg[c * 8 + r] = sf0;
        q_reg[c * 8 + 4 + r] = sf1;
        sum_sq_k = metal::fma(kf0, kf0, sum_sq_k);
        sum_sq_k = metal::fma(kf1, kf1, sum_sq_k);
        sum_sq_q = metal::fma(sf0, sf0, sum_sq_q);
        sum_sq_q = metal::fma(sf1, sf1, sum_sq_q);
      }
    }
  }

  sum_sq_k = simd_sum(sum_sq_k);
  sum_sq_q = simd_sum(sum_sq_q);
  if (lane == 0u) {
    red_k[sgid] = sum_sq_k;
    red_q[sgid] = sum_sq_q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot_k = 0.0f;
  float tot_q = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) {
    tot_k += red_k[i];
    tot_q += red_q[i];
  }
  const float inv_rms_k = metal::rsqrt(tot_k / float(HIDDEN) + eps);
  const float inv_rms_q = metal::rsqrt(tot_q / float(HIDDEN) + eps);

  float kq_dot = 0.0f;
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int tb = c * NSG + int(sgid);
    if (tb < NB_STREAM) {
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const bfloat kk0 = bfloat(float(bfloat(k_reg[c * 8 + r] * inv_rms_k)) * float(nkw0[c][r]));
        const bfloat kk1 = bfloat(float(bfloat(k_reg[c * 8 + 4 + r] * inv_rms_k)) * float(nkw1[c][r]));
        const bfloat qq0 = bfloat(float(bfloat(q_reg[c * 8 + r] * inv_rms_q)) * float(nqw0[c][r]));
        const bfloat qq1 = bfloat(float(bfloat(q_reg[c * 8 + 4 + r] * inv_rms_q)) * float(nqw1[c][r]));
        kq_dot += float(bfloat(float(kk0) * float(qq0)));
        kq_dot += float(bfloat(float(kk1) * float(qq1)));
      }
    }
  }

  kq_dot = simd_sum(kq_dot);
  if (lane == 0u) red_dot[sgid] = kq_dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot_dot = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) tot_dot += red_dot[i];

  const float gate_sc = float(bfloat(tot_dot)) * inv_sqrt_h;
  const float g_abs = metal::max(metal::abs(gate_sc), 1e-6f);
  const float g_sgn = (gate_sc > 0.0f) ? 1.0f : ((gate_sc < 0.0f) ? -1.0f : 0.0f);
  const float g_signed = metal::sqrt(g_abs) * g_sgn;
  const float g_sig = float(bfloat(1.0f / (1.0f + metal::exp(-g_signed))));

  float gv_reg[MAX_C * 8];
  vec<bfloat, 4> sgv0[MAX_C], sgv1[MAX_C];
  float sum_sq_gv = 0.0f;
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int tb = c * NSG + int(sgid);
    if (tb < NB_STREAM) {
      const size_t k_loc = size_t(tb) * 256u + size_t(lane) * 8u;
      const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(j_out + val_off + k_loc);
      const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(j_out + val_off + k_loc + 4u);
      vec<bfloat, 4> gv0, gv1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        gv0[r] = bfloat(g_sig * float(v0[r]));
        gv1[r] = bfloat(g_sig * float(v1[r]));
        if (!is_warmup) {
          sgv0[c][r] = bfloat(q_reg[c * 8 + r] + float(gv0[r]));
          sgv1[c][r] = bfloat(q_reg[c * 8 + 4 + r] + float(gv1[r]));
        }
        gv_reg[c * 8 + r] = float(gv0[r]);
        gv_reg[c * 8 + 4 + r] = float(gv1[r]);
        sum_sq_gv = metal::fma(float(gv0[r]), float(gv0[r]), sum_sq_gv);
        sum_sq_gv = metal::fma(float(gv1[r]), float(gv1[r]), sum_sq_gv);
      }
    }
  }

  sum_sq_gv = simd_sum(sum_sq_gv);
  if (lane == 0u) red_gv[sgid] = sum_sq_gv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot_gv = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < NSG; ++i) tot_gv += red_gv[i];
  const float inv_rms_gv = metal::rsqrt(tot_gv / float(HIDDEN) + eps);

  vec<bfloat, 4> cur0[MAX_C], cur1[MAX_C];
#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int tb = c * NSG + int(sgid);
    if (tb < NB_STREAM) {
      vec<bfloat, 4> g0, g1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        g0[r] = bfloat(float(bfloat(gv_reg[c * 8 + r] * inv_rms_gv)) * float(ncw0[c][r]));
        g1[r] = bfloat(float(bfloat(gv_reg[c * 8 + 4 + r] * inv_rms_gv)) * float(ncw1[c][r]));
      }
      cur0[c] = g0;
      cur1[c] = g1;
    }
  }

  if (is_warmup) {
#pragma clang loop unroll(full)
    for (int c = 0; c < MAX_C; ++c) {
      const int tb = c * NSG + int(sgid);
      if (tb < NB_STREAM) {
        win0[c][u] = cur0[c];
        win1[c][u] = cur1[c];
      }
    }
    continue;
  }

#pragma clang loop unroll(full)
  for (int c = 0; c < MAX_C; ++c) {
    const int tb = c * NSG + int(sgid);
    if (tb < NB_STREAM) {
      float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma clang loop unroll(full)
      for (int k = 0; k < K_SIZE - 1; ++k) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          acc0[r] = metal::fma(float(win0[c][k][r]), cw0[c][r][k], acc0[r]);
          acc1[r] = metal::fma(float(win1[c][k][r]), cw1[c][r][k], acc1[r]);
        }
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        acc0[r] = metal::fma(float(cur0[c][r]), cw0[c][r][K_SIZE - 1], acc0[r]);
        acc1[r] = metal::fma(float(cur1[c][r]), cw1[c][r][K_SIZE - 1], acc1[r]);
      }

      vec<bfloat, 4> res0, res1;
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        const float c_f0 = float(bfloat(acc0[r]));
        const bfloat sig_bf0 = bfloat(1.0f / (1.0f + metal::exp(-c_f0)));
        const bfloat c_act0 = bfloat(c_f0 * float(sig_bf0));
        res0[r] = bfloat(float(sgv0[c][r]) + float(c_act0));

        const float c_f1 = float(bfloat(acc1[r]));
        const bfloat sig_bf1 = bfloat(1.0f / (1.0f + metal::exp(-c_f1)));
        const bfloat c_act1 = bfloat(c_f1 * float(sig_bf1));
        res1[r] = bfloat(float(sgv1[c][r]) + float(c_act1));
      }

      const size_t k_loc = size_t(tb) * 256u + size_t(lane) * 8u;
      *(device vec<bfloat, 4>*)(out + stream_off + k_loc) = res0;
      *(device vec<bfloat, 4>*)(out + stream_off + k_loc + 4u) = res1;

      if (t_row >= s_len - STATE_LEN) {
        const size_t ns_off = st_base + size_t(t_row - (s_len - STATE_LEN)) * size_t(C_TOT) + k_loc;
        *(device vec<bfloat, 4>*)(new_state + ns_off) = cur0[c];
        *(device vec<bfloat, 4>*)(new_state + ns_off + 4u) = cur1[c];
      }

#pragma clang loop unroll(full)
      for (int k = 0; k < K_SIZE - 2; ++k) {
        win0[c][k] = win0[c][k + 1];
        win1[c][k] = win1[c][k + 1];
      }
      win0[c][K_SIZE - 2] = cur0[c];
      win1[c][K_SIZE - 2] = cur1[c];
    }
  }
}

#elif PLE_MODE == 6

// Single-dispatch batched PLE conv_state commit (`B = 1..64`, optional `ROW_MAP = 1` into `[cap, STATE_LEN, C_TOT]`):
//   `next_conv[s_row, t, c] = (L + t < STATE_LEN) ? prev_conv[s_row, L + t, c] : gvn[b, L + t - STATE_LEN, c]`
//   where `L = clamp(path_lens[b], 0, W)`. Pure subscript on `path_lens` and `row_map` (no device casts on small arrays).
// Grid: (ceil(C_TOT / (4 * 256)) * 256, STATE_LEN, B), TG: (256, 1, 1).
#ifndef ROW_MAP
#define ROW_MAP 0
#endif
#ifndef HAS_PREV
#define HAS_PREV 1
#endif
#ifndef PATH_PACK
#define PATH_PACK 0
#endif
static_assert((C_TOT % 4) == 0, "C_TOT must be a multiple of 4");
static_assert(STATE_LEN >= 1 && STATE_LEN <= 64, "STATE_LEN must be 1..64");

const int c0 = (int(threadgroup_position_in_grid.x) * 256 + int(thread_position_in_threadgroup.x)) * 4;
if (c0 >= C_TOT) return;

const int t = int(threadgroup_position_in_grid.y);
if (t >= STATE_LEN) return;
const int b = int(threadgroup_position_in_grid.z);
#if ROW_MAP != 0
const int s_row = int(row_map[b]);
#else
const int s_row = b;
#endif
const int w_len = int(gvn_shape[1]);
#if PATH_PACK != 0
const int pack = path_lens[b];
const int L_safe = clamp(int(uint(pack) & 7u), 0, min(w_len, 4));
#else
const int L_safe = clamp(path_lens[b], 0, w_len);
#endif
const int src_idx = L_safe + t;
vec<bfloat, 4> sv;
if (src_idx < STATE_LEN) {
  if (HAS_PREV != 0) {
    sv = *(const device vec<bfloat, 4>*)(prev_conv + (size_t(s_row) * size_t(STATE_LEN) + size_t(src_idx)) * size_t(C_TOT) + size_t(c0));
  } else {
    sv = vec<bfloat, 4>(bfloat(0.0f));
  }
} else {
#if PATH_PACK != 0
  const int g_t = min(int((uint(pack) >> (4u + 2u * uint(src_idx - STATE_LEN))) & 3u), w_len - 1);
#else
  const int g_t = src_idx - STATE_LEN;
#endif
  sv = *(const device vec<bfloat, 4>*)(gvn + (size_t(b) * size_t(w_len) + size_t(g_t)) * size_t(C_TOT) + size_t(c0));
}
*(device vec<bfloat, 4>*)(next_conv + (size_t(s_row) * size_t(STATE_LEN) + size_t(t)) * size_t(C_TOT) + size_t(c0)) = sv;

#endif
