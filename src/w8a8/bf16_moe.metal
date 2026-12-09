// Fused BF16 3D MoE Decode GEMV kernels (`M = 1..4`):
//   BF16_MOE_MODE == 1: bf16_moe_gemv_s1_swiglu  (Stage-1 gate_up [E, 2*INTER, K] + SwiGLU -> ACT [total_pairs, INTER] bf16)
//   BF16_MOE_MODE == 2: bf16_moe_gemv_s2_wsum    (Stage-2 down [E, K_OUT, INTER] across topk + weighted sum -> OUT [M, K_OUT] bf16)

#if BF16_MOE_MODE == 1

static_assert((K % 256) == 0 && K >= 256, "K must be a multiple of 256");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int i = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (i >= INTER) return;

const uint pair = threadgroup_position_in_grid.y;
const uint ex = uint(INDS[pair]);
const uint tok = pair / uint(K_TOP);

const device bfloat* x_ptr = X + size_t(tok) * size_t(K);
const device bfloat* wg_ptr = W + (size_t(ex) * size_t(2 * INTER) + size_t(i)) * size_t(K);
const device bfloat* wu_ptr = wg_ptr + size_t(INTER) * size_t(K);

float acc_g = 0.0f;
float acc_u = 0.0f;
int k0 = int(lane) * 8;
if (k0 < K) {
  vec<bfloat, 4> wg0_cur = *(const device vec<bfloat, 4>*)(wg_ptr + k0);
  vec<bfloat, 4> wg1_cur = *(const device vec<bfloat, 4>*)(wg_ptr + k0 + 4);
  vec<bfloat, 4> wu0_cur = *(const device vec<bfloat, 4>*)(wu_ptr + k0);
  vec<bfloat, 4> wu1_cur = *(const device vec<bfloat, 4>*)(wu_ptr + k0 + 4);
  for (; k0 < K; k0 += 256) {
    vec<bfloat, 4> wg0_nxt = vec<bfloat, 4>(0);
    vec<bfloat, 4> wg1_nxt = vec<bfloat, 4>(0);
    vec<bfloat, 4> wu0_nxt = vec<bfloat, 4>(0);
    vec<bfloat, 4> wu1_nxt = vec<bfloat, 4>(0);
    if (k0 + 256 < K) {
      const int kn = k0 + 256;
      wg0_nxt = *(const device vec<bfloat, 4>*)(wg_ptr + kn);
      wg1_nxt = *(const device vec<bfloat, 4>*)(wg_ptr + kn + 4);
      wu0_nxt = *(const device vec<bfloat, 4>*)(wu_ptr + kn);
      wu1_nxt = *(const device vec<bfloat, 4>*)(wu_ptr + kn + 4);
    }
    const float4 x0 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0));
    const float4 x1 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0 + 4));
    acc_g += metal::dot(x0, float4(wg0_cur)) + metal::dot(x1, float4(wg1_cur));
    acc_u += metal::dot(x0, float4(wu0_cur)) + metal::dot(x1, float4(wu1_cur));
    wg0_cur = wg0_nxt;
    wg1_cur = wg1_nxt;
    wu0_cur = wu0_nxt;
    wu1_cur = wu1_nxt;
  }
}

const float g = simd_sum(acc_g);
const float u = simd_sum(acc_u);
if (lane == 0u) {
  ACT[size_t(pair) * size_t(INTER) + size_t(i)] = bfloat((g / (1.0f + metal::exp(-g))) * u);
}

#elif BF16_MOE_MODE == 2

#ifndef WITH_SHARED
#define WITH_SHARED 0
#endif

static_assert((INTER % 256) == 0 && INTER >= 256, "INTER must be a multiple of 256");

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= K_OUT) return;

const int tok = int(threadgroup_position_in_grid.y);
threadgroup uint ex_tg[16];
threadgroup float sc_tg[16];
if (TOPK <= 16 && tid < uint(TOPK)) {
  ex_tg[tid] = uint(INDS[tok * TOPK + int(tid)]);
  sc_tg[tid] = float(SCORES[tok * TOPK + int(tid)]);
}
if constexpr (TOPK <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

float tok_acc = 0.0f;
if constexpr (INTER == 512 && TOPK >= 1 && TOPK <= 16) {
  const int k0_lo = int(lane) * 8;
  const int k0_hi = k0_lo + 256;
  const device bfloat* w_cur = W_DN + (size_t(ex_tg[0]) * size_t(K_OUT) + size_t(n)) * 512u;
  vec<bfloat, 4> w0_cur = *(const device vec<bfloat, 4>*)(w_cur + k0_lo);
  vec<bfloat, 4> w1_cur = *(const device vec<bfloat, 4>*)(w_cur + k0_lo + 4);
  for (int t = 0; t < TOPK; ++t) {
    const int pair = tok * TOPK + t;
    const device bfloat* x_ptr = ACT + size_t(pair) * 512u;
    const vec<bfloat, 4> w2 = *(const device vec<bfloat, 4>*)(w_cur + k0_hi);
    const vec<bfloat, 4> w3 = *(const device vec<bfloat, 4>*)(w_cur + k0_hi + 4);
    const float4 x0 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0_lo));
    const float4 x1 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0_lo + 4));
    const float4 x2 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0_hi));
    const float4 x3 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0_hi + 4));

    const device bfloat* w_nxt = w_cur;
    vec<bfloat, 4> w0_nxt = vec<bfloat, 4>(0);
    vec<bfloat, 4> w1_nxt = vec<bfloat, 4>(0);
    if (t + 1 < TOPK) {
      w_nxt = W_DN + (size_t(ex_tg[t + 1]) * size_t(K_OUT) + size_t(n)) * 512u;
      w0_nxt = *(const device vec<bfloat, 4>*)(w_nxt + k0_lo);
      w1_nxt = *(const device vec<bfloat, 4>*)(w_nxt + k0_lo + 4);
    }

    float expert_acc = metal::dot(x0, float4(w0_cur)) + metal::dot(x1, float4(w1_cur));
    expert_acc += metal::dot(x2, float4(w2)) + metal::dot(x3, float4(w3));
    const float expert_total = simd_sum(expert_acc);
    tok_acc = metal::fma(expert_total, sc_tg[t], tok_acc);
    w_cur = w_nxt;
    w0_cur = w0_nxt;
    w1_cur = w1_nxt;
  }
} else {
  for (int t = 0; t < TOPK; ++t) {
    const int pair = tok * TOPK + t;
    const uint ex = (TOPK <= 16) ? ex_tg[t] : uint(INDS[pair]);
    const float w_score = (TOPK <= 16) ? sc_tg[t] : float(SCORES[pair]);
    const device bfloat* x_ptr = ACT + size_t(pair) * size_t(INTER);
    const device bfloat* w_ptr = W_DN + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER);

    float expert_acc = 0.0f;
    int k0 = int(lane) * 8;
    if (k0 < INTER) {
      vec<bfloat, 4> w0_cur = *(const device vec<bfloat, 4>*)(w_ptr + k0);
      vec<bfloat, 4> w1_cur = *(const device vec<bfloat, 4>*)(w_ptr + k0 + 4);
      for (; k0 < INTER; k0 += 256) {
        vec<bfloat, 4> w0_nxt = vec<bfloat, 4>(0);
        vec<bfloat, 4> w1_nxt = vec<bfloat, 4>(0);
        if (k0 + 256 < INTER) {
          const int kn = k0 + 256;
          w0_nxt = *(const device vec<bfloat, 4>*)(w_ptr + kn);
          w1_nxt = *(const device vec<bfloat, 4>*)(w_ptr + kn + 4);
        }
        const float4 x0 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0));
        const float4 x1 = float4(*(const device vec<bfloat, 4>*)(x_ptr + k0 + 4));
        expert_acc += metal::dot(x0, float4(w0_cur)) + metal::dot(x1, float4(w1_cur));
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
      }
    }
    const float expert_total = simd_sum(expert_acc);
    tok_acc = metal::fma(expert_total, w_score, tok_acc);
  }
}

const float total = tok_acc;
if (lane == 0u) {
#if WITH_SHARED != 0
  const float g_val = float(GATE[tok]);
  const float s_val = float(SHARED[size_t(tok) * size_t(K_OUT) + size_t(n)]);
  const float sig = 1.0f / (1.0f + metal::exp(-g_val));
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = bfloat(total + s_val * sig);
#else
  OUT[size_t(tok) * size_t(K_OUT) + size_t(n)] = bfloat(total);
#endif
}

#endif
