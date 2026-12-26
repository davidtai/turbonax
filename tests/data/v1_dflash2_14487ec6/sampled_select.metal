const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid / 32u;
const uint lane = tid % 32u;
const int bi = int(threadgroup_position_in_grid.y);
const int EFF = cands_shape[1];
const float inv_t = inv_temps[bi];
const float softcap = fmeta[0];
const float top_p = fmeta[1];
const float min_p = fmeta[2];
const float eff_tp = fmeta[3];
const ulong base_seed = (ulong(seeds[bi * 2 + 1]) << 32) | ulong(seeds[bi * 2 + 0]);
threadgroup float tg_scores[64];
threadgroup float tg_probs[64];
threadgroup float tg_unary[64];
threadgroup int tg_cands[64];
threadgroup int tg_chosen_tok;
if (tid == 0u) tg_chosen_tok = anchor[bi];
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int t = 0; t < EFF; ++t) {
  const int prev_tok = tg_chosen_tok;
  const device T* p_row = pred + size_t(prev_tok) * size_t(RANK);
  const device T* h_row = hp + (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(RANK);
  const size_t step_off = (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(K);
  for (int j = int(sg); j < K; j += 8) {
    const int cand_tok = cands[step_off + size_t(j)];
    const float u_j = unary[step_off + size_t(j)];
    const device T* s_row = succ + size_t(cand_tok) * size_t(RANK);
    float acc = 0.0f;
    for (int r = int(lane); r < RANK; r += 32) {
      const float ph = float(T(float(p_row[r]) * float(h_row[r])));
      acc += ph * float(s_row[r]);
    }
    const float edge = simd_sum(acc);
    if (lane == 0u) {
      float sc = u_j + edge;
      if (softcap > 0.0f) sc = softcap * metal::tanh(sc / softcap);
      tg_scores[j] = sc * inv_t;
      tg_unary[j] = u_j;
      tg_cands[j] = cand_tok;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int ord[64];
    float sv[64];
    for (int j = 0; j < K; ++j) {
      ord[j] = j;
      sv[j] = tg_scores[j];
    }
    for (int i = 1; i < K; ++i) {
      const float kv = sv[i];
      const int ki = ord[i];
      int p = i - 1;
      while (p >= 0 && (kv > sv[p] || (kv == sv[p] && ki < ord[p]))) {
        sv[p + 1] = sv[p];
        ord[p + 1] = ord[p];
        p -= 1;
      }
      sv[p + 1] = kv;
      ord[p + 1] = ki;
    }
    const int n_keep_k = (TOP_K > 0 && TOP_K < K) ? TOP_K : K;
    int n_keep = n_keep_k;
    if (top_p < 1.0f && n_keep_k > 1) {
      const float mx = sv[0];
      if (metal::isfinite(mx)) {
        float sp_sum = 0.0f;
        float sp_e[64];
        for (int i = 0; i < n_keep_k; ++i) {
          const float e = metal::isfinite(sv[i]) ? metal::exp(sv[i] - mx) : 0.0f;
          sp_e[i] = e;
          sp_sum += e;
        }
        if (sp_sum > 0.0f) {
          const float inv_sp = 1.0f / sp_sum;
          float cum = 0.0f;
          int cut = 0;
          for (int i = 0; i < n_keep_k; ++i) {
            if (cum < top_p) {
              cut = i + 1;
            } else {
              break;
            }
            cum += sp_e[i] * inv_sp;
          }
          n_keep = max(1, cut);
        }
      }
    }
    const float mx_keep = sv[0];
    const float min_thresh = (min_p > 0.0f && metal::isfinite(mx_keep)) ? (mx_keep + metal::log(min_p)) : -INFINITY;
    float kept[64];
    for (int j = 0; j < K; ++j) kept[j] = 0.0f;
    float sum_e = 0.0f;
    if (metal::isfinite(mx_keep)) {
      for (int i = 0; i < n_keep; ++i) {
        if (metal::isfinite(sv[i]) && sv[i] >= min_thresh) {
          const float e = metal::exp(sv[i] - mx_keep);
          kept[ord[i]] = e;
          sum_e += e;
        }
      }
    }
    float mass = 1.0f;
    if (TRUE_MASS != 0) {
      float um = 0.0f;
      for (int j = 0; j < K; ++j) {
        const float u = tg_unary[j];
        if (metal::isfinite(u)) um += metal::exp(u);
      }
      mass = metal::min(1.0f, um / eff_tp);
    }
    const float inv_s = (sum_e > 0.0f && metal::isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
    for (int j = 0; j < K; ++j) {
      tg_probs[j] = (inv_s > 0.0f) ? (kept[j] * inv_s) : (j == ord[0] ? 1.0f : 0.0f);
    }
    ulong z = (base_seed + ulong(t) * 0x9E3779B97F4A7C15UL) ^ (ulong(bi) * 0xD2B74407B1CE6E93UL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z = z ^ (z >> 31);
    const float u_draw = float(z >> 40) * (1.0f / 16777216.0f);
    float cdf = 0.0f;
    int last_nz = ord[0];
    int picked_j = -1;
    for (int j = 0; j < K; ++j) {
      const float pj = tg_probs[j];
      if (pj > 0.0f) {
        last_nz = j;
        cdf += pj;
        if (u_draw < cdf) {
          picked_j = j;
          break;
        }
      }
    }
    if (picked_j < 0) picked_j = last_nz;
    if (TRUE_MASS != 0) {
      for (int j = 0; j < K; ++j) tg_probs[j] *= mass;
    }
    const int tok = tg_cands[picked_j];
    tg_chosen_tok = tok;
    const size_t out_idx = size_t(bi) * size_t(EFF) + size_t(t);
    picks[out_idx] = tok;
    chosen_q[out_idx] = tg_probs[picked_j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = int(tid); j < K; j += 256) {
    out_probs[step_off + size_t(j)] = tg_probs[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
