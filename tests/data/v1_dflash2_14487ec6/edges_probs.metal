const int lane = int(thread_position_in_threadgroup.x);
const int i = int(threadgroup_position_in_grid.x);
const int t = int(threadgroup_position_in_grid.y);
const size_t out_base = (size_t(t) * K + size_t(i)) * K;
if (t == 0 && i > 0) {
  for (int j = lane; j < K; j += 32) probs[out_base + j] = 0.0f;
  return;
}
const int prev_tok = (t == 0) ? anchor[0] : cands[(t - 1) * K + i];
const device T* p_row = pred + size_t(prev_tok) * RANK;
const device T* h_row = hp + size_t(t) * RANK;
threadgroup float sc[64];
for (int j = 0; j < K; ++j) {
  const int cand_tok = cands[t * K + j];
  const device T* s_row = succ + size_t(cand_tok) * RANK;
  float acc = 0.0f;
  for (int r = lane; r < RANK; r += 32) {
    const float ph = float(T(float(p_row[r]) * float(h_row[r])));
    acc += ph * float(s_row[r]);
  }
  const float edge = simd_sum(acc);
  if (lane == 0) sc[j] = unary[t * K + j] + edge;
}
if (lane == 0) {
  float m_val = -INFINITY;
  for (int j = 0; j < K; ++j) {
    const float c = sc[j];
    if (metal::isfinite(c) && c > m_val) m_val = c;
  }
  if (!metal::isfinite(m_val) || m_val <= -1e30f) {
    for (int j = 0; j < K; ++j) probs[out_base + j] = 0.0f;
  } else {
    float sum_e = 0.0f;
    for (int j = 0; j < K; ++j) {
      const float c = sc[j];
      const float e = metal::isfinite(c) ? metal::exp(c - m_val) : 0.0f;
      sc[j] = e;
      sum_e += e;
    }
    float mass = 1.0f;
    if (TRUE_MASS != 0) {
      float um = 0.0f;
      for (int j = 0; j < K; ++j) {
        const float u = unary[t * K + j];
        if (metal::isfinite(u)) um += metal::exp(u);
      }
      mass = min(1.0f, um);
    }
    const float inv_s = (sum_e > 0.0f && metal::isfinite(sum_e)) ? (mass / sum_e) : 0.0f;
    for (int j = 0; j < K; ++j) probs[out_base + j] = sc[j] * inv_s;
  }
}
