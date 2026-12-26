
const device T* in_row = qkv + (size_t(bi) * Q_LEN + size_t(t)) * total_dim + size_t(gh) * D;
if (gh >= HQ + HKV) {
  const int vh = gh - (HQ + HKV);
  device T* dst = v_out + ((size_t(bi) * HKV + size_t(vh)) * Q_LEN + size_t(t)) * D;
  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
  return;
}
const bool is_q = (gh < HQ);
const device T* nw = is_q ? q_norm : k_norm;
device T* dst = is_q
  ? (q_out + ((size_t(bi) * HQ + size_t(gh)) * Q_LEN + size_t(t)) * D)
  : (k_out + ((size_t(bi) * HKV + size_t(gh - HQ)) * Q_LEN + size_t(t)) * D);
float ss = 0.0f;
for (int i = lane; i < D; i += 32) {
  const float v = float(in_row[i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
const float log_theta = fmeta[1];
constexpr int HALF = D / 2;
if (TRAD == 0) {
  for (int i = lane; i < HALF; i += 32) {
    const float a = float(in_row[i]) * inv * float(nw[i]);
    const float b = float(in_row[i + HALF]) * inv * float(nw[i + HALF]);
    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
    const float ang = pos * freq;
    const float ca = metal::cos(ang);
    const float sa = metal::sin(ang);
    dst[i] = T(a * ca - b * sa);
    dst[i + HALF] = T(b * ca + a * sa);
  }
} else {
  for (int p = lane; p < HALF; p += 32) {
    const float a = float(in_row[2 * p]) * inv * float(nw[2 * p]);
    const float b = float(in_row[2 * p + 1]) * inv * float(nw[2 * p + 1]);
    const float freq = metal::exp(-log_theta * (2.0f * float(p) / float(D)));
    const float ang = pos * freq;
    const float ca = metal::cos(ang);
    const float sa = metal::sin(ang);
    dst[2 * p] = T(a * ca - b * sa);
    dst[2 * p + 1] = T(b * ca + a * sa);
  }
}
