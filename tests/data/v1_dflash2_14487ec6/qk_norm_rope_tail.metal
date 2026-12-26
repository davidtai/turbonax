const float log_theta = fmeta[1];
constexpr int HALF = D / 2;
if (TRAD == 0) {
  for (int i = lane; i < HALF; i += 32) {
    const float a = float(in_row[i]) * inv * float(k_norm[i]);
    const float b = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);
    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
    const float ang = float(pos) * freq;
    const float ca = metal::cos(ang);
    const float sa = metal::sin(ang);
    dst[i] = T(a * ca - b * sa);
    dst[i + HALF] = T(b * ca + a * sa);
  }
} else {
  for (int p = lane; p < HALF; p += 32) {
    const float a = float(in_row[2 * p]) * inv * float(k_norm[2 * p]);
    const float b = float(in_row[2 * p + 1]) * inv * float(k_norm[2 * p + 1]);
    const float freq = metal::exp(-log_theta * (2.0f * float(p) / float(D)));
    const float ang = float(pos) * freq;
    const float ca = metal::cos(ang);
    const float sa = metal::sin(ang);
    dst[2 * p] = T(a * ca - b * sa);
    dst[2 * p + 1] = T(b * ca + a * sa);
  }
}
