const int total_dim = 2 * HKV * D;
const device T* in_row = kv + size_t(t) * total_dim + size_t(gh) * D;
if (gh >= HKV) {
  const int vh = gh - HKV;
  device T* dst = v_out + (size_t(vh) * B_len + size_t(t)) * D;
  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
  return;
}
device T* dst = k_out + (size_t(gh) * B_len + size_t(t)) * D;
float ss = 0.0f;
for (int i = lane; i < D; i += 32) {
  const float v = float(in_row[i]);
  ss += v * v;
}
ss = simd_sum(ss);
const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
