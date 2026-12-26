const int splits = part_shape[0];
const int rows_rt = part_shape[1];
const int row = int(threadgroup_position_in_grid.y);
const int col = int(thread_position_in_threadgroup.x);
if (row >= rows_rt || col >= D) return;
float gmax = -1e38f;
for (int sp = 0; sp < splits; ++sp) {
  const size_t ml_idx = (size_t(sp) * size_t(rows_rt) + size_t(row)) * 2;
  if (ml[ml_idx + 1] > 0.0f) gmax = max(gmax, ml[ml_idx]);
}
float num = 0.0f, den = 0.0f;
for (int sp = 0; sp < splits; ++sp) {
  const size_t off = size_t(sp) * size_t(rows_rt) + size_t(row);
  const float s_sp = ml[off * 2 + 1];
  if (s_sp > 0.0f) {
    const float w = fast::exp2(ml[off * 2] - gmax);
    num += part[off * D + col] * w;
    den += s_sp * w;
  }
}
out[size_t(row) * D + col] = T(den > 0.0f ? (num / den) : 0.0f);
