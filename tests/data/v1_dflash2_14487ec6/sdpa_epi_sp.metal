
if (row_ok) {
  const size_t at = size_t(fm) * HQ + head;
  const bool has_s = row_sum > 0.0f;
  for (int db = 0; db < D / 8; ++db) {
    const float o0 = acc[db].thread_elements()[0];
    const float o1 = acc[db].thread_elements()[1];
    out[at * D + db * 8 + fn] = T(has_s ? (o0 / row_sum) : 0.0f);
    out[at * D + db * 8 + fn + 1] = T(has_s ? (o1 / row_sum) : 0.0f);
  }
}
