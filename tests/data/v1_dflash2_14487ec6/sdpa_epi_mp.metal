
if (row_ok) {
  const size_t at = (size_t(split) * Q_LEN + size_t(fm)) * HQ + head;
  for (int db = 0; db < D / 8; ++db) {
    part[at * D + db * 8 + fn] = acc[db].thread_elements()[0];
    part[at * D + db * 8 + fn + 1] = acc[db].thread_elements()[1];
  }
  if (fn == 0) {
    ml[at * 2] = row_max;
    ml[at * 2 + 1] = row_sum;
  }
}
