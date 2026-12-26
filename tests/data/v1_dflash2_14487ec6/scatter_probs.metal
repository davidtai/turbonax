const uint lid = thread_position_in_threadgroup.x;
const int col = int(thread_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
threadgroup int s_ids[64];
threadgroup float s_probs[64];
if (lid < uint(K)) {
  const size_t idx = size_t(row) * K + lid;
  s_ids[lid] = ids[idx];
  s_probs[lid] = probs[idx];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (col >= V) return;
float p = 0.0f;
for (int j = 0; j < K; ++j) {
  p = (s_ids[j] == col) ? s_probs[j] : p;
}
out[size_t(row) * V + col] = p;
