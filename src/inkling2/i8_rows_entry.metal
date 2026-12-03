// Inkling 2, PF_INT8=2: the MLP input rows X [S, D] (T) as stored, quantized by i8_rows.metal's rule (appended
// unchanged): the same codes the mid and norm kernels' twins wrote from the same X. One threadgroup a row of TG
// threads, element t + k * TG of the row to thread t. grid (TG, S, 1), threadgroup (TG, 1, 1).
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
float q8v[D / TG];
for (uint k = 0; k < D / TG; k++) q8v[k] = float(X[size_t(row) * D + t + k * TG]);
