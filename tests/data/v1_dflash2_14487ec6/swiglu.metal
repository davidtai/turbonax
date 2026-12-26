const int b_rt = gu_shape[1];
uint idx = thread_position_in_grid.x;
if (idx >= uint(b_rt * I)) return;
const int t = int(idx) / I, c = int(idx) % I;
const float g = float(gu[size_t(t) * (2 * I) + c]);
const float u = float(gu[size_t(t) * (2 * I) + I + c]);
act[idx] = T((g / (1.0f + metal::exp(-g))) * u);
