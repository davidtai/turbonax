const int lane = int(thread_position_in_threadgroup.x);
const int t = int(threadgroup_position_in_grid.y);
const int gh = int(threadgroup_position_in_grid.z);
const int Q_LEN = qkv_shape[1];
const int bi = 0;
const int total_dim = (HQ + 2 * HKV) * D;
const float pos = float(pos_arr[0] + t);
