const int lane = int(thread_position_in_threadgroup.x);
const int t = int(threadgroup_position_in_grid.y);
const int gh = int(threadgroup_position_in_grid.z);
const int B_len = pos_arr[1];
