const int K = xq_shape[1];
const int M = xq_shape[0];
const int N = wq_shape[0];
const uint n_tiles = (uint(N) + uint(BN) - 1u) / uint(BN);
const uint m_tiles = (uint(M) + uint(BM) - 1u) / uint(BM);
uint m_idx;
uint n_idx;
if constexpr (SWZ > 0) {
  const uint tg_x = threadgroup_position_in_grid.x;
  const uint tg_y = threadgroup_position_in_grid.y;
  m_idx = tg_x / uint(SWZ);
  n_idx = tg_y * uint(SWZ) + (tg_x % uint(SWZ));
} else {
  n_idx = threadgroup_position_in_grid.x;
  m_idx = threadgroup_position_in_grid.y;
}
if (m_idx >= m_tiles || n_idx >= n_tiles) return;

const int m0 = int(m_idx) * BM;
const int n0 = int(n_idx) * BN;

constexpr auto desc = matmul2d_descriptor(
    BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;

tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq + (size_t)m0 * K, dextents<int, 2>(K, M - m0), array<int, 2>({1, K}));
tensor<device int8_t, dextents<int, 2>, tensor_inline> B(
    (device int8_t*)wq + (size_t)n0 * K, dextents<int, 2>(K, N - n0), array<int, 2>({1, K}));

auto a0 = A.template slice<BK, BM>(0, 0);
auto b0 = B.template slice<BK, BN>(0, 0);
auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
TNX_FOR_HELD_V(cT, i) cT[i] = 0;

for (int k0 = 0; k0 < K; k0 += BK) {
  auto a = A.template slice<BK, BM>(k0, 0);
  auto b = B.template slice<BK, BN>(k0, 0);
  op.run(a, b, cT);
}

threadgroup float xs_t[BM];
threadgroup float ws_t[BN];
const uint tid = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
constexpr uint NT = uint(NSG) * 32u;
for (uint i = tid; i < uint(BM); i += NT) {
  xs_t[i] = xs[min(m0 + int(i), M - 1)];
}
for (uint i = tid; i < uint(BN); i += NT) {
  ws_t[i] = ws[min(n0 + int(i), N - 1)];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
TNX_FOR_HELD(cT, i, r, c) {
  dT[i] = T(float(cT[i]) * xs_t[r] * ws_t[c]);
}

if (m0 + BM <= M && n0 + BN <= N) {
  tensor<device T, dextents<int, 2>, tensor_inline> D(
      (device T*)y + (size_t)m0 * N + n0, dextents<int, 2>(N - n0, M - m0), array<int, 2>({1, N}));
  auto dS = D.template slice<BN, BM>(0, 0);
  dT.store(dS);
} else {
  TNX_FOR_HELD(cT, i, r, c) {
    const int n = n0 + c;
    const int m = m0 + r;
    if (m < M && n < N) y[(size_t)m * N + n] = dT[i];
  }
}
