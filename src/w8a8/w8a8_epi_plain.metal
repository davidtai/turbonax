auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
TNX_FOR_HELD(cT, i, r, c) {
  const int n = min(n0 + c, N - 1), m = min(m0 + r, M - 1);
  dT[i] = T(float(cT[i]) * xs[m] * ws[n]);
}
if (m0 + BM <= M && n0 + BN <= N) {
  tensor<device T, dextents<int, 2>, tensor_inline> D((device T*)y + (size_t)m0 * N + n0, dextents<int, 2>(N - n0, M - m0), array<int, 2>({1, N}));
  auto dS = D.template slice<BN, BM>(0, 0);
  dT.store(dS);
} else {
  TNX_FOR_HELD(cT, i, r, c) {
    const int n = n0 + c, m = m0 + r;
    if (m < M && n < N) y[(size_t)m * N + n] = dT[i];
  }
}