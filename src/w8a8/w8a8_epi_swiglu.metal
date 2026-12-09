// Every tile stores here, at coordinates (no store()). The hand layout: a thread's elements 4j .. 4j + 3 are four
// adjacent columns of one row, the first at a multiple of 4 (two whole gate/up pairs; src/mpp_layout.zig checks it
// against MPP's map). A run whose four elements are not all used, or a capacity past CAP, writes NaN.
const int NO = N / 2;
constexpr int CAP = BM * BN / 128;
bool over = false;
const ulong hm = tnx_held_mask<CAP>(cT, over);
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN(hm, CAP, cT, i, r, c) {
  if ((i & 3) != 0) continue;
  const int n = n0 + c, m = m0 + r;
  if (m >= M || n >= N) continue;
  const float xsm = xs[m];
  const float g0 = float(cT[i]) * xsm * ws[n], u0 = float(cT[i + 1]) * xsm * ws[n + 1];
  const float g1 = float(cT[i + 2]) * xsm * ws[n + 2], u1 = float(cT[i + 3]) * xsm * ws[n + 3];
  const bool bad = over || ((hm >> i) & 15ul) != 15ul;
  *(device vec<T, 2>*)(y + (size_t)m * NO + n / 2) = bad ? vec<T, 2>(T(TNX_NAN), T(TNX_NAN)) : vec<T, 2>(T(g0 / (1.0f + exp(-g0)) * u0), T(g1 / (1.0f + exp(-g1)) * u1));
}