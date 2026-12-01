// turbonax_reduce_*: the split-K pass. y[m, n] = epilogue(sum over s of part[s * M + m, n]): part is the GEMM's
// [S * M, N] slice sums (kernels/gemm.metal with SPLIT S), one thread an output. Template: N, S (ints), T (the output
// type). Defines: TACC (int32_t or float), INT8 (y = T(float(acc) * xs[m] * ws[n]); 0: y = T(acc)), and for a B/R
// fold WROW (below). int32 slice sums add exactly, so an int8 output has the bits of the unsplit GEMM.
const uint i = thread_position_in_grid.x;
const int M = part_shape[0] / S;
const size_t total = size_t(M) * N;
if (size_t(i) >= total) return;
TACC acc = part[i];
for (int s = 1; s < S; ++s) acc += part[size_t(s) * total + i];
#if defined(WROW) && WROW
// B/R's pass (gemm.metal MODE 2, WROW): y = T((the slices' f32 sums added in order) * ws[n]).
const int n = int(i % uint(N));
y[i] = T(acc * ws[n]);
#elif INT8
const int n = int(i % uint(N));
const int m = int(i / uint(N));
y[i] = T(float(acc) * xs[m] * ws[n]);
#else
y[i] = T(acc);
#endif
