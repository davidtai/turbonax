// turbonax_hint8_nax_narrow: M=1..32 INT8xINT8 NAX GEMM (`NARROW_OP == 1`), fused single-pass H=256
// activation quantizer (`NARROW_OP == 2`), and fused M=1..16 rotation+quant+NAX GEMM (`NARROW_OP == 3`).
//
// NARROW_OP == 1 (`gemmI8Narrow`, compiled with src/mpp.metal header):
//   16 x BN (BN = 32 or 64, default 64) per threadgroup (`NSG` = 1, 2 or 4 simdgroups, default 4) using Apple NAX
//   `matmul2d(16, BN, 32)` (`execution_simdgroup`, direct int8 x int8 -> int32, ZERO BF16 dequant,
//   ZERO TG weight staging). Weight `B` is read directly from `device` `b_tensor`; activation rows
//   M = 1..32 are bounds-checked in registers (`live0`, `live1`, zero extra MLX pad kernel).
//   Defines: NARROW_OP 1, IS_BLOCK (0: RF xs[M], ws[N]; 1: B256F xs[M, K/256] or [K/256, M] with XS_BLK_MAJOR=1, ws[N, K/256] or [K/256, N] with WS_BLK_MAJOR=1), NSG (1, 2, or 4), BN (32 or 64).
//   Template dtype: T (bfloat, half, float).
//   Grid: (ceil(M / 16) * (N / BN) * NSG * 32, 1, 1), threadgroup: (NSG * 32, 1, 1).
//   TG SRAM: (NSG - 1) * 16 * BN * 4 bytes = 12,288 bytes at BN=64/NSG=4 (6,144 bytes at BN=32/NSG=4).
//
// NARROW_OP == 2 (`quantizeActSmallM`, no MPP header):
//   Fused single-pass H=256 activation rotation + quantization (`x [M, K]` -> `xq [M, K]` int8, `xs` f32)
//   for M <= 32, K % 256 == 0, computing splitmix64 signs on the fly in registers (0 sign-table read).
//   Defines: NARROW_OP 2, IS_BLOCK (0: RF xs[M], template int K; 1: B256F xs[M, K/256]).
//   IS_BLOCK == 1 grid: ((K / 256) * 32, M, 1), threadgroup: (32, 1, 1), 0 TG SRAM, 0 barriers.
//   IS_BLOCK == 0 grid: (M * 256, 1, 1), threadgroup: (256, 1, 1), 32 bytes TG SRAM, 1 barrier.
//
// NARROW_OP == 3 (`gemmI8NarrowFused`, compiled with src/mpp.metal header):
//   Single-launch fused H=256 rotation + per-256-block INT8 activation quantization + 16 x 64 NAX GEMM
//   for 1 <= M <= 16 against RF weights (`wq [N, K]` int8, `ws [N]` f32, K % 256 == 0, N % 64 == 0).
//   Eliminates the separate `quantizeActSmallM` dispatch and DRAM `xq` round-trip by staging per-SG
//   quantized 256-block activations in shared TG SRAM (reused for final cross-SG reduction).
//   Defines: NARROW_OP 3, NSG (1, 2, or 4; default 4).
//   Template args: dtype T (bfloat, half, float), int MAX_M (8 or 16).
//   Grid: ((N / 64) * NSG * 32, 1, 1), threadgroup: (NSG * 32, 1, 1).
//   TG SRAM: max(NSG * MAX_M * 276, (NSG - 1) * 1024 * 4) bytes (12,288 B at MAX_M=8, 17,664 B at MAX_M=16).

#if NARROW_OP == 2 || NARROW_OP == 3

// H=256 butterfly over v_[off .. off + 7] for lane `lane_` (8 values/lane across 32 lanes).
#define TNX_FWHT256(v_, off_, lane_)                                                        \
  do {                                                                                      \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int bit_ = 1; bit_ < 256; bit_ <<= 1) {                                            \
      if (bit_ < 8) {                                                                       \
        _Pragma("clang loop unroll(full)")                                                  \
        for (int r_ = 0; r_ < 8; ++r_) {                                                    \
          if ((r_ & bit_) == 0) {                                                           \
            const float p_ = (v_)[(off_) + r_];                                             \
            const float q2_ = (v_)[(off_) + r_ + bit_];                                     \
            (v_)[(off_) + r_] = p_ + q2_;                                                   \
            (v_)[(off_) + r_ + bit_] = p_ - q2_;                                            \
          }                                                                                 \
        }                                                                                   \
      } else {                                                                              \
        const ushort lb_ = ushort(bit_ / 8);                                                \
        _Pragma("clang loop unroll(full)")                                                  \
        for (int r_ = 0; r_ < 8; ++r_) {                                                    \
          const float o_ = simd_shuffle_xor((v_)[(off_) + r_], lb_);                        \
          (v_)[(off_) + r_] = ((lane_) & lb_) != 0 ? o_ - (v_)[(off_) + r_] : (v_)[(off_) + r_] + o_; \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)

#define TNX_SPLITMIX_SIGN(k_idx_, out_sgn_)              \
  do {                                                   \
    ulong z_ = ulong(k_idx_) + 0x9E3779B97F4A7C15ul;     \
    z_ = (z_ ^ (z_ >> 30)) * 0xBF58476D1CE4E5B9ul;       \
    z_ = (z_ ^ (z_ >> 27)) * 0x94D049BB133111EBul;       \
    z_ = z_ ^ (z_ >> 31);                                \
    (out_sgn_) = (z_ & 1ul) == 0ul ? 1.0f : -1.0f;       \
  } while (0)

constexpr float FLOOR_S = 1e-20f; // the f32 0x1E3CE508

#endif // NARROW_OP == 2 || NARROW_OP == 3

#if NARROW_OP == 1

#ifndef BN
#define BN 64
#endif

using namespace mpp::tensor_ops;
static_assert(NSG == 1 || NSG == 2 || NSG == 4, "NSG");
static_assert(BN == 32 || BN == 64, "BN");
constexpr int CAP = (16 * BN) / 32;
constexpr int TILE_ELEMS = 16 * BN;

const int N = wq_shape[0];
#if defined(NARROW_MULTI3) && NARROW_MULTI3 != 0
const int M = xq0_shape[0];
const int K = xq0_shape[1];
#else
const int M = xq_shape[0];
const int K = xq_shape[1];
#endif
const int TM = (M + 15) / 16;
const int tg_id = int(threadgroup_position_in_grid.x);
const int tm = tg_id % TM;
const int tn = tg_id / TM;
const int m0 = tm * 16;
const int n0 = tn * BN;
if (m0 >= M || n0 >= N) return;
#if defined(NARROW_MULTI3) && NARROW_MULTI3 != 0
const device int8_t* xq = (n0 < SPLIT0) ? xq0 : (n0 < SPLIT1 ? xq1 : xq2);
const device float* xs = (n0 < SPLIT0) ? xs0 : (n0 < SPLIT1 ? xs1 : xs2);
#endif

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);

const int xr0 = m0 + int(fm);
const int xr1 = xr0 + 8;
const bool live0 = xr0 < M;
const bool live1 = xr1 < M;
const device int8_t* pa = xq + size_t(live0 ? xr0 : 0) * size_t(K) + fn;
const device int8_t* pb = xq + size_t(live1 ? xr1 : 0) * size_t(K) + fn;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, BN>;
using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

#if IS_BLOCK

const int nb = K / 256;
const int per = (nb + NSG - 1) / NSG;
const int g0 = int(sg) * per;
const int g1 = min(nb, g0 + per);

float acc[CAP];
#pragma clang loop unroll(full)
for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;

for (int g = g0; g < g1; ++g) {
  for (int st = 0; st < 8; ++st) {
    const int k = g * 256 + st * 32;
    const uint a_lo0 = live0 ? *(const device uint*)(pa + k) : 0u;
    const uint a_hi0 = live0 ? *(const device uint*)(pa + k + 16) : 0u;
    const uint a_lo1 = live1 ? *(const device uint*)(pb + k) : 0u;
    const uint a_hi1 = live1 ? *(const device uint*)(pb + k + 16) : 0u;
    const char4 c_lo0 = as_type<char4>(a_lo0);
    const char4 c_hi0 = as_type<char4>(a_hi0);
    const char4 c_lo1 = as_type<char4>(a_lo1);
    const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      ct_a[c] = c_lo0[c];
      ct_a[4 + c] = c_lo1[c];
      ct_a[8 + c] = c_hi0[c];
      ct_a[12 + c] = c_hi1[c];
    }
    b_tensor tB((device int8_t*)wq + size_t(n0) * size_t(K) + k, b_extents(), array<int, 2>{1, K});
    mm.run(ct_a, tB, ct_c);
  }
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
#if defined(XS_BLK_MAJOR) && XS_BLK_MAJOR != 0
      const float xsv = (m0 + row_ < M) ? float(xs[size_t(g) * size_t(M) + size_t(m0 + row_)]) : 0.0f;
#else
      const float xsv = (m0 + row_ < M) ? float(xs[size_t(m0 + row_) * size_t(nb) + size_t(g)]) : 0.0f;
#endif
#if defined(WS_BLK_MAJOR) && WS_BLK_MAJOR != 0
      const float wsv = float(ws[size_t(g) * size_t(N) + size_t(n0 + col_)]);
#else
      const float wsv = float(ws[size_t(n0 + col_) * size_t(nb) + size_t(g)]);
#endif
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
      ct_c[idx_] = 0;
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
#if defined(XS_BLK_MAJOR) && XS_BLK_MAJOR != 0
      const float xsv = (m0 + row_ < M) ? float(xs[size_t(g) * size_t(M) + size_t(m0 + row_)]) : 0.0f;
#else
      const float xsv = (m0 + row_ < M) ? float(xs[size_t(m0 + row_) * size_t(nb) + size_t(g)]) : 0.0f;
#endif
#if defined(WS_BLK_MAJOR) && WS_BLK_MAJOR != 0
      const float wsv = float(ws[size_t(g) * size_t(N) + size_t(n0 + col_)]);
#else
      const float wsv = float(ws[size_t(n0 + col_) * size_t(nb) + size_t(g)]);
#endif
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
      ct_c[idx_] = 0;
    }
  }
}

#if NSG > 1
threadgroup float red[(NSG - 1) * TILE_ELEMS] __attribute__((aligned(16)));
if (sg > 0) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    red[size_t(sg - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane] = acc[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    acc[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane];
  }
}
#endif

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_]);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_]);
    }
  }
}

#else // !IS_BLOCK (RF)

const int nsteps = K / 32;
const int per = nsteps / NSG;
const int s0 = int(sg) * per;
const int s1 = s0 + per;

for (int st = s0; st < s1; ++st) {
  const int k = st * 32;
  const uint a_lo0 = live0 ? *(const device uint*)(pa + k) : 0u;
  const uint a_hi0 = live0 ? *(const device uint*)(pa + k + 16) : 0u;
  const uint a_lo1 = live1 ? *(const device uint*)(pb + k) : 0u;
  const uint a_hi1 = live1 ? *(const device uint*)(pb + k + 16) : 0u;
  const char4 c_lo0 = as_type<char4>(a_lo0);
  const char4 c_hi0 = as_type<char4>(a_hi0);
  const char4 c_lo1 = as_type<char4>(a_lo1);
  const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
  for (short c = 0; c < 4; ++c) {
    ct_a[c] = c_lo0[c];
    ct_a[4 + c] = c_lo1[c];
    ct_a[8 + c] = c_hi0[c];
    ct_a[12 + c] = c_hi1[c];
  }
  b_tensor tB((device int8_t*)wq + size_t(n0) * size_t(K) + k, b_extents(), array<int, 2>{1, K});
  mm.run(ct_a, tB, ct_c);
}

#if NSG > 1
threadgroup int32_t red[(NSG - 1) * TILE_ELEMS] __attribute__((aligned(16)));
if (sg > 0) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    red[size_t(sg - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane] = ct_c[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane];
  }
}
#endif

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      const float val = (float(ct_c[idx_]) * float(xs[m0 + row_])) * float(ws[n0 + col_]);
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(val);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      const float val = (float(ct_c[idx_]) * float(xs[m0 + row_])) * float(ws[n0 + col_]);
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(val);
    }
  }
}

#endif // IS_BLOCK

#elif NARROW_OP == 2

#if IS_BLOCK

const int M = x_shape[0];
const int K = x_shape[1];
const int nb = K / 256;
const int g = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);
if (g >= nb || m >= M) return;

const uint lane = thread_index_in_simdgroup;
const int k0 = g * 256 + int(lane) * 8;
const size_t base = size_t(m) * size_t(K) + size_t(k0);

float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) {
  float sgn;
  TNX_SPLITMIX_SIGN(k0 + r, sgn);
  v[r] = float(x[base + size_t(r)]) * sgn;
}
TNX_FWHT256(v, 0, lane);

float t = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
const float a = simd_max(t);
const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
const float inv = precise::divide(1.0f, sv);

char4 q0, q1;
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
  q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
}
*(device uint2*)(xq + base) = uint2(as_type<uint>(q0), as_type<uint>(q1));
if (lane == 0) xs[size_t(m) * size_t(nb) + size_t(g)] = sv;

#else // !IS_BLOCK (RF, template int K)

constexpr int NSG_Q = 8;
constexpr int NSEG = K / 256;
constexpr int SPG = (NSEG + NSG_Q - 1) / NSG_Q;
static_assert(K % 256 == 0, "K % 256");

const int M = x_shape[0];
const int m = int(threadgroup_position_in_grid.x);
if (m >= M) return;

const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t row = size_t(m) * size_t(K);

float v[SPG * 8];
#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG_Q;
  const bool live = seg < NSEG;
  const int k0 = seg * 256 + int(lane) * 8;
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; ++r) {
    float sgn;
    TNX_SPLITMIX_SIGN(k0 + r, sgn);
    const float xv = live ? float(x[row + size_t(k0 + r)]) : 0.0f;
    v[j * 8 + r] = live ? xv * sgn : 0.0f;
  }
  TNX_FWHT256(v, j * 8, lane);
}

threadgroup float red[NSG_Q];
float t = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < SPG * 8; ++i) t = max(t, abs(v[i]));
t = simd_max(t);
if (lane == 0) red[sgi] = t;
threadgroup_barrier(mem_flags::mem_threadgroup);

float a_row = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG_Q; ++i) a_row = max(a_row, red[i]);
const float s_row = max(precise::divide(a_row, 127.0f), FLOOR_S);
const float inv_row = precise::divide(1.0f, s_row);

#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG_Q;
  if (seg >= NSEG) continue;
  const int k0 = seg * 256 + int(lane) * 8;
  char4 q0, q1;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    q0[r] = char(clamp(rint(v[j * 8 + r] * inv_row), -127.0f, 127.0f));
    q1[r] = char(clamp(rint(v[j * 8 + 4 + r] * inv_row), -127.0f, 127.0f));
  }
  *(device uint2*)(xq + row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
}
if (sgi == 0 && lane == 0) xs[m] = s_row;

#endif // IS_BLOCK

#elif NARROW_OP == 3

using namespace mpp::tensor_ops;
static_assert(NSG == 1 || NSG == 2 || NSG == 4, "NSG");
static_assert(MAX_M == 8 || MAX_M == 16, "MAX_M");

const int M = x_shape[0];
const int K = x_shape[1];
const int N = wq_shape[0];
const int n0 = int(threadgroup_position_in_grid.x) * 64;
if (M <= 0 || n0 >= N) return;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);

// Stage quantized 256-blocks per simdgroup (stride 272 B = 16 B aligned, zero TG bank conflicts);
// reuse the same TG SRAM buffer for the final cross-SG float reduction.
constexpr int SG_STRIDE = 272;
constexpr int TG_XQ_BYTES = NSG * MAX_M * SG_STRIDE;
constexpr int TG_XS_BYTES = NSG * MAX_M * 4;
constexpr int TG_P1_INTS = (TG_XQ_BYTES + TG_XS_BYTES) / 4;
constexpr int TG_P2_INTS = (NSG > 1) ? ((NSG - 1) * 1024) : 0;
constexpr int TG_INTS = (TG_P1_INTS > TG_P2_INTS) ? TG_P1_INTS : TG_P2_INTS;
threadgroup int32_t tg_sram[TG_INTS] __attribute__((aligned(16)));

threadgroup int8_t* sg_xq_base = (threadgroup int8_t*)tg_sram + size_t(sg) * size_t(MAX_M) * size_t(SG_STRIDE);
threadgroup float* sg_xs_base = (threadgroup float*)((threadgroup int8_t*)tg_sram + TG_XQ_BYTES) + size_t(sg) * size_t(MAX_M);

const int xr0 = int(fm);
const int xr1 = xr0 + 8;
const bool live0 = xr0 < M;
const bool live1 = xr1 < M;
const threadgroup int8_t* pa = sg_xq_base + size_t(live0 ? xr0 : 0) * size_t(SG_STRIDE) + fn;
const threadgroup int8_t* pb = sg_xq_base + size_t(live1 ? xr1 : 0) * size_t(SG_STRIDE) + fn;

constexpr auto mm_desc = matmul2d_descriptor(
    16, 64, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, 64>;
using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

bool over = false;
const ulong hm = tnx_held_mask<32>(ct_c, over);
const bool all_held = (hm == TNX_FULL_MASK(32));

#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, 32, idx_) ct_c[idx_] = 0;

const int nb = K / 256;
const int per = (nb + NSG - 1) / NSG;
const int g0 = int(sg) * per;
const int g1 = min(nb, g0 + per);

float acc[32];
#pragma clang loop unroll(full)
for (short idx_ = 0; idx_ < 32; ++idx_) acc[idx_] = 0.0f;

for (int g = g0; g < g1; ++g) {
  const int k0 = g * 256 + int(lane) * 8;
  for (int m = 0; m < M; ++m) {
    const size_t base = size_t(m) * size_t(K) + size_t(k0);
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
      float sgn;
      TNX_SPLITMIX_SIGN(k0 + r, sgn);
      v[r] = float(x[base + size_t(r)]) * sgn;
    }
    TNX_FWHT256(v, 0, lane);

    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
    const float a = simd_max(t);
    const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
    const float inv = precise::divide(1.0f, sv);
    if (lane == 0) sg_xs_base[m] = sv;

    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
      q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
    }
    *(threadgroup uint2*)(sg_xq_base + size_t(m) * size_t(SG_STRIDE) + size_t(lane) * 8) =
        uint2(as_type<uint>(q0), as_type<uint>(q1));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
  for (int st = 0; st < 8; ++st) {
    const int k_loc = st * 32;
    const int k = g * 256 + k_loc;
    const uint a_lo0 = live0 ? *(const threadgroup uint*)(pa + k_loc) : 0u;
    const uint a_hi0 = live0 ? *(const threadgroup uint*)(pa + k_loc + 16) : 0u;
    const uint a_lo1 = live1 ? *(const threadgroup uint*)(pb + k_loc) : 0u;
    const uint a_hi1 = live1 ? *(const threadgroup uint*)(pb + k_loc + 16) : 0u;
    const char4 c_lo0 = as_type<char4>(a_lo0);
    const char4 c_hi0 = as_type<char4>(a_hi0);
    const char4 c_lo1 = as_type<char4>(a_lo1);
    const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      ct_a[c] = c_lo0[c];
      ct_a[4 + c] = c_lo1[c];
      ct_a[8 + c] = c_hi0[c];
      ct_a[12 + c] = c_hi1[c];
    }
    b_tensor tB((device int8_t*)wq + size_t(n0) * size_t(K) + k, b_extents(), array<int, 2>{1, K});
    mm.run(ct_a, tB, ct_c);
  }

  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(32, ct_c, idx_, row_, col_) {
      const float xsv = (row_ < M) ? sg_xs_base[row_] : 0.0f;
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv, acc[idx_]);
      ct_c[idx_] = 0;
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, 32, ct_c, idx_, row_, col_) {
      const float xsv = (row_ < M) ? sg_xs_base[row_] : 0.0f;
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv, acc[idx_]);
      ct_c[idx_] = 0;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

#if NSG > 1
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float* red = (threadgroup float*)tg_sram;
if (sg > 0) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, 32, idx_) {
    red[size_t(sg - 1) * 1024 + size_t(idx_) * 32 + lane] = acc[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, 32, idx_) {
    acc[idx_] += red[size_t(s - 1) * 1024 + size_t(idx_) * 32 + lane];
  }
}
#endif

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (row_ < M && n0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(32, ct_c, idx_, row_, col_) {
    if (row_ < M && n0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_] * float(ws[n0 + col_]));
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, 32, ct_c, idx_, row_, col_) {
    if (row_ < M && n0 + col_ < N) {
      y[size_t(row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_] * float(ws[n0 + col_]));
    }
  }
}

#endif // NARROW_OP

#if NARROW_OP == 2 || NARROW_OP == 3
#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#endif
