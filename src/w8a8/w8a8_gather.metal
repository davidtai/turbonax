// Concurrent W8A8 MoE gather-GEMM kernels (sorted-row dispatch):
//   WG_OP == 0: w8a8_tile_scan         -- scans sorted expert_ids[pairs] -> TILES[max_tiles, 4], TCOUNT[1]
//   WG_OP == 1: w8a8_gate_up_swiglu_b64f -- RF gather Gate+Up GEMM + interleaved (soft-capped) SwiGLU + splitmix64 signs + FWHT-64 -> I8-H64-B64F
//   WG_OP == 2: w8a8_down_b64f         -- sorted B64F Down GEMM (`XS [pairs, K/64]`, `WS [E, N]`) -> T[pairs, N]
//   WG_OP == 3: w8a8_down_rf           -- sorted RF Down GEMM (`XS [pairs]`, `WS [E, N]`) -> T[pairs, N]
//
// Requires src/mpp.metal as header (`mpp::tensor_ops`, `tnx_held_mask`, `TNX_FOR_HELD*`, `TNX_NAN`).

#ifndef WG_OP
#define WG_OP 1
#endif

#if WG_OP == 0

// idx: [M] uint32 (sorted ascending in [0, E); out-of-range sentinel E ignored).
// Output: tiles [max_tiles, 4] uint32 (`row_start, expert, tile_rows, 0`), tile_count [1] uint32.
const int M = idx_shape[0];
const uint32_t max_tiles = (M > 0) ? min(uint32_t(M), uint32_t(WG_E + M / WG_BM)) : 0u;
const uint lid = thread_position_in_threadgroup.x;
const uint tg_size = threads_per_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

threadgroup uint32_t run_start[WG_E];
threadgroup uint32_t run_end[WG_E];
threadgroup uint32_t simd_tot[8];

for (int e = int(lid); e < WG_E; e += int(tg_size)) {
  run_start[e] = 0u;
  run_end[e] = 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int g0 = 4 * int(lid); g0 < M; g0 += 4 * int(tg_size)) {
  const int cnt = min(4, M - g0);
  uint32_t v[6];
  v[0] = (g0 > 0) ? idx[g0 - 1] : 0xffffffffu;
  for (int j = 0; j < 4; ++j) {
    v[j + 1] = (j < cnt) ? idx[g0 + j] : 0xffffffffu;
  }
  v[5] = (g0 + 4 < M) ? idx[g0 + 4] : 0xffffffffu;
  for (int j = 0; j < cnt; ++j) {
    const uint32_t e = v[j + 1];
    if (e < uint32_t(WG_E)) {
      if (v[j] != e) run_start[e] = uint32_t(g0 + j);
      if (v[j + 2] != e) run_end[e] = uint32_t(g0 + j + 1);
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint n_simd = (tg_size + 31u) / 32u;
uint32_t running = 0u;
for (int base = 0; base < WG_E; base += int(tg_size)) {
  const int e = base + int(lid);
  uint32_t start = 0u;
  uint32_t cnt = 0u;
  if (e < WG_E) {
    start = run_start[e];
    const uint32_t end = run_end[e];
    cnt = (end > start) ? (end - start) : 0u;
  }
  const uint32_t nt = (cnt + uint32_t(WG_BM) - 1u) / uint32_t(WG_BM);
  const uint32_t local = simd_prefix_exclusive_sum(nt);
  const uint32_t stot = simd_sum(nt);
  if (lane == 0u) simd_tot[sg] = stot;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t prefix = 0u;
  uint32_t total = 0u;
  for (uint s = 0; s < n_simd; ++s) {
    const uint32_t v = simd_tot[s];
    if (s < sg) prefix += v;
    total += v;
  }
  const uint32_t off = running + prefix + local;
  for (uint32_t j = 0; j < nt && off + j < max_tiles; ++j) {
    const uint32_t r = start + j * uint32_t(WG_BM);
    *((device uint4*)tiles + off + j) = uint4(r, uint32_t(e), min(uint32_t(WG_BM), start + cnt - r), 0u);
  }
  running += total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (lid == 0u) tile_count[0] = min(running, max_tiles);

#elif WG_OP == 1

using namespace mpp::tensor_ops;
#ifndef WG_BM
#define WG_BM 16
#endif
static_assert(WG_BM == 16 || WG_BM == 32 || WG_BM == 64, "WG_BM");

constexpr int BN = 128;
constexpr int NSG = 4;
constexpr int NT = 32 * NSG;
constexpr int STR_GU = BN + 8;

#define WG_SWZ_COL(_col) (((_col) & ~15) | (((_col) + (((_col) >> 3) & 14)) & 15))

#define WG_SIGN_OF(_k_val, _sgn_out)                                                                              \
  do {                                                                                                            \
    ulong _gz = ulong(_k_val) + 0x9E3779B97F4A7C15ul;                                                             \
    _gz = (_gz ^ (_gz >> 30)) * 0xBF58476D1CE4E5B9ul;                                                             \
    _gz = (_gz ^ (_gz >> 27)) * 0x94D049BB133111EBul;                                                             \
    _gz = _gz ^ (_gz >> 31);                                                                                      \
    (_sgn_out) = (_gz & 1ul) == 0ul ? 1.0f : -1.0f;                                                               \
  } while (0)

// Epilogue: bank-swizzled [ER, STR_GU] bf16 Gate+Up tile -> interleaved soft-capped SwiGLU -> splitmix64 signs -> FWHT-64 -> I8-H64-B64F.
#define WG_GU_EPILOGUE_B64F(_row_off, _n0, _lr_expr, _c0_expr, _t_expr, _hs_arr)                                 \
  do {                                                                                                            \
    const int _lr = (_lr_expr);                                                                                   \
    const int _c0 = (_c0_expr);                                                                                   \
    const int _row = (_row_off) + _lr;                                                                            \
    const int _cb = ((_n0) >> 1) + (_c0 >> 1);                                                                    \
    float _v[8];                                                                                                  \
    _Pragma("clang loop unroll(full)")                                                                            \
    for (short _p = 0; _p < 8; ++_p) {                                                                            \
      const int _sc = WG_SWZ_COL(_c0 + 2 * int(_p));                                                              \
      const float2 _gu = float2(*(const threadgroup vec<bfloat, 2>*)(_ot + _lr * STR_GU + _sc));                  \
      const float _gt = _gu.x, _up = _gu.y;                                                                       \
      const float _gtc = (_a0 > 0.0f) ? (metal::precise::tanh(_gt * _a0) * _a1) : _gt;                            \
      const float _upc = (_a2 > 0.0f) ? (metal::precise::tanh(_up * _a2) * _a3) : _up;                            \
      _v[_p] = ((_gtc * _upc) / (1.0f + metal::precise::exp(-_gt))) * (_hs_arr)[_p];                              \
    }                                                                                                             \
    _Pragma("clang loop unroll(full)")                                                                            \
    for (int _bit = 1; _bit < 8; _bit <<= 1)                                                                      \
      for (int _r = 0; _r < 8; ++_r)                                                                              \
        if ((_r & _bit) == 0) {                                                                                   \
          const float _p0 = _v[_r], _q0 = _v[_r + _bit];                                                          \
          _v[_r] = _p0 + _q0;                                                                                     \
          _v[_r + _bit] = _p0 - _q0;                                                                              \
        }                                                                                                         \
    _Pragma("clang loop unroll(full)")                                                                            \
    for (ushort _lb = 1; _lb < 8; _lb <<= 1)                                                                      \
      for (int _r = 0; _r < 8; ++_r) {                                                                            \
        const float _o = simd_shuffle_xor(_v[_r], _lb);                                                           \
        _v[_r] = ((lane & _lb) != 0u) ? (_o - _v[_r]) : (_v[_r] + _o);                                            \
      }                                                                                                           \
    float _tmax = 0.0f;                                                                                           \
    for (int _r = 0; _r < 8; ++_r) {                                                                              \
      _v[_r] *= 0.125f;                                                                                           \
      _tmax = max(_tmax, abs(_v[_r]));                                                                            \
    }                                                                                                             \
    for (ushort _off = 1; _off < 8; _off <<= 1) _tmax = max(_tmax, simd_shuffle_xor(_tmax, _off));                \
    const float _sv = any_over ? TNX_NAN : max(metal::precise::divide(_tmax, 127.0f), 1.0e-20f);                 \
    const float _inv = any_over ? 0.0f : metal::precise::divide(1.0f, _sv);                                       \
    if (_row < tile_rows) {                                                                                       \
      const float4 _q0f = clamp(rint(float4(_v[0], _v[1], _v[2], _v[3]) * _inv), -127.0f, 127.0f);                \
      const float4 _q1f = clamp(rint(float4(_v[4], _v[5], _v[6], _v[7]) * _inv), -127.0f, 127.0f);                \
      *(device uint2*)(YQ + size_t(row_start + _row) * size_t(N / 2) + size_t(_cb)) =                             \
          uint2(as_type<uint>(char4(int4(_q0f))), as_type<uint>(char4(int4(_q1f))));                             \
      if (((_t_expr) & 7) == 0) {                                                                                 \
        YS[size_t(row_start + _row) * size_t(N / 128) + size_t((_n0) / 128)] = _sv;                               \
      }                                                                                                           \
    }                                                                                                             \
  } while (0)

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const uint tile = threadgroup_position_in_grid.y;
const uint n_idx = threadgroup_position_in_grid.x;
if (tile >= TCOUNT[0] || n_idx >= uint(N / BN)) return;

const uint4 td = uint4(TILES[tile * 4 + 0], TILES[tile * 4 + 1], TILES[tile * 4 + 2], TILES[tile * 4 + 3]);
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(n_idx) * BN;

#if WG_BM == 16

// Split2x64: SG0/SG1 split K on cols 0..63, SG2/SG3 split K on cols 64..127 (execution_simdgroup, 0 K-loop barriers).
constexpr int CAP = (16 * 64) / 32; // 32
constexpr int TILE_ELEMS = 16 * 64;
constexpr int C_RED = 2 * TILE_ELEMS * 4;
constexpr int C_OT = 16 * STR_GU * int(sizeof(bfloat));
constexpr int SMEM_BYTES = (C_RED > C_OT ? C_RED : C_OT) + (16 + BN) * 4;
threadgroup uchar smem[SMEM_BYTES] __attribute__((aligned(16)));
threadgroup uint tg_over[NSG];

threadgroup float* xs_t = (threadgroup float*)(smem + (C_RED > C_OT ? C_RED : C_OT));
threadgroup float* ws_t = xs_t + 16;
if (tid < 16u) {
  const int xr = min(int(tid), tile_rows - 1);
  xs_t[tid] = XS[RMAP[row_start + xr]];
}
const float esc = AUX[4u + ex];
ws_t[tid] = WS[size_t(ex) * size_t(N) + size_t(n0) + tid] * esc;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const int r0 = int(fm);
const int r1 = r0 + 8;
const bool l0 = r0 < tile_rows;
const bool l1 = r1 < tile_rows;
const device int8_t* pa = XQ + size_t(l0 ? RMAP[row_start + r0] : 0u) * size_t(K) + fn;
const device int8_t* pb = XQ + size_t(l1 ? RMAP[row_start + r1] : 0u) * size_t(K) + fn;

constexpr auto mm_desc = matmul2d_descriptor(
    16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, 64>;
using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
const uint sg_over = simd_any(over) ? 1u : 0u;
if (lane == 0u) tg_over[sg] = sg_over;
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

const uint col_half = sg >> 1;
const uint k_half = sg & 1u;
const int nsteps = K / 32;
const int s0 = (nsteps * int(k_half)) / 2;
const int s1 = (nsteps * int(k_half + 1u)) / 2;
const device int8_t* w_base = W + (size_t(ex) * size_t(N) + size_t(n0) + size_t(col_half) * 64u) * size_t(K);

for (int st = s0; st < s1; ++st) {
  const int k = st * 32;
  const char4 c_lo0 = as_type<char4>(l0 ? *(const device uint*)(pa + k) : 0u);
  const char4 c_hi0 = as_type<char4>(l0 ? *(const device uint*)(pa + k + 16) : 0u);
  const char4 c_lo1 = as_type<char4>(l1 ? *(const device uint*)(pb + k) : 0u);
  const char4 c_hi1 = as_type<char4>(l1 ? *(const device uint*)(pb + k + 16) : 0u);
#pragma clang loop unroll(full)
  for (short c = 0; c < 4; ++c) {
    ct_a[c] = c_lo0[c];
    ct_a[4 + c] = c_lo1[c];
    ct_a[8 + c] = c_hi0[c];
    ct_a[12 + c] = c_hi1[c];
  }
  b_tensor tB((device int8_t*)w_base + k, b_extents(), array<int, 2>{1, K});
  mm.run(ct_a, tB, ct_c);
}

threadgroup int32_t* red = (threadgroup int32_t*)smem;
if (k_half == 1u) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(col_half) * TILE_ELEMS + size_t(idx_) * 32 + lane] = ct_c[idx_];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (k_half == 0u) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] += red[size_t(col_half) * TILE_ELEMS + size_t(idx_) * 32 + lane];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup bfloat* _ot = (threadgroup bfloat*)smem;
if (k_half == 0u) {
  const int coff = int(col_half) * 64;
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, _i, _ri, _ci) {
    const int _xr = min(_ri, tile_rows - 1);
    const int _col = coff + _ci;
    _ot[_ri * STR_GU + WG_SWZ_COL(_col)] = bfloat(float(ct_c[_i]) * xs_t[_xr] * ws_t[_col]);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

bool any_over = false;
for (int s = 0; s < NSG; ++s) any_over = any_over || (tg_over[s] != 0u);

const float _a0 = AUX[0], _a1 = AUX[1], _a2 = AUX[2], _a3 = AUX[3];
constexpr int _TP_ROW = BN / 16; // 8
const int _t = int(tid);
const int _cb0 = (n0 >> 1) + 8 * (_t % _TP_ROW);
float _hs[8];
#pragma clang loop unroll(full)
for (short _p = 0; _p < 8; ++_p) WG_SIGN_OF(_cb0 + int(_p), _hs[_p]);
WG_GU_EPILOGUE_B64F(0, n0, _t / _TP_ROW, 16 * (_t % _TP_ROW), _t, _hs);

#else // WG_BM == 32 || WG_BM == 64 (cooperative execution_simdgroups<4>)

constexpr int AK = (K % 128 == 0) ? 128 : 64;
constexpr int ER = 32;
constexpr int CAP = (WG_BM * BN) / NT; // 32 or 64
constexpr int C_A = 2 * WG_BM * AK;
constexpr int C_OT = ER * STR_GU * int(sizeof(bfloat));
constexpr int BASE_OFF = (C_A > C_OT) ? C_A : C_OT;
threadgroup uchar smem[BASE_OFF + (WG_BM + BN) * 4] __attribute__((aligned(16)));
threadgroup uint tg_over[NSG];

threadgroup float* xs_t = (threadgroup float*)(smem + BASE_OFF);
threadgroup float* ws_t = xs_t + WG_BM;
for (uint i = tid; i < uint(WG_BM); i += NT) {
  const int xr = min(int(i), tile_rows - 1);
  xs_t[i] = XS[RMAP[row_start + xr]];
}
const float esc = AUX[4u + ex];
ws_t[tid] = WS[size_t(ex) * size_t(N) + size_t(n0) + tid] * esc;

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
    (device int8_t*)W + (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr int NSL = K / AK;
constexpr int BPT = (WG_BM * AK) / NT;
constexpr int NV4 = BPT / 16;
constexpr int TPR = AK / BPT;
threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
const int ar = min(int(tid) / TPR, tile_rows - 1);
const size_t a_row = size_t(RMAP[row_start + ar]);
const device uint4* asrc = (const device uint4*)(XQ + a_row * size_t(K) + size_t((int(tid) % TPR) * BPT));
threadgroup uint4* adst = (threadgroup uint4*)(abuf + size_t(int(tid) / TPR) * AK + size_t((int(tid) % TPR) * BPT));

uint4 r_vec[NV4];
#pragma clang loop unroll(full)
for (int v = 0; v < NV4; ++v) r_vec[v] = asrc[v];
#pragma clang loop unroll(full)
for (int v = 0; v < NV4; ++v) adst[v] = r_vec[v];

using a_tensor = tensor<threadgroup int8_t, extents<int, AK, WG_BM>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    WG_BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT = op.template get_destination_cooperative_tensor<
    a_tensor, decltype(tW.template slice<AK, BN>(0, 0)), int>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(cT, over);
const uint sg_over = simd_any(over) ? 1u : 0u;
if (lane == 0u) tg_over[sg] = sg_over;
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, idx_) cT[idx_] = 0;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int sl = 0; sl < NSL; ++sl) {
  const bool more = sl + 1 < NSL;
  if (more) {
    const int next_v = ((sl + 1) * AK) / 16;
#pragma clang loop unroll(full)
    for (int v = 0; v < NV4; ++v) r_vec[v] = asrc[next_v + v];
  }
  a_tensor sA(abuf + (sl & 1) * (WG_BM * AK), extents<int, AK, WG_BM>(), array<int, 2>({1, AK}));
  auto sW = tW.template slice<AK, BN>(sl * AK, 0);
  op.run(sA, sW, cT);
  if (more) {
    threadgroup uint4* nd = (threadgroup uint4*)((threadgroup int8_t*)adst + ((sl + 1) & 1) * (WG_BM * AK));
#pragma clang loop unroll(full)
    for (int v = 0; v < NV4; ++v) nd[v] = r_vec[v];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup bfloat* _ot = (threadgroup bfloat*)smem;
bool any_over = false;
for (int s = 0; s < NSG; ++s) any_over = any_over || (tg_over[s] != 0u);
const float _a0 = AUX[0], _a1 = AUX[1], _a2 = AUX[2], _a3 = AUX[3];
constexpr int _TP_ROW = BN / 16; // 8
constexpr int _EPI_T = ER * _TP_ROW;
static_assert(NT % _TP_ROW == 0, "NT % _TP_ROW");
const int _cb0 = (n0 >> 1) + 8 * (int(tid) % _TP_ROW);
float _hs[8];
#pragma clang loop unroll(full)
for (short _p = 0; _p < 8; ++_p) WG_SIGN_OF(_cb0 + int(_p), _hs[_p]);

for (int _h = 0; _h < WG_BM / ER; ++_h) {
  if (ER * _h >= tile_rows) break;
  if (_h > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, _i, _ri, _ci) {
    const int _r = _ri - ER * _h;
    const int _xr = min(_ri, tile_rows - 1);
    if (_r >= 0 && _r < ER) _ot[_r * STR_GU + WG_SWZ_COL(_ci)] = bfloat(float(cT[_i]) * xs_t[_xr] * ws_t[_ci]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int _t = int(tid); _t < _EPI_T; _t += NT) {
    WG_GU_EPILOGUE_B64F(ER * _h, n0, _t / _TP_ROW, 16 * (_t % _TP_ROW), _t, _hs);
  }
}

#endif // WG_BM

#undef WG_GU_EPILOGUE_B64F
#undef WG_SIGN_OF
#undef WG_SWZ_COL

#elif WG_OP == 2 || WG_OP == 3

// Sorted Down projection: WG_OP == 2 -> B64F activation scales (`XS [pairs, K/64]`), WG_OP == 3 -> RF (`XS [pairs]`).
using namespace mpp::tensor_ops;
#ifndef WG_BM
#define WG_BM 16
#endif
static_assert(WG_BM == 16 || WG_BM == 32 || WG_BM == 64, "WG_BM");

constexpr int BN = 64;
constexpr int NSG = 4;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
const uint n_idx = threadgroup_position_in_grid.x;
if (tile >= TCOUNT[0] || n_idx >= uint(N / BN)) return;

const uint4 td = uint4(TILES[tile * 4 + 0], TILES[tile * 4 + 1], TILES[tile * 4 + 2], TILES[tile * 4 + 3]);
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(n_idx) * BN;

#if WG_BM == 16

constexpr int CAP = (16 * BN) / 32; // 32
constexpr int TILE_ELEMS = 16 * BN;
#if WG_OP == 2
threadgroup float red[(NSG - 1) * TILE_ELEMS] __attribute__((aligned(16)));
#else
threadgroup int32_t red[(NSG - 1) * TILE_ELEMS] __attribute__((aligned(16)));
#endif

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const int r0 = int(fm);
const int r1 = r0 + 8;
const bool l0 = r0 < tile_rows;
const bool l1 = r1 < tile_rows;
const device int8_t* pa = XQ + size_t(row_start + (l0 ? r0 : 0)) * size_t(K) + fn;
const device int8_t* pb = XQ + size_t(row_start + (l1 ? r1 : 0)) * size_t(K) + fn;

using b_extents = extents<int, 32, BN>;
using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;

#if WG_OP == 2
constexpr int FG = 64;
constexpr int KG = K / FG;
constexpr auto mm_desc0 = matmul2d_descriptor(16, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto mm_desc1 = matmul2d_descriptor(16, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc0, metal::execution_simdgroup> mm0;
matmul2d<mm_desc1, metal::execution_simdgroup> mm1;
auto ct_a = mm0.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm0.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
float acc[CAP];
ushort ro[CAP], co[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) {
  acc[i] = 0.0f;
  ro[i] = 0;
  co[i] = 0;
}
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN(hm, CAP, ct_c, i, row_i, col_i) {
  ro[i] = ushort(row_i);
  co[i] = ushort(col_i);
}

const int per = (KG + NSG - 1) / NSG;
const int g0 = int(sg) * per;
const int g1 = min(KG, g0 + per);
const device int8_t* w_base = W + (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K);
const size_t xs_stride = size_t(XS_strides[0]);

for (int g = g0; g < g1; ++g) {
  {
    const int k = g * 64;
    const char4 c_lo0 = as_type<char4>(l0 ? *(const device uint*)(pa + k) : 0u);
    const char4 c_hi0 = as_type<char4>(l0 ? *(const device uint*)(pa + k + 16) : 0u);
    const char4 c_lo1 = as_type<char4>(l1 ? *(const device uint*)(pb + k) : 0u);
    const char4 c_hi1 = as_type<char4>(l1 ? *(const device uint*)(pb + k + 16) : 0u);
#pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      ct_a[c] = c_lo0[c];
      ct_a[4 + c] = c_lo1[c];
      ct_a[8 + c] = c_hi0[c];
      ct_a[12 + c] = c_hi1[c];
    }
    b_tensor tB((device int8_t*)w_base + k, b_extents(), array<int, 2>{1, K});
    mm0.run(ct_a, tB, ct_c);
  }
  {
    const int k = g * 64 + 32;
    const char4 c_lo0 = as_type<char4>(l0 ? *(const device uint*)(pa + k) : 0u);
    const char4 c_hi0 = as_type<char4>(l0 ? *(const device uint*)(pa + k + 16) : 0u);
    const char4 c_lo1 = as_type<char4>(l1 ? *(const device uint*)(pb + k) : 0u);
    const char4 c_hi1 = as_type<char4>(l1 ? *(const device uint*)(pb + k + 16) : 0u);
#pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      ct_a[c] = c_lo0[c];
      ct_a[4 + c] = c_lo1[c];
      ct_a[8 + c] = c_hi0[c];
      ct_a[12 + c] = c_hi1[c];
    }
    b_tensor tB((device int8_t*)w_base + k, b_extents(), array<int, 2>{1, K});
    mm1.run(ct_a, tB, ct_c);
  }
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) {
    const float xsv = (int(ro[i]) < tile_rows) ? XS[size_t(row_start + int(ro[i])) * xs_stride + size_t(g)] : 0.0f;
    acc[i] = metal::fma(float(ct_c[i]), xsv, acc[i]);
  }
}

if (sg > 0u) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) red[size_t(sg - 1u) * TILE_ELEMS + size_t(i) * 32u + lane] = acc[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0u) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) acc[i] += red[size_t(s - 1) * TILE_ELEMS + size_t(i) * 32u + lane];
}

if (over) {
  TNX_FOR_HELD(ct_c, i, row_i, col_i) {
    if (row_i < tile_rows) Y[size_t(row_start + row_i) * size_t(N) + size_t(n0 + col_i)] = T(TNX_NAN);
  }
} else {
  TNX_FOR_HELD_IN_V(hm, CAP, i) {
    if (int(ro[i]) < tile_rows) {
      const float wsv = WS[size_t(ex) * size_t(N) + size_t(n0 + int(co[i]))];
      Y[size_t(row_start + int(ro[i])) * size_t(N) + size_t(n0 + int(co[i]))] = T(acc[i] * wsv);
    }
  }
}

#else // WG_OP == 3 (RF Down, BM == 16)

constexpr int nsteps = K / 32;
constexpr auto mm_desc = matmul2d_descriptor(
    16, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> mm;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, i) ct_c[i] = 0;

const int per = (nsteps + NSG - 1) / NSG;
const int s0 = int(sg) * per;
const int s1 = min(nsteps, s0 + per);
const device int8_t* w_base = W + (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K);

for (int st = s0; st < s1; ++st) {
  const int k = st * 32;
  const char4 c_lo0 = as_type<char4>(l0 ? *(const device uint*)(pa + k) : 0u);
  const char4 c_hi0 = as_type<char4>(l0 ? *(const device uint*)(pa + k + 16) : 0u);
  const char4 c_lo1 = as_type<char4>(l1 ? *(const device uint*)(pb + k) : 0u);
  const char4 c_hi1 = as_type<char4>(l1 ? *(const device uint*)(pb + k + 16) : 0u);
#pragma clang loop unroll(full)
  for (short c = 0; c < 4; ++c) {
    ct_a[c] = c_lo0[c];
    ct_a[4 + c] = c_lo1[c];
    ct_a[8 + c] = c_hi0[c];
    ct_a[12 + c] = c_hi1[c];
  }
  b_tensor tB((device int8_t*)w_base + k, b_extents(), array<int, 2>{1, K});
  mm.run(ct_a, tB, ct_c);
}

if (sg > 0u) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) red[size_t(sg - 1u) * TILE_ELEMS + size_t(i) * 32u + lane] = ct_c[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0u) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) ct_c[i] += red[size_t(s - 1) * TILE_ELEMS + size_t(i) * 32u + lane];
}

if (over) {
  TNX_FOR_HELD(ct_c, i, row_i, col_i) {
    if (row_i < tile_rows) Y[size_t(row_start + row_i) * size_t(N) + size_t(n0 + col_i)] = T(TNX_NAN);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, i, row_i, col_i) {
    if (row_i < tile_rows) {
      const float xsv = XS[size_t(row_start + row_i)];
      const float wsv = WS[size_t(ex) * size_t(N) + size_t(n0 + col_i)];
      Y[size_t(row_start + row_i) * size_t(N) + size_t(n0 + col_i)] = T((float(ct_c[i]) * xsv) * wsv);
    }
  }
}

#endif // WG_OP

#else // WG_BM == 32 || WG_BM == 64 (cooperative execution_simdgroups<4>)

constexpr int CAP = (WG_BM * BN) / (NSG * 32); // 16 or 32
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
    (device int8_t*)XQ + size_t(row_start) * size_t(K),
    dextents<int32_t, 2>(K, tile_rows),
    array<int32_t, 2>({1, K}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
    (device int8_t*)W + (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K),
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

#if WG_OP == 2
constexpr int KG = K / 64;
constexpr auto mm_desc = matmul2d_descriptor(
    WG_BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
auto a0 = tA.template slice<64, WG_BM>(0, 0);
auto b0 = tB.template slice<64, BN>(0, 0);
auto ct_c = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
float acc[CAP];
ushort ro[CAP], co[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) {
  acc[i] = 0.0f;
  ro[i] = 0;
  co[i] = 0;
}
#pragma clang loop unroll(full)
TNX_FOR_HELD_IN(hm, CAP, ct_c, i, row_i, col_i) {
  ro[i] = ushort(row_i);
  co[i] = ushort(col_i);
}
const size_t xs_stride = size_t(XS_strides[0]);
for (int g = 0; g < KG; ++g) {
  auto sA = tA.template slice<64, WG_BM>(g * 64, 0);
  auto sB = tB.template slice<64, BN>(g * 64, 0);
  mm.run(sA, sB, ct_c);
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, i) {
    const float xsv = (int(ro[i]) < tile_rows) ? XS[size_t(row_start + int(ro[i])) * xs_stride + size_t(g)] : 0.0f;
    acc[i] = metal::fma(float(ct_c[i]), xsv, acc[i]);
  }
}
if (over) {
  TNX_FOR_HELD(ct_c, i, row_i, col_i) {
    if (row_i < tile_rows) Y[size_t(row_start + row_i) * size_t(N) + size_t(n0 + col_i)] = T(TNX_NAN);
  }
} else {
  TNX_FOR_HELD_IN_V(hm, CAP, i) {
    if (int(ro[i]) < tile_rows) {
      const float wsv = WS[size_t(ex) * size_t(N) + size_t(n0 + int(co[i]))];
      Y[size_t(row_start + int(ro[i])) * size_t(N) + size_t(n0 + int(co[i]))] = T(acc[i] * wsv);
    }
  }
}

#else // WG_OP == 3 (RF Down, WG_BM > 16)

constexpr auto mm_desc = matmul2d_descriptor(
    WG_BM, BN, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
auto ct_c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
mm.run(tA, tB, ct_c);

if (over) {
  TNX_FOR_HELD(ct_c, i, row_i, col_i) {
    if (row_i < tile_rows) Y[size_t(row_start + row_i) * size_t(N) + size_t(n0 + col_i)] = T(TNX_NAN);
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, i, row_i, col_i) {
    if (row_i < tile_rows) {
      const float xsv = XS[size_t(row_start + row_i)];
      const float wsv = WS[size_t(ex) * size_t(N) + size_t(n0 + col_i)];
      Y[size_t(row_start + row_i) * size_t(N) + size_t(n0 + col_i)] = T((float(ct_c[i]) * xsv) * wsv);
    }
  }
}

#endif // WG_OP

#endif // WG_BM

#endif // WG_OP
