// The reference HINT8 row quantizer (`I8-H256-RF`, docs/int8-formats.md): the functions a kernel that holds its rows
// calls to write int8 rows in this format. TurboNAX's `quantizeI8` (`w8a8_quant.metal`, format `I8-H256-RF`) and
// `quantizeActSmallM` (`hint8_nax_narrow.metal`, NARROW_OP 2) compute the same bits; the GPU test
// `gpu-nax: rq reference ...` binds them to these functions bit for bit, and a consumer's int8-row kernels include this
// text (`turbonax.w8a8.RQ_HEADER`) rather than a copy.
// A SIMD group takes a block of 256 of a row, each lane 8 contiguous values already times the format's +-1 vector
// (splitmix64, `msv_rq_sign`): `msv_rq_rotate` applies the block's Hadamard transform and the 1/16 scale and returns
// the block's amax; `msv_rq_scale` is a row's scale from its amax, `msv_rq_store` a lane's 8 codes under it. Both
// divisions are correctly rounded (`precise::divide`) under any math mode, as the format asks. `msv_rq_row_amax`
// reduces a row's block maxima across the threadgroup's SIMD groups.
inline float msv_rq_rotate(thread float (&v)[8], uint lane) {
  for (int h = 1; h < 8; h <<= 1)
    for (int p = 0; p < 8; p++) if ((p & h) == 0) { float a = v[p], b = v[p + h]; v[p] = a + b; v[p + h] = a - b; }
  for (uint m = 1; m < 32; m <<= 1) {
    const float sgn = (lane & m) ? -1.0f : 1.0f;
    for (int p = 0; p < 8; p++) v[p] = fma(sgn, v[p], simd_shuffle_xor(v[p], m));
  }
  float amax = 0.0f;
  for (int p = 0; p < 8; p++) { v[p] *= 0.0625f; amax = max(amax, abs(v[p])); }
  return simd_max(amax);
}
inline float msv_rq_scale(float amax) { return max(metal::precise::divide(amax, 127.0f), 1.0e-20f); }
inline void msv_rq_store(thread const float (&v)[8], float sc, device int8_t* q) {
  const float inv = metal::precise::divide(1.0f, sc);
  char4 lo, hi;
  for (int p = 0; p < 4; p++) {
    lo[p] = char(clamp(rint(v[p] * inv), -127.0f, 127.0f));
    hi[p] = char(clamp(rint(v[p + 4] * inv), -127.0f, 127.0f));
  }
  *(device char4*)(q) = lo;
  *(device char4*)(q + 4) = hi;
}
// A row's amax when each of the threadgroup's `nsg` SIMD groups holds one block of it (`am`, from `msv_rq_rotate`):
// `tg_max` [nsg] in threadgroup memory, one barrier. A caller that reuses `tg_max` puts a barrier before the next write.
inline float msv_rq_row_amax(float am, threadgroup float* tg_max, uint sg, uint lane, uint nsg) {
  if (lane == 0u) tg_max[sg] = am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = tg_max[0];
  for (uint g = 1u; g < nsg; g++) amax = max(amax, tg_max[g]);
  return amax;
}
inline float msv_rq_sign(uint k) {
  ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
  z = z ^ (z >> 31);
  return (z & 1ul) == 0ul ? 1.0f : -1.0f;
}
