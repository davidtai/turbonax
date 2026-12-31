# qsa_score_i8_core

`QsaScoreI8NaxCore` scores quantized QSA indexer queries against pooled history keys with the Apple Metal 4.0 NAX matrix units. It multiplies INT8 query rows by INT8 pooled-key rows in 16x32x128 tiles, ReLUs each per-head result, scales it by the query and pool scales, sums the four heads in float32 and writes float16 scores. The file also holds its loader (`QsaScoreI8Loader`) and its store hook (`QsaScoreHalfStore`).

## Graph

Example graph: `qsa_score_i8_nax_nsg4_f16` (`groups/qsa/src/graphs.zig:677`), a `MapCore` with one loader in `in` and one store hook in `store`.

```mermaid
flowchart LR
  subgraph G["graph qsa_score_i8_nax_nsg4_f16"]
    in_s["in slot<br/>QsaScoreI8Loader"]
    core["QsaScoreI8NaxCore<br/>MapCore, NAX 16x32x128 int8"]
    st["store slot<br/>QsaScoreHalfStore"]
    in_s --> core
    core --> st
  end
  qq["q_q i8 [1, 4, q_tot_rows, 128]"] --> in_s
  qs["q_s f32 [4 * q_tot_rows]"] --> in_s
  pq["pool_q i8 [1, nb, 128]"] --> in_s
  ps["pool_s f32 [nb]"] --> in_s
  st --> out["out f16 [1, rows, nb]"]
```

The core calls `Loader::load_q_scale`, `Loader::load_pool_q_vec16`, `Loader::load_pool_scale` and `Loader::q_head_ptr`, and `Store::store_tile` (fast path) or `Store::store_elem` (fallback poison). The `apply` methods serve the slot contracts.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q_q` | int8 | `[1, 4, q_tot_rows, 128]` | Row-contiguous, 16-byte aligned base. Head `h`, row `r`: `((h * q_tot_rows + q_row_off + r) * 128)`. |
| `q_s` | float32 | `[4 * q_tot_rows]` | Row-contiguous. Scale for head `h`, row `r` at `h * q_tot_rows + q_row_off + r`. |
| `pool_q` | int8 | `[1, nb, 128]` | Row-contiguous, 16-byte aligned base; 32 blocks of 128 bytes (`uint4` loads). |
| `pool_s` | float32 | `[nb]` | Row-contiguous. |
| `out` | float16 | `[1, rows, nb]` | Row-contiguous. Score `(r, c)` at `r * nb + c`. |

`ScoreI8Params` (`groups/qsa/src/graphs.zig:2264`) carries `q_tot_rows`, `q_row_off`, `nb`, `rows`, `nsh`, `causal_off`, `causal_ratio`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with `kNsg` (number of simdgroups, 4 here, so `TGN = 128`), `load_q_scale(b, idx)`, `load_pool_q_vec16(b, blk, k_off)`, `load_pool_scale(b, blk)` and `q_head_ptr(b, h, q_tot_rows, q_row_off, qrow0)`. | `groups/qsa/src/graphs.zig` (`node_qsa_score_i8_loader`) |
| `store` | A store hook with `store_tile(b, qr0, qr1, rows, nb, n0, c0, c1, acc0..acc3)` and `store_elem(b, row, col, rows, nb, val)`. | Same file (`node_qsa_score_half_store`) |

The core uses `groups/common/mpp.metal`, which the generator prepends to the generated source automatically.

## Dispatch

- Grid: `(nsh, ceil(rows / 64), 1)`. Each threadgroup covers `NSG * 16 = 64` query rows and strides slabs of 32 pool blocks with step `nsh`. Threadgroup: `(128, 1, 1)` threads (4 simdgroups).
- Threadgroup memory: 4224 bytes: the 32x128 int8 pool tile (4096 B) and 32 float pool scales (128 B). `nsh` comes from `computeScoreI8Nsh(rows, nb)` in `groups/qsa/src/score_select.zig:48`, keeping at least 2048 threadgroups where the slab count allows.
- Template constants: `NSG` from `Loader::kNsg` (4, `PREF_N = 2`); `TNX_QSA_IDX_HEADS` (4) and `TNX_QSA_IDX_DIM` (128) are asserted. No function constants.
- Chips: Metal 4.0 with NAX matrix units (`dev.info.supportsNax()`); the dispatch refuses other devices, a SIMD width other than 32, and a threadgroup limit below 128.
- Zig dispatch: `encodeScoreI8` in `groups/qsa/src/score_select.zig:134`.

## Exactness

- Math mode: `mlx_safe` (served row `qsa_score_i8_nax_nsg4_f16`).
- The NAX `matmul2d<int8_t, int8_t, int32_t>` accumulates exact integer dot products of 128 terms per `(row, block)`.
- Per head `h`: `acc = fma(float(max(ct, 0)), qs[h] * ps[block], acc)` for each of the 16 held output positions, starting from 0. The four heads are summed in order 0, 1, 2, 3 in float32.
- Store converts float to half with `half(v)` (nearest-even).
- Fast path: the core derives the cooperative-tensor output coordinates with `TNX_FOR_HELD` and checks that the layout is the expected 16-element hold in a 16x32 tile with `base_c % 4 == 0`. If not, or on capacity overflow, it writes `TNX_NAN` to every held position instead of a score.
- The file header states exact 0-ULP equivalence with `src/attention/qsa.metal` (`QSA_KERNEL == 12`, `tnx_qsa_score_i8`, `NSGVAL = 4`, `K12_MODE = 3`, `OUT_T = half`).

## Tests

- `qsa/score_select: ABI slots, odd nb=4431 acceptance, and policy dtype/K/window refusals` in `groups/qsa/src/score_select.zig` (covers the score contract, `q_row_off` tiling bounds, and the select policies).
- `qsa-1m: tiled encodeScoreI8 (q_row_off>0) + encodeSelectPacked 0-ULP parity and nb=262144 (1M)` and `qsa-1m: score tiles of 64, 128 and 192 rows match one untiled run at nb=131073 and 262144` in `tests/qsa_1m_context_gate.zig`.
- `runQsaRow` (`.qsa_score_i8` branch) and mutant M5 (`QsaScoreI8NaxCore`, NAX FMA scale) in `tests/qsa_served_gate.zig`, reached through `gpu-parity: served-dispatch PR1 ...` and `gpu-abba: served-dispatch PR1 ...` in `tests/gpu_served_dispatch_gate.zig`.
- Zero-overhead proof `qsa_score_i8_nax_nsg4_f16` (proof 10, `tools/turbonax_air_check.zig:756`): the AIR of the generated kernel must equal that of a direct kernel calling `QsaScoreI8NaxCore` with `QsaScoreI8Loader` and `QsaScoreHalfStore`, and a `+ 1.0f` mutant on the half store must differ. It runs as part of `zig build v2-test` and `zig build test` (`run_air_check` in `build.zig`).

## Limits

- The dispatch narrows to the served domain: `q_row_off + rows <= q_tot_rows`, `nsh_override == 0`, `causal_off >= 0`, `causal_ratio == 4`.
- Shapes: `q_q` must be `[1, 4, q_tot_rows, 128]`; `pool_q` last dim 128; `out` must be `[1, rows, nb]`; `q_s` is `[4 * q_tot_rows]` and `pool_s` `[nb]`. Both `q_q` and `pool_q` base offsets must be 16-byte aligned. `out` must not overlap any input buffer (the contract's alias check refuses it).
- `rows` and `nb` may be any positive value; the fast path handles partial tiles and odd `nb`.
- The dispatch checks SIMD width 32 and at least 128 threads; it requires the caller to insert a buffer barrier after earlier writes and before reusing `out`.
