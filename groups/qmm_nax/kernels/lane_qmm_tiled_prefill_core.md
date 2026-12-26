# `LaneQmmTiledPrefillCore` — Tiled-Weight BF16 NAX Prefill

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/lane_qmm_prefill.metal` (zero `mlx::steel` dependency): computes `Y[M, N] = X[M, K] @ dequant(W_tiled, ST, BT)^T` in `bfloat16` over weights tiled by `tileWeightHost` (`BITS in {4, 5, 6, 8}`, `GS = 64`, `NT in {32, 64}`), using `2 x 2` simdgroups and pure `mpp::tensor_ops::matmul2d` matching `tile_matmad_nax` subtile MMA order.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: LanePrefillB{4,5,6,8}Bm{32,64}\n(x_in, w_q, st_in, bt_in)"]
    core["MapCore: LaneQmmTiledPrefillCore\n(4 SG: 64x72 BF16 TGP staging + 16x32x16 NAX)"]
    store["store: LaneQmmStoreBf16\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `x_in` | device | RO | `bf16` | `[M, K]` row-contiguous |
| 1 | `w_q` | device | RO | `u32` | tiled `[NTOT/NT, K/64, NT, 2*BITS]` |
| 2 | `st_in` | device | RO | `bf16` | `[K/128, NTOT, 2]` (first half groups) |
| 3 | `bt_in` | device | RO | `bf16` | `[K/128, NTOT, 2]` (second half groups) |
| 4 | `y_out` | device | WO | `bf16` | `[M, N]` row-contiguous |
| 5 | `params` | constant | RO | `LanePrefillParams` | `{ m_dim }` (4 B); model-fixed `n_dim`, `k_dim`, `n_tot`, `r0`, `nt_shift` via fail-closed `[[function_constant(12..16)]]` |

## Dispatch & Limits

- **Grid**: `(ceil(N / 64), ceil(M / BM), 1)`, **Threadgroup**: `(128, 1, 1)` (4 simdgroups, `BM = 32` for `M <= 32`, `BM = 64` for `M > 32`).
- **Preconditions**: `M >= 1`, `N >= 4` (`N % 4 == 0`), `K % 128 == 0`, `NT in {32, 64}`, `r0 + N <= n_tot`, `y_out` disjoint from all inputs.
- **Shared memory**: `9,216 B` (`64 * 72 * 2`). Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/lane_qmm_prefill.metal`.
