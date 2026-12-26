# `LaneQmmCoopCore` — Row-Exact Cooperative 64-Column 4-Bit Lane QMM

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/lane_qmm_coop_{head,body}.metal`: computes row-exact 4-bit `Y[M, N] = X[M, K] @ dequant_4b(W, S, B)^T` in `bfloat16` for `1..128` rows (`N % 64 == 0`), using `execution_simdgroups<2>` cooperative `matmul2d` over `uint4b_format`.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: LaneCoop{Plain,Tiled}G{32,64}T{1,2}Sk{4,8}\n(x_in, w_q, sb_t | st_in, bt_in)"]
    core["MapCore: LaneQmmCoopCore\n(2*SK SG: 2-SG coop 16*TMR x 64 x GS NAX + ordered K-slice reduce)"]
    store["store: LaneQmmStoreBf16\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

- **Plain (`kTiled = false`)**: `0: x_in`, `1: w_q`, `2: sb_t` (`[K/GS, N, 2]` bf16), `3: y_out`, `4: params`
- **Tiled (`kTiled = true`, `GS = 64`)**: `0: x_in`, `1: w_q`, `2: st_in`, `3: bt_in`, `4: y_out`, `5: params`
- **Params (`LaneQmmParams`)**: `{ m_dim }` (4 B). Model-fixed `n_dim`, `k_dim`, `sk`, `sk_shift` (and `n_tot`, `r0` for tiled) are bound via fail-closed Metal `[[function_constant(6..11)]]`s.

## Dispatch & Limits

- **Grid**: `(N / 64, ceil(M / (16 * TMR)), 1)`, **Threadgroup**: `(64 * SK, 1, 1)` (`SK in {1, 2, 4, 8}`).
- **Preconditions**: `1 <= M <= 128`, `N % 64 == 0`, `K % 64 == 0`, `bits == 4`, `y_out` disjoint from all inputs.
- **Shared memory**: `12,288 B` (`SK <= 4`) or `28,672 B` (`SK == 8`).
- **Exactness**: Bit-identical (`0 ULP`) to v1 `lane_qmm_coop` AND row-exact across `M = 1..128`.
