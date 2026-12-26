# `LaneQmmNarrowCore` — Row-Exact Narrow Lane QMM (32-Column Tile)

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/lane_qmm_narrow_{head,body}.metal`: computes row-exact `Y[M, N] = X[M, K] @ dequant(W, S, B)^T` in `bfloat16` for `1..128` rows across 4-, 5-, 6-, and 8-bit affine banks (`GS in {32, 64}`), in both plain MLX layout (`sb_t`) and tiled layout (`st_in`/`bt_in`).

## KGDAG Graph

```mermaid
flowchart LR
    in["in: LaneNarrow{Plain,Tiled}B{4,5,6,8}G{32,64}T{1,2}\n(x_in, w_q, sb_t | st_in, bt_in)"]
    core["MapCore: LaneQmmNarrowCore\n(SK SG x 16*TMR x 32 x GS NAX + ordered K-slice reduce)"]
    store["store: LaneQmmStoreBf16\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

- **Plain (`kTiled = false`)**: `0: x_in`, `1: w_q`, `2: sb_t` (`[K/GS, N, 2]` bf16), `3: y_out`, `4: params`
- **Tiled (`kTiled = true`, `GS = 64`)**: `0: x_in`, `1: w_q`, `2: st_in`, `3: bt_in`, `4: y_out`, `5: params`
- **Params (`LaneQmmParams`)**: `{ m_dim }` (4 B). Model-fixed `n_dim`, `k_dim`, `sk`, `sk_shift` (and `n_tot`, `r0` for tiled) are bound via fail-closed Metal `[[function_constant(0..5)]]`s.

## Dispatch & Limits

- **Grid**: `(ceil(N / 32), ceil(M / (16 * TMR)), 1)`, **Threadgroup**: `(32 * SK, 1, 1)` (`SK in {1, 2, 4, 8}`).
- **Preconditions**: `1 <= M <= 128`, `N % 4 == 0`, `K % 64 == 0`, `y_out` disjoint from all inputs.
- **Shared memory**: `14,336 B` (4/8-bit) or `16,384 B` (5/6-bit, reused between byte staging and K-slice reduction).
- **Exactness**: Bit-identical (`0 ULP`) to v1 `lane_qmm_narrow` AND row-exact across `M = 1..128`.
