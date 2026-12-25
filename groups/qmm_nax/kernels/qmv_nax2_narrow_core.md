# `QmvNax2NarrowCore` — Narrow 2-Bit Group-128 NAX QMV

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/qmv_nax2_narrow.metal`: computes `y[M, N] = x[M, K] @ dequant_2b_g128(w_q, scales, biases)^T` in `float16` (half2 or f32 dequant) or `bfloat16` across 16-row blocks.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: QmvNax2{F16Hdq,F16F32dq,Bf16}Loader\n(x_in, w_q, scales, biases)"]
    core["MapCore: QmvNax2NarrowCore\n(4 SG = 2x32 cols, 2-way K split, 16x32x16 NAX)"]
    store["store: QmvNax2Store{F16,Bf16}\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `x_in` | device | RO | `f16` / `bf16` | `[M, K]` row-contiguous |
| 1 | `w_q` | device | RO | `u32` | `[N, K / 16]` row-contiguous |
| 2 | `scales` | device | RO | same as `x_in` | `[N, K / 128]` row-contiguous |
| 3 | `biases` | device | RO | same as `x_in` | `[N, K / 128]` row-contiguous |
| 4 | `y_out` | device | WO | same as `x_in` | `[M, N]` row-contiguous |
| 5 | `params` | constant | RO | `QmvNax2Params` | `{ m_dim, n_dim, k_dim }` (12 B) |

## Dispatch & Limits

- **Grid**: `(ceil(N / 64), ceil(M / 16), 1)`, **Threadgroup**: `(128, 1, 1)` (4 simdgroups).
- **Preconditions**: `M >= 1`, `N % 32 == 0`, `K % 128 == 0`, `y_out` disjoint from all inputs.
- **Shared memory**: `4,096 B` (`2 * 16 * 32 * 4`). Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/qmv_nax2_narrow.metal` (`HDQ=1` f16, `HDQ=0` f16, and `bf16`).
