# `Qmm2bInt8GemmCore` — Lossy 2-Bit Group-128 INT8-Activation NAX GEMM

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/qmm_int8.metal`: computes `y_out [m_pad, N]` from quantized activations `(xq_in, ascale_in, rsum_in)` (from `Qmm2bInt8QuantCore` or `Qmm2bInt8RotqCore`) and packed 2-bit weights `(w_q, scales_t, biases_t)` with 4 simdgroups running 32x32x128 `int8` `matmul2d` per 128-group.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: Qmm2bGemmSt{F16,Bf16}{Gen,Neg}Loader\n(xq_in, w_q, scales_t, biases_t, ascale_in, rsum_in)"]
    core["MapCore: Qmm2bInt8GemmCore\n(4 SG x 32x32x128 int8 NAX + group epilogue)"]
    store["store: Qmm2bGemmStore{F16,Bf16}\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `xq_in` | device | RO | `i8` | `[m_pad, K]` (4x4 K-transposed) |
| 1 | `w_q` | device | RO | `u32` | `[N, K / 16]` row-contiguous |
| 2 | `scales_t` | device | RO | `f16` / `bf16` | `[K / 128, N]` group-major |
| 3 | `biases_t` | device | RO | same as `scales_t` | `[K / 128, N]` group-major |
| 4 | `ascale_in` | device | RO | `f32` | `[m_pad, K / 128]` row-contiguous |
| 5 | `rsum_in` | device | RO | `f32` | `[m_pad, K / 128]` row-contiguous |
| 6 | `y_out` | device | WO | `f16` / `bf16` | `[m_pad, N]` row-contiguous |
| 7 | `params` | constant | RO | `Qmm2bGemmParams` | `{ m_pad, n_dim, k_dim, full_n }` (16 B) |

## Dispatch & Limits

- **Grid**: `(ceil(N / 128), m_pad / 32, 1)`, **Threadgroup**: `(128, 1, 1)` (4 simdgroups).
- **Preconditions**: `m_pad >= 32`, `m_pad % 32 == 0`, `N >= 1`, `K % 128 == 0`, `y_out` disjoint from all inputs.
- **Shared memory**: `0 B`. Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/qmm_int8.metal` (both `NEG=true` ternary and `NEG=false` general affine, `FULL=true` and `FULL=false`).
