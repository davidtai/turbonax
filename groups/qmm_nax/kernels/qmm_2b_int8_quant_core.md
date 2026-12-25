# `Qmm2bInt8QuantCore` — 128-Group Activation INT8 Quantizer

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/qmm_int8_quant.metal`: quantizes `x_in [m_live, K]` (`f16` or `bf16`) per 128-group into 4x4-transposed `int8` codes (`xq_out [m_pad, K]`), `ascale_out [m_pad, K/128]`, and `rsum_out [m_pad, K/128]`, zero-padding rows `[m_live, m_pad)`.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: Qmm2bQuant{F16,Bf16}Loader\n(x_in)"]
    core["MapCore: Qmm2bInt8QuantCore\n(1 SG / 128-group: amax, rint, 4x4 K transpose, rsum)"]
    store["store: Qmm2bQuantStore\n(xq_out, ascale_out, rsum_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `x_in` | device | RO | `f16` / `bf16` | `[m_live, K]` row-contiguous |
| 1 | `xq_out` | device | WO | `i8` | `[m_pad, K]` row-contiguous |
| 2 | `ascale_out` | device | WO | `f32` | `[m_pad, K / 128]` row-contiguous |
| 3 | `rsum_out` | device | WO | `f32` | `[m_pad, K / 128]` row-contiguous |
| 4 | `params` | constant | RO | `Qmm2bQuantParams` | `{ m_live, m_pad, k_dim }` (12 B) |

## Dispatch & Limits

- **Grid**: `(K / 128, m_pad, 1)`, **Threadgroup**: `(32, 1, 1)` (1 simdgroup).
- **Preconditions**: `m_live >= 1`, `m_pad >= m_live`, `K % 128 == 0`, outputs mutually disjoint and disjoint from `x_in`.
- **Shared memory**: `0 B`. Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/qmm_int8_quant.metal`.
