# `Qmm2bInt8RotqCore` — Fused 1024-Block RHT + 128-Group INT8 Quantizer

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/qmm_int8_rotq.metal`: fuses the 1024-element randomized Hadamard transform `H_1024(signs * x_in)` (rounded through `f16`/`bf16`) with per-128-group `int8` quantization and 4x4 K-transpose into `(xq_out, ascale_out, rsum_out)`.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: Qmm2bRotq{F16,Bf16}Loader\n(x_in, signs)"]
    core["MapCore: Qmm2bInt8RotqCore\n(4 SG: 1024-pt WHT in 4 KiB SMEM + 8x 128-group quant)"]
    store["store: Qmm2bQuantStore\n(xq_out, ascale_out, rsum_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `x_in` | device | RO | `f16` / `bf16` | `[m_live, K]` row-contiguous |
| 1 | `signs` | device | RO | `f32` | `[K]` contiguous (`+-1.0f`) |
| 2 | `xq_out` | device | WO | `i8` | `[m_pad, K]` row-contiguous |
| 3 | `ascale_out` | device | WO | `f32` | `[m_pad, K / 128]` row-contiguous |
| 4 | `rsum_out` | device | WO | `f32` | `[m_pad, K / 128]` row-contiguous |
| 5 | `params` | constant | RO | `Qmm2bQuantParams` | `{ m_live, m_pad, k_dim }` (12 B) |

## Dispatch & Limits

- **Grid**: `(K / 1024, m_pad, 1)`, **Threadgroup**: `(128, 1, 1)` (4 simdgroups).
- **Preconditions**: `m_live >= 1`, `m_pad >= m_live`, `K % 1024 == 0`, outputs disjoint from inputs and each other.
- **Shared memory**: `4,096 B` (`1024 * 4`). Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/qmm_int8_rotq.metal`.
