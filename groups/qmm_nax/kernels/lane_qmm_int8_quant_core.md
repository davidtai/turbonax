# `LaneQmmInt8QuantCore` — 64-Group Activation INT8 Quantizer

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/lane_qmm_int8_quant.metal`: quantizes `x_in [m_live, K]` (`bf16`) per 64-group into `int8` codes (`xq_out [m_pad, K]`, even-first per 8 elements for 4-bit or contiguous for 6/8-bit) and per-row f32 group scales + sums (`xs_out [m_pad, 2 * K / 64]`), zero-padding rows `[m_live, m_pad)`.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: LaneInt8Quant{B4,B68}Loader\n(x_in)"]
    core["MapCore: LaneQmmInt8QuantCore\n(8-lane butterfly per 64-group: amax, rint, qsum)"]
    store["store: LaneInt8QuantStore\n(xq_out, xs_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `x_in` | device | RO | `bf16` | `[m_live, K]` row-contiguous |
| 1 | `xq_out` | device | WO | `i8` | `[m_pad, K]` row-contiguous |
| 2 | `xs_out` | device | WO | `f32` | `[m_pad, 2 * K / 64]` row-contiguous |
| 3 | `params` | constant | RO | `LaneInt8QuantParams` | `{ m_live }` (4 B); model-fixed `k_dim`, `tg_x` via fail-closed `[[function_constant(17..18)]]` |

## Dispatch & Limits

- **Grid**: `(tx / tg_x, m_pad, 1)`, **Threadgroup**: `(tg_x, 1, 1)` where `tx = ceil(K / 8, 32)` and `tg_x = min(tx, 256)`.
- **Preconditions**: `m_live >= 1`, `m_pad >= m_live`, `m_pad % 64 == 0`, `K % 64 == 0`, outputs disjoint from `x_in` and each other.
- **Shared memory**: `0 B`. Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/lane_qmm_int8_quant.metal`.
