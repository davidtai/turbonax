# `LaneQmmInt8PrefillCore` — Tiled-Weight Lossy INT8 NAX Prefill

Composable Apple Metal 4.0 KGDAG port of v1 `src/qmm/lane_qmm_int8.metal` + `lane_qmm_int8_head.metal` (zero `mlx::steel` dependency): computes `y_out [M, N]` (`bf16`) from quantized activations `(xq_in, xs_in)` (from `LaneQmmInt8QuantCore`) and tiled 4-, 6-, or 8-bit weights `(w_q, st_in, bt_in)` using 4 simdgroups running double-buffered 16x64x32 `int8` `matmul2d` with inline per-group FP32 scale/bias accumulation.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: LaneInt8PrefillB{4,6,8}\n(xq_in, xs_in, w_q, st_in, bt_in)"]
    core["MapCore: LaneQmmInt8PrefillCore\n(4 SG: double-buffered 64x80 int8 TGP + 16x64x32 int8 NAX)"]
    store["store: LaneQmmStoreBf16\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `xq_in` | device | RO | `i8` | `[m_pad, K]` (from `LaneQmmInt8QuantCore`) |
| 1 | `xs_in` | device | RO | `f32` | `[m_pad, 2 * K / 64]` |
| 2 | `w_q` | device | RO | `u32` | tiled `[NTOT/NT, K/64, NT, 2*BITS]` |
| 3 | `st_in` | device | RO | `bf16` | `[K/128, NTOT, 2]` (first half groups) |
| 4 | `bt_in` | device | RO | `bf16` | `[K/128, NTOT, 2]` (second half groups) |
| 5 | `y_out` | device | WO | `bf16` | `[M, N]` row-contiguous |
| 6 | `params` | constant | RO | `LanePrefillParams` | `{ m_dim }` (4 B); model-fixed `n_dim`, `k_dim`, `n_tot`, `r0`, `nt_shift` via fail-closed `[[function_constant(19..23)]]` |

## Dispatch & Limits

- **Grid**: `(N / 64, ceil(M / 64), 1)`, **Threadgroup**: `(128, 1, 1)` (4 simdgroups).
- **Preconditions**: `M >= 1`, `N % 64 == 0`, `K % 128 == 0`, `bits in {4, 6, 8}`, `NT in {32, 64}`, `r0 + N <= n_tot`, `m_pad == ceil(M, 64)`, `y_out` disjoint from all inputs.
- **Shared memory**: `10,752 B` (`2*64*80 + 2*64*2 + 2*64*2`, 16-byte aligned). Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/qmm/lane_qmm_int8.metal`.
