# `VqmmNaxM16Core` — Verify QMM NAX m16 Tile

Composable Apple Metal 4.0 KGDAG port of v1 `src/linear/vqmm_nax.metal`: computes `y[16, N] = x[16, K] @ dequant(w_q, scales, biases)^T` over affine-quantized banks (`4`, `5`, `6`, `8` bits; group sizes `32`, `64`, `128`) in `bfloat16` or `float16`.

## KGDAG Graph

```mermaid
flowchart LR
    in["in: VqmmBits{4,5,6,8}Loader\n(x_in, w_q, scales, biases)"]
    core["MapCore: VqmmNaxM16Core\n(8 SG x 16x32x16 NAX + tree reduce)"]
    store["store: VqmmStore{Bf16,F16}\n(y_out)"]
    in --> core --> store
```

## Operands & ABI

| Slot | Name | Addr Space | Access | Dtype | Layout / Shape |
|---|---|---|---|---|---|
| 0 | `x_in` | device | RO | `bf16` / `f16` | `[16, K]` row-contiguous |
| 1 | `w_q` | device | RO | `u32` (byte stream) | `[N, K * bits / 32]` row-contiguous |
| 2 | `scales` | device | RO | same as `x_in` | `[N, K / gs]` row-contiguous |
| 3 | `biases` | device | RO | same as `x_in` | `[N, K / gs]` row-contiguous |
| 4 | `y_out` | device | WO | same as `x_in` | `[16, N]` row-contiguous |
| 5 | `params` | constant | RO | `VqmmNaxM16Params` | empty (`qs__empty`, 4 B); model-fixed `n_dim`, `k_dim`, `gs_shift` via fail-closed `[[function_constant(0..2)]]` |

## Dispatch & Limits

- **Grid**: `(N / 32, 1, 1)`, **Threadgroup**: `(256, 1, 1)` (8 simdgroups).
- **Preconditions**: `M == 16`, `N % 32 == 0`, `K % 128 == 0`, `bits in {4, 5, 6, 8}`, `gs in {32, 64, 128}`, `y_out` disjoint from all inputs.
- **Shared memory**: `24,576 B` (`8 * (16*32*2 + 16*32*4)`). Zero stack allocas.
- **Exactness**: Bit-identical (`0 ULP`) to v1 `src/linear/vqmm_nax.metal` (exact 8-SG tree reduction `((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))`).
