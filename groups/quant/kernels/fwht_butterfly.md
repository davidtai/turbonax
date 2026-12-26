# fwht_butterfly

`fwht_butterfly.qkh.hpp` is the single-owner Apple Metal 4.0 device helper header for radix-2 Fast Walsh-Hadamard Transform (FWHT) butterflies, branchless IEEE-754 sign-bit flips, and symmetric `[-127, 127]` INT8 packing across `turbonax_quant`.

## Architecture

Included via `#include "quant/fwht_butterfly.qkh.hpp"` by `quant_h256_hooks.qkh.hpp`, `quant_b256_core.qkh.hpp`, and `hint8_rot_core.qkh.hpp`. It defines no standalone KGDAG core; every rotation and quantization core routes its butterfly stages through this single header.

```mermaid
flowchart LR
  subgraph H["fwht_butterfly.qkh.hpp (single owner)"]
    sgn["apply_sign_mask2 / apply_sign_mask8"]
    bw["butterfly_unscaled<RR, kFixedH>"]
    pack["pack_q8_u2 / rot_quant_b256_u2"]
    sgn --> bw --> pack
  end
  hooks["quant_h256_hooks.qkh.hpp"] --> H
  b256["quant_b256_core.qkh.hpp"] --> H
  rot["hint8_rot_core.qkh.hpp"] --> H
```

## Primitives

| Function | Parameters | Role |
|---|---|---|
| `qs_fwht::apply_sign_mask2` | `mask2`, `v0..v1` | Branchless sign-bit XOR for 2 elements (`RR = 2`, `H = 64`). |
| `qs_fwht::apply_sign_mask8` | `mask8`, `v0..v7` | Branchless sign-bit XOR for 8 elements (`RR = 8`, `H = 256`). |
| `qs_fwht::butterfly_unscaled<RR, kFixedH>` | `v0..v7`, `lane`, `h_val` | Unscaled radix-2 FWHT: local stages (`bit = 1, 2, 4`) + 5 `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`). Compile-time `kFixedH` (`64` or `256`) folds every stage guard. |
| `qs_fwht::butterfly_unscaled_r2<kFixedH>` | `v0..v1`, `lane` | Thin `RR = 2` forwarding wrapper around `butterfly_unscaled<2, kFixedH>`. |
| `qs_fwht::max_abs8` | `v0..v7` | 8-element `max(abs(v))` reduction helper. |
| `qs_fwht::pack_q8_u2` | `inv`, `v0..v7` | Symmetric `char(clamp(rint(v * inv), -127, 127))` packed into `uint2`. |
| `qs_fwht::rot_quant_b256_u2` | `mask8`, `lane`, `v0..v7`, `sv_out`, `floor_s` | Single-owner fused sign + FWHT-256 + folded `0.0625f` scale + `pack_q8_u2`. |

## Exactness & Limits

- Zero threadgroup memory, zero barriers, zero stack allocas.
- Requires 32-lane simdgroups (`__METAL_VERSION__ >= 400`).
- Preserves byte-identical Apple Metal 4.0 LLVM AIR for all 8 served `turbonax_quant` kernels (`L5`, `L90`, `L194`, `L127`, `L782`, `L128`, `L191`, `L149`).
