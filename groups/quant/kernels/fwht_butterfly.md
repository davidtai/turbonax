# fwht_butterfly

`fwht_butterfly.qkh.hpp` is the single-owner Apple Metal 4.0 device helper header inside `groups/quant` for unscaled multi-`H` radix-2 Fast Walsh-Hadamard Transform (FWHT) butterflies, branchless IEEE-754 sign-bit flips, `1/sqrt(H)` scaling, symmetric scale calculation, and `[-127, 127]` INT8 packing.

## Namespace Ownership Split (`qs_fwht`)

- **Quicksilver `qs_kernel.h`**: owns `splitmix64_*`, `fwht256_in_reg` (scaled `H = 256` `float[8]` array), and `block256_quant_scale` (array-based), which `groups/nax_int8` currently uses on `main`.
- **`fwht_butterfly.qkh.hpp`**: extends `namespace qs_fwht` with zero symbol overlap for `groups/quant` with unscaled, parameterized `H in {64, 128, 256}` SSA-register-ref (`0` stack allocas) primitives needed for scale-folded `B=256`, single-pass `QuantRowRfCore`, and `H = 64` rotation.

## Architecture

Included via `#include "quant/fwht_butterfly.qkh.hpp"` by `quant_h256_hooks.qkh.hpp`, `quant_b256_core.qkh.hpp`, and `hint8_rot_core.qkh.hpp`. It defines no standalone KGDAG core; every rotation and quantization core routes its butterfly, scaling, scale-compute, and packing stages through this single header.

```mermaid
flowchart LR
  subgraph H["fwht_butterfly.qkh.hpp (single owner)"]
    sgn["apply_sign_mask2 / apply_sign_mask8"]
    bw["butterfly_unscaled<RR, kFixedH>"]
    sc["scale_vec{2,8} / absmax8_bits / compute_quant_scale"]
    pack["pack_q8_elem / pack_q8_u2"]
    sgn --> bw --> sc --> pack
  end
  hooks["quant_h256_hooks.qkh.hpp"] --> H
  b256["quant_b256_core.qkh.hpp"] --> H
  rot["hint8_rot_core.qkh.hpp"] --> H
```

## Primitives

| Function | Parameters | Role |
|---|---|---|
| `qs_fwht::apply_sign_mask2` | `mask2`, `v0..v1` | Branchless sign-bit XOR for 2 elements (`RR = 2`, `H = 64`). |
| `qs_fwht::apply_sign_mask8` | `mask8`, `v0..v7` | Negates the elements whose mask bit is set, one select each, for 8 elements (`RR = 8`, `H = 256`). |
| `qs_fwht::butterfly_unscaled<RR, kFixedH>` | `v0..v7`, `lane`, `h_val` | Unscaled radix-2 FWHT: local stages (`bit = 1, 2, 4`) + 5 `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`). Compile-time `kFixedH` (`64` or `256`) folds every stage guard. |
| `qs_fwht::butterfly_unscaled_r2<kFixedH>` | `v0..v1`, `lane` | Thin `RR = 2` forwarding wrapper around `butterfly_unscaled<2, kFixedH>`. |
| `qs_fwht::scale_vec2` / `scale_vec8` | `v...`, `s` | Single-owner `1/sqrt(H)` register scaling loop. |
| `qs_fwht::absmax8_bits` | `v0..v7` | Bits of `max(abs(v))` over 8 elements, as a `uint` max (`qs_absmax_bits_f32`). A NaN or an Inf wins. |
| `qs_fwht::compute_quant_scale` | `a`, `floor_s`, `num` | Single-owner `sv = max(precise::divide(a, 127.0f), floor_s)` on the bits (`qs_floor_scale_f32`) and `inv = precise::divide(num, sv)`. A NaN or an Inf in `a` stays in `sv`. |
| `qs_fwht::pack_q8_elem` / `pack_q8_u2` | `v...`, `inv` | Symmetric `char(clamp(rint(v * inv), -127, 127))` scalar and packed `uint2` helpers. |

## Exactness & Limits

- Zero threadgroup memory, zero barriers, zero stack allocas.
- Requires 32-lane simdgroups (`__METAL_VERSION__ >= 400`).
- Finite input gives v1's bits. Non-finite input does not: v1 gives a NaN block the scale floor, this header keeps the NaN.
