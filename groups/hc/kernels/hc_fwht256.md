# hc_fwht256

`hc_fwht256.qkh.hpp` is not a kernel and has no launch of its own. It holds one inline device helper,
`qs_hooks::tnx_hc_fwht256_scaled`. The helper computes a 256-point Walsh-Hadamard transform over the 256 floats
spread across the 32 lanes of one simdgroup, 8 floats per lane. It then multiplies each result by 1/16. It is
the rotation step inside the Hyper-Connection cores.

## Graph

Not built from the KGDAG yet. The file is a header that other kernels include, so it has no graph, no core, and no
slots. It is not listed as a node in `groups/hc/src/graphs.zig`; no graph names it as a hook.

The file is one helper function with no slots:

```mermaid
flowchart LR
  v["float v[8] per lane, 8 floats per lane<br/>input values across the 32 lanes of one simdgroup"]
  b1["three in-register butterfly stages<br/>bit = 1, 2, 4"]
  b2["five simd_shuffle_xor stages<br/>bit = 8 .. 128"]
  sc["multiply by 1/16"]
  out["float v[8] per lane<br/>256-point FWHT output"]
  v --> b1 --> b2 --> sc --> out
```

The helper is included by four cores:

| Core | File | How it calls the helper |
|---|---|---|
| `HcL1FastCore` | `hc_l1_fast_core.qkh.hpp` | On stream rows after sign flip, then stores to `rot_s` in threadgroup memory. |
| `HcL2U2vCore` | `hc_l2_u2v_core.qkh.hpp` | On SiLU output after sign flip, then stores to `act_tg` in threadgroup memory. |
| `HcPrefillDownCore` | `hc_prefill_down_core.qkh.hpp` | On norm-weighted streams after sign flip, then quantizes to INT8 in threadgroup memory. |
| `HcSiluQuantRfPartCore` | `hc_silu_quant_rf_part_core.qkh.hpp` | On SiLU output after sign flip, then quantizes to INT8 in registers. |

`HcUpMixPrefillFromHCore` does not include the header and works on INT8 activations instead.

As a KGDAG: the helper does not fit a core or hook slot. It is a shared device-math header like `qs_rope_math.h`,
inlined into the cores that call it. It would become a hook only if the cores were split so the rotation were its own
node with its own slot.

## Inputs and outputs

The helper reads and writes one array in registers. It has no buffer bindings.

| Name | Type | Shape | Layout |
|---|---|---|---|
| `v` | `thread float (&)[8]` | 8 floats per lane, 256 floats across the 32 lanes of one simdgroup | Lane `lane` holds transform indices `lane * 8 + r` for `r = 0..7`. |
| `lane` | `uint` | 1 per thread | Hardware lane id, `0..31`. |

Result: `v` in place, multiplied by 1/16 (`0x3D800000`, the float `0.0625`).

## Parts that can be swapped

None. The helper is not a node and has no slots. Its rules are fixed in the file. The `#include` lines in
`hc_l1_fast_core.qkh.hpp:43`, `hc_l2_u2v_core.qkh.hpp:39`, `hc_prefill_down_core.qkh.hpp:37` and
`hc_silu_quant_rf_part_core.qkh.hpp:36` pull it in. `build.zig:59` lists the file as a generator input.

## Dispatch

None. The helper is inlined into the calling core, so it has no grid, no threadgroup size and no threadgroup memory.

| Item | Value |
|---|---|
| Grid | Set by the calling core. Not set here. |
| Threadgroup | Must have 32-lane simdgroups; the helper uses `simd_shuffle_xor`. |
| Threadgroup memory | None. |
| Template arguments | None; the function is plain `static void`. |
| Chips | Metal 4.0 (`__METAL_VERSION__ >= 400`). |
| Zig dispatcher | None. The generated Metal source includes it when a graph uses a core that calls it. |

## Exactness

- Order: three in-register butterfly stages (`bit = 1, 2, 4`, over `r = 0..7`) then five `simd_shuffle_xor` stages
  (`bit = 8, 16, 32, 64, 128`, `lb = bit / 8`, over `r = 0..7`).
- Signs: in the shuffle stages, lane `lane` computes `v[r] + o` when `(lane & lb) == 0`, and `o - v[r]` when
  `(lane & lb) != 0`, where `o` is the value from the partner lane `lane ^ lb`.
- Scale: each output is multiplied by `as_type<float>(0x3D800000)`, which is `1.0f / 16.0f`.
- Bit for bit: the header says the loop shape and operation order equal `TNX_FWHT256` in `src/qwen4/hc.metal`.
- Math mode: the calls are plain `+`, `-` and `*` in F32; the generated kernel's math mode is set by the generator
  from the served table. Not set in this file.

## Tests

The helper is tested through the kernels that call it, not by its own test.

- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `groups/hc/src/graphs.zig`
  (derived layout only).
- `turbonax-air-check` proofs 23 to 26 (`tools/turbonax_air_check.zig`): zero-overhead proofs for the four cores that
  include the header. The proof 23 mutant changes the `v[r] *= inv_s256` line in this file.
- `gpu-hc-parity: ...` and `gpu-hc-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (`gpu-hc-parity:` and
  `gpu-hc-abba:` filter tests; body `runHcPerRowVerification` in `tests/gpu_hc_gate.zig`): 0-ULP parity of the HC
  kernels against the verbatim `src/qwen4/hc.metal`, plus f64 oracles and GPU mutants.

## Limits

- It only runs with a simdgroup of 32 lanes. A different SIMD width is not supported by the shuffle stages.
- It is Metal 4.0 only: the function is inside `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400`.
- The length is fixed at 256, with 8 floats per lane on 32 lanes.
