# attn_dense_nax_core

Composable Apple Metal 4.0 NAX dense prefill attention core (`AttnDenseNaxCore`) for `DK in {128, 192}`, `DV = 128`, `WN in {1, 2}`, and `T in {bfloat16, float16}` (MiMo-V2 and Flint prefill geometries). Supports causal masking, optional sliding-window banding (`WINDOW > 0`), optional learned attention sinks, arbitrary 3D Q/K/V/O strides, and multi-pass key-range handoff (`state_in` / `state_out`) that reproduces a single dispatch bit-for-bit.

## Graph

Graphs: `attn_dense_nax_dk{128,192}_dv128_wn{1,2}_{bf16,f16}` (`groups/attn/src/graphs.zig`). Each is a `MapCore` composing `AttnNaxTilePrologue` (or `AttnNaxTileF16Prologue`), a swappable shape/dtype loader (`AttnDenseNaxDk*Wn*{Bf16,F16}Loader`), `AttnCausalWindowScore{Bf16,F16}Hook`, and `AttnDenseNax{Bf16,F16}Store`. `dk192_dv128_wn2` uses `QS_METAL_MIN_U16_ATTRS` with grouped lazy stride unpacks (`kUseLazyGrouped`).

```mermaid
flowchart LR
  subgraph G["graph attn_dense_nax_dk{128,192}_dv128_wn{1,2}_{bf16,f16}"]
    pro["prologue<br/>AttnNaxTile{Prologue,F16Prologue}"]
    ld["in slot<br/>AttnDenseNaxDk*Wn*{Bf16,F16}Loader"]
    epi["epilogue<br/>AttnCausalWindowScore{Bf16,F16}Hook"]
    core["AttnDenseNaxCore<br/>MapCore (SMEM: 0 B WN=1 / 8192 B WN=2)"]
    st["store slot<br/>AttnDenseNax{Bf16,F16}Store"]
    pro --> ld --> epi --> core --> st
  end
  q["q [B,H,qL,DK]"] --> ld
  k["k [B,HKV,kL,DK]"] --> ld
  v["v [B,HKV,kL,128]"] --> ld
  sk["sinks [H]"] --> ld
  sin["state_in f32"] --> ld
  st --> out["out [B,qL,H,128]"]
  st --> sout["state_out f32"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` | bf16 / f16 | `[B, H, qL, DK]` | Arbitrary 3D strides (`q_str0..2`), contiguous head dim `DK in {128, 192}`. |
| `k` | bf16 / f16 | `[B, HKV, kL, DK]` | Arbitrary 3D strides (`k_str0..2`), `H % HKV == 0`. |
| `v` | bf16 / f16 | `[B, HKV, kL, 128]` | Arbitrary 3D strides (`v_str0..2`). |
| `sinks` | bf16 / f16 | `[H]` (or 1-elem dummy) | Per-head learned sink logits when function constant `has_sinks` is true. |
| `state_in` | f32 | `[B, H, NQ*BQ, 130]` (or dummy) | Online-softmax carry-in `(O[128], max, sum)` when function constant `first_pass` is false. |
| `out` | bf16 / f16 | `[B, qL, H, 128]` (or dummy) | Written when function constant `last_pass` is true via `o_str0..2`. |
| `state_out` | f32 | `[B, H, NQ*BQ, 130]` (or dummy) | Written when function constant `last_pass` is false. |

## Parts that can be swapped

| Slot | Role | Owner |
|---|---|---|
| `in` prologue | NAX 16x16 tile primitives & `unpack_i64` | `groups/attn/kernels/attn_tiles.qkh.hpp` |
| `in` node | `(DK, DV, WM, WN, ElemT)` loader | `groups/attn/kernels/attn_dense_nax_core.qkh.hpp` |
| `in` epilogue | Causal + sliding-window score mask | `groups/attn/kernels/attn_score_hooks.qkh.hpp` |
| `store` | Output + pass-state store (`bf16` / `f16`) | `groups/attn/kernels/attn_dense_nax_core.qkh.hpp` |

## Dispatch & Exactness

- Grid: `(ceilDiv(qL, 16 * (4 / wn)), H, B)`, TG: `(128, 1, 1)` (4 simdgroups).
- Static threadgroup SRAM: `0 B` (`WN=1`), `8,192 B` (`WN=2`). Zero private stack allocas.
- Zig dispatch: `encodeDenseNax` and `passEdges` in `groups/attn/src/nax_attention.zig`.
- Math mode: `.mlx_safe`. 0-ULP bit-identical to v1 `src/attention/nax_attention_entry.metal` (`msv_nax_attn_dk_128`).
