# hc_mix_core

`HcMixCore` performs the generic multi-stream Hyper-Connection residual write, per-stream RMSNorm, and weighted collapse into `mixed_out` for arbitrary `M >= 1`, `HC` in `1..8`, and `H >= 1`.

## Graph

Registered as `hc_mix_bf16` in `GRAPHS` in `groups/hc/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph hc_mix_bf16"]
    hi["h_in BF16 [M, HC, H]"]
    br["branch_out BF16 [M, H]"]
    iw["inj_w BF16 [M, HC]"]
    mw["mix_w F32 [M, HC]"]
    nw["norm_w BF16 [HC, H]"]
    in["in slot<br/>HcMixLoader"]
    core["HcMixCore<br/>MapCore, smem 64 B"]
    st["store slot<br/>HcMixStore"]
    hn["h_next BF16 [M, HC, H]"]
    mx["mixed_out BF16 [M, H]"]
    hi --> in
    br --> in
    iw --> in
    mw --> in
    nw --> in
    in --> core --> st
    st --> hn
    st --> mx
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `h_in` | 0 | read only | BF16 | `[M, HC, H]` | Row-contiguous (`1 <= HC <= 8`). |
| `branch_out` | 1 | read only | BF16 | `[M, H]` | Row-contiguous. |
| `inj_w` | 2 | read only | BF16 | `[M, HC]` | Row-contiguous. |
| `mix_w` | 3 | read only | F32 | `[M, HC]` | Row-contiguous. |
| `norm_w` | 4 | read only | BF16 | `[HC, H]` | Row-contiguous. |
| `h_next` | 5 | write only | BF16 | `[M, HC, H]` | Row-contiguous, non-aliasing. |
| `mixed_out` | 6 | write only | BF16 | `[M, H]` | Row-contiguous, non-aliasing. |
| Params | 7 | inline | `HcMixParams` | `m_rows`, `hc`, `hidden` (`u32`), `eps` (`f32`) | Inline parameter buffer (16 bytes). |

## Dispatch

| Item | Value |
|---|---|
| Grid | `(M, 1, 1)` threadgroups. |
| Threadgroup | `(256, 1, 1)` = 8 simdgroups per token row. |
| Threadgroup memory | 64 bytes (`8 * float` simdgroup reduction + `8 * float` per-stream `inv_rms`). 0 stack allocas. |
| Math mode | `fast` (`MTLMathModeFast` + `QS_FAST_MATH=1`, via `unserved_math_mode = "fast"`). |
| Zig dispatcher | `encodeHcMix` in `groups/hc/src/hc_mix.zig` (`HC_MIX_CONTRACT`). |

## Tests

- Host contract & comptime ABI test in `groups/hc/src/hc_mix.zig`.
- GPU `f64` oracle parity (`HC in {2, 4}`, `H in {193, 2048}`) and compiled core-math mutant in `tests/gpu_qwen4_staging_ports_gate.zig`.
