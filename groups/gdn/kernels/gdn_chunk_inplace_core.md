# gdn_chunk_inplace_core

`GdnChunkInplaceCore` runs the in-place Gated Delta Net (GDN) chunkwise recurrent state update across arbitrary `B`, `S`, GQA head counts (`HV % HK == 0`), `DK` multiples of 32 up to 256 (`d_per_lane` in `1..8`), and arbitrary `DV >= 1`.

## Graph

Registered as `gdn_chunk_inplace_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph gdn_chunk_inplace_bf16"]
    q["q_in BF16 [B, S, HK, DK]"]
    k["k_in BF16 [B, S, HK, DK]"]
    v["v_in BF16 [B, S, HV, DV]"]
    g["g_in F32 [B, S, HV]"]
    bt["beta_in F32 [B, S, HV]"]
    in["in slot<br/>GdnChunkInplaceLoader"]
    core["GdnChunkInplaceCore<br/>MapCore, tile M=1, N=128, K=128"]
    st["store slot<br/>GdnChunkInplaceStore"]
    sio["state_io F32 [B, HV, DV, DK] (rw)"]
    yo["y_out BF16 [B, S, HV, DV]"]
    q --> in
    k --> in
    v --> in
    g --> in
    bt --> in
    in --> core --> st
    st --> sio
    st --> yo
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `q_in` | 0 | read only | BF16 | `[B, S, HK, DK]` | Row-contiguous (`DK % 32 == 0`, `32 <= DK <= 256`). |
| `k_in` | 1 | read only | BF16 | `[B, S, HK, DK]` | Row-contiguous. |
| `v_in` | 2 | read only | BF16 | `[B, S, HV, DV]` | Row-contiguous (`HV % HK == 0`). |
| `g_in` | 3 | read only | F32 | `[B, S, HV]` | Row-contiguous. |
| `beta_in` | 4 | read only | F32 | `[B, S, HV]` | Row-contiguous. |
| `state_io` | 5 | read/write | F32 | `[B, HV, DV, DK]` | Row-contiguous (updated in-place). |
| `y_out` | 6 | write only | BF16 | `[B, S, HV, DV]` | Row-contiguous, non-aliasing. |
| Params | 7 | inline | `GdnChunkParams` | `b_cnt`, `seq_len`, `hk`, `hv`, `dk`, `dv` (`u32`) | Inline parameter buffer (24 bytes). |

## Dispatch

| Item | Value |
|---|---|
| Grid | `(ceilDiv(DV, 4), HV, B)` threadgroups. |
| Threadgroup | `(128, 1, 1)` = 4 simdgroups, 1 `DV` column per simdgroup. |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas (`D_PER_LANE` scalar SSA specialization). |
| Math mode | `fast` (`MTLMathModeFast` + `QS_FAST_MATH=1`, via `unserved_math_mode = "fast"`). |
| Zig dispatcher | `encodeGdnChunk` in `groups/gdn/src/chunk_inplace.zig` (`GDN_CHUNK_CONTRACT`). |

## Tests

- Host contract & comptime ABI test in `groups/gdn/src/chunk_inplace.zig`.
- GPU `f64` recurrent oracle across all `d_per_lane in 1..8` (`DK = 32..256`), GQA, multi-batch/step, non-multiple-of-4 `DV`, and compiled core-math mutant in `tests/gpu_qwen4_staging_ports_gate.zig`.
