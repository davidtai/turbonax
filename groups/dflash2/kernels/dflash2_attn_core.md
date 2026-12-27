# dflash2_attn_core

`Dflash2AttnPartCore` is the DFlash2 speculative-decoder attention core. It computes causal sliding-window attention for up to `Q_LEN = 8` query rows against a ring-buffered context KV plus an own-draft KV (`D = 128`, `HQ = 16`, `HKV = 2`), in two modes selected by the `in` node: a split-K mode that writes per-split F32 partials and softmax stats, and a single-pass mode (`kSinglePass = true`) that writes the normalized BF16 output directly. It is used for the drafter's `msv_q4dflash2_attn_part` and `msv_q4dflash2_attn_sp` steps.

## Graph

Built from the KGDAG. Both graphs are `MapCore` kind in `groups/dflash2/src/graphs.zig`, using the same core file and a pair of loader/store nodes. The example is `dflash2_attn_part_bf16`; `dflash2_attn_part_sp_bf16` swaps in `Dflash2AttnPartSpLoader` and `Dflash2AttnPartSpStore` and outputs `out` instead of `part` and `ml`.

```mermaid
flowchart LR
  subgraph G["graph dflash2_attn_part_bf16"]
    act["in slot<br/>Dflash2AttnPartLoader"]
    core["MapCore kind<br/>Dflash2AttnPartCore"]
    st["store slot<br/>Dflash2AttnPartStore"]
    act --> core
    core --> st
  end
  q["q bf16"] --> act
  kb["kb bf16"] --> act
  vb["vb bf16"] --> act
  kc["k_ctx bf16"] --> act
  vc["v_ctx bf16"] --> act
  meta["meta i32[5]"] --> act
  st --> part["part f32"]
  st --> ml["ml f32"]
```

The loader nodes (`Dflash2AttnPartLoader`, `Dflash2AttnPartSpLoader`) and store nodes have per-element `apply` fallbacks, but the core does not call them: it reads `b.qs__op_q`, `kb`, `vb`, `k_ctx`, `v_ctx`, `meta` and writes `b.qs__op_part`, `ml` (split) or `b.qs__op_out` (single-pass) directly. It reads `Binding::in_t::Impl::kSinglePass` to choose the output path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` | bfloat16 | `[HQ, Q_LEN, 128]` (16 heads) | Head `h` at `q + h * Q_LEN * 128`. |
| `kb` | bfloat16 | `[HKV, Q_LEN, 128]` (2 KV heads) | Own-draft keys. |
| `vb` | bfloat16 | `[HKV, Q_LEN, 128]` | Own-draft values. |
| `k_ctx` | bfloat16 | `[HKV, cap, 128]` | Context ring buffer of keys. |
| `v_ctx` | bfloat16 | `[HKV, cap, 128]` | Context ring buffer of values. |
| `meta` | int32 | `[5]` | `meta[0] = ctx_start`, `meta[1] = n` (context keys), `meta[2] = cap`, `meta[3] = kps` (keys per split), `meta[4] = window`. |
| `part` (split) | float32 | `[splits, Q_LEN, HQ, 128]` | Raw attention numerator per split. |
| `ml` (split) | float32 | `[splits, Q_LEN, HQ, 2]` | Per split: `[0] = row_max`, `[1] = row_sum` in log2 scale. |
| `out` (single-pass) | bfloat16 | `[Q_LEN, HQ, 128]` | Final normalized output. |

`Params` is `AttnPartParams` with `q_len` and `is_causal` (u32, 8 bytes). The dispatch requires `is_causal` true.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `Impl::kSinglePass` (false for split, true for single-pass), `is_direct_tensor = true`, `uses_tgp_staging = false`, `apply` | `groups/dflash2/src/graphs.zig` (`graph_dflash2_attn_part_bf16`, `graph_dflash2_attn_part_sp_bf16`); structs in `groups/dflash2/kernels/dflash2_attn_core.qkh.hpp` |
| `store` | `is_direct_tensor = true`, `uses_tgp_staging = false`, `apply` writing `part` (F32) or `out` (BF16) | Same files (`Dflash2AttnPartStore`, `Dflash2AttnPartSpStore`) |

Slot contracts are in `makeSimpleMapGraph` in `groups/dflash2/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = 128, k = 128 }`, `in` type pair BF16 to BF16, `store` pair F32 to F32 (split) or BF16 to BF16 (single-pass).

## Dispatch

- Grid: split mode `(splits, 2, 1)` threadgroups; single-pass `(1, 2, 1)`. Block Y selects the KV head `kvh`; block X is the split index.
- Threadgroup: 256 threads (`8` simdgroups). Simdgroups `0..7` in each threadgroup serve `head = kvh * 8 + sg`, so one simdgroup covers one query head for up to 8 query rows (`Q_LEN`), 16 keys per tile (`BK`).
- Threadgroup memory: `(128 * 24 + 16 * 136) * 2 = 10,496` bytes (`ATTN_PART_SMEM_BYTES`), holding half-precision `Ks[128][24]` and `Vs[16][136]`.
- Template arguments: `kSinglePass` via the loader `Impl`; `D = 128`, `HQ = 16`, `HKV = 2`, `G = 8`, `BK = 16` are constants in the core.
- Chips: Metal 4.0, using `metal_simdgroup_matrix` 8x8 fragments; `METAL_ONLY_BACKEND`; dispatcher requires SIMD width 32 and threadgroup limit `>= 256`.
- Zig dispatch: `encodeAttnPartWithPso` and `encodeAttnPartSpWithPso` in `groups/dflash2/src/dispatch.zig`, with split planning `planAttnSplits(total_keys, splits_cfg)`.

## Exactness

- Math mode: `mlx_safe` for the served rows (and the default for unserved helper graphs).
- Each KV tile of `BK = 16` keys is staged as `half` into `Ks` and `Vs` (transposed for `Ks`); the tile range is `kbeg = split * kps` to `kend = min(n + q_len, kbeg + kps)`. Key `key < n` reads `k_ctx`/`v_ctx` at wrapped index `(ctx_start + key) mod cap`; otherwise it reads `kb`/`vb` at `key - n`.
- QK is `simdgroup_multiply_accumulate` in `half` with `float` accumulators; scores are scaled by `qscale = rsqrt(128.0f) * LOG2E`.
- Visibility: `diff = (n + row) - key`; visible when `diff >= 0 && diff < window` (causal). Masked elements get `-INFINITY`.
- Online softmax uses `fast::exp2`, `row_max` updated per tile, `factor = fast::exp2(row_max - new_max)`, `row_sum = row_sum * factor + tile_sum`; probabilities are converted to `half` before the PV multiply. PV accumulates into `float` 8x8 fragments, rescaled by `factor` per tile.
- Single-pass output: `bfloat(has_s ? acc / row_sum : 0.0f)`, where `has_s = row_sum > 0`. Split output: raw `acc` values plus `ml[at*2] = row_max`, `ml[at*2 + 1] = row_sum` written by `fn == 0`.
- The file header states exact 0-ULP equivalence with `msv_q4dflash2_attn_part` and the single-pass fast path.

## Tests

- `dflash2: planAttnSplits matches v1 computeSplitsAndKps across small and full windows` in `groups/dflash2/src/dispatch.zig`.
- `dflash2: fail-closed domain, alignment, and alias checks` in `groups/dflash2/src/dispatch.zig` (covers `validateAttnPart` and `validateAttnPartSp`).
- `gpu-pr15-dflash2-verify-parity: 0-ULP + oracles + 21 sentinel GPU mutants across all 4 families` and `gpu-pr15-dflash2-verify-abba: ...` in `tests/gpu_pr15_dflash2_verify_gate.zig`.
- `gpu-dflash2-kgdag-parity: 0-ULP + f64 SDPA oracle + 12 sentinel GPU mutants across Family C (DFlash2)` and `gpu-dflash2-kgdag-abba: ...` in the same file.

## Limits

- `q_len` must be `1..8` (`SUPPORTED_ATTN_MAX_Q_LEN`); `cap` must be positive; `is_causal` must be true. A non-causal spec or `q_len > 8` is refused.
- Split mode requires `splits >= 1` (`splits == 0` returns `error.InvalidSplits`); single-pass requires `splits == 1`.
- Buffers must hold at least the recorded elements: `q` `HQ * Q_LEN * 128`, `kb`/`vb` `HKV * Q_LEN * 128`, `k_ctx`/`v_ctx` `HKV * cap * 128`, `meta` 5, `part` `splits * Q_LEN * HQ * 128`, `ml` `splits * Q_LEN * HQ * 2` (all count in elements of their dtype). `kb`, `vb`, `k_ctx`, `v_ctx` must be 8-byte aligned, `q` 2-byte aligned, `meta` 4-byte aligned; outputs must not alias inputs.
- Only `D = 128`, `HQ = 16`, `HKV = 2` are supported.
- Only causal windowed attention; sliding-window masking assumes `window > 0`.
