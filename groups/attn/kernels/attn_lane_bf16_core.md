# attn_lane_bf16_core

Composable Apple Metal 4.0 NAX BF16 split-KV row-exact lane attention cores (`D = 256`, `CK = 512`, `TK = 64`), ported from `src/attention/lane_attn_{partial,tail,merge}.metal` (TensorFold MIT). Three cores form the pipeline:

1. `AttnLanePartialBf16Core`: walks committed whole 64-key tiles `[0, PT)` across 512-key chunks (`0 B` SMEM, `QS_METAL_MIN_U16_ATTRS`).
2. `AttnLaneTailBf16Core`: walks remaining committed keys and chain/tree speculative path rows from `PT` using `AttnTreePathResolverHook` (`18,432 B` SMEM, hoisted register `qT` and `S` with zero mixed device/threadgroup `matmul2d` operands).
3. `AttnLaneMergeBf16Core`: merges finished prefix chunks then tail chunks in chunk order (`0 B` SMEM, finalized via `QsSplitAttnRule::finish`: `o[i] / l` on finite active rows, `0` when all chunks are empty, `NaN` when poisoned).

## Graph

Graphs: `attn_lane_partial_d256_bf16`, `attn_lane_tail_d256_bf16`, `attn_lane_merge_d256_bf16` (`groups/attn/src/graphs.zig`).

```mermaid
flowchart LR
  subgraph P["graph attn_lane_partial_d256_bf16"]
    p_in["in slot<br/>AttnNaxTilePrologue -> AttnLanePartialLoaderD256"]
    p_c["AttnLanePartialBf16Core<br/>MapCore (0 B SMEM, minimal_u16)"]
    p_st["store slot<br/>AttnLanePartialStore"]
    p_in --> p_c --> p_st
  end
  subgraph T["graph attn_lane_tail_d256_bf16"]
    t_in["in slot<br/>AttnNaxTilePrologue -> AttnLaneTailLoaderD256 -> AttnTreePathResolverHook"]
    t_c["AttnLaneTailBf16Core<br/>MapCore (18,432 B SMEM, hoisted qT)"]
    t_st["store slot<br/>AttnLanePartialStore"]
    t_in --> t_c --> t_st
  end
  subgraph M["graph attn_lane_merge_d256_bf16"]
    m_in["in slot<br/>AttnLaneMergeD256Loader"]
    m_c["AttnLaneMergeBf16Core<br/>MapCore (0 B SMEM)"]
    m_st["store slot<br/>AttnLaneMergeBf16Store"]
    m_in --> m_c --> m_st
  end
  qkv["q, k, v bf16"] --> p_in
  qkv --> t_in
  tree["paths, depths i32"] --> t_in
  p_st -->|"POA, PMA, PLA"| t_in
  p_st -->|"POA, PMA, PLA"| m_in
  t_st -->|"POB, PMB, PLB"| m_in
  m_st --> out["out bf16 [1, H, W, 256]"]
```

## Dispatch & Exactness

- `LanePlan.init(h, hkv, w, total_keys, max_depth)` in `groups/attn/src/lane_attn.zig` is the single owner of `p`, `pt`, `ca`, `ncb`, `sga`, `rp`, `sg`, `maxd`.
- Partial: grid `(hkv, ca, ceilDiv(sga, sg))`, TG `(sg * 32, 1, 1)`.
- Tail: grid `(hkv, ncb, w)`, TG `(128, 1, 1)` (`TSG = 4`).
- Merge: grid `(hkv, w * gqa, 1)`, TG `(32, 1, 1)`.
- Math mode: `.mlx_safe`. 0-ULP bit-identical to v1 `msv_lane_attn_{partial,tail,merge}` on finite active rows (both chains and verify trees); non-finite and all-empty heads follow `QsSplitAttnRule` (`0` when all chunks are empty vs v1's `0/0 = NaN`, `NaN` when any visible split is poisoned or has a non-finite query); zero stack allocas.
