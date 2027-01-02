# dflash2_kv_norm_rope_core

`Dflash2KvNormRopeCore` is the DFlash2 context KV normalization and rotary-position core. For a packed KV tensor `kv [b_len, 512]` (two KV heads, `D = 128`, each followed by its V head), it RMS-normalizes each K head with `k_norm`, applies rotary position embedding at `pos = pos_arr[0] + t`, and copies the V heads straight through, writing `k_out` and `v_out` each as `[HKV, b_len, 128]` BF16. It is used for the `msv_q4dflash2_kv_norm_rope` step.

## Graph

Built from the KGDAG. The graph `dflash2_kv_norm_rope_bf16` in `groups/dflash2/src/graphs.zig` is `MapCore` kind with `Dflash2KvNormRopeLoader` in the `in` slot and `Dflash2KvNormRopeStore` in the `store` slot, both defined in this file.

```mermaid
flowchart LR
  subgraph G["graph dflash2_kv_norm_rope_bf16"]
    act["in slot<br/>Dflash2KvNormRopeLoader"]
    core["MapCore kind<br/>Dflash2KvNormRopeCore"]
    st["store slot<br/>Dflash2KvNormRopeStore"]
    act --> core
    core --> st
  end
  kv["kv bf16 [b_len, 512]"] --> act
  kn["k_norm bf16 [128]"] --> act
  pa["pos_arr i32[2]"] --> act
  st --> ko["k_out bf16 [2, b_len, 128]"]
  st --> vo["v_out bf16 [2, b_len, 128]"]
```

The loader and store have per-element `apply` fallbacks (`ctx.qs__op_kv[row_idx * 512 + col_idx]` and `ctx.qs__op_k_out[row_idx * 128 + col_idx]`), but `Dflash2KvNormRopeCore` does not call them: it reads `b.qs__op_kv`, `k_norm`, `pos_arr` and writes `b.qs__op_k_out`, `v_out` directly, using the node types only to satisfy the graph model.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `kv` | bfloat16 | `[b_len, 512]` | Row-major; per token `[K head 0 (128), K head 1 (128), V head 0 (128), V head 1 (128)]`. |
| `k_norm` | bfloat16 | `[128]` | The RMSNorm weight for one K head. |
| `pos_arr` | int32 | `[2]` | `pos_arr[0]` = base position, `pos_arr[1]` = `b_len`. |
| `k_out` | bfloat16 | `[2, b_len, 128]` | Row-contiguous, must not alias inputs or `v_out`. |
| `v_out` | bfloat16 | `[2, b_len, 128]` | Row-contiguous, must not alias inputs or `k_out`. |

`Params` is `KvNormRopeParams` with `eps_bits` and `log2_theta_bits` (u32 bitcasts of `f32`, 8 bytes). The dispatcher computes `log2_theta = std.math.log2(rope_theta)` and checks `eps` finite and `>= 0`, `rope_theta` finite and `> 0`, and `b_len > 0`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `is_direct_tensor = true`, `uses_tgp_staging = false`, `apply(bf16)` | `groups/dflash2/src/graphs.zig` (`graph_dflash2_kv_norm_rope_bf16`); struct in this file |
| `store` | `is_direct_tensor = true`, `uses_tgp_staging = false`, `apply(bf16, ctx)` | Same files |

Slot contracts are in `makeSimpleMapGraph` in `groups/dflash2/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = 128, k = 512 }` (`k = 2 * HKV * HEAD_DIM`), `in` pair BF16 to BF16, `store` pair BF16 to BF16.

## Dispatch

- Grid: `(1, b_len, 4)` threadgroups; block Z `gh` selects one of the four 128-wide sections: `0`, `1` are K heads `0`, `1`; `2`, `3` are V heads `0`, `1`.
- Threadgroup: `(32, 1, 1)`: one simdgroup (32 lanes) per `(t, gh)`.
- Threadgroup memory: 0 bytes.
- Template arguments: none; `HKV = 2`, `D = 128`, `HALF = 64` are constants in the core.
- Chips: Metal 4.0 (`metal_simdgroup`); `METAL_ONLY_BACKEND`; dispatcher requires SIMD width 32 and threadgroup limit `>= 32`.
- Zig dispatch: `encodeKvNormRopeWithPso` in `groups/dflash2/src/dispatch.zig`, after `validateKvNormRope`.

## Exactness

- Math mode: `mlx_safe` for the served row.
- V heads (`gh >= HKV`): `dst[i] = in_row[i]` for `i = lane, lane + 32, ... < 128`, a plain copy.
- K heads (exact 0-ULP match to MLX 0.33.0 `rms_single_row<bfloat, 4>` + `rope_impl<bfloat>`, qwen4 #388): `ss = simd_sum` of `float(in_row[4 * lane + k])^2` over `k = 0..3`; `inv = precise::rsqrt(ss / 128.0f + eps)`.
- For `i = lane` (`0..63` in steps of 32): `a = float(k_norm[i] * bfloat(float(in_row[i]) * inv))`, `bv = float(k_norm[i + 64] * bfloat(float(in_row[i + 64]) * inv))`, `freq = exp2(-(float(i) / 64.0f) * log2_theta)`, `ang = float(pos) * freq`, `ca = fast::cos(ang)`, `sa = fast::sin(ang)`; writes `dst[i] = bfloat(a * ca - bv * sa)` and `dst[i + 64] = bfloat(a * sa + bv * ca)`.
- `pos = pos_arr[0] + t` (or `meta.w` for the pooled ring store).

## Tests

- `gpu-df2-rope-reference-parity` in `tests/gpu_df2_rope_reference.zig`: 0-ULP parity against MLX 0.33.0 `rmsbfloat16` + `rope_bfloat16` across contiguous, ring, pooled ring, solo QKV, and ragged QKV bundles plus hard values and per-step GPU mutants.
- `gpu-pr15-dflash2-verify-parity` in `tests/gpu_pr15_dflash2_verify_gate.zig`.
- No host unit test found in `groups/dflash2/src/dispatch.zig` for `validateKvNormRope` (the test there covers `validateDynConv` and the other validators).
- `gpu-dflash2-kgdag-parity: ...` and `gpu-dflash2-kgdag-abba: ...` in the same file.

## Limits

- Fixed shapes: `HKV = 2`, `D = 128`; `kv` must hold `b_len * 512` BF16 elements, `k_norm` `128`, `pos_arr` two int32 (`pos_arr[1]` is read as `b_len` by the core).
- `b_len == 0`, non-finite or negative `eps`, or non-finite or non-positive `rope_theta` are refused with `error.InvalidShape`.
- `kv`, `k_norm`, `k_out`, `v_out` must be 2-byte aligned and `pos_arr` 4-byte aligned; `k_out` and `v_out` must not alias any input or each other.
- Outputs are always bfloat16; no other dtype is produced.
- Metal only; this graph is dispatched with a caller-supplied pipeline by `encodeKvNormRopeWithPso` (there is no `encodeKvNormRope` that compiles a pipeline).
