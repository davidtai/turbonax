# quant_h256_hooks

`quant_h256_hooks.qkh.hpp` is a header of composable KGDAG hooks and loaders, not a kernel with its own launch. All radix-2 FWHT butterfly stages and symmetric INT8 packing delegate to the single owner `fwht_butterfly.qkh.hpp`. It supplies:
- Rotation hooks: `QuantFwht256FixedKHook` (`K = 512, 1024, 2048`), `QuantFwht256RuntimeKHook`, `QuantFwht64RuntimeKHook` (`H = 64, RR = 2`), and identity hooks `QuantIdentityRuntimeKHook` (`RR = 8`) / `QuantIdentityR2RuntimeKHook` (`RR = 2`).
- Input loaders: `QuantBf16Vec8Loader`, `QuantF32Vec8Loader`, `QuantBf16Vec2Loader`, `QuantF32Vec2Loader`.
- Output stores: `RotOut{Bf16,F16,F32}Store` (`store8` and `store2`), `QuantBlockMajorStore`, `QuantBlockMajorRot{Bf16,F32}Store`, `QuantRowMajorStore`, `QuantRowRfStore`, `QuantRowRfRot{Bf16,F32}Store`, and `QuantSmallMRfStore`.

## Graph

Built from the KGDAG. The header supplies nodes for the eight graphs in `groups/quant/src/graphs.zig`. The example shows the `in` chain: the `in` slot holds `QuantBf16Vec8Loader` with the FWHT hook as its epilogue, and the `store` slot holds one store struct. In `quant_hint8_rot_bf16` those are `QuantFwht256K2048Hook` and `RotOutBf16Store`.

```mermaid
flowchart LR
  subgraph G["graph quant_hint8_rot_bf16"]
    act["in slot<br/>QuantBf16Vec8Loader<br/>(epilogue QuantFwht256K2048Hook)"]
    core["MapCore kind<br/>Hint8RotCore"]
    st["store slot<br/>RotOutBf16Store"]
    act --> core
    core --> st
  end
  x["x bf16 [M, K]"] --> act
  st --> xr["x_rot bf16 [M, K]"]
```

| Core (file) | `in` node (loader + FWHT hook) | `store` node |
|---|---|---|
| `Hint8RotCore` (`hint8_rot_core.qkh.hpp`) | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` | `RotOutBf16Store`, `RotOutF16Store`, `RotOutF32Store` |
| `QuantB256R1Core` (`quant_b256_core.qkh.hpp`) | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` or `QuantFwht256K1024Hook` | `QuantBlockMajorStore` |
| `QuantB256FastCore` | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` | `QuantBlockMajorStore` |
| `QuantSmallMB256Core` | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` | `QuantRowMajorStore` |
| `QuantMoeRot256Fast2Core` | `QuantBf16Vec8Loader` + `QuantFwht256K512Hook` | `QuantBlockMajorStore` |

## Inputs and outputs

| Part | Buffers touched | Type | Shape | Layout |
|---|---|---|---|---|
| `QuantBf16Vec8Loader` | `x` | bfloat16 | `[M, K]` | Row-contiguous, 16-byte aligned; `uint4` load of 8 elements. |
| `QuantFwht256K*Hook` | none | - | - | Constant LUT sign mask and in-register transform. |
| `RotOut*Store` | `x_rot` | bfloat16, float16 or float32 | `[M, K]` | Row-contiguous, 16-byte aligned. |
| `QuantBlockMajorStore` | `q`, `s` | int8, float32 | `q [M, K]`, `s [K/256, M]` | `q` row-contiguous 8-byte aligned; `s` block-major. |
| `QuantRowMajorStore` | `q`, `s` | int8, float32 | `q [M, K]`, `s [M, K/256]` | `q` row-contiguous 8-byte aligned; `s` row-major. |

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A loader with `load_raw(b, row_off, col_off)` returning `uint4`, `unpack_raw(raw, v0..v7)`, `load8`, `apply`; chained to an epilogue hook with `kDim`, `kNumBlocks`, `sign_mask8_for`, `apply_sign_mask8`, `fwht256_unscaled`, `fwht256_scaled`, `apply` | `groups/quant/src/graphs.zig` (`makeFwhtFixedKNode`, `makeLoaderFixedKNode`, `node_fwht256_*`, `node_in_bf16_*`) |
| `store` | A rotation store with `store8(b, row_off, col_off, v0..v7)`, or a quant store with `store_q8(b, row_off, col_off, inv, v0..v7)` and `store_scale(b, seg, m, m_rows, n_blocks, sv)` | `groups/quant/src/graphs.zig` (`makeRotOutStoreNode`, `makeQuantStoreNode`, `node_store_*`) |

Slot contracts are in `makeMapSlots` in `groups/quant/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`.

## Dispatch

None for this header. It contributes static methods that the cores inline; grid, threadgroup size and threadgroup memory come from the calling graph (`encodeHint8Rot`, `encodeQuantB256`, `encodeQuantSmallMB256` in `groups/quant/src/`).

| Item | Value |
|---|---|
| Grid | Set by the calling core. |
| Threadgroup | Must be 32-lane simdgroups: 128 threads for `Hint8RotCore`, 256 for the block-major quant cores, 32 for `QuantSmallMB256Core`. |
| Threadgroup memory | None (`smem_bytes() == 0` in every calling core). |
| Template arguments | `K_DIM` on `QuantFwht256FixedKHook` (`512`, `1024` or `2048`) via the `K*Hook` aliases. |
| Chips | Metal 4.0 (`__METAL_VERSION__ >= 400`) for the vector methods; the `apply` fallbacks compile for any target. |
| Zig dispatcher | None here; the calling cores' dispatchers in `groups/quant/src/`. |

## Exactness

- Math mode: `mlx_safe` for the served graphs; the header sets none.
- `QuantFwht256FixedKHook::apply(v, ctx)` returns `v * tnx_splitmix_sign((size_t)ctx.col_idx)`; the vector path applies the same signs with `sign_mask8_for(col_off)` and bitwise sign XOR.
- `fwht256_unscaled` is 3 in-register butterfly stages (`bit = 1, 2, 4`) then 5 `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`); in shuffle stage `lb`, a lane computes `v + o` when `(lane & lb) == 0`, else `o - v`.
- `fwht256_scaled` multiplies every output by `as_type<float>(0x3D800000u)` (0.0625).
- `QuantBlockMajorStore::store_q8` and `QuantRowMajorStore::store_q8` write the same codes (`char(metal::clamp(metal::rint(v * inv), -127.0f, 127.0f))`). They differ only in `store_scale`: `s[seg * m_rows + m]` for block-major versus `s[m * n_blocks + seg]` for row-major.
- `RotOutBf16Store::apply` converts via `qs_f32_to_bf16_rne`; `store8` writes four `bfloat` pairs; `RotOutF16Store::store8` writes two `half4`; `RotOutF32Store::store8` writes two `float4`.
- The file header states the transform and stores are 0-ULP identical to `src/w8a8/w8a8_quant.metal`, `src/w8a8/hint8_gemv.metal`, `src/w8a8/hint8_nax_narrow.metal` and `src/w8a8/hint8_moe_fused.metal`.

## Tests

The header has no direct unit test; it is tested through the five cores:

- `quant/hint8_rot: single-owner Domain min/max/one-past, served K, alignment, and aliasing` in `groups/quant/src/hint8_rot.zig`.
- `quant/quant_b256: single-owner domains (min/max/one-past, served K, scales, alignment)` in `groups/quant/src/quant_b256.zig`.
- `quant/graphs: all 7 graphs validate comptime ABI layout` in `groups/quant/src/graphs.zig`.
- `gpu-quant-parity: ...` and `gpu-quant-abba: ...` in `tests/gpu_quant_gate.zig`, including zero-row `FLOOR_S` edge rows and GPU mutants.

## Limits

- `QuantFwht256FixedKHook` static-asserts `256 <= K <= 16384` and `K % 256 == 0`; only the three aliases `K = 512`, `1024`, `2048` exist in the graphs.
- The vector methods are inside `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400`.
- `1024 / 2048` hooks are used only with `QuantBf16Vec8Loader`; `QuantFwht256K512Hook` is used only by `QuantMoeRot256Fast2Core`.
- The transforms need 32-lane simdgroups.
- The stores write 8 elements at a time; `col_off` must be a multiple of 8, which holds because `col_off = seg * 256 + lane * 8`.
