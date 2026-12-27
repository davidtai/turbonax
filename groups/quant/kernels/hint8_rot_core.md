# hint8_rot_core

`Hint8RotCore` is the signed FWHT (Fast Walsh-Hadamard Transform) rotation core supporting both `H = 256` (`RR = 8`, 8 floats/lane) and `H = 64` (`RR = 2`, 2 floats/lane) in one parameterized body over `RR = RotT::kRr`. It reads a BF16 row `x [M, K]`, applies the SplitMix64 sign pattern, runs an `H`-point radix-2 FWHT via `fwht_butterfly.qkh.hpp`, scales by `1/sqrt(H)`, and writes `x_rot [M, K]` as BF16, F16 or F32. It covers served `K = 2048` (`L5`, `L90`, `L194`), runtime-K `H = 256` (`quant_hint8_rot_generic_*`), and runtime-K `H = 64` (`quant_hint8_rot_h64_*`, Inkling 2).

## Graph

Built from the KGDAG. The root is a `MapCore` kind graph in `groups/quant/src/graphs.zig` with slots `in` and `store`. The example below is `quant_hint8_rot_bf16`. Its siblings `quant_hint8_rot_f16` and `quant_hint8_rot_f32` use the same `in` node and store to F16 or F32.

```mermaid
flowchart LR
  subgraph G["graph quant_hint8_rot_bf16"]
    act["in slot<br/>QuantBf16Vec8Loader<br/>(epilogue QuantFwht256K2048Hook)"]
    core["MapCore kind<br/>Hint8RotCore"]
    st["store slot<br/>RotOutBf16Store"]
    act --> core
    core --> st
  end
  x["x bf16 [M, 2048]"] --> act
  st --> xr["x_rot bf16/f16/f32 [M, 2048]"]
```

In `graphs.zig` the `in` node is a chain: the loader `QuantBf16Vec8Loader` and the FWHT epilogue hook `QuantFwht256K2048Hook`. `Hint8RotCore` unwraps the chain (`qs_hint8_rot_unwrap_in`): `loader_t` is `QuantBf16Vec8Loader` and `rot_t` is the epilogue hook, from which it reads `RotT::kDim = 2048` and `RotT::kNumBlocks = 8`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[M, K]` | Row-contiguous, 16-byte aligned; read as `uint4` (8 BF16 elements). |
| `x_rot` | bfloat16, float16 or float32 | `[M, K]` | Row-contiguous, 16-byte aligned, must not alias `x`. |

`Params` is `QuantParams` with `m_rows` (u32, 4 bytes). `x_rot` dtype must match the store node: `RotOutBf16Store`, `RotOutF16Store` or `RotOutF32Store`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A struct with `load8(b, row_off, col_off, v0..v7)` or `load_raw` + `unpack_raw`, and an epilogue hook with `kDim`, `kNumBlocks`, `sign_mask8_for`, `apply_sign_mask8`, `fwht256_unscaled`, `fwht256_scaled` | `groups/quant/src/graphs.zig` (`makeLoaderFixedKNode`, `node_in_bf16_*`); hooks in `groups/quant/kernels/quant_h256_hooks.qkh.hpp` |
| `store` | A struct with `store8(b, row_off, col_off, v0..v7)` and `apply` for the elementwise fallback | `groups/quant/src/graphs.zig` (`makeRotOutStoreNode`, `node_store_rot_bf16`, `node_store_rot_f16`, `node_store_rot_f32`) |

Slot contracts are in `makeMapSlots` in `groups/quant/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`, `in` type pair BF16 to F32, `store` pair F32 to the output dtype.

## Dispatch

- Grid: `(ceil(N_BLOCKS / 4), M, 1)` threadgroups, where `N_BLOCKS = K / 256`. A threadgroup covers up to 4 segments of 256 elements, one per simdgroup.
- Threadgroup: `ROT_TG_THREADS = 4 * 32 = 128` threads.
- Threadgroup memory: 0 bytes (`smem_bytes()` returns 0).
- Template arguments: the compile-time `K` comes from the FWHT epilogue hook's `kDim` (`QuantFwht256K2048Hook`, `K = 2048`); output dtype is selected by the graph id.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`); `METAL_ONLY_BACKEND`; requires SIMD width 32 and threadgroup limit `>= 128`.
- Zig dispatch: `encodeHint8Rot` in `groups/quant/src/hint8_rot.zig`, which validates `HINT8_ROT_CONTRACT` and picks the graph from `x_rot` dtype (`.bfloat16`, `.float16`, `.float32`).

## Exactness

- Math mode: `mlx_safe` for the served rows (and the default for unserved helper graphs).
- Each lane loads 8 elements at `col_off = seg * 256 + lane * 8`; `sign_mask8_for(col_off)` gives one sign bit per element from `tnx_sign_mask8_lut`. Signs are applied by XOR of the float sign bit (`as_type<uint>(v) ^ ((mask >> i & 1) << 31)`), which equals multiplying by `tnx_splitmix_sign(col_idx)`.
- `fwht256_scaled` runs 3 in-register butterfly stages (`bit = 1, 2, 4`) and 5 `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`), each in F32, then multiplies each value by `as_type<float>(0x3D800000) = 0.0625f`.
- Stores: `RotOutBf16Store` writes `bfloat(v)`, `RotOutF16Store` writes `half(v)`, `RotOutF32Store` writes `float4` directly. `apply` for BF16 uses `qs_f32_to_bf16_rne`.
- The file header states exact 0-ULP equivalence with `src/w8a8/hint8_gemv.metal` (`HINT8_STEP == 1`, `tnx_hint8_rot_bf16`, `H_BLK = 256`, `INVB = 0x3D800000`, `OT = bfloat16 | float16 | float32`).

## Tests

- `quant/hint8_rot: single-owner Domain min/max/one-past, served K, alignment, and aliasing` in `groups/quant/src/hint8_rot.zig`.
- `quant/graphs: all 7 graphs validate comptime ABI layout` in `groups/quant/src/graphs.zig`.
- `gpu-quant-parity: all 8 served quant/rot rows 0-ULP + edges + f64 oracle + GPU mutants` and `gpu-quant-abba: all 8 served quant/rot rows 0-ULP + count-weighted A/B/B/A speed gate` in `tests/gpu_quant_gate.zig`.

## Limits

- `K` must be `2048` (`Domain.allowed_ks = &.{2048}`); other lengths such as 256, 1024 or 4096 are refused.
- `M` must be `1 .. 2,097,151` (`maxInt(u32) / 2048`).
- `x` and `x_rot` are 2-D, same shape, row-contiguous, each 16-byte aligned at its byte offset.
- `x_rot` must not share a buffer with `x`.
- Output dtype must be BF16, F16 or F32; INT8 and others return `error.UnsupportedDType`.
- The lanes must be a 32-lane simdgroup; the shuffle stages and `col_off` layout depend on it.
