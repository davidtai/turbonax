# quant_b256_core

`quant_b256_core.qkh.hpp` holds five related symmetric INT8 quantization cores built on a single shared arithmetic helper (`quant_b256_detail::transform_and_quant_b256` + `quant_b256_block`) and the single-owner butterfly header `fwht_butterfly.qkh.hpp`:

- `QuantB256R1Core`: one row per threadgroup, block-major scales `s [K/256, M]`, compile-time `K in {1024, 2048}` (served L127/L782) plus runtime-K `fn_const_params` (`H in {0, 256}`, `bf16`/`f32`, optional `x_rot` BF16/F32).
- `QuantB256FastCore`: eight rows per threadgroup with a pipelined next-row load, block-major scales, compile-time `K = 2048` (served L128) plus runtime-K `fn_const_params` and optional `x_rot` BF16/F32.
- `QuantSmallMB256Core`: one simdgroup per (block, row), row-major scales `s [M, K/256]`, `M <= 64`, compile-time `K = 2048` (served L191) plus runtime-K `fn_const_params` (`K <= 16384`).
- `QuantMoeRot256Fast2Core`: 64 rows per threadgroup (8 simdgroups x 8 rows), block-major scales, `K = 512` (served L149).
- `QuantB256GenericCore`: 4 simdgroups/TG runtime-K helper with configurable `floor_s`.
- `QuantRowRfCore`: single-pass register-buffered (`static_for` over `RfRegSlot<RR>`, 0 stack allocas up to `K = 16384`) row-scaled (`B = 0`, `s [M]`) core serving both `w8a8_quant` (`NSG = 8`, `H in {0, 64, 256}`, `bf16`/`f32`, optional `x_rot` BF16/F32) and `SmallMRf` (`NSG = min(K / 256, 16)`, `H = 256`, `bf16`, `M <= 64`).

## Graph

Built from the KGDAG. All four cores are `MapCore` kind graphs in `groups/quant/src/graphs.zig`. The example below is `quant_b256_k2048_bf16` (`QuantB256R1Core`).

```mermaid
flowchart LR
  subgraph G["graph quant_b256_k2048_bf16"]
    act["in slot<br/>QuantBf16Vec8Loader<br/>(epilogue QuantFwht256K2048Hook)"]
    core["MapCore kind<br/>QuantB256R1Core"]
    st["store slot<br/>QuantBlockMajorStore"]
    act --> core
    core --> st
  end
  x["x bf16 [M, K]"] --> act
  st --> q["q i8 [M, K]"]
  st --> s["s f32 [K/256, M]"]
```

The other graphs and their nodes:

| Graph | Core | `in` node (loader + FWHT hook `K`) | `store` node |
|---|---|---|---|
| `quant_b256_k2048_bf16` | `QuantB256R1Core` | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` | `QuantBlockMajorStore` |
| `quant_b256_k1024_bf16` | `QuantB256R1Core` | `QuantBf16Vec8Loader` + `QuantFwht256K1024Hook` | `QuantBlockMajorStore` |
| `quant_b256_fast_bf16` | `QuantB256FastCore` | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` | `QuantBlockMajorStore` |
| `quant_smallm_b256_bf16` | `QuantSmallMB256Core` | `QuantBf16Vec8Loader` + `QuantFwht256K2048Hook` | `QuantRowMajorStore` |
| `quant_moe_rot256_fast2_bf16` | `QuantMoeRot256Fast2Core` | `QuantBf16Vec8Loader` + `QuantFwht256K512Hook` | `QuantBlockMajorStore` |

Each core unwraps the `in` chain (`qs_quant_b256_unwrap_in`): `loader_t` is `QuantBf16Vec8Loader` and `rot_t` is the FWHT hook, which provides compile-time `kDim` and `kNumBlocks = kDim / 256`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[M, K]` | Row-contiguous, 16-byte aligned; read as `uint4` (8 BF16 elements). |
| `q` | int8 | `[M, K]` | Row-contiguous, 8-byte aligned; written as `uint2` (8 int8 elements). |
| `s` | float32 | `[K/256, M]` block-major or `[M, K/256]` row-major | Row-contiguous; must not alias `x` or `q`. |

`Params` is `QuantParams` with `m_rows` (u32, 4 bytes).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A struct with `load8` or `load_raw` + `unpack_raw`, and an FWHT hook with `kDim`, `kNumBlocks`, `sign_mask8_for`, `apply_sign_mask8`, `fwht256_unscaled`, `fwht256_scaled` | `groups/quant/src/graphs.zig` (`makeLoaderFixedKNode`, `node_in_bf16_k512`, `node_in_bf16_k1024`, `node_in_bf16_k2048`); hooks in `groups/quant/kernels/quant_h256_hooks.qkh.hpp` |
| `store` | A struct with `store_q8(b, row_off, col_off, inv, v0..v7)` and `store_scale(b, seg, m, m_rows, n_blocks, sv)` | `groups/quant/src/graphs.zig` (`makeQuantStoreNode`, `node_store_quant_bm`, `node_store_quant_rm`) |

Slot contracts are in `makeMapSlots` in `groups/quant/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`, `in` pair BF16 to F32, `store` pair F32 to INT8.

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `QuantB256R1Core` | `(M, ceil(N_BLOCKS / 8), 1)` | 256 (`QUANT_TG_THREADS = 8 * 32`) | 0 bytes |
| `QuantB256FastCore` | `(ceil(M / 8), ceil(N_BLOCKS / 8), 1)` | 256 | 0 bytes |
| `QuantSmallMB256Core` | `(N_BLOCKS, M, 1)` | 32 (`QUANT_SMALLM_TG_THREADS`) | 0 bytes |
| `QuantMoeRot256Fast2Core` | `(ceil(M / 64), N_BLOCKS, 1)` | 256 | 0 bytes |
| `QuantRowRfCore` (`w8a8_quant B=0`) | `(M, 1, 1)` | 256 (`8 * 32`) | 32 bytes (`red[8]`) |
| `QuantRowRfCore` (`SmallMRf`) | `(M, 1, 1)` | `min(K/256, 16) * 32` | 64 bytes (`red[16]`) |

- `N_BLOCKS = K / 256`; `QUANT_NSG = 8`, `QUANT_FAST_RPT = 8`, `MOE_ROT_QUANT_RPS = 8`, `MOE_ROT_QUANT_TG_ROWS = 64` are constants in `groups/quant/src/graphs.zig` checked at comptime against the cores.
- Template arguments: compile-time `K` from the FWHT hook (`512`, `1024` or `2048`); `FLOOR_S = 1e-20f` is fixed in each core.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`), `METAL_ONLY_BACKEND`; dispatcher requires SIMD width 32 and threadgroup limit at least the core's threadgroup size.
- Zig dispatch: `encodeQuantB256` and `encodeQuantSmallMB256` in `groups/quant/src/quant_b256.zig`, through `QUANT_B256_CONTRACT` and `QUANT_SMALLM_B256_CONTRACT`. `encodeQuantB256` resolves `variant`: `.auto` picks `.fast` when `K == 2048` and `M >= 2048` (`FAST_M_THRESHOLD`, `>= 256` TGs), `.r1` for other `K in {1024, 2048}`, `.moe_fast2` when `K == 512` and `M >= 8192` (`MOE_FAST2_M_THRESHOLD`, `>= 256` TGs), and `.generic` otherwise (including any custom `floor_s != 1e-20`). Explicit `.r1`/`.fast`/`.moe_fast2`/`.generic` callers bypass `.auto`.

## Exactness

- Math mode: `mlx_safe` for all served rows (and the default for unserved helper graphs).
- Each lane handles 8 elements at `col_off = seg * 256 + lane * 8`. Signs come from `tnx_sign_mask8_lut(col_off)` applied as float sign-bit XOR; `fwht256_unscaled` does 3 local butterfly stages and 5 `simd_shuffle_xor` stages with no scaling.
- `a = qs_simd_absmax_f32(absmax8_bits(v0..v7)) * 0.0625f`; `sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), 1e-20f)`; `inv = metal::precise::divide(0.0625f, sv)`.
- Non-finite input: the maximum and the floor are taken on the bits as `uint`, where NaN sorts above Inf and Inf above every finite value. So a block (or a row for `QuantRowRfCore`) with a NaN gets a NaN scale, and one with an Inf gets an Inf or NaN scale. v1 gave such a NaN block the floor. Finite blocks have v1's bits.
- `floor_s` must be a positive normal number; the contract refuses 0, negative, subnormal and non-finite floors.
- Codes: `char(metal::clamp(metal::rint(v_i * inv), -127.0f, 127.0f))` for each of the 8 values; scales are the `sv` of that block.
- `QuantB256FastCore` stores `sv` for its 8 rows through lane `r` (`if (lane == r) sv_lanes = sv`) and writes `n_valid = min(8, m_rows - m_base)` scales from lanes below `n_valid`. `QuantMoeRot256Fast2Core` uses the same 8-rows-per-simdgroup idea with `sgi` choosing the 8-row group and no cross-lane scale gather (lane 0 writes each scale).
- `QuantSmallMB256Core` uses `simd_max` across the single 32-lane simdgroup; it has no `sgi` component and all lanes compute the same segment.
- `R1`, `Fast`, `SmallM`, and `MoeRot256Fast2` use `kFoldScale = true` (`fwht256_unscaled` + `a * 0.0625f` + `precise::divide(0.0625f, sv)`), matching `w8a8_quant.metal` and `w8a8_block_f64` 0-ULP. `QuantB256GenericCore` uses `kFoldScale = false` (multiplies by `0.0625f` before `absmax8_bits` and divides `1.0f / sv`) so extreme runtime `floor_s` values stay exact without subnormal underflow in `0.0625f / sv`.

## Tests

- `quant/quant_b256: single-owner domains (min/max/one-past, served K, scales, alignment)` in `groups/quant/src/quant_b256.zig`.
- `quant/graphs: all 7 graphs validate comptime ABI layout` in `groups/quant/src/graphs.zig`.
- `gpu-quant-parity: all 8 served quant/rot rows 0-ULP + edges + f64 oracle + GPU mutants` and `gpu-quant-abba: ...` in `tests/gpu_quant_gate.zig`. Edge rows include `QuantB256R1` at `M = 1, K = 1024` with a zero row, `QuantB256Fast` at `M = 9` and `M = 513, K = 2048`, and the small-M and MoE rows.

## Limits

- Domains from `quant_b256.zig`: `R1_DOMAIN` `K in {1024, 2048}`, `M` up to `maxInt(u32) / 2048`; `FAST_DOMAIN` `K = 2048`, same `M` cap; `MOE_FAST2_DOMAIN` `K = 512`, `M` up to `maxInt(u32) / 512`; `SMALLM_DOMAIN` `K = 2048`, `M <= 64`.
- The block-major contract requires `s [K/256, M]`; the small-M contract requires `s [M, K/256]`. Either is refused with the wrong shape.
- `x` must be 16-byte aligned and `q` 8-byte aligned at their byte offsets; outputs must not alias any input.
- `QuantB256FastCore` and `QuantMoeRot256Fast2Core` tail rows past `m_rows` are skipped by row bounds checks; `QuantMoeRot256Fast2Core` starts one `uint4` load only when `row + 1 < m_rows`.
- The lanes must be 32-lane simdgroups; the FWHT shuffle stages depend on it. Metal only.
