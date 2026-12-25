# nax_bf16_embed_gather_core

`MlxAffineEmbedGatherCore` is the row-selective MLX affine embedding gather core. Given an index vector `tokens [M]`, a quantized embedding table (`w_q`, `w_scales`, `w_biases`), and an output `out [M, K]`, it reads only the `M` requested rows of the table and dequantizes them directly into BF16. It serves the embedding lookup for MLX affine formats Q8 G64, Q8 G128, Q6 G64 and Q4 G32, avoiding dequantizing the whole `[V, K]` table.

## Graph

Built from the KGDAG. The example is `nax_bf16_embed_gather_q8_g64_bf16`, one of four graphs built by `makeEmbedGatherGraph(bits, group_size)` in `groups/nax_bf16/src/graphs.zig`; the other three are `nax_bf16_embed_gather_q8_g128_bf16`, `nax_bf16_embed_gather_q6_g64_bf16` and `nax_bf16_embed_gather_q4_g32_bf16`. Each is a `MapCore` kind graph with slots `in` and `store`.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_embed_gather_q8_g64_bf16"]
    act["in slot<br/>MlxAffineEmbedTokLoader<br/>(epilogue MlxAffineQ8G64WeightLoader)"]
    core["MapCore kind<br/>MlxAffineEmbedGatherCore"]
    st["store slot<br/>MlxAffineEmbedStoreBf16"]
    act --> core
    core --> st
  end
  tok["tokens u32 [M]"] --> act
  wq["w_q u32 [V, K*bits/32]"] --> act
  ws["w_scales bf16 [V, K/GS]"] --> act
  wb["w_biases bf16 [V, K/GS]"] --> act
  st --> out["out bf16 [M, K]"]
```

The `in` node is a chain: `MlxAffineEmbedTokLoader` (source loader with `tokens`) and an epilogue hook `MlxAffineQ{bits}G{group_size}WeightLoader`. The core unwraps the chain (`qs_embed_unwrap_weight`) to get the weight hook from the epilogue and uses it for its pack constants and `dequant_embed_pack`. The weight hooks live in `groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `tokens` | uint32 (dispatch also accepts int32 view as uint32 bits) | `[M]` | 4-byte aligned; out-of-range ids (`>= V`) write zero for that row. |
| `w_q` | uint32 | `[V, K * BITS / 32]` | Packed LSB-first along K; Q4: 8 values per word, Q6: 4 values per 3 bytes, Q8: 4 values per word. 4-byte aligned. |
| `w_scales` | bfloat16 | `[V, K / GROUP_SIZE]` | One BF16 scale per group. 2-byte aligned. |
| `w_biases` | bfloat16 | `[V, K / GROUP_SIZE]` | One BF16 bias per group. 2-byte aligned. |
| `out` | bfloat16 | `[M, K]` | Row-major, 2-byte aligned, must not alias an input. |

`Params` is `EmbedGatherParams` with `m_dim`, `vocab_dim`, `k_dim` (u32, 12 bytes).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A token loader with `apply(ctx)` returning `ctx.qs__op_tokens[ctx.row_idx]`, chained to a weight hook with `pack_factor_32`, `bytes_per_pack_32`, `group_size`, `bits`, and `dequant_embed_pack(w_byte, scale, bias, out)` | `groups/nax_bf16/src/graphs.zig` (`makeEmbedGatherGraph`, `makeEmbedWeightHookNode`, `MlxAffineQ*WeightLoader` symbols in the four `graph_embed_*`) |
| `store` | `apply(bf16, ctx)` writing `ctx.qs__op_out[ctx.col_idx]` | `groups/nax_bf16/src/graphs.zig` (`node_embed_store_bf16`) |

Slot contracts are `EMBED_MAP_SLOTS` in `groups/nax_bf16/src/graphs.zig`: row-segment granularity, supported tiles `{1,32,32}`, `{1,64,64}`, `{1,128,128}`; `in` type pairs U32 to BF16 and BF16 to BF16; `store` BF16 to BF16.

## Dispatch

- Grid: `(ceil(packs_per_row / 128), M, 1)` threadgroups, where `packs_per_row = K / PACK_FACTOR` and `PACK_FACTOR` is 8 for Q4, 4 for Q6 and 4 for Q8 (`impl::pack_factor_32`). Test example: K = 2048, Q8 G64 -> `packs_per_row = 512`, grid X = 4; Q6 -> 4 as well.
- Threadgroup: `EMBED_TG_THREADS = 128` threads; thread `tid = warp * 32 + lane` handles pack `blockIdx.x * 128 + tid`.
- Threadgroup memory: 0 bytes.
- Template arguments: `bits in {4, 6, 8}` and `group_size in {32, 64, 128}` fixed by the hook struct (`MlxAffineQ{bits}G{gs}WeightLoader`); only four combinations have graphs (Q8 G64, Q8 G128, Q6 G64, Q4 G32).
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`); `METAL_ONLY_BACKEND`; dispatcher checks `pso.kernel_id`, SIMD width 32 and `max_tg_threads >= 128`.
- Zig dispatch: `encodeAffineEmbedGather` and `encodeAffineEmbedGatherWithPso` in `groups/nax_bf16/src/embed_gather.zig`, with `bundleForFormat(fmt)` selecting one of `embed_q8_g64_bundle`, `embed_q8_g128_bundle`, `embed_q6_g64_bundle`, `embed_q4_g32_bundle`. Buffer slots are fixed 0..4 (`tokens`, `w_q`, `w_scales`, `w_biases`, `out`) and `Params` is slot 5, checked at compile time.

## Exactness

- Math mode: `mlx_safe`. No served row exists; the generator default `.mlx_safe` applies (`tools/turbonax_fusion_gen.zig:26, 50`).
- Unpacking per `PACK_FACTOR` elements in `MlxAffineLoaderImpl<BITS, GROUP_SIZE>::dequant_embed_pack`:
  - Q6: 3 bytes `b0, b1, b2` give `out[0] = (b0 & 0x3f) * scale + bias`, `out[1] = (((b0 >> 6) & 3) + ((b1 & 0x0f) << 2)) * scale + bias`, `out[2] = (((b1 >> 4) & 0x0f) + ((b2 & 3) << 4)) * scale + bias`, `out[3] = ((b2 >> 2) & 0x3f) * scale + bias`.
  - Q4: `out[i] = scale * q + bias` with `q = (word >> (i * 4)) & 0x0f`, `i = 0..7`.
  - Q8: `out[i] = scale * d_i + bias` with `d = as_type<uchar4>(word)`.
  The products are done in `bfloat` (the expressions use `bfloat scale, bfloat bias` and store to `bfloat`).
- Out-of-range tokens (`tok_raw >= vocab_dim`) write `bfloat(0.0f)` for all `PACK_FACTOR` outputs and return; no out-of-bounds table read.
- The file header states it matches Apple MLX `affine_dequantize` + row gather 0-ULP bit-for-bit in `.mlx_safe` order.

## Tests

- `host: embed_gather valid plans and fail-closed refusals` in `groups/nax_bf16/src/embed_gather.zig` (valid Q8 G64 and Q6 G64 plans, grid counts, unsupported format, dtype, shape, alignment and alias refusals).
- Comptime ABI assertions in `groups/nax_bf16/src/embed_gather.zig` (`comptime { ... }` block: buffer order, params slot and size).
- `gpu-nax-bf16-affine-parity: 0-ULP vs MLX 0.33.0, f64 oracle, rt_jit==0, and embed GPU mutants` and `gpu-nax-bf16-affine-abba: M5 Ultra paired A/B/B/A speed gate vs MLX 0.33.0` in `tests/gpu_nax_bf16_affine_gate.zig`.
- Graph validation runs at comptime in `groups/nax_bf16/src/graphs.zig` (`comptime` block calling `tree.validateGraph` and `params.deriveRootAbiLayout`).

## Limits

- Only four `(bits, group_size)` pairs have graphs: `(8, 64)`, `(8, 128)`, `(6, 64)`, `(4, 32)`. Other supported parameters (for example Q4 G64) are refused by `bundleForFormat` with `error.UnsupportedFormat`.
- `K` must be a multiple of `group_size`, `(K * bits) % 32 == 0`, and `K % packFactor32 == 0`.
- `M > 0`, `V > 0`, `K > 0`; rank must be 1 for `tokens`, 2 for `w_q`, `w_scales`, `w_biases`, `out`; `out.shape[0] == tokens.shape[0]`.
- Buffer sizes are checked against the required bytes (`BufferTooSmall`); output must not overlap any input (`AliasedOutput`); alignment failures return `UnalignedBuffer`.
- Only the embedding gather runs on the KGDAG; the affine matmul routes in this group dispatch Apple MLX 0.33.0's own vendored kernels through `groups/nax_bf16/src/affine_matmul.zig`, not a KGDAG graph.
