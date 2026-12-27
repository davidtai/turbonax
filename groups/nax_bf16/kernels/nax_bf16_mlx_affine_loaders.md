# nax_bf16_mlx_affine_loaders

`nax_bf16_mlx_affine_loaders.qkh.hpp` is a header of MLX affine weight loader structs, not a kernel launch. It defines the single parameterized implementation `qs_mlx_affine_detail::MlxAffineLoaderImpl<BITS, GROUP_SIZE>` (`BITS in {4, 6, 8}`, `GROUP_SIZE in {32, 64, 128}`) and ten hook structs that wrap it: `MlxAffineQ2G64WeightLoader` and `MlxAffineQ{4,6,8}G{32,64,128}WeightLoader`. The G64 forms for 2, 4 and 8 bits (`QS_MLX_AFFINE_G64_COMBINED_BODY`) also carry the staged weight-tile methods of the matmul cores.

## Graph

Built from the KGDAG. The file holds hooks only. The graphs of the `nax_bf16` group use them in these places:

- The epilogue of the `in` chain in the four `MlxAffineEmbedGatherCore` graphs (`groups/nax_bf16/src/graphs.zig`, `makeEmbedGatherGraph`): `MlxAffineQ8G64WeightLoader`, `MlxAffineQ8G128WeightLoader`, `MlxAffineQ6G64WeightLoader` and `MlxAffineQ4G32WeightLoader` (`graph_embed_q8_g64_bf16`, `graph_embed_q8_g128_bf16`, `graph_embed_q6_g64_bf16`, `graph_embed_q4_g32_bf16`).
- The `in` source loader of the two affine dequant graphs in the same file (`MlxAffineQ8G64WeightLoader`, `MlxAffineQ8G128WeightLoader`, through `loaderCppSymbol`).
- The `weight` slot of `nax_bf16_gemm_q4_g64_bf16`, `nax_bf16_moe_q4_g64_bf16` and `nax_bf16_moe_q4_g64_scatter_det_i32` in `groups/nax_bf16/src/oq4e_graphs.zig`, and nine graphs in `groups/nax_bf16/src/moe_decode_graphs.zig` through two node builders: the three `makeGateUpGraph` graphs (`:406`, `:412`, `:418`) and the six `makeDownCombineGraph` graphs (`:596` to `:636`) (all `MlxAffineQ4G64WeightLoader`).

Most affine matmuls do not use these hooks: `src/affine_matmul.zig` routes them to Apple MLX 0.33.0's own vendored Metal kernels through the `op_contract` dispatcher.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_embed_gather_q8_g64_bf16"]
    in["in slot<br/>MlxAffineEmbedTokLoader<br/>(epilogue MlxAffineQ8G64WeightLoader)"]
    core["MlxAffineEmbedGatherCore"]
    st["store slot<br/>MlxAffineEmbedStoreBf16"]
    in --> core --> st
  end
```

## Inputs and outputs

The hooks declare the table operands `w_q`, `w_scales`, `w_biases` in the `in` node (`groups/nax_bf16/src/graphs.zig`, `makeEmbedWeightHookNode`); the core reads them through `b.qs__op_w_q`, `w_scales`, `w_biases` in `nax_bf16_embed_gather_core.qkh.hpp`.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w_q` | uint32 | `[V, K * BITS / 32]` | Packed LSB-first along K: Q4 = 8 values per 32-bit word, Q6 = 4 values per 3 bytes (16 values per 3 words), Q8 = 4 values per 32-bit word. |
| `w_scales` | bfloat16 | `[V, K / GROUP_SIZE]` | One per group. |
| `w_biases` | bfloat16 | `[V, K / GROUP_SIZE]` | One per group. |

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` epilogue (in `MlxAffineEmbedGatherCore`) | `bits`, `group_size`, `pack_factor_32` (8 for Q4, 4 for Q6 and Q8), `bytes_per_pack_32` (4 for Q4 and Q8, 3 for Q6), and `dequant_embed_pack(w_byte, scale, bias, out)` | `groups/nax_bf16/src/graphs.zig` (`makeEmbedWeightHookNode`, `loaderCppSymbol`) |
| `in` plain hook (`apply`) | `apply(ctx)` returning `ctx.qs__op_w_scales[0]` | Same file; the per-element `apply` is not used by the core |

## Dispatch

None. The hooks are static methods inlined into the calling core's generated kernel; grid and threadgroup come from the calling graph (`encodeAffineEmbedGather`, grid `(ceil(packs_per_row / 128), M, 1)`, 128 threads).

| Item | Value |
|---|---|
| Grid | Set by the calling graph. |
| Threadgroup | 128 threads in the embed gather graph. |
| Threadgroup memory | None. |
| Template arguments | `BITS_VAL`, `GS_VAL` on `QS_MLX_AFFINE_LOADER_BODY`; `BITS`, `GROUP_SIZE` on `MlxAffineLoaderImpl`. |
| Chips | Metal 4.0 (`__METAL_VERSION__ >= 400`) for the vector methods; `QS_MLX_AFFINE_EMBED_METAL4_METHODS` expands to empty on other targets. |
| Zig dispatcher | None here; the calling core's dispatcher in `groups/nax_bf16/src/embed_gather.zig`. |

## Exactness

- Math mode: `mlx_safe` for the four embed gather graphs.
- `dequant_embed_pack` matches Apple MLX `quantized.h` `affine_dequantize` bit-for-bit. In BF16:
  - Q6 (`BITS == 6`): reads `w_byte[0..2]` and writes `(b0 & 0x3f) * scale + bias`, `(((b0 >> 6) & 3) + ((b1 & 0x0f) << 2)) * scale + bias`, `(((b1 >> 4) & 0x0f) + ((b2 & 3) << 4)) * scale + bias`, `((b2 >> 2) & 0x3f) * scale + bias`.
  - Q4 (`BITS == 4`): reads one `uint32_t`; for `i = 0..7`, `q = (word >> (i * 4)) & 0x0f`; writes `scale * q + bias`.
  - Q8 (`BITS == 8`): reads one `uint32_t`, reinterprets as `uchar4 d`; writes `scale * d.{x,y,z,w} + bias`.
- The packing contract is stated in the file header: Q6 packs 4 values into 3 bytes (16 values into 3 `uint32_t` words), Q4 and Q8 are LSB-first along K.

## Tests

No test in this file. It is tested through `MlxAffineEmbedGatherCore`:

- `host: embed_gather valid plans and fail-closed refusals` in `groups/nax_bf16/src/embed_gather.zig`.
- `gpu-nax-bf16-affine-parity: 0-ULP vs MLX 0.33.0, f64 oracle, rt_jit==0, and embed GPU mutants` and `gpu-nax-bf16-affine-abba: standard speed gate vs MLX 0.33.0` in `tests/gpu_nax_bf16_affine_gate.zig`, which include embed GPU mutants.
- Graph validation runs at comptime in `groups/nax_bf16/src/graphs.zig`.

## Limits

- Only `BITS in {4, 6, 8}` and `GROUP_SIZE in {32, 64, 128}` are instantiated.
- `apply` returns `ctx.qs__op_w_scales[0]` and is not a real weight decode; the useful interface is `dequant_embed_pack` only.
- The vector methods require Metal 4.0 (`__METAL_VERSION__ >= 400`).
- Q6 reads exactly 3 bytes per 4 values and Q4/Q8 read one 32-bit word; callers must provide a table with `[V, K * BITS / 32]` uint32 words as the header states.
- Five of the ten hook structs (`Q8G64`, `Q8G128`, `Q6G64`, `Q4G32`, `Q4G64`) are referenced by a turbonax graph.
