# TurboNAX v2 (Pure Quicksilver)

TurboNAX v2 is a pure-Quicksilver Zig library of composable Apple Silicon NAX (Metal 4.0) kernel groups wired into
`quickgroup_fusion` zero-overhead DAGs.

- **Zero MLX, zero `mlx_serve_kit`.** Built directly on Quicksilver's Metal 4.0 runtime, `op_contract` ABI validation,
  and CBC memory model (zero hidden GPU allocations; callers supply pre-allocated output/scratch buffers).
- **Legacy v1 (MLX / `mlx-serve` plugin kit):** preserved on `main` and signed tag `v1-mlx-shim`.
- **Generic-first architecture with strict Standard BF16 vs. Fast 8-bit separation:**
  quantization loaders and epilogues are swappable DAG hooks; recipes select Standard BF16 (`nax_bf16`) vs. Fast 8-bit
  (`nax_int8`) kernel groups explicitly rather than toggling hidden runtime flags.

## Architecture: 5 Composable Kernel Groups (85 Metal 4.0 DAG Shaders)

Every kernel group compiles through `tools/turbonax_fusion_gen.zig` using Quicksilver's `quickgroup_fusion` DAG emitter
and is registered in `quickpack.yaml`:

| Group | Module | Graphs | Scope |
|---|---|---:|---|
| **`groups/nax_bf16/`** | `turbonax_nax_bf16` | 27 | **Standard BF16 NAX compute:** Dense `BM=64` NT/NN, Narrow decode `BM=16`, MoE grouped `BM=32` + weighted scatter-add. Swappable loaders: BF16, MLX affine Q4/Q8/Q2 (G64), OCP FP8-E4M3, 2D FP8-Block128 (128×128), GGUF Q4_0/Q8_0, OCP MXFP4→BF16 (zero-copy 17B blocks). Swappable epilogues: plain, Residual, Bias, SiLU. |
| **`groups/nax_int8/`** | `turbonax_nax_int8` | 26 | **Fast 8-bit NAX compute:** Dense/narrow INT8 GEMM (`B256F` / `RowScale`), Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`M=1..16`), MoE grouped `BM=32` + weighted scatter-add. Swappable loaders: INT8 B256F/RowScale, HINT8 packed (260B), HINT4L (G16), HINT4M (G32), GGUF Q8_0 (34B), lossless FTZ-safe OCP MXFP4→INT8 (`FG=32`, exact `2×E2M1`, zero-copy canonical 17B `[0..15]` nibbles + `[16]` E8M0). Swappable epilogues: plain, Residual, Bias. |
| **`groups/attn/`** | `turbonax_attn` | 17 | **Generic Attention (`bf16/` + `int8/`):** 13 Standard BF16 graphs (NAX prefill `dk128`/`dk192` `wn1`/`wn2`, Lane decode partial/tail/merge, QSA sparse score/select/gather/tree) + 4 Fast 8-bit graphs (NAX Q8 prefill `dk256`, Q8 quant with optional mean-subtraction, QSA INT8 score, INT8 row quant). |
| **`groups/qwen4/`** | `turbonax_qwen4` | 7 | **Qwen4 model group (`shared/` + `bf16/` + `int8/`):** Shared GDN chunk in-place recurrence, HC 4-stream mix, PLE dilated causal Conv1D; BF16 RMSNorm+Residual and GDN norm-gate; INT8 H256 RotQuant (SplitMix64 + FWHT-256) and AttnGate RotQuant. |
| **`groups/ds41/`** | `turbonax_ds41` | 8 | **DeepSeek-V4.1 model group (`shared/` + `bf16/` + `int8/`):** Shared Sinkhorn-Knopp 4×4 doubly-stochastic HC routing, Engram lookup-gate, DSA index score & deterministic TopK; BF16 MLA KV absorb and 2D FP8-Block128 dequant; INT8 H256-RF row quant and MLA index quant. |

Retained MLX-free host infrastructure:
- `src/oracles/` — exact `f64` host reference oracles (`w8a8_block_f64`, `hint8_gemv_f64`, `nax_attention_f64`, `lane_attn_f64`).
- `src/pack/` — `HINT8-RF` weight packer & retrofit utilities.
- `src/tune.zig`, `src/host.zig`, `src/dispatch_env.zig` — NAX tile tuning table & host utilities.
- `tools/quantize/` — offline calibration & quantization scripts.

## Requirements

- Zig `0.17.1`
- macOS 26.2+ with Xcode 27.2+ Metal 4.0 toolchain (`-std=metal4.0`) for GPU execution and AOT shader verification
- Apple Silicon M5-class GPU (`Apple10` / NAX) for `gpu-test` and `gpu-bench`

## Using TurboNAX v2 in a Quicksilver Consumer

Pin `turbonax` (branch `quicksilver`) in `build.zig.zon`, then import `turbonax` (or individual kernel group modules
`turbonax_nax_bf16`, `turbonax_nax_int8`, `turbonax_attn`, `turbonax_qwen4`, `turbonax_ds41`) from `b.dependency("turbonax", ...)`:

```zig
const tnx_dep = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("turbonax", tnx_dep.module("turbonax"));
```

All encode entry points accept a caller-owned Quicksilver `qs.Device`, `*qs.PipelineCache`, `*qs.CommandEncoder`, and
pre-allocated `qs.Tensor` operands, validating shapes, dtypes, alignment, and PSO occupancy before encoding.

## Building, Testing & Benchmarking

```bash
# 1. Host tests: validates all 85 DAG graphs, runs turbonax-fusion-gen, tests all 5 groups + 4 f64 oracles (no GPU required)
zig build test --summary all

# 2. Live Apple10 M5 Max GPU f64 parity tests across all 5 kernel groups (9 test suites)
zig build gpu-test --summary all

# 3. Live Apple10 M5 Max paired interleaved A/B GPU speed benchmarks (decode M=1 & prefill M=512, N=4096, K=4096)
zig build gpu-bench --summary all
```

## Live Apple10 M5 Max Paired A/B Speed Benchmarks (`N=4096, K=4096`)

Measured via `zig build gpu-bench` (warmed-up, paired interleaved command buffers, Metal GPU timestamps, verified against
`f64` parity):

### Decode (`M=1`)

| Kernel Group & Path | Latency (us) | Effective Bandwidth (GB/s) | Notes |
|---|---:|---:|---|
| `nax_bf16` dense `BM=64` (BF16) | 375.6 | 89.3 | Baseline dense tile |
| `nax_bf16` narrow `BM=16` (BF16) | 145.3 | 230.9 | **2.59x** vs dense BF16 |
| `nax_bf16` narrow `MXFP4→BF16` | 607.0 | 14.7 | 17B canonical OCP MXFP4 |
| `nax_int8` narrow `BM=16` (`I8 B256F`) | 72.7 | 230.7 | 8-bit narrow decode |
| `nax_int8` Wave-31B GEMV (`I8 B256F`) | 82.6 | 203.2 | 0-ULP ping-pong `x_smem` |
| `nax_int8` Wave-31B GEMV (`HINT8` 260B) | 111.7 | 152.6 | Packed 260B HINT8 |
| `nax_int8` Wave-31B GEMV (`MXFP4→INT8`) | 308.0 | 28.9 | **1.97x** vs `nax_bf16` MXFP4 |

### Prefill (`M=512`)

| Kernel Group & Path | Latency (us) | Throughput (TFLOP/s) | Notes |
|---|---:|---:|---|
| `nax_bf16` dense `BM=64` (BF16 NT) | 340.0 | 50.53 | Standard BF16 baseline |
| `nax_int8` dense `I8 B256F` | 271.8 | 63.20 | **1.25x** vs BF16 |
| `nax_int8` dense `HINT8` (260B) | 302.9 | 56.73 | **1.12x** vs BF16 |
| `nax_bf16` dense `MXFP4→BF16` | 617.5 | 27.82 | Swappable MXFP4 BF16 loader |
| `nax_int8` dense `MXFP4→INT8` (`FG=32`) | 1138.1 | 15.09 | Lossless FTZ-safe `2×E2M1` |

## Credits & License

- Built on [Quicksilver](https://github.com/quicksilver-ai/quicksilver) (`quickgroup_fusion`, `quickformats`, `op_contract`).
- Apple Metal 4.0 / Metal Performance Primitives (`matmul2d`) power the NAX tensor ops.
- Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
