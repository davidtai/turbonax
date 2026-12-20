# TurboNAX v2 (Pure Quicksilver)

TurboNAX v2 is a pure-Quicksilver Zig library of composable Apple Silicon NAX (Metal 4.0) kernel groups wired into
`quickgroup_fusion` zero-overhead DAGs.

- **Zero MLX, zero `mlx_serve_kit`.** Built directly on Quicksilver's Metal 4.0 runtime, `op_contract` ABI validation,
  and CBC memory model (zero hidden GPU allocations; callers supply pre-allocated output/scratch buffers).
- **1.x Hand-Written Fusion Lineage:** preserved on `main` and signed tag `v1-mlx-shim`. TurboNAX v2 continuously proves
  **0-ULP equivalence**, **byte-for-byte Metal 4.0 AIR zero overhead**, and **zero speed regression (`>= 0.95x`, measured `0.98x–1.03x`)**
  against 1.x hand-written Metal baselines via `zig build air-check` and `zig build gpu-ab-gate`.
- **Generic-first architecture with strict Standard BF16 vs. Fast 8-bit separation:**
  quantization loaders and epilogues are swappable DAG hooks; recipes select Standard BF16 (`nax_bf16`) vs. Fast 8-bit
  (`nax_int8`) kernel groups explicitly rather than toggling hidden runtime flags.

## Architecture: 5 Composable Kernel Groups (85 Metal 4.0 DAG Shaders)

Every kernel group compiles through `tools/turbonax_fusion_gen.zig` using Quicksilver's `quickgroup_fusion` DAG emitter
and is registered in `quickpack.yaml`:

| Group | Module | Graphs | Live GPU Parity | Scope |
|---|---|---:|---:|---|
| **`groups/nax_bf16/`** | `turbonax_nax_bf16` | 27 | 27/27 (100%) | **Standard BF16 NAX compute:** Dense `BM=64` NT/NN, Narrow decode `BM=16`, MoE grouped `BM=32` + weighted scatter-add. Swappable loaders: BF16, MLX affine Q4/Q8/Q2 (G64), OCP FP8-E4M3, 2D FP8-Block128 (128×128), GGUF Q4_0/Q8_0, OCP MXFP4→BF16 (zero-copy 17B blocks). Swappable epilogues: plain, Residual, Bias, SiLU. |
| **`groups/nax_int8/`** | `turbonax_nax_int8` | 26 | 26/26 (100%) | **Fast 8-bit NAX compute:** Dense (`64×64, NSG=4`) & narrow (`BM=16`) INT8 GEMM (`B256F` / `RowScale`), Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`M=1..16`), MoE grouped `BM=32` + weighted scatter-add. Swappable loaders: INT8 B256F/RowScale, HINT8 packed (260B), HINT4L (G16), HINT4M (G32), GGUF Q8_0 (34B), vectorized lossless FTZ-safe OCP MXFP4→INT8 (`FG=32`, 256-entry `qs_mxfp4_byte_to_i8x2` LUT, aligned 64-bit loads, branchless 2-op scale fold, zero-copy canonical 17B blocks). Swappable epilogues: plain, Residual, Bias. |
| **`groups/attn/`** | `turbonax_attn` | 17 | 17/17 (100%) | **Generic Attention (`bf16/` + `int8/`):** 13 Standard BF16 graphs (NAX prefill `dk128`/`dk192` `wn1`/`wn2`, Lane decode partial/tail/merge, QSA sparse score/select/gather/tree) + 4 Fast 8-bit graphs (NAX Q8 prefill `dk256`, Q8 quant with optional mean-subtraction, QSA INT8 score, INT8 row quant). |
| **`groups/qwen4/`** | `turbonax_qwen4` | 7 | 7/7 (100%) | **Qwen4 model group (`shared/` + `bf16/` + `int8/`):** Shared GDN chunk in-place recurrence, HC 4-stream mix, PLE dilated causal Conv1D; BF16 RMSNorm+Residual and GDN norm-gate; INT8 H256 RotQuant (SplitMix64 + FWHT-256) and AttnGate RotQuant. |
| **`groups/ds41/`** | `turbonax_ds41` | 8 | 8/8 (100%) | **DeepSeek-V4.1 model group (`shared/` + `bf16/` + `int8/`):** Shared Sinkhorn-Knopp 4×4 doubly-stochastic HC routing, Engram lookup-gate, DSA index score & deterministic TopK; BF16 MLA KV absorb and 2D FP8-Block128 dequant; INT8 H256-RF row quant and MLA index quant. |

Retained MLX-free host infrastructure:
- `src/oracles/` — exact `f64` host reference oracles (`w8a8_block_f64`, `hint8_gemv_f64`, `nax_attention_f64`, `lane_attn_f64`).
- `src/pack/` — `HINT8-RF` weight packer & retrofit utilities.
- `src/tune.zig`, `src/host.zig`, `src/dispatch_env.zig` — NAX tile tuning table & host utilities.
- `tools/turbonax_air_check.zig` — Metal 4.0 AIR byte-for-byte zero-overhead proof tool.
- `tools/quantize/` — offline calibration & quantization scripts.

## Requirements

- Zig `0.17.1`
- macOS 26.2+ with Xcode 27.2+ Metal 4.0 toolchain (`-std=metal4.0`) for GPU execution and AIR zero-overhead verification
- Apple Silicon M5-class GPU (`Apple10` / NAX) for `gpu-test`, `gpu-ab-gate`, and `gpu-bench`

## Using TurboNAX v2 in a Quicksilver Consumer

Pin `turbonax` (branch `quicksilver`) in `build.zig.zon`, then import `turbonax` (or individual kernel group modules
`turbonax_nax_bf16`, `turbonax_nax_int8`, `turbonax_attn`, `turbonax_qwen4`, `turbonax_ds41`) from `b.dependency("turbonax", ...)`:

```zig
const tnx_dep = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("turbonax", tnx_dep.module("turbonax"));
```

All encode entry points accept a caller-owned Quicksilver `qs.Device`, `*qs.PipelineCache`, `*qs.CommandEncoder`, and
pre-allocated `qs.Tensor` operands, validating shapes, dtypes, alignment, and PSO occupancy before encoding.

## Building, Testing, Equivalence & Regression Gates

```bash
# 1. Host tests + 85/85 comptime DAG validation + 4 f64 oracles + Metal 4.0 AIR zero-overhead proof
zig build test --summary all

# 2. Standalone Metal 4.0 AIR zero-overhead check (dag == direct + mutant caught)
zig build air-check --summary all

# 3. Live Apple10 M5 Max GPU f64 parity across ALL 85/85 graphs (100% coverage, 15 test suites)
zig build gpu-test --summary all

# 4. Fail-closed 2.x KGDAG vs 1.x hand-written 0-ULP equivalence + paired A/B/B/A no-regression gate
zig build gpu-ab-gate --summary all

# 5. Full paired interleaved A/B speed benchmarks + fail-closed v1-vs-v2 regression gate
zig build gpu-bench --summary all
```

## Verification Receipts (Apple10 M5 Max)

### Metal 4.0 AIR Zero-Overhead Proofs (`zig build air-check`)

| Kernel | DAG vs. Direct Metal 4.0 AIR | `+1.0f` Mutant Caught |
|---|---:|---:|
| `nax_bf16_gemm_nt_bf16` | **Exact match** (`18,705 B`) | `18,749 B` (PASS) |
| `nax_int8_gemm_hint8_packed_bf16` | **Exact match** (`48,298 B`) | `48,386 B` (PASS) |
| `nax_int8_gemv_i8_b256f_m1_bf16` | **Exact match** (`18,640 B`) | `18,684 B` (PASS) |

### 2.x KGDAG vs. 1.x Hand-Written Equivalence & Paired A/B/B/A Gate (`zig build gpu-ab-gate`)

All 11 equivalence cases pass at **0-ULP (`0` bit mismatches)** on identical GPU buffers, and all 6 paired interleaved
A/B/B/A speed gates (3 rounds × 11 iterations, Metal GPU timestamps, fail-closed `>= 0.95x`) pass:

| Pair | 1.x Hand-Written (us) | 2.x KGDAG (us) | Ratio (`v1 / v2`) | Parity | Status |
|---|---:|---:|---:|---|---|
| `nax_bf16` dense NT (`512×4096×4096`) | 333.6 | 338.7 | **0.98×** | 0-ULP | PASS |
| `nax_int8` dense `I8 B256F` (`512×4096×4096`) | 213.6 | 216.6 | **0.99×** | 0-ULP | PASS |
| `nax_int8` Wave-31B GEMV (`M=1, 4096×4096`) | 22.0 | 22.0 | **1.00×** | 0-ULP | PASS |
| `qwen4` `HcMix` (`S=128, HC=4, D=2048`) | 19.0 | 19.1 | **0.99×** | 0-ULP | PASS |
| `qwen4` `PleConv` (`S=128, C=2048`) | 9.2 | 9.0 | **1.03×** | 0-ULP | PASS |
| `attn` `QsaScore+TopK` (`L=128, B=256, H=8, D=128`) | 69.2 | 69.8 | **0.99×** | 0-ULP | PASS |

### Cross-Group Speedups (`zig build gpu-bench`, `N=4096, K=4096`)

| Comparison | Baseline (us) | Target (us) | Speedup | Status |
|---|---:|---:|---:|---|
| `M=1` BF16 dense `BM=64` → narrow `BM=16` (`491.5 GB/s`) | 154.2 | 63.2 | **2.44×** | PASS (`>=1.80×`) |
| `M=1` `nax_int8` narrow → Wave-31B `B256F` (`467.9 GB/s`) | 54.4 | 35.9 | **1.52×** | PASS |
| `M=1` `nax_bf16` MXFP4 → `nax_int8` Wave-31B MXFP4 | 265.6 | 144.0 | **1.84×** | PASS |
| `M=512` BF16 → `nax_int8` `I8 B256F` | 342.5 | 221.4 | **1.55×** | PASS (`>=1.05×`) |
| `M=512` BF16 → `nax_int8` `HINT8` (260B) | 337.4 | 302.5 | **1.12×** | PASS |
| `M=512` `nax_bf16` MXFP4 → `nax_int8` MXFP4 (vectorized) | 719.7 | 643.3 | **1.12×** | PASS |
| `M=512` FP8-Block128 → `HINT4L-G16` | 660.4 | 470.3 | **1.40×** | PASS |
| MoE `E=8` (`512×2048×2048`) BF16 → INT8 | 320.4 | 182.8 | **1.75×** | PASS |

## Credits & License

- Built on [Quicksilver](https://github.com/quicksilver-ai/quicksilver) (`quickgroup_fusion`, `quickformats`, `op_contract`).
- Apple Metal 4.0 / Metal Performance Primitives (`matmul2d`) power the NAX tensor ops.
- Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
