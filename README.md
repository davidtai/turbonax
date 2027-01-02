# TurboNAX

<a id="what-it-holds"></a>

TurboNAX is a library of fast GPU programs, called kernels, for running language models on Macs with an M5 chip.
It does the heavy arithmetic of a model: matrix multiplication, attention and mixture-of-experts layers. It is written
in Zig and Metal.

**Who needs it:** people who write a model engine. If you only want to run a model, you do not need to install TurboNAX.
The engine for your model brings it along. The [qwen4](https://github.com/quicksilver-ai/qwen4) engine uses it to run
Qwen4-35B-A3B on these Macs.

## Requirements

- Zig 0.17.1.
- A Mac with an M5-class GPU (GPU generation 17) and macOS 26.2 or later. The kernels use the GPU's matrix units, which
  MLX calls NAX, and older versions of macOS do not offer them. We test on macOS 27.2.
- [`qpk`](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickpack/README.md#install) 0.7.5 or later.
  It installs TurboNAX and the Quicksilver packages that TurboNAX uses. Since version 4, `zig fetch` alone is not enough.
- Only if you precompile the kernels: macOS 27.2 or later and the exact Metal compiler that Quicksilver names. In the
  Quicksilver repository, `scripts/ci/fetch-pinned.sh --verify metal-toolchain` checks it. By default, the kernels are
  compiled when your program runs.

## Using it

1. In the folder of your engine, run these commands. If you have a `quickpack.yaml`, leave out the first one.

   ```sh
   qpk init my-engine
   qpk add --no-install --kind lib 'github:davidtai/turbonax@^4.1.0'
   qpk lock
   qpk install
   ```

   TurboNAX and the Quicksilver packages are now side by side in `.quickpack/libs`. Keep `--kind lib`: in another folder,
   they do not find each other.

2. Name TurboNAX in the `build.zig.zon` of your engine:

   ```zig
   .turbonax = .{ .path = ".quickpack/libs/turbonax" },
   ```

3. In `build.zig`, take the modules that you need. Here `exe` is your program:

   ```zig
   const turbonax = b.dependency("turbonax", .{ .target = target, .optimize = optimize, .@"precompile-metal" = false });
   exe.root_module.addImport("turbonax_nax_int8", turbonax.module("turbonax_nax_int8"));
   ```

   The [list of kernel groups](docs/kernels/README.md#what-each-kernel-group-is-for) says what each module does.

If your engine also uses Quicksilver packages itself, such as `quickgroup-catalog`, give all of them the same `target`,
`optimize` and `precompile-metal`. With other values, your program gets two copies of the Quicksilver core, and their
types do not fit.

To work on TurboNAX itself, run `qpk install` in a checkout of this repository before `zig build`.

Version 1 worked on MLX arrays. That code is no longer on `main`. If you need it, stay on tag `v1.0.0`.

## Read more

[Start here](docs/README.md#start-here) · [Kernel catalog](docs/kernels/README.md) · [Mode reference](docs/kernels/modes.md) · [Format specifications](docs/README.md#the-formats) · [Quantizer](tools/quantize/README.md) · [Research report](docs/paper/README.md) · [Contributing](CONTRIBUTING.md)

## How it works

A prompt gives the GPU many rows of data to multiply by the same weights. Generating one token often gives
it just one row. This difference shapes the choice between matrix multiplication (GEMM) and matrix-vector
multiplication (GEMV). The [walkthrough](docs/README.md#start-here) follows one layer through both cases.

[HINT8](docs/formats/hint8.md) stores signed 8-bit weights. [HINT4](docs/formats/hint4.md) stores 4-bit indices
and selectors that recover signed 8-bit values from a table. The table-free [HINT v2 family](docs/formats/hint-v2.md)
extends this across 2 to 6 bits (`HINT2–HINT6 v2`, including the locked [HINT4 v2](docs/formats/hint4-v2.md) format)
using an IEEE-half register formula with zero lookup table. All use a Hadamard transform to spread large values across
a block before quantization.

To make a model pack in these formats, read [Quantizing checkpoints](#quantizing-checkpoints). TurboNAX shares its package layout with [TurboEXL3](https://github.com/davidtai/turboexl3).

## Why int8

TurboNAX has int8 and bf16 GEMMs, and no fp8 or fp4 GEMM. The [research report](docs/paper/README.md) explains that choice.

To keep int8 accurate, the `HINT8` format rotates both operands with a signed block Hadamard transform, then quantizes
them with one f32 scale per 256-value block or per row. The int32 sums are exact and the f32 steps after them run in a
fixed order. So the int8 GEMMs and the quantizers can match a CPU reference (the host oracle) bit for bit
([docs/formats/hint8.md](docs/formats/hint8.md), [docs/integer-math.md](docs/integer-math.md)). Other kernels do not
give those bits. The W8A16 GEMVs multiply a float activation, and the int8 attention kernels are lossy. Each kernel page
under [docs/kernels/](docs/kernels/) says what its tests compare bit for bit.

## Quantizing checkpoints

[`tools/quantize/`](tools/quantize/README.md) ships the Python/MLX quantizer suite for `HINT8`, `HINT4` (`HINT4M`/`HINT4L`/`HINT4XL`),
and the table-free `HINT2–HINT6 v2` family (including one-pass mixed-width builds such as `HINT4/2`, `HINT5+3`,
`HINT6+4`, and `--down-bits` projection splits, plus Qwen4 PLE n-gram tables and a CPU-only post-`H256` SQNR shootout):

```bash
pip install -r tools/quantize/requirements.txt
# CPU-only: inspect a checkpoint's conversion plan or run the synthetic H256 SQNR shootout
python3 tools/quantize/quantize_hint4l.py --src /path/to/model-bf16 --dry-run
python3 tools/quantize/hint_v2_shootout.py
```

See [tools/quantize/README.md](tools/quantize/README.md) for prerequisites, format selection, end-to-end RTN/GPTQ and
`HINT v2` workflows, model compatibility, and troubleshooting, and [docs/formats/hint-v2.md](docs/formats/hint-v2.md)
for the full `HINT2–HINT6 v2` bit-packing and formula specification.

## The tuning table

`groups/dense_int8/src/tune.zig` holds the table. Each row has a machine, an operand kind, N, K and `m_min`. `m_min` is the smallest M
that the row applies to. The row gives one kernel config. A call uses the first match in this order:

1. the row for its machine, kind, N and K with the largest `m_min` that is not above its M;
2. the machine's default row for the kind (N = K = 0), chosen the same way;
3. a fallback config (128 × 128 tiles, 8 SIMD groups).

The machine key is the GPU architecture string (`applegpu_g17d` on the M5 Ultra). All rows are for that
key. The 102 Inkling 2 rows of `rows` are 65 rows for the Inkling 2 Mini model's projections, 12 for its vision encoder,
23 for its DFlash2 and LM-head projections, and 2 for its bf16 router. The comments in `groups/dense_int8/src/tune.zig` name each shape.
The router rows have `m_min` 512 (generic) and 1024 (split-K 2). The small-M router config, split-K 9, is the named
config `router_small_m`, outside the table.

| table | rows | shapes |
|---|---:|---|
| `rows` | 100 | GLM-5.3's 10 trunk projections at 1,024 to 16,384 rows, int8 and bf16 |
| `rows` | 102 | Inkling 2 Mini, as above |
| `rows` | 2 | Qwen4-35B-A3B's hyper-connection up projection (`hc_up`, N 8,192, K 256) |
| `rows` | 25 | DeepSeek-V4.1-Flash's five HINT8-RF trunk projections at 1,024 to 16,384 rows, int8 |
| `rows` | 4 | the square-size defaults below |
| `block_rows` | 50 | fold tiles for Inkling 2 (16), its vision encoder (12), DFlash2 (8) and Qwen4-35B-A3B (12), and 2 generic fallbacks |

The four default rows select tile shapes for square workloads:

| kind | M | config |
|---|---|---|
| int8 | below 8192 | 64 × 128 tiles, 8 SIMD groups, 8 × 8 tile blocks |
| int8 | 8192 and above | 256 × 128 tiles, 16 SIMD groups, row-major tiles |
| bf16 | below 8192 | 64 × 128 tiles, 4 SIMD groups, 8 × 8 tile blocks |
| bf16 | 8192 and above | 64 × 128 tiles, 4 SIMD groups, groups of 8 tile rows |

These defaults come from square shapes, so a large or non-square shape without its own rows can get a poor config.

Standard external microbenchmark races (`tune.candidates`, 40 configs) emit checked `TUNE` rows for new shapes.

## Speed measurements

This repository does not ship standalone timing harnesses or ad-hoc speed tables. Speed gates (`tests/gpu_*_gate.zig`)
delegate timing, auto-batching, multi-round A-A noise checks, and per-row regression verdicts to the standard external
microbenchmark timer supplied via `-Dmicrobench=<dir>` (and fail closed if omitted). Published speed numbers come only
from standard harness runs.

## Tests

`zig build test` runs the MLX-free host tests: kernel-group contract and refusal-parity tests, the tuning table
(`groups/dense_int8/src/tune.zig`), the `hint8-rf` pack (`groups/quant/src/pack/`), the int8 formats' oracle
(`tests/ref/w8a8_block_f64.zig`), the HINT8 GEMV float64 reference (`tests/ref/hint8_gemv_f64.zig`), MLX attribution
checks (`tests/mlx_attribution_test.zig`), frozen v1 reference integrity (`tests/v1_reference_test.zig`), the generated
served-dispatch table self-test, and the Metal 4.0 AIR zero-overhead and non-finite lint (`turbonax-air-check`).

`zig build gpu-gates-compile` compiles every GPU parity and speed gate binary registered in `build.zig` offline. Individual
`zig build gpu-*-parity` and `zig build gpu-*-gate -Dmicrobench=<dir>` steps run on a NAX GPU.

Type any @min/@max result before arithmetic: a comptime bound narrows it.

If you add or remove a Quicksilver package, change both `quickpack.yaml` and `build.zig.zon`. Then run `qpk lock`.

## Open items

| item | what closes it |
|---|---|
| The converters have no check against a real model layer in this repository. | A consumer test that compares `groups/quant/src/hint8_convert.zig` against `tests/ref/retrofit.zig` on one real layer of each converter, with a logged run. |
| Table rows in `groups/dense_int8/src/tune.zig` only cover `applegpu_g17d`; other M5-class GPUs use the fallback config. | Standard harness tile races on those GPUs, adding rows to `groups/dense_int8/src/tune.zig`. |

## Credits

- Apple's Metal Performance Primitives supply the `matmul2d` tensor op that the NAX kernels run.
- [MLX](https://github.com/ml-explore/mlx) (Apple, MIT) compiles and launches the kernels as custom Metal kernels.
- [mlx-serve](https://github.com/ddalcu/mlx-serve) (David Dalcu, MIT) defines the mlx-c bindings that `sdk.mlx` follows.
  The int8 entry point follows the output formula and the edge-tile store of mlx-serve's W8A8 GEMM. Many modules moved
  here from mlx-serve; [NOTICE](NOTICE) lists them.
- [TurboEXL3](https://github.com/davidtai/turboexl3) gave the package layout and the `sdk` contract.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party components keep their own licenses, which
NOTICE lists; the MIT text they use is in [LICENSE-MIT](LICENSE-MIT).
