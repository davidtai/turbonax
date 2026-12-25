# TurboNAX

<a id="what-it-holds"></a>

[Start here](docs/README.md#start-here) · [Kernel catalog](docs/kernels/README.md) · [Mode reference](docs/kernels/modes.md) · [Format specifications](docs/README.md#the-formats) · [Research report](docs/paper/README.md) · [Contributing](CONTRIBUTING.md)

TurboNAX is a Zig library that runs parts of a neural network on Apple's M5-class GPUs. A host application
such as mlx-serve supplies the model and the SDK. TurboNAX chooses specialized GPU functions called kernels.
MLX launches them through Metal. MLX calls the GPU's matrix units NAX.

A prompt gives the GPU many rows of data to multiply by the same weights. Generating one token often gives
it just one row. This difference shapes the choice between matrix multiplication (GEMM) and matrix-vector
multiplication (GEMV). The [walkthrough](docs/README.md#start-here) follows one layer through both cases.

[HINT8](docs/formats/hint8.md) stores signed 8-bit weights. [HINT4](docs/formats/hint4.md) stores 4-bit indices
and selectors that recover signed 8-bit values from a table. Both use a Hadamard transform to spread large
values across a block before quantization.

For integration, read [Requirements](#requirements), [Using it](#using-it) and [Tests](#tests).
TurboNAX shares its package layout with [TurboEXL3](https://github.com/davidtai/turboexl3).

## Why int8

On the M5 Ultra, the compute ceiling of int8 × int8 is 260.2 TOP/s, about twice the 130.6 TFLOP/s of bf16. The ceilings of
fp8 and fp4 are at the bf16 rate or below. So TurboNAX has int8 and bf16 GEMMs, and no fp8 or fp4 GEMM. "Measured
format rates" below gives the measurements and their sources.

To keep int8 accurate, the `HINT8` format rotates both operands with a signed block Hadamard transform, then quantizes
them with one f32 scale per 256-value block or per row. The int32 sums are exact and the f32 steps after them run in a
fixed order. So the int8 GEMMs and the quantizers can match a CPU reference (the host oracle) bit for bit
([docs/formats/hint8.md](docs/formats/hint8.md), [docs/integer-math.md](docs/integer-math.md)). Other kernels do not
give those bits. The W8A16 GEMVs multiply a float activation, and the int8 attention kernels are lossy. Each kernel page
under [docs/kernels/](docs/kernels/) says what its tests compare bit for bit.

## Requirements

- Zig 0.17.
- An M5-class GPU (GPU generation 17) with macOS 26.2 or later. `nax()` is true only there.
- MLX and mlx-c, linked by the consumer.
- libc.
- The `sdk` module (see "Using it").

## Using it

TurboNAX is one Zig module, `turbonax`, with its root at `src/root.zig`. Besides `std`, it imports one module that the
consumer supplies, `sdk`. The `sdk` that TurboNAX is tested against is the module of the mlx-serve plugin kit pinned
in `build.zig.zon` as `mlx_serve_kit`: what that kit's `src/kit.zig` exports (`mlx`, `mlx_device`, `log`, `nax_host`,
`blocks`, `system`) is the contract, and `zig build suite-check -Dsuite` compiles every use of it. A change that uses
a new `sdk` member moves that pin, in the same change, to a kit that has the member.

This repository does not ship an `sdk` module. The consumer passes one with the members TurboNAX uses; mlx-serve
defines `nax_host` in `src/sdk/nax_host.zig`. Pin the package by commit and hash in `build.zig.zon`.

```zig
.turbonax = .{
    .url = "https://github.com/davidtai/turbonax/archive/<commit>.tar.gz",
    .hash = "<the hash that zig fetch prints>",
},
```

Then create the module in `build.zig`, over your `sdk`. The package exports no module, because only the consumer has an
`sdk`. Here `sdk_root` is the module that you pass as `sdk`, and `consumer` is your module.

```zig
const dep = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
const nax = b.createModule(.{
    .root_source_file = dep.path("src/root.zig"),
    .target = target,
    .optimize = optimize,
    .link_libc = true,
    .imports = &.{.{ .name = "sdk", .module = sdk_root }},
});
consumer.addImport("turbonax", nax);
```

A call on an MLX stream `s` looks like this. The arguments are x, its scales, w, and its scales. `xq` is int8 [M, K],
`xs` is f32 [M], `wq` is int8 [N, K] and `ws` is f32 [N]. The caller frees `y` with `mlx_array_free`.

```zig
const turbonax = @import("turbonax");

if (!turbonax.nax()) return error.NoNax; // the kernels need the matrix units
const y = try turbonax.gemmI8(xq, xs, wq, ws, .bfloat16, s); // [M, N] bf16
```

Most entry points fail a call outside their limits with `error.TurboNaxBadShape`, and the entry point's refusal function
returns the reason in words. The `gather` entry points return null instead, and the caller then runs MLX's own gather. A
few checks return other named errors; for example, an invalid DET_I32 call returns `error.TurboNaxSlotScatterRefused`.
The first call for each config, N, K and output type compiles a Metal pipeline, and later calls with any M reuse it. The
dense GEMM's kernel cache holds 1,024 kernels, and one more fails with `error.TurboNaxTooManyKernels`. The batched GEMM
has its own cache of 256 kernels.

Several modules take a mutex around their kernel caches. They are `root.zig` (the dense GEMMs, the split-K pass, the
quantizer, the sign tables and the machine key), `w8a8`, `hint8_gemv`, `hint8_decode`, `hint8_w8a16_b256`,
`hint8_convert`, `hint8_moe_fused`, `bf16_moe`, `hint4l.moe`, the four `qwen4` modules and `qsa`. The other modules,
`batched`, `gather`, `hint8_moe` and the modules moved from mlx-serve, have no lock. Call those from one thread.

## The tuning table

`src/tune.zig` holds the table. Each row has a machine, an operand kind, N, K and `m_min`. `m_min` is the smallest M
that the row applies to. The row gives one kernel config. A call uses the first match in this order:

1. the row for its machine, kind, N and K with the largest `m_min` that is not above its M;
2. the machine's default row for the kind (N = K = 0), chosen the same way;
3. a fallback config (128 × 128 tiles, 8 SIMD groups).

The machine key is the GPU architecture string that MLX reports (`applegpu_g17d` on the M5 Ultra). All rows are for that
key. The 102 Inkling 2 rows of `rows` are 65 rows for the Inkling 2 Mini model's projections, 12 for its vision encoder,
23 for its DFlash2 and LM-head projections, and 2 for its bf16 router. The comments in `src/tune.zig` name each shape.
The router rows have `m_min` 512 (generic) and 1024 (split-K 2). The small-M router config, split-K 9, is the named
config `router_small_m`, outside the table.

| table | rows | shapes |
|---|---:|---|
| `rows` | 100 | GLM-5.3's 10 trunk projections at 1,024 to 16,384 rows, int8 and bf16 |
| `rows` | 102 | Inkling 2 Mini, as above |
| `rows` | 2 | Qwen4-35B-A3B's hyper-connection up projection (`hc_up`, N 8,192, K 256) |
| `rows` | 25 | DeepSeek-V4.1-Flash's five HINT8-RF trunk projections at 1,024 to 16,384 rows, int8 |
| `rows` | 4 | the square-size defaults below |
| `bmm_rows` | 10, and one default | GLM-5.3's attend_wk and w_v |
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

`zig build test` in this repository runs the tests that need no MLX. They cover the table's choice rule, the host
references, the kernel digests, the `hint8-rf` pack (`src/pack/`), the int8 formats' oracle (`w8a8_block_f64`), and
the HINT8 GEMV's float64 reference (`hint8_gemv_f64`). The digest test checks `src/digests.txt`, the sha256 of every
.metal file under `src/`. It fails when a kernel text changes without its line, or when a .metal file has no line.

The GPU tests need a NAX GPU and MLX linked into the test binary. `zig build suite -Dsuite -Dmlx-lib=<dir>` builds
them over the pinned kit (`src/tests.zig` over the `turbonax` module, and the kit's module made by the kit's own
`kitModule` over this tree) and runs them. `<dir>` holds `libmlx` and `libmlxc`. The step refuses an MLX build whose
stamp (`<dir>/../.version`) differs from the kit's `mlx.version` in `mlx`, `mlxc` or `patch`. `-Dslow-tests` adds the
tests that need tens of GB of Metal memory, and `-Dsuite-filter=<text>` keeps only the tests whose names hold <text>.
`zig build suite-check -Dsuite` compiles the suite without MLX, and CI runs it on each pull request. A consumer's
build gets the same graph from `suiteModule` in `build.zig`.

Zig runs only the tests of a binary's root module, so a consumer can also call the functions of `turbonax.suite` from
its own tests. The gathers' slow tests then read `slow_tests` from a `build_options` module that the consumer gives
`turbonax`. Each GPU test's name starts with `gpu-nax:`, and each one skips on a machine without NAX. Each kernel page
under [docs/kernels/](docs/kernels/) names the tests of its family and the entry points that have none.

Type any @min/@max result before arithmetic: a comptime bound narrows it.

## Open items

| item | what closes it |
|---|---|
| The converters have no check against a real model layer in this repository. | A consumer test that calls `suite.retrofitDiff` on one real layer of each converter, with a logged run. |
| Table rows in `src/tune.zig` only cover `applegpu_g17d`; other M5-class GPUs use the fallback config. | Standard harness tile races on those GPUs, adding rows to `src/tune.zig`. |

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
