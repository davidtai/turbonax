# TurboNAX

[Kernel catalog](docs/kernels/README.md) · [Mode reference](docs/kernels/modes.md) · [Format specifications](docs/README.md#the-formats) · [Research report](docs/paper/README.md)

TurboNAX is a Zig library of GEMM kernels for the matrix units of Apple's M5-class GPUs, and of the attention and
mixture-of-experts kernels that run around them. Apple's Metal tensor ops, such as `matmul2d` from Metal Performance
Primitives, run on these units. MLX calls the units NAX, and this README does the same. MLX launches every kernel as a
custom Metal kernel.

The library has dense int8 and bf16 GEMMs, whose kernel config comes from a table keyed by machine and shape. It defines
the int8 format `HINT8` (Hadamard int8) and the 4-bit format family `HINT4` (Hadamard int4 with a lookup table), with a
host oracle that computes their bits. Around them it has decode GEMVs, narrow GEMMs, mixture-of-experts kernels, Qwen4's
fused kernels and query-sparse attention. It also has the `hint8-rf` pack and the GPU converters that make the pack's
tensors. Other modules came from mlx-serve, such as the gathered MoE GEMMs and several attention kernels.
[docs/README.md](docs/README.md) is the index of the formats, the kernel families and the integer math.

TurboNAX is the NAX counterpart of [TurboEXL3](https://github.com/davidtai/turboexl3), the EXL3 kernel library for
Apple GPUs, and it shares that library's package layout. In this README, "we" are the TurboNAX maintainers.

## Why int8

On the M5 Ultra, the compute ceiling of int8 × int8 is 260.2 TOP/s, twice the 130.6 TFLOP/s of bf16. The ceilings of
fp8 and fp4 are at the bf16 rate or below. So TurboNAX has int8 and bf16 GEMMs, and no fp8 or fp4 GEMM. "Measured
format rates" below gives the measurements and their sources.

To keep int8 accurate, the `HINT8` format rotates both operands with a signed block Hadamard transform, then quantizes
them with one f32 scale per 256-value block or per row. The int32 sums are exact and the f32 steps after them run in a
fixed order. So the int8 GEMMs and the quantizers can match a host oracle bit for bit
([docs/formats/hint8.md](docs/formats/hint8.md), [docs/integer-math.md](docs/integer-math.md)). Other kernels do not
give those bits. The W8A16 GEMVs multiply a float activation, and the int8 attention kernels are lossy. Each kernel page
under [docs/kernels/](docs/kernels/) says what its tests compare bit for bit.

## What it holds

The table lists the kernel families, their main entry points and the page that describes each one.

| Family | Main entry points | Page |
|---|---|---|
| Dense GEMMs | `gemmI8`, `gemmI8Block`, `gemmBf16`, `quantizeI8`, the W8A8 tile | [docs/kernels/dense-gemm.md](docs/kernels/dense-gemm.md) |
| Decode GEMVs, 1 to 16 rows | `rotateHint8`, `gemvHint8`, `hint8_decode` | [docs/kernels/hint8-decode.md](docs/kernels/hint8-decode.md) |
| Narrow int8 GEMMs, 1 to 64 rows | `quantizeActSmallM`, `gemmI8Narrow`, `gemmI8NarrowFused` | [docs/kernels/narrow.md](docs/kernels/narrow.md) |
| HINT8 MoE | `hint8_moe_fused` | [docs/kernels/hint8-moe.md](docs/kernels/hint8-moe.md) |
| HINT4 MoE | `hint4l.moe` | [docs/kernels/hint4-moe.md](docs/kernels/hint4-moe.md) |
| Qwen4 kernels | `qwen4.hc`, `.epilogue`, `.ple`, `.gdn_chunk` | [docs/kernels/qwen4.md](docs/kernels/qwen4.md) |
| Attention | `qsa`, `nax_attention`, `lane_attn`, `qkv_mpp`, `int8_attn` | [docs/kernels/attention.md](docs/kernels/attention.md) |
| Gathered MoE GEMMs | `gather`, `decoded_gather` | [docs/kernels/gather.md](docs/kernels/gather.md) |
| Affine quantized matmuls | `lane_qmm`, `qmm_int8`, `qmv_nax2`, `vqmm_nax` | [docs/kernels/qmm.md](docs/kernels/qmm.md) |
| bf16 GEMMs | `batched.bmmBf16`, `mlx_gemm`, `narrow.gemmN32` (a 32-column bf16 GEMM, not a narrow int8 GEMM) | [docs/kernels/bf16-gemms.md](docs/kernels/bf16-gemms.md) |
| Pack and converters | `pack`, `hint8_convert` | [docs/kernels/pack.md](docs/kernels/pack.md) |

## Requirements

- Zig 0.17.
- An M5-class GPU (GPU generation 17) with macOS 26.2 or later. `nax()` is true only there.
- MLX and mlx-c, linked by the consumer.
- libc.
- The `sdk` module (see "Using it").

## Using it

TurboNAX is one Zig module, `turbonax`, with its root at `src/root.zig`. Besides `std`, it imports one module that the
consumer supplies, `sdk`. The `sdk` module must have these members.

| member | used by |
|---|---|
| `sdk.mlx`: the mlx-c bindings, as mlx-serve's `mlx/ffi.zig` declares them, with `check` and `getShape` | every module |
| `sdk.mlx_device.naxAvailable()` | every module |
| `sdk.log` (`info`, `warn`, `debug`) | `root`, `gather`, `nax_attention`, `int8_attn`, `lane_qmm` |
| `sdk.nax_host.fp4_scale_header`, `sigmoidTable`, and for the tests `clampedSwiGLU`, `fusedSwiGLU`, `slow_tests` | `gather` |
| `sdk.nax_host.steel` | `mlx_gemm`, `lane_qmm` |
| `sdk.nax_host.lane_int8_owners` | `lane_qmm` |
| `sdk.nax_host.rht` | `qmm_int8` |
| `sdk.nax_host.w8a8` | `int8_attn` |
| `sdk.nax_host.row_attn` | `lane_attn` |
| `sdk.nax_host.Scope`, `NaxCliState`, `nax_attention_cli`, `verifyQmmNaxAvailable` | `nax_attention` |

This repository does not ship an `sdk` module. The consumer passes one that has these members; mlx-serve defines
`nax_host` in `src/sdk/nax_host.zig`. Pin the package by commit and hash in `build.zig.zon`.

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

| table | rows | shapes | source |
|---|---:|---|---|
| `rows` | 100 | GLM-5.3's 10 trunk projections at 1,024 to 16,384 rows, int8 and bf16 | slot-shape bench, M5 Ultra, 2026-11-29 (UTC) |
| `rows` | 102 | Inkling 2 Mini, as above | a tile race on the M5 Ultra for the 2 rows at N 6,552 and 6,592, K 2,304, M ≥ 16,384 (no log in this repository); no run log for the other 100 |
| `rows` | 2 | Qwen4-35B-A3B's hyper-connection up projection (`hc_up`, N 8,192, K 256) | no run log in this repository |
| `rows` | 4 | the square-size defaults below | format sweep, M5 Ultra, 2026-11-28 (UTC) |
| `bmm_rows` | 10, and one default | GLM-5.3's attend_wk and w_v | batched slot-shape bench, M5 Ultra, 2026-11-30 (UTC) |
| `block_rows` | 50 | fold tiles for Inkling 2 (16), its vision encoder (12), DFlash2 (8) and Qwen4-35B-A3B (12), and 2 generic fallbacks | a tile race on the M5 Ultra; its log is not in this repository |

The four default rows are the square-size winners of the format sweep. Their rates are in TFLOP/s or TOP/s (source:
format sweep, M5 Ultra, 2026-11-28 (UTC)).

| kind | M | config | rate in the sweep |
|---|---|---|---:|
| int8 | below 8192 | 64 × 128 tiles, 8 SIMD groups, 8 × 8 tile blocks | 190.8 at 4096³ |
| int8 | 8192 and above | 256 × 128 tiles, 16 SIMD groups, row-major tiles | 236.0 at 8192³ |
| bf16 | below 8192 | 64 × 128 tiles, 4 SIMD groups, 8 × 8 tile blocks | 121.7 at 4096³ |
| bf16 | 8192 and above | 64 × 128 tiles, 4 SIMD groups, groups of 8 tile rows | 128.9 at 8192³ |

These defaults come from square shapes, so a large or non-square shape without its own rows can get a poor config.

A consumer's slot-shape bench fills the table with rows for real shapes. It runs every candidate config
(`tune.candidates`, 40 configs) on each of the consumer's shapes (N, K) and row counts. It prints one `TUNE` line for
each, with the best checked config. We add such a line to the table by hand, with a comment that names its run.

## Measured results

Each number in this README names its source, which is the measurement, the machine and the date. The run logs are not in this repository.

### Measured format rates

We measured each operand format's `matmul2d` rate on one M5 Ultra. The table measures the format-sweep kernels of the
GLM-5.3 plugin's test harness, not `gemmI8` or `gemmBf16`, and the sweep's int8 GEMM applies no scales. Each value is
the median of 11 timed runs of the best checked config at that size, in TFLOP/s (TOP/s for the integer formats).

| operands | compute ceiling | GEMM 4096³ | GEMM 8192³ | 8192³ / ceiling | GEMM 16384³ |
|---|---:|---:|---:|---:|---:|
| bf16 × bf16 | 130.6 | 121.7 | 128.9 | 98.7% | 42.5 |
| half × half | 130.6 | 121.9 | 128.1 | 98.1% | 42.4 |
| int8 × int8 | 260.2 | 190.8 | 236.0 | 90.7% | 138.1 |
| int8 × int4 | 245.2 | 160.5 | 202.6 | 82.6% | 196.8 |
| half × fp4 (e2m1) | 129.1 | 123.9 | 125.4 | 97.1% | 124.3 |
| fp4 × fp4 | 108.3 | 111.1 | 113.7 | 105.0% | 114.9 |
| fp8 e4m3 × e4m3 | 130.6 | 125.9 | 128.8 | 98.6% | 126.3 |
| fp8 e5m2 × e5m2 | 130.6 | 127.6 | 128.8 | 98.6% | 126.5 |
| half × MXFP4 | 112.4 | 92.6 | 92.3 | 82.1% | 86.9 |
| MXFP4 × MXFP4 | 79.9 | 70.6 | 71.9 | 90.0% | 72.2 |
| MLX bf16 matmul (reference) | Not measured | 111.8 | 123.1 | Not measured | 95.9 |

| columns | source |
|---|---|
| GEMM columns and the MLX row | format sweep, M5 Ultra, 2026-11-28 (UTC) |
| compute ceilings | compute-ceiling test, M5 Ultra, 2026-11-29 (UTC) |

At 16384³ the bf16, half and int8 GEMMs fall to 33% to 59% of their 8192³ rate, and half × MXFP4 falls 5.9%. MLX's bf16
matmul holds 95.9 at this size, so the drop is in the sweep's kernels. We have not found the cause.

The fp4 × fp4 GEMM is faster than its compute ceiling, so for this format the ceiling test is not an upper bound. The
ceiling test reads its operands from threadgroup memory, and the GEMM reads them from device tensors.

The first ceiling run ran only 64 loop iterations per config, because its iteration count overflowed a 32-bit integer.
The ceilings above come from the fixed count (256 to 2048 iterations). They are 0.3% to 0.9% above the first run (first
compute-ceiling test, M5 Ultra, 2026-11-28 (UTC)).

The MX forms carry one ue8m0 scale for each 32 values, and the tensor op applies it. They are slower than the plain
formats.

<details>
<summary>Method</summary>

- GEMM rate: each format's GEMM ran over a sweep of 22 to 27 configs. The configs vary the tile shape, the SIMD-group
  count, the K step, device or threadgroup-staged loads, and the tile order. Every config ran at M = N = K = 4096 and
  8192. The five best configs at 8192 also ran at 16384.
- Compute ceiling: each threadgroup loads one tile pair once. Then it runs the same tensor op 256 to 2048 times into
  one accumulator and stores the result once. The timed run includes that one load and store. The test ran one
  `matmul2d` over the threadgroup tile, or one smaller `matmul2d` for each SIMD group. It used 4 to 16 SIMD groups and
  2048 threadgroups. The MX forms read their operands and scales from device memory on every iteration.
- Correctness: every timed config was checked against a float64 product on the CPU. The GEMM check covers all outputs
  of a 256 × 256 × 512 product, and 64 sampled outputs of the timed run. The ceiling check covers the whole first tile,
  against the loop count times its float64 product. Integer outputs had to match exactly. A float output had to be
  within 1e-3 × Σ|xₖ·wₖ| + 1e-6 of the reference. No config failed its check.
- Timing: times are GPU timestamps (Metal's `GPUStartTime` and `GPUEndTime` of each command buffer), not wall-clock
  times. Each config ran 2 warm-up runs, then 11 timed runs. Each run was a separate `mlx_array_eval`, with its own
  command buffers.
- Operands: bf16 and half values were normal random values. int8 values were from -127 to 127 (from -8 to 8 for the
  ceiling). The 4-bit formats were random bytes. fp8 values were random bytes below 0x70, which are finite and not
  negative. MX scales were from 2^-7 to 2^7.

</details>

### Against mlx-serve's W8A8 GEMM

`gemmI8` applies one scale per row of x and one per row of w, once, after the int32 sum. mlx-serve's W8A8 GEMM uses the
same formula and the same order. A consumer's GPU test compared the two on the same int8 operands at GLM-5.3's 10
projection shapes and 5 row counts from 1,024 to 16,384. Every bf16 output had the same bits in all 50 cells. With
this table, `gemmI8` was faster in 40 cells and ran at 0.940× to 0.995× in the other 10 (W8A8 comparison, M5 Ultra,
2026-11-29 (UTC)). [docs/kernels/bf16-gemms.md](docs/kernels/bf16-gemms.md) gives the batched GEMM's measured speeds.

## Tests

`zig build test` in this repository runs the tests that need no MLX. They cover the table's choice rule, the host
references, the kernel digests, the `hint8-rf` pack (`src/pack/`), the int8 formats' oracle (`w8a8_block_f64`), and
the HINT8 GEMV's float64 reference (`hint8_gemv_f64`). The digest test checks `src/digests.txt`, the sha256 of every
.metal file under `src/`. It fails when a kernel text changes without its line, or when a .metal file has no line.

The GPU tests need a NAX GPU and MLX linked into the test binary. A consumer builds them over its own `sdk` with
`testModule` in `build.zig`, then links MLX (`libmlx`, `libmlxc`) and Metal. Zig runs only the tests of a binary's
root module, so a consumer can also call the functions of `turbonax.suite` from its own tests. Each GPU test's name
starts with `gpu-nax:`, and each one skips on a machine without NAX. Each kernel page under
[docs/kernels/](docs/kernels/) names the tests of its family and the entry points that have none.

Type any @min/@max result before arithmetic: a comptime bound narrows it.

## Open items

| item | what closes it |
|---|---|
| The converters have no check against a real model layer in this repository. | A consumer test that calls `suite.retrofitDiff` on one real layer of each converter, with a logged run. |
| No speed of `gemvHint8`, `gemmI8Narrow`, `gemmI8NarrowMulti3` or `quantizeActSmallM` is recorded in this README. | A bench run with a named log. |
| The 102 Inkling 2 rows and the 2 Qwen4 rows of `tune.rows`, and the 50 rows of `tune.block_rows`, name no run log. | A bench rerun for those shapes, with its log named in the comments. |
| `gemmI8` is slower than mlx-serve's W8A8 GEMM in 10 of GLM-5.3's 50 cells. | A kernel change for those 10 cells; more table rows do not close them. |
| The sweep's bf16, half and int8 GEMMs fall at 16384³. | A tile order that keeps the operands in cache; then the library takes it. |
| fp4 × fp4 beats its compute ceiling. | A ceiling test for fp4 that reads device tensors, as the GEMM does. |
| Only the M5 Ultra was measured. Other M5-class GPUs use the fallback config. | Bench runs on those GPUs, and their table rows. |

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
