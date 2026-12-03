# TurboNAX

TurboNAX is a Zig library of GEMM kernels for the matrix units of Apple's M5-class GPUs: dense GEMMs, and the
gathered (expert-indexed) GEMMs of mixture-of-experts layers. Apple's Metal tensor
ops, such as `matmul2d` from Metal Performance Primitives, run on these units. MLX calls the units NAX, and this README
does the same. MLX launches the kernels as custom Metal kernels. TurboNAX picks a kernel config for each GEMM from a
table keyed by machine and shape.

This is version 0.1.0, the first release (2026-11-28). On 2026-11-29 the library's correctness tests passed on one
M5 Ultra, through its first consumer (the GLM-5.3 plugin of CommunityServe). Its tuning table has only square-size
defaults, and no speed against mlx-serve's W8A8 GEMM has been measured yet. See "Open items".

TurboNAX is the NAX counterpart of [TurboEXL3](https://github.com/davidtai/turboexl3), the EXL3 kernel library for
Apple GPUs. Like TurboEXL3, it is one Zig module that imports an `sdk` module from its consumer.

## What it does

TurboNAX has two entry points. Both compute y = x · wᵀ, with the weight stored as [N, K], row by row.

| entry point | operands | sums | output |
|---|---|---|---|
| `gemmI8` | int8 x [M, K], int8 w [N, K], f32 scales xs [M] and ws [N] | int32, exact | T(float(sum) × xs[m] × ws[n]), in that order |
| `gemmBf16` | bf16 x [M, K], bf16 w [N, K] | f32 | T(sum) |

T is bf16, f16 or f32. M can be any row count. N can be any width. K must be a multiple of 64, from 64 to 65536.
This limit keeps every int32 sum below 2^31, with room to spare. The first call for each config, N, K and T compiles a
Metal pipeline. Later calls with any M reuse it.

A third entry point, `batched.bmmBf16`, runs one bf16 GEMM a batch for many batches in one launch, the batches on the
grid's z axis: y[b] = x[b] · w[b], f32 sums, T(sum), the products MLX's batched matmul takes (only each sum's order
differs). It reads every operand through its strides, so a strided view goes in without a copy: for example the heads
of a projection's output as x, and a slice of a stacked per-head weight as w. x is [B, M, K] or [1, B, M, K]; w is
[B, N, K] (`.nk`, y = x · wᵀ) or [B, K, N] (`.kn`, y = x · w); y is [B, M, N] (`.bmn`) or [M, B × N] (`.mbn`, each
row's batches side by side, as a following projection reads them). B is at most 1024; K is a multiple of 64. Its
configs come from `tune.bmm_rows`; it takes no split-K, because the batches fill the grid.
On GLM-5.3's per-head pair (64 heads, 1,024 to 16,384 rows, M5 Ultra, 2026-11-30), the table's configs ran 1.47× to
1.59× MLX's batched matmul on the same views for attend_wk (K 192, N 512: 74.6% to 78.9% of the compute floor), and
1.60× to 2.02× MLX's batched matmul plus the transpose copy its output needs for w_v (K 512, N 256, written as
[M, 64 × 256]: 81.7% to 93.4% of the compute floor). The compute floor is the GEMM's FLOPs at 130.6 TFLOP/s.

A call outside these limits fails with `error.TurboNaxBadShape`. The function `refusal` returns the reason in words,
or null for a call that it takes. `gemmWith` also prints the reason to stderr.

The int8 entry point uses one scale for each row of x and one for each row of w. It applies both scales once, after
the int32 sum. mlx-serve's W8A8 GEMM uses the same formula and the same order. On 2026-11-29 the consumer's test
`gpu-g53: nax vs w8a8` compared the two on the same int8 operands at 10 GLM-5.3 projection shapes and 1,024 to 16,384
rows. Every bf16 output had the same bits.

`gemmI8` computes the `RF` fold of [docs/int8-formats.md](docs/int8-formats.md), for any rotation. The caller rotates
and quantizes both operands. mlx-serve's W8A8 path uses `I8-H256-RF`, with the differences that the file's
"Conformance" section lists. That file is the one definition of every int8 format name, its rotation and its mapping to published names.

### The block folds (`gemmI8Block`) and `HINT8`

`HINT8` (`turbonax.hint8Format(K)` / `w8a8_block_f64.Format.hint8(K)`, [docs/int8-formats.md](docs/int8-formats.md)) is
256-block integer quantization (or layer width when K <= 256) with Hadamard rotation: `I8-H256-B256F` when K > 256 and
256 divides K, `I8-H<K>-RF` when K <= 256 is a power of two, and `I8-H<b>-B<b>F` at the largest power-of-two b <= 256
dividing K otherwise.

`gemmI8Block` computes the `B` and `B/R` block folds of [docs/int8-formats.md](docs/int8-formats.md) on int8 operands
that the caller rotated and quantized: an f32 scale a row a K-block (`B`, or activation block scales with per-row
weight scales `B/R`), at K-blocks of 32, 64, 128 and 256. Each block runs as one exact int32 sum; at its end the fold
adds it into the thread's f32 accumulator. Per-block scales are block-major ([K / b, M] and [K / b, N]).
`tune.withFormat(cfg, format)` sets a config's fold from a format; `blockConfigFor` gives the table's tile
(`tune.block_rows`). Two layouts:

- **Layout C** (config mode 2, `src/kernels/gemm.metal` MODE 2): the cooperative tile of `gemmI8` (including 128 x 64
  at 8 SIMD groups = 32 accumulators a thread), one `multiply` run a block (no reset), multi-block scale staging in
  threadgroup memory (one prologue barrier and zero in-loop barriers up to 16 K-blocks), and split-K (each slice folds
  its blocks in order, then the slices add in order).
- **Layout S** (config mode 3, `src/w8a8/w8a8_fold.metal`): the dense form of mlx-serve's grouped int8 kernel
  `w8a8_gqmm`: a 64 x 128 tile of 8 SIMD groups, each with its own 16 x 64 x 32 MMA, the weights and their block scales
  staged in threadgroup memory, double-buffered. N must be a multiple of 64 (a last tile of 64 columns runs half its
  SIMD groups).

In the reference order (no split) every output has the bits of `w8a8_block_f64.fold`; a split gives that function's
split order. `refusalBlock` names each refusal.

`quantizeI8(x, format, side)` is the formats' quantizer on the GPU (`src/w8a8/w8a8_quant.metal`, one row a
threadgroup): the H<h> rotation, then the F quantizer, from a bf16 or f32 operand, with the codes and f32 scales of
`w8a8_block_f64.quantize` bit for bit, in `gemmI8Block`'s layouts (and `gemmI8`'s for a row-scaled name).
It stands alone, so its time is an upper bound on a quantizer fused into the kernel that writes the operand.

### The gathered GEMMs (`turbonax.gather`)

`src/gather/` holds the NAX gathers that mlx-serve served from its own tree until 2026-11-29, moved unchanged but for
their imports: the sorted gather, the row-mapped gather, the paired gate/up with its SwiGLU epilogues (a clamp limit,
per-row weights, NVFP4 per-expert scales, DeepSeek-V4.1's routed epilogue), and the staged schedule with its
token-order down scatter. Every format: affine 2, 3, 4 and 8 bits at groups of 32, 64 and 128, MXFP4 and NVFP4. A
kernel takes the format as its group size (`GS`), never as a second kernel. Each entry returns null where it does not
take a call, and its caller runs MLX's own gather there. The first call of each kernel and shape class runs a canary
against MLX's gather; a canary that fails turns that class off.

### The W8A8 tile (`turbonax.w8a8`)

`src/w8a8/` holds mlx-serve's W8A8 int8 GEMM, moved unchanged: the same formula and order as `gemmI8`, so the same
bits (the test `gpu-nax: w8a8 tile matches gemmI8`), on one tile shape a row count (BM 128 x BN 64 below 8,192
rows, 64 x 128 from there), with a plain and a SwiGLU epilogue.

### The int8 formats' oracle (`turbonax.w8a8_block_f64`)

`src/w8a8/w8a8_block_f64.zig` computes the formats of [docs/int8-formats.md](docs/int8-formats.md) on the host, to
the bit, with no MLX: `HINT8` (`Format.hint8(K)`), the names and their code forms, the H<h> rotation, the F quantizer
(the codes and f32 scales a conforming quantizer gives), the R, B and B/R folds in the reference order or a split-K
order, and the benchmark's arm list (`armsFor`). Its `study` takes a consumer's host operands (an input and an exact
weight) and gives each arm's relative l2 and max error against their float64 product, the worst 1% of rows, and the
planted controls that must fail.

## What it does not do

TurboNAX has none of these parts:

- a quantizer fused into another kernel (`quantizeI8` is a standalone pass);
- GEMV kernels for decode rows.

## Why int8

On the M5 Ultra, the compute ceiling of int8 × int8 is 260.2 TOP/s, twice the 130.6 TFLOP/s of bf16. The ceilings of
fp8 and fp4 are at the bf16 rate or below. So TurboNAX has an int8 GEMM and a bf16 GEMM, and no fp8 or fp4 GEMM. The
fp8 and fp4 rates in the table below are measurements only.

## Requirements

- Zig 0.17.
- An M5-class GPU (GPU generation 17) with macOS 26.2 or later. `nax()` is true only there.
- MLX and mlx-c, linked by the consumer.
- libc.
- The `sdk` module (see "Using it").

## Measured format rates

We measured each operand format's `matmul2d` rate on one Apple M5 Ultra with macOS 27.2.1. The GEMM columns are from
2026-11-28, and the compute ceilings from 2026-11-29. The table measures our format-sweep kernels, which live in our
bench harness and not in this library. It does not measure `gemmI8` or `gemmBf16`. The sweep's int8 GEMM writes
int32 sums and applies no scales.

Each value is the median of 11 timed runs of the best checked config at that size, in TFLOP/s (TOP/s for the integer
formats).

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

Four results need a note:

- At 16384³ the bf16, half and int8 GEMMs fall to 33–59% of their 8192³ rate. half × MXFP4 falls 5.9%. MLX's bf16
  matmul holds 95.9 at this size, so the drop is in the sweep's kernels. We have not found the cause.
- The fp4 × fp4 GEMM is faster than its compute ceiling. So, for this format, the ceiling test is not an upper bound.
  The ceiling test reads its operands from threadgroup memory, and the GEMM reads them from device tensors.
- The first ceiling run, in the GLM-5.3 harness, ran only 64 loop iterations a config, because its iteration count
  overflowed a 32-bit integer. The ceilings above come from the fixed count (256 to 2048 iterations). They are 0.3% to
  0.9% above the first run.
- The MX forms carry one ue8m0 scale for each 32 values, and the tensor op applies it. They are slower than the plain
  formats.

### Method

- **GEMM rate.** Each format's GEMM ran over a sweep of 22 to 27 configs. The configs vary the tile shape, the
  simdgroup count, the K step, device or threadgroup-staged loads, and the tile order. Every config ran at
  M = N = K = 4096 and 8192. The five best configs at 8192 also ran at 16384.
- **Compute ceiling.** Each threadgroup loads one tile pair once. Then it runs the same tensor op 256 to 2048 times
  into one accumulator and stores the result once. The timed run includes that one load and store. The test ran one `matmul2d` over the threadgroup tile, or one smaller
  `matmul2d` for each simdgroup, at 4 to 16 simdgroups, on 2048 threadgroups. The MX forms read their operands and
  scales from device memory on every iteration.
- **Correctness.** Every timed config was checked against a float64 product on the CPU. The GEMM check covers all
  outputs of a 256 × 256 × 512 product, and 64 sampled outputs of the timed run. The ceiling check covers the whole
  first tile, against the loop count times its float64 product. Integer outputs had to match exactly. A float output
  had to be within 1e-3 × Σ|xₖ·wₖ| + 1e-6 of the reference. No config failed its check.
- **Timing.** Times are GPU timestamps (Metal's `GPUStartTime` and `GPUEndTime` of each command buffer), not
  wall-clock times. Each config ran 2 warm-up runs, then 11 timed runs. Each run was a separate `mlx_array_eval`, with
  its own command buffers.
- **Operands.** bf16 and half values were normal random values. int8 values were from -127 to 127 (from -8 to 8 for
  the ceiling). The 4-bit formats were random bytes. fp8 values were random bytes below 0x70, which are finite and not
  negative. MX scales were from 2^-7 to 2^7.

## Using it

TurboNAX is one Zig module, `turbonax`, with its root at `src/root.zig`. Besides `std`, it imports one module that the
consumer supplies, `sdk`. The `sdk` module must have these members:

- `sdk.mlx` holds the mlx-c bindings, as mlx-serve's `mlx/ffi.zig` declares them, with `check` and `getShape`.
- `sdk.mlx_device` holds `naxAvailable()`, the test for a NAX GPU.
- `sdk.log` (`info`, `warn`) and `sdk.nax_host`, which the gathers read: `fp4_scale_header` (the consumer's one fp4
  and fp8 scale decode, MLX's reads, which every gather kernel prefixes), `sigmoidTable` (the paired gather's bf16
  sigmoid table), and for the tests `clampedSwiGLU`, `fusedSwiGLU` and `slow_tests`. mlx-serve's is
  `src/sdk/nax_host.zig`.

The root module of the mlx-serve plugin kit has all of them. So an mlx-serve plugin passes the kit's root module as
`sdk`. Pin the package by commit and hash in `build.zig.zon`:

```zig
.turbonax = .{
    .url = "https://github.com/davidtai/turbonax/archive/<commit>.tar.gz",
    .hash = "<the hash that zig fetch prints>",
},
```

Then create the module in `build.zig`, over your `sdk`. The package exports no module, because only the consumer has
an `sdk`. Here `kit_root` is the plugin kit's root module and `consumer` is your module:

```zig
const dep = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
const nax = b.createModule(.{
    .root_source_file = dep.path("src/root.zig"),
    .target = target,
    .optimize = optimize,
    .link_libc = true,
    .imports = &.{.{ .name = "sdk", .module = kit_root }},
});
consumer.addImport("turbonax", nax);
```

A call on an MLX stream `s`. The arguments are x, its scales, w, and its scales: `xq` is int8 [M, K], `xs` f32 [M],
`wq` int8 [N, K] and `ws` f32 [N]. The caller frees `y` with `mlx_array_free`.

```zig
const turbonax = @import("turbonax");

if (!turbonax.nax()) return error.NoNax; // the kernels need the matrix units
const y = try turbonax.gemmI8(xq, xs, wq, ws, .bfloat16, s); // [M, N] bf16
```

The kernel cache holds 256 kernels, one for each kind and config. One more fails with `error.TurboNaxTooManyKernels`.
The cache has no lock, so make the calls from one thread.

## The tuning table

`src/tune.zig` holds the table. Each row has a machine, an operand kind, N, K and `m_min`. `m_min` is the smallest M
that the row applies to. The row gives one kernel config. A call uses the first match in this order:

1. the row for its machine, kind, N and K with the largest `m_min` that is not above its M;
2. the machine's default row for the kind (N = K = 0), chosen the same way;
3. a fallback config (128 × 128 tiles, 8 simdgroups).

The machine key is the GPU architecture string that MLX reports (`applegpu_g17d` on the M5 Ultra). For that key the
table holds 100 rows for real shapes: GLM-5.3's 10 trunk projections at 1,024 to 16,384 rows, int8 and bf16, each the
best checked config of a measured slot-shape bench (2026-11-29). Most of them take 256 × 64 tiles with 8 simdgroups.
Below them are four default rows, the square-size winners of the format sweep:

| kind | M | config | rate in the sweep |
|---|---|---|---:|
| int8 | below 8192 | 64 × 128 tiles, 8 simdgroups, 8 × 8 tile blocks | 190.8 at 4096³ |
| int8 | 8192 and above | 256 × 128 tiles, 16 simdgroups, row-major tiles | 236.0 at 8192³ |
| bf16 | below 8192 | 64 × 128 tiles, 4 simdgroups, 8 × 8 tile blocks | 121.7 at 4096³ |
| bf16 | 8192 and above | 64 × 128 tiles, 4 simdgroups, groups of 8 tile rows | 128.9 at 8192³ |

A shape without its own rows takes these defaults. They come from square shapes, so a large or non-square call can
get a poor config.

A consumer's slot-shape bench fills the table with rows for real shapes. It runs every candidate config
(`tune.candidates`) on each of the consumer's shapes (N, K) and row counts, and prints one `TUNE` line for each, with
the best checked config. We add such a line to the table by hand, with a comment that names its run.

## Tests

The GPU tests need a NAX GPU and MLX linked into the test binary. A consumer builds them over its own `sdk` with
`testModule` in `build.zig`, then links MLX (`libmlx`, `libmlxc`) and Metal. Zig runs only the tests of a binary's
root module. So a consumer can also call the functions of `turbonax.suite` from its own tests.
`zig build test` in this repository runs the tests that need no MLX: the table's choice rule, the host references and
the int8 formats' oracle (`w8a8_block_f64: ...`: `HINT8`, the names, the rotation's known answers, the quantizers'
bounds, the folds against their exact sums, and three plants that must fail).

Each GPU test's name starts with `gpu-nax:`. On a machine without NAX, each one skips.

| test | what it checks |
|---|---|
| `gpu-nax: gemm int8 correct`, `gpu-nax: gemm bf16 correct` | every candidate config at a full-tile shape and an edge shape, every output; the table's path; a wrong input that the check must reject (each x row moved by one); the refusals |
| `gpu-nax: bmm bf16 correct` | the batched GEMM through strided views (64 heads: the heads of a projection's output times a slice of a stacked weight, both weight layouts and both output layouts, at N 512 or 256 and at N 200, off every tile width), every candidate config at an edge and a full row count, every output of four batches; the table's path at 1 and 4098 rows, its float64 distance no larger than 1.1 × MLX's batched matmul's on the same views, and once with an f16 output; two wrong inputs the check must reject (x rows moved by one, the weight slice one row late); the refusals |
| `gpu-nax: w8a8 tile matches gemmI8` | the W8A8 tile against `gemmI8` at DeepSeek-V4.1's int8 reductions and both tile heights: the same bits, every output in the bound; a plant (x rows one late) |
| `gpu-nax: quantizeI8: ...` | `HINT8` and every benchmark arm's quantizer at K 1,152, 2,304 and 3,072 on both sides, bf16 and f32 in, on uneven rows, a spike, a zero block, subnormals and ties: the oracle's codes and f32 scales bit for bit; a plant (the reference unrotated); the refusals |
| `gpu-nax: gemmI8Block: ...` | `HINT8` (`B256F`) and every `B` / `B/R` block fold (b 32, 64, 128, 256) on every block candidate (layout C including 128 × 64 sg8 and split-K, layout S), on full and edge tiles and a one-row call: every checked output has the oracle's bits (`w8a8_block_f64.fold`); plants (x rows one late, the next block's scales); the refusals |
| `gpu-nax: gather: ...` (14) | the gathers' tests as mlx-serve ran them: bit for bit against MLX's gather and the composed projections, every fp4 code, NaN rows, the per-expert scales, the staged schedule at DeepSeek-V4.1's experts, a planted plan mismatch, the planner, the canary latch |
| `gpu-nax: gather: ... float64 ...` (2) | the sorted, row-mapped and paired gathers against float64 on every format and with NVFP4 per-expert scales; plants (experts shifted by one, a late row map, a dropped scale) |

`zig build test` here also checks `src/digests.txt`: the sha256 of every .metal file under `src/`.

The correctness tests use these bounds:

- **int8 with unit scales.** Each f32 output must equal its int32 sum exactly.
- **int8 with random scales.** The CPU computes T(float(sum) × xs × ws) in f32. Each output must be within one unit in
  the last place of T of that value.
- **bf16.** Each output must be within 1e-3 × Σ|xₖ·wₖ| of the float64 product, plus the output type's own rounding.

## Source layout

| file | what it holds |
|---|---|
| `src/root.zig` | the entry points, the shape limits, the kernel cache, and the machine key |
| `src/tune.zig` | the tuning table, its choice rule, and the candidate configs |
| `src/kernels/gemm.metal`, `src/kernels/reduce.metal` | the library's GEMM kernel, and the split-K pass that adds its K slices |
| `src/mpp.metal`, `src/sources.zig` | the one header of every tensor-op kernel (the tensor ops include and the held-element rule: `tnx_held`, `tnx_held_mask`, `TNX_FOR_HELD`), and the embedded Metal texts |
| `src/mpp_layout.zig`, `src/mpp_layout.metal` | the layout test: every launched (descriptor, simdgroups, types) against this OS's MPP map |
| `src/gather/` | the gathered MoE GEMMs (`gather.zig`, seven .metal files) and their float64 tests (`reference.zig`) |
| `src/w8a8/` | the W8A8 int8 tile GEMM and its epilogues |
| `src/inkling2/` | Inkling 2 Mini's kernels outside mlx-serve's exact path (moved from mlx-serve, as Metal texts): the tensor-unit relative read, the tiled message gates, the grouped int8 expert GEMM and its epilogues, the int8 Markov fold |
| `src/digests.txt`, `src/digests.zig` | the kernel texts' sha256 and their test |
| `src/suite.zig` | the correctness tests, as functions |
| `src/batched/batched.zig`, `src/batched/bmm.metal` | the batched GEMM over strided views, and its kernel |
| `src/batched/batched_f64.zig` | the batched GEMM's correctness test against float64, as a function |
| `src/tests.zig` | the package's test root |
| `src/host.zig`, `src/arrays.zig` | random operands and the CPU references; their MLX arrays |

## Open items

| item | what closes it |
|---|---|
| Against mlx-serve's W8A8 GEMM, on GLM-5.3's 10 shapes × 5 row counts with this table (measured, nothing building beside it): the same output bits in all 50 cells, faster in 40, and 0.940× to 0.995× in the other 10. | A kernel change for those 10 cells; more table rows don't close them. |
| Only GLM-5.3's shapes have rows. | A consumer's slot-shape bench for its own shapes. |
| The sweep's bf16, half and int8 GEMMs fall at 16384³. | A tile order that keeps the operands in cache; then the library takes it. |
| fp4 × fp4 beats its compute ceiling. | A ceiling test for fp4 that reads device tensors, as the GEMM does. |
| Only the M5 Ultra was measured. Other M5-class GPUs use the fallback config. | Bench runs on those GPUs, and their table rows. |

## Credits

- Apple's Metal Performance Primitives supply the `matmul2d` tensor op that every kernel here runs.
- [MLX](https://github.com/ml-explore/mlx) (Apple, MIT) compiles and launches the kernels as custom Metal kernels.
- [mlx-serve](https://github.com/ddalcu/mlx-serve) (David Dalcu, MIT) defines the mlx-c bindings that `sdk.mlx`
  follows. Its plugin kit supplies them to a plugin. The int8 entry point follows the output formula and the edge-tile
  store of mlx-serve's W8A8 GEMM.
- [TurboEXL3](https://github.com/davidtai/turboexl3) gave the package layout and the `sdk` contract.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
