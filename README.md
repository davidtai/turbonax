# TurboNAX

"We" are the TurboNAX maintainers. TurboNAX is a library for production consumers.

TurboNAX is a Zig library of GEMM kernels for the matrix units of Apple's M5-class GPUs. Apple's Metal tensor ops,
such as `matmul2d` from Metal Performance Primitives, run on these units. MLX calls the units NAX, and this README does
the same. MLX launches every kernel as a custom Metal kernel. TurboNAX picks a kernel config for each dense GEMM from a
table keyed by machine and shape.

The library has dense int8 and bf16 GEMMs, block-scaled int8 GEMMs, a GPU quantizer, HINT8 decode GEMVs (1 to 16 rows),
and a small-M narrow int8 GEMM with its quantizer (1 to 64 rows). It also holds the gathered GEMMs of mixture-of-experts
layers and other NAX kernels that mlx-serve moved here. The `hint8-rf` pack format (reader and writer) and the GPU
converters that make its tensors from NVFP4, MXFP8 and 8-bit affine weights are also here.
[docs/formats/hint8.md](docs/formats/hint8.md) defines every int8 format name that the kernels compute (the old path
[docs/int8-formats.md](docs/int8-formats.md) points there). [docs/README.md](docs/README.md) is the index of the
formats, the kernel families and the integer math that the kernels use.

TurboNAX is the NAX counterpart of [TurboEXL3](https://github.com/davidtai/turboexl3), the EXL3 kernel library for
Apple GPUs. Like TurboEXL3, it is one Zig module that imports an `sdk` module from its consumer.

## What it does

Every dense entry point computes y = x · wᵀ, with the weight stored as [N, K], row by row. T is the output type: bf16,
f16 or f32.

| entry point | operands | sums | output | rows M |
|---|---|---|---|---|
| `gemmI8` | int8 x [M, K], int8 w [N, K], f32 scales xs [M] and ws [N] | int32, exact | T(float(sum) × xs[m] × ws[n]), in that order | any |
| `gemmBf16` | bf16 x [M, K], bf16 w [N, K] | f32 | T(sum) | any |
| `gemmI8Block` | int8 x and w, f32 scales per row and K-block | int32 per block, f32 across blocks | T(acc) | any |
| `gemvHint8` | bf16 or f32 x [M, K], HINT8 int8 w [N, K], f32 ws | f32 | T(sum) | 1 to 16 |
| `gemmI8Narrow` | int8 x and w, RF or B256F scales | int32 (RF) or int32 per 256-block, f32 across blocks (B256F) | T(acc) | 1 to 64 |
| `batched.bmmBf16` | bf16 x [B, M, K], bf16 w [B, N, K] or [B, K, N] | f32 | T(sum) | any |

For `gemmI8`, `gemmBf16` and `gemmI8Block`, N can be any width. K must be a multiple of 64, from 64 to 65536. This limit
keeps every int32 sum below 2^31, with room to spare. The first call for each config, N, K and T compiles a Metal
pipeline. Later calls with any M reuse it.

A call outside the limits fails with `error.TurboNaxBadShape`. Each entry point has a refusal function that returns
the reason in words, or null for a call that it takes. For example, `refusal` covers `gemmI8` and `gemmBf16`, and
`refusalGemvHint8` covers `gemvHint8`. `gemmWith` and the HINT8 entry points also print the reason to stderr.

The int8 entry point uses one scale for each row of x and one for each row of w. It applies both scales once, after
the int32 sum. mlx-serve's W8A8 GEMM uses the same formula and the same order. A consumer's GPU test
compared the two on the same int8 operands at 10 GLM-5.3 projection shapes and 1,024 to 16,384
rows. Every bf16 output had the same bits in all 50 cells. Source: W8A8 comparison, M5 Ultra, 2026-11-29 (UTC).

Each number in this README names its source: the measurement, the machine and the date. The run logs are not in this
repository.

`gemmI8` computes the `RF` fold of [docs/int8-formats.md](docs/int8-formats.md), for any rotation. The caller rotates
and quantizes both operands. mlx-serve's W8A8 path uses `I8-H256-RF`, with the differences that the file's
"Conformance" section lists.

### The batched GEMM (`turbonax.batched`)

`batched.bmmBf16` runs one bf16 GEMM a batch for many batches in one launch, with the batches on the grid's z axis. It
computes y[b] = x[b] · w[b] with f32 sums. The products are the ones MLX's batched matmul takes; only each sum's order
differs. It reads every operand through its strides, so a strided view goes in without a copy.

The shapes are as follows:

- x is [B, M, K] or [1, B, M, K].
- w is [B, N, K] (`.nk`, y = x · wᵀ) or [B, K, N] (`.kn`, y = x · w).
- y is [B, M, N] (`.bmn`) or [M, B × N] (`.mbn`, each row's batches side by side).
- B is at most 1024, and K is a multiple of 64.

Its configs come from `tune.bmm_rows`. It takes no split-K, because the batches fill the grid.

We timed the table's configs on GLM-5.3's per-head pair (64 heads, 1,024 to 16,384 rows) against the served MLX call
on the same views. For w_v, the served call includes the transpose copy that its output needs. The compute floor is the
GEMM's FLOPs at 130.6 TFLOP/s.

| projection | N | K | speed against the served MLX call | share of the compute floor |
|---|---:|---:|---:|---:|
| attend_wk | 512 | 192 | 1.47× to 1.59× | 74.6% to 78.9% |
| w_v | 256 | 512 | 1.60× to 2.02× | 81.7% to 93.4% |

Source: batched slot-shape bench, M5 Ultra, 2026-11-30 (UTC).

### The block folds (`gemmI8Block`) and `HINT8`

`HINT8` is the library's default int8 format. `turbonax.hint8Format(K)` and `w8a8_block_f64.Format.hint8(K)` return
it. It is 256-block integer quantization with a Hadamard rotation, and it depends on K:

| K | format |
|---|---|
| K > 256 and 256 divides K | `I8-H256-B256F` |
| K ≤ 256 and K is a power of two | `I8-H<K>-RF` |
| otherwise | `I8-H<b>-B<b>F`, with b the largest power of two ≤ 256 that divides K |

`gemmI8Block` computes the `B` and `B/R` block folds of [docs/int8-formats.md](docs/int8-formats.md). The caller
rotates and quantizes both operands. The fold takes one f32 scale a row a K-block (`B`), or activation block scales
with per-row weight scales (`B/R`). K-blocks are 32, 64, 128 or 256 values. Each block runs as one exact int32 sum. At
the end of the block, the fold adds it into the thread's f32 accumulator. Per-block scales are block-major
([K / b, M] and [K / b, N]).

`tune.withFormat(cfg, format)` sets a config's fold from a format. `blockConfigFor` gives the table's tile from
`tune.block_rows`. Two layouts exist:

- Layout C (config mode 2, `src/kernels/gemm.metal` MODE 2) uses the cooperative tile of `gemmI8`. It runs one
  `multiply` a block, stages the block scales in threadgroup memory, and supports split-K. With a split, each slice
  folds its blocks in order, and then the slices add in order.
- Layout S (config mode 3, `src/w8a8/w8a8_fold.metal`) is the dense form of a grouped (MoE) int8 kernel
  of mlx-serve's Inkling 2 path. It uses a 64 × 128 tile of 8 SIMD groups, each with its own 16 × 64 × 32 MMA. N must be a multiple of 64.

In the reference order (no split), every output has the bits of `w8a8_block_f64.fold`. A split gives that function's
split order. `refusalBlock` names each refusal.

`quantizeI8(x, format, side)` is the formats' quantizer on the GPU (`src/w8a8/w8a8_quant.metal`, one row a
threadgroup). It applies the H<h> rotation and then the F quantizer to a bf16 or f32 operand. Its codes and f32 scales
are the bits of `w8a8_block_f64.quantize`, in `gemmI8Block`'s layouts, or in `gemmI8`'s layouts for a row-scaled
name. It is a standalone pass.

### The HINT8 decode GEMV (`gemvHint8`)

`gemvHint8` serves decode and verify rows (M = 1 to 16) on HINT8 weights. It does not quantize the activation. The
weight is int8 [N, K] in the `HINT8` (block-scaled) or `HINT8-RF` (row-scaled) format of K. The kernel finds the scale
layout from the shape of `ws`:

- `ws` [K / B, N] is block-scaled. B is the format's block. The output is the sum over blocks of ws[b, n] × (x_rot · w).
- `ws` [N] is row-scaled. The output is ws[n] × (x_rot · w).

The entry points in `src/w8a8/hint8_gemv.zig`, also exported from `root.zig`, are:

| function | what it does |
|---|---|
| `rotateHint8X(x)` | rotates x [M, K] by the format's H<h> into a bf16 `x_rot` |
| `rotateHint8XWithDtype(x, dt)` | the same, into bf16, f16 or f32 |
| `rotateHint8(x, h, dt)` | rotates by an explicit h of 64, 128 or 256; M has no upper limit here |
| `gemvHint8(x, wq, ws)` | `rotateHint8X`, then `gemvHint8PreRotated` |
| `gemvHint8PreRotated(x_rot, wq, ws)` | the GEMV over an `x_rot` that the caller rotated once for several weights |
| `gemvHint8PreRotatedWithOptsNsg(..., nsg)` | the same, with 2 or 4 SIMD groups a threadgroup (4 is the default); any other count is refused |
| `gemvHint8PreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01)` | one launch over three inputs: rows [0, n0) read x0, [n0, n01) read x1, the rest read x2 |
| `gemvHint8Multi3PreRotatedWithOptsNsg(..., nsg)` | the same, with an explicit SIMD-group count of 2 or 4 |

The rotation runs in f32 (`src/w8a8/hint8_gemv.metal`, `HINT8_STEP` 1). The GEMV (`HINT8_STEP` 2, and 5 for Multi3)
reads `x_rot` as bf16 or f32 and accumulates in f32. Row-scaled weights with a 256-value format block use a 128-value
inner block at M ≥ 4 (`resolveRowBBlk`), for occupancy. The inner block sets the f32 sum order of each row, so on those
weights the same row can give different output bits at M ≤ 3 and at M ≥ 4. Block-scaled weights keep the format's
block at every M.

### The narrow GEMM and the small-M quantizer (`gemmI8Narrow`, `gemmI8NarrowMulti3`, `quantizeActSmallM`)

`quantizeActSmallM(x, block_scaled, s)` rotates and quantizes 1 to 64 activation rows (`narrow_max_m = 64`) in one pass.
It always uses the H256 rotation, so K must be a multiple of 256. Its output is `I8-H256-RF` (scales [M], launching
`min(K / 256, 16)` SIMD groups per row with vectorized `uint4`/`float4` loads) or `I8-H256-B256F` (scales [M, K / 256]).
The codes and scales match `w8a8_block_f64.quantizeActSmallMOracle` bit for bit.

`gemmI8Narrow(xq, xs, wq, ws, out, s)` multiplies those codes by int8 weights on a `BM × 64` NAX tile with 4 SIMD groups.
`gemmI8NarrowWithOpts` also takes `BN` (32, 64, or 128) and `NSG` (2 or 4). `selectNarrowBmFor` picks the M-tile height:

- `BM = 16` for `M ≤ 16`: per-SIMD-group `matmul2d(16, BN, 32)` with threadgroup reduction (`BN = 128` requires `NSG = 2`; `N` must be a multiple of `BN`).
- `BM = 32` for `M = 17..32` and `BM = 64` for `M = 33..64`: cooperative `execution_simdgroups<NSG>` (`matmul2d(BM, BN, 256)` for B256F; `dynamic_extent` for RF with `dT.store` on full tiles), zero threadgroup reduction SRAM. At `BM = 64` and `BN = 128`, `NSG` is promoted to 4; `N ≥ BN` with `BN | N` (or `64 | N` when `BN = 128`).
- The tile depends on M alone. `RF` output has the same bits at every tile (int32 sums, the same epilogue). `B256F` output at M 17 to 32 differs from the earlier two `BM = 16` tiles, because the fold order differs (below).

`gemmI8NarrowMulti3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, s)` and `gemmI8NarrowMulti3WithOpts` (`NARROW_OP` 3)
run one launch over three quantized inputs of identical shape and dtype: columns `[0, n0)` read `(xq0, xs0)`,
`[n0, n01)` read `(xq1, xs1)`, and `[n01, N)` read `(xq2, xs2)`, with `0 < n0 < n01 < N` and both `n0` and `n01` multiples
of `BN`.

The scales select the fold:

| scales | fold |
|---|---|
| xs [M], ws [N] | `RF`: T(float(sum) × xs[m] × ws[n]) |
| xs [M, K / 256], ws [N, K / 256] | `B256F`, with row-major scales (`BM = 16` folds `NSG` slices apart then adds in order; `BM = 32/64` folds with `nsg_slices = 1`) |

The `B256F` scale layout of this kernel is row-major, not the block-major layout of `gemmI8Block`, `quantizeI8` and
the GEMV's `ws`. The refusals check shapes only, so they cannot tell the two layouts apart when M or N equals K / 256
(for example M 9 at K 2,304): block-major scales passed there give wrong outputs without an error. Pass the narrow
GEMM only the scales of `quantizeActSmallM` and row-major weight scales.
`w8a8_block_f64.foldNarrowRowMajor` gives its bits (`nsg_slices = nsg` for `BM = 16`, `1` for `BM = 32/64`). The GEMM
and quantizer kernels live in `src/w8a8/hint8_nax_narrow.metal`: `NARROW_OP` 1 is `gemmI8Narrow`, `NARROW_OP` 2 is
`quantizeActSmallM`, and `NARROW_OP` 3 is `gemmI8NarrowMulti3`.

### The gathered GEMMs (`turbonax.gather`)

`src/gather/` holds the NAX gathers that mlx-serve served from its own tree until 2026-11-29. They moved unchanged
except for their imports. The set is the sorted gather, the row-mapped gather, and the paired gate/up with its SwiGLU
epilogues. It also has the staged schedule with its token-order down scatter.

The gathers take affine 2, 3, 4 and 8 bits at groups of 32, 64 and 128, MXFP4 and NVFP4. A kernel takes the format as
its group size (`GS`), never as a second kernel. Each entry returns null where it does not take a call, and its caller
runs MLX's own gather there. The first call of each kernel and shape class runs a canary against MLX's gather. A canary
that fails turns that class off.

### The W8A8 tile (`turbonax.w8a8`)

`src/w8a8/w8a8.zig` holds mlx-serve's W8A8 int8 GEMM. Since the move, its zero fill and epilogues read the destination's
elements through `src/mpp.metal`'s rule; the arithmetic and its order are unchanged. It uses the same formula and order as `gemmI8`,
so it gives the same bits (the test `gpu-nax: w8a8 tile matches gemmI8`). It uses one tile shape per row count: BM 128
× BN 64 below 8,192 rows, and 64 × 128 from 8,192 rows. It has a plain and a SwiGLU epilogue.

### The int8 formats' oracle (`turbonax.w8a8_block_f64`)

`src/w8a8/w8a8_block_f64.zig` computes the formats of [docs/int8-formats.md](docs/int8-formats.md) on the host, to the
bit, with no MLX. It has `HINT8` (`Format.hint8(K)`), `HINT8-RF` (`Format.hint8Row(K)`), the names and their code
forms, the H<h> rotation, and the F quantizer. It also has the R, B and B/R folds in the reference or a split-K order.
It holds the narrow kernels' oracles and the benchmark's arm list (`armsFor`).

Its `study` takes a consumer's host operands, an input and an exact weight. It gives each arm's relative l2 and max
error against their float64 product, the worst 1% of rows, and the planted controls that must fail.

### The reference HINT8 row quantizer (`RQ_HEADER`)

`src/w8a8/rq.metal` (`turbonax.RQ_HEADER`, also `turbonax.w8a8.RQ_HEADER`) holds the Metal functions that write
`I8-H256-RF` rows from a kernel that holds them: a SIMD group takes a block of 256 values of a row, each lane 8
contiguous values times the format's sign (`msv_rq_sign`), then `msv_rq_rotate` (the block's Hadamard transform and the
1/16 scale), `msv_rq_row_amax`, `msv_rq_scale` and `msv_rq_store`. It is the one reference for this format's
quantizer: a consumer's int8-row kernels include this text instead of a copy. `quantizeI8` at `I8-H256-RF` and
`quantizeActSmallM` (RF) compute the same bits, and the test `gpu-nax: rq reference: ...` binds them to it, and to the
oracle, bit for bit. TurboNAX's other int8 quantizers compute other formats and are not bound to it: `qmm_int8_quant`
and `qmm_int8_rotq` (group-128 rows of the int8 qmm), `lane_qmm_int8_quant` (MLX's affine group-64 rows),
`int8_attn_quant` and `int8_attn_vprep` (the int8 attention's per-block keys and values).

### The hint8-rf pack (`turbonax.pack`) and the retrofit converters (`turbonax.hint8_convert`)

A `hint8-rf` pack is a model release whose int8 weights are stored already converted to `I8-H<h>-RF`. Each converted
tensor `<base>` has `<base>.weight` (I8 codes, the source's rows) and `<base>.scales` (one F32 scale per row). The
pack's `config.json` adds a top-level `hint8_quant` marker to the source's config. The marker names the format, the
default h, the h of each name suffix that differs (`hadamard_by_suffix`), the count of converted tensors, and the source
release. [docs/int8-formats.md](docs/int8-formats.md) "The `hint8-rf` pack" defines the pack. The modules below hold the format's code, and the
consumer holds only its own list of tensors.

| module | what it holds |
|---|---|
| `pack.rf` | the reader: it parses the marker, gives the h of a tensor name (the longest suffix that matches at a `.` boundary), and checks a tensor pair by its dtypes and shapes alone, with the refusals by name |
| `pack.files` | the safetensors files: header parse, shard copy without the replaced tensors, the index, and the marker's JSON |
| `pack.writer` | the writer: `Writer.init` reads the source's tensor list, `replaceLinear` and `replaceExact` name the source tensors that a converted tensor replaces, `addShard` writes the converted tensors, and `finish` copies the other tensors byte for byte and writes the index and then `config.json` |
| `pack.retrofit` | the retrofit sources' dequantize (NVFP4, MXFP8, 8-bit affine; [docs/int8-formats.md](docs/int8-formats.md) "Retrofit sources") and the reference built on it |
| `hint8_convert` | the GPU converters: `convertBank` (an expert bank [E, N, K] to `I8-H<h>-RF`, h 256 or 64) and `convertLinear` (a linear [N, K] to `I8-H<h>-RF` at the largest power of two h ≤ 256 dividing K, or to the `HINT8` block format; a `hint8-rf` pack holds only h 256 or 64, so the caller checks h before it writes a converted linear to a pack) |

The writer never replaces or removes a file. It refuses an output folder that is the source, is inside the source, or
already holds a pack. A consumer calls the same converters when it loads a source release and when it writes a pack, so
the pack's tensors and the loaded buffers are the same bits. Each converter computes the reference's codes and scales
bit for bit, and the test `gpu-nax: hint8_convert: ...` checks this. A consumer can run the same check on a real layer
with `suite.retrofitDiff`.

### Other kernels moved from mlx-serve

These modules came from mlx-serve's tree. [NOTICE](NOTICE) names each source.

| module | what it holds |
|---|---|
| `mlx_gemm` | MLX's fused NAX GEMM at a tile that the caller gives, with MLX's output bits |
| `narrow` | the 32-column bf16 GEMM of DeepSeek-V4.1's indexer head weights |
| `decoded_gather` | the gathered MoE GEMM and fused gate+up over a consumer's weight-row decoder |
| `qkv_mpp` | packed-KV (affine 4 and 8 bit) attention through `matmul2d`, t_q 1 to 8, head dim 256 |
| `nax_attention` | the NAX prefill attention (q/k 192 or 128, v 128; head dim 256 with int8 QK) |
| `int8_attn` | the media DiTs' int8 attention |
| `lane_attn` | decode attention with the one-row step's bits on every row |
| `qmm_int8` | the opt-in, lossy int8-activation prefill of 2-bit Prism packs |
| `lane_qmm` | the row-exact lane GEMM (4, 5, 6 and 8 bits, 1 to 128 rows) |
| `vqmm_nax` | the verify GEMM's NAX m16 tile over affine banks |
| `qmv_nax2` | the 2-bit few-row NAX GEMM of Prism packs at verify widths 6 to 16 |

## Where quantization runs

`quantizeI8` and `quantizeActSmallM` are standalone passes. Some producer kernels also quantize their own output:
the MoE Stage-1 kernels (`hint8_moe_fused`, `hint4l`), the Qwen4 epilogue and hyper-connection kernels, and
`gemmI8NarrowFused`. The dense GEMMs `gemmI8`, `gemmI8Block` and `gemmBf16` do not fuse a quantizer. [docs/integer-math.md](docs/integer-math.md), section 6,
lists the fused forms and how their tests pin them.

## Why int8

On the M5 Ultra, the compute ceiling of int8 × int8 is 260.2 TOP/s, twice the 130.6 TFLOP/s of bf16. The ceilings of
fp8 and fp4 are at the bf16 rate or below. So TurboNAX has int8 and bf16 GEMMs, and no fp8 or fp4 GEMM. The next
section gives the measurements and their logs.

## Requirements

- Zig 0.17.
- An M5-class GPU (GPU generation 17) with macOS 26.2 or later. `nax()` is true only there.
- MLX and mlx-c, linked by the consumer.
- libc.
- The `sdk` module (see "Using it").

## Measured format rates

We measured each operand format's `matmul2d` rate on one M5 Ultra (machine key `applegpu_g17d`). The table measures
the format-sweep kernels of the GLM-5.3 plugin's test harness, not `gemmI8` or `gemmBf16`. The sweep's int8 GEMM
writes int32 sums and applies no scales.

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

| columns | source |
|---|---|
| GEMM columns and the MLX row | format sweep, M5 Ultra, 2026-11-28 (UTC) |
| compute ceilings | compute-ceiling test, M5 Ultra, 2026-11-29 (UTC) |

Four results need a note:

- At 16384³ the bf16, half and int8 GEMMs fall to 33% to 59% of their 8192³ rate. half × MXFP4 falls 5.9%. MLX's
  bf16 matmul holds 95.9 at this size, so the drop is in the sweep's kernels. We have not found the cause.
- The fp4 × fp4 GEMM is faster than its compute ceiling. So, for this format, the ceiling test is not an upper bound.
  The ceiling test reads its operands from threadgroup memory, and the GEMM reads them from device tensors.
- The first ceiling run ran only 64 loop iterations a config, because its iteration count overflowed a 32-bit
  integer. The ceilings above come from the fixed count (256 to 2048 iterations). They are 0.3% to 0.9% above the first
  run (first compute-ceiling test, M5 Ultra, 2026-11-28 (UTC)).
- The MX forms carry one ue8m0 scale for each 32 values, and the tensor op applies it. They are slower than the plain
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

## Using it

TurboNAX is one Zig module, `turbonax`, with its root at `src/root.zig`. Besides `std`, it imports one module that the
consumer supplies, `sdk`. The `sdk` module must have these members:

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

mlx-serve's `nax_host` is `src/sdk/nax_host.zig`. Not every mlx-serve plugin kit exports it: the kit of mlx-serve's
main branch does not. Where the kit's root module has all of these members, an mlx-serve plugin passes it as `sdk`. Pin the package by commit and hash in
`build.zig.zon`:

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

A call on an MLX stream `s` looks like this. The arguments are x, its scales, w, and its scales. `xq` is int8 [M, K],
`xs` is f32 [M], `wq` is int8 [N, K] and `ws` is f32 [N]. The caller frees `y` with `mlx_array_free`.

```zig
const turbonax = @import("turbonax");

if (!turbonax.nax()) return error.NoNax; // the kernels need the matrix units
const y = try turbonax.gemmI8(xq, xs, wq, ws, .bfloat16, s); // [M, N] bf16
```

The dense GEMM's kernel cache holds 1,024 kernels, one for each kind and config. One more fails with
`error.TurboNaxTooManyKernels`. The batched GEMM has its own cache of 256 kernels.

A mutex guards the kernel caches of `root.zig` (the dense GEMMs, the split-K pass and the quantizer), its sign tables
and its machine key. A mutex also guards the caches of `w8a8` and `hint8_gemv`. The other modules
(`batched`, `gather` and the modules moved from mlx-serve) have no lock. Call those from one thread.

## The tuning table

`src/tune.zig` holds the table. Each row has a machine, an operand kind, N, K and `m_min`. `m_min` is the smallest M
that the row applies to. The row gives one kernel config. A call uses the first match in this order:

1. the row for its machine, kind, N and K with the largest `m_min` that is not above its M;
2. the machine's default row for the kind (N = K = 0), chosen the same way;
3. a fallback config (128 × 128 tiles, 8 SIMD groups).

The machine key is the GPU architecture string that MLX reports (`applegpu_g17d` on the M5 Ultra). All rows are for
that key:

| table | rows | shapes | source |
|---|---:|---|---|
| `rows` | 100 | GLM-5.3's 10 trunk projections at 1,024 to 16,384 rows, int8 and bf16 | slot-shape bench, M5 Ultra, 2026-11-29 (UTC) |
| `rows` | 102 | Inkling 2 Mini trunk, vision, DFlash2 and lm_head shapes (two `M ≥ 16384` `q4` rows), and the bf16 router (`m_min` 512 generic, 1024 split-K=2; the small-M split-K=9 config is the named `router_small_m`, outside the table) | a tile race on the M5 Ultra for the 2 `q4` rows (its log is not in this repository); the other 100 name no run log |
| `rows` | 4 | the square-size defaults below | format sweep, M5 Ultra, 2026-11-28 (UTC) |
| `bmm_rows` | 10, and one default | GLM-5.3's attend_wk and w_v | batched slot-shape bench, M5 Ultra, 2026-11-30 (UTC) |
| `block_rows` | 38 | Inkling 2, vision and DFlash2 fold tiles, and generic fallbacks | a tile race on the M5 Ultra; its log is not in this repository |

The four default rows are the square-size winners of the format sweep (rates in TFLOP/s or TOP/s; source: format sweep,
M5 Ultra, 2026-11-28 (UTC)):

| kind | M | config | rate in the sweep |
|---|---|---|---:|
| int8 | below 8192 | 64 × 128 tiles, 8 SIMD groups, 8 × 8 tile blocks | 190.8 at 4096³ |
| int8 | 8192 and above | 256 × 128 tiles, 16 SIMD groups, row-major tiles | 236.0 at 8192³ |
| bf16 | below 8192 | 64 × 128 tiles, 4 SIMD groups, 8 × 8 tile blocks | 121.7 at 4096³ |
| bf16 | 8192 and above | 64 × 128 tiles, 4 SIMD groups, groups of 8 tile rows | 128.9 at 8192³ |

A shape without its own rows takes these defaults. They come from square shapes, so a large or non-square call can
get a poor config.

A consumer's slot-shape bench fills the table with rows for real shapes. It runs every candidate config
(`tune.candidates`, 40 configs) on each of the consumer's shapes (N, K) and row counts. It prints one `TUNE` line for
each, with the best checked config. We add such a line to the table by hand, with a comment that names its run.

## Tests

The GPU tests need a NAX GPU and MLX linked into the test binary. A consumer builds them over its own `sdk` with
`testModule` in `build.zig`, then links MLX (`libmlx`, `libmlxc`) and Metal. Zig runs only the tests of a binary's
root module. So a consumer can also call the functions of `turbonax.suite` from its own tests.

`zig build test` in this repository runs the tests that need no MLX. They cover the table's choice rule, the host
references, the kernel digests, the `hint8-rf` pack (`src/pack/`), the int8 formats' oracle (`w8a8_block_f64`), and the
HINT8 GEMV's float64 reference (`hint8_gemv_f64`). The pack tests check the reader's refusals, write a small source as a
pack and read it back, and check the `I8-H256-RF` and `I8-H64-RF` test vectors and their digest against the
retrofit reference. The oracle test checks `HINT8`, the names, the rotation's known answers and the quantizers'
bounds. It also checks the folds against their exact sums, and three plants that must fail. The GEMV reference test
checks that the rotated float64 product equals the unrotated one for `HINT8` weights at six K, that the f32 rotation
stays within 1e-5 of it, and that planted sign, scale and K-index errors fail.

The digest test checks `src/digests.txt`, the sha256 of every .metal file under `src/`. It fails when a kernel text
changes without its line, or when a .metal file has no line.

Each GPU test's name starts with `gpu-nax:`. On a machine without NAX, each one skips. `src/tests.zig` lists them:

| test | what it checks |
|---|---|
| `gpu-nax: gemm int8 correct`, `gpu-nax: gemm bf16 correct` | every candidate config at a full-tile shape and an edge shape, every output; the table's path; a wrong input that the check must reject (each x row moved by one); the refusals |
| `gpu-nax: bmm bf16 correct` | the batched GEMM through strided views, both weight layouts and both output layouts, every candidate config; the table's path against MLX's float64 distance; two plants; the refusals |
| `gpu-nax: mpp layout: ...` | the destination map on this OS of the `matmul2d` ops that the GEMM tiles launch (`tune.candidates`, `tune.rows`, the block folds' mode 2, the batched GEMM, w8a8, `hint8_nax_narrow`'s `BM = 16/32/64` tiles, lane_qmm's COOP tile; `src/mpp_layout.zig` lists what it does not cover); four plants |
| `gpu-nax: w8a8 tile matches gemmI8` | the W8A8 tile against `gemmI8` at DeepSeek-V4.1's int8 reductions and both tile heights: the same bits; a plant (x rows one late) |
| `gpu-nax: rq reference: ...` | the reference row quantizer (`rq.metal`) against `quantizeI8` at `I8-H256-RF` and the oracle (M 37), and `quantizeActSmallM` RF (M 37 and 64), K 2,304 and 3,072, f32 in: the same codes and scales bit for bit; a plant (one row halved) |
| `gpu-nax: hint8_convert: ...` | `convertBank` on NVFP4, MXFP8 and 8-bit affine banks (K 2,304 at h 256, K 1,152 at h 64, and one segment at each h) and `convertLinear` on 8-bit affine and MXFP8 linears (`I8-H<h>-RF` at K 256, 1,152, 2,304 and 8,192; the `HINT8` block format at K 1,152 and 2,304): the retrofit reference's codes and scales bit for bit; a plant (an h 256 bank against the h 64 reference); the refusals |
| `gpu-nax: quantizeI8: ...` | `HINT8` and every benchmark arm's quantizer at K 1,152, 2,304 and 3,072, both sides, bf16 and f32 in: the oracle's codes and scales bit for bit; a plant (the reference unrotated); the refusals |
| `gpu-nax: gemmI8Block: ...` | `HINT8` (`B256F`) and every `B` and `B/R` fold (b 32, 64, 128, 256) on every block candidate, full and edge tiles and one row: the oracle's bits; plants (x rows one late, the next block's scales); the refusals |
| `gpu-nax: hint8_gemv` | `gemvHint8` against float64 at M 1, 4 and 8 (plus 3, 7 and 16), K 64 to 3,072, N 1 to 8,600, bf16 and f32 in, bf16, f16 and f32 out, block and row scales; the single-input GEMV and Multi3 at NSG 2 against NSG 4 bit for bit (single input also against float64, M 1 to 16); plants and refusals |
| `gpu-nax: rotateHint8 (...)` | `rotateHint8` at M 1, 8 and 64, K 1,152 (H 64) and 2,304 (H 256), bf16 and f32 in and out; a refusal |
| `gpu-nax: hint8_nax_narrow: ...` | `quantizeActSmallM` against its oracle bit for bit (M 1 to 64, K 256 to 9,216); `gemmI8Narrow` and `gemmI8NarrowMulti3` against `foldNarrowRowMajor` bit for bit and float64 within 3% relative l2, RF and B256F, BM 16/32/64, BN 32/64/128, NSG 2 and 4; plants and refusals |
| `gpu-nax: gather: ...` (14) | the gathers' tests as mlx-serve ran them: bit for bit against MLX's gather and the composed projections, every fp4 code, NaN rows, the per-expert scales, the staged schedule, a planted plan mismatch, the planner, the canary latch |
| `gpu-nax: gather: ... float64 ...` (2), `gpu-nax: gather_fp4_f64: ...` (3) | the gathers against float64 on every format, and at DeepSeek-V4.1's served shapes in NVFP4 and MXFP4; plants |
| `gpu-nax: qmv_nax2`, `lane_qmm`, `qmm_int8`, `lane_attn`, `int8_attn`, `nax_attention`, `qkv_mpp`, `decoded_gather` | each moved module's own tests, by name, as mlx-serve ran them |
| `gpu-nax: lane_qmm_f64`, `vqmm_nax_f64`, `mlx_gemm_f64`, `narrow_f64`, `lane_attn_f64`, `nax_attention_f64`, `int8_attn_f64` | each moved module against float64, with planted controls |

The correctness tests of the dense GEMMs use these bounds:

- int8 with unit scales: each f32 output must equal its int32 sum exactly.
- int8 with random scales: the CPU computes T(float(sum) × xs × ws) in f32. Each output must be within one unit in the
  last place of T of that value.
- bf16: each output must be within 1e-3 × Σ|xₖ·wₖ| of the float64 product, plus the output type's own rounding.

## Source layout

| file | what it holds |
|---|---|
| `src/root.zig` | the entry points, the shape limits, the kernel cache, and the machine key |
| `src/tune.zig` | the tuning tables, their choice rule, and the candidate configs |
| `src/kernels/gemm.metal`, `src/kernels/reduce.metal` | the library's GEMM kernel, and the split-K pass that adds its K slices |
| `src/mpp.metal`, `src/sources.zig` | the one header of every tensor-op kernel (`tnx_held`, `tnx_held_mask`, `TNX_FOR_HELD`), and the embedded Metal texts |
| `src/mpp_layout.zig`, `src/mpp_layout.metal` | the layout test: every launched (descriptor, SIMD groups, types) against this OS's MPP map |
| `src/w8a8/w8a8.zig`, `w8a8_gemm_body.metal`, `w8a8_epi_plain.metal`, `w8a8_epi_swiglu.metal` | the W8A8 int8 tile GEMM and its epilogues |
| `src/w8a8/w8a8_fold.metal` | layout S of `gemmI8Block` |
| `src/w8a8/w8a8_quant.metal` | `quantizeI8` |
| `src/w8a8/rq.metal` | the reference HINT8 row quantizer (`RQ_HEADER`) |
| `src/w8a8/w8a8_block_f64.zig` | the int8 formats' host oracle and study |
| `src/w8a8/hint8_gemv.zig`, `hint8_gemv.metal` | the HINT8 rotation and decode GEMV |
| `src/w8a8/hint8_nax_narrow.metal` | `gemmI8Narrow` (`NARROW_OP` 1), `quantizeActSmallM` (`NARROW_OP` 2) and `gemmI8NarrowMulti3` (`NARROW_OP` 3) |
| `src/w8a8/hint8_gemv_f64.zig` | the HINT8 GEMV's float64 reference and its MLX-free test |
| `src/w8a8/hint8_gemv_test.zig` | the GPU tests of `hint8_gemv` |
| `src/w8a8/hint8_convert.zig`, `hint8_convert_bank.metal`, `hint8_convert_linear.metal` | the retrofit converters of expert banks and linears |
| `src/pack/` | the `hint8-rf` pack: `rf.zig` (reader), `files.zig`, `writer.zig`, `retrofit.zig`; `src/pack_test.zig` is the root of their MLX-free tests |
| `src/batched/` | the batched GEMM over strided views (`batched.zig`, `bmm.metal`) and its float64 test (`batched_f64.zig`) |
| `src/gather/` | the gathered MoE GEMMs (`gather.zig`, seven .metal files) and their float64 tests (`reference.zig`, `reference_fp4.zig`) |
| `src/mlx_gemm/`, `src/narrow/`, `src/decoded_gather/`, `src/linear/`, `src/qmm/`, `src/attention/`, `src/dit/` | the modules moved from mlx-serve (see "Other kernels moved from mlx-serve") and their float64 tests |
| `src/digests.txt`, `src/digests.zig` | the kernel texts' sha256 and their test |
| `src/suite.zig` | the correctness tests, as functions |
| `src/tests.zig` | the package's test root |
| `src/host.zig`, `src/arrays.zig` | random operands and the CPU references; their MLX arrays |

## Open items

| item | what closes it |
|---|---|
| The converters have no check against a real model layer in this repository. | A consumer test that calls `suite.retrofitDiff` on one real layer of each converter, with a logged run. |
| No speed of `gemvHint8`, `gemmI8Narrow`, `gemmI8NarrowMulti3` or `quantizeActSmallM` is recorded in this README. | A bench run with a named log. |
| The 102 Inkling 2 rows of `tune.rows` name no run log. | A slot-shape bench rerun for those shapes, with its log named in the comments. |
| Against mlx-serve's W8A8 GEMM, on GLM-5.3's 10 shapes × 5 row counts with this table: the same bits in all 50 cells, faster in 40, and 0.940× to 0.995× in the other 10 (W8A8 comparison, M5 Ultra, 2026-11-29 (UTC)). | A kernel change for those 10 cells; more table rows do not close them. |
| The sweep's bf16, half and int8 GEMMs fall at 16384³. | A tile order that keeps the operands in cache; then the library takes it. |
| fp4 × fp4 beats its compute ceiling. | A ceiling test for fp4 that reads device tensors, as the GEMM does. |
| Only the M5 Ultra was measured. Other M5-class GPUs use the fallback config. | Bench runs on those GPUs, and their table rows. |

## Credits

- Apple's Metal Performance Primitives supply the `matmul2d` tensor op that the NAX kernels run.
- [MLX](https://github.com/ml-explore/mlx) (Apple, MIT) compiles and launches the kernels as custom Metal kernels.
- [mlx-serve](https://github.com/ddalcu/mlx-serve) (David Dalcu, MIT) defines the mlx-c bindings that `sdk.mlx`
  follows. Its plugin kit supplies them to a plugin. The int8 entry point follows the output formula and the edge-tile
  store of mlx-serve's W8A8 GEMM. Many modules moved here from mlx-serve; [NOTICE](NOTICE) lists them.
- [TurboEXL3](https://github.com/davidtai/turboexl3) gave the package layout and the `sdk` contract.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
