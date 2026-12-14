# tools/quantize: the HINT4L quantizer

`quantize_hint4l.py` converts a 16-bit safetensors checkpoint into a pack with a HINT8 trunk and HINT4L expert banks.
HINT8 is Hadamard int8 ([docs/formats/hint8.md](../../docs/formats/hint8.md)), and HINT4L is Hadamard int4 with a lookup
table ([docs/formats/hint4.md](../../docs/formats/hint4.md)). We made our Qwen4-35B-A3B HINT4L packs with this tool,
including the shipped HINT4L-GPTQ-RP pack that the [research report](../../docs/paper/README.md) measures. The tool
refuses a source that is already quantized, so every pack starts from the 16-bit checkpoint.

The quantizer needs Python 3 and NumPy. The `--gpu` option also needs MLX on an Apple silicon Mac. Run it from any
directory; it finds its `formats` package next to itself.

```bash
# Default: HINT8 trunk and HINT4L-G16 experts, rounded to nearest (no calibration data)
python3 tools/quantize/quantize_hint4l.py --src /path/to/model --dst /path/to/model-hint4l --verify

# Print the plan (each tensor's format and the estimated size) without writing
python3 tools/quantize/quantize_hint4l.py --src /path/to/model --dry-run

# GPTQ from collected Hessians (see "Hessian files" below)
python3 tools/quantize/quantize_hint4l.py --src /path/to/model --dst /path/to/model-hint4l-gptq \
    --hessians /path/to/hessians --verify

# The self-contained check: synthetic checkpoints, round trips and GPTQ gains (the GPU cases need MLX)
python3 tools/quantize/quantize_hint4l.py --oracle
```

## What it writes

The tool classifies each tensor by its name and shape (`classify_tensor`, `quantize_hint4l.py:162`). The trunk linears
are attention, the dense MLP, the shared expert, the hyper-connections, the per-layer embedding and the LM head
(`TRUNK_2D_SUFFIXES`, `quantize_hint4l.py:83`). Norms, biases, embeddings and the router stay as they are. A tensor
whose K is not a multiple of 256 also stays as it is.

The trunk becomes HINT8, `I8-H256-B256F`, with block-major scales [K/256, N], or one scale per row when K is 256
(`quantize_hint8_2d_from_rot`, `quantize_hint4l.py:237`). The experts become the HINT4L variant that
`--expert-format` names, HINT4L-G16 by default (`quantize_hint4l.py:1939`). `--mixed-hint8-layers` keeps the experts
of the named layers in HINT8. Each HINT4L tensor `<base>` is stored as `<base>.weight` (U8 codes), `<base>.mscales`
(the selectors) and `<base>.scales` (F32) (`quantize_hint4l.py:1028`).

The pack's `config.json` gains a `hint4l_quant` object (`quantize_hint4l.py:1534`). It records the trunk and expert
formats, `hadamard` 256, `block_size` 256, the rounding and its settings, and the tool's git commit. The tool also
writes `hint4l_report.json`, which lists each tensor's format, size, SQNR and rounding, and the Hessian that each
expert bank used.

| `--expert-format` | Name | Bits per weight | Kernels on `main` |
|---|---|---:|---|
| `hint4l-g16` (default) | `L4G16-H256-B256F` | 4.375 | Yes |
| `hint4l-g32` | `L4G32-H256-B256F` | 4.250 | Yes |
| `hint4l-g16-m8` | `L4G16M8-H256-B256F`; needs `--lut-npy` with the `g16-m8-v1` table | 4.625 | Yes |
| `hint4l-g8` | `L4G8-H256-B256F` | 4.625 | No |
| `hint4l-g16b` | G16 with a 2-bit bias per 16 weights | 4.500 | No |
| `hint4l-g16-m6` | A G16 form with a table from `--lut-npy`; not a standard format | 4.500 | No |

The bits per weight come from `target_bpw` (`quantize_hint4l.py:692`). The tool checks the `--lut-npy` table of
`hint4l-g16-m8` against the sha256 in `hint_spec.py:34` and refuses any other table (`load_m8_lut`,
`quantize_hint4l.py:131`).

## Rounding

The tool picks the codes, the selectors and the block scales of each 256-value block in one of three ways.

Round to nearest (RTN) needs no calibration data. For each block it sets a start scale from the largest sub-block RMS.
For each group it tries every table row, takes the nearest level for each value, and keeps the row with the smallest
squared error. Then it refits the block scale by least squares (`pack_lut_b256f`, `formats/block_lut.py:209`). The
default tries the start scales 0.90, 1.0 and 1.10 and runs two passes; `--fast` runs one pass at 1.0
(`round_settings`, `quantize_hint4l.py:1145`).

GPTQ is the default and the recommended rounding when Hessians are given (`--rounding gptq` with `--hessians`). It
follows Frantar et al.: it rounds column by column and feeds each error forward through the Cholesky factor of the
inverse Hessian, H = Σ xᵀx of the layer's input on calibration tokens (`_ldlq_lut_sweep`, `formats/block_lut.py:647`).
Our GPTQ differs from the paper's in six ways:

- The grid is the HINT4L table (16 rows of 16 int8 levels, one selector per group, one f32 scale per 256 weights), not
  a uniform grid per group.
- Each block scale is the best of a few multiples of the start scale by the Hessian-weighted error
  (`_init_scales_h_weighted`, `formats/block_lut.py:378`). By default these are RTN's 0.90, 1.0 and 1.10; with
  `--fast`, six multiples from 0.82 to 1.12. GPTQ uses min-max.
- After the sweep, `--cd-iters` passes (2 by default) of coordinate descent pick codes again against the Hessian, and
  each pass ends with a closed-form refit of the block scales (`_cd_refine_lut`, `formats/block_lut.py:492`).
- The Hessians are the 256 × 256 diagonal blocks of the H256-rotated input, and each block is swept on its own
  (`pack_lut_gptq_b256f`, `formats/block_lut.py:770`). The tool also accepts full K × K Hessians, for a linear, a
  whole bank or each expert, and rounds them on the CPU (`pack_lut_gptq_full_k`, `formats/block_lut.py:827`).
- Act-order moves whole groups (16 columns for G16), in descending mean H diagonal inside each block. GPTQ sorts
  single columns.
- Each routed expert has its own Hessian (see "Hessian files").

HINT8 tensors (the trunk, and the experts with `--expert-format hint8`) also take GPTQ when `--hessians` has their
Hessian, and RTN with a logged line when it does not (`--hint8-rounding rtn` keeps them all RTN). The grid is plain
symmetric int8, -127..127, under the RTN block scales s = max(a/127, 1e-20), which GPTQ leaves unchanged. Each column
rounds as RTN does, rint(f32(w) × 1/s), and the error feeds forward through the same sweep, damping and 16-column
act-order as the HINT4L GPTQ (`gptq_hint8_rows`, `formats/block_lut.py`). With an identity Hessian the codes are
exactly RTN's (`--oracle`, case 12). The marker's `hint8_rounding` records which HINT8 tensors took GPTQ and names the
ones left at RTN.

The report checked this GPTQ against the authors' code. Set up alike in float64, the codes matched in every case but
two known differences ([Appendix M.4](../../docs/paper/README.md#m4-gptq-against-the-authors-code)).

YAQA (`--rounding yaqa --sketch <dir>`) is an opt-in research option. It rounds each expert against a
Kronecker-factored sketch of the model's KL Hessian, H_O ⊗ H_I, with feedback along both the output and the input
dimension (`pack_lut_yaqa`, `formats/yaqa.py:233`). With a diagonal H_O it runs GPTQ's code path, bit for bit.
`--yaqa-mode paper`, which rounds as the official YAQA code does, needs a module that this directory does not include.
`--rounding gptq --sketch <dir>` runs GPTQ on the sketch's own H1. On Qwen4-35B-A3B at 2,048 calibration sequences,
YAQA in paper mode (run from that module) scored 19.3% ± 7.2% worse than GPTQ with the full H1 on a held-out Fisher-weighted error
([Appendix M.5](../../docs/paper/README.md#m5-yaqa-against-its-paper-and-its-official-code)). The YAQA-B pack's KLD was
0.04103 against 0.03911 for HINT4L-GPTQ-RP (Table M3 of the report).

`--gpu` runs the rotation, the HINT8 quantizer and the HINT4L rounders on MLX Metal (`formats/gpu_lut.py`,
`formats/yaqa_gpu.py`). The GPU computes the HINT8 scales by the same rule as the CPU, a / 127 with correctly rounded
division. Its rotation and its GPTQ and YAQA run in float32, so its codes can differ from the CPU's result.

## Hessian files

`--hessians` takes a directory of `.npy` files or one `.npz` file. The tool looks up each tensor's Hessian by its name,
for example `layers.20.mlp.experts.down_proj.npy` (`_hessian_keys`, `quantize_hint4l.py:402`). Every Hessian is in
the H256-rotated basis of the tensor's input. A trunk linear takes [K/256, 256, 256] or [K, K].

An expert bank [E, N, K] takes one Hessian per expert, [E, K/256, 256, 256], by default. It also needs
`<bank>.tokens.npy`, each expert's routed-token count. When an expert falls back or `--expert-h-shrink` is on, it needs
`<bank>.bank.npy` too, the Hessian of the whole bank. `resolve_bank_hessian` (`quantize_hint4l.py:471`) applies these
rules:

- An expert with fewer routed tokens than `--min-expert-tokens` (default K) takes the bank Hessian. The report counts
  each such fallback and names the expert.
- A single Hessian shared by all experts is refused unless `--shared-bank-hessian` is given. With the flag the tool
  prints a warning, and the report records the shared source.
- `--expert-h-shrink` mixes each expert's Hessian with the bank's, a H_e + (1 − a) H_bank with a = n / (n + d), where n
  is the expert's token count and d the Hessian's block width. It is off by default.

The calibration data is the collector's choice. HINT4L-GPTQ-RP used 2,048 RedPajama sequences of 2,048 tokens and one
input-side Hessian per routed expert ([Appendix M.1](../../docs/paper/README.md#m1-the-packs)).

## Per-layer allocation

Every layer's routed experts take one real format, chosen per layer: HINT4M (4.25 bpw), HINT4L (4.375), HINT4XL
(4.625) or HINT8 (8.125). The loader picks each layer's decoder from its tensors' dtypes, so each layer runs the
uniform kernel of its format. The steps:

1. Build the four uniform packs (HINT4M, HINT4L, HINT4XL, HINT8) from the same Hessians.
2. For each layer, build a single-layer pack: HINT4L with only that layer's experts in HINT8
   (`splice_trunk.py layers`, a plan with one `H8` layer). Measure its KLD and the HINT4L pack's on each selection text.
3. `alloc_sens.py measure` turns the runs into per-layer changes with paired standard errors. `alloc_sens.py layers`
   scales them to the other formats (`--ratio`, from the uniform packs on the selection text) and solves the
   multiple-choice knapsack at each budget. The output is a plan for `splice_trunk.py layers`.
4. Build the planned pack with `splice_trunk.py layers` and check it with `layers-check`. Score it on the test texts.

Selection text and test text stay apart. The sensitivities are measured on held-out calibration text (selection text).
The final packs are scored on the test texts. `alloc_sens.py layers --measured` needs `--test-text-sha` and refuses a
measurement taken on a test text.

## Files

| File | What it holds |
|---|---|
| `quantize_hint4l.py` | The command line, the tensor rules, the safetensors reader and writer, the Hessian policy and the self-check |
| `hint_spec.py` | The HINT rules on the quantizer side: the rotation, the HINT8 and HINT4L-M8 blocks and layouts, the M8 table hash and the source guard |
| `formats/block_lut.py` | The HINT4L tables, RTN, GPTQ with coordinate descent, and the decoders |
| `formats/block_lm16.py` | A 16-level Lloyd-Max codebook whose scale constant the HINT4L rounders use |
| `formats/common.py` | The H256 rotation in float64, the HINT8 quantizer, baseline 4-bit formats and the error metrics |
| `formats/trellis.py` | Trellis-coded 4-bit prototypes that the package exports; the quantizer does not write them |
| `formats/gpu_lut.py`, `formats/mlx_f32.py` | The MLX Metal kernels, and the MLX import that keeps float32 matmuls at full precision |
| `formats/yaqa.py`, `formats/yaqa_gpu.py` | YAQA on the CPU and the GPU, and the reader of sketch directories |
| `collect_h1.py` | Collects the GPTQ Hessians (H1) from a BF16 forward: its own or oMLX's (`--forward omlx`); `--counts-only` for routing counts, `--full-k-layers` for whole K x K expert Hessians, `--seq-start` for a range; `compare` diffs two H1 directories |
| `calib_code.py` | Builds a code calibration file from the llm-test-infra code-ctx2 CPython stream |
| `splice_trunk.py` | Builds packs from other packs byte for byte: the GPTQ trunk splice, the donor splice and the per-layer splice (`layers`), each with its check |
| `alloc_sens.py` | Per-layer bit allocation: measures each layer's sensitivity from single-layer KLD runs and solves the per-layer knapsack |

The tools that collect Hessians and YAQA sketches are not in this directory. The code names the sketch collector
`yaqa_sketch.py`. The format of a sketch directory is described in `formats/yaqa.py:638`.

## Sources and licenses

These files are under the repository's MIT License. The GPTQ code is our own; the authors' code ran only as a test
oracle. We wrote `formats/yaqa.py` from the YAQA paper only, without opening the authors' code, which is GPL v3.
`formats/trellis.py` follows the MUL1 codebook and the fractional-rate packing of ExLlamaV3 (MIT), which
[NOTICE](../../NOTICE) lists.

- E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. "GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers". arXiv 2210.17323.
- A. Tseng, Z. Sun, C. De Sa. "Model-Preserving Adaptive Rounding". arXiv 2505.22988.
- A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa. "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and
  Lattice Codebooks". arXiv 2402.04396.
- A. Tseng, Q. Sun, D. Hou, C. De Sa. "QTIP: Quantization with Trellises and Incoherence Processing". arXiv
  2406.11235.
- turboderp. ExLlamaV3. https://github.com/turboderp-org/exllamav3.
