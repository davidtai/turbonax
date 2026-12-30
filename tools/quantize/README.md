# tools/quantize: the HINT quantizer suite

This directory holds the GPU quantizers, Hessian collector, PLE n-gram table builder, pack splicers, and verification
tests for `HINT8`, `HINT4` (`HINT4M`/`HINT4L`/`HINT4XL`), and the table-free `HINT v2` family (`HINT2–HINT6 v2`,
including one-pass mixed-width packs).

## Standard recipe

The standard recipe makes the Qwen4-35B-A3B HINT4L pack in three steps: collect the GPTQ Hessians, quantize, and
attach the n-gram table. The tools' defaults are the recipe's settings. Each command below gives only its inputs and
the collector's two memory limits. We built the pack R0 with these settings on 2026-12-14, and R0 scores the same KLD
as the shipped HINT4L pack (see "Evidence" below).

Two Python environments run the steps:

- The oMLX 0.8.5 venv runs step 1. `collect_h1.py` uses oMLX's own Qwen4 forward (`--forward omlx`), so it must run in
  oMLX's Python.
- The quantizer venv (MLX 0.33, Python 3.12) runs steps 2 and 3, and the tests.

```bash
# 1. Hessians (oMLX 0.8.5 venv)
<omlx-0.8.5-venv>/bin/python -I tools/quantize/collect_h1.py collect \
    --model /path/to/Qwen4-35B-A3B --tokens /path/to/calib-B-ctx2048-n2048.npy --out /path/to/h1-out \
    --cache-limit-gib 16 --mem-limit-gib 240

# 2. Quantize (quantizer venv)
<quantizer-venv>/bin/python -I tools/quantize/quantize_hint4l.py \
    --src /path/to/Qwen4-35B-A3B --dst /path/to/pack --hessians /path/to/h1-out/h1 [--pack-name NAME]

# 3. N-gram table (quantizer venv). First download OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL into
#    /path/to/Qwen4-35B-A3B-NGRAM-HINT4XL, in the same folder as the new pack. assemble refuses a table whose
#    ple_ngram_table.json has another sha256, before it writes anything.
<quantizer-venv>/bin/python -I tools/quantize/quantize_ple_ngram.py assemble \
    --pack /path/to/pack --table /path/to/Qwen4-35B-A3B-NGRAM-HINT4XL --dst /path/to/pack-TL4XL \
    --expect-sha256 9b7ea42dedaa7b30a76674a8b96e6af682c6f7402ec679da470f0727c775e7df
```

### Inputs

| Input | Value |
|---|---|
| Source | Qwen/Qwen4-35B-A3B, revision c06f0c19, BF16; `config.json` sha256 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` |
| Calibration file | `calib-B-ctx2048-n2048.npy`, sha256 `03d4c10c66cc9ec02ee707aa2e465203917d04562612016394d4ea6e42af4df2` |
| Calibration shape | 2,048 sequences of 2,048 tokens (tokenizer acfb8b5f, eos 248044) |
| Calibration text | RedPajama-Data-1T v1.0.0: one 256 MiB head per source, books excluded, mixed by the sources' token counts, seed 0 |
| Calibration record | `calib-B-ctx2048-n2048.npy.json`, sha256 f70d8b7c; written by `yaqa_calib.py` at TurboNAX 9f6bbb4 (not on this branch) |
| N-gram table | OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL; `ple_ngram_table.json` sha256 `9b7ea42dedaa7b30a76674a8b96e6af682c6f7402ec679da470f0727c775e7df` |

The plugin loads the n-gram table from the folder next to the pack. The pack's `config.json` names that folder by the
table directory's name, which `assemble` records.

### Resolved settings

`quantize_hint4l.convert_settings` turns the arguments into these settings, and R0's `hint4l_report.json` records
them. `build_parser()` owns every default: a field that a caller's arguments leave out, from the command line or from
Python, takes the parser's default, and `convert` reads its settings from `convert_settings` only.

| Setting | Value |
|---|---|
| Collector forward | `--forward omlx` (oMLX 0.8.5's Qwen4), `--batch 1`, every sequence of the calibration file |
| Trunk format | `hint8` (`I8-H256-B256F`), GPTQ rounding (`--hint8-rounding gptq`) |
| Expert format | `hint4l-g16` (`L4G16-H256-B256F`, 4.375 bits per weight) |
| Rounding | GPTQ (`--rounding gptq`) on the collected Hessians, act-order on, damping 0.01 (`--gptq-damp`) |
| Start scales and passes | alphas 0.9, 1.0 and 1.1; 2 passes |
| After the sweep | 2 rounds of coordinate descent, each followed by the H-weighted outer-scale refit (`--cd-iters` 2) |
| Expert Hessians | one Hessian per expert; an expert with fewer routed tokens than K takes the bank Hessian; no shrink; no shared bank Hessian |
| Tensors without a Hessian | the MTP head's tensors round RTN (`--rtn-without-hessian mtp`); any other such tensor is refused |
| Compute | Metal GPU only, one shard at a time; every tensor's unpack round trip checked (`--verify`) |
| N-gram table format | `hint4xl` (`L4G16M8-B128F`), `--gram balanced` |

R0's recorded commands also gave `--batch 1 --forward omlx`, `--trunk-format hint8 --expert-format hint4l-g16 --gpu
--rtn-without-hessian mtp --verify` explicitly. `--gpu` no longer exists: the GPU is the only path, and the parser
refuses the flag. `tests/standard_recipe_test.py` checks that those commands, without `--gpu`, and the commands above
resolve to the same settings. Its `build` case runs the bare quantize command end to end on a small
synthetic checkpoint and checks that the pack records R0's recipe fields.

### Time and memory

These numbers come from R0's run records (2026-12-14), on the box that built R0.

| Step | Process peak memory | Wall time |
|---|---:|---:|
| 1. Hessians (`collect_h1.py collect`) | 125 GiB | 1,826 s |
| 2. Quantize (`quantize_hint4l.py`) | 15.3 GiB | 2,216 s |

### Evidence: R0 scores the same as the shipped HINT4L pack

We scored R0 and the shipped HINT4L pack against the strict-f32 oMLX 0.8.5 reference on two selection texts, sel-rp
and sel-code. Each text has 36 windows of 8,192 tokens. Both arms ran on CommunityServe 41f40b61 (dylib 1fd86b37) on
the mlx-serve host f8e4152c, with the 4-bit n-gram table on both arms.

| Pack | sel-rp KLD | sel-rp top-1 | sel-code KLD | sel-code top-1 |
|---|---:|---:|---:|---:|
| Shipped HINT4L | 0.033528 | 92.695% | 0.047800 | 95.370% |
| R0 | 0.033502 | 92.721% | 0.047794 | 95.370% |

The paired block bootstrap over windows (blocks of 1 window, 10,000 replicates, 95% percentile interval) gives the KLD difference shipped HINT4L − R0:

| Text | Difference | 95% interval |
|---|---:|---|
| sel-rp | +0.000027 | −0.000291 to +0.000348 |
| sel-code | +0.000006 | −0.000493 to +0.000531 |

Both intervals contain zero.

### How to check a new pack against the recipe

Run `tests/standard_recipe_test.py` to check that the tools still resolve to the recipe. Then score the pack with the
KLD harness above (llm-test-infra `harness/kld`, run through `lanes/qwen4-35b/kld_candidate.sh`) on the same score path, and compare it with the shipped HINT4L pack by the paired block bootstrap.

### Rebuilding the n-gram table (not part of the recipe)

The published table was built at TurboNAX 6136bcf (ticket 1169) with `quantize_ple_ngram.py convert --gram balanced
--format hint4xl`, then `table --repo OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL`. `convert` now defaults to those two
settings. Use `convert` to rebuild the table only. This branch has the `formats/block_lut.py` of 4d6030f, not of
6136bcf, and nobody has checked that `convert` here gives the published bytes.

### Experimental options

Every other option is experimental and off by default. The recipe does not use any of them.

| Option | What it does |
|---|---|
| `quantize_hint4l.py --no-hessians` | Rounds every tensor RTN, with no calibration data |
| `quantize_hint4l.py --fast` | One RTN pass at alpha 1.0 (with `--no-hessians`), or six start scales for GPTQ |
| `quantize_hint4l.py --sweep-only` | GPTAQ's switch: keeps the GPTQ sweep's codes and scales, with no coordinate descent and no refit |
| `quantize_hint4l.py --rounding yaqa --sketch <dir>`, `--rounding gptq --sketch <dir>` | YAQA, or GPTQ on a sketch's H1 (see "Rounding") |
| `quantize_hint4l.py --mixed-hint8-layers` | Keeps the named layers' experts in HINT8 |
| `quantize_hint4l.py --emit-as-hint8` | Writes decoded int8 and f32 tensors, for a proxy evaluation with no HINT4 kernels |
| `quantize_hint4l.py --expert-h-shrink` | Mixes each expert's Hessian with the bank Hessian |
| `quantize_hint4l.py --shared-bank-hessian` | Rounds every expert of a bank on one shared Hessian |
| `collect_h1.py --full-k-layers` | Sums the whole K × K Hessian of each expert in the named layers |
| `collect_h1.py --counts-only` | Writes only each expert's routed-token counts |
| `collect_h1.py --seq-start` | Starts at a later calibration sequence (with `--max-seqs`, a range) |
| Per-layer allocation | `splice_trunk.py layers` builds a pack from a per-layer plan; the tool that makes plans, `alloc_sens.py`, is not on this branch |

These are not on this branch: the calibration mix (`calib_code.py`), sequential GPTAQ and the T1 n-gram table.

## Table-free HINT v2 family (`hint_v2.py` and `hint4_v2.py`)

`hint_v2.py` builds, probes, expands, and verifies the table-free `HINT2–HINT6 v2` format family
([docs/formats/hint-v2.md](../../docs/formats/hint-v2.md), [docs/formats/hint4-v2.md](../../docs/formats/hint4-v2.md)):
IEEE half-float bit-formula magnitudes with zero LUT, single-tensor `b256-plane` code packing, and `F32` outer scales
per `H256`-rotated 256-weight block (`B256F`). `HINT3–HINT6 v2` use per-16-weight `16s × 16d` `U8` selectors
(`16 B/256w`); canonical `HINT2 v2` (`2.750 bpw`) uses per-8-weight `4s × 8d` 5-bit split-plane selectors
(`20 B/256w`: `16 B` low nibbles + `4 B` `u32` top-bit mask). It uses the standard recipe's GPU GPTQ settings
(`recipe_form`: `passes=2`, `M8_ALPHAS`, `damp=0.01`, `cd_iters=2`) through `round_tensor` and keeps every untouched
shard as a hard link to `--base`.

`hint4_v2.py` is a thin wrapper over `hint_v2.py` locked to `--bits 4 --scope experts` (`HINT4 v2`, `4.625 bpw`).

### Commands and options

| Command | Options (defaults) | What it does |
|---|---|---|
| `hint_v2.py probe` | `--src`, `--hessians`, `--out`, `--bits {2,3,4,5,6}` (`4`), `--scope {experts,trunk,all}` (`experts`), `--layers` (`5,20,35`), `--experts` (`32`), `--tables` (comma list) | Runs GPU GPTQ on a sample of routed expert banks and/or 2D trunk linears and writes relative Hessian-weighted errors (`geomean_vs_hint4l`) against `HINT4L`. |
| `hint_v2.py build` | `--src`, `--hessians`, `--base`, `--dst`, `--bits {2,3,4,5,6}` (`4`), `--trunk-bits {2,3,4,5,6}` (`None`), `--down-bits {2,3,4,5,6}` (`None`), `--scope {experts,trunk,all}` (`experts`), `--emit-as-hint8` | Quantizes the targeted scope(s) in one pass (with optional independent widths for 2D trunk or routed `*.down_proj` banks), verifies `decode_packed(codes, mscales) == q` for every tensor in RAM, and writes a new pack (atomic `.partial` rename; never overwrites). With `--emit-as-hint8`, writes lossless decoded `I8 + F32` `HINT8` weights directly (no `.mscales`) for offline KLD evaluation. |
| `hint_v2.py expand` | `--pack`, `--dst`, `--bits {2,3,4,5,6}` (`None`), `--trunk-bits {2,3,4,5,6}` (`None`), `--down-bits {2,3,4,5,6}` (`None`), `--scope {experts,trunk,all}` (`all`) | Validates every target tensor header (and verifies recorded widths when `--bits`/`--trunk-bits`/`--down-bits` are passed) before creating `.partial`, then losslessly decodes packed `b256-plane` experts (`[E, N, K]`) and/or trunk linears (`[N, K]`, reshaping `K == 256` scales to 1-D `[N]`) to `HINT8`. Also supports legacy `hint4_v2` and `hint4l-g16` expert packs. |
| `hint_v2.py check` | `--base`, `--pack`, `[--expanded]`, `--bits {2,3,4,5,6}` (`None`), `--trunk-bits {2,3,4,5,6}` (`None`), `--down-bits {2,3,4,5,6}` (`None`), `--scope {experts,trunk,all}` (`all`) | Verifies that only targeted tensors changed vs `--base` (untouched tensors byte-identical), that dtypes/shapes/metadata agree (checking recorded widths when `--bits`/`--trunk-bits`/`--down-bits` are passed), that `--emit-as-hint8` packs contain only valid table levels per group (`groups_off_table == 0`), and that `--expanded` matches `decode_packed` byte for byte. A format record that is not true fails the check. |
| `hint_v2.py restate` | `--pack`, `--check`, `--table`, `--mixed-layers FORMAT=LAYERS` (repeatable) | Writes the format records in `config.json` again and leaves the weights alone. `--check` writes nothing and exits 1 if a record is not true. `--table` is the n-gram table's folder if it is not next to the pack. `--mixed-layers` names the expert layers in another format than the rest (e.g. `hint8=0-3,7`), for a pack that has such layers and no list of them. |

### One-pass uniform and mixed-width examples

```bash
# Uniform HINT4 v2 routed experts (4.625 bpw) on top of a HINT8/HINT4L base pack
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/src --hessians /path/to/h1 --base /path/to/base --dst /path/to/pack-h4v2 \
    --bits 4 --scope experts

# One-pass HINT4/2: HINT4 v2 trunk (4.625 bpw) + canonical HINT2 v2 G8 4s x 8d experts (2.750 bpw), keeping HINT4 v2 engrams
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/src --hessians /path/to/h1 --base /path/to/base --dst /path/to/pack-h4t-h2e \
    --bits 2 --trunk-bits 4 --scope all

# One-pass HINT5 trunk (5.625 bpw) + HINT3 routed experts (3.625 bpw)
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/src --hessians /path/to/h1 --base /path/to/base --dst /path/to/pack-h5t-h3e \
    --bits 3 --trunk-bits 5 --scope all

# One-pass HINT6 trunk (6.625 bpw) + HINT4 v2 routed experts (4.625 bpw)
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/src --hessians /path/to/h1 --base /path/to/base --dst /path/to/pack-h6t-h4e \
    --bits 4 --trunk-bits 6 --scope all

# One-pass projection split: HINT5 down_proj + HINT3 gate_up_proj (4.29 bpw experts)
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/src --hessians /path/to/h1 --base /path/to/base --dst /path/to/pack-h5d-h3gu \
    --bits 3 --down-bits 5 --scope experts [--emit-as-hint8]

# Expand and verify a mixed-width pack
python3 -I tools/quantize/hint_v2.py expand --pack /path/to/pack-h5d-h3gu --dst /path/to/pack-h5d-h3gu-i8
python3 -I tools/quantize/hint_v2.py check --base /path/to/base --pack /path/to/pack-h5d-h3gu \
    --expanded /path/to/pack-h5d-h3gu-i8 --bits 3 --down-bits 5 --scope experts
```

### Fail-closed metadata rules (`hint_v2.py`)

- In `build`, `expand`, and `check`, `--trunk-bits` is refused unless `--scope` includes `trunk`, and `--down-bits` is
  refused unless `--scope` includes `experts`. In `build`, `--down-bits != --bits` also requires the pack to contain
  both `*.down_proj` and non-`down_proj` (`gate_up_proj`) expert banks.
- `format_records.py` writes the format records of `config.json` for every tool here, and checks them against the finished
  files: a record names a format if and only if the weights are stored in it. Its rules are on the
  [format page](../../docs/formats/hint-v2.md#pack-metadata). `build`, `expand` and the splices check the pack they start
  from in the same way, before they write anything.
- Uniform scopes write `hint_v2.<scope>` (`bits`, `format`, `layout`, `packing: "b256-plane"`, `table`,
  `k_scale_hex`, `k_shift_hex`, `levels`, `tensors`, `tool_commit`, `rounding`, `hessians`, `relative_h_error`, `kept`)
  and matching `hint4l_quant.{expert,trunk}_format` (`hint2v2-g8-m5` or `hint{B}v2-g16-m8`). With `--emit-as-hint8` and
  after `expand` the format is `hint8`, and the record is in `decoded_from.<scope>`.
- Uniform 4-bit experts also have the `hint4_v2` block, and no other pack has it.
- After an edit of `config.json` by hand, run `hint_v2.py restate --pack <pack> --check`.
- When `--down-bits != --bits`, `hint_v2.experts.down_proj` records the `down_proj` width, canonical table, levels, and
  tensor list, and packed packs record `hint4l_quant.expert_format = "hint{B}+down{D}v2-g16-m8"` (or `hint2+down{D}v2-g8-m5`)
  and `expert_layout = "L{B}+D{D}G16M8-H256-B256F-V2"` (or `L2+D{D}G8M5-H256-B256F-V2`) so engines that only support
  uniform experts fail closed.

## PLE n-gram table quantizer (`quantize_ple_ngram.py`)

Quantizes, attaches, expands, and verifies unrotated 128-value PLE n-gram table rows (kept at `HINT4 v2` across all
`HINT2–HINT6 v2` packs because the n-gram table is disk-streamed):

| Subcommand | Key options | What it does |
|---|---|---|
| `selftest` | — | Runs round-trip and GPTQ-vs-RTN checks across all supported PLE row formats. |
| `proxy` | `--src`, `--calib`, `--seqs` (`2016:2048`), `--out`, `--gram {raw,balanced}` (`balanced`), `--formats` (`hint4l,hint4xl`) | Scores candidate PLE row formats against calibration n-gram activation Grams. |
| `convert` | `--src`, `--out`, `--source-name`, `--gram {raw,balanced}` (`balanced`), `--format {hint4l,hint4xl,hint4v2}` (`hint4xl`) | Quantizes the PLE table on GPU (`hint4l`: `L4G16-B128F`, `72 B/row`; `hint4xl`: `L4G16M8-B128F`, `76 B/row`; `hint4v2`: `L4G16M8-B128F-V2` table-free `16s × 16d`, `76 B/row`). |
| `assemble` | `--pack`, `--dst`, `--table` or `--artifact`, `--expect-sha256` | Attaches a verified PLE n-gram table directory/artifact to a pack and records its metadata in `config.json`. |
| `expand` | `--artifact`, `--pack`, `--dst` | Losslessly expands quantized PLE n-gram table rows from `--artifact` into `--dst` (copying/linking non-PLE tensors from `--pack`) back to `BF16` for parity/KLD checks. |
| `table` | `--artifact`, `--dst`, `--repo` | Packages a converted PLE table artifact into a standalone publishable directory with `ple_ngram_table.json`. |

## Complete CLI reference (`quantize_hint4l.py`, `collect_h1.py`, `splice_trunk.py`)

### `quantize_hint4l.py` options

- **Inputs / outputs:** `--src`, `--dst`, `--pack-name`, `--dry-run`, `--oracle`, `--verify` / `--no-verify` (default on), `--chunk-rows` (`1024`).
- **Formats & selection:** `--expert-format {hint4l-g8,hint4l-g16b,hint4l-g16-m6,hint4l-g16-m8,hint4l-g16,hint4l-g32,hint8,raw}` (`hint4l-g16`), `--trunk-format {hint8,hint4l-g8,hint4l-g16b,hint4l-g16,hint4l-g32,raw}` (`hint8`), `--emit-as-hint8`, `--bf16-scales`, `--lut-npy`, `--mixed-hint8-layers`, `--include-vision`, `--include` (repeatable regex), `--exclude` (repeatable regex).
- **Rounding & Hessians:** `--rounding {gptq,yaqa}` (`gptq`), `--hessians`, `--no-hessians`, `--fast`, `--hint8-rounding {gptq,rtn}` (`gptq`), `--gptq-damp` (`0.01`), `--cd-iters` (default `None`, resolves to `2` in `convert_settings`), `--sweep-only`, `--shared-bank-hessian`, `--min-expert-tokens` (default `K`), `--expert-h-shrink`, `--rtn-without-hessian {none,mtp,any}` (`mtp`), `--sketch`, `--yaqa-row-block` (`64`), `--yaqa-damp-out`, `--sketch-truncated-ok`.

### `collect_h1.py` subcommands

- `collect`: `--model`, `--tokens`, `--out`, `--forward omlx`, `--batch` (`1`), `--seq-start` (`0`), `--max-seqs`, `--max-nll` (`6.0`), `--split-layers`, `--split-at` (`1536`), `--full-k-layers`, `--counts-only`, `--no-nax`, `--mem-limit-gib`, `--cache-limit-gib`.
- `compare <new> <ref> [--json <path>]`: diffs two collected H1 directories.
- `selftest`: runs synthetic H1 collection self-checks.

### `splice_trunk.py` subcommands

- `build`: `--base`, `--src`, `--hessians`, `--dst`, `--gptq-damp` (`0.01`) — re-rounds a pack's `HINT8` trunk linears with GPTQ while hardlinking untouched shards.
- `check`: `--base`, `--dst` — verifies a `splice_trunk.py build` pack against `--base`.
- `donor`: `--base`, `--donor`, `--dst`, `--layers`, `--workers` (`4`) — replaces routed expert banks of `--layers` (e.g. `0-9,20`) byte for byte from `--donor`.
- `donor-check`: `--base`, `--donor`, `--dst` — verifies a `donor` splice against `--base` and `--donor`.
- `layers`: `--base`, `--plan`, `--pack` (repeatable `NAME=DIR`), `--dst`, `--pack-name`, `--workers` (`4`) — applies a per-layer allocation plan.
- `layers-check`: `--base`, `--dst` — verifies a `layers` splice against `--base` and each recorded donor.

## Other uses

`quantize_hint4l.py` converts a 16-bit safetensors checkpoint into a pack with a HINT8 trunk and HINT4 expert banks.
HINT8 is Hadamard int8 ([docs/formats/hint8.md](../../docs/formats/hint8.md)), and HINT4 is Hadamard int4 with a lookup
table ([docs/formats/hint4.md](../../docs/formats/hint4.md)). We made our Qwen4-35B-A3B HINT4 packs with this tool,
including the round-to-nearest build of Qwen4-35B-A3B-HINT4L, which the [research report](../../docs/paper/README.md)
measures as HINT4L-GPTQ-RP. The tool refuses a source that is already quantized, so every pack starts from the 16-bit
checkpoint.

The quantizer needs Python 3.9 or later, NumPy, and MLX on an Apple silicon Mac: every rounding runs on the GPU. Run
it from any directory; it finds its `formats` package next to itself.

```bash
# Print the plan (each tensor's format and the estimated size) without writing; needs no Hessians
python3 tools/quantize/quantize_hint4l.py --src /path/to/model --dry-run

# Experimental: round to nearest, with no calibration data
python3 tools/quantize/quantize_hint4l.py --src /path/to/model --dst /path/to/model-hint4l-rtn --no-hessians

# The self-contained check: synthetic checkpoints, round trips and GPTQ gains
python3 tools/quantize/quantize_hint4l.py --oracle
```

## What it writes

The tool classifies each tensor by its name and shape (`classify_tensor`). The trunk linears are attention, the dense
MLP, the shared expert, the hyper-connections, the per-layer embedding and the LM head (`TRUNK_2D_SUFFIXES`). Norms,
biases, embeddings and the router stay as they are. A tensor whose K is not a multiple of 256 also stays as it is.

The trunk becomes HINT8, `I8-H256-B256F`, with block-major scales [K/256, N], or one scale per row when K is 256
(`quantize_hint8_2d_from_rot`). The experts become the HINT4 variant that `--expert-format` names, HINT4L by default.
`--mixed-hint8-layers` keeps the experts of the named layers in HINT8. Each HINT4 tensor `<base>` is stored as
`<base>.weight` (U8 codes), `<base>.mscales` (the selectors) and `<base>.scales` (F32).

The pack's `config.json` gains a `hint4l_quant` object. It records the trunk and expert formats, `hadamard` 256,
`block_size` 256, the rounding and its settings, and the tool's git commit. The tool also writes `hint4l_report.json`,
which lists each tensor's format, size, SQNR and rounding, and the Hessian that each expert bank used.

| `--expert-format` | Format | Layout | Bits per weight | Kernels on `main` |
|---|---|---|---:|---|
| `hint4l-g16` (default) | HINT4L | `L4G16-H256-B256F` | 4.375 | Yes |
| `hint4l-g32` | HINT4M | `L4G32-H256-B256F` | 4.250 | Yes |
| `hint4l-g16-m8` | HINT4XL | `L4G16M8-H256-B256F`; needs `--lut-npy` with the `g16-m8-v1` table | 4.625 | Yes |
| `hint4l-g8` | Not a standard format | `L4G8-H256-B256F` | 4.625 | No |
| `hint4l-g16b` | Not a standard format | `L4G16` with a 2-bit bias per 16 weights | 4.500 | No |
| `hint4l-g16-m6` | Not a standard format | `L4G16` with a table from `--lut-npy` | 4.500 | No |

The bits per weight come from `target_bpw`. The tool checks the `--lut-npy` table of `hint4l-g16-m8` against the
sha256 in `hint_spec.py` (`LUT_TABLE_SHA256`) and refuses any other table (`load_m8_lut`).

## Rounding

The tool picks the codes, the selectors and the block scales of each 256-value block in one of three ways. All three
run on the GPU through one entry point, `round_tensor` (`formats/gpu_lut.py`); see "Where the rounding runs" below.
The functions named in this section are the numpy float64 reference rounders in `tests/reference/`, which the GPU
code follows step for step.

GPTQ is the recipe's rounding (`--rounding gptq`, the default, with `--hessians`). It follows Frantar et al.: it
rounds column by column and feeds each error forward through the Cholesky factor of the inverse Hessian, H = Σ xᵀx of
the layer's input on calibration tokens (`_ldlq_lut_sweep`). Our GPTQ differs from the
paper's in six ways:

- The grid is a HINT4 table, not a uniform grid per group. The table has 16 rows of 16 int8 levels for HINT4M and
  HINT4L, and 256 rows for HINT4XL. Each group has one selector, and each 256 weights have one f32 scale.
- Each block scale is the best of a few multiples of the start scale by the Hessian-weighted error
  (`_init_scales_h_weighted`). By default these are RTN's 0.90, 1.0 and 1.10; with
  `--fast`, six multiples from 0.82 to 1.12. GPTQ uses min-max.
- After the sweep, `--cd-iters` passes (2 by default) of coordinate descent pick codes again against the Hessian, and
  each pass ends with a closed-form refit of the block scales (`_cd_refine_lut`).
- The Hessians are the 256 × 256 diagonal blocks of the H256-rotated input, and each block is swept on its own
  (`pack_lut_gptq_b256f`). The tool also accepts full K × K Hessians, for a linear, a whole bank or each expert
  (`pack_lut_gptq_full_k`): act-order then runs over all K columns.
- Act-order moves whole groups (16 columns for HINT4L), in descending mean H diagonal inside each block. GPTQ sorts
  single columns.
- Each routed expert has its own Hessian (see "Hessian files").

HINT8 tensors (the trunk, and the experts with `--expert-format hint8`) also take GPTQ when `--hessians` has their
Hessian. The MTP head's tensors have no Hessian, and they round RTN with a logged line (`--rtn-without-hessian mtp`,
the default). Any other tensor without a Hessian is refused by name. `--hint8-rounding rtn` keeps all HINT8 tensors
RTN. The HINT8 grid is plain symmetric int8, -127..127, under the RTN block scales s = max(a/127, 1e-20), which GPTQ
leaves unchanged. Each column rounds as RTN does, rint(f32(w) × 1/s), and the error feeds forward through the
Cholesky factor, with the same damping as the HINT4 GPTQ. HINT8 has no selector groups, so act-order moves single
columns, as in the GPTQ paper, and the error reaches later columns in lazy batches of 16 (`gptq_hint8_rows`,
`_ldlq_int8_sweep`). With an identity Hessian the codes are exactly RTN's (`--oracle`, case
12). The marker's `hint8_rounding` records which HINT8
tensors took GPTQ and names the ones left at RTN.

The report checked this GPTQ against the authors' code. Set up alike in float64, the codes matched in every case but
two known differences ([Appendix M.4](../../docs/paper/README.md#m4-gptq-against-the-authors-code)).

Round to nearest (RTN, `--no-hessians`) is experimental and needs no calibration data. Without `--hessians` or
`--no-hessians` the tool refuses to round. For each block RTN sets a start scale from the largest sub-block RMS. For
each group it tries every table row, takes the nearest level for each value, and keeps the row with the smallest
squared error. Then it refits the block scale by least squares (`pack_lut_b256f`). It tries
the start scales 0.90, 1.0 and 1.10 and runs two passes; `--fast` runs one pass at 1.0 (`round_settings`).

YAQA (`--rounding yaqa --sketch <dir>`) is an experimental research option. It rounds each expert against a
Kronecker-factored sketch of the model's KL Hessian, H_O ⊗ H_I, with feedback along both the output and the input
dimension (`pack_lut_yaqa`). With a diagonal H_O it runs GPTQ's code path, bit for bit. The input factor may be
256-blocks or full K × K. Paper mode (`--yaqa-mode paper`, the official code's form) is not in this tool.
`--rounding gptq --sketch <dir>` runs GPTQ on the sketch's own H1. On Qwen4-35B-A3B at 2,048 calibration sequences,
YAQA in paper mode (run from another branch) scored 19.3% ± 7.2% worse than GPTQ with the full H1 on a held-out
Fisher-weighted error ([Appendix M.5](../../docs/paper/README.md#m5-yaqa-against-its-paper-and-its-official-code)).
The YAQA-B pack's KLD was 0.04103 against 0.03911 for HINT4L-GPTQ-RP (Table M3 of the report).

### Where the rounding runs

Every rounding that writes a pack runs on the GPU (MLX Metal), through one entry point, `round_tensor` in
`formats/gpu_lut.py`. It is a table from the format, the tensor's rows (a 2-D tensor or a stacked bank) and the
Hessian's form (none, 256-blocks or full K × K, shared or per expert, or YAQA factors) to a GPU rounder. It checks the
Hessian's shape against the tensor, and it refuses a form that the table does not have, by name. There is no CPU path
and no switch for one: `--gpu`, `--no-gpu`, `--workers` and `--no-actorder` are gone, and the parsers refuse them. The
H256 rotation, the HINT8 scales (a / 127, correctly rounded, equal bit for bit to the float64 reference for every
finite a), GPTQ's Hessian step (damping, act-order and the factor of H^-1, a recursive Cholesky and triangular inverse
from MLX f32 matmuls), the sweeps, coordinate descent and the scale refits all run there, in float32. Full K × K
Hessians sweep in chunks of 256 columns, and each chunk's error reaches the later columns in one matmul.

The numpy float64 rounders are in `tests/reference/`, for the checks only: `tests/gpu_rounding_parity.py` compares
the GPU with them on real tensors, and `--oracle` and the tests use them. No pack builder loads them
(`tests/round_tensor_test.py`). The GPU's codes can differ from the float64 reference's where the feedback order
rounds differently; the parity check bounds the GPU's Hessian-weighted error at 1.01 times the reference's.
`finish_gram_gpu` adds raw x^T x parts and rotates the Gram into the H256 basis on the GPU. A box job that builds a
pack runs `require_round_tensor.sh <turbonax tree>` in its preflight: it refuses a checkout older than `round_tensor`.

## Hessian files

`--hessians` takes a directory of `.npy` files or one `.npz` file. `collect_h1.py collect --out <dir>` writes the
directory `<dir>/h1` and the record `<dir>/meta.json`. The quantizer refuses a Hessian directory without the
collector's `meta.json`. The tool looks up each tensor's Hessian by its name, for example
`layers.20.mlp.experts.down_proj.npy` (`_hessian_keys`). Every Hessian is in the H256-rotated basis of the tensor's
input. A trunk linear takes [K/256, 256, 256] or [K, K].

An expert bank [E, N, K] takes one Hessian per expert, [E, K/256, 256, 256], by default. It also needs
`<bank>.tokens.npy`, each expert's routed-token count. When an expert falls back or `--expert-h-shrink` is on, it needs
`<bank>.bank.npy` too, the Hessian of the whole bank. `resolve_bank_hessian` applies these rules:

- An expert with fewer routed tokens than `--min-expert-tokens` (default K) takes the bank Hessian. The report counts
  each such fallback and names the expert.
- A single Hessian shared by all experts is refused unless `--shared-bank-hessian` is given. With the flag the tool
  prints a warning, and the report records the shared source.
- `--expert-h-shrink` mixes each expert's Hessian with the bank's, a H_e + (1 − a) H_bank with a = n / (n + d), where n
  is the expert's token count and d the Hessian's block width. It is off by default.

The HINT4L pack in the report used 2,048 RedPajama sequences of 2,048 tokens and one input-side Hessian per routed
expert ([Appendix M.1](../../docs/paper/README.md#m1-the-packs)). The standard recipe's calibration file is in
"Standard recipe" above.

## Tests

Run every test on a box with the quantizer venv, never on a laptop.

| Command | What it checks |
|---|---|
| `tests/standard_recipe_test.py` | Each tool's bare command line resolves to the standard recipe, and R0's recorded commands resolve to the same settings; the refusal of a run with no Hessians; the bare quantize command end to end on a synthetic checkpoint against R0's recipe fields (`build`); `assemble --expect-sha256` on a tiny table (`ngram-sha`) |
| `tests/round_tensor_test.py` | Every builder (convert, `splice_trunk.py build`, the n-gram `convert`) rounds each tensor through `round_tensor` and loads no reference rounder; the parsers refuse the removed flags; `round_tensor`'s refusals by name; the HINT8 scale rule bit for bit over every finite f32; `require_round_tensor.sh` |
| `tests/gpu_rounding_test.py`, `tests/hint8_gptq_gpu_test.py` | The GPU factor, act-order ties, padding, refusal; HINT4 and HINT8 GPTQ on planted Hessians against the reference |
| `tests/gpu_rounding_parity.py` | The GPU rounders against the float64 reference on real tensors and real Hessians (codes, proxy, SQNR); needs data, see its header |
| `tests/hessian_guards_test.py` | The Hessian guards: factor refusals, missing Hessians, records, act-order and the sweep-only switch |
| `tests/hint4_v2_test.py` | HINT4 v2 without a GPU: the level table against f32 arithmetic, and `expand` and `check` with planted faults |
| `tests/hint36_format_test.py` | The [HINT v2 family](../../docs/formats/hint-v2.md) without a GPU: names, constants, levels, bit positions and the refusal of wrong pack records, at 3 to 6 bits |
| `tests/format_records_test.py` | The format records without a GPU: every format against its own stored shapes and those of the others, mixed layers, the MTP head, the n-gram table, each command in turn, and `restate` on the records of older tools |
| `tests/hint36_v2_test.py` | The family on the GPU: rounding at each width, packing against the CPU, and `hint_v2.py` end to end |
| `quantize_hint4l.py --oracle` | Synthetic checkpoints end to end: round trips, GPTQ gains, splices and GPU parity |
| `quantize_ple_ngram.py selftest` | The n-gram row formats' round trips, and GPTQ against RTN on its objective |
| `tests/v1_check.py <pack>` | A pack against the HINT8/HINT4L standard; it needs a pack (the oracle runs it on a synthetic one) |

## Files

| File | What it holds |
|---|---|
| `quantize_hint4l.py` | The command line, the settings owner (`convert_settings`), the tensor rules, the safetensors reader and writer, the Hessian policy and the self-check |
| `collect_h1.py` | Collects the GPTQ Hessians (H1) from oMLX's BF16 forward; `compare` diffs two H1 directories |
| `quantize_ple_ngram.py` | The PLE n-gram table: `assemble` puts a table next to a pack; `convert` and `table` rebuild one |
| `hint_spec.py` | The HINT rules on the quantizer side: the rotation, the HINT8 and HINT4XL blocks and layouts, the HINT4XL table hash and the source guard |
| `format_records.py` | The one owner of the format records in a pack's `config.json`, with the format and layout names and the stored shape of each format |
| `hint_v2.py`, `hint4_v2.py` | Rounds, packs, expands and checks the HINT v2 family at 3 to 6 bits, for experts and trunk linears; `hint4_v2.py` is its command line for HINT4 v2 experts only |
| `formats/formula_lut.py` | The formula tables of the HINT v2 family, their constants and their names |
| `formats/block_lut.py` | The HINT4 tables, GPTQ's float64 factor (`_ldlq_factor`), pack and unpack, and the `b256-plane` packing |
| `formats/block_lm16.py` | A 16-level Lloyd-Max codebook whose scale constant the HINT4 rounders use |
| `formats/common.py` | The H256 rotation in float64, baseline 4-bit formats and the error metrics |
| `formats/trellis.py` | Trellis-coded 4-bit prototypes that the package exports; the quantizer does not write them |
| `formats/gpu_lut.py`, `formats/mlx_f32.py` | `round_tensor` and the MLX Metal kernels behind it, and the MLX import that keeps float32 matmuls at full precision |
| `formats/yaqa.py`, `formats/yaqa_gpu.py` | YAQA's math and the reader of sketch directories; YAQA on the GPU |
| `splice_trunk.py` | Builds packs from other packs byte for byte: the GPTQ trunk splice, the donor splice and the per-layer splice (`layers`), each with its check |
| `tests/` | The tests in "Tests" above; `tests/reference/` holds the numpy float64 reference rounders |
| `require_round_tensor.sh` | A box job's preflight: refuses a TurboNAX checkout older than `round_tensor` |

The YAQA sketch collector, `yaqa_sketch.py`, is not in this directory. The format of a sketch directory is described
in `formats/yaqa.py` ("the sketch store").

## Sources and licenses

These files are under the repository's Apache License 2.0. The GPTQ code is our own; the authors' code ran only as a test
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
