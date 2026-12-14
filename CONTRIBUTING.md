# Contributing to TurboNAX

Start with the [requirements and SDK contract](README.md#requirements). The [kernel catalog](docs/kernels/README.md) maps operations to source, examples, entry points and tests. For AI-assisted work, also read [AGENTS.md](AGENTS.md). Review generated changes and identify any claims you could not verify.

## Make a focused change

Describe the failing shape or workload and its expected result. Keep a reproducer small enough to run independently. For a dispatch bug, record which implementation actually ran. Include one fallback or tail case when relevant.

A Metal change needs a matching line in [the digest list](src/digests.txt). From `src/`, run `shasum -a 256 kernels/gemm.metal` with the changed file's relative path. Replace its line, add new paths in order and remove deleted paths. Check shared fragments as well as standalone kernels.

For documentation, put family behavior and examples in the family guide, file mappings in the catalog and storage contracts in the [format specifications](docs/README.md#the-formats). Keep old anchors working when moving content. Check relative links, source names and examples against the same revision.

## Verify on an authorized runner

1. During iteration, run the smallest relevant check. For an exact path, compare against the named oracle and repeat the candidate. Matching repeated runs alone cannot establish reference parity.
2. At the code commit gate or before benchmarking, run the full applicable suite. `zig build test` covers the MLX-free tests. For GPU coverage, a consumer links MLX and Metal using [the GPU test instructions](README.md#tests). Report skipped tests separately.
3. Benchmark only after targeted and full checks pass. Hold the machine, model, inputs, concurrency and runtime settings fixed. Alternate control and candidate order. Record revisions, raw samples and output checks. For concurrent serving, include elapsed time from first submission through last completion and report steady decode separately.

## Submit for review

Explain any public API, pack, default or numerical change. Include a downstream migration or pin update when needed. For documentation-only work, name the static checks performed and cite the original measurements. Link sanitized evidence and omit private data.
