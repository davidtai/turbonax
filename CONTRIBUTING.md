# Contributing to TurboNAX

Start with the [requirements and SDK contract](README.md#requirements). The [kernel catalog](docs/kernels/README.md) maps operations to source, examples, entry points and tests. For AI-assisted work, also read [AGENTS.md](AGENTS.md). Review generated changes and identify any claims you could not verify.

## Make a focused change

Describe the failing shape or workload and its expected result. Keep a reproducer small enough to run independently. For a dispatch bug, record which implementation actually ran. Include one fallback or tail case when relevant.

Kernels live in `groups/<group>/kernels/`. When you change one, update the `.md` page beside it. A kernel file that names MLX code needs an entry in the table of [`tests/mlx_attribution_test.zig`](tests/mlx_attribution_test.zig); if it adapts MLX code, it also needs Apple's MIT header and a line in [NOTICE](NOTICE). Do not edit the frozen v1 kernel texts under `tests/ref/`: the GPU gates compare with them, and `zig build test` checks their digests.

For documentation, put family behavior and examples in the family guide, file mappings in the catalog and storage contracts in the [format specifications](docs/README.md#the-formats). Keep old anchors working when moving content. Check relative links, source names and examples against the same revision.

## Verify on an authorized runner

1. During iteration, run the smallest relevant check. For an exact path, compare against the named oracle and repeat the candidate. Matching repeated runs alone cannot establish reference parity.
2. At the code commit gate or before benchmarking, run the full applicable suite. `zig build test` covers the MLX-free tests. For GPU coverage, run the `gpu-*` steps of the changed kernels ([tests](README.md#tests)). The `-parity` steps compare bits, and `gpu-bf16-moe-det-gate` checks that repeated runs agree. Report skipped tests separately.
3. Benchmark only after targeted and full checks pass. Use the standard external benchmark harness (`-Dmicrobench=<dir>` for per-kernel speed gates, standard A/B harness for end-to-end serving) rather than hand-written timing loops or clocks inside this repository.

## Submit for review

Explain any public API, pack, default or numerical change. Include a downstream migration or pin update when needed. For documentation-only work, name the static checks performed and cite the original measurements. Link sanitized evidence and omit private data.
