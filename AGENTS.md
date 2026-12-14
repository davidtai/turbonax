# Working in TurboNAX

Read [Contributing](CONTRIBUTING.md) for verification and reporting. Follow the user's workspace restrictions. Keep builds, Zig, Metal compilation, GPU tests and benchmarks on authorized remote runners.

## Before editing

- Check the branch and working tree. Preserve unrelated edits. Keep private paths, credentials, environment dumps and model data out of commits and PRs.
- Find the operation in the [kernel catalog](docs/kernels/README.md). Follow the Zig guard, cache key and generated defines into the Metal branch. A numbered mode only has meaning within its family.
- Identify the caller's shapes, strides, scale axes, ownership and fallback. Find the reference and state what must match before changing arithmetic.

## During review

- For a specialization, check that every compile-time choice reaches the generated source and distinguishes cache entries where needed. Exercise the boundary on both sides.
- Preserve reduction order, rounding points and synchronization for exact paths. Avoid floating-point atomics. Never loosen a comparison to hide a failure.
- Scope environment overrides to the test. Copy previous values before mutation and restore both set and unset states on every exit.
- Update affected digests and the relevant family guide. Keep the catalog as the only family index. Document new modes in the [mode reference](docs/kernels/modes.md).

## Handoff

Report files changed, checks run, skips, remaining risks and any downstream pin needed. Separate measured results from predictions. Obtain authorization before publishing or merging.
