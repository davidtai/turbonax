#!/usr/bin/env bash
# Verify that adding, deleting, or editing files under `src/` or `groups/`
# invalidates every cached build/test check in TurboNAX that walks those trees
# (attribution, digests, no-float-atomics, fusion-gen/air-check, dispatch table)
# without deleting `.zig-cache`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP_BASE="$(mktemp -d "${TMPDIR:-/tmp}/turbonax-dir-watch.XXXXXX")"
trap 'rm -rf "$TMP_BASE"' EXIT
TMP_REAL="$(cd "$TMP_BASE" && pwd -P)"
WORK="$TMP_REAL/repo"
mkdir -p "$WORK"

# Copy tracked/working tree into an isolated workspace with a fresh `.zig-cache`.
tar -C "$ROOT" \
  --exclude='.zig-cache' \
  --exclude='zig-out' \
  --exclude='.git' \
  --exclude='zig-pkg' \
  -cf - . | tar -xf - -C "$WORK"

cd "$WORK"

# ── T0: Warm build populates .zig-cache and unchanged rebuild hits step cache ─
zig build test
zig build test --summary all > "$TMP_REAL/t0_warm.txt" 2>&1
for step_pat in \
  "run test digests.*cached" \
  "run test turbonax-no-float-atomics-test.*cached" \
  "turbonax-fusion-gen.*cached"; do
  if ! grep -Eq "$step_pat" "$TMP_REAL/t0_warm.txt"; then
    echo "FAIL T0: unchanged warm rebuild did not hit step cache ($step_pat)" >&2
    tail -n 30 "$TMP_REAL/t0_warm.txt" >&2
    exit 1
  fi
done
cfg0="$(zig build --print-configuration-path)"
case "$cfg0" in
  .zig-cache/c/*|*/.zig-cache/c/*)
    cfg0b="$(zig build --print-configuration-path)"
    if [ "$cfg0" != "$cfg0b" ]; then
      echo "FAIL T0: unchanged tree missed configure cache ($cfg0 vs $cfg0b)" >&2
      exit 1
    fi
    ;;
esac
echo "PASS T0: warm cache populated and unchanged rebuild hit step cache"

# ── T1: Warm cache + add unlisted MLX .qkh.hpp under groups/ turns red ───────
probe_mlx="$WORK/groups/nax_bf16/kernels/unlisted_mlx_probe.qkh.hpp"
printf '// port of qmv_fast_impl with 0x00f0 mask\n' > "$probe_mlx"
set +e
out_t1="$(zig build test 2>&1)"
rc_t1=$?
set -e
if [ "$rc_t1" -eq 0 ]; then
  echo "FAIL T1: adding unlisted MLX kernel under groups/ passed with warm cache" >&2
  exit 1
fi
if ! printf '%s\n' "$out_t1" | grep -Fq "UnclassifiedMlxReference"; then
  echo "FAIL T1: expected UnclassifiedMlxReference, got:" >&2
  printf '%s\n' "$out_t1" | tail -n 20 >&2
  exit 1
fi
rm -f "$probe_mlx"
zig build test
echo "PASS T1: warm cache caught added unlisted MLX kernel under groups/ and recovered on delete"

# ── T2: Warm cache + add unlisted .metal under src/ turns digests red ────────
probe_metal="$WORK/src/qmm/unlisted_probe.metal"
printf 'kernel void unlisted_probe() {}\n' > "$probe_metal"
set +e
out_t2="$(zig build test 2>&1)"
rc_t2=$?
set -e
if [ "$rc_t2" -eq 0 ]; then
  echo "FAIL T2: adding unlisted .metal under src/ passed with warm cache" >&2
  exit 1
fi
if ! printf '%s\n' "$out_t2" | grep -Fq "KernelFileUnlisted"; then
  echo "FAIL T2: expected KernelFileUnlisted, got:" >&2
  printf '%s\n' "$out_t2" | tail -n 20 >&2
  exit 1
fi
rm -f "$probe_metal"
zig build test
echo "PASS T2: warm cache caught added unlisted .metal under src/ and recovered on delete"

# ── T3: Warm cache + add atomic_float .qkh.hpp under groups/ turns red ───────
probe_atomic="$WORK/groups/nax_int8/kernels/bad_atomic_probe.qkh.hpp"
printf 'struct Bad { atomic_float acc; };\n' > "$probe_atomic"
set +e
out_t3="$(zig build test 2>&1)"
rc_t3=$?
set -e
if [ "$rc_t3" -eq 0 ]; then
  echo "FAIL T3: adding atomic_float kernel under groups/ passed with warm cache" >&2
  exit 1
fi
if ! printf '%s\n' "$out_t3" | grep -Fq "NondeterministicFloatAtomicForbidden"; then
  echo "FAIL T3: expected NondeterministicFloatAtomicForbidden, got:" >&2
  printf '%s\n' "$out_t3" | tail -n 20 >&2
  exit 1
fi
rm -f "$probe_atomic"
zig build test
echo "PASS T3: warm cache caught added atomic_float kernel under groups/ and recovered on delete"

# ── T4: In-place edit invalidates attribution (and preserves cfg cache if on) ─
cfg_before_edit="$(zig build --print-configuration-path)"
target_hdr="$WORK/groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp"
cp "$target_hdr" "$TMP_REAL/loaders.orig"
tail -n +4 "$TMP_REAL/loaders.orig" > "$target_hdr"
case "$cfg_before_edit" in
  .zig-cache/c/*|*/.zig-cache/c/*)
    cfg_after_edit="$(zig build --print-configuration-path)"
    if [ "$cfg_before_edit" != "$cfg_after_edit" ]; then
      echo "FAIL T4: in-place file edit unexpectedly invalidated configure cache ($cfg_before_edit vs $cfg_after_edit)" >&2
      exit 1
    fi
    ;;
esac
set +e
out_t4="$(zig build test 2>&1)"
rc_t4=$?
set -e
if [ "$rc_t4" -eq 0 ]; then
  echo "FAIL T4: removing Apple Inc. MIT header in-place passed with warm cache" >&2
  exit 1
fi
if ! printf '%s\n' "$out_t4" | grep -Fq "MissingMlxAttributionHeader"; then
  echo "FAIL T4: expected MissingMlxAttributionHeader, got:" >&2
  printf '%s\n' "$out_t4" | tail -n 20 >&2
  exit 1
fi
cp "$TMP_REAL/loaders.orig" "$target_hdr"
zig build test
echo "PASS T4: in-place header removal turned attribution red and recovered on restore"

# ── T5: Added/deleted files under groups/ & src/ flow into build graph ───────
probe_clean="$WORK/groups/nax_int8/kernels/probe_clean_unit.qkh.hpp"
probe_src_zig="$WORK/src/probe_dispatch_watch.zig"
printf '// clean synthetic unit\n' > "$probe_clean"
printf '// clean synthetic zig\n' > "$probe_src_zig"
zig build --print-configuration > "$TMP_REAL/cfg_add.zon"
if ! grep -Fq "groups/nax_int8/kernels/probe_clean_unit.qkh.hpp" "$TMP_REAL/cfg_add.zon"; then
  echo "FAIL T5: added .qkh.hpp missing from turbonax-fusion-gen configuration" >&2
  exit 1
fi
if ! grep -Fq "src/probe_dispatch_watch.zig" "$TMP_REAL/cfg_add.zon"; then
  echo "FAIL T5: added .zig missing from served-dispatch table check configuration" >&2
  exit 1
fi
rm -f "$probe_clean" "$probe_src_zig"
zig build --print-configuration > "$TMP_REAL/cfg_del.zon"
if grep -Fq "probe_clean_unit.qkh.hpp" "$TMP_REAL/cfg_del.zon"; then
  echo "FAIL T5: deleted .qkh.hpp retained in configuration" >&2
  exit 1
fi
if grep -Fq "probe_dispatch_watch.zig" "$TMP_REAL/cfg_del.zon"; then
  echo "FAIL T5: deleted .zig retained in configuration" >&2
  exit 1
fi
echo "PASS T5: added/deleted files updated turbonax-fusion-gen and dispatch-table configuration"
echo "turbonax test-build-dir-watch: ALL CHECKS PASSED"
