#!/usr/bin/env bash
# Verify that adding, deleting, or editing files under `groups/` or `tests/`
# invalidates every cached build/test check in TurboNAX that walks that tree
# (attribution, no-float-atomics, fusion-gen/air-check, dispatch table, test audits)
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

ZIG_OPTS=()
if [ -n "${QUANTIZE_PYTHON:-}" ]; then
  ZIG_OPTS+=("-Dquantize-python=$QUANTIZE_PYTHON")
fi

# ── T0: Warm build populates .zig-cache and unchanged rebuild hits step cache ─
zig build test "${ZIG_OPTS[@]}"
zig build test "${ZIG_OPTS[@]}" --summary all > "$TMP_REAL/t0_warm.txt" 2>&1
for step_pat in \
  "run test mlx-attribution.*cached" \
  "run test turbonax-no-float-atomics-test.*cached" \
  "turbonax-fusion-gen.*cached" \
  "quantize-cpu-tests.*cached"; do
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

# Assert that `zig build test` fails on the exact expected test step and error
# without depending on parallel step completion/stderr interleaving order.
assert_test_fail() {
  local label="$1"
  local step_name="$2"
  local expected_err="$3"
  local log_file="$TMP_REAL/${label}.txt"
  local rc=0
  set +e
  zig build test "${ZIG_OPTS[@]}" --summary all > "$log_file" 2>&1
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "FAIL ${label}: expected ${step_name} to fail with ${expected_err}, but zig build test passed" >&2
    exit 1
  fi
  if ! grep -Eq "run test ${step_name} .*fail" "$log_file"; then
    echo "FAIL ${label}: expected failing step 'run test ${step_name}', got:" >&2
    grep -E "run test |Build Summary|error:|FAIL:" "$log_file" | tail -n 30 >&2 || tail -n 30 "$log_file" >&2
    exit 1
  fi
  if grep -Fq "$expected_err" "$log_file"; then
    return 0
  fi
  # Under parallel `--listen=-` execution, Zig 0.17.1 Step.Run can process
  # `.test_results` on stdout before draining the child's stderr pipe
  # ("failed without output"). Re-run with `-j1` on the same warm cache to
  # verify the exact error deterministically without masking wrong errors.
  local log_j1="$TMP_REAL/${label}_j1.txt"
  local rc_j1=0
  set +e
  zig build test "${ZIG_OPTS[@]}" -j1 --summary all > "$log_j1" 2>&1
  rc_j1=$?
  set -e
  if [ "$rc_j1" -eq 0 ] || ! grep -Fq "$expected_err" "$log_j1"; then
    echo "FAIL ${label}: expected ${expected_err} from ${step_name}, got:" >&2
    grep -E "run test |Build Summary|error:|FAIL:" "$log_j1" | tail -n 30 >&2 || tail -n 30 "$log_j1" >&2
    exit 1
  fi
}

# ── T1: Warm cache + add unlisted MLX .qkh.hpp under groups/ turns red ───────
probe_mlx="$WORK/groups/nax_bf16/kernels/unlisted_mlx_probe.qkh.hpp"
printf '// port of qmv_fast_impl with 0x00f0 mask\n' > "$probe_mlx"
assert_test_fail "T1" "mlx-attribution" "UnclassifiedMlxReference"
rm -f "$probe_mlx"
zig build test "${ZIG_OPTS[@]}"
echo "PASS T1: warm cache caught added unlisted MLX kernel under groups/ and recovered on delete"

# ── T2: Warm cache + add atomic_float .qkh.hpp under groups/ turns red ───────
probe_atomic="$WORK/groups/nax_int8/kernels/bad_atomic_probe.qkh.hpp"
printf 'struct Bad { atomic_float acc; };\n' > "$probe_atomic"
assert_test_fail "T2" "turbonax-no-float-atomics-test" "NondeterministicFloatAtomicForbidden"
rm -f "$probe_atomic"
zig build test "${ZIG_OPTS[@]}"
echo "PASS T2: warm cache caught added atomic_float kernel under groups/ and recovered on delete"

# ── T3: In-place edit invalidates attribution (and preserves cfg cache if on) ─
cfg_before_edit="$(zig build --print-configuration-path)"
target_hdr="$WORK/groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp"
cp "$target_hdr" "$TMP_REAL/loaders.orig"
tail -n +4 "$TMP_REAL/loaders.orig" > "$target_hdr"
case "$cfg_before_edit" in
  .zig-cache/c/*|*/.zig-cache/c/*)
    cfg_after_edit="$(zig build --print-configuration-path)"
    if [ "$cfg_before_edit" != "$cfg_after_edit" ]; then
      echo "FAIL T3: in-place file edit unexpectedly invalidated configure cache ($cfg_before_edit vs $cfg_after_edit)" >&2
      exit 1
    fi
    ;;
esac
assert_test_fail "T3" "mlx-attribution" "MissingMlxAttributionHeader"
cp "$TMP_REAL/loaders.orig" "$target_hdr"
zig build test "${ZIG_OPTS[@]}"
echo "PASS T3: in-place header removal turned attribution red and recovered on restore"

# ── T4: Added/deleted files under groups/ flow into build graph ──────────────
probe_clean="$WORK/groups/nax_int8/kernels/probe_clean_unit.qkh.hpp"
probe_grp_zig="$WORK/groups/nax_int8/src/probe_dispatch_watch.zig"
printf '// clean synthetic unit\n' > "$probe_clean"
printf '// clean synthetic zig\n' > "$probe_grp_zig"
zig build --print-configuration > "$TMP_REAL/cfg_add.zon"
if ! grep -Fq "groups/nax_int8/kernels/probe_clean_unit.qkh.hpp" "$TMP_REAL/cfg_add.zon"; then
  echo "FAIL T4: added .qkh.hpp missing from turbonax-fusion-gen configuration" >&2
  exit 1
fi
if ! grep -Fq "groups/nax_int8/src/probe_dispatch_watch.zig" "$TMP_REAL/cfg_add.zon"; then
  echo "FAIL T4: added .zig missing from served-dispatch table check configuration" >&2
  exit 1
fi
rm -f "$probe_clean" "$probe_grp_zig"
zig build --print-configuration > "$TMP_REAL/cfg_del.zon"
if grep -Fq "probe_clean_unit.qkh.hpp" "$TMP_REAL/cfg_del.zon"; then
  echo "FAIL T4: deleted .qkh.hpp retained in configuration" >&2
  exit 1
fi
if grep -Fq "probe_dispatch_watch.zig" "$TMP_REAL/cfg_del.zon"; then
  echo "FAIL T4: deleted .zig retained in configuration" >&2
  exit 1
fi
echo "PASS T4: added/deleted files updated turbonax-fusion-gen and dispatch-table configuration"

# ── T5: Warm cache + add a bad test file under tests/ turns both test audits red ─
probe_test="$WORK/tests/probe_dir_watch.zig"
cat > "$probe_test" <<'EOF'
fn bad(ctx: *qs.Context, src: []const u8) !void {
    if (!ctx.dev.info.supportsNax()) return;
    _ = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, src, "k", .mlx_safe);
}
EOF
assert_test_fail "T5a" "turbonax-gate-audit-test" "tests/probe_dir_watch.zig:2"
assert_test_fail "T5b" "turbonax-gate-harness-test" "StaticCompileInTests"
rm -f "$probe_test"
zig build test "${ZIG_OPTS[@]}"
echo "PASS T5: warm cache caught a bad file under tests/ in both audits and recovered on delete"

# ── T6: Warm cache + broken Python under tools/quantize/ turns quantize-cpu-tests red ─
target_q="$WORK/tools/quantize/tests/hint36_format_test.py"
cp "$target_q" "$TMP_REAL/hint36_format_test.orig"
printf '\nraise AssertionError("dir-watch quantize probe")\n' >> "$target_q"
q_log="$TMP_REAL/t6.txt"
q_rc=0
set +e
zig build test "${ZIG_OPTS[@]}" --summary all > "$q_log" 2>&1
q_rc=$?
set -e
if [ "$q_rc" -eq 0 ] || ! grep -Fq "dir-watch quantize probe" "$q_log"; then
  echo "FAIL T6: expected quantize-cpu-tests to catch broken tools/quantize/tests/hint36_format_test.py" >&2
  tail -n 30 "$q_log" >&2
  exit 1
fi
cp "$TMP_REAL/hint36_format_test.orig" "$target_q"
zig build test "${ZIG_OPTS[@]}"
echo "PASS T6: warm cache caught broken tools/quantize/ file and recovered on restore"

# ── F: a run with -Dfilter passes only if a named test with that text passed ──
# filtered <label> <pass|fail> <expected text> <step> <filter>
filtered() {
  local log_file="$TMP_REAL/$1.txt" got=pass
  zig build "$4" "${ZIG_OPTS[@]}" "-Dfilter=$5" --summary all > "$log_file" 2>&1 || got=fail
  if [ "$got" != "$2" ] || ! grep -Fq "$3" "$log_file"; then
    echo "FAIL $1: zig build $4 -Dfilter='$5' gave $got, expected $2 with '$3'" >&2
    grep -E "Build Summary|error:|no test" "$log_file" | tail -n 30 >&2 || tail -n 30 "$log_file" >&2
    exit 1
  fi
}
filtered F1 fail "zig build test: no test has the text" test no_such_test_name
filtered F2 fail "zig build pkg-d-refusal-parity-test: no test has the text" pkg-d-refusal-parity-test no_such_test_name
# Only the nameless `test {}` blocks have this text in their name.
filtered F3 fail "zig build v2-test: no test has the text" v2-test .test_0
# One program has the test. The others say that they have none, and do not fail.
filtered F4 pass "no test to run with this text in its name" test "sign_lut matches splitmixSignBit"
printf '\ntest "filter probe" {\n    return error.SkipZigTest;\n}\n' >> "$WORK/groups/common/sign_lut.zig"
filtered F5 fail "0/1 tests passed (1 failed)" test "filter probe"
# Two runs with side effects in one step: the second has no match and must not overwrite the number of the first.
printf 'test "report probe a" {}\n' > "$WORK/report_probe_a.zig"
printf 'test "report probe b" {}\n' > "$WORK/report_probe_b.zig"
cat > "$TMP_REAL/report_probe_step.zig" <<'EOF'
    const report_probe = b.step("report-probe", "Two runs with side effects, one after the other");
    var before: ?*std.Build.Step.Run = null;
    for ([_][]const u8{ "report_probe_a", "report_probe_b" }) |name| {
        const run = b.addRunArtifact(addStrictTest(b, .{
            .name = name,
            .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("{s}.zig", .{name})), .target = b.graph.host }),
        }));
        run.has_side_effects = true;
        if (before) |first| run.step.dependOn(&first.step);
        before = run;
        report_probe.dependOn(&run.step);
    }
EOF
awk -v probe="$TMP_REAL/report_probe_step.zig" \
  '/ requireFilterMatch\(b, filter\);$/ { while ((getline line < probe) > 0) print line } { print }' \
  build.zig > "$TMP_REAL/build.zig"
cp "$TMP_REAL/build.zig" build.zig
filtered F6 pass "1/1 tests passed" report-probe "report probe a"
echo "PASS F: a filter without a named test that passes fails the step, in one program or in all"
echo "turbonax test-build-dir-watch: ALL CHECKS PASSED"
