#!/usr/bin/env python3
"""standard_recipe_test.py [case ...]: the standard HINT4L recipe (README.md, "Standard recipe") is what a bare command
line of each tool resolves to. Each case parses through the tool's real build_parser() and resolves the settings
through the tool's own owner, then compares them field by field to RECIPE below.

  collect          collect_h1.py collect with only --model, --tokens and --out resolves to the recipe's Hessian
                   settings (--forward omlx, --batch 1, every sequence); R0's recorded argv resolves to the same
                   settings, and the README's command (the bare one plus the memory guards) to R0's argv exactly
  quantize         quantize_hint4l.py with only --src, --dst and --hessians resolves, through convert_settings, to
                   the recipe's settings (hint4l_report.json of R0); R0's recorded argv resolves to the same settings
  hessians         leaving out --hessians without --no-hessians is refused by name, by convert_settings and by the
                   command line (main), before any file is read; --no-hessians gives an RTN build; --no-hessians with
                   --hessians is refused; --dry-run needs no Hessians; --no-gpu and --no-verify turn their defaults off
  ngram            quantize_ple_ngram.py convert with only --src and --out resolves to the published table's
                   settings (--gram balanced, --format hint4xl: L4G16M8-B128F on the g16-m8-v1 table, checked by
                   fmt_of against hint_spec's sha256); the recipe's assemble command parses with the table beside it

R0's argv below is copied from its records (collect.watchdog.json, build.watchdog.json; standard-recipe/r0-records),
with the box paths replaced by placeholders. No placeholder path is read: every check stops before the file system.
The only file read is the repository's own table, src/hint4l/lut_g16_m8_v1.npy (fmt_of, in the ngram case).

Run on a box with the quantizer venv (MLX 0.33, Python 3.12), never on the laptop:
    <quantizer venv>/bin/python -I tools/quantize/tests/standard_recipe_test.py
Importing collect_h1.py needs only NumPy (its MLX import is guarded and oMLX is imported inside load_omlx), so the
oMLX venv is not needed. Exit 0: every case passed; 1: a case failed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

FAILS = []

# placeholders: no file is opened
SRC = "/nonexistent/standard-recipe/src"
DST = "/nonexistent/standard-recipe/pack"
TOKENS = "/nonexistent/standard-recipe/calib-B-ctx2048-n2048.npy"
H1_OUT = "/nonexistent/standard-recipe/h1-out"
HESSIANS = H1_OUT + "/h1"
TABLE = "/nonexistent/standard-recipe/Qwen4-35B-A3B-NGRAM-HINT4XL"
ARTIFACT = "/nonexistent/standard-recipe/ngram-artifact"

# The recipe's resolved settings. quantize: R0's hint4l_report.json (passes, alphas, post_sweep, gpu, rounding,
# hint8_rounding mode, hessian_policy) and the build command; collect: the collect command and expect-h1.json.
RECIPE = {
    "collect": {
        "forward": "omlx",
        "batch": 1,
        "max_seqs": None,  # every sequence of the calibration file (2,048)
        "seq_start": 0,
        "split_layers": "",
        "no_nax": False,
        "counts_only": False,
        "full_k_layers": "",
        "max_nll": 6.0,
    },
    "quantize": {
        "trunk_format": "hint8",
        "expert_format": "hint4l-g16",
        "passes": 2,
        "alphas": (0.9, 1.0, 1.1),
        "gptq_damp": 0.01,
        "actorder": True,
        "cd_iters": 2,
        "post_sweep": "2 rounds of coordinate descent, each followed by the H-weighted outer-scale refit",
        "workers": 1,
        "mixed_hint8_layers": set(),
        "emit_as_hint8": False,
        "bf16_scales": False,
        "gpu": True,
        "verify": True,
        "lut_npy": None,
        "rounding": "gptq",
        "hint8_rounding": "gptq",
        "hessians": Path(HESSIANS),
        "no_hessians": False,
        "rounding_record": "gptq",
        "sketch_path": None,
        "sketch_use": None,
        "sketch_truncated_ok": False,
        "yaqa_row_block": 64,
        "yaqa_damp_out": None,
        "yaqa_paper": None,
        "shared_bank_hessian": False,
        "min_expert_tokens": None,  # K, the projection's input width
        "expert_h_shrink": False,
        "rtn_without_hessian": "mtp",
    },
    "ngram_convert": {
        "gram": "balanced",
        "format": "L4G16M8-B128F",
        "lut": "HINT4_LUT_G16_M8",
        "row_bytes": 76,
    },
}

BARE_COLLECT = ["collect", "--model", SRC, "--tokens", TOKENS, "--out", H1_OUT]
README_COLLECT = BARE_COLLECT + ["--cache-limit-gib", "16", "--mem-limit-gib", "240"]
R0_COLLECT = ["collect", "--model", SRC, "--tokens", TOKENS, "--out", H1_OUT, "--batch", "1", "--forward", "omlx",
              "--cache-limit-gib", "16", "--mem-limit-gib", "240"]

BARE_QUANTIZE = ["--src", SRC, "--dst", DST, "--hessians", HESSIANS]
R0_QUANTIZE = ["--src", SRC, "--dst", DST, "--trunk-format", "hint8", "--expert-format", "hint4l-g16", "--gpu",
               "--rtn-without-hessian", "mtp", "--verify", "--hessians", HESSIANS, "--pack-name", "HINT4L-QA-R0"]

BARE_NGRAM_CONVERT = ["convert", "--src", SRC, "--out", ARTIFACT]
RECIPE_NGRAM_ASSEMBLE = ["assemble", "--pack", DST, "--table", TABLE, "--dst", DST + "-TL4XL"]


def case(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def diff(got, want):
    """The fields where got differs from want, and the fields got has that want does not name."""
    bad = [f"{k}: got {got.get(k, '<missing>')!r}, want {v!r}" for k, v in want.items() if got.get(k, object()) != v]
    bad += [f"{k}: {got[k]!r} is not in the recipe" for k in got if k not in want]
    return bad


def refusal(fn, *names):
    """(refused with a ValueError that names every one of names, its message) for fn()."""
    try:
        fn()
    except ValueError as e:
        return all(n in str(e) for n in names), f"ValueError: {str(e)[:200]}"
    except BaseException as e:  # noqa: BLE001 (any other error is not the refusal)
        return False, f"{type(e).__name__}: {str(e)[:200]}"
    return False, "no error"


def collect():
    import collect_h1 as ch

    fields = list(RECIPE["collect"])

    def parsed(argv):
        return vars(ch.build_parser().parse_args(argv))

    bare, readme, r0 = parsed(BARE_COLLECT), parsed(README_COLLECT), parsed(R0_COLLECT)
    bad = diff({k: bare[k] for k in fields}, RECIPE["collect"])
    bad_r0 = diff({k: r0[k] for k in fields}, RECIPE["collect"])
    same = readme == r0
    case("collect", not bad and not bad_r0 and same,
         f"bare: {bad or 'the recipe'}; R0's argv: {bad_r0 or 'the recipe'}; the README command equals R0's argv {same}"
         + ("" if same else f" ({readme} vs {r0})"))


def quantize():
    import quantize_hint4l as qh

    def settings(argv):
        return qh.convert_settings(qh.build_parser().parse_args(argv))

    bare, r0 = settings(BARE_QUANTIZE), settings(R0_QUANTIZE)
    bad = diff(bare, RECIPE["quantize"])
    same = bare == r0
    post = qh.post_sweep_record(bare.get("cd_iters"))
    case("quantize", not bad and same and post == RECIPE["quantize"]["post_sweep"],
         f"bare: {bad or 'the recipe, field by field'}; R0's argv resolves to the same settings {same}"
         + ("" if same else f" (R0: {diff(r0, bare)})") + f"; marker post_sweep {post!r}")


def hessians():
    import quantize_hint4l as qh

    ap = qh.build_parser()
    no_h = ["--src", SRC, "--dst", DST]
    r1, m1 = refusal(lambda: qh.convert_settings(ap.parse_args(no_h)), "--hessians", "--no-hessians")
    r2, m2 = refusal(lambda: qh.main(no_h), "--hessians", "--no-hessians")
    rtn = qh.convert_settings(ap.parse_args(no_h + ["--no-hessians"]))
    rtn_ok = rtn["no_hessians"] and rtn["hessians"] is None and rtn["rounding_record"] == "rtn"
    r3, m3 = refusal(lambda: qh.convert_settings(ap.parse_args(BARE_QUANTIZE + ["--no-hessians"])), "--no-hessians")
    dry = qh.convert_settings(ap.parse_args(["--src", SRC, "--dry-run"]))
    dry_ok = dry["hessians"] is None and not dry["no_hessians"]
    off = qh.convert_settings(ap.parse_args(BARE_QUANTIZE + ["--no-gpu", "--no-verify"]))
    off_ok = off["gpu"] is False and off["verify"] is False
    case("hessians", r1 and r2 and rtn_ok and r3 and dry_ok and off_ok,
         f"no --hessians refused by convert_settings {r1} ({m1}); by main {r2} ({m2}); --no-hessians is an RTN build "
         f"{rtn_ok}; --no-hessians with --hessians refused {r3} ({m3}); --dry-run needs none {dry_ok}; --no-gpu and "
         f"--no-verify turn them off {off_ok}")


def ngram():
    import hint_spec
    import quantize_ple_ngram as qn

    ap = qn.build_parser()
    conv = ap.parse_args(BARE_NGRAM_CONVERT)
    fmt = qn.fmt_of(conv.format)
    got = {"gram": conv.gram, "format": fmt.name, "lut": fmt.lut_name, "row_bytes": fmt.row_bytes}
    bad = diff(got, RECIPE["ngram_convert"])
    lut_ok = fmt.lut_sha256 == hint_spec.LUT_TABLE_SHA256
    asm = ap.parse_args(RECIPE_NGRAM_ASSEMBLE)
    asm_ok = (asm.cmd == "assemble" and asm.table == Path(TABLE) and asm.artifact is None
              and asm.pack == Path(DST) and asm.dst == Path(DST + "-TL4XL"))
    case("ngram", not bad and lut_ok and asm_ok,
         f"bare convert: {bad or 'the published table settings'}; table sha256 is {hint_spec.LUT_ID}'s {lut_ok}; "
         f"assemble --table parses (no --artifact) {asm_ok}")


CASES = {"collect": collect, "quantize": quantize, "hessians": hessians, "ngram": ngram}


def main(a):
    for name in a or list(CASES):
        try:
            CASES[name]()
        except BaseException as e:  # noqa: BLE001 (a case that cannot run is a failed case; SystemExit included)
            case(name, False, f"{type(e).__name__}: {str(e)[:200]}")
    print(f"standard_recipe_test: {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
