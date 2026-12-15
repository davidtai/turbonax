#!/usr/bin/env python3
"""standard_recipe_test.py [case ...]: the standard HINT4L recipe (README.md, "Standard recipe") is what a bare command
line of each tool resolves to. Each case parses through the tool's real build_parser() and resolves the settings
through the tool's own owner, then compares them field by field to RECIPE below.

  collect          collect_h1.py collect with only --model, --tokens and --out resolves to the recipe's Hessian
                   settings (--forward omlx, --batch 1, every sequence); R0's recorded argv resolves to the same
                   settings, and the README's command (the bare one plus the memory guards) to R0's argv exactly
  quantize         quantize_hint4l.py with only --src, --dst and --hessians resolves, through convert_settings, to
                   the recipe's settings (hint4l_report.json of R0); R0's recorded argv resolves to the same settings
                   (it also names its pack); a Namespace with only src, dst and hessians resolves exactly as the bare
                   command line (every other field from build_parser()'s defaults, the one owner)
  hessians         leaving out --hessians without --no-hessians is refused by name, by convert_settings and by the
                   command line (main), before any file is read; --no-hessians gives an RTN build; --no-hessians with
                   --hessians is refused; --dry-run needs no Hessians; --no-gpu and --no-verify turn their defaults off
  workers          --workers above 1 with --gpu (the default) is refused by name, by convert_settings and by main,
                   before any file is read (it used to be forced to 1 with a printed line); --no-gpu keeps the workers
  build            the real convert, end to end, through main with the bare recipe command line (--src --dst
                   --hessians) on the oracle's synthetic checkpoint plus an MTP head, with a collector-form H1 dir
                   (recipe_inputs): the pack's hint4l_quant marker, its report's hessian_policy and every quantized
                   tensor's record equal R0's recipe fields (R0_MARKER, R0_HESSIAN_POLICY, R0_TENSOR_CLASSES; no path,
                   sha256 or count). Needs MLX Metal (the recipe's --gpu): on a box without it the case fails and says so
  rtn-record       a --no-hessians build (CPU) on the oracle checkpoint records no rtn_without_hessian_rule in its
                   hessian_policy (the rule applies to --hessians builds only; the build case checks it is "mtp" there)
  ngram            quantize_ple_ngram.py convert with only --src and --out resolves to the published table's
                   settings (--gram balanced, --format hint4xl: L4G16M8-B128F on the g16-m8-v1 table, checked by
                   fmt_of against hint_spec's sha256); the recipe's assemble command parses with the table beside it
                   and the published manifest's --expect-sha256
  ngram-sha        assemble --table on a tiny pack and table (ngram_table): a wrong --expect-sha256 is refused and
                   writes nothing; --expect-sha256 with --artifact (no manifest) is refused and writes nothing; the
                   right sha256 assembles and records it in config.json's ple_ngram_table

R0's argv below is copied from its records (collect.watchdog.json, build.watchdog.json; standard-recipe/r0-records),
with the box paths replaced by placeholders. No placeholder path is read: the collect, quantize, hessians, workers and
ngram checks stop before the file system. The ngram case reads the repository's own table, src/hint4l/lut_g16_m8_v1.npy
(fmt_of); the build, rtn-record and ngram-sha cases write and read only their own temporary directories.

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
        "src": Path(SRC),
        "dst": Path(DST),
        "dry_run": False,
        "pack_name": None,  # R0's argv names its pack (HINT4L-QA-R0): a label, not a setting
        "trunk_format": "hint8",
        "expert_format": "hint4l-g16",
        "include_vision": False,
        "include": None,
        "exclude": None,
        "chunk_rows": 1024,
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

# R0's pack records, the recipe's fields only (no path, sha256, commit, pack name or count that depends on the
# checkpoint), copied from standard-recipe/r0-records: config.json's hint4l_quant and hint4l_report.json.
R0_MARKER = {
    "trunk_format": "hint8",
    "expert_format": "hint4l-g16",
    "trunk_layout": "I8-H256-B256F",
    "expert_layout": "L4G16-H256-B256F",
    "emit_as_hint8": False,
    "hadamard": 256,
    "block_size": 256,
    "passes": 2,
    "alphas": [0.9, 1.0, 1.1],
    "post_sweep": "2 rounds of coordinate descent, each followed by the H-weighted outer-scale refit",
    "bf16_scales": False,
    "gpu": True,
    "hint8_scale": "s = max(a / 127, f32(1e-20)), correctly rounded f32 division (standard 2.2 rule 4)",
    "rounding": "gptq",
}
# hint8_rounding: GPTQ on every HINT8 tensor with a Hessian, the MTP head's at RTN
R0_HINT8_ROUNDING = {"rounding": "gptq+rtn", "mode": "gptq"}
# hint4l_report.json's top level carries the marker's fields but the layouts, emit_as_hint8, hadamard and block_size
R0_REPORT = {k: v for k, v in R0_MARKER.items()
             if k not in ("trunk_layout", "expert_layout", "emit_as_hint8", "hadamard", "block_size")}
R0_HESSIAN_POLICY = {
    "default": "per-expert",
    "shared_bank_hessian": False,
    "min_expert_tokens": "K (the projection's input width)",
    "expert_h_shrink": False,
    "rtn_without_hessian_rule": "mtp",
}
R0_BANK_SOURCES = {"none", "per-expert"}  # hessian_policy.banks' keys: the MTP head's banks have no Hessian
MTP_RTN = "no Hessian (--rtn-without-hessian mtp)"
# R0's tensor records by class (kind, an MTP head tensor): the fields the recipe sets. An expert bank's record also
# has experts = E and min_expert_tokens = K (checked as rules below); its token statistics depend on the checkpoint.
R0_TENSOR_CLASSES = {
    ("trunk_2d", False): {"format": "hint8", "gptq": True, "rounding": "gptq", "hessian": {"source": "tensor"}},
    ("expert_3d", False): {"format": "hint4l-g16", "gptq": True, "rounding": "gptq",
                           "hessian.source": "per-expert", "hessian.shrink": False,
                           "hessian.fallback_to": "the bank H, damped as every H (--gptq-damp)"},
    ("trunk_2d", True): {"format": "hint8", "gptq": False, "rounding": "rtn",
                         "hessian": {"source": "none", "rtn": MTP_RTN}},
    ("expert_3d", True): {"format": "hint4l-g16", "gptq": False, "rounding": "rtn",
                          "hessian": {"source": "none", "rtn": MTP_RTN}},
    # not in R0 (Qwen4 has no 2-D experts): the oracle checkpoint's w1 takes the recipe's expert format, GPTQ on its H
    ("expert_2d", False): {"format": "hint4l-g16", "gptq": True, "rounding": "gptq", "hessian": {"source": "tensor"}},
}

BARE_COLLECT = ["collect", "--model", SRC, "--tokens", TOKENS, "--out", H1_OUT]
README_COLLECT = BARE_COLLECT + ["--cache-limit-gib", "16", "--mem-limit-gib", "240"]
R0_COLLECT = ["collect", "--model", SRC, "--tokens", TOKENS, "--out", H1_OUT, "--batch", "1", "--forward", "omlx",
              "--cache-limit-gib", "16", "--mem-limit-gib", "240"]

BARE_QUANTIZE = ["--src", SRC, "--dst", DST, "--hessians", HESSIANS]
R0_QUANTIZE = ["--src", SRC, "--dst", DST, "--trunk-format", "hint8", "--expert-format", "hint4l-g16", "--gpu",
               "--rtn-without-hessian", "mtp", "--verify", "--hessians", HESSIANS, "--pack-name", "HINT4L-QA-R0"]

BARE_NGRAM_CONVERT = ["convert", "--src", SRC, "--out", ARTIFACT]
TABLE_SHA256 = "9b7ea42dedaa7b30a76674a8b96e6af682c6f7402ec679da470f0727c775e7df"  # the published ple_ngram_table.json
RECIPE_NGRAM_ASSEMBLE = ["assemble", "--pack", DST, "--table", TABLE, "--dst", DST + "-TL4XL",
                         "--expect-sha256", TABLE_SHA256]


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
    import argparse

    import quantize_hint4l as qh

    def settings(argv):
        return qh.convert_settings(qh.build_parser().parse_args(argv))

    bare, r0 = settings(BARE_QUANTIZE), settings(R0_QUANTIZE)
    bad = diff(bare, RECIPE["quantize"])
    r0_name = r0.get("pack_name") == "HINT4L-QA-R0"
    same = {**r0, "pack_name": None} == bare  # R0's argv also names its pack; every setting is the same
    post = qh.post_sweep_record(bare.get("cd_iters"))
    # a Namespace with only the three recipe inputs takes every other field from build_parser()'s defaults
    ns = qh.convert_settings(argparse.Namespace(src=Path(SRC), dst=Path(DST), hessians=Path(HESSIANS)))
    ns_same = ns == bare
    case("quantize", not bad and same and r0_name and post == RECIPE["quantize"]["post_sweep"] and ns_same,
         f"bare: {bad or 'the recipe, field by field'}; R0's argv resolves to the same settings {same}"
         + ("" if same else f" (R0: {diff(r0, bare)})") + f", with its pack name {r0_name}; marker post_sweep {post!r}; "
         f"a Namespace(src, dst, hessians) resolves as the bare command line {ns_same}"
         + ("" if ns_same else f" ({diff(ns, bare)})"))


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


RECIPE_QUANTIZED = (  # the tensors the recipe quantizes in recipe_inputs' checkpoint
    "model.layers.0.self_attn.q_proj.weight",
    "lm_head.weight",
    "model.layers.0.mlp.experts.gate_up_proj",
    "model.layers.0.block_sparse_moe.experts.0.w1.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.mlp.experts.gate_up_proj",
)
RECIPE_KEPT = ("model.layers.0.mlp.bad_k_proj.weight", "model.layers.0.input_layernorm.weight")  # stored as they are
FALLBACK_EXPERTS = [1]  # recipe_inputs plants 100 routed tokens for expert 1 of the bank, below K = 512


def recipe_inputs(root):
    """The recipe build's inputs under root: the oracle's checkpoint (quantize_hint4l.oracle_checkpoint) plus an MTP
    head shard, and a collector-form H1 run dir, root/h1-out: h1/ holds each trunk linear's and each expert's Hessian
    (block-diagonal, [K/256, 256, 256]), the bank's per-expert Hessians with its token counts and bank Hessian, and
    meta.json is the collector's record (collect_h1.py collect's fields: forward, model config and tokens sha256,
    sequences, every H1 file's sha256). The MTP head has no H1, as in the collector's forward. Returns (src, h1)."""
    import json

    import numpy as np

    import collect_h1 as ch
    import quantize_hint4l as qh

    rng = np.random.default_rng(2026)
    src = root / "src"
    src.mkdir()
    qh.oracle_checkpoint(src, rng)
    mtp = {"mtp.layers.0.self_attn.q_proj.weight": rng.normal(0.0, 0.25, (64, 512)).astype(np.float32),
           "mtp.layers.0.mlp.experts.gate_up_proj": rng.normal(0.0, 0.25, (4, 32, 512)).astype(np.float32)}
    mtp_shard = "model-mtp.safetensors"
    qh.write_safetensors(src / mtp_shard, [(n, "BF16", list(w.shape), qh._f32_to_bf16_bytes(w)) for n, w in mtp.items()])
    idx = json.loads((src / "model.safetensors.index.json").read_text())
    idx["weight_map"].update({n: mtp_shard for n in mtp})
    (src / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))

    def blocks(n_blk):  # positive definite 256 x 256 blocks, x^T x over 1,024 samples
        return np.stack([(lambda x: x.T @ x / 1024)(rng.standard_normal((1024, 256))) for _ in range(n_blk)]).astype(np.float32)

    run = root / "h1-out"
    h1 = run / "h1"
    h1.mkdir(parents=True)
    np.save(h1 / "layers.0.self_attn.q_proj.npy", blocks(2))
    np.save(h1 / "lm_head.npy", blocks(2))
    np.save(h1 / "layers.0.block_sparse_moe.experts.0.w1.npy", blocks(2))
    bank = "layers.0.mlp.experts.gate_up_proj"
    np.save(h1 / f"{bank}.npy", np.stack([blocks(2) for _ in range(4)]))
    np.save(h1 / f"{bank}.bank.npy", blocks(2))
    np.save(h1 / f"{bank}.tokens.npy", np.array([1000, 100, 1000, 1000], dtype=np.int64))
    tokens = root / "calib.npy"
    np.save(tokens, np.zeros((2, 8), dtype=np.int32))
    meta = {"forward": "omlx-0.8.5", "forward_record": {"forward": "omlx-0.8.5"},
            "model_config_sha256": ch.file_sha256(src / "config.json"), "calib": None, "tokens_file": str(tokens),
            "tokens_sha256": ch.file_sha256(tokens), "sequences": 2, "ctx": 8, "batch": 1, "seq_start": 0,
            "max_seqs": None, "sequence_range": [0, 2], "tool_commit": "standard_recipe_test",
            "files": ch.h1_files_record(run)}
    (run / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return src, h1


def record_fields(rec, want):
    """rec's values for want's fields; a dotted field ("hessian.source") reads one level down."""
    out = {}
    for f in want:
        head, _, sub = f.partition(".")
        out[f] = (rec.get(head) or {}).get(sub) if sub else rec.get(head)
    return out


def build():
    import json
    import tempfile

    import quantize_hint4l as qh

    if not qh.is_gpu_available():
        case("build", False, "MLX Metal is not available on this box: the recipe rounds on the GPU (--gpu, on by "
             "default), so its build cannot run here. Run this case on a box with MLX on Apple silicon")
        return
    with tempfile.TemporaryDirectory(prefix="standard_recipe_build_") as td:
        root = Path(td)
        src, h1 = recipe_inputs(root)
        dst = root / "pack"
        rc = qh.main(["--src", str(src), "--dst", str(dst), "--hessians", str(h1)])  # the bare recipe command line
        marker = json.loads((dst / "config.json").read_text())["hint4l_quant"]
        report = json.loads((dst / "hint4l_report.json").read_text())
        wm = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    bad = [] if rc == 0 else [f"main returned {rc}"]
    bad += [f"marker {e}" for e in diff(record_fields(marker, R0_MARKER), R0_MARKER)]
    bad += [f"report {e}" for e in diff(record_fields(report, R0_REPORT), R0_REPORT)]
    for where, rec in (("marker", marker), ("report", report)):
        hr = rec.get("hint8_rounding") or {}
        bad += [f"{where} hint8_rounding {e}" for e in diff(record_fields(hr, R0_HINT8_ROUNDING), R0_HINT8_ROUNDING)]
    hp = report.get("hessian_policy") or {}
    bad += [f"hessian_policy {e}" for e in diff(record_fields(hp, R0_HESSIAN_POLICY), R0_HESSIAN_POLICY)]
    if set(hp.get("banks") or {}) != R0_BANK_SOURCES:
        bad.append(f"hessian_policy banks {hp.get('banks')}, want the sources {sorted(R0_BANK_SOURCES)}")
    mtp_names = {n for n in RECIPE_QUANTIZED if qh.is_mtp_tensor(n)}
    if set(hp.get("rtn_without_hessian") or []) != mtp_names:
        bad.append(f"hessian_policy rtn_without_hessian {hp.get('rtn_without_hessian')}, want the MTP head {sorted(mtp_names)}")
    hs = hp.get("hessian_source") or {}
    if hs.get("forward") != "omlx-0.8.5" or hs.get("files_hashed") is not True:
        bad.append(f"hessian_source {hs}: not the collector's record")
    tensors = {t.get("name"): t for t in report.get("tensors") or []}
    if set(tensors) != set(RECIPE_QUANTIZED):
        bad.append(f"quantized {sorted(tensors)}, want {sorted(RECIPE_QUANTIZED)}")
    for name, t in tensors.items():
        cls = (t.get("kind"), qh.is_mtp_tensor(name))
        want = R0_TENSOR_CLASSES.get(cls)
        if want is None:
            bad.append(f"{name}: class {cls} has no record in R0")
            continue
        bad += [f"{name} {e}" for e in diff(record_fields(t, want), want)]
        if cls == ("expert_3d", False):  # the recipe's rules: E experts, threshold K, the planted fallback
            rules = {"hessian.experts": t["shape"][0], "hessian.min_expert_tokens": t["shape"][-1],
                     "hessian.fallback_experts": FALLBACK_EXPERTS}
            bad += [f"{name} {e}" for e in diff(record_fields(t, rules), rules)]
    for name in RECIPE_KEPT:
        if name not in wm or name in tensors:
            bad.append(f"{name}: not stored as it is")
    case("build", not bad,
         f"the bare recipe command line on the oracle checkpoint + an MTP head + a collector-form H1: "
         f"{bad or 'marker, report, hessian_policy and every tensor record are the recipe fields of R0'}")


def rtn_record():
    import json
    import tempfile

    import numpy as np

    import quantize_hint4l as qh

    with tempfile.TemporaryDirectory(prefix="standard_recipe_rtn_") as td:
        root = Path(td)
        src = root / "src"
        src.mkdir()
        qh.oracle_checkpoint(src, np.random.default_rng(2026))
        dst = root / "pack"
        rc = qh.main(["--src", str(src), "--dst", str(dst), "--no-hessians", "--no-gpu"])  # CPU: runs on any box
        hp = json.loads((dst / "hint4l_report.json").read_text())["hessian_policy"]
    ok = rc == 0 and "rtn_without_hessian_rule" not in hp and hp.get("rtn_without_hessian") == [] and hp.get("hessians") is None
    case("rtn-record", ok,
         f"a --no-hessians build's hessian_policy has no rtn_without_hessian_rule {'rtn_without_hessian_rule' not in hp} "
         f"(the build case checks that a --hessians build records 'mtp'); policy {hp}")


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
              and asm.pack == Path(DST) and asm.dst == Path(DST + "-TL4XL") and asm.expect_sha256 == TABLE_SHA256)
    case("ngram", not bad and lut_ok and asm_ok,
         f"bare convert: {bad or 'the published table settings'}; table sha256 is {hint_spec.LUT_ID}'s {lut_ok}; "
         f"assemble --table parses (no --artifact) with the published manifest's --expect-sha256 {asm_ok}")


def ngram_table(root):
    """A tiny pack and n-gram table under root, in the forms assemble reads: the pack has one trunk tensor and one PLE
    n-gram shard (in its own file), the table that shard as HINT4XL rows with its index and ple_ngram_table.json.
    Returns (pack, table, the manifest's sha256, the n-gram tensor's name)."""
    import hashlib
    import json

    import quantize_ple_ngram as qn

    pack, table = root / "pack", root / "Qwen4-NGRAM-TEST"
    pack.mkdir()
    table.mkdir()
    ng = "model.language_model.layers.2" + qn.SHARD_MARK + "0"
    trunk = "model.language_model.layers.0.self_attn.q_proj.weight"
    qn.write_safetensors(pack / "model-00001-of-00002.safetensors", [(trunk, "BF16", [2, 4], bytes(16))])
    qn.write_safetensors(pack / "model-00002-of-00002.safetensors", [(ng, "BF16", [3, 128], bytes(3 * 128 * 2))])
    (pack / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {trunk: "model-00001-of-00002.safetensors", ng: "model-00002-of-00002.safetensors"}}))
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    tfile = "model-ple-ngram-hint4xl-00001-of-00001.safetensors"
    qn.write_safetensors(table / tfile, [(ng, "U8", [3, 76], bytes(3 * 76))])
    (table / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {ng: tfile}}))
    manifest = {"repo": "test/ngram", "format": {"format": "L4G16M8-B128F", "row_bytes": 76}, "rows": 3, "shards": 1,
                "files_sha256": {tfile: "0" * 64}, "total_size": 3 * 76}
    raw = json.dumps(manifest, indent=1).encode()
    (table / qn.TABLE_MANIFEST).write_bytes(raw)
    return pack, table, hashlib.sha256(raw).hexdigest(), ng


def ngram_sha():
    import json
    import tempfile

    import quantize_ple_ngram as qn

    def stop(argv):
        try:
            qn.main(argv)
        except SystemExit as e:
            return "--expect-sha256" in str(e), str(e)[:200]
        return False, "no error"

    with tempfile.TemporaryDirectory(prefix="standard_recipe_ngram_") as td:
        root = Path(td)
        pack, table, sha, ng = ngram_table(root)
        wrong, right, art = root / "pack-wrong", root / "pack-right", root / "pack-artifact"
        base = ["assemble", "--pack", str(pack), "--table", str(table)]
        r1, m1 = stop(base + ["--dst", str(wrong), "--expect-sha256", "0" * 64])
        nothing = not wrong.exists()
        r2, m2 = stop(["assemble", "--pack", str(pack), "--artifact", str(table), "--dst", str(art),
                       "--expect-sha256", sha])
        nothing2 = not art.exists()
        rc = qn.main(base + ["--dst", str(right), "--expect-sha256", sha])
        ext = json.loads((right / "config.json").read_text()).get("ple_ngram_table") or {}
        wm = json.loads((right / "model.safetensors.index.json").read_text())["weight_map"]
        ok_right = rc == 0 and ext.get("sha256") == sha and ext.get("dir") == table.name and ng not in wm
    case("ngram-sha", r1 and nothing and r2 and nothing2 and ok_right,
         f"a wrong --expect-sha256 refused {r1} ({m1}), nothing written {nothing}; with --artifact refused {r2}, "
         f"nothing written {nothing2}; the right sha256 assembles and records it {ok_right}")


def workers():
    import quantize_hint4l as qh

    ap = qh.build_parser()
    r1, m1 = refusal(lambda: qh.convert_settings(ap.parse_args(BARE_QUANTIZE + ["--workers", "4"])), "--workers", "--gpu")
    r2, m2 = refusal(lambda: qh.main(BARE_QUANTIZE + ["--workers", "4"]), "--workers", "--gpu")
    cpu = qh.convert_settings(ap.parse_args(BARE_QUANTIZE + ["--no-gpu", "--workers", "4"]))
    cpu_ok = cpu["workers"] == 4 and cpu["gpu"] is False
    case("workers", r1 and r2 and cpu_ok,
         f"--workers 4 with the default --gpu refused by convert_settings {r1} ({m1}); by main {r2} ({m2}); "
         f"--no-gpu --workers 4 keeps 4 CPU workers {cpu_ok}")


CASES = {"collect": collect, "quantize": quantize, "hessians": hessians, "workers": workers, "build": build,
         "rtn-record": rtn_record, "ngram": ngram, "ngram-sha": ngram_sha}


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
