#!/usr/bin/env python3
"""HINT4 v2 routed-expert CLI wrapper: delegates all logic to the single owner `hint_v2.py` (--bits 4 --scope experts).

    hint4_v2.py probe  --src <16-bit source> --hessians <dir> --out <probe.json> [--layers 5,20,35] [--experts 32]
    hint4_v2.py build  --src <16-bit source> --hessians <dir> --base <HINT4L pack> --dst <pack>
    hint4_v2.py expand --pack <HINT4L or v2 pack> --dst <int8 pack>
    hint4_v2.py check  --base <HINT4L pack> --pack <v2 pack> [--expanded <int8 pack>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing required dependency ({exc}). Install requirements first:\n"
        f"  pip install -r {Path(__file__).resolve().parent / 'requirements.txt'}"
    ) from None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hint_v2 as hv2  # noqa: E402

V2_M8_FORMAT = hv2.format_id(4)  # locked 8-bit selector (256 rows, 4.625 bpw)

# Re-export single-owner helpers so existing callers and tests share one implementation.
bank_input = hv2.bank_input
begin = hv2.begin_pack_dir
h_error = hv2.h_error
new_shard = hv2.new_shard


def recipe_form(lut: np.ndarray):
    return hv2.recipe_form(lut, bits=4, stacked=True)


def st_decode(codes: np.ndarray, ms: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return hv2.decode_packed(codes, ms, lut, bits=4, stacked=True)


def table_of(cfg: Dict[str, Any]) -> np.ndarray:
    return hv2.resolve_pack_specs(cfg, ("experts",), expect_bits=4)["experts"][1]


def _with_defaults(a: argparse.Namespace, **defaults: Any) -> argparse.Namespace:
    d = vars(a).copy()
    for k, v in defaults.items():
        d.setdefault(k, v)
    return argparse.Namespace(**d)


def probe(a: argparse.Namespace) -> int:
    return hv2.probe(_with_defaults(a, bits=4, scope="experts"))


def build(a: argparse.Namespace) -> int:
    return hv2.build(_with_defaults(a, bits=4, scope="experts", emit_as_hint8=False))


def expand(a: argparse.Namespace) -> int:
    return hv2.expand(_with_defaults(a, bits=4, scope="experts"))


def check(a: argparse.Namespace) -> int:
    return hv2.check(_with_defaults(a, bits=4, scope="experts", expanded=None))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="Probe HINT4 v2 routed experts on sample layers (GPU/MLX)")
    p.set_defaults(fn=probe)
    p.add_argument("--src", type=Path, required=True, help="16-bit source safetensors checkpoint directory")
    p.add_argument("--hessians", type=Path, required=True, help="Collected H1 Hessian directory (e.g. <h1-out>/h1)")
    p.add_argument("--out", type=Path, required=True, help="Output JSON path for probe error ratios")
    p.add_argument("--layers", default="5,20,35", help="Comma-separated layer indices to probe (default: 5,20,35)")
    p.add_argument("--experts", type=int, default=32, help="Number of routed experts per layer to sample (default: 32)")
    p.add_argument("--tables", default=None, help="Comma-separated table names to probe (plus hint4l baseline)")

    p = sub.add_parser("build", help="Quantize routed experts to locked HINT4 v2 (4.625 bpw, GPU/MLX)")
    p.set_defaults(fn=build)
    p.add_argument("--src", type=Path, required=True, help="16-bit source safetensors checkpoint directory")
    p.add_argument("--hessians", type=Path, required=True, help="Collected H1 Hessian directory (e.g. <h1-out>/h1)")
    p.add_argument("--base", type=Path, required=True, help="Base HINT8/HINT4L pack directory (untouched shards are hard-linked)")
    p.add_argument("--dst", type=Path, required=True, help="Destination directory for the new HINT4 v2 pack (must not exist)")

    p = sub.add_parser("expand", help="Losslessly decode packed HINT4 v2 / HINT4L experts to HINT8 (CPU)")
    p.set_defaults(fn=expand)
    p.add_argument("--pack", type=Path, required=True, help="Packed HINT4 v2 or HINT4L pack directory")
    p.add_argument("--dst", type=Path, required=True, help="Destination directory for the expanded HINT8 pack (must not exist)")

    p = sub.add_parser("check", help="Verify a HINT4 v2 pack against its base and optional expansion (CPU)")
    p.set_defaults(fn=check)
    p.add_argument("--base", type=Path, required=True, help="Base pack directory used to build --pack")
    p.add_argument("--pack", type=Path, required=True, help="HINT4 v2 pack directory to verify")
    p.add_argument("--expanded", type=Path, help="Optional expanded HINT8 pack directory to verify byte-for-byte")
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
