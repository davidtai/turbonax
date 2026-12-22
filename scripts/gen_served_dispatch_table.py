#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-owner served-dispatch table generator for TurboNAX v2 verification.

Reads ONLY the recorded served dispatch detail TSV
(`tests/data/qwen4-served-dispatches-detail.tsv`) and its matching pipeline metadata
summary (`tests/data/qwen4-served-dispatches.tsv`, cross-checked 100% for exact count
and math_mode agreement) and emits ONE generated Zig table
(`tests/generated_served_dispatch_table.zig`) with one entry per recorded pipeline row:
  - exact pipeline name, base name, template key/values, recorded math_mode
  - exact recorded grid/tg shapes, recorded `N` and `K` extracted directly from the
    recorded inline shape words `c2:8=[N,K]` (cross-checked against `(gx/tx)*BN` and
    bound buffer length `b1 >= N*K`), and exact per-(N, K) p01/short call counts
    with ZERO hand-written N->K maps and ZERO unaccounted shape remainder
  - verbatim v1 source path + exact compile `#define` string verified independently
    against `src/w8a8/hint8_gemv.zig`
  - mapped v2 graph id (`?[]const u8`: non-null only for rows covered in this PR;
    `null` for every uncovered row, counted as uncovered in per-row coverage)

Zero hand-kept row lists, zero hand-kept N->K maps, zero compile-time row counts.
Supports:
  --check      Verify `tests/generated_served_dispatch_table.zig` is byte-identical to
               the freshly generated output and defines match `src/w8a8/hint8_gemv.zig`.
  --self-test  Non-circular negative verification:
                 1a. flip fast3 PAIR=1->0 (both field and define string)
                 1b. inject GEMV_SMEM_X=1 onto nsg4 (both field and define string)
                 2.  drop a line from the raw detail TSV BEFORE parsing
               and assert every mutant is caught fail-closed.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys
from dataclasses import dataclass

NSG_BASE_RE = re.compile(r"^tnx_hint8_gemv_(m3_)?(blk|row)_nsg(2|4)$")
FAST_BASE_RE = re.compile(r"^tnx_hint8_gemv_(blk|row)_fast(1|2|3|5)$")
C2_SHAPE_RE = re.compile(r"c2:8=\[(\d+),(\d+)\]")
B1_LEN_RE = re.compile(r"\bb1=(\d+)\b")


@dataclass(frozen=True)
class RecordedShape:
    kind: str  # "th" or "tg"
    gx: int
    gy: int
    gz: int
    tx: int
    ty: int
    tz: int
    p01_cnt: int
    short_cnt: int
    count: int
    n_dim: int
    k_dim: int


@dataclass(frozen=True)
class GemvSpec:
    bm: int
    b_blk: int
    xt: str
    ty: str
    hint8_step: int
    is_row_mode: int
    gemv_nsg: int
    gemv_rpt: int
    gemv_pair: int
    gemv_smem_x: int
    bn: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class DispatchRow:
    record_line: int
    pipeline: str
    p01_cnt: int
    short_cnt: int
    base_name: str
    templates: str
    math_mode: str  # "mlx_safe", "fast", or "precise"
    family: str
    gemv: GemvSpec | None
    shapes: tuple[RecordedShape, ...]
    shape_count_remainder: int
    v2_graph: str | None


@dataclass(frozen=True)
class V1ZigRules:
    nsg_fmt: str
    fast_fmt: str
    fast_nsg_by_mode: dict[int, int]
    fast_rpt_by_mode: dict[int, int]
    fast_pair_by_mode: dict[int, int]
    fast_smem_x_by_mode: dict[int, int]


def parse_v1_zig_rules(v1_zig_path: pathlib.Path) -> V1ZigRules:
    """Parse `gemvKernel` and `gemvFastKernel` rules directly from `src/w8a8/hint8_gemv.zig`
    (independent of `GemvSpec`, so define checks are non-circular).
    """
    zig_src = v1_zig_path.read_text(encoding="utf-8")

    m_nsg_fn = re.search(r"fn gemvKernel\b.*?\n\}", zig_src, re.S)
    if not m_nsg_fn:
        raise ValueError(f"Could not locate `fn gemvKernel` in {v1_zig_path}")
    nsg_body = m_nsg_fn.group(0)
    m_nsg_fmt = re.search(r'"(#define HINT8_STEP \{d\}[^"]+)"', nsg_body)
    if not m_nsg_fmt:
        raise ValueError(f"Could not extract nsg define format string from {v1_zig_path}")
    nsg_fmt = m_nsg_fmt.group(1).replace("\\n", "\n")

    m_fast_fn = re.search(r"fn gemvFastKernel\b.*?\n\}", zig_src, re.S)
    if not m_fast_fn:
        raise ValueError(f"Could not locate `fn gemvFastKernel` in {v1_zig_path}")
    fast_body = m_fast_fn.group(0)
    m_fast_fmt = re.search(r'"(#define HINT8_STEP 2[^"]+)"', fast_body)
    if not m_fast_fmt:
        raise ValueError(f"Could not extract fast define format string from {v1_zig_path}")
    fast_fmt = m_fast_fmt.group(1).replace("\\n", "\n")

    m_nsg_sw = re.search(
        r"const nsg_v\s*:\s*c_int\s*=\s*switch\s*\(fast_mode\)\s*\{([^}]+)\}",
        fast_body,
        re.S,
    )
    m_rpt_sw = re.search(
        r"const rpt_v\s*:\s*c_int\s*=\s*switch\s*\(fast_mode\)\s*\{([^}]+)\}",
        fast_body,
        re.S,
    )
    m_pair_if = re.search(
        r"const pair_v\s*:\s*c_int\s*=\s*if\s*\(fast_mode\s*==\s*(\d+)\)\s*(\d+)\s*else\s*(\d+)\s*;",
        fast_body,
    )
    m_smem_if = re.search(
        r"const smem_x_v\s*:\s*c_int\s*=\s*if\s*\(fast_mode\s*==\s*(\d+)\)\s*(\d+)\s*else\s*(\d+)\s*;",
        fast_body,
    )
    if not (m_nsg_sw and m_rpt_sw and m_pair_if and m_smem_if):
        raise ValueError(f"Could not parse fast_mode define tables from {v1_zig_path}")

    def eval_switch(body: str, modes: tuple[int, ...]) -> dict[int, int]:
        default_val: int | None = None
        explicit: dict[int, int] = {}
        for line in body.splitlines():
            line = line.strip().rstrip(",")
            if not line or "=>" not in line:
                continue
            lhs, rhs = [x.strip() for x in line.split("=>", 1)]
            val = int(rhs)
            if lhs == "else":
                default_val = val
            else:
                for tok in lhs.split(","):
                    explicit[int(tok.strip())] = val
        if default_val is None:
            raise ValueError(f"Missing else branch in switch: {body}")
        return {m: explicit.get(m, default_val) for m in modes}

    modes = (1, 2, 3, 5)
    fast_nsg = eval_switch(m_nsg_sw.group(1), modes)
    fast_rpt = eval_switch(m_rpt_sw.group(1), modes)
    pair_m, pair_t, pair_f = int(m_pair_if.group(1)), int(m_pair_if.group(2)), int(m_pair_if.group(3))
    smem_m, smem_t, smem_f = int(m_smem_if.group(1)), int(m_smem_if.group(2)), int(m_smem_if.group(3))
    fast_pair = {m: (pair_t if m == pair_m else pair_f) for m in modes}
    fast_smem_x = {m: (smem_t if m == smem_m else smem_f) for m in modes}

    return V1ZigRules(
        nsg_fmt=nsg_fmt,
        fast_fmt=fast_fmt,
        fast_nsg_by_mode=fast_nsg,
        fast_rpt_by_mode=fast_rpt,
        fast_pair_by_mode=fast_pair,
        fast_smem_x_by_mode=fast_smem_x,
    )


def parse_templates(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw:
        return out
    for part in raw.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def derive_gemv_spec(base: str, tmpl: dict[str, str]) -> GemvSpec:
    bm = int(tmpl["BM"])
    b_blk = int(tmpl["B_BLK"])
    xt = tmpl["XT"]
    ty = tmpl["TY"]

    m_nsg = NSG_BASE_RE.match(base)
    if m_nsg:
        multi3 = m_nsg.group(1) is not None
        is_row = 1 if m_nsg.group(2) == "row" else 0
        nsg = int(m_nsg.group(3))
        step = 5 if multi3 else 2
        rpt = 1
        pair = 0
        smem_x = 0
        defines = (
            f"#define HINT8_STEP {step}\n"
            f"#define IS_ROW_MODE {is_row}\n"
            f"#define GEMV_NSG {nsg}\n"
        )
    else:
        m_fast = FAST_BASE_RE.match(base)
        if not m_fast:
            raise ValueError(f"Unknown hint8_gemv base_name: {base}")
        is_row = 1 if m_fast.group(1) == "row" else 0
        fast_mode = int(m_fast.group(2))
        step = 2
        nsg = 8 if fast_mode == 2 else 4
        rpt = 2 if fast_mode in (1, 2) else 1
        pair = 1 if fast_mode == 3 else 0
        smem_x = 1 if fast_mode == 5 else 0
        defines = (
            f"#define HINT8_STEP 2\n"
            f"#define IS_ROW_MODE {is_row}\n"
            f"#define GEMV_NSG {nsg}\n"
            f"#define GEMV_RPT {rpt}\n"
            f"#define GEMV_PAIR {pair}\n"
            f"#define GEMV_SMEM_X {smem_x}\n"
        )

    lpr = b_blk // 16
    base_rows_sg = 32 // lpr
    bn = nsg * base_rows_sg * rpt
    return GemvSpec(
        bm=bm,
        b_blk=b_blk,
        xt=xt,
        ty=ty,
        hint8_step=step,
        is_row_mode=is_row,
        gemv_nsg=nsg,
        gemv_rpt=rpt,
        gemv_pair=pair,
        gemv_smem_x=smem_x,
        bn=bn,
        v1_source="src/w8a8/hint8_gemv.metal",
        v1_defines=defines,
    )


def map_v2_graph(base: str, gemv: GemvSpec | None) -> str | None:
    """PR 1 covers ONLY the served hint8_gemv BM in {1, 2, 3, 4} BF16 rows:
      - tnx_hint8_gemv_blk_fast3 (BM=1, B_BLK=256, XT=bfloat16, TY=bfloat16)
      - tnx_hint8_gemv_blk_nsg4  (BM in {2,3,4}, B_BLK=256, XT=bfloat16, TY=bfloat16)
    Every other row in the recording (including BM 5..12, fast1, TY=float32, and all
    other families) gets `None` and counts as uncovered.
    """
    if gemv is None:
        return None
    if gemv.b_blk != 256 or gemv.xt != "bfloat16" or gemv.ty != "bfloat16":
        return None
    if base == "tnx_hint8_gemv_blk_fast3" and gemv.bm == 1:
        return "nax_int8_gemv_i8_b256f_m1_bf16"
    if base == "tnx_hint8_gemv_blk_nsg4" and gemv.bm in (2, 3, 4):
        return f"nax_int8_gemv_i8_b256f_m{gemv.bm}_bf16"
    return None


def parse_recording_texts(
    detail_text: str,
    summary_text: str,
    source_label: str = "<memory>",
) -> tuple[str, int, list[DispatchRow]]:
    """Parse all dispatch shapes, math modes, and (N, K) dims strictly from the v4
    untruncated detail TSV, joining BASE_NAME & TEMPLATES from the matching summary TSV
    and asserting 100% exact per-pipeline count and math_mode agreement.
    """
    sum_lines = summary_text.splitlines()
    if len(sum_lines) < 4:
        raise ValueError(f"Summary TSV too short: {source_label}")
    runs_hdr = sum_lines[0]
    m_meta = re.match(
        r"^UNIQUE_PIPELINES=(\d+)\s+TOTAL_P01=(\d+)\s+TOTAL_SHORT=(\d+)\s+UNIQUE_SIGS=(\d+)$",
        sum_lines[1],
    )
    if not m_meta:
        raise ValueError(f"Malformed v4 summary header on line 2: {sum_lines[1]}")
    expected_unique = int(m_meta.group(1))
    expected_p01 = int(m_meta.group(2))
    expected_short = int(m_meta.group(3))
    expected_sigs = int(m_meta.group(4))
    if not sum_lines[2].startswith("PIPELINE\tP01_CNT\tSHORT_CNT\tBASE_NAME\tTEMPLATES\tMATH_MODE\t"):
        raise ValueError(f"Unexpected v4 summary column header: {sum_lines[2]}")

    # Map pipeline -> (record_line, base_name, templates, p01, short, math_mode) in summary order
    summary_meta: dict[str, tuple[int, str, str, int, int, str]] = {}
    summary_order: list[str] = []
    for line_no, raw in enumerate(sum_lines[3:], start=4):
        if not raw.strip():
            continue
        cols = raw.split("\t")
        if len(cols) != 8:
            raise ValueError(f"Summary line {line_no}: expected 8 columns, got {len(cols)}")
        p, pc_s, sc_s, base, tmpl_s, mm, _top, _sigs = cols
        if mm not in ("mlx_safe", "fast", "precise"):
            raise ValueError(f"Summary line {line_no}: invalid math_mode '{mm}'")
        summary_meta[p] = (line_no, base, tmpl_s, int(pc_s), int(sc_s), mm)
        summary_order.append(p)

    if len(summary_order) != expected_unique:
        raise ValueError(
            f"Summary row count mismatch: header UNIQUE_PIPELINES={expected_unique} != parsed {len(summary_order)}"
        )

    det_lines = detail_text.splitlines()
    if len(det_lines) < 3:
        raise ValueError(f"Detail TSV too short: {source_label}")
    if det_lines[1] != "PIPELINE\tMATH_MODE\tP01_CNT\tSHORT_CNT\tKIND\tGX\tGY\tGZ\tTX\tTY\tTZ\tBUFS\tCBYTES":
        raise ValueError(f"Unexpected detail TSV header: {det_lines[1]}")

    # Group untruncated detail rows by pipeline
    det_by_pipe: dict[str, list[tuple[int, str, int, int, str, int, int, int, int, int, int, str, str]]] = (
        collections.defaultdict(list)
    )
    det_sig_count = 0
    det_p01_total = 0
    det_short_total = 0
    for dline_no, raw in enumerate(det_lines[2:], start=3):
        if not raw.strip():
            continue
        cols = raw.split("\t")
        if len(cols) != 13:
            raise ValueError(f"Detail line {dline_no}: expected 13 columns, got {len(cols)}")
        p, mm, pc_s, sc_s, kind, gx_s, gy_s, gz_s, tx_s, ty_s, tz_s, bufs, cbytes = cols
        if mm not in ("mlx_safe", "fast", "precise"):
            raise ValueError(f"Detail line {dline_no}: invalid math_mode '{mm}'")
        if kind not in ("th", "tg"):
            raise ValueError(f"Detail line {dline_no}: invalid grid kind '{kind}'")
        pc, sc = int(pc_s), int(sc_s)
        det_by_pipe[p].append(
            (dline_no, mm, pc, sc, kind, int(gx_s), int(gy_s), int(gz_s), int(tx_s), int(ty_s), int(tz_s), bufs, cbytes)
        )
        det_sig_count += 1
        det_p01_total += pc
        det_short_total += sc

    if det_sig_count != expected_sigs:
        raise ValueError(
            f"Detail signature count mismatch: header UNIQUE_SIGS={expected_sigs} != parsed {det_sig_count}"
        )
    if det_p01_total != expected_p01 or det_short_total != expected_short:
        raise ValueError(
            f"Detail dispatch total mismatch: ({det_p01_total}, {det_short_total}) != ({expected_p01}, {expected_short})"
        )
    if set(det_by_pipe.keys()) != set(summary_meta.keys()):
        raise ValueError("Pipeline set mismatch between detail TSV and summary TSV")

    rows: list[DispatchRow] = []
    for p in summary_order:
        line_no, base, tmpl_s, sum_p01, sum_short, sum_mm = summary_meta[p]
        tmpl = parse_templates(tmpl_s)
        is_gemv = base.startswith("tnx_hint8_gemv_")
        family = "hint8_gemv" if is_gemv else ("builtin" if base == "<builtin>" else "other")
        gemv = derive_gemv_spec(base, tmpl) if is_gemv else None

        # Aggregate detail entries by (kind, gx, gy, gz, tx, ty, tz, n_dim, k_dim)
        # (merges identical mathematical shapes whose weights live in different arena pool sizes)
        agg: dict[tuple[str, int, int, int, int, int, int, int, int], list[int]] = collections.defaultdict(
            lambda: [0, 0]
        )
        pipe_p01 = 0
        pipe_short = 0
        pipe_mms: set[str] = set()

        for dline_no, mm, pc, sc, kind, gx, gy, gz, tx, ty, tz, bufs, cbytes in det_by_pipe[p]:
            pipe_p01 += pc
            pipe_short += sc
            pipe_mms.add(mm)
            n_dim = 0
            k_dim = 0
            if gemv is not None:
                if kind != "th" or tx != gemv.gemv_nsg * 32 or (gx % tx) != 0:
                    raise ValueError(
                        f"Detail line {dline_no}: unexpected hint8_gemv grid/tg {kind}({gx}/{tx}) for NSG={gemv.gemv_nsg}"
                    )
                grid_n = (gx // tx) * gemv.bn
                mc = C2_SHAPE_RE.search(cbytes)
                mb1 = B1_LEN_RE.search(bufs)
                if not (mc and mb1):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): missing recorded c2:8=[N,K] or b1 in '{bufs}' | '{cbytes}'"
                    )
                n_dim, k_dim = int(mc.group(1)), int(mc.group(2))
                wq_bytes = int(mb1.group(1))
                if n_dim != grid_n:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded inline N={n_dim} != grid-derived N={grid_n}"
                    )
                if wq_bytes < n_dim * k_dim:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b1={wq_bytes} < N*K={n_dim * k_dim}"
                    )
            agg[(kind, gx, gy, gz, tx, ty, tz, n_dim, k_dim)][0] += pc
            agg[(kind, gx, gy, gz, tx, ty, tz, n_dim, k_dim)][1] += sc

        if pipe_p01 != sum_p01 or pipe_short != sum_short:
            raise ValueError(
                f"Line {line_no} ({p}): detail counts ({pipe_p01},{pipe_short}) != summary ({sum_p01},{sum_short})"
            )
        if pipe_mms != {sum_mm}:
            raise ValueError(f"Line {line_no} ({p}): detail math_modes {pipe_mms} != summary '{sum_mm}'")

        shapes_sorted = sorted(
            agg.items(),
            key=lambda kv: (-(kv[1][0] + kv[1][1]), kv[0]),
        )
        parsed_shapes = tuple(
            RecordedShape(
                kind=k[0],
                gx=k[1],
                gy=k[2],
                gz=k[3],
                tx=k[4],
                ty=k[5],
                tz=k[6],
                p01_cnt=cnts[0],
                short_cnt=cnts[1],
                count=cnts[0] + cnts[1],
                n_dim=k[7],
                k_dim=k[8],
            )
            for k, cnts in shapes_sorted
        )
        total_cnt = pipe_p01 + pipe_short
        remainder = total_cnt - sum(s.count for s in parsed_shapes)
        if remainder != 0:
            raise ValueError(f"Line {line_no} ({p}): non-zero shape remainder={remainder}")

        rows.append(
            DispatchRow(
                record_line=line_no,
                pipeline=p,
                p01_cnt=pipe_p01,
                short_cnt=pipe_short,
                base_name=base,
                templates=tmpl_s,
                math_mode=sum_mm,
                family=family,
                gemv=gemv,
                shapes=parsed_shapes,
                shape_count_remainder=remainder,
                v2_graph=map_v2_graph(base, gemv),
            )
        )

    return runs_hdr, expected_unique, rows


def parse_recording(detail_path: pathlib.Path, summary_path: pathlib.Path) -> tuple[str, int, list[DispatchRow]]:
    return parse_recording_texts(
        detail_path.read_text(encoding="utf-8"),
        summary_path.read_text(encoding="utf-8"),
        f"{detail_path}+{summary_path}",
    )


def verify_define_rules_against_v1_zig(v1_zig_path: pathlib.Path, rows: list[DispatchRow]) -> None:
    """Non-circular cross-check: derives expected defines strictly from `src/w8a8/hint8_gemv.zig`
    and `row.base_name` (NEVER from `row.gemv` fields) and asserts exact equality.
    """
    rules = parse_v1_zig_rules(v1_zig_path)

    for r in rows:
        if r.gemv is None:
            continue
        g = r.gemv
        m_nsg = NSG_BASE_RE.match(r.base_name)
        if m_nsg:
            exp_step = 5 if m_nsg.group(1) is not None else 2
            exp_is_row = 1 if m_nsg.group(2) == "row" else 0
            exp_nsg = int(m_nsg.group(3))
            exp_defines = rules.nsg_fmt.replace("{d}", "{}").format(exp_step, exp_is_row, exp_nsg)
            if (
                g.hint8_step != exp_step
                or g.is_row_mode != exp_is_row
                or g.gemv_nsg != exp_nsg
                or g.gemv_rpt != 1
                or g.gemv_pair != 0
                or g.gemv_smem_x != 0
                or g.v1_defines != exp_defines
                or "GEMV_SMEM_X" in g.v1_defines
            ):
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): nsg spec/define mismatch vs {v1_zig_path}.\n"
                    f"  got:      {g.v1_defines!r}\n  expected: {exp_defines!r}"
                )
        else:
            m_fast = FAST_BASE_RE.match(r.base_name)
            if not m_fast:
                raise ValueError(f"Line {r.record_line}: unknown gemv base_name '{r.base_name}'")
            exp_is_row = 1 if m_fast.group(1) == "row" else 0
            fast_mode = int(m_fast.group(2))
            exp_nsg = rules.fast_nsg_by_mode[fast_mode]
            exp_rpt = rules.fast_rpt_by_mode[fast_mode]
            exp_pair = rules.fast_pair_by_mode[fast_mode]
            exp_smem_x = rules.fast_smem_x_by_mode[fast_mode]
            exp_defines = rules.fast_fmt.replace("{d}", "{}").format(
                exp_is_row, exp_nsg, exp_rpt, exp_pair, exp_smem_x
            )
            if (
                g.hint8_step != 2
                or g.is_row_mode != exp_is_row
                or g.gemv_nsg != exp_nsg
                or g.gemv_rpt != exp_rpt
                or g.gemv_pair != exp_pair
                or g.gemv_smem_x != exp_smem_x
                or g.v1_defines != exp_defines
            ):
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): fast{fast_mode} spec/define mismatch vs {v1_zig_path}.\n"
                    f"  got:      pair={g.gemv_pair} smem_x={g.gemv_smem_x} defs={g.v1_defines!r}\n"
                    f"  expected: pair={exp_pair} smem_x={exp_smem_x} defs={exp_defines!r}"
                )


def zig_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def render_zig(runs_hdr: str, expected_unique: int, rows: list[DispatchRow]) -> str:
    out: list[str] = []
    out.append("// SPDX-License-Identifier: Apache-2.0")
    out.append("// AUTO-GENERATED by `scripts/gen_served_dispatch_table.py` from")
    out.append("// `tests/data/qwen4-served-dispatches-detail.tsv` + `tests/data/qwen4-served-dispatches.tsv`.")
    out.append("// DO NOT EDIT BY HAND.")
    out.append("//")
    out.append(f"// {runs_hdr}")
    out.append("")
    out.append(f"pub const RECORDED_ROW_COUNT: usize = {expected_unique};")
    out.append("pub const GridKind = enum { th, tg };")
    out.append("pub const Family = enum { hint8_gemv, builtin, other };")
    out.append("pub const MathMode = enum { mlx_safe, fast, precise };")
    out.append("")
    out.append("pub const RecordedShape = struct {")
    out.append("    kind: GridKind,")
    out.append("    grid: [3]u32,")
    out.append("    tg: [3]u32,")
    out.append("    p01_cnt: u32,")
    out.append("    short_cnt: u32,")
    out.append("    count: u32,")
    out.append("    n_dim: u32,")
    out.append("    k_dim: u32,")
    out.append("};")
    out.append("")
    out.append("pub const GemvSpec = struct {")
    out.append("    bm: u32,")
    out.append("    b_blk: u32,")
    out.append("    xt: []const u8,")
    out.append("    ty: []const u8,")
    out.append("    hint8_step: u32,")
    out.append("    is_row_mode: u32,")
    out.append("    gemv_nsg: u32,")
    out.append("    gemv_rpt: u32,")
    out.append("    gemv_pair: u32,")
    out.append("    gemv_smem_x: u32,")
    out.append("    bn: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const DispatchRow = struct {")
    out.append("    record_line: u32,")
    out.append("    pipeline: []const u8,")
    out.append("    p01_cnt: u32,")
    out.append("    short_cnt: u32,")
    out.append("    base_name: []const u8,")
    out.append("    templates: []const u8,")
    out.append("    math_mode: MathMode,")
    out.append("    family: Family,")
    out.append("    gemv: ?GemvSpec,")
    out.append("    shapes: []const RecordedShape,")
    out.append("    shape_count_remainder: u32,")
    out.append("    v2_graph: ?[]const u8,")
    out.append("};")
    out.append("")
    out.append("pub const ROWS = [_]DispatchRow{")

    for r in rows:
        out.append("    .{")
        out.append(f"        .record_line = {r.record_line},")
        out.append(f'        .pipeline = "{zig_escape(r.pipeline)}",')
        out.append(f"        .p01_cnt = {r.p01_cnt},")
        out.append(f"        .short_cnt = {r.short_cnt},")
        out.append(f'        .base_name = "{zig_escape(r.base_name)}",')
        out.append(f'        .templates = "{zig_escape(r.templates)}",')
        out.append(f"        .math_mode = .{r.math_mode},")
        out.append(f"        .family = .{r.family},")
        if r.gemv is None:
            out.append("        .gemv = null,")
        else:
            g = r.gemv
            out.append("        .gemv = .{")
            out.append(f"            .bm = {g.bm},")
            out.append(f"            .b_blk = {g.b_blk},")
            out.append(f'            .xt = "{zig_escape(g.xt)}",')
            out.append(f'            .ty = "{zig_escape(g.ty)}",')
            out.append(f"            .hint8_step = {g.hint8_step},")
            out.append(f"            .is_row_mode = {g.is_row_mode},")
            out.append(f"            .gemv_nsg = {g.gemv_nsg},")
            out.append(f"            .gemv_rpt = {g.gemv_rpt},")
            out.append(f"            .gemv_pair = {g.gemv_pair},")
            out.append(f"            .gemv_smem_x = {g.gemv_smem_x},")
            out.append(f"            .bn = {g.bn},")
            out.append(f'            .v1_source = "{zig_escape(g.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(g.v1_defines)}",')
            out.append("        },")
        out.append("        .shapes = &.{")
        for s in r.shapes:
            out.append(
                f"            .{{ .kind = .{s.kind}, .grid = .{{ {s.gx}, {s.gy}, {s.gz} }}, "
                f".tg = .{{ {s.tx}, {s.ty}, {s.tz} }}, .p01_cnt = {s.p01_cnt}, "
                f".short_cnt = {s.short_cnt}, .count = {s.count}, "
                f".n_dim = {s.n_dim}, .k_dim = {s.k_dim} }},"
            )
        out.append("        },")
        out.append(f"        .shape_count_remainder = {r.shape_count_remainder},")
        if r.v2_graph is None:
            out.append("        .v2_graph = null,")
        else:
            out.append(f'        .v2_graph = "{zig_escape(r.v2_graph)}",')
        out.append("    },")

    out.append("};")
    out.append("")
    return "\n".join(out)


def check_generated_text(expected: str, actual: str) -> None:
    if actual != expected:
        exp_lines = expected.splitlines()
        act_lines = actual.splitlines()
        for i, (e, a) in enumerate(zip(exp_lines, act_lines), 1):
            if e != a:
                raise ValueError(
                    f"Generated table drift at line {i}:\n  expected: {e}\n  actual:   {a}"
                )
        raise ValueError(
            f"Generated table length mismatch: expected {len(exp_lines)} lines, got {len(act_lines)}"
        )


def run_negative_self_tests(
    detail_path: pathlib.Path,
    summary_path: pathlib.Path,
    v1_zig_path: pathlib.Path,
    rows: list[DispatchRow],
    rendered: str,
) -> None:
    # Negative test 1a (non-circular): flip fast3 PAIR=1 -> PAIR=0 in BOTH GemvSpec field
    # AND v1_defines string. Must be caught by direct src/w8a8/hint8_gemv.zig rule parsing!
    mut_fast3: list[DispatchRow] = []
    planted_fast3 = False
    for r in rows:
        if not planted_fast3 and r.base_name == "tnx_hint8_gemv_blk_fast3" and r.gemv is not None:
            bad_defs = r.gemv.v1_defines.replace("#define GEMV_PAIR 1\n", "#define GEMV_PAIR 0\n")
            assert bad_defs != r.gemv.v1_defines
            bad_gemv = GemvSpec(
                bm=r.gemv.bm,
                b_blk=r.gemv.b_blk,
                xt=r.gemv.xt,
                ty=r.gemv.ty,
                hint8_step=r.gemv.hint8_step,
                is_row_mode=r.gemv.is_row_mode,
                gemv_nsg=r.gemv.gemv_nsg,
                gemv_rpt=r.gemv.gemv_rpt,
                gemv_pair=0,
                gemv_smem_x=r.gemv.gemv_smem_x,
                bn=r.gemv.bn,
                v1_source=r.gemv.v1_source,
                v1_defines=bad_defs,
            )
            mut_fast3.append(
                DispatchRow(
                    record_line=r.record_line,
                    pipeline=r.pipeline,
                    p01_cnt=r.p01_cnt,
                    short_cnt=r.short_cnt,
                    base_name=r.base_name,
                    templates=r.templates,
                    math_mode=r.math_mode,
                    family=r.family,
                    gemv=bad_gemv,
                    shapes=r.shapes,
                    shape_count_remainder=r.shape_count_remainder,
                    v2_graph=r.v2_graph,
                )
            )
            planted_fast3 = True
        else:
            mut_fast3.append(r)
    assert planted_fast3, "expected at least one tnx_hint8_gemv_blk_fast3 row"
    try:
        verify_define_rules_against_v1_zig(v1_zig_path, mut_fast3)
    except ValueError as exc:
        print(f"[self-test] PASS fast3 pair=0 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: fast3 pair=0 mutant was NOT caught!")

    # Negative test 1b (non-circular): inject GEMV_SMEM_X=1 onto nsg4 in BOTH field and string.
    mut_nsg4: list[DispatchRow] = []
    planted_nsg4 = False
    for r in rows:
        if not planted_nsg4 and r.base_name == "tnx_hint8_gemv_blk_nsg4" and r.gemv is not None:
            bad_gemv = GemvSpec(
                bm=r.gemv.bm,
                b_blk=r.gemv.b_blk,
                xt=r.gemv.xt,
                ty=r.gemv.ty,
                hint8_step=r.gemv.hint8_step,
                is_row_mode=r.gemv.is_row_mode,
                gemv_nsg=r.gemv.gemv_nsg,
                gemv_rpt=r.gemv.gemv_rpt,
                gemv_pair=r.gemv.gemv_pair,
                gemv_smem_x=1,
                bn=r.gemv.bn,
                v1_source=r.gemv.v1_source,
                v1_defines=r.gemv.v1_defines + "#define GEMV_SMEM_X 1\n",
            )
            mut_nsg4.append(
                DispatchRow(
                    record_line=r.record_line,
                    pipeline=r.pipeline,
                    p01_cnt=r.p01_cnt,
                    short_cnt=r.short_cnt,
                    base_name=r.base_name,
                    templates=r.templates,
                    math_mode=r.math_mode,
                    family=r.family,
                    gemv=bad_gemv,
                    shapes=r.shapes,
                    shape_count_remainder=r.shape_count_remainder,
                    v2_graph=r.v2_graph,
                )
            )
            planted_nsg4 = True
        else:
            mut_nsg4.append(r)
    assert planted_nsg4, "expected at least one tnx_hint8_gemv_blk_nsg4 row"
    try:
        verify_define_rules_against_v1_zig(v1_zig_path, mut_nsg4)
    except ValueError as exc:
        print(f"[self-test] PASS nsg4 SMEM_X=1 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: nsg4 SMEM_X=1 mutant was NOT caught!")

    # Negative test 2a (pre-parse): drop one detail line BEFORE parsing!
    det_lines = detail_path.read_text(encoding="utf-8").splitlines()
    sum_text = summary_path.read_text(encoding="utf-8")
    drop_idx = next(i for i, ln in enumerate(det_lines) if i >= 2 and "hint8_gemv_blk_nsg4_4" in ln)
    dropped_det = "\n".join(det_lines[:drop_idx] + det_lines[drop_idx + 1 :]) + "\n"
    try:
        parse_recording_texts(dropped_det, sum_text, "<dropped-detail-mutant>")
    except ValueError as exc:
        print(f"[self-test] PASS pre-parse dropped-detail mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse dropped-detail mutant was NOT caught!")

    # Negative test 2b (pre-parse): drop one summary row BEFORE parsing!
    sum_lines = sum_text.splitlines()
    s_drop_idx = next(i for i, ln in enumerate(sum_lines) if i >= 3 and "tnx_hint8_gemv_blk_nsg4" in ln)
    dropped_sum = "\n".join(sum_lines[:s_drop_idx] + sum_lines[s_drop_idx + 1 :]) + "\n"
    try:
        parse_recording_texts(detail_path.read_text(encoding="utf-8"), dropped_sum, "<dropped-summary-mutant>")
    except ValueError as exc:
        print(f"[self-test] PASS pre-parse dropped-summary mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse dropped-summary mutant was NOT caught!")

    # Negative test 2c: verify rendered table diff catches a mutated K dim.
    mut_rendered = rendered.replace(".k_dim = 4096", ".k_dim = 2048", 1)
    assert mut_rendered != rendered
    try:
        check_generated_text(rendered, mut_rendered)
    except ValueError as exc:
        print(f"[self-test] PASS mutated-K table diff caught: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: mutated-K table diff was NOT caught!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--detail",
        type=pathlib.Path,
        default=pathlib.Path("tests/data/qwen4-served-dispatches-detail.tsv"),
        help="Input recorded served dispatch detail TSV (all untruncated signatures)",
    )
    ap.add_argument(
        "--tsv",
        type=pathlib.Path,
        default=pathlib.Path("tests/data/qwen4-served-dispatches.tsv"),
        help="Input recorded served dispatch summary TSV (pipeline metadata)",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("tests/generated_served_dispatch_table.zig"),
        help="Output generated Zig table path",
    )
    ap.add_argument(
        "--v1-zig",
        type=pathlib.Path,
        default=pathlib.Path("src/w8a8/hint8_gemv.zig"),
        help="Verbatim v1 host dispatch source for define rule cross-check",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Check that --out matches freshly generated output without writing",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run non-circular negative self-tests",
    )
    args = ap.parse_args()

    runs_hdr, expected_unique, rows = parse_recording(args.detail, args.tsv)
    verify_define_rules_against_v1_zig(args.v1_zig, rows)
    rendered = render_zig(runs_hdr, expected_unique, rows)

    if args.self_test:
        run_negative_self_tests(args.detail, args.tsv, args.v1_zig, rows, rendered)

    if args.check:
        if not args.out.exists():
            raise SystemExit(f"FAIL: missing generated table {args.out}")
        actual = args.out.read_text(encoding="utf-8")
        check_generated_text(rendered, actual)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    gemv_rows = [r for r in rows if r.family == "hint8_gemv"]
    covered_all = [r for r in rows if r.v2_graph is not None]
    covered_gemv = [r for r in gemv_rows if r.v2_graph is not None]
    rem_all = sum(r.shape_count_remainder for r in rows)
    mode = "CHECK PASS" if args.check else "GENERATED"
    print(
        f"[gen_served_dispatch_table] {mode}: rows={len(rows)} covered={len(covered_all)} "
        f"uncovered={len(rows) - len(covered_all)} | "
        f"hint8_gemv={len(gemv_rows)} covered={len(covered_gemv)} "
        f"uncovered={len(gemv_rows) - len(covered_gemv)} total_rem={rem_all}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
