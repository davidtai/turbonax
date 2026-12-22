#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-owner served-dispatch table generator for TurboNAX v2 verification.

Reads ONLY the recorded served dispatch TSV (`tests/data/qwen4-served-dispatches.tsv`)
and emits ONE generated Zig table (`tests/generated_served_dispatch_table.zig`) with
one entry per recorded pipeline row:
  - exact pipeline name, base name, template key/values, p01 & short call counts
  - recorded grid & threadgroup shapes (with per-shape call counts)
  - verbatim v1 source path + exact compile `#define` string (derived mechanically
    by the same rules as `src/w8a8/hint8_gemv.zig`, never hand-kept)
  - derived output dimension `N` and served `qwen4_moe` model-config `K` projection(s)
  - mapped v2 graph id (`?[]const u8`: non-null only for rows covered in this PR;
    `null` for every uncovered row, counted as uncovered in per-row coverage)

Zero hand-kept row lists, zero hand-kept label lists, zero compile-time row counts.
Supports:
  --check      Verify `tests/generated_served_dispatch_table.zig` is byte-identical to
               the freshly generated output and defines match `src/w8a8/hint8_gemv.zig`.
  --self-test  Negative verification: plant (1) one wrong define and (2) one dropped
               row, and assert the validator catches and rejects both.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from dataclasses import dataclass

SHAPE_RE = re.compile(
    r"^(th|tg)\((\d+)x(\d+)x(\d+)/(\d+)x(\d+)x(\d+)\):(\d+)$"
)
NSG_BASE_RE = re.compile(r"^tnx_hint8_gemv_(m3_)?(blk|row)_nsg(2|4)$")
FAST_BASE_RE = re.compile(r"^tnx_hint8_gemv_(blk|row)_fast(1|2|3|5)$")

# Served Qwen4-35B-A3B (`qwen4_moe`) projection K-dimension derivation from N.
# The dispatch record stores thread/threadgroup grids (which determine N = tgs * BN),
# not K. Each entry cites the exact served model config dimensions:
#   hidden_size = 2048, num_hidden_layers = 40 (30 GDN + 10 full-attn),
#   num_attention_heads = 16, head_dim = 256, num_key_value_heads = 2,
#   linear_num_key_heads = 16, linear_num_value_heads = 32, linear_{key,value}_head_dim = 128,
#   shared_expert_intermediate_size = 512, hc_count = 4, ple_embed_dim = 2048,
#   indexer_n_heads = 4, indexer_head_dim = 128, vocab_size = 248320.
def derive_gemv_k_dims(n: int, bm: int, base: str) -> tuple[tuple[int, ...], str]:
    if n == 1024:
        # 40 layers * shared_expert joined gate_up: N = 2*512 = 1024, K = hidden_size = 2048.
        return (2048,), "qwen4_moe shared_expert gate_up (N=2*512, K=hidden_size=2048)"
    if n == 2048:
        # At BM <= 3 (nsg4 BM=2,3 and fast3 BM=1), shared_expert uses fused inline kernels,
        # so the 40 calls/step at N=2048 are all attn o_proj (16*256=4096) & GDN out_proj (32*128=4096).
        # At BM >= 4 (nsg4 BM=4..12), N=2048 has 80 calls/step = 40 o_proj/out_proj (K=4096)
        # + 40 shared_expert down_proj (K=shared_expert_intermediate_size=512).
        if base == "tnx_hint8_gemv_blk_nsg4" and bm >= 4:
            return (4096, 512), "qwen4_moe 40x o_proj/out_proj (K=4096) + 40x shared_down (K=512)"
        return (4096,), "qwen4_moe 40x o_proj/out_proj (K=16*256=32*128=4096)"
    if n == 9856:
        # 10 full-attn layers: Q+gate(8192)+K(512)+V(512)+idx_q(512)+idx_k(128) = 9856, K = 2048.
        return (2048,), "qwen4_moe full-attn joined QKV+idx (N=9856, K=hidden_size=2048)"
    if n == 10240:
        # 1 PLE layer (ple_layer_idx=1): key_proj(2048) + value_proj(8192) = 10240, K = 2048.
        return (2048,), "qwen4_moe PLE joined key+value (N=10240, K=ple_embed_dim=2048)"
    if n == 12288:
        # 30 GDN layers: Q(2048)+K(2048)+V(4096)+Z(4096) = 12288, K = 2048.
        return (2048,), "qwen4_moe GDN joined QKVZ (N=12288, K=hidden_size=2048)"
    if n == 248320:
        # LM head: vocab_size = 248320, K = hidden_size = 2048.
        return (2048,), "qwen4_moe lm_head (N=vocab_size=248320, K=hidden_size=2048)"
    raise ValueError(f"Unmapped hint8_gemv N={n} (BM={bm}, base={base}) — add exact model config mapping")


@dataclass(frozen=True)
class RecordedShape:
    kind: str  # "th" or "tg"
    gx: int
    gy: int
    gz: int
    tx: int
    ty: int
    tz: int
    count: int
    derived_n: int
    k_dims: tuple[int, ...]
    k_source: str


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
    family: str
    gemv: GemvSpec | None
    shapes: tuple[RecordedShape, ...]
    v2_graph: str | None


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
        # Exact rule of src/w8a8/hint8_gemv.zig:196-202:
        #   const step: u8 = if (multi3) 5 else 2;
        #   "#define HINT8_STEP {d}\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n"
        # GEMV_RPT (1), GEMV_PAIR (0), GEMV_SMEM_X (0) keep their defaults in hint8_gemv.metal.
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
        # Exact rule of src/w8a8/hint8_gemv.zig:269-283:
        #   const nsg_v = if (fast_mode == 2) 8 else 4;
        #   const rpt_v = if (fast_mode == 1 or fast_mode == 2) 2 else 1;
        #   const pair_v = if (fast_mode == 3) 1 else 0;
        #   const smem_x_v = if (fast_mode == 5) 1 else 0;
        #   "#define HINT8_STEP 2\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n"
        #   "#define GEMV_RPT {d}\n#define GEMV_PAIR {d}\n#define GEMV_SMEM_X {d}\n"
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


def parse_recording(tsv_path: pathlib.Path) -> tuple[str, int, list[DispatchRow]]:
    lines = tsv_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Recording file too short: {tsv_path}")
    runs_hdr = lines[0]
    m_meta = re.match(r"^UNIQUE_PIPELINES=(\d+)\s+TOTAL_P01=(\d+)\s+TOTAL_SHORT=(\d+)$", lines[1])
    if not m_meta:
        raise ValueError(f"Malformed metadata header on line 2: {lines[1]}")
    expected_unique = int(m_meta.group(1))
    if not lines[2].startswith("PIPELINE\t"):
        raise ValueError(f"Expected TSV header on line 3, got: {lines[2]}")

    rows: list[DispatchRow] = []
    for line_no, raw in enumerate(lines[3:], start=4):
        if not raw.strip():
            continue
        cols = raw.split("\t")
        if len(cols) != 6:
            raise ValueError(f"Line {line_no}: expected 6 TSV columns, got {len(cols)}")
        pipeline, p01_s, short_s, base, tmpl_s, shapes_s = cols
        p01_cnt = int(p01_s)
        short_cnt = int(short_s)
        tmpl = parse_templates(tmpl_s)

        is_gemv = base.startswith("tnx_hint8_gemv_")
        family = "hint8_gemv" if is_gemv else ("builtin" if base == "<builtin>" else "other")
        gemv = derive_gemv_spec(base, tmpl) if is_gemv else None

        parsed_shapes: list[RecordedShape] = []
        for token in shapes_s.split(", "):
            token = token.strip()
            if not token:
                continue
            sm = SHAPE_RE.match(token)
            if not sm:
                raise ValueError(f"Line {line_no}: unparseable shape token '{token}'")
            kind = sm.group(1)
            gx, gy, gz = int(sm.group(2)), int(sm.group(3)), int(sm.group(4))
            tx, ty, tz = int(sm.group(5)), int(sm.group(6)), int(sm.group(7))
            cnt = int(sm.group(8))
            derived_n = 0
            k_dims: tuple[int, ...] = ()
            k_src = ""
            if gemv is not None:
                if kind != "th" or tx != gemv.gemv_nsg * 32 or (gx % tx) != 0:
                    raise ValueError(
                        f"Line {line_no}: unexpected hint8_gemv grid/tg '{token}' for NSG={gemv.gemv_nsg}"
                    )
                num_tgs = gx // tx
                derived_n = num_tgs * gemv.bn
                k_dims, k_src = derive_gemv_k_dims(derived_n, gemv.bm, base)
            parsed_shapes.append(
                RecordedShape(
                    kind=kind,
                    gx=gx,
                    gy=gy,
                    gz=gz,
                    tx=tx,
                    ty=ty,
                    tz=tz,
                    count=cnt,
                    derived_n=derived_n,
                    k_dims=k_dims,
                    k_source=k_src,
                )
            )

        rows.append(
            DispatchRow(
                record_line=line_no,
                pipeline=pipeline,
                p01_cnt=p01_cnt,
                short_cnt=short_cnt,
                base_name=base,
                templates=tmpl_s,
                family=family,
                gemv=gemv,
                shapes=tuple(parsed_shapes),
                v2_graph=map_v2_graph(base, gemv),
            )
        )

    if len(rows) != expected_unique:
        raise ValueError(
            f"Row count mismatch: header UNIQUE_PIPELINES={expected_unique} != parsed {len(rows)}"
        )
    return runs_hdr, expected_unique, rows


def verify_define_rules_against_v1_zig(v1_zig_path: pathlib.Path, rows: list[DispatchRow]) -> None:
    """Cross-check that our define rules match `src/w8a8/hint8_gemv.zig` verbatim."""
    zig_src = v1_zig_path.read_text(encoding="utf-8")
    nsg_fmt = '"#define HINT8_STEP {d}\\n#define IS_ROW_MODE {d}\\n#define GEMV_NSG {d}\\n"'
    fast_fmt = (
        '"#define HINT8_STEP 2\\n#define IS_ROW_MODE {d}\\n#define GEMV_NSG {d}\\n'
        '#define GEMV_RPT {d}\\n#define GEMV_PAIR {d}\\n#define GEMV_SMEM_X {d}\\n"'
    )
    if nsg_fmt not in zig_src:
        raise ValueError(f"v1 nsg define format not found in {v1_zig_path}")
    if fast_fmt not in zig_src:
        raise ValueError(f"v1 fast define format not found in {v1_zig_path}")

    for r in rows:
        if r.gemv is None:
            continue
        g = r.gemv
        if NSG_BASE_RE.match(r.base_name):
            expected = (
                f"#define HINT8_STEP {g.hint8_step}\n"
                f"#define IS_ROW_MODE {g.is_row_mode}\n"
                f"#define GEMV_NSG {g.gemv_nsg}\n"
            )
            if g.v1_defines != expected or "GEMV_SMEM_X" in g.v1_defines:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): define mismatch.\n"
                    f"  got:      {g.v1_defines!r}\n  expected: {expected!r}"
                )
        elif FAST_BASE_RE.match(r.base_name):
            expected = (
                f"#define HINT8_STEP 2\n"
                f"#define IS_ROW_MODE {g.is_row_mode}\n"
                f"#define GEMV_NSG {g.gemv_nsg}\n"
                f"#define GEMV_RPT {g.gemv_rpt}\n"
                f"#define GEMV_PAIR {g.gemv_pair}\n"
                f"#define GEMV_SMEM_X {g.gemv_smem_x}\n"
            )
            if g.v1_defines != expected:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): define mismatch.\n"
                    f"  got:      {g.v1_defines!r}\n  expected: {expected!r}"
                )


def zig_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def render_zig(runs_hdr: str, rows: list[DispatchRow]) -> str:
    out: list[str] = []
    out.append("// SPDX-License-Identifier: Apache-2.0")
    out.append("// AUTO-GENERATED by `scripts/gen_served_dispatch_table.py` from")
    out.append("// `tests/data/qwen4-served-dispatches.tsv`. DO NOT EDIT BY HAND.")
    out.append("//")
    out.append(f"// {runs_hdr}")
    out.append("")
    out.append("pub const GridKind = enum { th, tg };")
    out.append("pub const Family = enum { hint8_gemv, builtin, other };")
    out.append("")
    out.append("pub const RecordedShape = struct {")
    out.append("    kind: GridKind,")
    out.append("    grid: [3]u32,")
    out.append("    tg: [3]u32,")
    out.append("    count: u32,")
    out.append("    derived_n: u32,")
    out.append("    k_dims: []const u32,")
    out.append("    k_source: []const u8,")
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
    out.append("    family: Family,")
    out.append("    gemv: ?GemvSpec,")
    out.append("    shapes: []const RecordedShape,")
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
            k_lit = ", ".join(str(k) for k in s.k_dims)
            out.append(
                f"            .{{ .kind = .{s.kind}, .grid = .{{ {s.gx}, {s.gy}, {s.gz} }}, "
                f".tg = .{{ {s.tx}, {s.ty}, {s.tz} }}, .count = {s.count}, "
                f".derived_n = {s.derived_n}, .k_dims = &.{{ {k_lit} }}, "
                f'.k_source = "{zig_escape(s.k_source)}" }},'
            )
        out.append("        },")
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
    v1_zig_path: pathlib.Path,
    runs_hdr: str,
    rows: list[DispatchRow],
    rendered: str,
) -> None:
    # Negative test 1: plant one wrong define (`#define GEMV_SMEM_X 1` on tnx_hint8_gemv_blk_nsg4)
    mutated_define_rows: list[DispatchRow] = []
    planted_define = False
    for r in rows:
        if not planted_define and r.base_name == "tnx_hint8_gemv_blk_nsg4" and r.gemv is not None:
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
            mutated_define_rows.append(
                DispatchRow(
                    record_line=r.record_line,
                    pipeline=r.pipeline,
                    p01_cnt=r.p01_cnt,
                    short_cnt=r.short_cnt,
                    base_name=r.base_name,
                    templates=r.templates,
                    family=r.family,
                    gemv=bad_gemv,
                    shapes=r.shapes,
                    v2_graph=r.v2_graph,
                )
            )
            planted_define = True
        else:
            mutated_define_rows.append(r)
    assert planted_define, "expected at least one tnx_hint8_gemv_blk_nsg4 row"

    caught_define = False
    try:
        verify_define_rules_against_v1_zig(v1_zig_path, mutated_define_rows)
    except ValueError as exc:
        caught_define = True
        print(f"[self-test] PASS wrong-define mutant caught: {exc.args[0].splitlines()[0]}")
    if not caught_define:
        raise RuntimeError("FAIL: wrong-define mutant was NOT caught!")

    # Also verify rendered table diff catches the mutated define
    mutated_rendered = render_zig(runs_hdr, mutated_define_rows)
    caught_define_diff = False
    try:
        check_generated_text(rendered, mutated_rendered)
    except ValueError as exc:
        caught_define_diff = True
        print(f"[self-test] PASS wrong-define table diff caught: {exc.args[0].splitlines()[0]}")
    if not caught_define_diff:
        raise RuntimeError("FAIL: wrong-define table diff was NOT caught!")

    # Negative test 2: drop one recorded row (drop first hint8_gemv row)
    dropped_rows = [r for r in rows if not (r.base_name == "tnx_hint8_gemv_blk_nsg4" and r.gemv and r.gemv.bm == 4)]
    assert len(dropped_rows) == len(rows) - 1
    dropped_rendered = render_zig(runs_hdr, dropped_rows)
    caught_drop = False
    try:
        check_generated_text(rendered, dropped_rendered)
    except ValueError as exc:
        caught_drop = True
        print(f"[self-test] PASS dropped-row mutant caught: {exc.args[0].splitlines()[0]}")
    if not caught_drop:
        raise RuntimeError("FAIL: dropped-row mutant was NOT caught!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tsv",
        type=pathlib.Path,
        default=pathlib.Path("tests/data/qwen4-served-dispatches.tsv"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("tests/generated_served_dispatch_table.zig"),
    )
    ap.add_argument(
        "--v1-zig",
        type=pathlib.Path,
        default=pathlib.Path("src/w8a8/hint8_gemv.zig"),
    )
    ap.add_argument("--check", action="store_true", help="Fail if generated file drifts")
    ap.add_argument("--self-test", action="store_true", help="Run negative mutant tests")
    ap.add_argument("--print-gemv", action="store_true", help="Print all hint8_gemv rows & defines")
    args = ap.parse_args()

    runs_hdr, _, rows = parse_recording(args.tsv)
    verify_define_rules_against_v1_zig(args.v1_zig, rows)
    rendered = render_zig(runs_hdr, rows)

    if args.self_test:
        run_negative_self_tests(args.v1_zig, runs_hdr, rows, rendered)

    if args.check:
        if not args.out.exists():
            print(f"FAIL: missing generated table {args.out}", file=sys.stderr)
            return 1
        actual = args.out.read_text(encoding="utf-8")
        check_generated_text(rendered, actual)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    gemv_rows = [r for r in rows if r.family == "hint8_gemv"]
    cov_gemv = [r for r in gemv_rows if r.v2_graph is not None]
    cov_total = [r for r in rows if r.v2_graph is not None]
    print(
        f"[served-dispatch-table] rows={len(rows)} covered={len(cov_total)} uncovered={len(rows) - len(cov_total)} | "
        f"hint8_gemv={len(gemv_rows)} covered={len(cov_gemv)} uncovered={len(gemv_rows) - len(cov_gemv)}"
    )
    if args.print_gemv:
        for r in gemv_rows:
            g = r.gemv
            assert g is not None
            ns = [(s.derived_n, s.k_dims, s.count) for s in r.shapes]
            defs_oneline = g.v1_defines.strip().replace("\n", "; ")
            print(
                f"  L{r.record_line:3d} p01={r.p01_cnt:5d} sh={r.short_cnt:4d} {r.base_name:<26s} "
                f"BM={g.bm:<2d} TY={g.ty:<8s} v2={r.v2_graph or 'none':<31s} "
                f"defines=[{defs_oneline}] shapes={ns}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
