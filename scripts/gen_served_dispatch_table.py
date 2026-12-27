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
SWIGLU_ROT_BASES = ("hint8_moe_swiglu_rot", "hint8_moe_swiglu_rot_dep")
SUM_TOPK_SHARED_BASES = (
    "hint8_moe_sum_topk_shared_v4",
    "hint8_moe_sum_topk_shared_inv_v4",
    "hint8_moe_sum_topk_shared_inv_dep_v4",
)
GROUP_SMALL_M_BASE = "hint8_moe_group_small_m_desc"
GROUP_SMALL_M_HYBRID_BASE = "hint4l_moe_group_small_m_hybrid"
ROT_ROUTER_GATE_BASE = "hint8_moe_rot_router_gate"
PREFILL_ROUTER_I8_BASES = (
    "tnx_moe_router_topk_gate_prefill_i8",
    "tnx_moe_router_splitn_gemm_i8",
    "tnx_moe_router_splitn_softmax_i8",
)
ROUTE_B256_BASES = (
    "hint8_moe_route_tiles_b256",
    "hint8_moe_route_hist_b256",
    "hint8_moe_route_scan_b256",
    "hint8_moe_route_scatter_b256",
)
ROUTE_PAR_BASES = (
    "hint4l_moe_route_par_fast_inv",
    "hint4l_moe_route_par_pass1",
    "hint4l_moe_route_par_pass2_inv",
)
DET5_BUILD_TABLE_BASE = "hint8_moe_det5_build_table"
DET5_FIN_BASES = (
    "hint8_moe_det_i32_fin_det5",
    "hint8_moe_det_i32_fin_det5_shared",
)
HINT4L_DECODE_BASES = (
    "hint4l_moe_gemv_s1_shared_fast_sgs2_r2",
    "hint4l_moe_gemv_stage2_wsum_inline_shared",
)
QK256_BASE = "mlxserve_qk_norm_rope_256"
PLE_LAYER2_BASES = (
    "tnx_ple_gate_norm_joined",
    "tnx_ple_dilated_conv_add",
    "tnx_ple_dilated_conv_add_noprev",
    "tnx_ple_gate_norm_conv_add_v2",
    "tnx_ple_gate_norm_conv_add_v2_write",
)
QSA_BASES = {
    "tnx_qsa_prep_idx_q": "qsa_prep_idx_q",
    "tnx_qsa_kvstats_part": "qsa_kvstats_part",
    "tnx_qsa_kvstats_merge": "qsa_kvstats_merge",
    "tnx_qsa_kvprep_256": "qsa_kvprep_256",
    "tnx_qsa_score_i8": "qsa_score_i8",
    "tnx_qsa_select_packed": "qsa_select_packed",
    "tnx_qsa_prefill_nax_i8_paired": "qsa_prefill_nax_i8_paired",
    "tnx_qsa_decode_parts": "qsa_decode_parts",
    "tnx_qsa_decode_merge": "qsa_decode_merge",
}
ROUTER_SOFTMAX_BASE = "mlxserve_moe_router_softmax"
ROUTER_SOFTMAX_GATE_BASE = "mlxserve_moe_router_softmax_gate"
QUANT_ROT_BASES = (
    "tnx_hint8_rot_bf16",
    "turbonax_quant_bf16",
    "turbonax_quant_fast_bf16",
    "tnx_quant_smallm_b256f_bf16",
    "hint8_moe_rot_quant256_fast2",
)
COOP_B256_BASES = (
    "hint8_moe_coop_stage1_split_sw_direct_b256",
    "hint8_moe_coop_stage1_split_sw_direct_b256_splitw",
    "hint8_moe_coop_stage2_det_i32_det5_rc_b256",
)
GDN_WY_PREP_V6_PIPE_RE = re.compile(
    r"^qs_ck_tnx_gdn_wy_prep_prework_fused_v6_"
    r"(bfloat16_t|float)_"
    r"(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_"
    r"([a-z0-9_]+)$"
)
GDN_DECODE_1DISP_STRIDED_PIPE_RE = re.compile(
    r"^qs_ck_tnx_gdn_decode_1disp_strided_"
    r"(bfloat16_t)_(bfloat16_t|float)_(float)_(bfloat16_t)_(bfloat16_t)_"
    r"(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_"
    r"([a-z0-9_]+)$"
)
HC_L1_FAST_BASES = ("tnx_hc_l1_fast", "tnx_hc_l1_fast_write")
HC_L2_U2V_BASES = ("tnx_hc_silu_rot_up_mix2_u2v", "tnx_hc_silu_rot_up_mix2_u2v_inj")
HC_PREFILL_DOWN_BASES = (
    "tnx_hc15_norm_down_silu_quant_rf_prefill_split_inj_f16",
    "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_inj_f16",
)
HC_SILU_QUANT_RF_PART_BASE = "tnx_hc_silu_quant_rf_part_inj_f16"
HC_UP_MIX_PREFILL_FROM_H_BASE = "tnx_hc_up_mix_prefill_from_h"
DENSE_FOLD_BASE_RE = re.compile(
    r"^turbonax_gemm_fold_m2_(\d+)x(\d+)_sg(\d+)_s(\d+)(_2d)?_k(\d+)_b(\d+)$"
)
DENSE_NARROW_BASE_RE = re.compile(
    r"^tnx_gemm_i8_narrow_b256f_(bmaj|xsmaj)_bn(\d+)_sg(\d+)$"
)
C1_PAIRS_RE = re.compile(r"c1:4=\[(\d+)\]")
C1_SHAPE2_RE = re.compile(r"c1:8=\[(\d+),(\d+)\]")
C1_8_SHAPE_RE = re.compile(r"c1:8=\[(\d+),(\d+)\]")
C1_SHAPE3_RE = re.compile(r"c1:12=\[(\d+),(\d+),(\d+)\]")
C1_SHAPE4_RE = re.compile(r"c1:16=\[(\d+),(\d+),(\d+),(\d+)\]")
C1_16_SHAPE_RE = C1_SHAPE4_RE
C1_12_SHAPE_RE = C1_SHAPE3_RE
C3_SHAPE3_RE = re.compile(r"c3:12=\[(\d+),(\d+),(\d+)\]")
C6_SHAPE3_RE = re.compile(r"c6:12=\[(\d+),(\d+),(\d+)\]")
C6_16_SHAPE_RE = re.compile(r"c6:16=\[(\d+),(\d+),(\d+),(\d+)\]")
C2_SHAPE_RE = re.compile(r"c2:8=\[(\d+),(\d+)\]")
C3_SHAPE_RE = re.compile(r"c3:8=\[(\d+),(\d+)\]")
C4_SHAPE_RE = re.compile(r"c4:8=\[(\d+),(\d+)\]")
C4_SHAPE3_RE = re.compile(r"c4:12=\[(\d+),(\d+),(\d+)\]")
B_ANY_LEN_RE = re.compile(r"\b(b\d+)=(\d+)\b")
B0_LEN_RE = re.compile(r"\bb0=(\d+)\b")
B1_LEN_RE = re.compile(r"\bb1=(\d+)\b")
B2_LEN_RE = re.compile(r"\bb2=(\d+)\b")
B3_LEN_RE = re.compile(r"\bb3=(\d+)\b")
B4_LEN_RE = re.compile(r"\bb4=(\d+)\b")
B5_LEN_RE = re.compile(r"\bb5=(\d+)\b")
B6_LEN_RE = re.compile(r"\bb6=(\d+)\b")
B7_LEN_RE = re.compile(r"\bb7=(\d+)\b")
B8_LEN_RE = re.compile(r"\bb8=(\d+)\b")
B9_LEN_RE = re.compile(r"\bb9=(\d+)\b")
B10_LEN_RE = re.compile(r"\bb10=(\d+)\b")
B11_LEN_RE = re.compile(r"\bb11=(\d+)\b")

DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float": 4,
    "int8": 1,
}


def mlx_alloc_bucket(n: int) -> int:
    """MLX Metal buffer pool size class (2^k and 1.5 * 2^k, matching MLX SmallSizePool)."""
    if n <= 1:
        return n
    p = 1 << (n - 1).bit_length()
    mid = (p >> 1) + (p >> 2)
    return mid if n <= mid else p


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
    m_dim: int = 0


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
class SwigluRotSpec:
    inter: int
    in_t: str
    ot: str
    has_dep: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class SumTopkSpec:
    k_out: int
    topk: int
    in_t: str
    sh_t: str
    gt_t: str
    out_t: str
    use_inv_pair: bool
    has_dep: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class GroupSmallMSpec:
    e_cnt: int
    sort_desc: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class GroupSmallMHybridSpec:
    e_cnt: int
    t_hot: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class RotRouterGateSpec:
    k_dim: int
    e_cnt: int
    xt: str
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class PrefillRouterI8Spec:
    kind: str  # "fused" | "splitn_gemm" | "splitn_softmax"
    tout: str
    k_dim: int
    e_cnt: int
    nk: int
    bm_t: int
    bn_t: int
    nsg_t: int
    split_k: int
    needs_mpp: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class RouteB256Spec:
    stage: str  # "tiles" | "hist" | "scan" | "scatter"
    e_cnt: int
    topk: int
    bm: int
    ntg: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class RouteParSpec:
    stage: str  # "fast_inv" | "pass1" | "pass2_inv"
    e_cnt: int
    tile_bm: int
    topk: int
    hot_min_m: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class Det5BuildTableSpec:
    ht_size: int
    max_ovf: int
    bloom_words: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class Det5FinSpec:
    k_out: int
    vec_w: int
    out_t: str
    sh_t: str
    with_shared: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class Hint4lDecodeSpec:
    kind: str  # "s1_shared_fast" | "s2_wsum_inline_shared"
    m_tok: int
    k_dim: int
    n_dim: int
    topk: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class QkNormRope256Spec:
    hq: int
    hk: int
    seq_len: int
    rd: int
    v1_source: str


@dataclass(frozen=True)
class PleLayer2Spec:
    kind: str  # "gate_norm_joined" | "dilated_conv_add" | "dilated_conv_add_noprev" | "gate_norm_conv_add_v2" | "gate_norm_conv_add_v2_write"
    hc: int
    hidden: int
    eps_bits: int
    state_len: int
    k_size: int
    dilation: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class QsaSpec:
    elem_t: str
    tgs: int
    topk: int
    digits: int
    items_thr: int
    gqa: int
    ch: int
    ns: int
    blk_kv: bool
    k_mode: int
    v1_source: str
    v1_header_define: str
    v1_defines: str


@dataclass(frozen=True)
class RouterSoftmaxSpec:
    gate_k: int  # 0 for plain softmax (L29), GK (2048) for softmax_gate (L12)
    tout: str
    ne: int
    nk: int
    tg: int
    norm: bool
    has_gate: bool


@dataclass(frozen=True)
class GdnDecodeReplaySpec:
    st_t: str
    hk: int
    hv: int
    dk: int
    dv: int
    conv_c: int


@dataclass(frozen=True)
class GdnRotAndAbSpec:
    k_dim: int
    hv: int
    rot_t: str
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class GdnNormGateQuantSpec:
    yt: str
    zt: str
    nt: str
    hv: int
    z_off: int
    z_stride: int
    eps_bits: int
    rows_per_sg: int
    ngq_fast: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class GdnWyPrepSpec:
    in_t: str
    a_log_t: str
    hk: int
    hv: int
    qkv_stride: int
    qkv_off: int
    a_stride: int
    a_off: int
    b_stride: int
    b_off: int
    eps_bits: int
    qk_chunk: int
    has_conv_init: bool
    wy_step2_nax: int
    v1_kernel_name: str
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class GdnWyStateOutSpec:
    st_t: str
    out_t: str
    hk: int
    hv: int
    dv_split: int
    serial_nsg: int
    seg_g: int
    s_out_t: bool
    qk_chunk: int
    has_ssm_init: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class GdnDecode1DispStridedSpec:
    st_t: str
    hk: int
    hv: int
    dk: int
    dv: int
    conv_c: int
    tl: int
    qs_stride: int
    linear: int
    z_off: int
    z_stride: int
    eps_bits: int
    ab_stride: int
    a_off: int
    b_off: int
    v1_kernel_name: str
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class HcL1FastSpec:
    hc: int
    hidden: int
    n_down: int
    bm: int
    nsg: int
    eps_bits: int
    with_write: bool
    with_inj: bool
    fast3: int
    row_par: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class HcL2U2vSpec:
    hc: int
    hidden: int
    bm: int
    nsg: int
    up_jhs: int
    u2v_mode: int
    with_inj: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class HcPrefillDownSpec:
    hc: int
    hidden: int
    bm: int
    nsg: int
    mt_down: int
    eps_bits: int
    with_write: bool
    with_inj: bool
    split_k: int
    mega_fast: int
    mega_1pass: int
    mega_swz_sk: int
    part_f16: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class HcSiluQuantRfPartSpec:
    with_inj: bool
    part_f16: bool
    hc5_fast: bool
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class HcUpMixPrefillFromHSpec:
    hc: int
    hidden: int
    bm: int
    bn: int
    nsg: int
    up_v2: int
    q_use_htile: int
    q_ot_rows: int
    hc6_swz: int
    hc6_swz_w_ovr: int
    up_fast: int
    mt_up: int
    up_exp2: int
    up_vec4: int
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class DenseFoldSpec:
    bm: int
    bn: int
    nsg: int
    swz: int
    order2d: bool
    split: int
    fb: int
    n_dim: int
    k_dim: int
    out_t: str
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class DenseNarrowSpec:
    bm: int
    bn: int
    nsg: int
    xs_blk_major: bool
    out_t: str
    v1_source: str
    v1_defines: str


@dataclass(frozen=True)
class QuantRotSpec:
    kind: str  # "hint8_rot", "quant_b256_r1", "quant_b256_fast", "quant_smallm_b256", "quant_moe_rot256_fast2"
    out_dtype: str  # "bfloat16", "float16", "float32", or "int8"
    k_tpl: int  # template K / INTER (0 if dynamic)
    v1_source: str
    v1_defines: str
    v1_needs_sign_lut: bool


@dataclass(frozen=True)
class CoopB256Spec:
    kind: str  # "stage1", "stage1_splitw", "stage2_bm32", "stage2_bm64"
    bm_t: int
    e_half: int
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
    swiglu_rot: SwigluRotSpec | None
    sum_topk: SumTopkSpec | None
    group_small_m: GroupSmallMSpec | None
    group_small_m_hybrid: GroupSmallMHybridSpec | None
    rot_router_gate: RotRouterGateSpec | None
    prefill_router_i8: PrefillRouterI8Spec | None
    route_b256: RouteB256Spec | None
    route_par: RouteParSpec | None
    det5_build_table: Det5BuildTableSpec | None
    det5_fin: Det5FinSpec | None
    qsa: QsaSpec | None
    router_softmax: RouterSoftmaxSpec | None
    gdn_decode_replay: GdnDecodeReplaySpec | None
    gdn_decode_1disp_strided: GdnDecode1DispStridedSpec | None
    gdn_rot_and_ab: GdnRotAndAbSpec | None
    gdn_norm_gate_quant: GdnNormGateQuantSpec | None
    gdn_wy_prep: GdnWyPrepSpec | None
    gdn_wy_state_out: GdnWyStateOutSpec | None
    hc_l1_fast: HcL1FastSpec | None
    hc_l2_u2v: HcL2U2vSpec | None
    hc_prefill_down: HcPrefillDownSpec | None
    hc_silu_quant_rf_part: HcSiluQuantRfPartSpec | None
    hc_up_mix_prefill_from_h: HcUpMixPrefillFromHSpec | None
    dense_i8_fold: DenseFoldSpec | None
    dense_i8_narrow: DenseNarrowSpec | None
    shapes: tuple[RecordedShape, ...]
    shape_count_remainder: int
    v2_graph: str | None
    quant_rot: QuantRotSpec | None = None
    coop_b256: CoopB256Spec | None = None
    hint4l_decode: Hint4lDecodeSpec | None = None
    qk_norm_rope_256: QkNormRope256Spec | None = None
    ple_layer2: PleLayer2Spec | None = None


@dataclass(frozen=True)
class V1ZigRules:
    nsg_fmt: str
    nsg_args: tuple[str, ...]
    nsg_step_multi3: int
    nsg_step_single: int
    nsg_default_rpt: int
    nsg_default_pair: int
    nsg_default_smem_x: int
    fast_fmt: str
    fast_args: tuple[str, ...]
    fast_nsg_by_mode: dict[int, int]
    fast_rpt_by_mode: dict[int, int]
    fast_pair_by_mode: dict[int, int]
    fast_smem_x_by_mode: dict[int, int]


def parse_v1_zig_rules_texts(
    zig_src: str,
    metal_src: str,
    v1_zig_label: str = "src/w8a8/hint8_gemv.zig",
    v1_metal_label: str = "src/w8a8/hint8_gemv.metal",
) -> V1ZigRules:
    """Parse `gemvKernel` and `gemvFastKernel` rules (format strings, exact argument order,
    step values, and fast-mode tables) directly from `src/w8a8/hint8_gemv.zig`, plus `#ifndef`
    defaults (`GEMV_RPT`, `GEMV_PAIR`, `GEMV_SMEM_X`) directly from `src/w8a8/hint8_gemv.metal`.
    Independent of `GemvSpec`, so define verification is non-circular.
    """
    m_nsg_fn = re.search(r"fn gemvKernel\b.*?\n\}", zig_src, re.S)
    if not m_nsg_fn:
        raise ValueError(f"Could not locate `fn gemvKernel` in {v1_zig_label}")
    nsg_body = m_nsg_fn.group(0)
    m_nsg_step = re.search(
        r"const step\s*:\s*u8\s*=\s*if\s*\(multi3\)\s*(\d+)\s*else\s*(\d+)\s*;",
        nsg_body,
    )
    if not m_nsg_step:
        raise ValueError(f"Could not extract `const step` from gemvKernel in {v1_zig_label}")
    nsg_step_multi3 = int(m_nsg_step.group(1))
    nsg_step_single = int(m_nsg_step.group(2))
    m_nsg_call = re.search(
        r'std\.fmt\.bufPrint\(\s*&def_buf,\s*"(#define HINT8_STEP \{d\}[^"]+)",\s*\.\{\s*([^}]+?)\s*\},?\s*\)',
        nsg_body,
        re.S,
    )
    if not m_nsg_call:
        raise ValueError(f"Could not extract nsg define format + args from {v1_zig_label}")
    nsg_fmt = m_nsg_call.group(1).replace("\\n", "\n")
    nsg_args = tuple(a.strip() for a in m_nsg_call.group(2).split(",") if a.strip())

    def parse_metal_ifndef_default(macro: str) -> int:
        m = re.search(rf"#ifndef\s+{macro}\s*\n\s*#define\s+{macro}\s+(\d+)\s*\n\s*#endif", metal_src)
        if not m:
            raise ValueError(f"Could not parse `#ifndef {macro}` default in {v1_metal_label}")
        return int(m.group(1))

    nsg_default_rpt = parse_metal_ifndef_default("GEMV_RPT")
    nsg_default_pair = parse_metal_ifndef_default("GEMV_PAIR")
    nsg_default_smem_x = parse_metal_ifndef_default("GEMV_SMEM_X")

    m_fast_fn = re.search(r"fn gemvFastKernel\b.*?\n\}", zig_src, re.S)
    if not m_fast_fn:
        raise ValueError(f"Could not locate `fn gemvFastKernel` in {v1_zig_label}")
    fast_body = m_fast_fn.group(0)
    m_fast_call = re.search(
        r'std\.fmt\.bufPrint\(\s*&def_buf,\s*"(#define HINT8_STEP 2[^"]+)",\s*\.\{\s*([^}]+?)\s*\},?\s*\)',
        fast_body,
        re.S,
    )
    if not m_fast_call:
        raise ValueError(f"Could not extract fast define format + args from {v1_zig_label}")
    fast_fmt = m_fast_call.group(1).replace("\\n", "\n")
    fast_args = tuple(a.strip() for a in m_fast_call.group(2).split(",") if a.strip())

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
        raise ValueError(f"Could not parse fast_mode define tables from {v1_zig_label}")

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
        nsg_args=nsg_args,
        nsg_step_multi3=nsg_step_multi3,
        nsg_step_single=nsg_step_single,
        nsg_default_rpt=nsg_default_rpt,
        nsg_default_pair=nsg_default_pair,
        nsg_default_smem_x=nsg_default_smem_x,
        fast_fmt=fast_fmt,
        fast_args=fast_args,
        fast_nsg_by_mode=fast_nsg,
        fast_rpt_by_mode=fast_rpt,
        fast_pair_by_mode=fast_pair,
        fast_smem_x_by_mode=fast_smem_x,
    )


def parse_v1_zig_rules(v1_zig_path: pathlib.Path, v1_metal_path: pathlib.Path) -> V1ZigRules:
    return parse_v1_zig_rules_texts(
        v1_zig_path.read_text(encoding="utf-8"),
        v1_metal_path.read_text(encoding="utf-8"),
        str(v1_zig_path),
        str(v1_metal_path),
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


def derive_swiglu_rot_spec(base: str, tmpl: dict[str, str]) -> SwigluRotSpec:
    if base not in SWIGLU_ROT_BASES:
        raise ValueError(f"Unknown swiglu_rot base_name: {base}")
    return SwigluRotSpec(
        inter=int(tmpl["INTER"]),
        in_t=tmpl["IN_T"],
        ot=tmpl["OT"],
        has_dep=(base == "hint8_moe_swiglu_rot_dep"),
        v1_source="src/w8a8/hint8_moe_fused.metal",
        v1_defines="#define FUSED_MOE_MODE 6\n",
    )


def derive_sum_topk_spec(base: str, tmpl: dict[str, str]) -> SumTopkSpec:
    if base not in SUM_TOPK_SHARED_BASES:
        raise ValueError(f"Unknown moe_sum_topk_shared base_name: {base}")
    k_out = int(tmpl["K_OUT"])
    topk = int(tmpl["TOPK"])
    in_t = tmpl["IN_T"]
    sh_t = tmpl["SH_T"]
    gt_t = tmpl["GT_T"]
    out_t = tmpl["T"]
    use_inv = "_inv_" in base
    has_dep = "_dep_" in base
    defines = "#define FUSED_MOE_MODE 43\n"
    if use_inv:
        defines += "#define USE_INV_PAIR 1\n"
    defines += "#define SUM_TOPK_VEC8 1\n"
    return SumTopkSpec(
        k_out=k_out,
        topk=topk,
        in_t=in_t,
        sh_t=sh_t,
        gt_t=gt_t,
        out_t=out_t,
        use_inv_pair=use_inv,
        has_dep=has_dep,
        v1_source="src/w8a8/hint8_moe_fused.metal",
        v1_defines=defines,
    )


def derive_group_small_m_spec(base: str, tmpl: dict[str, str]) -> GroupSmallMSpec:
    if base != GROUP_SMALL_M_BASE:
        raise ValueError(f"Unknown group_small_m base_name: {base}")
    return GroupSmallMSpec(
        e_cnt=int(tmpl["E"]),
        sort_desc=True,
        v1_source="src/w8a8/hint8_moe_fused.metal",
        v1_defines="#define FUSED_MOE_MODE 11\n#define SORT_DESC 1\n#include <metal_atomic>\n",
    )


def derive_group_small_m_hybrid_spec(base: str, tmpl: dict[str, str]) -> GroupSmallMHybridSpec:
    if base != GROUP_SMALL_M_HYBRID_BASE:
        raise ValueError(f"Unknown group_small_m_hybrid base_name: {base}")
    return GroupSmallMHybridSpec(
        e_cnt=int(tmpl["E"]),
        t_hot=int(tmpl["T_HOT"]),
        v1_source="src/hint4l/moe.metal",
        v1_defines="#define HINT4_MOE_MODE 23\n#define EMIT_INV 1\n#define EMIT_HOT 1\n#include <metal_atomic>\n",
    )


def derive_rot_router_gate_spec(base: str, tmpl: dict[str, str]) -> RotRouterGateSpec:
    if base != ROT_ROUTER_GATE_BASE:
        raise ValueError(f"Unknown rot_router_gate base_name: {base}")
    return RotRouterGateSpec(
        k_dim=int(tmpl["K"]),
        e_cnt=int(tmpl["E"]),
        xt=tmpl["XT"],
        v1_source="src/w8a8/hint8_moe_fused.metal",
        v1_defines="#define FUSED_MOE_MODE 17\n",
    )


def derive_prefill_router_i8_spec(base: str, tmpl: dict[str, str]) -> PrefillRouterI8Spec:
    if base == "tnx_moe_router_topk_gate_prefill_i8":
        return PrefillRouterI8Spec(
            kind="fused",
            tout=tmpl["TOUT"],
            k_dim=int(tmpl["K"]),
            e_cnt=int(tmpl["E"]),
            nk=int(tmpl["NK"]),
            bm_t=int(tmpl["BM_T"]),
            bn_t=0,
            nsg_t=int(tmpl["NSG_T"]),
            split_k=0,
            needs_mpp=True,
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 35\n",
        )
    if base == "tnx_moe_router_splitn_gemm_i8":
        return PrefillRouterI8Spec(
            kind="splitn_gemm",
            tout="float32",
            k_dim=int(tmpl["K"]),
            e_cnt=int(tmpl["E"]),
            nk=0,
            bm_t=int(tmpl["BM_T"]),
            bn_t=int(tmpl["BN_T"]),
            nsg_t=int(tmpl["NSG_T"]),
            split_k=int(tmpl["SPLIT_K"]),
            needs_mpp=True,
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 51\n",
        )
    if base == "tnx_moe_router_splitn_softmax_i8":
        return PrefillRouterI8Spec(
            kind="splitn_softmax",
            tout=tmpl["TOUT"],
            k_dim=int(tmpl["K"]),
            e_cnt=int(tmpl["E"]),
            nk=int(tmpl["NK"]),
            bm_t=0,
            bn_t=0,
            nsg_t=0,
            split_k=int(tmpl["SPLIT_K"]),
            needs_mpp=False,
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 52\n",
        )
    raise ValueError(f"Unknown prefill_router_i8 base_name: {base}")


def derive_route_b256_spec(base: str, tmpl: dict[str, str]) -> RouteB256Spec:
    if base == "hint8_moe_route_tiles_b256":
        return RouteB256Spec(
            stage="tiles",
            e_cnt=int(tmpl["E"]),
            topk=int(tmpl["TOPK"]),
            bm=int(tmpl["BM"]),
            ntg=1,
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 7\n#include <metal_atomic>\n",
        )
    if base == "hint8_moe_route_hist_b256":
        return RouteB256Spec(
            stage="hist",
            e_cnt=int(tmpl["E"]),
            topk=0,
            bm=0,
            ntg=int(tmpl["NTG"]),
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 8\n#include <metal_atomic>\n",
        )
    if base == "hint8_moe_route_scan_b256":
        return RouteB256Spec(
            stage="scan",
            e_cnt=int(tmpl["E"]),
            topk=0,
            bm=int(tmpl["BM"]),
            ntg=int(tmpl["NTG"]),
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 9\n",
        )
    if base == "hint8_moe_route_scatter_b256":
        return RouteB256Spec(
            stage="scatter",
            e_cnt=int(tmpl["E"]),
            topk=int(tmpl["TOPK"]),
            bm=0,
            ntg=int(tmpl["NTG"]),
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 10\n#include <metal_atomic>\n",
        )
    raise ValueError(f"Unknown route_b256 base_name: {base}")


def derive_route_par_spec(base: str, tmpl: dict[str, str]) -> RouteParSpec:
    if base == "hint4l_moe_route_par_fast_inv":
        return RouteParSpec(
            stage="fast_inv",
            e_cnt=int(tmpl["E"]),
            tile_bm=int(tmpl["TILE_BM"]),
            topk=int(tmpl["TOPK"]),
            hot_min_m=int(tmpl["HOT_MIN_M"]),
            v1_source="src/hint4l/moe.metal",
            v1_defines="#define HINT4_MOE_MODE 39\n#define EMIT_INV_PAIR 1\n#define PAR_SINGLE_PASS 1\n#include <metal_atomic>\n",
        )
    if base == "hint4l_moe_route_par_pass1":
        return RouteParSpec(
            stage="pass1",
            e_cnt=int(tmpl["E"]),
            tile_bm=0,
            topk=0,
            hot_min_m=0,
            v1_source="src/hint4l/moe.metal",
            v1_defines="#define HINT4_MOE_MODE 38\n#include <metal_atomic>\n",
        )
    if base == "hint4l_moe_route_par_pass2_inv":
        return RouteParSpec(
            stage="pass2_inv",
            e_cnt=int(tmpl["E"]),
            tile_bm=int(tmpl["TILE_BM"]),
            topk=int(tmpl["TOPK"]),
            hot_min_m=int(tmpl["HOT_MIN_M"]),
            v1_source="src/hint4l/moe.metal",
            v1_defines="#define HINT4_MOE_MODE 39\n#define EMIT_INV_PAIR 1\n#define PAR_SINGLE_PASS 0\n#include <metal_atomic>\n",
        )
    raise ValueError(f"Unknown route_par base_name: {base}")


def derive_det5_build_table_spec(base: str, sizes: "V2SupportedSizes") -> Det5BuildTableSpec:
    if base != DET5_BUILD_TABLE_BASE:
        raise ValueError(f"Unknown det5_build_table base_name: {base}")
    return Det5BuildTableSpec(
        ht_size=sizes.det5_ht_size,
        max_ovf=sizes.det5_max_ovf,
        bloom_words=sizes.det5_bloom_words,
        v1_source="src/w8a8/hint8_moe_fused.metal",
        v1_defines="#define FUSED_MOE_MODE 46\n#include <metal_atomic>\n",
    )


def derive_det5_fin_spec(base: str, tmpl: dict[str, str]) -> Det5FinSpec:
    if base not in DET5_FIN_BASES:
        raise ValueError(f"Unknown det5_fin base_name: {base}")
    with_shared = base == "hint8_moe_det_i32_fin_det5_shared"
    return Det5FinSpec(
        k_out=int(tmpl["K_OUT"]),
        vec_w=int(tmpl["VEC_W"]),
        out_t=tmpl["OUT_T"],
        sh_t=tmpl["SH_T"] if with_shared else "none",
        with_shared=with_shared,
        v1_source="src/w8a8/hint8_moe_fused.metal",
        v1_defines=(
            "#define FUSED_MOE_MODE 45\n"
            "#define DET_I32_MODE 5\n"
            f"#define WITH_SHARED {1 if with_shared else 0}\n"
        ),
    )


def derive_qsa_spec(base: str, tmpl: dict[str, str]) -> QsaSpec:
    if base == "tnx_qsa_prep_idx_q":
        return QsaSpec(
            elem_t=tmpl["QNORM_T"], tgs=128, topk=0, digits=0, items_thr=0,
            gqa=0, ch=0, ns=0, blk_kv=False, k_mode=19,
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 19\n",
        )
    if base == "tnx_qsa_kvstats_part":
        return QsaSpec(
            elem_t=tmpl["T"], tgs=256, topk=0, digits=0, items_thr=0,
            gqa=0, ch=0, ns=0, blk_kv=False, k_mode=22,
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 22\n",
        )
    if base == "tnx_qsa_kvstats_merge":
        return QsaSpec(
            elem_t="float32", tgs=256, topk=0, digits=0, items_thr=0,
            gqa=0, ch=0, ns=0, blk_kv=False, k_mode=23,
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 23\n",
        )
    if base == "tnx_qsa_kvprep_256":
        return QsaSpec(
            elem_t=tmpl["T"], tgs=256, topk=0, digits=0, items_thr=0,
            gqa=0, ch=0, ns=0, blk_kv=(int(tmpl["BLK_KV"]) != 0), k_mode=24,
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 24\n",
        )
    if base == "tnx_qsa_score_i8":
        return QsaSpec(
            elem_t=tmpl["OUT_T"], tgs=int(tmpl["NSGVAL"]) * 32, topk=0, digits=0, items_thr=0,
            gqa=0, ch=0, ns=0, blk_kv=False, k_mode=int(tmpl["K12_MODE"]),
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_NAX\n",
            v1_defines="#define QSA_KERNEL 12\n",
        )
    if base == "tnx_qsa_select_packed":
        return QsaSpec(
            elem_t=tmpl["T"], tgs=int(tmpl["TGS"]), topk=int(tmpl["K"]),
            digits=int(tmpl["DIGITS"]), items_thr=int(tmpl["ITEMS_THR"]),
            gqa=0, ch=0, ns=0, blk_kv=False, k_mode=int(tmpl["K2_FAST"]),
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 2\n#define QSA_SELECT_PACKED 1\n",
        )
    if base == "tnx_qsa_prefill_nax_i8_paired":
        return QsaSpec(
            elem_t=tmpl["T"], tgs=128, topk=int(tmpl["TOPK_CAP"]), digits=0, items_thr=0,
            gqa=int(tmpl["GQA"]), ch=0, ns=0, blk_kv=(int(tmpl["BLK_KV_VEC"]) == 0),
            k_mode=int(tmpl["K21_MODE"]),
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_NAX\n",
            v1_defines="#define QSA_KERNEL 21\n",
        )
    if base == "tnx_qsa_decode_parts":
        return QsaSpec(
            elem_t=tmpl["T"], tgs=256, topk=0, digits=0, items_thr=0,
            gqa=int(tmpl["GQA"]), ch=int(tmpl["CH"]), ns=0, blk_kv=False,
            k_mode=int(tmpl["RATIO_DIV_CH"]),
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 7\n",
        )
    if base == "tnx_qsa_decode_merge":
        return QsaSpec(
            elem_t=tmpl["T"], tgs=256, topk=0, digits=0, items_thr=0,
            gqa=0, ch=0, ns=int(tmpl["NS"]), blk_kv=False, k_mode=8,
            v1_source="src/attention/qsa.metal",
            v1_header_define="#define QSA_HEADER_STD\n",
            v1_defines="#define QSA_KERNEL 8\n",
        )
    raise ValueError(f"Unknown QSA base_name: {base}")


def derive_router_softmax_spec(base: str, tmpl: dict[str, str]) -> RouterSoftmaxSpec:
    has_gate = base == ROUTER_SOFTMAX_GATE_BASE
    if base not in (ROUTER_SOFTMAX_BASE, ROUTER_SOFTMAX_GATE_BASE):
        raise ValueError(f"Unknown router_softmax base_name: {base}")
    return RouterSoftmaxSpec(
        gate_k=int(tmpl["GK"]) if has_gate else 0,
        tout=tmpl["TOUT"],
        ne=int(tmpl["NE"]),
        nk=int(tmpl["NK"]),
        tg=int(tmpl["TG"]),
        norm=(int(tmpl["NORM"]) != 0),
        has_gate=has_gate,
    )


def derive_gdn_decode_replay_spec(tmpl: dict[str, str]) -> GdnDecodeReplaySpec:
    return GdnDecodeReplaySpec(
        st_t=tmpl["StT"],
        hk=int(tmpl["HK"]),
        hv=int(tmpl["HV"]),
        dk=int(tmpl["DK"]),
        dv=int(tmpl["DV"]),
        conv_c=int(tmpl["C"]),
    )


def derive_gdn_rot_and_ab_spec(tmpl: dict[str, str]) -> GdnRotAndAbSpec:
    return GdnRotAndAbSpec(
        k_dim=int(tmpl["K"]),
        hv=int(tmpl["HV"]),
        rot_t=tmpl["ROT_T"],
        v1_source="src/qwen4/epilogue.metal",
        v1_defines="#define EPI_MODE 5\n",
    )


def derive_gdn_ngq_spec(tmpl: dict[str, str]) -> GdnNormGateQuantSpec:
    return GdnNormGateQuantSpec(
        yt=tmpl["YT"],
        zt=tmpl["ZT"],
        nt=tmpl["NT"],
        hv=int(tmpl["HV"]),
        z_off=int(tmpl["Z_OFF"]),
        z_stride=int(tmpl["Z_STRIDE"]),
        eps_bits=int(tmpl["EPS_BITS"]),
        rows_per_sg=int(tmpl["ROWS_PER_SG"]),
        ngq_fast=int(tmpl["NGQ_FAST"]),
        v1_source="src/qwen4/epilogue.metal",
        v1_defines="#define EPI_MODE 3\n",
    )


def derive_gdn_wy_prep_spec(pipeline: str) -> GdnWyPrepSpec:
    m = GDN_WY_PREP_V6_PIPE_RE.match(pipeline)
    if not m:
        raise ValueError(f"Malformed wy_prep_prework_fused_v6 pipeline name: {pipeline}")
    in_tok = m.group(1)
    in_t = "bfloat16" if in_tok == "bfloat16_t" else "float32"
    hk, hv, qkv_s, qkv_o, a_s, a_o, b_s, b_o, eps_bits, qk_c, has_ci, step2 = (
        int(m.group(i)) for i in range(2, 14)
    )
    suffix = m.group(14)
    # Input types in order: qkv, conv_state (c if dummy), conv_w, a_in, b_in, A_log, dt_bias, ...
    # Parse token #5 (0-based) for A_log dtype.
    toks = re.findall(r"(?:bfloat16_t|float)(?:c|s)?", suffix)
    if len(toks) < 6:
        raise ValueError(f"Could not parse A_log dtype from wy_prep_v6 suffix '{suffix}'")
    a_log_tok = toks[5]
    a_log_t = "float32" if a_log_tok.startswith("float") else "bfloat16"
    return GdnWyPrepSpec(
        in_t=in_t,
        a_log_t=a_log_t,
        hk=hk,
        hv=hv,
        qkv_stride=qkv_s,
        qkv_off=qkv_o,
        a_stride=a_s,
        a_off=a_o,
        b_stride=b_s,
        b_off=b_o,
        eps_bits=eps_bits,
        qk_chunk=qk_c,
        has_conv_init=(has_ci != 0),
        wy_step2_nax=step2,
        v1_kernel_name="tnx_gdn_wy_prep_prework_fused_v6",
        v1_source="src/qwen4/gdn_chunk.metal",
        v1_defines="#define WY_KERNEL 1\n#define PREWORK 1\n#define WY_PREP_NAX 1\n#define WY_FAST 1\n#define WY_V6 1\n",
    )


def derive_gdn_wy_state_out_spec(tmpl: dict[str, str]) -> GdnWyStateOutSpec:
    return GdnWyStateOutSpec(
        st_t=tmpl["StT"],
        out_t=tmpl["OutT"],
        hk=int(tmpl["HK"]),
        hv=int(tmpl["HV"]),
        dv_split=int(tmpl["DV_SPLIT"]),
        serial_nsg=int(tmpl["SERIAL_NSG"]),
        seg_g=int(tmpl["SEG_G"]),
        s_out_t=(int(tmpl["S_OUT_T"]) != 0),
        qk_chunk=int(tmpl["QK_CHUNK"]),
        has_ssm_init=(int(tmpl["HAS_SSM_INIT"]) != 0),
        v1_source="src/qwen4/gdn_chunk.metal",
        v1_defines="#define WY_KERNEL 2\n#define WY_FAST 1\n#define WY_V6 1\n#define WY_DV8_SMEM 1\n",
    )


def derive_gdn_decode_1disp_strided_spec(pipeline: str) -> GdnDecode1DispStridedSpec:
    m = GDN_DECODE_1DISP_STRIDED_PIPE_RE.match(pipeline)
    if not m:
        raise ValueError(f"Malformed gdn_decode_1disp_strided pipeline name: {pipeline}")
    st_t = "bfloat16" if m.group(2) == "bfloat16_t" else "float32"
    hk, hv, dk, dv, conv_c, tl, qs_stride, linear, z_off, z_stride, eps_bits, ab_stride, a_off, b_off = (
        int(m.group(i)) for i in range(6, 20)
    )
    return GdnDecode1DispStridedSpec(
        st_t=st_t,
        hk=hk,
        hv=hv,
        dk=dk,
        dv=dv,
        conv_c=conv_c,
        tl=tl,
        qs_stride=qs_stride,
        linear=linear,
        z_off=z_off,
        z_stride=z_stride,
        eps_bits=eps_bits,
        ab_stride=ab_stride,
        a_off=a_off,
        b_off=b_off,
        v1_kernel_name="tnx_gdn_decode_1disp_strided",
        v1_source="src/qwen4/epilogue.metal",
        v1_defines="#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 1\n",
    )


def derive_hc_l1_fast_spec(base: str, tmpl: dict[str, str]) -> HcL1FastSpec:
    with_write = base == "tnx_hc_l1_fast_write"
    return HcL1FastSpec(
        hc=int(tmpl["HC"]),
        hidden=int(tmpl["HIDDEN"]),
        n_down=int(tmpl["N_DOWN"]),
        bm=int(tmpl["BM"]),
        nsg=int(tmpl["NSG"]),
        eps_bits=int(tmpl["EPS_BITS"]),
        with_write=with_write,
        with_inj=(int(tmpl["WITH_INJ"]) != 0),
        fast3=int(tmpl["FAST3"]),
        row_par=(int(tmpl["ROW_PAR"]) != 0),
        v1_source="src/qwen4/hc.metal",
        v1_defines=f"#define HC_MODE 18\n#define HC_WITH_WRITE {1 if with_write else 0}\n",
    )


def derive_hc_l2_u2v_spec(base: str, tmpl: dict[str, str]) -> HcL2U2vSpec:
    with_inj = base == "tnx_hc_silu_rot_up_mix2_u2v_inj"
    return HcL2U2vSpec(
        hc=int(tmpl["HC"]),
        hidden=int(tmpl["HIDDEN"]),
        bm=int(tmpl["BM"]),
        nsg=int(tmpl["NSG"]),
        up_jhs=int(tmpl["UP_JHS"]),
        u2v_mode=int(tmpl["U2V_MODE"]),
        with_inj=with_inj,
        v1_source="src/qwen4/hc.metal",
        v1_defines=(
            f"#define HC_MODE 17\n"
            f"#define HC_SUM_PARTIALS 1\n"
            f"#define HC_WITH_INJ_REDUCE {1 if with_inj else 0}\n"
        ),
    )


def derive_hc_prefill_down_spec(base: str, tmpl: dict[str, str]) -> HcPrefillDownSpec:
    with_write = "_write_" in base
    with_inj = int(tmpl["WITH_INJ"]) != 0
    return HcPrefillDownSpec(
        hc=int(tmpl["HC"]),
        hidden=int(tmpl["HIDDEN"]),
        bm=int(tmpl["BM"]),
        nsg=int(tmpl["NSG"]),
        mt_down=int(tmpl["MT_DOWN"]),
        eps_bits=int(tmpl["EPS_BITS"]),
        with_write=with_write,
        with_inj=with_inj,
        split_k=int(tmpl["SPLIT_K"]),
        mega_fast=int(tmpl["MEGA_FAST"]),
        mega_1pass=int(tmpl["MEGA_1PASS"]),
        mega_swz_sk=int(tmpl["MEGA_SWZ_SK"]),
        part_f16=True,
        v1_source="src/qwen4/hc.metal",
        v1_defines=(
            f"#define MEGA_REGH 0\n"
            f"#define HC_MODE 15\n"
            f"#define HC_WITH_WRITE {1 if with_write else 0}\n"
            f"#define SPLIT_K_PART 1\n"
            f"#define HC_WITH_INJ {1 if with_inj else 0}\n"
            f"#define PART_F16 1\n"
            f"#define HC15_DB2 0\n"
        ),
    )


def derive_hc_silu_quant_rf_part_spec(base: str) -> HcSiluQuantRfPartSpec:
    if base != HC_SILU_QUANT_RF_PART_BASE:
        raise ValueError(f"Unknown HC silu_quant_rf_part base_name: {base}")
    return HcSiluQuantRfPartSpec(
        with_inj=True,
        part_f16=True,
        hc5_fast=False,
        v1_source="src/qwen4/hc.metal",
        v1_defines=(
            "#define HC_MODE 5\n"
            "#define HC_SUM_PARTIALS 1\n"
            "#define HC_WITH_INJ_PART 1\n"
            "#define PART_F16 1\n"
            "#define HC5_FAST 0\n"
        ),
    )


def derive_hc_up_mix_prefill_from_h_spec(tmpl: dict[str, str]) -> HcUpMixPrefillFromHSpec:
    return HcUpMixPrefillFromHSpec(
        hc=int(tmpl["HC"]),
        hidden=int(tmpl["HIDDEN"]),
        bm=int(tmpl["BM"]),
        bn=int(tmpl["BN"]),
        nsg=int(tmpl["NSG"]),
        up_v2=int(tmpl["UP_V2"]),
        q_use_htile=int(tmpl["Q_USE_HTILE"]),
        q_ot_rows=int(tmpl["Q_OT_ROWS"]),
        hc6_swz=int(tmpl["HC6_SWZ"]),
        hc6_swz_w_ovr=int(tmpl["HC6_SWZ_W_OVR"]),
        up_fast=int(tmpl["UP_FAST"]),
        mt_up=int(tmpl["MT_UP"]),
        up_exp2=int(tmpl["UP_EXP2"]),
        up_vec4=int(tmpl["UP_VEC4"]),
        v1_source="src/qwen4/hc.metal",
        v1_defines="#define HC_MODE 6\n#define FROM_H 1\n",
    )


def derive_dense_fold_spec(base: str, tmpl: dict[str, str]) -> DenseFoldSpec:
    m = DENSE_FOLD_BASE_RE.match(base)
    if not m:
        raise ValueError(f"Unknown dense_i8_fold base_name: {base}")
    bm, bn, nsg, swz = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    order2d = m.group(5) is not None
    split, fb = int(m.group(6)), int(m.group(7))
    v1_defs = (
        f"#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n"
        f"#define BM {bm}\n#define BN {bn}\n#define NSG {nsg}\n#define BK 64\n"
        f"#define SWZ {swz}\n#define ORDER2D {1 if order2d else 0}\n#define SPLIT {split}\n"
        f"#define FB {fb}\n#define WROW 0\n#define MODE2_PIPE 0\n#define NO_DEAD_TG 0\n"
    )
    return DenseFoldSpec(
        bm=bm,
        bn=bn,
        nsg=nsg,
        swz=swz,
        order2d=order2d,
        split=split,
        fb=fb,
        n_dim=int(tmpl["N"]),
        k_dim=int(tmpl["K"]),
        out_t=tmpl["T"],
        v1_source="src/kernels/gemm.metal",
        v1_defines=v1_defs,
    )


def derive_dense_narrow_spec(base: str, tmpl: dict[str, str]) -> DenseNarrowSpec:
    m = DENSE_NARROW_BASE_RE.match(base)
    if not m:
        raise ValueError(f"Unknown dense_i8_narrow base_name: {base}")
    xs_blk_major = m.group(1) == "xsmaj"
    bn, nsg = int(m.group(2)), int(m.group(3))
    xs_def = "#define XS_BLK_MAJOR 1\n" if xs_blk_major else ""
    v1_defs = (
        f"#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n"
        f"{xs_def}#define BN {bn}\n#define NSG {nsg}\n"
    )
    return DenseNarrowSpec(
        bm=16,
        bn=bn,
        nsg=nsg,
        xs_blk_major=xs_blk_major,
        out_t=tmpl["T"],
        v1_source="src/w8a8/hint8_decode_narrow.metal",
        v1_defines=v1_defs,
    )


@dataclass(frozen=True)
class V2SupportedSizes:
    max_compiled_bm: int
    supported_inter: int
    supported_k_out: int
    supported_experts: int
    supported_topk: int
    route_small_m_max_pairs: int
    route_hybrid_max_pairs: int
    route_hybrid_t_hot: int
    router_max_m: int
    prefill_router_topk: int
    prefill_router_bm: int
    prefill_router_nsg: int
    prefill_router_splitn_bn: int
    prefill_router_splitn_nsg: int
    prefill_router_splitn_max_m: int
    route_b256_bm: int
    route_b256_ntg: int
    route_b256_single_tg_max_pairs: int
    route_par_tile_bm: int
    route_par_hot_min_m: int
    route_par_fast_max_pairs: int
    route_par_max_pairs: int
    det5_ht_size: int
    det5_max_ovf: int
    det5_bloom_words: int
    det5_max_probe: int
    det5_hash_mul: int
    det5_k_out: int
    det5_vec_w: int
    det5_max_m: int
    qsa_idx_heads: int
    qsa_idx_dim: int
    qsa_head_dim: int
    qsa_gqa_served: int
    qsa_ratio_served: int
    qsa_decode_ch: int
    qsa_decode_ns_64: int
    qsa_decode_ns_65: int
    qsa_prefill_topk_cap: int
    qsa_prefill_cap_r: int
    gdn_hk: int
    gdn_hv: int
    gdn_dk: int
    gdn_dv: int
    gdn_conv_c: int
    gdn_conv_taps: int
    gdn_conv_state_rows: int
    gdn_chunk_bt: int
    gdn_rot_k: int
    gdn_rot_max_m: int
    gdn_fwht_block: int
    gdn_z_off: int
    gdn_z_stride: int
    gdn_eps_bits: int
    gdn_qkv_stride: int
    gdn_qkv_off: int
    gdn_ab_stride: int
    gdn_a_off: int
    gdn_b_off: int
    gdn_dv_split: int
    gdn_serial_nsg: int
    gdn_seg_g: int
    hc_count: int
    hc_hidden: int
    hc_n_down: int
    hc_eps_bits: int
    hc_l1_nsg: int
    hc_l2_nsg: int
    hc_l2_max_bm: int
    hc_prefill_bm: int
    hc_prefill_down_nsg: int
    hc_prefill_split_k: int
    hc_prefill_up_nsg: int


def read_v2_supported_sizes(
    graphs_zig_path: pathlib.Path,
    qsa_graphs_zig_path: pathlib.Path,
    gdn_graphs_zig_path: pathlib.Path,
    hc_graphs_zig_path: pathlib.Path,
) -> V2SupportedSizes:
    """Single-owner reader: extracts all compiled v2 sizes directly from
    `groups/{nax_int8,qsa,gdn,hc}/src/graphs.zig` so zero size literals are duplicated."""
    src = graphs_zig_path.read_text(encoding="utf-8")
    qsa_src = qsa_graphs_zig_path.read_text(encoding="utf-8")
    gdn_src = gdn_graphs_zig_path.read_text(encoding="utf-8")
    hc_src = hc_graphs_zig_path.read_text(encoding="utf-8")

    def extract(text: str, path: pathlib.Path, name: str) -> int:
        m = re.search(rf"pub const {name}:\s*u32\s*=\s*(\d+);", text)
        if not m:
            raise ValueError(f"Could not parse `pub const {name}: u32` in {path}")
        return int(m.group(1))

    gdn_hk = extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_HK")
    gdn_hv = extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_HV")
    gdn_dk = extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_DK")
    gdn_dv = extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_DV")
    if "pub const SUPPORTED_CONV_DIM: u32 = (2 * SUPPORTED_HK + SUPPORTED_HV) * SUPPORTED_DK;" not in gdn_src:
        raise ValueError(f"Could not verify SUPPORTED_CONV_DIM formula in {gdn_graphs_zig_path}")

    return V2SupportedSizes(
        max_compiled_bm=extract(src, graphs_zig_path, "MAX_COMPILED_BM"),
        supported_inter=extract(src, graphs_zig_path, "SUPPORTED_INTER"),
        supported_k_out=extract(src, graphs_zig_path, "SUPPORTED_K_OUT"),
        supported_experts=extract(src, graphs_zig_path, "SUPPORTED_EXPERTS"),
        supported_topk=extract(src, graphs_zig_path, "SUPPORTED_TOPK"),
        route_small_m_max_pairs=extract(src, graphs_zig_path, "ROUTE_SMALL_M_MAX_PAIRS"),
        route_hybrid_max_pairs=extract(src, graphs_zig_path, "ROUTE_HYBRID_MAX_PAIRS"),
        route_hybrid_t_hot=extract(src, graphs_zig_path, "ROUTE_HYBRID_T_HOT"),
        router_max_m=extract(src, graphs_zig_path, "ROUTER_MAX_M"),
        prefill_router_topk=extract(src, graphs_zig_path, "PREFILL_ROUTER_TOPK"),
        prefill_router_bm=extract(src, graphs_zig_path, "PREFILL_ROUTER_BM"),
        prefill_router_nsg=extract(src, graphs_zig_path, "PREFILL_ROUTER_NSG"),
        prefill_router_splitn_bn=extract(src, graphs_zig_path, "PREFILL_ROUTER_SPLITN_BN"),
        prefill_router_splitn_nsg=extract(src, graphs_zig_path, "PREFILL_ROUTER_SPLITN_NSG"),
        prefill_router_splitn_max_m=extract(src, graphs_zig_path, "PREFILL_ROUTER_SPLITN_MAX_M"),
        route_b256_bm=extract(src, graphs_zig_path, "ROUTE_B256_BM"),
        route_b256_ntg=extract(src, graphs_zig_path, "ROUTE_B256_NTG"),
        route_b256_single_tg_max_pairs=extract(src, graphs_zig_path, "ROUTE_B256_SINGLE_TG_MAX_PAIRS"),
        route_par_tile_bm=extract(src, graphs_zig_path, "ROUTE_PAR_TILE_BM"),
        route_par_hot_min_m=extract(src, graphs_zig_path, "ROUTE_PAR_HOT_MIN_M"),
        route_par_fast_max_pairs=extract(src, graphs_zig_path, "ROUTE_PAR_FAST_MAX_PAIRS"),
        route_par_max_pairs=extract(src, graphs_zig_path, "ROUTE_PAR_MAX_PAIRS"),
        det5_ht_size=extract(src, graphs_zig_path, "DET5_HT_SIZE"),
        det5_max_ovf=extract(src, graphs_zig_path, "DET5_MAX_OVF"),
        det5_bloom_words=extract(src, graphs_zig_path, "DET5_BLOOM_WORDS"),
        det5_max_probe=extract(src, graphs_zig_path, "DET5_MAX_PROBE"),
        det5_hash_mul=extract(src, graphs_zig_path, "DET5_HASH_MUL"),
        det5_k_out=extract(src, graphs_zig_path, "DET5_K_OUT"),
        det5_vec_w=extract(src, graphs_zig_path, "DET5_VEC_W"),
        det5_max_m=extract(src, graphs_zig_path, "DET5_MAX_M"),
        qsa_idx_heads=extract(qsa_src, qsa_graphs_zig_path, "IDX_HEADS"),
        qsa_idx_dim=extract(qsa_src, qsa_graphs_zig_path, "IDX_DIM"),
        qsa_head_dim=extract(qsa_src, qsa_graphs_zig_path, "HEAD_DIM"),
        qsa_gqa_served=extract(qsa_src, qsa_graphs_zig_path, "GQA_SERVED"),
        qsa_ratio_served=extract(qsa_src, qsa_graphs_zig_path, "RATIO_SERVED"),
        qsa_decode_ch=extract(qsa_src, qsa_graphs_zig_path, "DECODE_CH"),
        qsa_decode_ns_64=extract(qsa_src, qsa_graphs_zig_path, "DECODE_NS_64"),
        qsa_decode_ns_65=extract(qsa_src, qsa_graphs_zig_path, "DECODE_NS_65"),
        qsa_prefill_topk_cap=extract(qsa_src, qsa_graphs_zig_path, "PREFILL_TOPK_CAP"),
        qsa_prefill_cap_r=extract(qsa_src, qsa_graphs_zig_path, "PREFILL_CAP_R"),
        gdn_hk=gdn_hk,
        gdn_hv=gdn_hv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_conv_c=(2 * gdn_hk + gdn_hv) * gdn_dk,
        gdn_conv_taps=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_CONV_TAPS"),
        gdn_conv_state_rows=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_CONV_STATE_ROWS"),
        gdn_chunk_bt=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_CHUNK_BT"),
        gdn_rot_k=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_ROT_K"),
        gdn_rot_max_m=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_ROT_MAX_M"),
        gdn_fwht_block=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_FWHT_BLOCK"),
        gdn_z_off=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_Z_OFF"),
        gdn_z_stride=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_Z_STRIDE"),
        gdn_eps_bits=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_EPS_BITS"),
        gdn_qkv_stride=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_QKV_STRIDE"),
        gdn_qkv_off=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_QKV_OFF"),
        gdn_ab_stride=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_AB_STRIDE"),
        gdn_a_off=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_A_OFF"),
        gdn_b_off=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_B_OFF"),
        gdn_dv_split=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_DV_SPLIT"),
        gdn_serial_nsg=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_SERIAL_NSG"),
        gdn_seg_g=extract(gdn_src, gdn_graphs_zig_path, "SUPPORTED_SEG_G"),
        hc_count=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_HC"),
        hc_hidden=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_HIDDEN"),
        hc_n_down=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_N_DOWN"),
        hc_eps_bits=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_EPS_BITS"),
        hc_l1_nsg=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_L1_NSG"),
        hc_l2_nsg=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_L2_NSG"),
        hc_l2_max_bm=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_L2_MAX_BM"),
        hc_prefill_bm=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_PREFILL_BM"),
        hc_prefill_down_nsg=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_PREFILL_DOWN_NSG"),
        hc_prefill_split_k=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_PREFILL_SPLIT_K"),
        hc_prefill_up_nsg=extract(hc_src, hc_graphs_zig_path, "SUPPORTED_PREFILL_UP_NSG"),
    )


def derive_quant_rot_spec(base: str, tmpl: dict[str, str]) -> QuantRotSpec:
    if base == "tnx_hint8_rot_bf16":
        if int(tmpl["H_BLK"]) != 256 or int(tmpl["INVB"]) != 1031798784:
            raise ValueError(f"Unsupported tnx_hint8_rot_bf16 templates: {tmpl}")
        return QuantRotSpec(
            kind="hint8_rot",
            out_dtype=tmpl["OT"],
            k_tpl=0,
            v1_source="src/w8a8/hint8_gemv.metal",
            v1_defines="#define HINT8_STEP 1\n",
            v1_needs_sign_lut=False,
        )
    if base == "turbonax_quant_bf16":
        if int(tmpl["H"]) != 256 or int(tmpl["B"]) != 256 or int(tmpl["INVB"]) != 1031798784:
            raise ValueError(f"Unsupported turbonax_quant_bf16 templates: {tmpl}")
        return QuantRotSpec(
            kind="quant_b256_r1",
            out_dtype="int8",
            k_tpl=int(tmpl["K"]),
            v1_source="src/w8a8/w8a8_quant.metal",
            v1_defines="",
            v1_needs_sign_lut=False,
        )
    if base == "turbonax_quant_fast_bf16":
        if int(tmpl["H"]) != 256 or int(tmpl["B"]) != 256 or int(tmpl["INVB"]) != 1031798784:
            raise ValueError(f"Unsupported turbonax_quant_fast_bf16 templates: {tmpl}")
        return QuantRotSpec(
            kind="quant_b256_fast",
            out_dtype="int8",
            k_tpl=int(tmpl["K"]),
            v1_source="src/w8a8/w8a8_quant.metal",
            v1_defines="#define QUANT_FAST 1\n",
            v1_needs_sign_lut=False,
        )
    if base == "tnx_quant_smallm_b256f_bf16":
        return QuantRotSpec(
            kind="quant_smallm_b256",
            out_dtype="int8",
            k_tpl=0,
            v1_source="src/w8a8/hint8_nax_narrow.metal",
            v1_defines="#define NARROW_OP 2\n#define IS_BLOCK 1\n#define IN_F32 0\n",
            v1_needs_sign_lut=False,
        )
    if base == "hint8_moe_rot_quant256_fast2":
        if tmpl.get("IN_T") != "bfloat16":
            raise ValueError(f"Unsupported hint8_moe_rot_quant256_fast2 templates: {tmpl}")
        return QuantRotSpec(
            kind="quant_moe_rot256_fast2",
            out_dtype="int8",
            k_tpl=int(tmpl["INTER"]),
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 26\n#define RQ_FAST 2\n",
            v1_needs_sign_lut=True,
        )
    raise ValueError(f"Unknown quant_rot base: {base}")


def derive_coop_b256_spec(base: str, tmpl: dict[str, str]) -> CoopB256Spec:
    if base == "hint8_moe_coop_stage1_split_sw_direct_b256":
        return CoopB256Spec(
            kind="stage1",
            bm_t=int(tmpl["BM_T"]),
            e_half=0,
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 36\n",
        )
    if base == "hint8_moe_coop_stage1_split_sw_direct_b256_splitw":
        return CoopB256Spec(
            kind="stage1_splitw",
            bm_t=int(tmpl["BM_T"]),
            e_half=int(tmpl["E_HALF"]),
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 36\n#define SPLIT_W 1\n",
        )
    if base == "hint8_moe_coop_stage2_det_i32_det5_rc_b256":
        bm_t = int(tmpl["BM_T"])
        kind = "stage2_bm32" if bm_t == 32 else "stage2_bm64"
        return CoopB256Spec(
            kind=kind,
            bm_t=bm_t,
            e_half=0,
            v1_source="src/w8a8/hint8_moe_fused.metal",
            v1_defines="#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#define DET5_ROWCHECK 1\n#include <metal_atomic>\n",
        )
    raise ValueError(f"Unknown coop_b256 base: {base}")


def map_v2_graph(
    base: str,
    gemv: GemvSpec | None,
    swiglu_rot: SwigluRotSpec | None = None,
    sum_topk: SumTopkSpec | None = None,
    group_small_m: GroupSmallMSpec | None = None,
    group_small_m_hybrid: GroupSmallMHybridSpec | None = None,
    rot_router_gate: RotRouterGateSpec | None = None,
    prefill_router_i8: PrefillRouterI8Spec | None = None,
    route_b256: RouteB256Spec | None = None,
    route_par: RouteParSpec | None = None,
    det5_build_table: Det5BuildTableSpec | None = None,
    det5_fin: Det5FinSpec | None = None,
    qsa: QsaSpec | None = None,
    router_softmax: RouterSoftmaxSpec | None = None,
    gdn_decode_replay: GdnDecodeReplaySpec | None = None,
    gdn_decode_1disp_strided: GdnDecode1DispStridedSpec | None = None,
    gdn_rot_and_ab: GdnRotAndAbSpec | None = None,
    gdn_norm_gate_quant: GdnNormGateQuantSpec | None = None,
    gdn_wy_prep: GdnWyPrepSpec | None = None,
    gdn_wy_state_out: GdnWyStateOutSpec | None = None,
    hc_l1_fast: HcL1FastSpec | None = None,
    hc_l2_u2v: HcL2U2vSpec | None = None,
    hc_prefill_down: HcPrefillDownSpec | None = None,
    hc_silu_quant_rf_part: HcSiluQuantRfPartSpec | None = None,
    hc_up_mix_prefill_from_h: HcUpMixPrefillFromHSpec | None = None,
    dense_i8_fold: DenseFoldSpec | None = None,
    dense_i8_narrow: DenseNarrowSpec | None = None,
    sizes: V2SupportedSizes | None = None,
    quant_rot: QuantRotSpec | None = None,
    coop_b256: CoopB256Spec | None = None,
    hint4l_decode: Hint4lDecodeSpec | None = None,
    qk_norm_rope_256: QkNormRope256Spec | None = None,
    ple_layer2: PleLayer2Spec | None = None,
) -> str | None:
    if coop_b256 is not None:
        if coop_b256.kind == "stage1" and coop_b256.bm_t == 64:
            return "nax_int8_moe_coop_stage1_direct_b256_bf16"
        if coop_b256.kind == "stage1_splitw" and coop_b256.bm_t == 64 and coop_b256.e_half >= 1:
            return "nax_int8_moe_coop_stage1_direct_b256_splitw_bf16"
        if coop_b256.kind == "stage2_bm32":
            return "nax_int8_moe_coop_stage2_det5_rc_b256_bm32"
        if coop_b256.kind == "stage2_bm64":
            return "nax_int8_moe_coop_stage2_det5_rc_b256_bm64"
        return None
    """Maps covered served rows to their single-owner v2 KGDAG graph ids using ONLY the
    supported sizes parsed from `groups/*/src/graphs.zig`.
    Every other row in the recording gets `None` and counts as uncovered.
    """
    if sizes is None:
        raise ValueError("sizes (parsed from groups/*/src/graphs.zig) is required")
    if quant_rot is not None:
        if quant_rot.kind == "hint8_rot":
            if quant_rot.out_dtype == "bfloat16":
                return "quant_hint8_rot_bf16"
            if quant_rot.out_dtype == "float16":
                return "quant_hint8_rot_f16"
            if quant_rot.out_dtype == "float32":
                return "quant_hint8_rot_f32"
            return None
        if quant_rot.kind == "quant_b256_r1":
            if quant_rot.k_tpl == 2048:
                return "quant_b256_k2048_bf16"
            if quant_rot.k_tpl == 1024:
                return "quant_b256_k1024_bf16"
            return None
        if quant_rot.kind == "quant_b256_fast":
            return "quant_b256_fast_bf16"
        if quant_rot.kind == "quant_smallm_b256":
            return None
        if quant_rot.kind == "quant_moe_rot256_fast2":
            return "quant_moe_rot256_fast2_bf16"
        return None
    if qsa is not None:
        if base == "tnx_qsa_prep_idx_q" and qsa.elem_t == "bfloat16":
            return "qsa_prep_idx_q_bf16"
        if base == "tnx_qsa_kvstats_part" and qsa.elem_t == "bfloat16":
            return "qsa_kvstats_part_bf16"
        if base == "tnx_qsa_kvstats_merge":
            return "qsa_kvstats_merge_f32"
        if base == "tnx_qsa_kvprep_256" and qsa.elem_t == "bfloat16":
            return "qsa_kvprep_256_blk_bf16" if qsa.blk_kv else "qsa_kvprep_256_flat_bf16"
        if base == "tnx_qsa_score_i8" and qsa.elem_t == "float16" and qsa.tgs == 128 and qsa.k_mode == 3:
            return "qsa_score_i8_nax_nsg4_f16"
        if base == "tnx_qsa_select_packed" and qsa.k_mode == 1:
            if qsa.elem_t == "float16" and qsa.tgs == 512 and qsa.topk == 512 and qsa.digits == 8 and qsa.items_thr == 16:
                return "qsa_select_packed_f16_t512_k512_d8"
            if qsa.elem_t == "float32" and qsa.tgs == 512 and qsa.topk == 512 and qsa.digits == 11 and qsa.items_thr == 16:
                return "qsa_select_packed_f32_t512_k512_d11"
            if qsa.elem_t == "float32" and qsa.tgs == 512 and qsa.topk == 64 and qsa.digits == 11 and qsa.items_thr == 16:
                return None
            if qsa.elem_t == "float16" and qsa.tgs == 128 and qsa.topk == 512 and qsa.digits == 8 and qsa.items_thr == 32:
                return "qsa_select_packed_f16_t128_k512_d8"
            if qsa.elem_t == "float16" and qsa.tgs == 512 and qsa.topk == 512 and qsa.digits == 11 and qsa.items_thr == 16:
                return "qsa_select_packed_f16_t512_k512_d11"
            return None
        if (
            base == "tnx_qsa_prefill_nax_i8_paired"
            and qsa.elem_t == "bfloat16"
            and qsa.gqa == sizes.qsa_gqa_served
            and qsa.topk == sizes.qsa_prefill_topk_cap
            and qsa.k_mode == 11
            and qsa.blk_kv
        ):
            return "qsa_prefill_nax_i8_paired_m11_bf16"
        if (
            base == "tnx_qsa_decode_parts"
            and qsa.elem_t == "bfloat16"
            and qsa.gqa == sizes.qsa_gqa_served
            and qsa.ch == sizes.qsa_decode_ch
            and qsa.k_mode == 1
        ):
            return "qsa_decode_parts_gqa8_ch32_bf16"
        if base == "tnx_qsa_decode_merge" and qsa.elem_t == "bfloat16":
            if qsa.ns == sizes.qsa_decode_ns_65:
                return "qsa_decode_merge_ns65_bf16"
            if qsa.ns == sizes.qsa_decode_ns_64:
                return "qsa_decode_merge_ns64_bf16"
            return None
        return None
    if gdn_decode_replay is not None:
        if (
            gdn_decode_replay.st_t == "bfloat16"
            and gdn_decode_replay.hk == sizes.gdn_hk
            and gdn_decode_replay.hv == sizes.gdn_hv
            and gdn_decode_replay.dk == sizes.gdn_dk
            and gdn_decode_replay.dv == sizes.gdn_dv
            and gdn_decode_replay.conv_c == sizes.gdn_conv_c
        ):
            return "gdn_decode_replay_bf16"
        return None
    if gdn_decode_1disp_strided is not None:
        if (
            gdn_decode_1disp_strided.st_t == "bfloat16"
            and gdn_decode_1disp_strided.hk == sizes.gdn_hk
            and gdn_decode_1disp_strided.hv == sizes.gdn_hv
            and gdn_decode_1disp_strided.dk == sizes.gdn_dk
            and gdn_decode_1disp_strided.dv == sizes.gdn_dv
            and gdn_decode_1disp_strided.conv_c == sizes.gdn_conv_c
            and gdn_decode_1disp_strided.tl in (1, 8)
            and gdn_decode_1disp_strided.linear == 1
        ):
            return f"gdn_decode_1disp_strided_tl{gdn_decode_1disp_strided.tl}_bf16"
        return None
    if gdn_rot_and_ab is not None:
        if (
            gdn_rot_and_ab.k_dim == sizes.gdn_rot_k
            and gdn_rot_and_ab.hv == sizes.gdn_hv
            and gdn_rot_and_ab.rot_t == "bfloat16"
        ):
            return f"gdn_rot_and_ab_{sizes.gdn_rot_k}_{sizes.gdn_hv}_bf16"
        return None
    if gdn_norm_gate_quant is not None:
        if (
            gdn_norm_gate_quant.yt == "bfloat16"
            and gdn_norm_gate_quant.zt == "bfloat16"
            and gdn_norm_gate_quant.nt == "bfloat16"
            and gdn_norm_gate_quant.hv == sizes.gdn_hv
            and gdn_norm_gate_quant.z_off == sizes.gdn_z_off
            and gdn_norm_gate_quant.z_stride == sizes.gdn_z_stride
            and gdn_norm_gate_quant.eps_bits == sizes.gdn_eps_bits
            and gdn_norm_gate_quant.ngq_fast == 0
            and gdn_norm_gate_quant.rows_per_sg in (1, 4)
        ):
            return f"gdn_norm_gate_quant_prefill_rps{gdn_norm_gate_quant.rows_per_sg}_bf16"
        return None
    if gdn_wy_prep is not None:
        if (
            gdn_wy_prep.in_t == "bfloat16"
            and gdn_wy_prep.hk == sizes.gdn_hk
            and gdn_wy_prep.hv == sizes.gdn_hv
            and gdn_wy_prep.qkv_stride == sizes.gdn_qkv_stride
            and gdn_wy_prep.qkv_off == sizes.gdn_qkv_off
            and gdn_wy_prep.a_stride == sizes.gdn_ab_stride
            and gdn_wy_prep.a_off == sizes.gdn_a_off
            and gdn_wy_prep.b_stride == sizes.gdn_ab_stride
            and gdn_wy_prep.b_off == sizes.gdn_b_off
            and gdn_wy_prep.eps_bits == sizes.gdn_eps_bits
            and gdn_wy_prep.qk_chunk == 0
            and gdn_wy_prep.wy_step2_nax == 0
        ):
            if gdn_wy_prep.a_log_t == "bfloat16" and not gdn_wy_prep.has_conv_init:
                return "gdn_wy_prep_v6_bf16"
            if gdn_wy_prep.a_log_t == "bfloat16" and gdn_wy_prep.has_conv_init:
                return "gdn_wy_prep_v6_bf16_init"
            if gdn_wy_prep.a_log_t == "float32" and not gdn_wy_prep.has_conv_init:
                return "gdn_wy_prep_v6_f32_alog"
            if gdn_wy_prep.a_log_t == "float32" and gdn_wy_prep.has_conv_init:
                return "gdn_wy_prep_v6_f32_alog_init"
        return None
    if gdn_wy_state_out is not None:
        if (
            gdn_wy_state_out.out_t == "bfloat16"
            and gdn_wy_state_out.hk == sizes.gdn_hk
            and gdn_wy_state_out.hv == sizes.gdn_hv
            and gdn_wy_state_out.dv_split == sizes.gdn_dv_split
            and gdn_wy_state_out.serial_nsg == sizes.gdn_serial_nsg
            and gdn_wy_state_out.seg_g == sizes.gdn_seg_g
            and gdn_wy_state_out.qk_chunk == 0
        ):
            if gdn_wy_state_out.st_t in ("bfloat16", "float32"):
                st_s = "f32" if gdn_wy_state_out.st_t == "float32" else "bf16"
                tail_s = "tail" if gdn_wy_state_out.s_out_t else "aligned"
                init_s = "_init" if gdn_wy_state_out.has_ssm_init else ""
                return f"gdn_wy_state_out_v6_dv8_{st_s}_{tail_s}{init_s}"
        return None
    if hc_l1_fast is not None:
        if (
            hc_l1_fast.hc == sizes.hc_count
            and hc_l1_fast.hidden == sizes.hc_hidden
            and hc_l1_fast.n_down == sizes.hc_n_down
            and hc_l1_fast.bm == 1
            and hc_l1_fast.nsg == sizes.hc_l1_nsg
            and hc_l1_fast.eps_bits == sizes.hc_eps_bits
            and hc_l1_fast.fast3 == 0
        ):
            wr_s = "_write" if hc_l1_fast.with_write else ""
            inj_s = "_inj" if hc_l1_fast.with_inj else "_noinj"
            rp_s = "_row1" if hc_l1_fast.row_par else "_row0"
            return f"hc_l1_fast{wr_s}{inj_s}{rp_s}"
        return None
    if hc_l2_u2v is not None:
        if (
            hc_l2_u2v.hc == sizes.hc_count
            and hc_l2_u2v.hidden == sizes.hc_hidden
            and 1 <= hc_l2_u2v.bm <= sizes.hc_l2_max_bm
            and hc_l2_u2v.nsg == sizes.hc_l2_nsg
            and hc_l2_u2v.up_jhs == 1
            and hc_l2_u2v.u2v_mode == 3
        ):
            inj_s = "_inj" if hc_l2_u2v.with_inj else ""
            return f"hc_l2_u2v_bm{hc_l2_u2v.bm}{inj_s}"
        return None
    if hc_prefill_down is not None:
        if (
            hc_prefill_down.hc == sizes.hc_count
            and hc_prefill_down.hidden == sizes.hc_hidden
            and hc_prefill_down.bm == sizes.hc_prefill_bm
            and hc_prefill_down.nsg == sizes.hc_prefill_down_nsg
            and hc_prefill_down.mt_down == 1
            and hc_prefill_down.eps_bits == sizes.hc_eps_bits
            and hc_prefill_down.with_inj
            and hc_prefill_down.split_k == sizes.hc_prefill_split_k
            and hc_prefill_down.mega_fast == 1
            and hc_prefill_down.mega_1pass == 1
            and hc_prefill_down.mega_swz_sk == 1
            and hc_prefill_down.part_f16
        ):
            return (
                "hc_prefill_write_down_split_inj_f16"
                if hc_prefill_down.with_write
                else "hc_prefill_down_split_inj_f16"
            )
        return None
    if hc_silu_quant_rf_part is not None:
        if hc_silu_quant_rf_part.with_inj and hc_silu_quant_rf_part.part_f16 and not hc_silu_quant_rf_part.hc5_fast:
            return "hc_silu_quant_rf_part_inj_f16"
        return None
    if hc_up_mix_prefill_from_h is not None:
        if (
            hc_up_mix_prefill_from_h.hc == sizes.hc_count
            and hc_up_mix_prefill_from_h.hidden == sizes.hc_hidden
            and hc_up_mix_prefill_from_h.bm == sizes.hc_prefill_bm
            and hc_up_mix_prefill_from_h.nsg == sizes.hc_prefill_up_nsg
            and hc_up_mix_prefill_from_h.up_v2 == 1
            and hc_up_mix_prefill_from_h.q_use_htile == 0
            and hc_up_mix_prefill_from_h.q_ot_rows == 16
            and hc_up_mix_prefill_from_h.hc6_swz_w_ovr == 0
            and hc_up_mix_prefill_from_h.up_fast == 0
            and hc_up_mix_prefill_from_h.mt_up == 1
            and hc_up_mix_prefill_from_h.up_exp2 == 0
            and hc_up_mix_prefill_from_h.up_vec4 == 0
        ):
            if hc_up_mix_prefill_from_h.bn == 128 and hc_up_mix_prefill_from_h.hc6_swz == 1:
                return "hc_up_mix_prefill_from_h_bn128_swz1"
            if hc_up_mix_prefill_from_h.bn == 32 and hc_up_mix_prefill_from_h.hc6_swz == 0:
                return "hc_up_mix_prefill_from_h_bn128_swz1"
        return None
    if dense_i8_fold is not None:
        if (
            dense_i8_fold.out_t == "bfloat16"
            and dense_i8_fold.nsg == 8
            and dense_i8_fold.split == 1
            and dense_i8_fold.fb == 256
        ):
            key = (dense_i8_fold.bm, dense_i8_fold.bn, dense_i8_fold.swz, dense_i8_fold.order2d, dense_i8_fold.k_dim)
            return {
                (128, 64, 3, False, 512): "dense_i8_fold_128x64_sg8_s3_k512_bf16",
                (128, 64, 3, False, 2048): "dense_i8_fold_128x64_sg8_s3_k2048_bf16",
                (128, 64, 3, False, 4096): "dense_i8_fold_128x64_sg8_s3_k4096_bf16",
                (64, 128, 3, True, 512): "dense_i8_fold_64x128_sg8_s3_2d_k512_bf16",
                (64, 128, 3, True, 1024): "dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16",
                (64, 128, 3, True, 2048): "dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16",
                (64, 128, 3, True, 4096): "dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16",
                (64, 128, 4, True, 2048): "dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16",
                (64, 128, 0, False, 1024): "dense_i8_fold_64x128_sg8_s0_k1024_bf16",
                (64, 128, 0, False, 2048): "dense_i8_fold_64x128_sg8_s0_k2048_bf16",
            }.get(key)
        return None
    if dense_i8_narrow is not None:
        if (
            dense_i8_narrow.out_t == "bfloat16"
            and dense_i8_narrow.bm == 16
            and dense_i8_narrow.bn == 64
            and dense_i8_narrow.nsg == 4
        ):
            return (
                "dense_i8_narrow_16x64_sg4_xsbm_bf16"
                if dense_i8_narrow.xs_blk_major
                else "dense_i8_narrow_16x64_sg4_bf16"
            )
        return None
    if swiglu_rot is not None:
        if (
            swiglu_rot.in_t == "bfloat16"
            and swiglu_rot.ot == "bfloat16"
            and swiglu_rot.inter == sizes.supported_inter
        ):
            return f"nax_int8_moe_swiglu_rot_{sizes.supported_inter}_bf16"
        return None
    if sum_topk is not None:
        if (
            sum_topk.topk == 8
            and sum_topk.k_out == sizes.supported_k_out
            and sum_topk.in_t == "bfloat16"
            and sum_topk.sh_t == "bfloat16"
            and sum_topk.gt_t == "bfloat16"
            and sum_topk.out_t == "bfloat16"
        ):
            if sum_topk.use_inv_pair:
                return "nax_int8_moe_sum_topk_shared_inv_v4_bf16"
            return "nax_int8_moe_sum_topk_shared_v4_bf16"
        return None
    if group_small_m is not None:
        if group_small_m.e_cnt == sizes.supported_experts and group_small_m.sort_desc:
            return f"nax_int8_moe_group_small_m_desc_e{sizes.supported_experts}"
        return None
    if group_small_m_hybrid is not None:
        if (
            group_small_m_hybrid.e_cnt == sizes.supported_experts
            and group_small_m_hybrid.t_hot == sizes.route_hybrid_t_hot
        ):
            return f"nax_int8_moe_group_small_m_hybrid_e{sizes.supported_experts}_th{sizes.route_hybrid_t_hot}"
        return None
    if rot_router_gate is not None:
        if (
            rot_router_gate.k_dim == sizes.supported_k_out
            and rot_router_gate.e_cnt == sizes.supported_experts
            and rot_router_gate.xt == "bfloat16"
        ):
            return f"nax_int8_moe_rot_router_gate_k{sizes.supported_k_out}_e{sizes.supported_experts}_bf16"
        return None
    if router_softmax is not None:
        if (
            router_softmax.tout == "bfloat16"
            and router_softmax.ne == sizes.supported_experts
            and router_softmax.nk == sizes.supported_topk
            and router_softmax.tg == sizes.supported_experts
            and router_softmax.norm
        ):
            if router_softmax.has_gate and router_softmax.gate_k == sizes.supported_k_out:
                return f"nax_int8_moe_router_softmax_gate_k{sizes.supported_k_out}_e{sizes.supported_experts}_k{sizes.supported_topk}_bf16"
            if not router_softmax.has_gate:
                return f"nax_int8_moe_router_softmax_e{sizes.supported_experts}_k{sizes.supported_topk}_bf16"
        return None
    if prefill_router_i8 is not None:
        if (
            prefill_router_i8.k_dim == sizes.supported_k_out
            and prefill_router_i8.e_cnt == sizes.supported_experts
        ):
            if (
                prefill_router_i8.kind == "fused"
                and prefill_router_i8.tout == "bfloat16"
                and prefill_router_i8.nk == sizes.prefill_router_topk
                and prefill_router_i8.bm_t == sizes.prefill_router_bm
                and prefill_router_i8.nsg_t == sizes.prefill_router_nsg
            ):
                return (
                    f"nax_int8_moe_router_topk_gate_prefill_i8_"
                    f"k{sizes.supported_k_out}_e{sizes.supported_experts}_k{sizes.prefill_router_topk}_bf16"
                )
            if (
                prefill_router_i8.kind == "splitn_gemm"
                and prefill_router_i8.bm_t == sizes.prefill_router_bm
                and prefill_router_i8.bn_t == sizes.prefill_router_splitn_bn
                and prefill_router_i8.nsg_t == sizes.prefill_router_splitn_nsg
                and prefill_router_i8.split_k in (1, 4)
            ):
                return (
                    f"nax_int8_moe_router_splitn_gemm_i8_"
                    f"k{sizes.supported_k_out}_e{sizes.supported_experts}_sk{prefill_router_i8.split_k}"
                )
            if (
                prefill_router_i8.kind == "splitn_softmax"
                and prefill_router_i8.tout == "bfloat16"
                and prefill_router_i8.nk == sizes.prefill_router_topk
                and prefill_router_i8.split_k in (1, 4)
            ):
                return (
                    f"nax_int8_moe_router_splitn_softmax_i8_"
                    f"k{sizes.supported_k_out}_e{sizes.supported_experts}_k{sizes.prefill_router_topk}_"
                    f"sk{prefill_router_i8.split_k}_bf16"
                )
        return None
    if route_b256 is not None:
        if route_b256.e_cnt == sizes.supported_experts:
            if (
                route_b256.stage == "tiles"
                and route_b256.topk == sizes.prefill_router_topk
                and route_b256.bm == sizes.route_b256_bm
            ):
                return (
                    f"nax_int8_moe_route_tiles_b256_"
                    f"e{sizes.supported_experts}_k{sizes.prefill_router_topk}_bm{sizes.route_b256_bm}"
                )
            if route_b256.stage == "hist" and route_b256.ntg == sizes.route_b256_ntg:
                return f"nax_int8_moe_route_hist_b256_e{sizes.supported_experts}_ntg{sizes.route_b256_ntg}"
            if (
                route_b256.stage == "scan"
                and route_b256.bm == sizes.route_b256_bm
                and route_b256.ntg == sizes.route_b256_ntg
            ):
                return (
                    f"nax_int8_moe_route_scan_b256_"
                    f"e{sizes.supported_experts}_bm{sizes.route_b256_bm}_ntg{sizes.route_b256_ntg}"
                )
            if (
                route_b256.stage == "scatter"
                and route_b256.topk == sizes.prefill_router_topk
                and route_b256.ntg == sizes.route_b256_ntg
            ):
                return (
                    f"nax_int8_moe_route_scatter_b256_"
                    f"e{sizes.supported_experts}_k{sizes.prefill_router_topk}_ntg{sizes.route_b256_ntg}"
                )
        return None
    if route_par is not None:
        if route_par.e_cnt == sizes.supported_experts:
            if (
                route_par.stage == "fast_inv"
                and route_par.tile_bm == sizes.route_par_tile_bm
                and route_par.topk == sizes.prefill_router_topk
                and route_par.hot_min_m == sizes.route_par_hot_min_m
            ):
                return (
                    f"nax_int8_moe_route_par_fast_inv_"
                    f"e{sizes.supported_experts}_bm{sizes.route_par_tile_bm}_k{sizes.prefill_router_topk}_h{sizes.route_par_hot_min_m}"
                )
            if route_par.stage == "pass1":
                return f"nax_int8_moe_route_par_pass1_e{sizes.supported_experts}"
            if (
                route_par.stage == "pass2_inv"
                and route_par.tile_bm == sizes.route_par_tile_bm
                and route_par.topk == sizes.prefill_router_topk
                and route_par.hot_min_m == sizes.route_par_hot_min_m
            ):
                return (
                    f"nax_int8_moe_route_par_pass2_inv_"
                    f"e{sizes.supported_experts}_bm{sizes.route_par_tile_bm}_k{sizes.prefill_router_topk}_h{sizes.route_par_hot_min_m}"
                )
        return None
    if det5_build_table is not None:
        if (
            det5_build_table.ht_size == sizes.det5_ht_size
            and det5_build_table.max_ovf == sizes.det5_max_ovf
            and det5_build_table.bloom_words == sizes.det5_bloom_words
        ):
            return "nax_int8_moe_det5_build_table"
        return None
    if det5_fin is not None:
        if det5_fin.k_out == sizes.det5_k_out and det5_fin.vec_w == sizes.det5_vec_w:
            if det5_fin.with_shared and det5_fin.out_t == "bfloat16" and det5_fin.sh_t == "bfloat16":
                return f"nax_int8_moe_det_i32_fin_det5_shared_k{sizes.det5_k_out}_v{sizes.det5_vec_w}_bf16"
            if (not det5_fin.with_shared) and det5_fin.out_t == "float32":
                return f"nax_int8_moe_det_i32_fin_det5_k{sizes.det5_k_out}_v{sizes.det5_vec_w}_f32"
        return None
    if hint4l_decode is not None:
        if hint4l_decode.kind == "s1_shared_fast":
            if (
                1 <= hint4l_decode.m_tok <= 3
                and hint4l_decode.k_dim == 2048
                and hint4l_decode.n_dim == 1024
                and hint4l_decode.topk == 8
            ):
                return f"nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m{hint4l_decode.m_tok}_bf16"
        elif hint4l_decode.kind == "s2_wsum_inline_shared":
            if (
                1 <= hint4l_decode.m_tok <= 3
                and hint4l_decode.k_dim == 2048
                and hint4l_decode.n_dim == 512
                and hint4l_decode.topk == 8
            ):
                return f"nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m{hint4l_decode.m_tok}_bf16"
        return None
    if qk_norm_rope_256 is not None:
        if (
            qk_norm_rope_256.hq == 16
            and qk_norm_rope_256.hk == 2
            and qk_norm_rope_256.rd == 64
            and 1 <= qk_norm_rope_256.seq_len <= 32
        ):
            return "qsa_qk_norm_rope_256_bf16"
        return None
    if ple_layer2 is not None:
        if (
            ple_layer2.hc == sizes.hc_count
            and ple_layer2.hidden == sizes.hc_hidden
            and ple_layer2.eps_bits in (0, sizes.hc_eps_bits)
            and ple_layer2.state_len in (0, 9)
            and ple_layer2.k_size in (0, 4)
            and ple_layer2.dilation in (0, 3)
        ):
            ple_map = {
                "gate_norm_joined": "ple_gate_norm_joined_bf16",
                "dilated_conv_add": "ple_dilated_conv_add_bf16",
                "dilated_conv_add_noprev": "ple_dilated_conv_add_noprev_bf16",
                "gate_norm_conv_add_v2": "ple_gate_norm_conv_add_v2_bf16",
                "gate_norm_conv_add_v2_write": "ple_gate_norm_conv_add_v2_write_bf16",
            }
            return ple_map.get(ple_layer2.kind)
        return None
    if gemv is None:
        return None
    if gemv.b_blk != 256 or gemv.xt != "bfloat16":
        return None
    if gemv.ty == "bfloat16":
        if base == "tnx_hint8_gemv_blk_fast3" and gemv.bm == 1:
            return "nax_int8_gemv_i8_b256f_m1_bf16"
        if base == "tnx_hint8_gemv_blk_nsg4" and 2 <= gemv.bm <= sizes.max_compiled_bm:
            return f"nax_int8_gemv_i8_b256f_m{gemv.bm}_bf16"
        if base == "tnx_hint8_gemv_blk_fast1" and 1 <= gemv.bm <= 6:
            return f"nax_int8_gemv_i8_b256f_fast1_m{gemv.bm}_bf16"
        return None
    if gemv.ty == "float32":
        if base == "tnx_hint8_gemv_blk_fast1" and 1 <= gemv.bm <= 6:
            return f"nax_int8_gemv_i8_b256f_fast1_m{gemv.bm}_f32"
        if base == "tnx_hint8_gemv_blk_nsg4" and 7 <= gemv.bm <= 8:
            return f"nax_int8_gemv_i8_b256f_m{gemv.bm}_f32"
        return None
    return None


def parse_recording_texts(
    detail_text: str,
    summary_text: str,
    sizes: V2SupportedSizes,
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

    # Pre-scan wy_prep_v6 detail lines to collect recorded (n_chunks, b9_y_bucket) -> seq_len
    # strictly from the recording's c1:12=[1,S,12288] entries so wy_state_out S_OUT_T=1 rows
    # never use a hand-written S table.
    wy_prep_seq_by_nc_b9: dict[tuple[int, int], int] = {}
    for p in summary_order:
        if not GDN_WY_PREP_V6_PIPE_RE.match(p):
            continue
        spec_p = derive_gdn_wy_prep_spec(p)
        for dline_no, _mm, _pc, _sc, _kind, _gx, gy, _gz, _tx, _ty, _tz, _bufs, cbytes in det_by_pipe[p]:
            mc = C1_12_SHAPE_RE.search(cbytes)
            if not mc:
                continue
            s_val = int(mc.group(2))
            nc_val = (s_val + 63) // 64
            if nc_val != gy:
                continue
            y_bkt = max(4096, mlx_alloc_bucket(s_val * spec_p.hv * 128 * 2))
            key = (nc_val, y_bkt)
            prev = wy_prep_seq_by_nc_b9.get(key)
            if prev is not None and prev != s_val:
                raise ValueError(f"Ambiguous wy_prep seq_len for (n_chunks={nc_val}, b9={y_bkt}): {prev} vs {s_val}")
            wy_prep_seq_by_nc_b9[key] = s_val

    # Pre-scan `hint8_moe_route_hist_b256` recorded pairs so `hint8_moe_route_scan_b256`
    # (zero scalar params) derives its exact paired `max_tiles` bounds and verifies every
    # `(b1, p01_cnt, short_cnt)` bucket non-circularly from the recording.
    hist_b256_by_b1: dict[int, list[tuple[int, int, int]]] = collections.defaultdict(list)
    for p in summary_order:
        _lno, bname, tmpl_s_pre, _sp, _ss, _sm = summary_meta[p]
        if bname != "hint8_moe_route_hist_b256":
            continue
        t_pre = parse_templates(tmpl_s_pre)
        e_pre = int(t_pre["E"])
        for _dl, _mm, pc_pre, sc_pre, _kd, _gx, _gy, _gz, _tx, _ty, _tz, _bf, cb_pre in det_by_pipe[p]:
            mc_pre = C1_PAIRS_RE.search(cb_pre)
            if not mc_pre:
                continue
            p_val = int(mc_pre.group(1))
            mt_val = (p_val + sizes.route_b256_bm - 1) // sizes.route_b256_bm + min(e_pre, p_val)
            b1_bkt = max(4096, mlx_alloc_bucket(mt_val * 16))
            hist_b256_by_b1[b1_bkt].append((mt_val, pc_pre, sc_pre))

    rows: list[DispatchRow] = []
    for p in summary_order:
        line_no, base, tmpl_s, sum_p01, sum_short, sum_mm = summary_meta[p]
        tmpl = parse_templates(tmpl_s)
        is_gemv = base.startswith("tnx_hint8_gemv_")
        is_swrot = base in SWIGLU_ROT_BASES
        is_sum_topk = base in SUM_TOPK_SHARED_BASES
        is_group_sm = base == GROUP_SMALL_M_BASE
        is_group_hyb = base == GROUP_SMALL_M_HYBRID_BASE
        is_rot_rg = base == ROT_ROUTER_GATE_BASE
        is_prefill_ri8 = base in PREFILL_ROUTER_I8_BASES
        is_route_b256 = base in ROUTE_B256_BASES
        is_route_par = base in ROUTE_PAR_BASES
        is_det5_bt = base == DET5_BUILD_TABLE_BASE
        is_det5_fin = base in DET5_FIN_BASES
        is_hint4l_decode = base in HINT4L_DECODE_BASES
        is_qk256 = base == QK256_BASE
        is_ple_l2 = base in PLE_LAYER2_BASES
        qsa_family = QSA_BASES.get(base)
        is_router_sm = base in (ROUTER_SOFTMAX_BASE, ROUTER_SOFTMAX_GATE_BASE)
        is_gdn_replay = base == "msv_gdn_decode_replay"
        is_gdn_d1d = GDN_DECODE_1DISP_STRIDED_PIPE_RE.match(p) is not None
        is_gdn_rot_ab = base == "tnx_gdn_rot_and_ab"
        is_gdn_ngq = base == "tnx_gdn_norm_gate_quant_prefill"
        is_gdn_wy_prep = GDN_WY_PREP_V6_PIPE_RE.match(p) is not None
        is_gdn_wy_so = base == "tnx_gdn_wy_state_out_fused_v6_dv8_smem"
        is_hc_l1_fast = base in HC_L1_FAST_BASES
        is_hc_l2_u2v = base in HC_L2_U2V_BASES
        is_hc_prefill_down = base in HC_PREFILL_DOWN_BASES
        is_hc_silu_quant = base == HC_SILU_QUANT_RF_PART_BASE
        is_hc_up_mix = base == HC_UP_MIX_PREFILL_FROM_H_BASE
        is_dense_fold = DENSE_FOLD_BASE_RE.match(base) is not None
        is_dense_narrow = DENSE_NARROW_BASE_RE.match(base) is not None
        is_quant_rot = base in QUANT_ROT_BASES
        is_coop_b256 = base in COOP_B256_BASES
        family = (
            qsa_family
            if qsa_family is not None
            else "hint8_gemv"
            if is_gemv
            else "moe_swiglu_rot"
            if is_swrot
            else "moe_sum_topk_shared"
            if is_sum_topk
            else "moe_group_small_m_desc"
            if is_group_sm
            else "moe_group_small_m_hybrid"
            if is_group_hyb
            else "moe_rot_router_gate"
            if is_rot_rg
            else "moe_router_softmax"
            if is_router_sm
            else "moe_prefill_router_i8"
            if is_prefill_ri8
            else "moe_route_b256"
            if is_route_b256
            else "moe_route_par"
            if is_route_par
            else "moe_det5_build_table"
            if is_det5_bt
            else "moe_det_i32_fin_det5"
            if is_det5_fin
            else "hint4l_moe_decode"
            if is_hint4l_decode
            else "qsa_qk_norm_rope_256"
            if is_qk256
            else "ple_layer2"
            if is_ple_l2
            else "gdn_decode_replay"
            if is_gdn_replay
            else "gdn_decode_1disp_strided"
            if is_gdn_d1d
            else "gdn_rot_and_ab"
            if is_gdn_rot_ab
            else "gdn_norm_gate_quant"
            if is_gdn_ngq
            else "gdn_wy_prep_v6"
            if is_gdn_wy_prep
            else "gdn_wy_state_out_v6_dv8"
            if is_gdn_wy_so
            else "hc_l1_fast"
            if is_hc_l1_fast
            else "hc_l2_u2v"
            if is_hc_l2_u2v
            else "hc_prefill_down"
            if is_hc_prefill_down
            else "hc_silu_quant_rf_part"
            if is_hc_silu_quant
            else "hc_up_mix_prefill_from_h"
            if is_hc_up_mix
            else "dense_i8_fold"
            if is_dense_fold
            else "dense_i8_narrow"
            if is_dense_narrow
            else "quant_rot"
            if is_quant_rot
            else "moe_coop_b256"
            if is_coop_b256
            else ("builtin" if base == "<builtin>" else "other")
        )
        gemv = derive_gemv_spec(base, tmpl) if is_gemv else None
        swrot = derive_swiglu_rot_spec(base, tmpl) if is_swrot else None
        sum_topk = derive_sum_topk_spec(base, tmpl) if is_sum_topk else None
        group_sm = derive_group_small_m_spec(base, tmpl) if is_group_sm else None
        group_hyb = derive_group_small_m_hybrid_spec(base, tmpl) if is_group_hyb else None
        rot_rg = derive_rot_router_gate_spec(base, tmpl) if is_rot_rg else None
        prefill_ri8 = derive_prefill_router_i8_spec(base, tmpl) if is_prefill_ri8 else None
        route_b256 = derive_route_b256_spec(base, tmpl) if is_route_b256 else None
        route_par = derive_route_par_spec(base, tmpl) if is_route_par else None
        det5_bt = derive_det5_build_table_spec(base, sizes) if is_det5_bt else None
        det5_fin = derive_det5_fin_spec(base, tmpl) if is_det5_fin else None
        hint4l_dec: Hint4lDecodeSpec | None = None
        if is_hint4l_decode:
            if base == "hint4l_moe_gemv_s1_shared_fast_sgs2_r2":
                if tmpl.get("T") == "bfloat16" and tmpl.get("XT") == "bfloat16" and tmpl.get("IS_STAGE1") == "1":
                    hint4l_dec = Hint4lDecodeSpec(
                        kind="s1_shared_fast",
                        m_tok=int(tmpl["M_TOK"]),
                        k_dim=int(tmpl["K"]),
                        n_dim=int(tmpl["N"]),
                        topk=int(tmpl["K_TOP"]),
                        v1_source="src/hint4l/moe.metal",
                        v1_defines="#define HINT4_MOE_MODE 15\n#define HINT4_N_LUT 16\n#define WITH_SHARED_S1 1\n#define FAST_ROWS_SG 2\n",
                    )
            elif base == "hint4l_moe_gemv_stage2_wsum_inline_shared":
                if (
                    tmpl.get("T") == "bfloat16"
                    and tmpl.get("AT") == "bfloat16"
                    and tmpl.get("ROWS_SG") == "1"
                    and tmpl.get("GROUP_SIZE") == "16"
                ):
                    hint4l_dec = Hint4lDecodeSpec(
                        kind="s2_wsum_inline_shared",
                        m_tok=int(tmpl["M_TOK"]),
                        k_dim=int(tmpl["K_OUT"]),
                        n_dim=int(tmpl["INTER"]),
                        topk=int(tmpl["TOPK"]),
                        v1_source="src/hint4l/moe.metal",
                        v1_defines="#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n",
                    )
        qk256_spec: QkNormRope256Spec | None = None
        if is_qk256:
            if (
                tmpl.get("T") == "bfloat16"
                and tmpl.get("HV") == "0"
                and tmpl.get("NORM") == "true"
            ):
                qk256_spec = QkNormRope256Spec(
                    hq=int(tmpl["HQ"]),
                    hk=int(tmpl["HK"]),
                    seq_len=int(tmpl["S"]),
                    rd=int(tmpl["RD"]),
                    v1_source="kit:src/kernels/rope/qk_norm_rope_256.metal",
                )
        ple_l2_spec: PleLayer2Spec | None = None
        if is_ple_l2:
            if base == "tnx_ple_gate_norm_joined":
                ple_l2_spec = PleLayer2Spec(
                    kind="gate_norm_joined",
                    hc=int(tmpl["HC"]),
                    hidden=int(tmpl["HIDDEN"]),
                    eps_bits=int(tmpl["EPS_BITS"]),
                    state_len=0,
                    k_size=0,
                    dilation=0,
                    v1_source="src/qwen4/ple.metal",
                    v1_defines="#define PLE_MODE 1\n#define HAS_JOINED 1\n",
                )
            elif base in ("tnx_ple_dilated_conv_add", "tnx_ple_dilated_conv_add_noprev"):
                has_prev = base == "tnx_ple_dilated_conv_add"
                c_tot = int(tmpl["C_TOT"])
                ple_l2_spec = PleLayer2Spec(
                    kind="dilated_conv_add" if has_prev else "dilated_conv_add_noprev",
                    hc=sizes.hc_count if c_tot == sizes.hc_count * sizes.hc_hidden else 0,
                    hidden=sizes.hc_hidden if c_tot == sizes.hc_count * sizes.hc_hidden else c_tot,
                    eps_bits=0,
                    state_len=int(tmpl["STATE_LEN"]),
                    k_size=int(tmpl["K_SIZE"]),
                    dilation=int(tmpl["DILATION"]),
                    v1_source="src/qwen4/ple.metal",
                    v1_defines=f"#define PLE_MODE 2\n#define HAS_PREV {1 if has_prev else 0}\n",
                )
            elif base in ("tnx_ple_gate_norm_conv_add_v2", "tnx_ple_gate_norm_conv_add_v2_write"):
                has_write = base == "tnx_ple_gate_norm_conv_add_v2_write"
                ple_l2_spec = PleLayer2Spec(
                    kind="gate_norm_conv_add_v2_write" if has_write else "gate_norm_conv_add_v2",
                    hc=int(tmpl["HC"]),
                    hidden=int(tmpl["HIDDEN"]),
                    eps_bits=int(tmpl["EPS_BITS"]),
                    state_len=int(tmpl["STATE_LEN"]),
                    k_size=int(tmpl["K_SIZE"]),
                    dilation=int(tmpl["DILATION"]),
                    v1_source="src/qwen4/ple.metal",
                    v1_defines=f"#define PLE_MODE 5\n#define HAS_WRITE {1 if has_write else 0}\n#define HAS_PREV 0\n",
                )
        qsa = derive_qsa_spec(base, tmpl) if qsa_family is not None else None
        router_sm = derive_router_softmax_spec(base, tmpl) if is_router_sm else None
        gdn_replay = derive_gdn_decode_replay_spec(tmpl) if is_gdn_replay else None
        gdn_d1d = derive_gdn_decode_1disp_strided_spec(p) if is_gdn_d1d else None
        gdn_rot_ab = derive_gdn_rot_and_ab_spec(tmpl) if is_gdn_rot_ab else None
        gdn_ngq = derive_gdn_ngq_spec(tmpl) if is_gdn_ngq else None
        gdn_wy_prep = derive_gdn_wy_prep_spec(p) if is_gdn_wy_prep else None
        gdn_wy_so = derive_gdn_wy_state_out_spec(tmpl) if is_gdn_wy_so else None
        hc_l1 = derive_hc_l1_fast_spec(base, tmpl) if is_hc_l1_fast else None
        hc_l2 = derive_hc_l2_u2v_spec(base, tmpl) if is_hc_l2_u2v else None
        hc_pd = derive_hc_prefill_down_spec(base, tmpl) if is_hc_prefill_down else None
        hc_sq = derive_hc_silu_quant_rf_part_spec(base) if is_hc_silu_quant else None
        hc_um = derive_hc_up_mix_prefill_from_h_spec(tmpl) if is_hc_up_mix else None
        dense_fold = derive_dense_fold_spec(base, tmpl) if is_dense_fold else None
        dense_narrow = derive_dense_narrow_spec(base, tmpl) if is_dense_narrow else None
        quant_rot = derive_quant_rot_spec(base, tmpl) if is_quant_rot else None
        coop_b256 = derive_coop_b256_spec(base, tmpl) if is_coop_b256 else None

        # Aggregate detail entries by (kind, gx, gy, gz, tx, ty, tz, n_dim, k_dim, m_dim)
        # (merges identical mathematical shapes whose weights live in different arena pool sizes)
        agg: dict[tuple[str, int, int, int, int, int, int, int, int, int], list[int]] = collections.defaultdict(
            lambda: [0, 0]
        )
        pipe_p01 = 0
        pipe_short = 0
        pipe_mms: set[str] = set()

        for dline_no, mm, pc, sc, kind, gx, gy, gz, tx, ty, tz, bufs, cbytes in det_by_pipe[p]:
            pipe_p01 += pc
            pipe_short += sc
            pipe_mms.add(mm)
            m_dim = 0
            n_dim = 0
            k_dim = 0
            if gemv is not None:
                if kind != "th" or tx != gemv.gemv_nsg * 32 or (gx % tx) != 0:
                    raise ValueError(
                        f"Detail line {dline_no}: unexpected hint8_gemv grid/tg {kind}({gx}/{tx}) for NSG={gemv.gemv_nsg}"
                    )
                grid_n = (gx // tx) * gemv.bn
                mc = C2_SHAPE_RE.search(cbytes)
                mb0 = B0_LEN_RE.search(bufs)
                mb1 = B1_LEN_RE.search(bufs)
                if not (mc and mb0 and mb1):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): missing recorded c2:8=[N,K], b0, or b1 in '{bufs}' | '{cbytes}'"
                    )
                n_dim, k_dim = int(mc.group(1)), int(mc.group(2))
                x_bytes = int(mb0.group(1))
                wq_bytes = int(mb1.group(1))
                if n_dim != grid_n:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded inline N={n_dim} != grid-derived N={grid_n}"
                    )
                if k_dim <= 0 or (k_dim % gemv.b_blk) != 0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): invalid recorded K={k_dim} for B_BLK={gemv.b_blk}"
                    )
                xt_bytes = DTYPE_BYTES.get(gemv.xt)
                if xt_bytes is None:
                    raise ValueError(f"Detail line {dline_no} ({p}): unknown XT dtype '{gemv.xt}'")
                raw_x_bytes = gemv.bm * k_dim * xt_bytes
                bucket_x_bytes = mlx_alloc_bucket(raw_x_bytes)
                if x_bytes != bucket_x_bytes:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={x_bytes} != mlx_alloc_bucket(BM*K*sizeof(XT))={bucket_x_bytes} "
                        f"(BM={gemv.bm}, K={k_dim}, sizeof({gemv.xt})={xt_bytes})"
                    )
                # For every bucket-aligned BM (including all covered BM in {1, 2, 3, 4}), b0 == BM*K*sizeof(XT) holds strictly.
                if gemv.bm in (1, 2, 3, 4, 6, 8, 12) and x_bytes != raw_x_bytes:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={x_bytes} != exact BM*K*sizeof(XT)={raw_x_bytes} "
                        f"(BM={gemv.bm}, K={k_dim}, sizeof({gemv.xt})={xt_bytes})"
                    )
                if wq_bytes < n_dim * k_dim:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b1={wq_bytes} < N*K={n_dim * k_dim}"
                    )
            elif swrot is not None:
                if kind != "th" or tx != 32 or gx != (swrot.inter // 256) * 32 or gy <= 0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected moe_swiglu_rot grid/tg {kind}({gx}x{gy}/{tx}) for INTER={swrot.inter}"
                    )
                mb0 = B0_LEN_RE.search(bufs)
                mb_out = (B2_LEN_RE if swrot.has_dep else B1_LEN_RE).search(bufs)
                if not (mb0 and mb_out):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): missing b0 or output buffer len in '{bufs}'"
                    )
                in_bytes = int(mb0.group(1))
                out_bytes = int(mb_out.group(1))
                in_esz = DTYPE_BYTES.get(swrot.in_t)
                ot_esz = DTYPE_BYTES.get(swrot.ot)
                if in_esz is None or ot_esz is None:
                    raise ValueError(f"Detail line {dline_no} ({p}): unknown dtype in {swrot}")
                exp_b0 = mlx_alloc_bucket(gy * 2 * swrot.inter * in_esz)
                exp_out = mlx_alloc_bucket(gy * swrot.inter * ot_esz)
                if in_bytes != exp_b0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={in_bytes} != mlx_alloc_bucket(M*2*INTER*sizeof(IN_T))={exp_b0} (M={gy}, INTER={swrot.inter})"
                    )
                if out_bytes != exp_out:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded out_buf={out_bytes} != mlx_alloc_bucket(M*INTER*sizeof(OT))={exp_out} (M={gy}, INTER={swrot.inter})"
                    )
                n_dim = gy
                k_dim = swrot.inter
            elif sum_topk is not None:
                if kind != "th" or tx != 256 or ty != 1 or tz != 1 or gx != sum_topk.k_out // 8 or gy <= 0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected sum_topk_shared grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                shape_re = C3_SHAPE_RE if sum_topk.use_inv_pair else C2_SHAPE_RE
                mc = shape_re.search(cbytes)
                mb0 = B0_LEN_RE.search(bufs)
                if not (mc and mb0):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): missing recorded shape or b0 in '{bufs}' | '{cbytes}'"
                    )
                rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                if rec_m != gy or rec_k != sum_topk.k_out:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded shape [{rec_m},{rec_k}] != [gy={gy},K_OUT={sum_topk.k_out}]"
                    )
                in_b = DTYPE_BYTES[sum_topk.in_t]
                sh_b = DTYPE_BYTES[sum_topk.sh_t]
                out_b = DTYPE_BYTES[sum_topk.out_t]
                yp_bytes = int(mb0.group(1))
                exp_yp = max(4096, mlx_alloc_bucket(rec_m * sum_topk.topk * sum_topk.k_out * in_b))
                if yp_bytes != exp_yp:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={yp_bytes} != expected y_pairs bucket={exp_yp} (M={rec_m}, K_OUT={sum_topk.k_out})"
                    )
                exp_sh = max(4096, mlx_alloc_bucket(rec_m * sum_topk.k_out * sh_b))
                exp_out = max(4096, mlx_alloc_bucket(rec_m * sum_topk.k_out * out_b))
                if sum_topk.use_inv_pair:
                    mb1 = B1_LEN_RE.search(bufs)
                    mb2 = B2_LEN_RE.search(bufs)
                    mb_out = (B6_LEN_RE if sum_topk.has_dep else B5_LEN_RE).search(bufs)
                    if not (mb1 and mb2 and mb_out):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing inv_pair/shared/out buffer lengths in '{bufs}'")
                    exp_inv = max(4096, mlx_alloc_bucket(rec_m * sum_topk.topk * 4))
                    if int(mb1.group(1)) != exp_inv or int(mb2.group(1)) != exp_sh or int(mb_out.group(1)) != exp_out:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): inv sum_topk buffer size mismatch in '{bufs}' (expected b1={exp_inv}, b2={exp_sh}, out={exp_out})"
                        )
                else:
                    mb1 = B1_LEN_RE.search(bufs)
                    mb4 = B4_LEN_RE.search(bufs)
                    if not (mb1 and mb4):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing shared/out buffer lengths in '{bufs}'")
                    if int(mb1.group(1)) != exp_sh or int(mb4.group(1)) != exp_out:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): contig sum_topk buffer size mismatch in '{bufs}' (expected b1={exp_sh}, b4={exp_out})"
                        )
                n_dim = rec_m
                k_dim = rec_k
            elif coop_b256 is not None:
                if kind != "th" or tx != 256 or ty != 1 or tz != 1 or gz != 1 or (gx % 256) != 0:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected coop_b256 grid/tg")
                if coop_b256.kind in ("stage1", "stage1_splitw"):
                    mc = C4_SHAPE_RE.search(cbytes) if coop_b256.kind == "stage1_splitw" else C3_SHAPE_RE.search(cbytes)
                    if not mc or int(mc.group(1)) != 8 or gy != 8:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected stage1 shape/gy in '{cbytes}'")
                    n_dim = int(mc.group(2))  # M
                    k_dim = gx // 256  # max_tiles
                else:
                    mc = C3_SHAPE_RE.search(cbytes)
                    sub_n = 2 if coop_b256.bm_t == 32 else 1
                    if not mc or int(mc.group(1)) != 2 or gy != 16 or (int(mc.group(2)) % 8) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected stage2 shape/gy in '{cbytes}'")
                    n_dim = int(mc.group(2)) // 8  # M
                    k_dim = (gx // 256) // sub_n  # max_tiles
            elif qk256_spec is not None:
                n_dim = qk256_spec.seq_len
                k_dim = 256
            elif ple_l2_spec is not None:
                k_dim = ple_l2_spec.hc * ple_l2_spec.hidden
                if ple_l2_spec.kind == "gate_norm_joined":
                    n_dim = gy
                elif ple_l2_spec.kind in ("dilated_conv_add", "dilated_conv_add_noprev"):
                    mc = re.search(r"c2:12=\[(\d+),(\d+),(\d+)\]", cbytes)
                    if not mc or int(mc.group(1)) != 1 or int(mc.group(3)) != k_dim:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected PLE conv c2 shape in '{cbytes}'")
                    n_dim = int(mc.group(2))
                else:
                    mc = C3_SHAPE3_RE.search(cbytes)
                    if not mc or int(mc.group(1)) != 1 or int(mc.group(3)) != k_dim:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected PLE v2 c3 shape in '{cbytes}'")
                    n_dim = int(mc.group(2))
            elif group_sm is not None:
                if kind != "th" or gx != 256 or gy != 1 or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected group_small_m grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                mc = C1_PAIRS_RE.search(cbytes)
                mb0 = B0_LEN_RE.search(bufs)
                mb5 = B5_LEN_RE.search(bufs)
                if not (mc and mb0 and mb5):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): missing c1:4=[pairs] or b0/b5 in '{bufs}' | '{cbytes}'"
                    )
                pairs = int(mc.group(1))
                if pairs <= 0 or pairs > sizes.route_small_m_max_pairs:
                    raise ValueError(f"Detail line {dline_no} ({p}): out-of-range pairs={pairs}")
                exp_b0 = max(4096, mlx_alloc_bucket(pairs * 4))
                if int(mb0.group(1)) != exp_b0 or int(mb5.group(1)) != exp_b0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): group_small_m buffer mismatch in '{bufs}' (expected b0/b5={exp_b0})"
                    )
                n_dim = pairs
                k_dim = group_sm.e_cnt
            elif group_hyb is not None:
                if kind != "th" or gx != 256 or gy != 1 or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected group_small_m_hybrid grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                mc = C1_PAIRS_RE.search(cbytes)
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                if not mc or "b0" not in bm or "b5" not in bm or "b6" not in bm or "b7" not in bm:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): missing c1:4=[pairs] or b0/b5/b6/b7 in '{bufs}' | '{cbytes}'"
                    )
                pairs = int(mc.group(1))
                if pairs <= 0 or pairs > sizes.route_hybrid_max_pairs:
                    raise ValueError(f"Detail line {dline_no} ({p}): out-of-range hybrid pairs={pairs}")
                exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                max_ht = max(1, min(group_hyb.e_cnt, pairs // group_hyb.t_hot) + (pairs >> 6))
                exp_ht = max(4096, mlx_alloc_bucket(max_ht * 16))
                if bm["b0"] != exp_p or bm["b5"] != exp_p or bm["b6"] != exp_p or bm["b7"] != exp_ht:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): group_small_m_hybrid buffer mismatch in '{bufs}' "
                        f"(expected b0/b5/b6={exp_p}, b7={exp_ht} for pairs={pairs})"
                    )
                n_dim = pairs
                k_dim = group_hyb.e_cnt
            elif rot_rg is not None:
                exp_gx = (1 + rot_rg.e_cnt // 8) * 256
                if kind != "th" or gx != exp_gx or gz != 1 or tx != 256 or ty != 1 or tz != 1 or gy <= 0 or gy > sizes.router_max_m:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected rot_router_gate grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                mb0 = B0_LEN_RE.search(bufs)
                mb1 = B1_LEN_RE.search(bufs)
                mb3 = B3_LEN_RE.search(bufs)
                if not (mb0 and mb1 and mb3):
                    raise ValueError(f"Detail line {dline_no} ({p}): missing b0/b1/b3 in '{bufs}'")
                xt_b = DTYPE_BYTES[rot_rg.xt]
                exp_x = max(4096, mlx_alloc_bucket(gy * rot_rg.k_dim * 2))
                exp_wr = max(4096, mlx_alloc_bucket(rot_rg.k_dim * rot_rg.e_cnt * 2))
                exp_xr = max(4096, mlx_alloc_bucket(gy * rot_rg.k_dim * xt_b))
                if int(mb0.group(1)) != exp_x or int(mb1.group(1)) != exp_wr or int(mb3.group(1)) != exp_xr:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): rot_router_gate buffer mismatch in '{bufs}' "
                        f"(expected b0={exp_x}, b1={exp_wr}, b3={exp_xr} for M={gy}, K={rot_rg.k_dim}, E={rot_rg.e_cnt})"
                    )
                n_dim = gy
                k_dim = rot_rg.k_dim
            elif prefill_ri8 is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                kg = prefill_ri8.k_dim // 256
                if prefill_ri8.kind == "fused":
                    mc = C1_SHAPE2_RE.search(cbytes)
                    if not mc:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8=[M,K] in '{cbytes}'")
                    rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                    exp_tx = prefill_ri8.nsg_t * 32
                    exp_gx = ((rec_m + prefill_ri8.bm_t - 1) // prefill_ri8.bm_t) * exp_tx
                    if kind != "th" or rec_k != prefill_ri8.k_dim or gx != exp_gx or gy != 1 or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): unexpected prefill_router_i8 fused grid/shape "
                            f"[{rec_m},{rec_k}] {kind}({gx}x{gy}x{gz}/{tx}x{ty}x{tz})"
                        )
                    tout_b = DTYPE_BYTES[prefill_ri8.tout]
                    exp_b0 = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_b2 = max(4096, mlx_alloc_bucket(kg * rec_m * 4))
                    exp_b3 = max(4096, mlx_alloc_bucket(prefill_ri8.e_cnt * rec_k))
                    exp_b4 = max(4096, mlx_alloc_bucket(kg * prefill_ri8.e_cnt * 4))
                    exp_b5 = max(4096, mlx_alloc_bucket(rec_k * 4))
                    exp_b6 = max(4096, mlx_alloc_bucket(rec_m * prefill_ri8.nk * 4))
                    exp_b7 = max(4096, mlx_alloc_bucket(rec_m * prefill_ri8.nk * tout_b))
                    exp_b8 = max(4096, mlx_alloc_bucket(rec_m * tout_b))
                    if (
                        bm.get("b0") != exp_b0 or bm.get("b2") != exp_b2 or bm.get("b3") != exp_b3
                        or bm.get("b4") != exp_b4 or bm.get("b5") != exp_b5 or bm.get("b6") != exp_b6
                        or bm.get("b7") != exp_b7 or bm.get("b8") != exp_b8
                    ):
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): recorded b0={bm.get('b0')} != expected prefill_router_i8 b0={exp_b0} (M={rec_m}, K={rec_k})"
                        )
                    n_dim = rec_m
                    k_dim = rec_k
                elif prefill_ri8.kind == "splitn_gemm":
                    mc = C1_SHAPE2_RE.search(cbytes)
                    if not mc:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8=[M,K] in '{cbytes}'")
                    rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                    exp_tx = prefill_ri8.nsg_t * 32
                    exp_gx = ((prefill_ri8.e_cnt + prefill_ri8.bn_t - 1) // prefill_ri8.bn_t) * exp_tx
                    exp_gy = (rec_m + prefill_ri8.bm_t - 1) // prefill_ri8.bm_t
                    if kind != "th" or rec_k != prefill_ri8.k_dim or gx != exp_gx or gy != exp_gy or gz != prefill_ri8.split_k or tx != exp_tx or ty != 1 or tz != 1:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): unexpected splitn_gemm_i8 grid/shape "
                            f"[{rec_m},{rec_k}] {kind}({gx}x{gy}x{gz}/{tx}x{ty}x{tz})"
                        )
                    exp_b0 = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_b2 = max(4096, mlx_alloc_bucket(kg * rec_m * 4))
                    exp_b3 = max(4096, mlx_alloc_bucket(prefill_ri8.e_cnt * rec_k))
                    exp_b4 = max(4096, mlx_alloc_bucket(kg * prefill_ri8.e_cnt * 4))
                    exp_b5 = max(4096, mlx_alloc_bucket(prefill_ri8.split_k * rec_m * prefill_ri8.e_cnt * 4))
                    if (
                        bm.get("b0") != exp_b0 or bm.get("b2") != exp_b2 or bm.get("b3") != exp_b3
                        or bm.get("b4") != exp_b4 or bm.get("b5") != exp_b5
                    ):
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): recorded b0={bm.get('b0')}/b5={bm.get('b5')} != expected splitn_gemm_i8 ({exp_b0}/{exp_b5}) for M={rec_m}"
                        )
                    n_dim = rec_m
                    k_dim = rec_k
                else:
                    mc = C2_SHAPE_RE.search(cbytes)
                    if not mc:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing c2:8=[M,K] in '{cbytes}'")
                    rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                    if kind != "th" or rec_k != prefill_ri8.k_dim or gx != rec_m * 32 or gy != 1 or gz != 1 or tx != 32 or ty != 1 or tz != 1:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): unexpected splitn_softmax_i8 grid/shape "
                            f"[{rec_m},{rec_k}] {kind}({gx}x{gy}x{gz}/{tx}x{ty}x{tz})"
                        )
                    tout_b = DTYPE_BYTES[prefill_ri8.tout]
                    exp_b0 = max(4096, mlx_alloc_bucket(prefill_ri8.split_k * rec_m * prefill_ri8.e_cnt * 4))
                    exp_b1 = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_b3 = max(4096, mlx_alloc_bucket(kg * rec_m * 4))
                    exp_b4 = max(4096, mlx_alloc_bucket(rec_k * 4))
                    exp_b5 = max(4096, mlx_alloc_bucket(rec_m * prefill_ri8.nk * 4))
                    exp_b6 = max(4096, mlx_alloc_bucket(rec_m * prefill_ri8.nk * tout_b))
                    exp_b7 = max(4096, mlx_alloc_bucket(rec_m * tout_b))
                    if (
                        bm.get("b0") != exp_b0 or bm.get("b1") != exp_b1 or bm.get("b3") != exp_b3
                        or bm.get("b4") != exp_b4 or bm.get("b5") != exp_b5 or bm.get("b6") != exp_b6
                        or bm.get("b7") != exp_b7
                    ):
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): recorded b0={bm.get('b0')}/b1={bm.get('b1')} != expected splitn_softmax_i8 ({exp_b0}/{exp_b1}) for M={rec_m}"
                        )
                    n_dim = rec_m
                    k_dim = rec_k
            elif route_b256 is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                if route_b256.stage == "tiles":
                    mc = C1_PAIRS_RE.search(cbytes)
                    if not mc:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing c1:4=[P] in '{cbytes}'")
                    pairs = int(mc.group(1))
                    if kind != "th" or gx != 512 or gy != 1 or gz != 1 or tx != 512 or ty != 1 or tz != 1 or pairs <= 0 or pairs > sizes.route_b256_single_tg_max_pairs:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_tiles_b256 grid/P={pairs}")
                    max_t = (pairs + route_b256.bm - 1) // route_b256.bm + min(route_b256.e_cnt, pairs)
                    exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                    exp_t = max(4096, mlx_alloc_bucket(max_t * 16))
                    if bm.get("b0") != exp_p or bm.get("b2") != exp_t or bm.get("b3") != 4096 or bm.get("b4") != exp_p or bm.get("b5") != exp_p:
                        raise ValueError(f"Detail line {dline_no} ({p}): route_tiles_b256 buffer mismatch in '{bufs}' (P={pairs}, max_t={max_t})")
                    n_dim = pairs
                    k_dim = max_t
                elif route_b256.stage == "hist":
                    mc = C1_PAIRS_RE.search(cbytes)
                    if not mc:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing c1:4=[P] in '{cbytes}'")
                    pairs = int(mc.group(1))
                    exp_gx = route_b256.ntg * 512
                    if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != 512 or ty != 1 or tz != 1 or pairs <= 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_hist_b256 grid/P={pairs}")
                    exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                    exp_tgc = max(4096, mlx_alloc_bucket(route_b256.ntg * route_b256.e_cnt * 4))
                    exp_sgo = max(4096, mlx_alloc_bucket(route_b256.ntg * 16 * route_b256.e_cnt * 4))
                    if bm.get("b0") != exp_p or bm.get("b2") != exp_tgc or bm.get("b3") != exp_sgo:
                        raise ValueError(f"Detail line {dline_no} ({p}): route_hist_b256 buffer mismatch in '{bufs}' (P={pairs})")
                    n_dim = pairs
                    k_dim = route_b256.ntg
                elif route_b256.stage == "scan":
                    if kind != "th" or gx != 512 or gy != 1 or gz != 1 or tx != 512 or ty != 1 or tz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_scan_b256 grid")
                    exp_tgc = max(4096, mlx_alloc_bucket(route_b256.ntg * route_b256.e_cnt * 4))
                    b1_val = bm.get("b1", 0)
                    if bm.get("b0") != exp_tgc or bm.get("b2") != 4096 or bm.get("b3") != exp_tgc:
                        raise ValueError(f"Detail line {dline_no} ({p}): route_scan_b256 tg_cnt/tcount/tg_base mismatch in '{bufs}'")
                    paired = hist_b256_by_b1.get(b1_val)
                    if not paired:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): route_scan_b256 b1={b1_val} has no paired hint8_moe_route_hist_b256 bucket"
                        )
                    sum_pc = sum(x[1] for x in paired)
                    sum_sc = sum(x[2] for x in paired)
                    if sum_pc != pc or sum_sc != sc:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): route_scan_b256 b1={b1_val} counts ({pc},{sc}) != paired hist_b256 counts ({sum_pc},{sum_sc})"
                        )
                    n_dim = max(x[0] for x in paired)
                    k_dim = min(x[0] for x in paired)
                else:
                    mc = C1_PAIRS_RE.search(cbytes)
                    if not mc:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing c1:4=[P] in '{cbytes}'")
                    pairs = int(mc.group(1))
                    exp_gx = route_b256.ntg * 512
                    if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != 512 or ty != 1 or tz != 1 or pairs <= 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_scatter_b256 grid/P={pairs}")
                    exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                    exp_tgc = max(4096, mlx_alloc_bucket(route_b256.ntg * route_b256.e_cnt * 4))
                    exp_sgo = max(4096, mlx_alloc_bucket(route_b256.ntg * 16 * route_b256.e_cnt * 4))
                    if bm.get("b0") != exp_p or bm.get("b2") != exp_tgc or bm.get("b3") != exp_sgo or bm.get("b4") != exp_p or bm.get("b5") != exp_p:
                        raise ValueError(f"Detail line {dline_no} ({p}): route_scatter_b256 buffer mismatch in '{bufs}' (P={pairs})")
                    n_dim = pairs
                    k_dim = route_b256.ntg
            elif route_par is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_PAIRS_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:4=[P] in '{cbytes}'")
                pairs = int(mc.group(1))
                if route_par.stage == "fast_inv":
                    if kind != "th" or gx != 256 or gy != 1 or gz != 1 or tx != 256 or ty != 1 or tz != 1 or pairs <= 0 or pairs > sizes.route_par_fast_max_pairs:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_par_fast_inv grid/P={pairs}")
                    max_t = max(1, min(route_par.e_cnt, pairs) + pairs // route_par.tile_bm)
                    exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                    exp_t = max(4096, mlx_alloc_bucket(max_t * 16))
                    if (
                        bm.get("b0") != exp_p or bm.get("b2") != exp_p or bm.get("b3") != exp_p
                        or bm.get("b4") != exp_t or bm.get("b5") != 4096 or bm.get("b6") != exp_p
                    ):
                        raise ValueError(f"Detail line {dline_no} ({p}): route_par_fast_inv buffer mismatch in '{bufs}' (P={pairs}, max_t={max_t})")
                    n_dim = pairs
                    k_dim = max_t
                elif route_par.stage == "pass1":
                    nb = (pairs + 255) // 256
                    if kind != "th" or gx != nb * 256 or gy != 1 or gz != 1 or tx != 256 or ty != 1 or tz != 1 or pairs <= sizes.route_par_fast_max_pairs or pairs > sizes.route_par_max_pairs:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_par_pass1 grid/P={pairs}")
                    exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                    exp_lr = max(4096, mlx_alloc_bucket(pairs))
                    exp_bh = max(4096, mlx_alloc_bucket(nb * route_par.e_cnt * 4))
                    if bm.get("b0") != exp_p or bm.get("b2") != exp_lr or bm.get("b3") != exp_bh:
                        raise ValueError(f"Detail line {dline_no} ({p}): route_par_pass1 buffer mismatch in '{bufs}' (P={pairs}, nb={nb})")
                    n_dim = pairs
                    k_dim = nb
                else:
                    nb = (pairs + 255) // 256
                    if kind != "th" or gx != nb * 256 or gy != 1 or gz != 1 or tx != 256 or ty != 1 or tz != 1 or pairs <= sizes.route_par_fast_max_pairs or pairs > sizes.route_par_max_pairs:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected route_par_pass2_inv grid/P={pairs}")
                    max_t = max(1, min(route_par.e_cnt, pairs) + pairs // route_par.tile_bm)
                    exp_p = max(4096, mlx_alloc_bucket(pairs * 4))
                    exp_lr = max(4096, mlx_alloc_bucket(pairs))
                    exp_bh = max(4096, mlx_alloc_bucket(nb * route_par.e_cnt * 4))
                    exp_t = max(4096, mlx_alloc_bucket(max_t * 16))
                    if (
                        bm.get("b0") != exp_p or bm.get("b2") != exp_lr or bm.get("b3") != exp_bh
                        or bm.get("b4") != exp_p or bm.get("b5") != exp_p or bm.get("b6") != exp_t
                        or bm.get("b7") != 4096 or bm.get("b8") != exp_p
                    ):
                        raise ValueError(f"Detail line {dline_no} ({p}): route_par_pass2_inv buffer mismatch in '{bufs}' (P={pairs}, nb={nb}, max_t={max_t})")
                    n_dim = pairs
                    k_dim = max_t
            elif det5_bt is not None:
                if kind != "th" or gx != det5_bt.max_ovf or gy != 1 or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected det5_build_table grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                exp_ovf = max(4096, mlx_alloc_bucket(det5_bt.max_ovf * 4))
                exp_ht = max(4096, mlx_alloc_bucket(det5_bt.ht_size * 4))
                exp_bl = max(4096, mlx_alloc_bucket(det5_bt.bloom_words * 4))
                if (
                    bm.get("b0") != exp_ovf
                    or bm.get("b1") != exp_ovf
                    or bm.get("b2") != 4096
                    or bm.get("b3") != exp_ht
                    or bm.get("b4") != exp_ht
                    or bm.get("b5") != exp_bl
                    or bm.get("b6") != 4096
                ):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): det5_build_table buffer mismatch in '{bufs}' "
                        f"(expected b0/b1={exp_ovf}, b2/b6=4096, b3/b4={exp_ht}, b5={exp_bl})"
                    )
                n_dim = det5_bt.max_ovf
                k_dim = det5_bt.ht_size
            elif det5_fin is not None:
                exp_c_tot = det5_fin.k_out // det5_fin.vec_w
                if (
                    kind != "th"
                    or gx != exp_c_tot
                    or gz != 1
                    or tx != exp_c_tot
                    or ty != 1
                    or tz != 1
                    or gy <= 0
                    or gy > sizes.det5_max_m
                ):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected det5_fin grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                mc = C1_SHAPE2_RE.search(cbytes)
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8=[M,K_OUT] in '{cbytes}'")
                rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                if rec_m != gy or rec_k != det5_fin.k_out:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded shape [{rec_m},{rec_k}] != [gy={gy},K_OUT={det5_fin.k_out}]"
                    )
                exp_ya = max(4096, mlx_alloc_bucket(rec_m * rec_k * 4))
                exp_ht = max(4096, mlx_alloc_bucket(sizes.det5_ht_size * 4))
                exp_bl = max(4096, mlx_alloc_bucket(sizes.det5_bloom_words * 4))
                exp_y = max(4096, mlx_alloc_bucket(rec_m * rec_k * DTYPE_BYTES[det5_fin.out_t]))
                if (
                    bm.get("b0") != exp_ya
                    or bm.get("b2") != exp_ht
                    or bm.get("b3") != exp_ht
                    or bm.get("b4") != exp_bl
                    or bm.get("b5") != 4096
                ):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): det5_fin buffer mismatch in '{bufs}' "
                        f"(expected b0={exp_ya}, b2/b3={exp_ht}, b4={exp_bl}, b5=4096 for M={rec_m})"
                    )
                if det5_fin.with_shared:
                    sh_b = DTYPE_BYTES[det5_fin.sh_t]
                    exp_sh = max(4096, mlx_alloc_bucket(rec_m * rec_k * sh_b))
                    exp_gt = max(4096, mlx_alloc_bucket(rec_m * sh_b))
                    if bm.get("b6") != exp_sh or bm.get("b7") != exp_gt or bm.get("b8") != exp_y:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): det5_fin_shared buffer mismatch in '{bufs}' "
                            f"(expected b6={exp_sh}, b7={exp_gt}, b8={exp_y} for M={rec_m})"
                        )
                else:
                    if bm.get("b6") != exp_y:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): det5_fin buffer mismatch in '{bufs}' "
                            f"(expected b6={exp_y} for M={rec_m})"
                        )
                n_dim = rec_m
                k_dim = rec_k
            elif hint4l_dec is not None:
                n_dim = hint4l_dec.m_tok
                k_dim = hint4l_dec.k_dim
            elif qsa is not None:
                if base == "tnx_qsa_prep_idx_q":
                    if kind != "th" or tx != 128 or ty != 1 or tz != 1 or gy != 1 or gz != 1 or (gx % 128) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected prep_idx_q grid/tg")
                    n_q = gx // 128
                    mb6 = B6_LEN_RE.search(bufs)
                    if not mb6:
                        raise ValueError(f"Detail line {dline_no} ({p}): missing b6 in '{bufs}'")
                    exp_out = max(4096, mlx_alloc_bucket(sizes.qsa_idx_heads * n_q * sizes.qsa_idx_dim * 2))
                    if int(mb6.group(1)) != exp_out:
                        raise ValueError(f"Detail line {dline_no} ({p}): prep_idx_q b6={mb6.group(1)} != {exp_out} (n_q={n_q})")
                    n_dim = n_q
                    k_dim = sizes.qsa_idx_dim
                elif base == "tnx_qsa_kvstats_part":
                    if kind != "th" or tx != 32 or ty != 8 or tz != 1 or gz != 1 or (gx % 32) != 0 or (gy % 8) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected kvstats_part grid/tg")
                    mc = C1_SHAPE4_RE.search(cbytes)
                    mb0, mb3, mb6 = B0_LEN_RE.search(bufs), B3_LEN_RE.search(bufs), B6_LEN_RE.search(bufs)
                    if not (mc and mb0 and mb3 and mb6):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing kvstats_part shape/bufs in '{bufs}' | '{cbytes}'")
                    b_s, hkv, kv_len, hd = (int(mc.group(i)) for i in (1, 2, 3, 4))
                    n_splits = gx // 32
                    exp_splits = min(64, (kv_len + 255) // 256)
                    if b_s != 1 or hd != sizes.qsa_head_dim or gy != 2 * hkv * 8 or n_splits != exp_splits:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): kvstats_part shape/splits mismatch "
                            f"[{b_s},{hkv},{kv_len},{hd}] gy={gy} n_splits={n_splits} exp_splits={exp_splits}"
                        )
                    raw_kv = hkv * kv_len * hd * 2
                    exp_part = max(4096, mlx_alloc_bucket(2 * hkv * n_splits * hd * 4))
                    if int(mb0.group(1)) < raw_kv or int(mb3.group(1)) < raw_kv or int(mb6.group(1)) != exp_part:
                        raise ValueError(f"Detail line {dline_no} ({p}): kvstats_part buffer mismatch in '{bufs}' (need b0/b3>={raw_kv}, b6={exp_part})")
                    n_dim = kv_len
                    k_dim = n_splits
                elif base == "tnx_qsa_kvstats_merge":
                    if kind != "th" or gx != sizes.qsa_head_dim or tx != sizes.qsa_head_dim or ty != 1 or tz != 1 or gz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected kvstats_merge grid/tg")
                    mc = C1_SHAPE4_RE.search(cbytes)
                    mb0, mb3, mb4 = B0_LEN_RE.search(bufs), B3_LEN_RE.search(bufs), B4_LEN_RE.search(bufs)
                    if not (mc and mb0 and mb3 and mb4):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing kvstats_merge shape/bufs")
                    two, hkv, n_splits, hd = (int(mc.group(i)) for i in (1, 2, 3, 4))
                    if two != 2 or hkv != gy or hd != sizes.qsa_head_dim:
                        raise ValueError(f"Detail line {dline_no} ({p}): kvstats_merge shape mismatch")
                    exp_part = max(4096, mlx_alloc_bucket(2 * hkv * n_splits * hd * 4))
                    exp_stat = max(4096, mlx_alloc_bucket(hkv * hd * 4))
                    if int(mb0.group(1)) != exp_part or int(mb3.group(1)) != exp_stat or int(mb4.group(1)) != exp_stat:
                        raise ValueError(f"Detail line {dline_no} ({p}): kvstats_merge buffer mismatch")
                    n_dim = hkv
                    k_dim = n_splits
                elif base == "tnx_qsa_kvprep_256":
                    if kind != "th" or tx != 256 or ty != 1 or tz != 1 or gy != 1 or gz != 1 or (gx % 256) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected kvprep_256 grid/tg")
                    mc = C1_SHAPE4_RE.search(cbytes)
                    mb0, mb3, mb9, mb10, mb11 = (
                        B0_LEN_RE.search(bufs), B3_LEN_RE.search(bufs),
                        B9_LEN_RE.search(bufs), B10_LEN_RE.search(bufs), B11_LEN_RE.search(bufs),
                    )
                    if not (mc and mb0 and mb3 and mb9 and mb10 and mb11):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing kvprep_256 shape/bufs")
                    b_s, hkv, kv_len, hd = (int(mc.group(i)) for i in (1, 2, 3, 4))
                    kv_pad = ((kv_len + 3) // 4) * 4 if qsa.blk_kv else kv_len
                    exp_gx = ((hkv * kv_pad + 7) // 8) * 256
                    if b_s != 1 or hd != sizes.qsa_head_dim or gx != exp_gx:
                        raise ValueError(f"Detail line {dline_no} ({p}): kvprep_256 grid/shape mismatch gx={gx} exp={exp_gx}")
                    raw_kv = hkv * kv_len * hd * 2
                    exp_q = max(4096, mlx_alloc_bucket(hkv * kv_pad * hd))
                    exp_s = max(4096, mlx_alloc_bucket(hkv * kv_pad * 4))
                    if (
                        int(mb0.group(1)) < raw_kv or int(mb3.group(1)) < raw_kv
                        or int(mb9.group(1)) != exp_q or int(mb10.group(1)) != exp_s or int(mb11.group(1)) != exp_q
                    ):
                        raise ValueError(f"Detail line {dline_no} ({p}): kvprep_256 buffer mismatch in '{bufs}'")
                    n_dim = kv_len
                    k_dim = hkv
                elif base == "tnx_qsa_score_i8":
                    if kind != "th" or tx != 128 or ty != 1 or tz != 1 or gz != 1 or (gx % 128) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected score_i8 grid/tg")
                    mc1 = C1_SHAPE4_RE.search(cbytes)
                    mc4 = C4_SHAPE3_RE.search(cbytes)
                    mb0, mb2, mb3, mb5, mb7 = (
                        B0_LEN_RE.search(bufs), B2_LEN_RE.search(bufs),
                        B3_LEN_RE.search(bufs), B5_LEN_RE.search(bufs), B7_LEN_RE.search(bufs),
                    )
                    if not (mc1 and mc4 and mb0 and mb2 and mb3 and mb5 and mb7):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing score_i8 shape/bufs")
                    b_s, nh, rows_q, d_q = (int(mc1.group(i)) for i in (1, 2, 3, 4))
                    bp, nb, d_p = (int(mc4.group(i)) for i in (1, 2, 3))
                    if b_s != 1 or bp != 1 or nh != sizes.qsa_idx_heads or d_q != sizes.qsa_idx_dim or d_p != sizes.qsa_idx_dim:
                        raise ValueError(f"Detail line {dline_no} ({p}): score_i8 shape mismatch")
                    if gy != (rows_q + 63) // 64:
                        raise ValueError(f"Detail line {dline_no} ({p}): score_i8 gy={gy} != ceil({rows_q}/64)")
                    exp_qq = max(4096, mlx_alloc_bucket(nh * rows_q * d_q))
                    exp_qs = max(4096, mlx_alloc_bucket(nh * rows_q * 4))
                    exp_pq = max(4096, mlx_alloc_bucket(nb * d_p))
                    exp_ps = max(4096, mlx_alloc_bucket(nb * 4))
                    exp_out = max(4096, mlx_alloc_bucket(rows_q * nb * DTYPE_BYTES[qsa.elem_t]))
                    if (
                        int(mb0.group(1)) != exp_qq or int(mb2.group(1)) != exp_qs
                        or int(mb3.group(1)) != exp_pq or int(mb5.group(1)) != exp_ps or int(mb7.group(1)) != exp_out
                    ):
                        raise ValueError(f"Detail line {dline_no} ({p}): score_i8 buffer mismatch in '{bufs}'")
                    n_dim = rows_q
                    k_dim = nb
                elif base == "tnx_qsa_select_packed":
                    if kind != "th" or gx != qsa.tgs or tx != qsa.tgs or ty != 1 or tz != 1 or gz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected select_packed grid/tg")
                    mc1 = C1_SHAPE3_RE.search(cbytes)
                    mb0, mb3 = B0_LEN_RE.search(bufs), B3_LEN_RE.search(bufs)
                    if not (mc1 and mb0 and mb3):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing select_packed shape/bufs")
                    b_s, seq_len, nb = (int(mc1.group(i)) for i in (1, 2, 3))
                    if b_s != 1 or seq_len != gy:
                        raise ValueError(f"Detail line {dline_no} ({p}): select_packed shape mismatch seq_len={seq_len} gy={gy}")
                    esz = DTYPE_BYTES[qsa.elem_t]
                    exp_sc = max(4096, mlx_alloc_bucket(seq_len * nb * esz))
                    exp_ids = max(4096, mlx_alloc_bucket(seq_len * qsa.topk * 4))
                    if int(mb0.group(1)) != exp_sc or int(mb3.group(1)) != exp_ids:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): recorded b0={mb0.group(1)}/b3={mb3.group(1)} != "
                            f"expected select_packed ({exp_sc}/{exp_ids}) for seq={seq_len}, nb={nb}, K={qsa.topk}"
                        )
                    n_dim = seq_len
                    k_dim = nb
                elif base == "tnx_qsa_prefill_nax_i8_paired":
                    if kind != "th" or tx != 128 or ty != 1 or tz != 1 or gz != 1 or (gx % 128) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected prefill_nax_i8_paired grid/tg")
                    mc1 = C1_SHAPE4_RE.search(cbytes)
                    mb0, mb2, mb3, mb8, mb11 = (
                        B0_LEN_RE.search(bufs), B2_LEN_RE.search(bufs),
                        B3_LEN_RE.search(bufs), B8_LEN_RE.search(bufs), B11_LEN_RE.search(bufs),
                    )
                    if not (mc1 and mb0 and mb2 and mb3 and mb8 and mb11):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing prefill_nax_i8_paired shape/bufs")
                    b_s, hq, q_len, hd = (int(mc1.group(i)) for i in (1, 2, 3, 4))
                    hkv = gy
                    if b_s != 1 or hd != sizes.qsa_head_dim or hq != hkv * qsa.gqa or gx != ((q_len + 1) // 2) * 128:
                        raise ValueError(f"Detail line {dline_no} ({p}): prefill_nax_i8_paired grid/shape mismatch")
                    exp_qq = max(4096, mlx_alloc_bucket(hq * q_len * hd))
                    exp_qs = max(4096, mlx_alloc_bucket(hq * q_len * 4))
                    exp_blk = max(4096, mlx_alloc_bucket(q_len * qsa.topk * 4))
                    exp_out = max(4096, mlx_alloc_bucket(hq * q_len * hd * 2))
                    if (
                        int(mb0.group(1)) != exp_qq or int(mb2.group(1)) != exp_qs
                        or int(mb8.group(1)) != exp_blk or int(mb11.group(1)) != exp_out
                    ):
                        raise ValueError(f"Detail line {dline_no} ({p}): prefill_nax_i8_paired buffer mismatch")
                    kv_len_est = q_len if q_len >= 256 else 256
                    exp_kq = max(4096, mlx_alloc_bucket(hkv * kv_len_est * hd))
                    if int(mb3.group(1)) != exp_kq:
                        raise ValueError(f"Detail line {dline_no} ({p}): prefill_nax_i8_paired b3={mb3.group(1)} != {exp_kq}")
                    n_dim = q_len
                    k_dim = kv_len_est
                elif base == "tnx_qsa_decode_parts":
                    if kind != "th" or tx != 256 or ty != 1 or tz != 1 or gz != 1 or (gx % 256) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected decode_parts grid/tg")
                    ns = gx // 256
                    hkv = gy
                    hq = hkv * qsa.gqa
                    mb0, mb2, mb9, mb10 = (
                        B0_LEN_RE.search(bufs), B2_LEN_RE.search(bufs),
                        B9_LEN_RE.search(bufs), B10_LEN_RE.search(bufs),
                    )
                    if not (mb0 and mb2 and mb9 and mb10):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing decode_parts bufs")
                    exp_q = max(4096, mlx_alloc_bucket(hq * sizes.qsa_head_dim * 2))
                    exp_pacc = max(4096, mlx_alloc_bucket(hq * ns * sizes.qsa_head_dim * 4))
                    exp_pml = max(4096, mlx_alloc_bucket(hq * ns * 2 * 4))
                    if int(mb0.group(1)) != exp_q or int(mb9.group(1)) != exp_pacc or int(mb10.group(1)) != exp_pml:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): decode_parts buffer mismatch in '{bufs}' "
                            f"(expected b0={exp_q}, b9={exp_pacc}, b10={exp_pml} for hkv={hkv}, ns={ns})"
                        )
                    n_dim = ns
                    k_dim = hkv
                elif base == "tnx_qsa_decode_merge":
                    if kind != "th" or tx != 256 or ty != 1 or tz != 1 or gy != 1 or gz != 1 or (gx % 256) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected decode_merge grid/tg")
                    hq = gx // 256
                    mb0, mb1, mb2 = B0_LEN_RE.search(bufs), B1_LEN_RE.search(bufs), B2_LEN_RE.search(bufs)
                    if not (mb0 and mb1 and mb2):
                        raise ValueError(f"Detail line {dline_no} ({p}): missing decode_merge bufs")
                    exp_pacc = max(4096, mlx_alloc_bucket(hq * qsa.ns * sizes.qsa_head_dim * 4))
                    exp_pml = max(4096, mlx_alloc_bucket(hq * qsa.ns * 2 * 4))
                    exp_out = max(4096, mlx_alloc_bucket(hq * sizes.qsa_head_dim * 2))
                    if int(mb0.group(1)) != exp_pacc or int(mb1.group(1)) != exp_pml or int(mb2.group(1)) != exp_out:
                        raise ValueError(f"Detail line {dline_no} ({p}): decode_merge buffer mismatch")
                    n_dim = hq
                    k_dim = qsa.ns
            elif router_sm is not None:
                if (
                    kind != "th"
                    or gx != router_sm.tg
                    or gz != 1
                    or tx != router_sm.tg
                    or ty != 1
                    or tz != 1
                    or gy <= 0
                    or gy > sizes.router_max_m
                ):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected router_softmax grid/tg {kind}({gx}x{gy}/{tx}x{ty})"
                    )
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                out_b = DTYPE_BYTES[router_sm.tout]
                exp_b0 = max(4096, mlx_alloc_bucket(gy * router_sm.ne * out_b))
                if bm.get("b0") != exp_b0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): router_softmax b0={bm.get('b0')} != expected {exp_b0} (M={gy}, NE={router_sm.ne})"
                    )
                if router_sm.has_gate:
                    exp_b1 = max(4096, mlx_alloc_bucket(gy * router_sm.gate_k * out_b))
                    if bm.get("b1") != exp_b1:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): router_softmax_gate b1={bm.get('b1')} != expected {exp_b1} (M={gy}, GK={router_sm.gate_k})"
                        )
                n_dim = gy
                k_dim = router_sm.gate_k if router_sm.has_gate else router_sm.ne
            elif gdn_replay is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                if kind != "th" or gx != 32 or gy != gdn_replay.dv or gz != gdn_replay.hv or tx != 32 or ty != 4 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected gdn_decode_replay grid/tg {kind}({gx}x{gy}x{gz}/{tx}x{ty}x{tz})"
                    )
                st_bytes = gdn_replay.hv * gdn_replay.dv * gdn_replay.dk * DTYPE_BYTES[gdn_replay.st_t]
                conv_row_bytes = gdn_replay.conv_c * DTYPE_BYTES[gdn_replay.st_t]
                conv_out_bytes = sizes.gdn_conv_state_rows * conv_row_bytes
                pk_step = gdn_replay.hk * gdn_replay.dk * 4
                if bm.get("b0") != st_bytes or bm.get("b8") != st_bytes or bm.get("b9") != conv_out_bytes:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): gdn_decode_replay state/conv buffer size mismatch in '{bufs}'"
                    )
                b1 = bm.get("b1", 0)
                b2 = bm.get("b2", 0)
                b6 = bm.get("b6", 0)
                if b1 <= 0 or (b1 % pk_step) != 0 or b2 != 2 * b1 or b6 <= 0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): gdn_decode_replay pk/pv/conv_in buffer mismatch b1={b1} b2={b2} b6={b6}"
                    )
                # Intersect MLX pool buckets of pk (b1 = bucket(T * pk_step)) and conv_in
                # (b6 = bucket((T + CONV_STATE_ROWS) * conv_row_bytes)) so T=5 vs T=6 and T=9 vs T=12
                # never merge, and store exact [t_min, t_max] in (k_dim, n_dim).
                max_t = b1 // pk_step
                cand_ts = [
                    t
                    for t in range(1, max_t + 1)
                    if max(4096, mlx_alloc_bucket(t * pk_step)) == b1
                    and max(4096, mlx_alloc_bucket((t + sizes.gdn_conv_state_rows) * conv_row_bytes)) == b6
                ]
                if not cand_ts:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): gdn_decode_replay b1={b1} and b6={b6} disagree on T"
                    )
                n_dim = cand_ts[-1]
                k_dim = cand_ts[0]
            elif gdn_rot_ab is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                exp_gx = (1 + (2 * gdn_rot_ab.hv) // 16) * 256
                if kind != "th" or gx != exp_gx or gy <= 0 or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected gdn_rot_and_ab grid/tg {kind}({gx}x{gy}/{tx})"
                    )
                rt_b = DTYPE_BYTES[gdn_rot_ab.rot_t]
                exp_b0 = max(4096, mlx_alloc_bucket(gy * gdn_rot_ab.k_dim * rt_b))
                exp_b1 = max(4096, mlx_alloc_bucket(gdn_rot_ab.k_dim * 2 * gdn_rot_ab.hv * rt_b))
                if bm.get("b0") != exp_b0 or bm.get("b1") != exp_b1 or bm.get("b2") != exp_b0:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={bm.get('b0')} != expected gdn_rot_and_ab b0={exp_b0} (M={gy}, K={gdn_rot_ab.k_dim})"
                    )
                n_dim = gy
                k_dim = gdn_rot_ab.k_dim
            elif gdn_ngq is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_16_SHAPE_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:16 shape in '{cbytes}'")
                rec_b, rec_m, rec_hv, rec_dv = (int(mc.group(i)) for i in range(1, 5))
                if rec_b != 1 or rec_hv != gdn_ngq.hv or rec_dv != 128 or rec_m <= 0:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c1:16=[{rec_b},{rec_m},{rec_hv},{rec_dv}]")
                exp_gx = (gdn_ngq.hv // 2) * 256
                exp_gy = (rec_m + 8 * gdn_ngq.rows_per_sg - 1) // (8 * gdn_ngq.rows_per_sg)
                if kind != "th" or gx != exp_gx or gy != exp_gy or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected gdn_ngq grid/tg {kind}({gx}x{gy}/{tx}) for M={rec_m}, RPS={gdn_ngq.rows_per_sg}"
                    )
                exp_b0 = max(4096, mlx_alloc_bucket(rec_m * gdn_ngq.hv * 128 * DTYPE_BYTES[gdn_ngq.yt]))
                exp_b4 = max(4096, mlx_alloc_bucket(rec_m * gdn_ngq.hv * 128))
                exp_b5 = max(4096, mlx_alloc_bucket((gdn_ngq.hv // 2) * rec_m * 4))
                if bm.get("b0") != exp_b0 or bm.get("b4") != exp_b4 or bm.get("b5") != exp_b5:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={bm.get('b0')} != expected gdn_ngq b0={exp_b0} (M={rec_m})"
                    )
                n_dim = rec_m
                k_dim = gdn_ngq.hv * 128
            elif gdn_wy_prep is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_12_SHAPE_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:12 shape in '{cbytes}'")
                rec_b, rec_s, rec_str = int(mc.group(1)), int(mc.group(2)), int(mc.group(3))
                if rec_b != 1 or rec_s <= 0 or rec_str != gdn_wy_prep.qkv_stride:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c1:12=[{rec_b},{rec_s},{rec_str}]")
                nc = (rec_s + 63) // 64
                exp_gx = gdn_wy_prep.hk * 256
                if kind != "th" or gx != exp_gx or gy != nc or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected gdn_wy_prep grid/tg {kind}({gx}x{gy}/{tx}) for S={rec_s}"
                    )
                in_b = DTYPE_BYTES[gdn_wy_prep.in_t]
                exp_b0 = max(4096, mlx_alloc_bucket(rec_s * gdn_wy_prep.qkv_stride * in_b))
                exp_b10 = max(4096, mlx_alloc_bucket(gdn_wy_prep.hv * nc * 64 * 128 * in_b))
                exp_b12 = max(4096, mlx_alloc_bucket(gdn_wy_prep.hv * nc * 64 * 64 * in_b))
                exp_b13 = max(4096, mlx_alloc_bucket(gdn_wy_prep.hv * nc * 64 * 4))
                if bm.get("b0") != exp_b0 or bm.get("b10") != exp_b10 or bm.get("b12") != exp_b12 or bm.get("b13") != exp_b13:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): recorded b0={bm.get('b0')} != expected gdn_wy_prep b0={exp_b0} (S={rec_s}, nc={nc})"
                    )
                n_dim = rec_s
                k_dim = nc
            elif gdn_wy_so is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C6_16_SHAPE_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c6:16 shape in '{cbytes}'")
                rec_b, rec_hv, rec_nc, rec_bt = (int(mc.group(i)) for i in range(1, 5))
                if rec_b != 1 or rec_hv != gdn_wy_so.hv or rec_bt != 64 or rec_nc <= 0:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c6:16=[{rec_b},{rec_hv},{rec_nc},{rec_bt}]")
                exp_tx = gdn_wy_so.serial_nsg * 32
                exp_gx = gdn_wy_so.hv * gdn_wy_so.dv_split * exp_tx
                if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected gdn_wy_state_out grid/tg {kind}({gx}x{gy}/{tx})"
                    )
                out_b = DTYPE_BYTES[gdn_wy_so.out_t]
                st_b = DTYPE_BYTES[gdn_wy_so.st_t]
                exp_b0 = max(4096, mlx_alloc_bucket(rec_nc * 64 * gdn_wy_so.hk * 128 * out_b))
                exp_b2 = max(4096, mlx_alloc_bucket(gdn_wy_so.hv * rec_nc * 64 * 128 * out_b))
                exp_b5 = max(4096, mlx_alloc_bucket(gdn_wy_so.hv * rec_nc * 64 * 4))
                exp_b10 = gdn_wy_so.hv * 128 * 128 * st_b
                if bm.get("b0") != exp_b0 or bm.get("b2") != exp_b2 or bm.get("b5") != exp_b5 or bm.get("b10") != exp_b10:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): gdn_wy_state_out buffer size mismatch in '{bufs}' (nc={rec_nc})"
                    )
                if gdn_wy_so.s_out_t:
                    b9 = bm.get("b9", 0)
                    rec_s = wy_prep_seq_by_nc_b9.get((rec_nc, b9))
                    if rec_s is None:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): could not join S_out from wy_prep for (n_chunks={rec_nc}, b9={b9})"
                        )
                else:
                    rec_s = rec_nc * 64
                    exp_b9 = max(4096, mlx_alloc_bucket(rec_s * gdn_wy_so.hv * 128 * out_b))
                    if bm.get("b9") != exp_b9:
                        raise ValueError(
                            f"Detail line {dline_no} ({p}): gdn_wy_state_out aligned b9={bm.get('b9')} != {exp_b9}"
                        )
                n_dim = rec_s
                k_dim = rec_nc
            elif gdn_d1d is not None:
                if kind != "th" or gx != 32 or gy != (gdn_d1d.hv // 2) * 32 or gz != 1 or tx != 32 or ty != 32 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected gdn_decode_1disp_strided grid/tg {kind}({gx}x{gy}x{gz}/{tx}x{ty}x{tz})"
                    )
                n_dim = gdn_d1d.tl
                k_dim = gdn_d1d.qs_stride
            elif hc_l1 is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_12_SHAPE_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:12 shape in '{cbytes}'")
                rec_b, rec_m, rec_k = int(mc.group(1)), int(mc.group(2)), int(mc.group(3))
                exp_k = hc_l1.hc * hc_l1.hidden
                if rec_b != 1 or rec_m <= 0 or rec_k != exp_k:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c1:12=[{rec_b},{rec_m},{rec_k}]")
                total_tgs = hc_l1.hc * (hc_l1.n_down // hc_l1.nsg + 1)
                exp_tx = hc_l1.nsg * 32
                exp_gx, exp_gy = (rec_m * exp_tx, total_tgs) if hc_l1.row_par else (total_tgs * exp_tx, rec_m)
                if kind != "th" or gx != exp_gx or gy != exp_gy or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected hc_l1_fast grid/tg {kind}({gx}x{gy}/{tx}) "
                        f"for M={rec_m}, ROW_PAR={hc_l1.row_par}"
                    )
                exp_n4 = max(4096, mlx_alloc_bucket(rec_m * exp_k * 2))
                exp_dp = max(4096, mlx_alloc_bucket(rec_m * hc_l1.hc * hc_l1.n_down * 4))
                n4_key, dp_key = ("b10", "b11") if hc_l1.with_write else ("b7", "b8")
                if bm.get("b0", 0) < rec_m * exp_k * 2 or bm.get(n4_key) != exp_n4 or bm.get(dp_key) != exp_dp:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): hc_l1_fast buffer mismatch in '{bufs}' "
                        f"(expected {n4_key}={exp_n4}, {dp_key}={exp_dp} for M={rec_m})"
                    )
                n_dim = rec_m
                k_dim = exp_k
            elif hc_l2 is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_12_SHAPE_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:12 shape in '{cbytes}'")
                rec_m, rec_np, rec_nd = int(mc.group(1)), int(mc.group(2)), int(mc.group(3))
                if rec_m <= 0 or (rec_m % hc_l2.bm) != 0 or rec_nd != sizes.hc_n_down:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c1:12=[{rec_m},{rec_np},{rec_nd}]")
                exp_tx = hc_l2.nsg * 32
                exp_gx = (hc_l2.hidden // (hc_l2.nsg * 2)) * exp_tx
                exp_gy = rec_m // hc_l2.bm
                if kind != "th" or gx != exp_gx or gy != exp_gy or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected hc_l2_u2v grid/tg {kind}({gx}x{gy}/{tx}) for M={rec_m}, BM={hc_l2.bm}"
                    )
                exp_dp = max(4096, mlx_alloc_bucket(rec_m * rec_np * rec_nd * 4))
                exp_n4 = max(4096, mlx_alloc_bucket(rec_m * hc_l2.hc * hc_l2.hidden * 2))
                exp_mx = max(4096, mlx_alloc_bucket(rec_m * hc_l2.hidden * 2))
                mx_key = "b7" if hc_l2.with_inj else "b5"
                if bm.get("b0") != exp_dp or bm.get("b4") != exp_n4 or bm.get(mx_key) != exp_mx:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): hc_l2_u2v buffer mismatch in '{bufs}' "
                        f"(expected b0={exp_dp}, b4={exp_n4}, {mx_key}={exp_mx} for M={rec_m})"
                    )
                n_dim = rec_m
                k_dim = hc_l2.hidden
            elif hc_pd is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_SHAPE2_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8 shape in '{cbytes}'")
                rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                exp_k = hc_pd.hc * hc_pd.hidden
                if rec_m <= 0 or rec_k != exp_k:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c1:8=[{rec_m},{rec_k}]")
                exp_tx = hc_pd.nsg * 32
                exp_gx = ((rec_m + hc_pd.bm - 1) // hc_pd.bm) * hc_pd.split_k * exp_tx
                if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected hc_prefill_down grid/tg {kind}({gx}x{gy}/{tx}) for M={rec_m}"
                    )
                exp_ir = max(4096, mlx_alloc_bucket(rec_m * hc_pd.hc * 4))
                exp_dp = max(4096, mlx_alloc_bucket(hc_pd.split_k * rec_m * sizes.hc_n_down * 2))
                exp_ip = max(4096, mlx_alloc_bucket(hc_pd.split_k * rec_m * hc_pd.hc * 4))
                ir_k, dp_k, ip_k = ("b9", "b10", "b11") if hc_pd.with_write else ("b6", "b7", "b8")
                if bm.get("b0", 0) < rec_m * exp_k * 2 or bm.get(ir_k) != exp_ir or bm.get(dp_k) != exp_dp or bm.get(ip_k) != exp_ip:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): hc_prefill_down buffer mismatch in '{bufs}' "
                        f"(expected {ir_k}={exp_ir}, {dp_k}={exp_dp}, {ip_k}={exp_ip} for M={rec_m})"
                    )
                n_dim = rec_m
                k_dim = exp_k
            elif hc_sq is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc1 = C1_12_SHAPE_RE.search(cbytes)
                mc3 = C3_SHAPE3_RE.search(cbytes)
                if not (mc1 and mc3):
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:12 or c3:12 in '{cbytes}'")
                rec_sk, rec_m, rec_nd = int(mc1.group(1)), int(mc1.group(2)), int(mc1.group(3))
                rec_sk2, rec_m2, rec_hc = int(mc3.group(1)), int(mc3.group(2)), int(mc3.group(3))
                if rec_sk != rec_sk2 or rec_m != rec_m2 or rec_nd != sizes.hc_n_down or rec_hc != sizes.hc_count:
                    raise ValueError(f"Detail line {dline_no} ({p}): mismatched c1/c3 shapes in '{cbytes}'")
                exp_gx = ((rec_m + 3) // 4) * 128
                if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != 128 or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected hc_silu_quant_rf_part grid/tg {kind}({gx}x{gy}/{tx}) for M={rec_m}"
                    )
                exp_b0 = max(4096, mlx_alloc_bucket(rec_sk * rec_m * rec_nd * 2))
                exp_b2 = max(4096, mlx_alloc_bucket(rec_sk * rec_m * rec_hc * 4))
                exp_b4 = max(4096, mlx_alloc_bucket(rec_m * rec_nd))
                exp_b5 = max(4096, mlx_alloc_bucket(rec_m * 4))
                exp_b6 = max(4096, mlx_alloc_bucket(rec_m * rec_hc * 2))
                if (
                    bm.get("b0") != exp_b0 or bm.get("b2") != exp_b2
                    or bm.get("b4") != exp_b4 or bm.get("b5") != exp_b5 or bm.get("b6") != exp_b6
                ):
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): hc_silu_quant_rf_part buffer mismatch in '{bufs}' (M={rec_m}, SK={rec_sk})"
                    )
                n_dim = rec_m
                k_dim = rec_sk
            elif hc_um is not None:
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                mc = C1_SHAPE2_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8 shape in '{cbytes}'")
                rec_m, rec_nd = int(mc.group(1)), int(mc.group(2))
                if rec_m <= 0 or rec_nd != sizes.hc_n_down:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected c1:8=[{rec_m},{rec_nd}]")
                exp_tx = hc_um.nsg * 32
                tm = (rec_m + hc_um.bm - 1) // hc_um.bm
                tn = hc_um.hidden // hc_um.bn
                exp_gx, exp_gy = (tn * tm * exp_tx, 1) if hc_um.hc6_swz == 1 else (tn * exp_tx, tm)
                if kind != "th" or gx != exp_gx or gy != exp_gy or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): unexpected hc_up_mix_prefill_from_h grid/tg {kind}({gx}x{gy}/{tx}) "
                        f"for M={rec_m}, BN={hc_um.bn}, SWZ={hc_um.hc6_swz}"
                    )
                exp_b0 = max(4096, mlx_alloc_bucket(rec_m * rec_nd))
                exp_b2 = max(4096, mlx_alloc_bucket(rec_m * 4))
                exp_b7 = max(4096, mlx_alloc_bucket(rec_m * hc_um.hc * 4))
                exp_b8 = max(4096, mlx_alloc_bucket(rec_m * hc_um.hidden * 2))
                if bm.get("b0") != exp_b0 or bm.get("b2") != exp_b2 or bm.get("b7") != exp_b7 or bm.get("b8") != exp_b8:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): hc_up_mix_prefill_from_h buffer mismatch in '{bufs}' (M={rec_m})"
                    )
                n_dim = rec_m
                k_dim = hc_um.bn
            elif dense_fold is not None:
                mc = C1_SHAPE2_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8=[M,K] in '{cbytes}'")
                rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                if rec_m <= 0 or rec_k != dense_fold.k_dim:
                    raise ValueError(f"Detail line {dline_no} ({p}): c1:8=[{rec_m},{rec_k}] != K={dense_fold.k_dim}")
                tm = (rec_m + dense_fold.bm - 1) // dense_fold.bm
                tn = (dense_fold.n_dim + dense_fold.bn - 1) // dense_fold.bn
                swz_w = 1 << dense_fold.swz
                grp = min(swz_w, tm)
                m_groups = ((tm + grp - 1) // grp) * grp
                if dense_fold.order2d:
                    gc = min(swz_w, tn)
                    exp_tgs = m_groups * ((tn + gc - 1) // gc) * gc
                else:
                    exp_tgs = m_groups * tn
                exp_tx = dense_fold.nsg * 32
                exp_gx = exp_tgs * dense_fold.split * exp_tx
                if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): dense_i8_fold grid/tg {kind}({gx}/{tx}) != ({exp_gx}/{exp_tx}) for M={rec_m}"
                    )
                m_dim = rec_m
                n_dim = dense_fold.n_dim
                k_dim = rec_k
            elif dense_narrow is not None:
                mc1 = C1_SHAPE2_RE.search(cbytes)
                mc3 = C3_SHAPE_RE.search(cbytes)
                if not (mc1 and mc3):
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8 or c3:8 in '{cbytes}'")
                rec_m, rec_k = int(mc1.group(1)), int(mc1.group(2))
                rec_n, rec_k2 = int(mc3.group(1)), int(mc3.group(2))
                if rec_m <= 0 or rec_n <= 0 or rec_k != rec_k2 or (rec_n % dense_narrow.bn) != 0:
                    raise ValueError(f"Detail line {dline_no} ({p}): bad dense_i8_narrow shapes [{rec_m},{rec_k}] [{rec_n},{rec_k2}]")
                exp_tx = dense_narrow.nsg * 32
                exp_gx = ((rec_m + 15) // 16) * (rec_n // dense_narrow.bn) * exp_tx
                if kind != "th" or gx != exp_gx or gy != 1 or gz != 1 or tx != exp_tx or ty != 1 or tz != 1:
                    raise ValueError(
                        f"Detail line {dline_no} ({p}): dense_i8_narrow grid/tg {kind}({gx}/{tx}) != ({exp_gx}/{exp_tx})"
                    )
                m_dim = rec_m
                n_dim = rec_n
                k_dim = rec_k
            elif quant_rot is not None:
                mc = C1_8_SHAPE_RE.search(cbytes)
                if not mc:
                    raise ValueError(f"Detail line {dline_no} ({p}): missing c1:8=[M,K] in '{cbytes}'")
                rec_m, rec_k = int(mc.group(1)), int(mc.group(2))
                if rec_m <= 0 or rec_k < 256 or (rec_k % 256) != 0:
                    raise ValueError(f"Detail line {dline_no} ({p}): invalid quant_rot [M,K]=[{rec_m},{rec_k}]")
                if quant_rot.k_tpl != 0 and rec_k != quant_rot.k_tpl:
                    raise ValueError(f"Detail line {dline_no} ({p}): recorded K={rec_k} != template K={quant_rot.k_tpl}")
                bm = {m.group(1): int(m.group(2)) for m in B_ANY_LEN_RE.finditer(bufs)}
                nb = rec_k // 256
                if bm.get("b0", 0) < rec_m * rec_k * 2:
                    raise ValueError(f"Detail line {dline_no} ({p}): b0={bm.get('b0')} < M*K*2={rec_m * rec_k * 2}")
                if quant_rot.kind == "hint8_rot":
                    exp_gx = ((nb + 3) // 4) * 128
                    if kind != "th" or gx != exp_gx or gy != rec_m or gz != 1 or tx != 128 or ty != 1 or tz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected hint8_rot grid/tg {kind}({gx}x{gy}/{tx})")
                    ot_b = DTYPE_BYTES[quant_rot.out_dtype]
                    if bm.get("b2", 0) < rec_m * rec_k * ot_b:
                        raise ValueError(f"Detail line {dline_no} ({p}): hint8_rot b2={bm.get('b2')} < M*K*sizeof(OT)={rec_m * rec_k * ot_b}")
                elif quant_rot.kind == "quant_b256_r1":
                    exp_gx = rec_m * 256
                    exp_gy = (nb + 7) // 8
                    if kind != "th" or gx != exp_gx or gy != exp_gy or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected quant_b256_r1 grid/tg {kind}({gx}x{gy}/{tx})")
                    exp_q = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_s = max(4096, mlx_alloc_bucket(nb * rec_m * 4))
                    if bm.get("b2", 0) < rec_k * 4 or bm.get("b3") != exp_q or bm.get("b4") != exp_s:
                        raise ValueError(f"Detail line {dline_no} ({p}): quant_b256_r1 buf mismatch '{bufs}' (exp b3={exp_q}, b4={exp_s} for M={rec_m}, K={rec_k})")
                elif quant_rot.kind == "quant_b256_fast":
                    exp_gx = ((rec_m + 7) // 8) * 256
                    exp_gy = (nb + 7) // 8
                    if kind != "th" or gx != exp_gx or gy != exp_gy or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected quant_b256_fast grid/tg {kind}({gx}x{gy}/{tx})")
                    exp_q = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_s = max(4096, mlx_alloc_bucket(nb * rec_m * 4))
                    if bm.get("b2", 0) < rec_k * 4 or bm.get("b3") != exp_q or bm.get("b4") != exp_s:
                        raise ValueError(f"Detail line {dline_no} ({p}): quant_b256_fast buf mismatch '{bufs}' (exp b3={exp_q}, b4={exp_s} for M={rec_m}, K={rec_k})")
                elif quant_rot.kind == "quant_smallm_b256":
                    exp_gx = nb * 32
                    if kind != "th" or gx != exp_gx or gy != rec_m or gz != 1 or tx != 32 or ty != 1 or tz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected quant_smallm_b256 grid/tg {kind}({gx}x{gy}/{tx})")
                    exp_q = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_s = max(4096, mlx_alloc_bucket(rec_m * nb * 4))
                    if bm.get("b2") != exp_q or bm.get("b3") != exp_s:
                        raise ValueError(f"Detail line {dline_no} ({p}): quant_smallm_b256 buf mismatch '{bufs}' (exp b2={exp_q}, b3={exp_s} for M={rec_m}, K={rec_k})")
                elif quant_rot.kind == "quant_moe_rot256_fast2":
                    exp_gx = ((rec_m + 63) // 64) * 256
                    if kind != "th" or gx != exp_gx or gy != nb or gz != 1 or tx != 256 or ty != 1 or tz != 1:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected quant_moe_rot256_fast2 grid/tg {kind}({gx}x{gy}/{tx})")
                    exp_q = max(4096, mlx_alloc_bucket(rec_m * rec_k))
                    exp_s = max(4096, mlx_alloc_bucket(nb * rec_m * 4))
                    if bm.get("b2") != exp_q or bm.get("b3") != exp_s:
                        raise ValueError(f"Detail line {dline_no} ({p}): quant_moe_rot256_fast2 buf mismatch '{bufs}' (exp b2={exp_q}, b3={exp_s} for M={rec_m}, K={rec_k})")
                n_dim = rec_m
                k_dim = rec_k
            elif coop_b256 is not None:
                if kind != "th" or tx != 256 or ty != 1 or tz != 1 or gz != 1 or (gx % 256) != 0:
                    raise ValueError(f"Detail line {dline_no} ({p}): unexpected coop_b256 grid/tg")
                if coop_b256.kind in ("stage1", "stage1_splitw"):
                    mc = C4_SHAPE_RE.search(cbytes) if coop_b256.kind == "stage1_splitw" else C3_SHAPE_RE.search(cbytes)
                    if not mc or int(mc.group(1)) != 8 or gy != 8:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected stage1 shape/gy in '{cbytes}'")
                    n_dim = int(mc.group(2))  # M
                    k_dim = gx // 256  # max_tiles
                else:
                    mc = C3_SHAPE_RE.search(cbytes)
                    sub_n = 2 if coop_b256.bm_t == 32 else 1
                    if not mc or int(mc.group(1)) != 2 or gy != 16 or (int(mc.group(2)) % 8) != 0:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected stage2 shape/gy in '{cbytes}'")
                    n_dim = int(mc.group(2)) // 8  # M
                    k_dim = (gx // 256) // sub_n  # max_tiles
            elif qk256_spec is not None:
                n_dim = qk256_spec.seq_len
                k_dim = 256
            elif ple_l2_spec is not None:
                k_dim = ple_l2_spec.hc * ple_l2_spec.hidden
                if ple_l2_spec.kind == "gate_norm_joined":
                    n_dim = gy
                elif ple_l2_spec.kind in ("dilated_conv_add", "dilated_conv_add_noprev"):
                    mc = re.search(r"c2:12=\[(\d+),(\d+),(\d+)\]", cbytes)
                    if not mc or int(mc.group(1)) != 1 or int(mc.group(3)) != k_dim:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected PLE conv c2 shape in '{cbytes}'")
                    n_dim = int(mc.group(2))
                else:
                    mc = C3_SHAPE3_RE.search(cbytes)
                    if not mc or int(mc.group(1)) != 1 or int(mc.group(3)) != k_dim:
                        raise ValueError(f"Detail line {dline_no} ({p}): unexpected PLE v2 c3 shape in '{cbytes}'")
                    n_dim = int(mc.group(2))

            agg[(kind, gx, gy, gz, tx, ty, tz, n_dim, k_dim, m_dim)][0] += pc
            agg[(kind, gx, gy, gz, tx, ty, tz, n_dim, k_dim, m_dim)][1] += sc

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
                m_dim=k[9],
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
                swiglu_rot=swrot,
                sum_topk=sum_topk,
                group_small_m=group_sm,
                group_small_m_hybrid=group_hyb,
                rot_router_gate=rot_rg,
                prefill_router_i8=prefill_ri8,
                route_b256=route_b256,
                route_par=route_par,
                det5_build_table=det5_bt,
                det5_fin=det5_fin,
                qsa=qsa,
                router_softmax=router_sm,
                gdn_decode_replay=gdn_replay,
                gdn_decode_1disp_strided=gdn_d1d,
                gdn_rot_and_ab=gdn_rot_ab,
                gdn_norm_gate_quant=gdn_ngq,
                gdn_wy_prep=gdn_wy_prep,
                gdn_wy_state_out=gdn_wy_so,
                hc_l1_fast=hc_l1,
                hc_l2_u2v=hc_l2,
                hc_prefill_down=hc_pd,
                hc_silu_quant_rf_part=hc_sq,
                hc_up_mix_prefill_from_h=hc_um,
                dense_i8_fold=dense_fold,
                dense_i8_narrow=dense_narrow,
                quant_rot=quant_rot,
                coop_b256=coop_b256,
                hint4l_decode=hint4l_dec,
                qk_norm_rope_256=qk256_spec,
                ple_layer2=ple_l2_spec,
                shapes=parsed_shapes,
                shape_count_remainder=remainder,
                v2_graph=map_v2_graph(
                    base,
                    gemv,
                    swrot,
                    sum_topk,
                    group_sm,
                    group_hyb,
                    rot_rg,
                    prefill_ri8,
                    route_b256,
                    route_par,
                    det5_bt,
                    det5_fin,
                    qsa,
                    router_sm,
                    gdn_replay,
                    gdn_d1d,
                    gdn_rot_ab,
                    gdn_ngq,
                    gdn_wy_prep,
                    gdn_wy_so,
                    hc_l1,
                    hc_l2,
                    hc_pd,
                    hc_sq,
                    hc_um,
                    dense_fold,
                    dense_narrow,
                    sizes,
                    quant_rot=quant_rot,
                    coop_b256=coop_b256,
                    hint4l_decode=hint4l_dec,
                    qk_norm_rope_256=qk256_spec,
                    ple_layer2=ple_l2_spec,
                ),
            )
        )

    # Cross-check QSA prefill kv_len labels against the exact c1-derived kv_len of the paired
    # block-packed kvprep_256 (BLK_KV=1) row for the same (p01_cnt, short_cnt, hkv) tuple.
    kvprep_blk_exact: dict[tuple[int, int, int], int] = {}
    for r in rows:
        if r.base_name == "tnx_qsa_kvprep_256" and r.qsa is not None and r.qsa.blk_kv:
            for sh in r.shapes:
                key = (sh.p01_cnt, sh.short_cnt, sh.k_dim)
                if key in kvprep_blk_exact and kvprep_blk_exact[key] != sh.n_dim:
                    raise ValueError(
                        f"Ambiguous kvprep_256 exact kv_len for (p01={sh.p01_cnt}, short={sh.short_cnt}, hkv={sh.k_dim})"
                    )
                kvprep_blk_exact[key] = sh.n_dim
    for r in rows:
        if r.base_name == "tnx_qsa_prefill_nax_i8_paired":
            for sh in r.shapes:
                key = (sh.p01_cnt, sh.short_cnt, sh.gy)
                if key not in kvprep_blk_exact:
                    raise ValueError(
                        f"Line {r.record_line} ({r.pipeline}): prefill shape (q_len={sh.n_dim}, p01={sh.p01_cnt}, "
                        f"short={sh.short_cnt}, hkv={sh.gy}) has no matching exact-c1 kvprep_256 (BLK_KV=1) row"
                    )
                exact_kv = kvprep_blk_exact[key]
                if sh.k_dim != exact_kv:
                    raise ValueError(
                        f"Line {r.record_line} ({r.pipeline}): prefill kv_len={sh.k_dim} != paired kvprep_256 exact c1 kv_len={exact_kv}"
                    )

    return runs_hdr, expected_unique, rows


def parse_recording(
    detail_path: pathlib.Path,
    summary_path: pathlib.Path,
    sizes: V2SupportedSizes,
) -> tuple[str, int, list[DispatchRow]]:
    return parse_recording_texts(
        detail_path.read_text(encoding="utf-8"),
        summary_path.read_text(encoding="utf-8"),
        sizes,
        f"{detail_path}+{summary_path}",
    )


def verify_define_rules_against_v1_texts(
    zig_src: str,
    metal_src: str,
    rows: list[DispatchRow],
    v1_zig_label: str = "src/w8a8/hint8_gemv.zig",
    v1_metal_label: str = "src/w8a8/hint8_gemv.metal",
) -> None:
    """Non-circular cross-check: derives expected defines strictly from `src/w8a8/hint8_gemv.zig`
    (format strings + parsed argument order + step/fast tables) and `src/w8a8/hint8_gemv.metal`
    (`#ifndef` defaults) plus `row.base_name` (NEVER from `row.gemv` fields) and asserts exact equality.
    """
    rules = parse_v1_zig_rules_texts(zig_src, metal_src, v1_zig_label, v1_metal_label)

    for r in rows:
        if r.gemv is None:
            continue
        g = r.gemv
        m_nsg = NSG_BASE_RE.match(r.base_name)
        if m_nsg:
            exp_step = rules.nsg_step_multi3 if m_nsg.group(1) is not None else rules.nsg_step_single
            exp_is_row = 1 if m_nsg.group(2) == "row" else 0
            exp_nsg = int(m_nsg.group(3))
            nsg_env = {
                "step": exp_step,
                "@intFromBool(is_row)": exp_is_row,
                "nsg": exp_nsg,
            }
            try:
                nsg_vals = [nsg_env[tok] for tok in rules.nsg_args]
            except KeyError as exc:
                raise ValueError(f"Unknown format arg in gemvKernel ({v1_zig_label}): {exc}") from exc
            exp_defines = rules.nsg_fmt.replace("{d}", "{}").format(*nsg_vals)
            if (
                g.hint8_step != exp_step
                or g.is_row_mode != exp_is_row
                or g.gemv_nsg != exp_nsg
                or g.gemv_rpt != rules.nsg_default_rpt
                or g.gemv_pair != rules.nsg_default_pair
                or g.gemv_smem_x != rules.nsg_default_smem_x
                or g.v1_defines != exp_defines
                or "GEMV_SMEM_X" in g.v1_defines
            ):
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): nsg spec/define mismatch vs {v1_zig_label}.\n"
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
            fast_env = {
                "@intFromBool(is_row)": exp_is_row,
                "nsg_v": exp_nsg,
                "rpt_v": exp_rpt,
                "pair_v": exp_pair,
                "smem_x_v": exp_smem_x,
            }
            try:
                fast_vals = [fast_env[tok] for tok in rules.fast_args]
            except KeyError as exc:
                raise ValueError(f"Unknown format arg in gemvFastKernel ({v1_zig_label}): {exc}") from exc
            exp_defines = rules.fast_fmt.replace("{d}", "{}").format(*fast_vals)
            if (
                g.hint8_step != rules.nsg_step_single
                or g.is_row_mode != exp_is_row
                or g.gemv_nsg != exp_nsg
                or g.gemv_rpt != exp_rpt
                or g.gemv_pair != exp_pair
                or g.gemv_smem_x != exp_smem_x
                or g.v1_defines != exp_defines
            ):
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): fast{fast_mode} spec/define mismatch vs {v1_zig_label}.\n"
                    f"  got:      pair={g.gemv_pair} smem_x={g.gemv_smem_x} defs={g.v1_defines!r}\n"
                    f"  expected: pair={exp_pair} smem_x={exp_smem_x} defs={exp_defines!r}"
                )


def verify_swiglu_rot_rules_against_v1_text(
    fused_zig_src: str,
    rows: list[DispatchRow],
    fused_zig_label: str = "src/w8a8/hint8_moe_fused.zig",
) -> None:
    """Non-circular cross-check: parses `getSwigluRotKernel` and `getSwigluRotDepKernel`
    directly from `src/w8a8/hint8_moe_fused.zig` and asserts exact defines match every
    `moe_swiglu_rot` row.
    """
    expected_defs: dict[str, str] = {}
    for fn_name, kname in (
        ("getSwigluRotKernel", "hint8_moe_swiglu_rot"),
        ("getSwigluRotDepKernel", "hint8_moe_swiglu_rot_dep"),
    ):
        m_fn = re.search(rf"fn {fn_name}\b.*?\n\}}", fused_zig_src, re.S)
        if not m_fn:
            raise ValueError(f"Could not locate `fn {fn_name}` in {fused_zig_label}")
        body = m_fn.group(0)
        if f'"{kname}"' not in body:
            raise ValueError(f"Kernel name `{kname}` missing in `fn {fn_name}` ({fused_zig_label})")
        m_def = re.search(r'"(#define FUSED_MOE_MODE \d+\\n)"\s*\+\+\s*SIGN_LUT_HEADER', body)
        if not m_def:
            raise ValueError(f"Could not extract FUSED_MOE_MODE define in `fn {fn_name}` ({fused_zig_label})")
        expected_defs[kname] = m_def.group(1).replace("\\n", "\n")

    for r in rows:
        if r.swiglu_rot is None:
            continue
        exp = expected_defs.get(r.base_name)
        if exp is None or r.swiglu_rot.v1_defines != exp:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): swiglu_rot defines mismatch vs {fused_zig_label}: "
                f"got={r.swiglu_rot.v1_defines!r} expected={exp!r}"
            )


def verify_sum_topk_rules_against_v1_text(
    fused_zig_src: str,
    rows: list[DispatchRow],
    v1_fused_label: str = "src/w8a8/hint8_moe_fused.zig",
) -> None:
    """Non-circular cross-check of `SumTopkSpec.v1_defines` directly against
    `getSumTopKShared*V4Kernel` in `src/w8a8/hint8_moe_fused.zig`.
    """
    fn_by_base = {
        "hint8_moe_sum_topk_shared_v4": "getSumTopKSharedV4Kernel",
        "hint8_moe_sum_topk_shared_inv_v4": "getSumTopKSharedInvV4Kernel",
        "hint8_moe_sum_topk_shared_inv_dep_v4": "getSumTopKSharedInvDepV4Kernel",
    }
    parsed_defs: dict[str, str] = {}
    for base, fn_name in fn_by_base.items():
        m_fn = re.search(rf"fn {fn_name}\b.*?\n\}}", fused_zig_src, re.S)
        if not m_fn:
            raise ValueError(f"Could not locate `fn {fn_name}` in {v1_fused_label}")
        m_call = re.search(
            rf'buildKernel\(\s*"{re.escape(base)}",.*?"(#define FUSED_MOE_MODE [^"]+)"',
            m_fn.group(0),
            re.S,
        )
        if not m_call:
            raise ValueError(f"Could not parse buildKernel defines in `{fn_name}` ({v1_fused_label})")
        parsed_defs[base] = m_call.group(1).replace("\\n", "\n")

    for r in rows:
        if r.sum_topk is None:
            continue
        exp = parsed_defs.get(r.base_name)
        if exp is None or r.sum_topk.v1_defines != exp:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): sum_topk v1_defines mismatch vs {v1_fused_label}.\n"
                f"  got:      {r.sum_topk.v1_defines!r}\n  expected: {exp!r}"
            )


def verify_qsa_rules_against_v1_text(
    qsa_zig_src: str,
    rows: list[DispatchRow],
    v1_qsa_label: str = "src/attention/qsa.zig",
) -> None:
    """Non-circular cross-check of `QsaSpec.v1_defines` and `v1_header_define` directly
    against `src/attention/qsa.zig` (`QSA_SRC_*`, `QSA_HDR_*`, and `compileMetalKernel` calls).
    """
    bindings = {
        "tnx_qsa_prep_idx_q": ("QSA_SRC_PREP_IDX_Q", "QSA_HDR_STD"),
        "tnx_qsa_kvstats_part": ("QSA_SRC_KVSTATS_PART", "QSA_HDR_STD"),
        "tnx_qsa_kvstats_merge": ("QSA_SRC_KVSTATS_MERGE", "QSA_HDR_STD"),
        "tnx_qsa_kvprep_256": ("QSA_SRC_KVPREP_256", "QSA_HDR_STD"),
        "tnx_qsa_score_i8": ("QSA_SRC_SCORE_I8", "QSA_HDR_NAX"),
        "tnx_qsa_select_packed": ("QSA_SRC_SELECT_PACKED", "QSA_HDR_STD"),
        "tnx_qsa_prefill_nax_i8_paired": ("QSA_SRC_PREFILL_NAX_I8_PAIRED", "QSA_HDR_NAX"),
        "tnx_qsa_decode_parts": ("QSA_SRC_DECODE_PARTS", "QSA_HDR_STD"),
        "tnx_qsa_decode_merge": ("QSA_SRC_DECODE_MERGE", "QSA_HDR_STD"),
    }
    parsed: dict[str, tuple[str, str]] = {}
    for base, (src_c, hdr_c) in bindings.items():
        m_s = re.search(rf'const {src_c}:\s*\[\*:0\]const u8\s*=\s*"([^"]+)"\s*\+\+\s*QSA_METAL_SRC;', qsa_zig_src)
        m_h = re.search(rf'const {hdr_c}:\s*\[\*:0\]const u8\s*=\s*"([^"]+)"\s*\+\+\s*QSA_METAL_SRC;', qsa_zig_src)
        m_call = re.search(rf'"{re.escape(base)}",.*?{src_c},\s*{hdr_c},', qsa_zig_src, re.S)
        if not (m_s and m_h and m_call):
            raise ValueError(f"Could not parse `{base}` -> ({src_c}, {hdr_c}) in {v1_qsa_label}")
        parsed[base] = (m_h.group(1).replace("\\n", "\n"), m_s.group(1).replace("\\n", "\n"))

    for r in rows:
        if r.qsa is None:
            continue
        exp = parsed.get(r.base_name)
        if exp is None or (r.qsa.v1_header_define, r.qsa.v1_defines) != exp:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): qsa v1 defines/header mismatch vs {v1_qsa_label}.\n"
                f"  got:      ({r.qsa.v1_header_define!r}, {r.qsa.v1_defines!r})\n"
                f"  expected: {exp!r}"
            )


def verify_gdn_rules_against_v1_texts(
    epilogue_zig_src: str,
    gdn_chunk_zig_src: str,
    rows: list[DispatchRow],
    epilogue_label: str = "src/qwen4/epilogue.zig",
    gdn_chunk_label: str = "src/qwen4/gdn_chunk.zig",
) -> None:
    """Non-circular cross-check of GDN `v1_defines` directly against `src/qwen4/epilogue.zig`
    (`getGdnRotAbKernel`, `getGdnEpiQuantKernel`) and `src/qwen4/gdn_chunk.zig`
    (`getPrepPreworkKernelMode`, `getStateOutKernelModeOptSplit`).
    """
    epi_defs: dict[str, str] = {}
    for fn_name, kname in (
        ("getGdnRotAbKernel", "tnx_gdn_rot_and_ab"),
        ("getGdnEpiQuantKernel", "tnx_gdn_norm_gate_quant_prefill"),
    ):
        m_fn = re.search(rf"fn {fn_name}\b.*?\n\}}", epilogue_zig_src, re.S)
        if not m_fn:
            raise ValueError(f"Could not locate `fn {fn_name}` in {epilogue_label}")
        body = m_fn.group(0)
        if f'"{kname}"' not in body:
            raise ValueError(f"Kernel name `{kname}` missing in `fn {fn_name}` ({epilogue_label})")
        m_def = re.search(r'SIGN_LUT_HEADER\s*\+\+\s*"(#define EPI_MODE \d+\\n)"', body)
        if not m_def:
            raise ValueError(f"Could not extract EPI_MODE define in `fn {fn_name}` ({epilogue_label})")
        epi_defs[kname] = m_def.group(1).replace("\\n", "\n")

    m_d1d_fn = re.search(r"fn getGdnVerifySingleDispKernel\b.*?\n\}", epilogue_zig_src, re.S)
    if not m_d1d_fn:
        raise ValueError(f"Could not locate `fn getGdnVerifySingleDispKernel` in {epilogue_label}")
    d1d_body = m_d1d_fn.group(0)
    if '"tnx_gdn_decode_1disp_strided"' not in d1d_body:
        raise ValueError(f"Kernel name `tnx_gdn_decode_1disp_strided` missing in `fn getGdnVerifySingleDispKernel` ({epilogue_label})")
    if 'SIGN_LUT_HEADER ++ "#define EPI_MODE 11\\n#define FUSE_AB 0\\n#define STATE_OUT 1\\n"' not in d1d_body:
        raise ValueError(
            f"Could not verify EPI_MODE 11 / FUSE_AB 0 / STATE_OUT 1 header in `getGdnVerifySingleDispKernel` ({epilogue_label})"
        )

    m_nax_fn = re.search(r"fn wyPrepNaxEnabled\b.*?\n\}", gdn_chunk_zig_src, re.S)
    if not m_nax_fn or 'dispatch_env.flag("TNX_GDN_WY_PREP_NAX", true)' not in m_nax_fn.group(0):
        raise ValueError(f"Could not verify TNX_GDN_WY_PREP_NAX default=true in {gdn_chunk_label}")

    m_prep_fn = re.search(r"fn getPrepPreworkKernelModeOpt\b.*?\n\}", gdn_chunk_zig_src, re.S)
    if not m_prep_fn:
        raise ValueError(f"Could not locate `fn getPrepPreworkKernelModeOpt` in {gdn_chunk_label}")
    m_prep = re.search(
        r'else if \(nax and v6\)\s*\n\s*MPP_HEADER\s*\+\+\s*"(#define WY_KERNEL 1[^"]+)"',
        m_prep_fn.group(0),
    )
    if not m_prep:
        raise ValueError(f"Could not parse wy_prep_v6 defines in getPrepPreworkKernelModeOpt ({gdn_chunk_label})")
    exp_wy_prep_defs = m_prep.group(1).replace("\\n", "\n")

    m_so_fn = re.search(r"fn getStateOutKernelModeOptSplit\b.*?\n\}", gdn_chunk_zig_src, re.S)
    if not m_so_fn:
        raise ValueError(f"Could not locate `fn getStateOutKernelModeOptSplit` in {gdn_chunk_label}")
    m_so = re.search(
        r'else if \(use_dv8_smem\)\s*\n\s*MPP_HEADER\s*\+\+\s*"(#define WY_KERNEL 2[^"]+)"',
        m_so_fn.group(0),
    )
    if not m_so:
        raise ValueError(f"Could not parse wy_state_out_v6_dv8_smem defines in getStateOutKernelModeOptSplit ({gdn_chunk_label})")
    exp_wy_so_defs = m_so.group(1).replace("\\n", "\n")

    for r in rows:
        if r.gdn_rot_and_ab is not None:
            exp = epi_defs["tnx_gdn_rot_and_ab"]
            if r.gdn_rot_and_ab.v1_defines != exp:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): gdn_rot_and_ab defines mismatch vs {epilogue_label}: "
                    f"got={r.gdn_rot_and_ab.v1_defines!r} expected={exp!r}"
                )
        if r.gdn_norm_gate_quant is not None:
            exp = epi_defs["tnx_gdn_norm_gate_quant_prefill"]
            if r.gdn_norm_gate_quant.v1_defines != exp:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): gdn_norm_gate_quant defines mismatch vs {epilogue_label}: "
                    f"got={r.gdn_norm_gate_quant.v1_defines!r} expected={exp!r}"
                )
        if r.gdn_wy_prep is not None:
            if r.gdn_wy_prep.v1_defines != exp_wy_prep_defs:
                raise ValueError(
                    f"Line {r.record_line} (wy_prep_v6): gdn_wy_prep defines mismatch vs {gdn_chunk_label}: "
                    f"got={r.gdn_wy_prep.v1_defines!r} expected={exp_wy_prep_defs!r}"
                )
        if r.gdn_wy_state_out is not None:
            if r.gdn_wy_state_out.v1_defines != exp_wy_so_defs:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): gdn_wy_state_out defines mismatch vs {gdn_chunk_label}: "
                    f"got={r.gdn_wy_state_out.v1_defines!r} expected={exp_wy_so_defs!r}"
                )


def verify_hc_rules_against_v1_text(
    hc_zig_src: str,
    rows: list[DispatchRow],
    hc_label: str = "src/qwen4/hc.zig",
) -> None:
    """Non-circular cross-check of all 5 HC families' `v1_defines` directly against
    `src/qwen4/hc.zig` (`getNormRotDownFastKernel`, `getUpMixU2vKernel`,
    `getNormWriteDownSiluQuantRfPrefillSplitKernel`, `getSiluQuantRfPartInjKernel`,
    `getUpMixPrefillFromHKernel`).
    """
    m_l1 = re.search(r"fn getNormRotDownFastKernel\b.*?\n\}", hc_zig_src, re.S)
    if not m_l1:
        raise ValueError(f"Could not locate `fn getNormRotDownFastKernel` in {hc_label}")
    m_l1_w1 = re.search(r'"tnx_hc_l1_fast_write".*?"(#define HC_MODE 18[^"]+)"', m_l1.group(0), re.S)
    m_l1_w0 = re.search(r'"tnx_hc_l1_fast".*?"(#define HC_MODE 18[^"]+)"', m_l1.group(0), re.S)
    if not (m_l1_w1 and m_l1_w0):
        raise ValueError(f"Could not parse HC_MODE 18 defines in {hc_label}")
    exp_l1 = {
        True: m_l1_w1.group(1).replace("\\n", "\n"),
        False: m_l1_w0.group(1).replace("\\n", "\n"),
    }

    m_l2 = re.search(r"fn getUpMixU2vKernel\b.*?\n\}", hc_zig_src, re.S)
    if not m_l2:
        raise ValueError(f"Could not locate `fn getUpMixU2vKernel` in {hc_label}")
    l2_srcs = re.findall(r'"(#define HC_MODE 17[^"]+)"', m_l2.group(0))
    if len(l2_srcs) != 4:
        raise ValueError(f"Expected 4 HC_MODE 17 define strings in {hc_label}, got {len(l2_srcs)}")
    exp_l2 = {
        False: l2_srcs[2].replace("\\n", "\n"),
        True: l2_srcs[3].replace("\\n", "\n"),
    }

    m_pd = re.search(r"fn getNormWriteDownSiluQuantRfPrefillSplitKernel\b.*?\n\}", hc_zig_src, re.S)
    if not m_pd:
        raise ValueError(f"Could not locate `fn getNormWriteDownSiluQuantRfPrefillSplitKernel` in {hc_label}")
    pd_body = m_pd.group(0)
    m_pd_w0 = re.search(r'"(#define MEGA_REGH 0\\n)"\s*\+\+\s*MPP_HEADER\s*\+\+\s*"(\\n#define HC_MODE 15\\n#define HC_WITH_WRITE 0\\n#define SPLIT_K_PART 1\\n#define HC_WITH_INJ 1\\n)"', pd_body)
    m_pd_w1 = re.search(r'"(#define MEGA_REGH 0\\n)"\s*\+\+\s*MPP_HEADER\s*\+\+\s*"(\\n#define HC_MODE 15\\n#define HC_WITH_WRITE 1\\n#define SPLIT_K_PART 1\\n#define HC_WITH_INJ 1\\n)"', pd_body)
    if not (m_pd_w0 and m_pd_w1 and '"#define PART_F16 1\\n"' in pd_body and '"#define HC15_DB2 0\\n"' in pd_body):
        raise ValueError(f"Could not parse HC_MODE 15 split f16 defines in {hc_label}")
    exp_pd = {
        False: (m_pd_w0.group(1) + m_pd_w0.group(2).lstrip("\\n") + "#define PART_F16 1\\n#define HC15_DB2 0\\n").replace("\\n", "\n"),
        True: (m_pd_w1.group(1) + m_pd_w1.group(2).lstrip("\\n") + "#define PART_F16 1\\n#define HC15_DB2 0\\n").replace("\\n", "\n"),
    }

    m_sq = re.search(r"fn getSiluQuantRfPartInjKernel\b.*?\n\}", hc_zig_src, re.S)
    if not m_sq:
        raise ValueError(f"Could not locate `fn getSiluQuantRfPartInjKernel` in {hc_label}")
    sq_srcs = re.findall(r'"(#define HC_MODE 5[^"]+)"', m_sq.group(0))
    if len(sq_srcs) != 4:
        raise ValueError(f"Expected 4 HC_MODE 5 part_inj define strings in {hc_label}, got {len(sq_srcs)}")
    exp_sq = sq_srcs[1].replace("\\n", "\n")

    m_um = re.search(r"fn getUpMixPrefillFromHKernel\b.*?\n\}", hc_zig_src, re.S)
    if not m_um:
        raise ValueError(f"Could not locate `fn getUpMixPrefillFromHKernel` in {hc_label}")
    m_um_def = re.search(r'MPP_HEADER\s*\+\+\s*"\\n(#define HC_MODE 6[^"]+)"', m_um.group(0))
    if not m_um_def:
        raise ValueError(f"Could not parse HC_MODE 6 FROM_H=1 defines in {hc_label}")
    exp_um = m_um_def.group(1).replace("\\n", "\n")

    for r in rows:
        if r.hc_l1_fast is not None and r.hc_l1_fast.v1_defines != exp_l1[r.hc_l1_fast.with_write]:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): hc_l1_fast defines mismatch vs {hc_label}:\n"
                f"  got:      {r.hc_l1_fast.v1_defines!r}\n  expected: {exp_l1[r.hc_l1_fast.with_write]!r}"
            )
        if r.hc_l2_u2v is not None and r.hc_l2_u2v.v1_defines != exp_l2[r.hc_l2_u2v.with_inj]:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): hc_l2_u2v defines mismatch vs {hc_label}:\n"
                f"  got:      {r.hc_l2_u2v.v1_defines!r}\n  expected: {exp_l2[r.hc_l2_u2v.with_inj]!r}"
            )
        if r.hc_prefill_down is not None and r.hc_prefill_down.v1_defines != exp_pd[r.hc_prefill_down.with_write]:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): hc_prefill_down defines mismatch vs {hc_label}:\n"
                f"  got:      {r.hc_prefill_down.v1_defines!r}\n  expected: {exp_pd[r.hc_prefill_down.with_write]!r}"
            )
        if r.hc_silu_quant_rf_part is not None and r.hc_silu_quant_rf_part.v1_defines != exp_sq:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): hc_silu_quant_rf_part defines mismatch vs {hc_label}:\n"
                f"  got:      {r.hc_silu_quant_rf_part.v1_defines!r}\n  expected: {exp_sq!r}"
            )
        if r.hc_up_mix_prefill_from_h is not None and r.hc_up_mix_prefill_from_h.v1_defines != exp_um:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): hc_up_mix_prefill_from_h defines mismatch vs {hc_label}:\n"
                f"  got:      {r.hc_up_mix_prefill_from_h.v1_defines!r}\n  expected: {exp_um!r}"
            )


def verify_ple_rules_against_v1_text(
    ple_zig_src: str,
    rows: list[DispatchRow],
    ple_label: str = "src/qwen4/ple.zig",
) -> None:
    """Non-circular cross-check of all 5 served PLE Layer-2 rows' `v1_defines` directly against
    `src/qwen4/ple.zig` (`getGateNormKernel`, `getConvAddKernel`, `getGateNormConvAddV2Kernel`).
    """
    m_gn = re.search(r"fn getGateNormKernel\b.*?\n\}", ple_zig_src, re.S)
    if not m_gn:
        raise ValueError(f"Could not locate `fn getGateNormKernel` in {ple_label}")
    m_gn_j = re.search(r'"tnx_ple_gate_norm_joined".*?"(#define PLE_MODE 1[^"]+)"', m_gn.group(0), re.S)
    if not m_gn_j:
        raise ValueError(f"Could not parse PLE_MODE 1 joined defines in {ple_label}")
    exp_gn = m_gn_j.group(1).replace("\\n", "\n")

    m_ca = re.search(r"fn getConvAddKernel\b.*?\n\}", ple_zig_src, re.S)
    if not m_ca:
        raise ValueError(f"Could not locate `fn getConvAddKernel` in {ple_label}")
    m_ca_p = re.search(
        r'if \(has_prev\)\s*"(#define PLE_MODE 2[^"]+)"\s*else\s*"(#define PLE_MODE 2[^"]+)"',
        m_ca.group(0),
        re.S,
    )
    if not m_ca_p:
        raise ValueError(f"Could not parse PLE_MODE 2 defines in {ple_label}")
    exp_ca_prev = m_ca_p.group(1).replace("\\n", "\n")
    exp_ca_noprev = m_ca_p.group(2).replace("\\n", "\n")

    m_v2 = re.search(r"fn getGateNormConvAddV2Kernel\b.*?\n\}", ple_zig_src, re.S)
    if not m_v2:
        raise ValueError(f"Could not locate `fn getGateNormConvAddV2Kernel` in {ple_label}")
    v2_defs = re.findall(r'"(#define PLE_MODE 5[^"]+)"', m_v2.group(0))
    if len(v2_defs) != 4:
        raise ValueError(f"Expected 4 PLE_MODE 5 define strings in {ple_label}, got {len(v2_defs)}")
    exp_v2_nowrite = v2_defs[0].replace("\\n", "\n")
    exp_v2_write = v2_defs[2].replace("\\n", "\n")

    expected_by_kind = {
        "gate_norm_joined": exp_gn,
        "dilated_conv_add": exp_ca_prev,
        "dilated_conv_add_noprev": exp_ca_noprev,
        "gate_norm_conv_add_v2": exp_v2_nowrite,
        "gate_norm_conv_add_v2_write": exp_v2_write,
    }
    checked = 0
    for r in rows:
        if r.ple_layer2 is None:
            continue
        exp = expected_by_kind.get(r.ple_layer2.kind)
        if exp is None:
            raise ValueError(f"Line {r.record_line} ({r.base_name}): unknown PLE kind {r.ple_layer2.kind!r}")
        if r.ple_layer2.v1_defines != exp:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): ple_layer2 defines mismatch vs {ple_label}:\n"
                f"  got:      {r.ple_layer2.v1_defines!r}\n  expected: {exp!r}"
            )
        checked += 1
    if checked != 5:
        raise ValueError(f"Expected 5 served PLE Layer-2 rows checked against {ple_label}, got {checked}")


def verify_quant_rot_rules_against_v1_texts(
    hint8_gemv_zig_src: str,
    root_zig_src: str,
    fused_zig_src: str,
    rows: list[DispatchRow],
    gemv_label: str = "src/w8a8/hint8_gemv.zig",
    root_label: str = "src/root.zig",
    fused_label: str = "src/w8a8/hint8_moe_fused.zig",
) -> None:
    """Non-circular cross-check of `QuantRotSpec.v1_defines` directly against
    `rotKernel` & `narrowQuantKernel` in `src/w8a8/hint8_gemv.zig`,
    `quantKernel` in `src/root.zig`, and `getRotQuant256Fast2Kernel` in `src/w8a8/hint8_moe_fused.zig`.
    """
    m_rot = re.search(r"fn rotKernel\b.*?\n\}", hint8_gemv_zig_src, re.S)
    if not m_rot:
        raise ValueError(f"Could not locate `fn rotKernel` in {gemv_label}")
    m_rot_def = re.search(r'newKernelWithDefines\([^)]*"(#define HINT8_STEP [^"]+)"', m_rot.group(0), re.S)
    if not m_rot_def:
        raise ValueError(f"Could not parse HINT8_STEP define in `rotKernel` ({gemv_label})")
    exp_rot = m_rot_def.group(1).replace("\\n", "\n")

    m_nq = re.search(r"fn narrowQuantKernel\b.*?\n\}", hint8_gemv_zig_src, re.S)
    if not m_nq:
        raise ValueError(f"Could not locate `fn narrowQuantKernel` in {gemv_label}")
    m_nq_def = re.search(r'"(#define NARROW_OP [^"]+)"', m_nq.group(0))
    if not m_nq_def:
        raise ValueError(f"Could not parse NARROW_OP define in `narrowQuantKernel` ({gemv_label})")
    exp_smallm = m_nq_def.group(1).replace("\\n", "\n").replace("{d}", "{}").format(1, 0)

    m_q = re.search(r"fn quantKernel\b.*?\n\}", root_zig_src, re.S)
    if not m_q:
        raise ValueError(f"Could not locate `fn quantKernel` in {root_label}")
    m_q_fast = re.search(r'1\s*=>\s*"(#define QUANT_FAST [^"]+)"\s*\+\+\s*w8a8\.HEADER', m_q.group(0))
    if not m_q_fast or "else => w8a8.HEADER," not in m_q.group(0):
        raise ValueError(f"Could not parse QUANT_FAST defines in `quantKernel` ({root_label})")
    exp_q_r1 = ""
    exp_q_fast = m_q_fast.group(1).replace("\\n", "\n")

    m_moe = re.search(r"fn getRotQuant256Fast2Kernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_moe:
        raise ValueError(f"Could not locate `fn getRotQuant256Fast2Kernel` in {fused_label}")
    m_moe_def = re.search(r'SIGN_LUT_HEADER\s*\+\+\s*"(#define FUSED_MOE_MODE [^"]+)"', m_moe.group(0))
    if not m_moe_def:
        raise ValueError(f"Could not parse FUSED_MOE_MODE 26 defines in `getRotQuant256Fast2Kernel` ({fused_label})")
    exp_moe = m_moe_def.group(1).replace("\\n", "\n")

    expected_by_kind = {
        "hint8_rot": exp_rot,
        "quant_b256_r1": exp_q_r1,
        "quant_b256_fast": exp_q_fast,
        "quant_smallm_b256": exp_smallm,
        "quant_moe_rot256_fast2": exp_moe,
    }
    for r in rows:
        if r.quant_rot is None:
            continue
        exp = expected_by_kind[r.quant_rot.kind]
        if r.quant_rot.v1_defines != exp:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): quant_rot ({r.quant_rot.kind}) v1_defines mismatch vs v1 zig:\n"
                f"  got:      {r.quant_rot.v1_defines!r}\n  expected: {exp!r}"
            )


def verify_define_rules_against_v1_zig(
    v1_zig_path: pathlib.Path,
    v1_metal_path: pathlib.Path,
    v1_fused_zig_path: pathlib.Path,
    v1_qsa_zig_path: pathlib.Path,
    v1_hint4l_moe_zig_path: pathlib.Path,
    v1_epilogue_zig_path: pathlib.Path,
    v1_gdn_chunk_zig_path: pathlib.Path,
    v1_hc_zig_path: pathlib.Path,
    v1_ple_zig_path: pathlib.Path,
    v1_root_zig_path: pathlib.Path,
    rows: list[DispatchRow],
) -> None:
    gemv_src = v1_zig_path.read_text(encoding="utf-8")
    verify_define_rules_against_v1_texts(
        gemv_src,
        v1_metal_path.read_text(encoding="utf-8"),
        rows,
        str(v1_zig_path),
        str(v1_metal_path),
    )
    fused_src = v1_fused_zig_path.read_text(encoding="utf-8")
    hint4l_src = v1_hint4l_moe_zig_path.read_text(encoding="utf-8")
    verify_swiglu_rot_rules_against_v1_text(fused_src, rows, str(v1_fused_zig_path))
    verify_sum_topk_rules_against_v1_text(fused_src, rows, str(v1_fused_zig_path))
    verify_moe_route_gate_rules_against_v1_text(fused_src, rows, str(v1_fused_zig_path))
    verify_moe_det5_rules_against_v1_text(fused_src, rows, str(v1_fused_zig_path))
    verify_prefill_router_sort_rules_against_v1_texts(
        fused_src,
        hint4l_src,
        rows,
        str(v1_fused_zig_path),
        str(v1_hint4l_moe_zig_path),
    )
    verify_qsa_rules_against_v1_text(v1_qsa_zig_path.read_text(encoding="utf-8"), rows, str(v1_qsa_zig_path))
    verify_group_small_m_hybrid_rules_against_v1_text(
        hint4l_src,
        rows,
        str(v1_hint4l_moe_zig_path),
    )
    verify_hint4l_decode_rules_against_v1_text(
        hint4l_src,
        rows,
        str(v1_hint4l_moe_zig_path),
    )
    verify_gdn_rules_against_v1_texts(
        v1_epilogue_zig_path.read_text(encoding="utf-8"),
        v1_gdn_chunk_zig_path.read_text(encoding="utf-8"),
        rows,
        str(v1_epilogue_zig_path),
        str(v1_gdn_chunk_zig_path),
    )
    verify_hc_rules_against_v1_text(v1_hc_zig_path.read_text(encoding="utf-8"), rows, str(v1_hc_zig_path))
    verify_ple_rules_against_v1_text(v1_ple_zig_path.read_text(encoding="utf-8"), rows, str(v1_ple_zig_path))
    verify_quant_rot_rules_against_v1_texts(
        gemv_src,
        v1_root_zig_path.read_text(encoding="utf-8"),
        fused_src,
        rows,
        str(v1_zig_path),
        str(v1_root_zig_path),
        str(v1_fused_zig_path),
    )


def verify_group_small_m_hybrid_rules_against_v1_text(
    hint4l_moe_zig_src: str,
    rows: list[DispatchRow],
    v1_hint4l_label: str = "src/hint4l/moe.zig",
) -> None:
    """Non-circular cross-check of `GroupSmallMHybridSpec.v1_defines` directly against
    `getGroupSmallMHybridKernel` in `src/hint4l/moe.zig`.
    """
    m_fn = re.search(r"fn getGroupSmallMHybridKernel\b.*?\n\}", hint4l_moe_zig_src, re.S)
    if not m_fn:
        raise ValueError(f"Could not locate `fn getGroupSmallMHybridKernel` in {v1_hint4l_label}")
    m_hdr = re.search(
        r'buildKernel\(\s*"hint4l_moe_group_small_m_hybrid",.*?"(#define HINT4_MOE_MODE [^"]+)"',
        m_fn.group(0),
        re.S,
    )
    if not m_hdr:
        raise ValueError(f"Could not parse HINT4_MOE_MODE 23 header in `getGroupSmallMHybridKernel` ({v1_hint4l_label})")
    exp_hyb = m_hdr.group(1).replace("\\n", "\n")
    for r in rows:
        if r.group_small_m_hybrid is not None and r.group_small_m_hybrid.v1_defines != exp_hyb:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): group_small_m_hybrid v1_defines mismatch vs {v1_hint4l_label}.\n"
                f"  got:      {r.group_small_m_hybrid.v1_defines!r}\n  expected: {exp_hyb!r}"
            )


def verify_hint4l_decode_rules_against_v1_text(
    hint4l_moe_zig_src: str,
    rows: list[DispatchRow],
    v1_hint4l_label: str = "src/hint4l/moe.zig",
) -> None:
    """Non-circular cross-check of `Hint4lDecodeSpec.v1_defines` directly against
    `getGemvS1SharedFastKernel` and `getStage2InlineSharedKernel` in `src/hint4l/moe.zig`.
    """
    m_s1 = re.search(r"fn getGemvS1SharedFastKernel\b.*?\n\}", hint4l_moe_zig_src, re.S)
    if not m_s1 or '"hint4l_moe_gemv_s1_shared_fast_sgs2_r2"' not in m_s1.group(0):
        raise ValueError(f"Could not locate `fn getGemvS1SharedFastKernel` in {v1_hint4l_label}")
    m_s1_hdr = re.search(r'"(#define HINT4_MOE_MODE [^"]+)"\s*\+\+\s*H4L_FAST_HEADER', m_s1.group(0))
    if not m_s1_hdr:
        raise ValueError(f"Could not parse S1 header in `getGemvS1SharedFastKernel` ({v1_hint4l_label})")
    exp_s1 = m_s1_hdr.group(1).replace("\\n", "\n")

    m_s2 = re.search(r"fn getStage2InlineSharedKernel\b.*?\n\}", hint4l_moe_zig_src, re.S)
    if not m_s2 or '"hint4l_moe_gemv_stage2_wsum_inline_shared"' not in m_s2.group(0):
        raise ValueError(f"Could not locate `fn getStage2InlineSharedKernel` in {v1_hint4l_label}")
    m_s2_hdr = re.search(
        r'0\s*=>\s*if \(slot != 0\).*?else\s*"(#define HINT4_MOE_MODE [^"]+)"\s*\+\+\s*LUT_HEADER',
        m_s2.group(0),
        re.S,
    )
    if not m_s2_hdr:
        raise ValueError(f"Could not parse S2 slot-0 header in `getStage2InlineSharedKernel` ({v1_hint4l_label})")
    exp_s2 = m_s2_hdr.group(1).replace("\\n", "\n")

    for r in rows:
        if r.hint4l_decode is None:
            continue
        exp = exp_s1 if r.hint4l_decode.kind == "s1_shared_fast" else exp_s2
        if r.hint4l_decode.v1_defines != exp:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): hint4l_decode v1_defines mismatch vs {v1_hint4l_label}.\n"
                f"  got:      {r.hint4l_decode.v1_defines!r}\n  expected: {exp!r}"
            )


def verify_moe_det5_rules_against_v1_text(
    fused_zig_src: str,
    rows: list[DispatchRow],
    v1_fused_label: str = "src/w8a8/hint8_moe_fused.zig",
) -> None:
    """Non-circular cross-check of `Det5BuildTableSpec.v1_defines` and `Det5FinSpec.v1_defines`
    directly against `getDet5BuildTableKernel` and `getDetI32FinKernel` in `src/w8a8/hint8_moe_fused.zig`.
    """
    m_bt = re.search(r"fn getDet5BuildTableKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_bt:
        raise ValueError(f"Could not locate `fn getDet5BuildTableKernel` in {v1_fused_label}")
    m_bt_hdr = re.search(r'const hdr:\s*\[\*:0\]const u8\s*=\s*"([^"]+)";', m_bt.group(0))
    if not m_bt_hdr or '"hint8_moe_det5_build_table"' not in m_bt.group(0):
        raise ValueError(f"Could not parse build_table header in `getDet5BuildTableKernel` ({v1_fused_label})")
    exp_bt = m_bt_hdr.group(1).replace("\\n", "\n")

    m_fin = re.search(r"fn getDetI32FinKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_fin:
        raise ValueError(f"Could not locate `fn getDetI32FinKernel` in {v1_fused_label}")
    fin_body = m_fin.group(0)
    m_fin_sh = re.search(
        r'buildKernel\(\s*"hint8_moe_det_i32_fin_det5_shared",.*?"(#define FUSED_MOE_MODE [^"]+)"',
        fin_body,
        re.S,
    )
    m_fin_nosh = re.search(
        r'buildKernel\(\s*"hint8_moe_det_i32_fin_det5",.*?"(#define FUSED_MOE_MODE [^"]+)"',
        fin_body,
        re.S,
    )
    if not (m_fin_sh and m_fin_nosh):
        raise ValueError(f"Could not parse DET5 finalize headers in `getDetI32FinKernel` ({v1_fused_label})")
    exp_fin = {
        True: m_fin_sh.group(1).replace("\\n", "\n"),
        False: m_fin_nosh.group(1).replace("\\n", "\n"),
    }

    for r in rows:
        if r.det5_build_table is not None and r.det5_build_table.v1_defines != exp_bt:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): det5_build_table v1_defines mismatch vs {v1_fused_label}.\n"
                f"  got:      {r.det5_build_table.v1_defines!r}\n  expected: {exp_bt!r}"
            )
        if r.det5_fin is not None and r.det5_fin.v1_defines != exp_fin[r.det5_fin.with_shared]:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): det5_fin v1_defines mismatch vs {v1_fused_label}.\n"
                f"  got:      {r.det5_fin.v1_defines!r}\n  expected: {exp_fin[r.det5_fin.with_shared]!r}"
            )


def verify_prefill_router_sort_rules_against_v1_texts(
    fused_zig_src: str,
    hint4l_zig_src: str,
    rows: list[DispatchRow],
    v1_fused_label: str = "src/w8a8/hint8_moe_fused.zig",
    v1_hint4l_label: str = "src/hint4l/moe.zig",
) -> None:
    """Non-circular cross-check of PrefillRouterI8Spec, RouteB256Spec, and RouteParSpec
    `v1_defines` directly against `src/w8a8/hint8_moe_fused.zig` and `src/hint4l/moe.zig`.
    """
    fused_router_fns = {
        "tnx_moe_router_topk_gate_prefill_i8": ("getRouterTopKGatePrefillI8Kernel", True),
        "tnx_moe_router_splitn_gemm_i8": ("getRouterTopKGateSplitNGemmKernel", True),
        "tnx_moe_router_splitn_softmax_i8": ("getRouterTopKGateSplitNSoftmaxKernel", False),
    }
    parsed_router: dict[str, tuple[str, bool]] = {}
    for base, (fn_name, expect_mpp) in fused_router_fns.items():
        m_fn = re.search(rf"fn {fn_name}\b.*?\n\}}", fused_zig_src, re.S)
        if not m_fn:
            raise ValueError(f"Could not locate `fn {fn_name}` in {v1_fused_label}")
        body = m_fn.group(0)
        if f'"{base}"' not in body:
            raise ValueError(f"Kernel name `{base}` missing in `fn {fn_name}` ({v1_fused_label})")
        if expect_mpp:
            m_hdr = re.search(r'const hdr:\s*\[\*:0\]const u8\s*=\s*"(#define FUSED_MOE_MODE \d+\\n)"\s*\+\+\s*MPP_HEADER;', body)
        else:
            m_hdr = re.search(r'const hdr:\s*\[\*:0\]const u8\s*=\s*"(#define FUSED_MOE_MODE \d+\\n)";', body)
        if not m_hdr:
            raise ValueError(f"Could not parse hdr in `fn {fn_name}` ({v1_fused_label})")
        parsed_router[base] = (m_hdr.group(1).replace("\\n", "\n"), expect_mpp)

    parsed_b256: dict[str, str] = {}
    m_rt = re.search(r"fn getRouteTilesKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_rt:
        raise ValueError(f"Could not locate `fn getRouteTilesKernel` in {v1_fused_label}")
    m_rt_h = re.search(r'else\s*\n\s*"(#define FUSED_MOE_MODE \d+\\n#include <metal_atomic>\\n)";', m_rt.group(0))
    if not m_rt_h or '"hint8_moe_route_tiles_b256"' not in m_rt.group(0):
        raise ValueError(f"Could not parse tiles_b256 header in `getRouteTilesKernel` ({v1_fused_label})")
    parsed_b256["hint8_moe_route_tiles_b256"] = m_rt_h.group(1).replace("\\n", "\n")

    m_rh = re.search(r"fn getRouteHistKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_rh:
        raise ValueError(f"Could not locate `fn getRouteHistKernel` in {v1_fused_label}")
    m_rh_h = re.search(r'"(#define FUSED_MOE_MODE \d+\\n#include <metal_atomic>\\n)"', m_rh.group(0))
    if not m_rh_h or '"hint8_moe_route_hist_b256"' not in m_rh.group(0):
        raise ValueError(f"Could not parse hist_b256 header in `getRouteHistKernel` ({v1_fused_label})")
    parsed_b256["hint8_moe_route_hist_b256"] = m_rh_h.group(1).replace("\\n", "\n")

    m_rs = re.search(r"fn getRouteScanKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_rs:
        raise ValueError(f"Could not locate `fn getRouteScanKernel` in {v1_fused_label}")
    m_rs_h = re.search(r'else\s*\n\s*"(#define FUSED_MOE_MODE \d+\\n)";', m_rs.group(0))
    if not m_rs_h or '"hint8_moe_route_scan_b256"' not in m_rs.group(0):
        raise ValueError(f"Could not parse scan_b256 header in `getRouteScanKernel` ({v1_fused_label})")
    parsed_b256["hint8_moe_route_scan_b256"] = m_rs_h.group(1).replace("\\n", "\n")

    m_rsc = re.search(r"fn getRouteScatterKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_rsc:
        raise ValueError(f"Could not locate `fn getRouteScatterKernel` in {v1_fused_label}")
    m_rsc_h = re.search(r'"(#define FUSED_MOE_MODE \d+\\n#include <metal_atomic>\\n)"', m_rsc.group(0))
    if not m_rsc_h or '"hint8_moe_route_scatter_b256"' not in m_rsc.group(0):
        raise ValueError(f"Could not parse scatter_b256 header in `getRouteScatterKernel` ({v1_fused_label})")
    parsed_b256["hint8_moe_route_scatter_b256"] = m_rsc_h.group(1).replace("\\n", "\n")

    par_fns = {
        "hint4l_moe_route_par_pass1": "getRouteParPass1KernelLocked",
        "hint4l_moe_route_par_fast_inv": "getRouteParFastInvKernelLocked",
        "hint4l_moe_route_par_pass2_inv": "getRouteParPass2InvKernelLocked",
    }
    parsed_par: dict[str, str] = {}
    for base, fn_name in par_fns.items():
        m_fn = re.search(rf"fn {fn_name}\b.*?\n\}}", hint4l_zig_src, re.S)
        if not m_fn:
            raise ValueError(f"Could not locate `fn {fn_name}` in {v1_hint4l_label}")
        body = m_fn.group(0)
        if f'"{base}"' not in body:
            raise ValueError(f"Kernel name `{base}` missing in `fn {fn_name}` ({v1_hint4l_label})")
        m_hdr = re.search(r'"(#define HINT4_MOE_MODE [^"]+)"', body)
        if not m_hdr:
            raise ValueError(f"Could not parse HINT4_MOE_MODE header in `fn {fn_name}` ({v1_hint4l_label})")
        parsed_par[base] = m_hdr.group(1).replace("\\n", "\n")

    for r in rows:
        if r.prefill_router_i8 is not None:
            exp = parsed_router.get(r.base_name)
            if exp is None or (r.prefill_router_i8.v1_defines, r.prefill_router_i8.needs_mpp) != exp:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): prefill_router_i8 v1_defines/mpp mismatch vs {v1_fused_label}: "
                    f"got=({r.prefill_router_i8.v1_defines!r}, {r.prefill_router_i8.needs_mpp}) expected={exp!r}"
                )
        if r.route_b256 is not None:
            exp = parsed_b256.get(r.base_name)
            if exp is None or r.route_b256.v1_defines != exp:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): route_b256 v1_defines mismatch vs {v1_fused_label}: "
                    f"got={r.route_b256.v1_defines!r} expected={exp!r}"
                )
        if r.route_par is not None:
            exp = parsed_par.get(r.base_name)
            if exp is None or r.route_par.v1_defines != exp:
                raise ValueError(
                    f"Line {r.record_line} ({r.base_name}): route_par v1_defines mismatch vs {v1_hint4l_label}: "
                    f"got={r.route_par.v1_defines!r} expected={exp!r}"
                )


def verify_moe_route_gate_rules_against_v1_text(
    fused_zig_src: str,
    rows: list[DispatchRow],
    v1_fused_label: str = "src/w8a8/hint8_moe_fused.zig",
) -> None:
    """Non-circular cross-check of `GroupSmallMSpec.v1_defines` and `RotRouterGateSpec.v1_defines`
    directly against `getGroupSmallMKernel` and `getRotRouterGateKernel` in `src/w8a8/hint8_moe_fused.zig`.
    """
    m_gsm = re.search(r"fn getGroupSmallMKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_gsm:
        raise ValueError(f"Could not locate `fn getGroupSmallMKernel` in {v1_fused_label}")
    m_gsm_hdr = re.search(
        r'"(#define FUSED_MOE_MODE 11\\n#define SORT_DESC 1\\n#include <metal_atomic>\\n)"',
        m_gsm.group(0),
    )
    if not m_gsm_hdr:
        raise ValueError(f"Could not parse SORT_DESC=1 header in `getGroupSmallMKernel` ({v1_fused_label})")
    exp_gsm = m_gsm_hdr.group(1).replace("\\n", "\n")

    m_rrg = re.search(r"fn getRotRouterGateKernel\b.*?\n\}", fused_zig_src, re.S)
    if not m_rrg:
        raise ValueError(f"Could not locate `fn getRotRouterGateKernel` in {v1_fused_label}")
    m_rrg_hdr = re.search(
        r'buildKernel\(\s*"hint8_moe_rot_router_gate",.*?"(#define FUSED_MOE_MODE 17\\n)"\s*\+\+\s*SIGN_LUT_HEADER',
        m_rrg.group(0),
        re.S,
    )
    if not m_rrg_hdr:
        raise ValueError(f"Could not parse MODE 17 header in `getRotRouterGateKernel` ({v1_fused_label})")
    exp_rrg = m_rrg_hdr.group(1).replace("\\n", "\n")

    for r in rows:
        if r.group_small_m is not None and r.group_small_m.v1_defines != exp_gsm:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): group_small_m v1_defines mismatch vs {v1_fused_label}.\n"
                f"  got:      {r.group_small_m.v1_defines!r}\n  expected: {exp_gsm!r}"
            )
        if r.rot_router_gate is not None and r.rot_router_gate.v1_defines != exp_rrg:
            raise ValueError(
                f"Line {r.record_line} ({r.base_name}): rot_router_gate v1_defines mismatch vs {v1_fused_label}.\n"
                f"  got:      {r.rot_router_gate.v1_defines!r}\n  expected: {exp_rrg!r}"
            )


def zig_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def render_zig(runs_hdr: str, expected_unique: int, sizes: V2SupportedSizes, rows: list[DispatchRow]) -> str:
    out: list[str] = []
    out.append("// SPDX-License-Identifier: Apache-2.0")
    out.append("// AUTO-GENERATED by `scripts/gen_served_dispatch_table.py` from")
    out.append("// `tests/data/qwen4-served-dispatches-detail.tsv` + `tests/data/qwen4-served-dispatches.tsv`.")
    out.append("// DO NOT EDIT BY HAND.")
    out.append("//")
    out.append(f"// {runs_hdr}")
    out.append("")
    out.append('const std = @import("std");')
    out.append("")
    out.append(f"pub const RECORDED_ROW_COUNT: usize = {expected_unique};")
    out.append(f"pub const MAX_COMPILED_BM: u32 = {sizes.max_compiled_bm};")
    out.append(f"pub const SUPPORTED_INTER: u32 = {sizes.supported_inter};")
    out.append(f"pub const SUPPORTED_K_OUT: u32 = {sizes.supported_k_out};")
    out.append(f"pub const SUPPORTED_EXPERTS: u32 = {sizes.supported_experts};")
    out.append(f"pub const SUPPORTED_TOPK: u32 = {sizes.supported_topk};")
    out.append(f"pub const ROUTE_SMALL_M_MAX_PAIRS: u32 = {sizes.route_small_m_max_pairs};")
    out.append(f"pub const ROUTE_HYBRID_MAX_PAIRS: u32 = {sizes.route_hybrid_max_pairs};")
    out.append(f"pub const ROUTE_HYBRID_T_HOT: u32 = {sizes.route_hybrid_t_hot};")
    out.append(f"pub const ROUTER_MAX_M: u32 = {sizes.router_max_m};")
    out.append(f"pub const PREFILL_ROUTER_TOPK: u32 = {sizes.prefill_router_topk};")
    out.append(f"pub const PREFILL_ROUTER_BM: u32 = {sizes.prefill_router_bm};")
    out.append(f"pub const PREFILL_ROUTER_NSG: u32 = {sizes.prefill_router_nsg};")
    out.append(f"pub const PREFILL_ROUTER_SPLITN_BN: u32 = {sizes.prefill_router_splitn_bn};")
    out.append(f"pub const PREFILL_ROUTER_SPLITN_NSG: u32 = {sizes.prefill_router_splitn_nsg};")
    out.append(f"pub const PREFILL_ROUTER_SPLITN_MAX_M: u32 = {sizes.prefill_router_splitn_max_m};")
    out.append(f"pub const ROUTE_B256_BM: u32 = {sizes.route_b256_bm};")
    out.append(f"pub const ROUTE_B256_NTG: u32 = {sizes.route_b256_ntg};")
    out.append(f"pub const ROUTE_B256_SINGLE_TG_MAX_PAIRS: u32 = {sizes.route_b256_single_tg_max_pairs};")
    out.append(f"pub const ROUTE_PAR_TILE_BM: u32 = {sizes.route_par_tile_bm};")
    out.append(f"pub const ROUTE_PAR_HOT_MIN_M: u32 = {sizes.route_par_hot_min_m};")
    out.append(f"pub const ROUTE_PAR_FAST_MAX_PAIRS: u32 = {sizes.route_par_fast_max_pairs};")
    out.append(f"pub const ROUTE_PAR_MAX_PAIRS: u32 = {sizes.route_par_max_pairs};")
    out.append(f"pub const DET5_HT_SIZE: u32 = {sizes.det5_ht_size};")
    out.append(f"pub const DET5_MAX_OVF: u32 = {sizes.det5_max_ovf};")
    out.append(f"pub const DET5_BLOOM_WORDS: u32 = {sizes.det5_bloom_words};")
    out.append(f"pub const DET5_MAX_PROBE: u32 = {sizes.det5_max_probe};")
    out.append(f"pub const DET5_HASH_MUL: u32 = {sizes.det5_hash_mul};")
    out.append(f"pub const DET5_K_OUT: u32 = {sizes.det5_k_out};")
    out.append(f"pub const DET5_VEC_W: u32 = {sizes.det5_vec_w};")
    out.append(f"pub const DET5_MAX_M: u32 = {sizes.det5_max_m};")
    out.append(f"pub const QSA_IDX_HEADS: u32 = {sizes.qsa_idx_heads};")
    out.append(f"pub const QSA_IDX_DIM: u32 = {sizes.qsa_idx_dim};")
    out.append(f"pub const QSA_HEAD_DIM: u32 = {sizes.qsa_head_dim};")
    out.append(f"pub const QSA_GQA_SERVED: u32 = {sizes.qsa_gqa_served};")
    out.append(f"pub const QSA_RATIO_SERVED: u32 = {sizes.qsa_ratio_served};")
    out.append(f"pub const QSA_DECODE_CH: u32 = {sizes.qsa_decode_ch};")
    out.append(f"pub const QSA_DECODE_NS_64: u32 = {sizes.qsa_decode_ns_64};")
    out.append(f"pub const QSA_DECODE_NS_65: u32 = {sizes.qsa_decode_ns_65};")
    out.append(f"pub const QSA_PREFILL_TOPK_CAP: u32 = {sizes.qsa_prefill_topk_cap};")
    out.append(f"pub const QSA_PREFILL_CAP_R: u32 = {sizes.qsa_prefill_cap_r};")
    out.append(f"pub const GDN_SUPPORTED_HK: u32 = {sizes.gdn_hk};")
    out.append(f"pub const GDN_SUPPORTED_HV: u32 = {sizes.gdn_hv};")
    out.append(f"pub const GDN_SUPPORTED_DK: u32 = {sizes.gdn_dk};")
    out.append(f"pub const GDN_SUPPORTED_DV: u32 = {sizes.gdn_dv};")
    out.append(f"pub const GDN_SUPPORTED_ROT_K: u32 = {sizes.gdn_rot_k};")
    out.append(f"pub const HC_SUPPORTED_COUNT: u32 = {sizes.hc_count};")
    out.append(f"pub const HC_SUPPORTED_HIDDEN: u32 = {sizes.hc_hidden};")
    out.append(f"pub const HC_SUPPORTED_N_DOWN: u32 = {sizes.hc_n_down};")
    out.append(f"pub const HC_SUPPORTED_EPS_BITS: u32 = {sizes.hc_eps_bits};")
    out.append("pub const GridKind = enum { th, tg };")
    out.append(
        "pub const Family = enum { hint8_gemv, moe_swiglu_rot, moe_sum_topk_shared, "
        "moe_group_small_m_desc, moe_group_small_m_hybrid, moe_rot_router_gate, moe_router_softmax, "
        "moe_prefill_router_i8, moe_route_b256, moe_route_par, moe_det5_build_table, moe_det_i32_fin_det5, "
        "qsa_prep_idx_q, qsa_kvstats_part, "
        "qsa_kvstats_merge, qsa_kvprep_256, qsa_score_i8, qsa_select_packed, "
        "qsa_prefill_nax_i8_paired, qsa_decode_parts, qsa_decode_merge, "
        "gdn_decode_replay, gdn_decode_1disp_strided, gdn_rot_and_ab, gdn_norm_gate_quant, gdn_wy_prep_v6, gdn_wy_state_out_v6_dv8, "
        "hc_l1_fast, hc_l2_u2v, hc_prefill_down, hc_silu_quant_rf_part, hc_up_mix_prefill_from_h, "
        "dense_i8_fold, dense_i8_narrow, quant_rot, moe_coop_b256, hint4l_moe_decode, "
        "qsa_qk_norm_rope_256, ple_layer2, "
        "builtin, other };"
    )
    out.append("pub const MathMode = enum { mlx_safe, fast, precise };")
    out.append("")
    out.append("pub const RecordedShape = struct {")
    out.append("    kind: GridKind,")
    out.append("    grid: [3]u32,")
    out.append("    tg: [3]u32,")
    out.append("    p01_cnt: u32,")
    out.append("    short_cnt: u32,")
    out.append("    count: u32,")
    out.append("    m_dim: u32 = 0,")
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
    out.append("pub const SwigluRotSpec = struct {")
    out.append("    inter: u32,")
    out.append("    in_t: []const u8,")
    out.append("    ot: []const u8,")
    out.append("    has_dep: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const SumTopkSpec = struct {")
    out.append("    k_out: u32,")
    out.append("    topk: u32,")
    out.append("    in_t: []const u8,")
    out.append("    sh_t: []const u8,")
    out.append("    gt_t: []const u8,")
    out.append("    out_t: []const u8,")
    out.append("    use_inv_pair: bool,")
    out.append("    has_dep: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const GroupSmallMSpec = struct {")
    out.append("    e_cnt: u32,")
    out.append("    sort_desc: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const GroupSmallMHybridSpec = struct {")
    out.append("    e_cnt: u32,")
    out.append("    t_hot: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const RotRouterGateSpec = struct {")
    out.append("    k_dim: u32,")
    out.append("    e_cnt: u32,")
    out.append("    xt: []const u8,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const PrefillRouterI8Spec = struct {")
    out.append("    kind: []const u8,")
    out.append("    tout: []const u8,")
    out.append("    k_dim: u32,")
    out.append("    e_cnt: u32,")
    out.append("    nk: u32,")
    out.append("    bm_t: u32,")
    out.append("    bn_t: u32,")
    out.append("    nsg_t: u32,")
    out.append("    split_k: u32,")
    out.append("    needs_mpp: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const RouteB256Spec = struct {")
    out.append("    stage: []const u8,")
    out.append("    e_cnt: u32,")
    out.append("    topk: u32,")
    out.append("    bm: u32,")
    out.append("    ntg: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const RouteParSpec = struct {")
    out.append("    stage: []const u8,")
    out.append("    e_cnt: u32,")
    out.append("    tile_bm: u32,")
    out.append("    topk: u32,")
    out.append("    hot_min_m: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const Det5BuildTableSpec = struct {")
    out.append("    ht_size: u32,")
    out.append("    max_ovf: u32,")
    out.append("    bloom_words: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const Det5FinSpec = struct {")
    out.append("    k_out: u32,")
    out.append("    vec_w: u32,")
    out.append("    out_t: []const u8,")
    out.append("    sh_t: []const u8,")
    out.append("    with_shared: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const QsaSpec = struct {")
    out.append("    elem_t: []const u8,")
    out.append("    tgs: u32,")
    out.append("    topk: u32,")
    out.append("    digits: u32,")
    out.append("    items_thr: u32,")
    out.append("    gqa: u32,")
    out.append("    ch: u32,")
    out.append("    ns: u32,")
    out.append("    blk_kv: bool,")
    out.append("    k_mode: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_header_define: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const RouterSoftmaxSpec = struct {")
    out.append("    gate_k: u32,")
    out.append("    tout: []const u8,")
    out.append("    ne: u32,")
    out.append("    nk: u32,")
    out.append("    tg: u32,")
    out.append("    norm: bool,")
    out.append("    has_gate: bool,")
    out.append("};")
    out.append("")
    out.append("pub const GdnDecodeReplaySpec = struct {")
    out.append("    st_t: []const u8,")
    out.append("    hk: u32,")
    out.append("    hv: u32,")
    out.append("    dk: u32,")
    out.append("    dv: u32,")
    out.append("    conv_c: u32,")
    out.append("};")
    out.append("")
    out.append("pub const GdnRotAndAbSpec = struct {")
    out.append("    k_dim: u32,")
    out.append("    hv: u32,")
    out.append("    rot_t: []const u8,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const GdnNormGateQuantSpec = struct {")
    out.append("    yt: []const u8,")
    out.append("    zt: []const u8,")
    out.append("    nt: []const u8,")
    out.append("    hv: u32,")
    out.append("    z_off: u32,")
    out.append("    z_stride: u32,")
    out.append("    eps_bits: u32,")
    out.append("    rows_per_sg: u32,")
    out.append("    ngq_fast: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const GdnWyPrepSpec = struct {")
    out.append("    in_t: []const u8,")
    out.append("    a_log_t: []const u8,")
    out.append("    hk: u32,")
    out.append("    hv: u32,")
    out.append("    qkv_stride: u32,")
    out.append("    qkv_off: u32,")
    out.append("    a_stride: u32,")
    out.append("    a_off: u32,")
    out.append("    b_stride: u32,")
    out.append("    b_off: u32,")
    out.append("    eps_bits: u32,")
    out.append("    qk_chunk: u32,")
    out.append("    has_conv_init: bool,")
    out.append("    wy_step2_nax: u32,")
    out.append("    v1_kernel_name: []const u8,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const GdnWyStateOutSpec = struct {")
    out.append("    st_t: []const u8,")
    out.append("    out_t: []const u8,")
    out.append("    hk: u32,")
    out.append("    hv: u32,")
    out.append("    dv_split: u32,")
    out.append("    serial_nsg: u32,")
    out.append("    seg_g: u32,")
    out.append("    s_out_t: bool,")
    out.append("    qk_chunk: u32,")
    out.append("    has_ssm_init: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const GdnDecode1DispStridedSpec = struct {")
    out.append("    st_t: []const u8,")
    out.append("    hk: u32,")
    out.append("    hv: u32,")
    out.append("    dk: u32,")
    out.append("    dv: u32,")
    out.append("    conv_c: u32,")
    out.append("    tl: u32,")
    out.append("    qs_stride: u32,")
    out.append("    linear: u32,")
    out.append("    z_off: u32,")
    out.append("    z_stride: u32,")
    out.append("    eps_bits: u32,")
    out.append("    ab_stride: u32,")
    out.append("    a_off: u32,")
    out.append("    b_off: u32,")
    out.append("    v1_kernel_name: []const u8,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const HcL1FastSpec = struct {")
    out.append("    hc: u32,")
    out.append("    hidden: u32,")
    out.append("    n_down: u32,")
    out.append("    bm: u32,")
    out.append("    nsg: u32,")
    out.append("    eps_bits: u32,")
    out.append("    with_write: bool,")
    out.append("    with_inj: bool,")
    out.append("    fast3: u32,")
    out.append("    row_par: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const HcL2U2vSpec = struct {")
    out.append("    hc: u32,")
    out.append("    hidden: u32,")
    out.append("    bm: u32,")
    out.append("    nsg: u32,")
    out.append("    up_jhs: u32,")
    out.append("    u2v_mode: u32,")
    out.append("    with_inj: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const HcPrefillDownSpec = struct {")
    out.append("    hc: u32,")
    out.append("    hidden: u32,")
    out.append("    bm: u32,")
    out.append("    nsg: u32,")
    out.append("    mt_down: u32,")
    out.append("    eps_bits: u32,")
    out.append("    with_write: bool,")
    out.append("    with_inj: bool,")
    out.append("    split_k: u32,")
    out.append("    mega_fast: u32,")
    out.append("    mega_1pass: u32,")
    out.append("    mega_swz_sk: u32,")
    out.append("    part_f16: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const HcSiluQuantRfPartSpec = struct {")
    out.append("    with_inj: bool,")
    out.append("    part_f16: bool,")
    out.append("    hc5_fast: bool,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const HcUpMixPrefillFromHSpec = struct {")
    out.append("    hc: u32,")
    out.append("    hidden: u32,")
    out.append("    bm: u32,")
    out.append("    bn: u32,")
    out.append("    nsg: u32,")
    out.append("    up_v2: u32,")
    out.append("    q_use_htile: u32,")
    out.append("    q_ot_rows: u32,")
    out.append("    hc6_swz: u32,")
    out.append("    hc6_swz_w_ovr: u32,")
    out.append("    up_fast: u32,")
    out.append("    mt_up: u32,")
    out.append("    up_exp2: u32,")
    out.append("    up_vec4: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("pub const QuantRotKind = enum { hint8_rot, quant_b256_r1, quant_b256_fast, quant_smallm_b256, quant_moe_rot256_fast2 };")
    out.append("")
    out.append("};")
    out.append("")
    out.append("pub const QuantRotKind = enum {")
    out.append("    hint8_rot,")
    out.append("    quant_b256_r1,")
    out.append("    quant_b256_fast,")
    out.append("    quant_smallm_b256,")
    out.append("    quant_moe_rot256_fast2,")
    out.append("};")
    out.append("")
    out.append("pub const QuantRotSpec = struct {")
    out.append("    kind: QuantRotKind,")
    out.append("    out_dtype: []const u8,")
    out.append("    k_tpl: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("    v1_needs_sign_lut: bool,")
    out.append("};")
    out.append("")
    out.append("pub const DenseFoldSpec = struct {")
    out.append("    bm: u32,")
    out.append("    bn: u32,")
    out.append("    nsg: u32,")
    out.append("    swz: u32,")
    out.append("    order2d: bool,")
    out.append("    split: u32,")
    out.append("    fb: u32,")
    out.append("    n_dim: u32,")
    out.append("    k_dim: u32,")
    out.append("    out_t: []const u8,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const DenseNarrowSpec = struct {")
    out.append("    bm: u32,")
    out.append("    bn: u32,")
    out.append("    nsg: u32,")
    out.append("    xs_blk_major: bool,")
    out.append("    out_t: []const u8,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const CoopB256Kind = enum { stage1, stage1_splitw, stage2_bm32, stage2_bm64 };")
    out.append("")
    out.append("pub const CoopB256Spec = struct {")
    out.append("    kind: CoopB256Kind,")
    out.append("    bm_t: u32,")
    out.append("    e_half: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const Hint4lDecodeKind = enum {")
    out.append("    s1_shared_fast,")
    out.append("    s2_wsum_inline_shared,")
    out.append("};")
    out.append("")
    out.append("pub const Hint4lDecodeSpec = struct {")
    out.append("    kind: Hint4lDecodeKind,")
    out.append("    m_tok: u32,")
    out.append("    k_dim: u32,")
    out.append("    n_dim: u32,")
    out.append("    topk: u32,")
    out.append("    v1_source: []const u8,")
    out.append("    v1_defines: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const QkNormRope256Spec = struct {")
    out.append("    hq: u32,")
    out.append("    hk: u32,")
    out.append("    seq_len: u32,")
    out.append("    rd: u32,")
    out.append("    v1_source: []const u8,")
    out.append("};")
    out.append("")
    out.append("pub const PleLayer2Kind = enum {")
    out.append("    gate_norm_joined,")
    out.append("    dilated_conv_add,")
    out.append("    dilated_conv_add_noprev,")
    out.append("    gate_norm_conv_add_v2,")
    out.append("    gate_norm_conv_add_v2_write,")
    out.append("};")
    out.append("")
    out.append("pub const PleLayer2Spec = struct {")
    out.append("    kind: PleLayer2Kind,")
    out.append("    hc: u32,")
    out.append("    hidden: u32,")
    out.append("    eps_bits: u32,")
    out.append("    state_len: u32,")
    out.append("    k_size: u32,")
    out.append("    dilation: u32,")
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
    out.append("    swiglu_rot: ?SwigluRotSpec,")
    out.append("    sum_topk: ?SumTopkSpec,")
    out.append("    group_small_m: ?GroupSmallMSpec,")
    out.append("    group_small_m_hybrid: ?GroupSmallMHybridSpec,")
    out.append("    rot_router_gate: ?RotRouterGateSpec,")
    out.append("    prefill_router_i8: ?PrefillRouterI8Spec,")
    out.append("    route_b256: ?RouteB256Spec,")
    out.append("    route_par: ?RouteParSpec,")
    out.append("    det5_build_table: ?Det5BuildTableSpec,")
    out.append("    det5_fin: ?Det5FinSpec,")
    out.append("    qsa: ?QsaSpec,")
    out.append("    router_softmax: ?RouterSoftmaxSpec,")
    out.append("    gdn_decode_replay: ?GdnDecodeReplaySpec,")
    out.append("    gdn_decode_1disp_strided: ?GdnDecode1DispStridedSpec,")
    out.append("    gdn_rot_and_ab: ?GdnRotAndAbSpec,")
    out.append("    gdn_norm_gate_quant: ?GdnNormGateQuantSpec,")
    out.append("    gdn_wy_prep: ?GdnWyPrepSpec,")
    out.append("    gdn_wy_state_out: ?GdnWyStateOutSpec,")
    out.append("    hc_l1_fast: ?HcL1FastSpec,")
    out.append("    hc_l2_u2v: ?HcL2U2vSpec,")
    out.append("    hc_prefill_down: ?HcPrefillDownSpec,")
    out.append("    hc_silu_quant_rf_part: ?HcSiluQuantRfPartSpec,")
    out.append("    hc_up_mix_prefill_from_h: ?HcUpMixPrefillFromHSpec,")
    out.append("    dense_i8_fold: ?DenseFoldSpec = null,")
    out.append("    dense_i8_narrow: ?DenseNarrowSpec = null,")
    out.append("    quant_rot: ?QuantRotSpec,")
    out.append("    coop_b256: ?CoopB256Spec,")
    out.append("    hint4l_decode: ?Hint4lDecodeSpec = null,")
    out.append("    qk_norm_rope_256: ?QkNormRope256Spec = null,")
    out.append("    ple_layer2: ?PleLayer2Spec = null,")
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
        if r.swiglu_rot is None:
            out.append("        .swiglu_rot = null,")
        else:
            sr = r.swiglu_rot
            out.append("        .swiglu_rot = .{")
            out.append(f"            .inter = {sr.inter},")
            out.append(f'            .in_t = "{zig_escape(sr.in_t)}",')
            out.append(f'            .ot = "{zig_escape(sr.ot)}",')
            out.append(f"            .has_dep = {'true' if sr.has_dep else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(sr.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(sr.v1_defines)}",')
            out.append("        },")
        if r.sum_topk is None:
            out.append("        .sum_topk = null,")
        else:
            st = r.sum_topk
            out.append("        .sum_topk = .{")
            out.append(f"            .k_out = {st.k_out},")
            out.append(f"            .topk = {st.topk},")
            out.append(f'            .in_t = "{zig_escape(st.in_t)}",')
            out.append(f'            .sh_t = "{zig_escape(st.sh_t)}",')
            out.append(f'            .gt_t = "{zig_escape(st.gt_t)}",')
            out.append(f'            .out_t = "{zig_escape(st.out_t)}",')
            out.append(f"            .use_inv_pair = {'true' if st.use_inv_pair else 'false'},")
            out.append(f"            .has_dep = {'true' if st.has_dep else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(st.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(st.v1_defines)}",')
            out.append("        },")
        if r.group_small_m is None:
            out.append("        .group_small_m = null,")
        else:
            gs = r.group_small_m
            out.append("        .group_small_m = .{")
            out.append(f"            .e_cnt = {gs.e_cnt},")
            out.append(f"            .sort_desc = {'true' if gs.sort_desc else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(gs.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(gs.v1_defines)}",')
            out.append("        },")
        if r.group_small_m_hybrid is None:
            out.append("        .group_small_m_hybrid = null,")
        else:
            gh = r.group_small_m_hybrid
            out.append("        .group_small_m_hybrid = .{")
            out.append(f"            .e_cnt = {gh.e_cnt},")
            out.append(f"            .t_hot = {gh.t_hot},")
            out.append(f'            .v1_source = "{zig_escape(gh.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(gh.v1_defines)}",')
            out.append("        },")
        if r.rot_router_gate is None:
            out.append("        .rot_router_gate = null,")
        else:
            rr = r.rot_router_gate
            out.append("        .rot_router_gate = .{")
            out.append(f"            .k_dim = {rr.k_dim},")
            out.append(f"            .e_cnt = {rr.e_cnt},")
            out.append(f'            .xt = "{zig_escape(rr.xt)}",')
            out.append(f'            .v1_source = "{zig_escape(rr.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(rr.v1_defines)}",')
            out.append("        },")
        if r.prefill_router_i8 is None:
            out.append("        .prefill_router_i8 = null,")
        else:
            pr = r.prefill_router_i8
            out.append("        .prefill_router_i8 = .{")
            out.append(f'            .kind = "{zig_escape(pr.kind)}",')
            out.append(f'            .tout = "{zig_escape(pr.tout)}",')
            out.append(f"            .k_dim = {pr.k_dim},")
            out.append(f"            .e_cnt = {pr.e_cnt},")
            out.append(f"            .nk = {pr.nk},")
            out.append(f"            .bm_t = {pr.bm_t},")
            out.append(f"            .bn_t = {pr.bn_t},")
            out.append(f"            .nsg_t = {pr.nsg_t},")
            out.append(f"            .split_k = {pr.split_k},")
            out.append(f"            .needs_mpp = {'true' if pr.needs_mpp else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(pr.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(pr.v1_defines)}",')
            out.append("        },")
        if r.route_b256 is None:
            out.append("        .route_b256 = null,")
        else:
            rb = r.route_b256
            out.append("        .route_b256 = .{")
            out.append(f'            .stage = "{zig_escape(rb.stage)}",')
            out.append(f"            .e_cnt = {rb.e_cnt},")
            out.append(f"            .topk = {rb.topk},")
            out.append(f"            .bm = {rb.bm},")
            out.append(f"            .ntg = {rb.ntg},")
            out.append(f'            .v1_source = "{zig_escape(rb.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(rb.v1_defines)}",')
            out.append("        },")
        if r.route_par is None:
            out.append("        .route_par = null,")
        else:
            rp = r.route_par
            out.append("        .route_par = .{")
            out.append(f'            .stage = "{zig_escape(rp.stage)}",')
            out.append(f"            .e_cnt = {rp.e_cnt},")
            out.append(f"            .tile_bm = {rp.tile_bm},")
            out.append(f"            .topk = {rp.topk},")
            out.append(f"            .hot_min_m = {rp.hot_min_m},")
            out.append(f'            .v1_source = "{zig_escape(rp.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(rp.v1_defines)}",')
            out.append("        },")
        if r.det5_build_table is None:
            out.append("        .det5_build_table = null,")
        else:
            bt = r.det5_build_table
            out.append("        .det5_build_table = .{")
            out.append(f"            .ht_size = {bt.ht_size},")
            out.append(f"            .max_ovf = {bt.max_ovf},")
            out.append(f"            .bloom_words = {bt.bloom_words},")
            out.append(f'            .v1_source = "{zig_escape(bt.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(bt.v1_defines)}",')
            out.append("        },")
        if r.det5_fin is None:
            out.append("        .det5_fin = null,")
        else:
            df = r.det5_fin
            out.append("        .det5_fin = .{")
            out.append(f"            .k_out = {df.k_out},")
            out.append(f"            .vec_w = {df.vec_w},")
            out.append(f'            .out_t = "{zig_escape(df.out_t)}",')
            out.append(f'            .sh_t = "{zig_escape(df.sh_t)}",')
            out.append(f"            .with_shared = {'true' if df.with_shared else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(df.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(df.v1_defines)}",')
            out.append("        },")
        if r.qsa is None:
            out.append("        .qsa = null,")
        else:
            q = r.qsa
            out.append("        .qsa = .{")
            out.append(f'            .elem_t = "{zig_escape(q.elem_t)}",')
            out.append(f"            .tgs = {q.tgs},")
            out.append(f"            .topk = {q.topk},")
            out.append(f"            .digits = {q.digits},")
            out.append(f"            .items_thr = {q.items_thr},")
            out.append(f"            .gqa = {q.gqa},")
            out.append(f"            .ch = {q.ch},")
            out.append(f"            .ns = {q.ns},")
            out.append(f"            .blk_kv = {'true' if q.blk_kv else 'false'},")
            out.append(f"            .k_mode = {q.k_mode},")
            out.append(f'            .v1_source = "{zig_escape(q.v1_source)}",')
            out.append(f'            .v1_header_define = "{zig_escape(q.v1_header_define)}",')
            out.append(f'            .v1_defines = "{zig_escape(q.v1_defines)}",')
            out.append("        },")
        if r.router_softmax is None:
            out.append("        .router_softmax = null,")
        else:
            rs = r.router_softmax
            out.append("        .router_softmax = .{")
            out.append(f"            .gate_k = {rs.gate_k},")
            out.append(f'            .tout = "{zig_escape(rs.tout)}",')
            out.append(f"            .ne = {rs.ne},")
            out.append(f"            .nk = {rs.nk},")
            out.append(f"            .tg = {rs.tg},")
            out.append(f"            .norm = {'true' if rs.norm else 'false'},")
            out.append(f"            .has_gate = {'true' if rs.has_gate else 'false'},")
            out.append("        },")
        if r.gdn_decode_replay is None:
            out.append("        .gdn_decode_replay = null,")
        else:
            dr = r.gdn_decode_replay
            out.append("        .gdn_decode_replay = .{")
            out.append(f'            .st_t = "{zig_escape(dr.st_t)}",')
            out.append(f"            .hk = {dr.hk},")
            out.append(f"            .hv = {dr.hv},")
            out.append(f"            .dk = {dr.dk},")
            out.append(f"            .dv = {dr.dv},")
            out.append(f"            .conv_c = {dr.conv_c},")
            out.append("        },")
        if r.gdn_decode_1disp_strided is None:
            out.append("        .gdn_decode_1disp_strided = null,")
        else:
            d1 = r.gdn_decode_1disp_strided
            out.append("        .gdn_decode_1disp_strided = .{")
            out.append(f'            .st_t = "{zig_escape(d1.st_t)}",')
            out.append(f"            .hk = {d1.hk},")
            out.append(f"            .hv = {d1.hv},")
            out.append(f"            .dk = {d1.dk},")
            out.append(f"            .dv = {d1.dv},")
            out.append(f"            .conv_c = {d1.conv_c},")
            out.append(f"            .tl = {d1.tl},")
            out.append(f"            .qs_stride = {d1.qs_stride},")
            out.append(f"            .linear = {d1.linear},")
            out.append(f"            .z_off = {d1.z_off},")
            out.append(f"            .z_stride = {d1.z_stride},")
            out.append(f"            .eps_bits = {d1.eps_bits},")
            out.append(f"            .ab_stride = {d1.ab_stride},")
            out.append(f"            .a_off = {d1.a_off},")
            out.append(f"            .b_off = {d1.b_off},")
            out.append(f'            .v1_kernel_name = "{zig_escape(d1.v1_kernel_name)}",')
            out.append(f'            .v1_source = "{zig_escape(d1.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(d1.v1_defines)}",')
            out.append("        },")
        if r.gdn_rot_and_ab is None:
            out.append("        .gdn_rot_and_ab = null,")
        else:
            ra = r.gdn_rot_and_ab
            out.append("        .gdn_rot_and_ab = .{")
            out.append(f"            .k_dim = {ra.k_dim},")
            out.append(f"            .hv = {ra.hv},")
            out.append(f'            .rot_t = "{zig_escape(ra.rot_t)}",')
            out.append(f'            .v1_source = "{zig_escape(ra.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(ra.v1_defines)}",')
            out.append("        },")
        if r.gdn_norm_gate_quant is None:
            out.append("        .gdn_norm_gate_quant = null,")
        else:
            ng = r.gdn_norm_gate_quant
            out.append("        .gdn_norm_gate_quant = .{")
            out.append(f'            .yt = "{zig_escape(ng.yt)}",')
            out.append(f'            .zt = "{zig_escape(ng.zt)}",')
            out.append(f'            .nt = "{zig_escape(ng.nt)}",')
            out.append(f"            .hv = {ng.hv},")
            out.append(f"            .z_off = {ng.z_off},")
            out.append(f"            .z_stride = {ng.z_stride},")
            out.append(f"            .eps_bits = {ng.eps_bits},")
            out.append(f"            .rows_per_sg = {ng.rows_per_sg},")
            out.append(f"            .ngq_fast = {ng.ngq_fast},")
            out.append(f'            .v1_source = "{zig_escape(ng.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(ng.v1_defines)}",')
            out.append("        },")
        if r.gdn_wy_prep is None:
            out.append("        .gdn_wy_prep = null,")
        else:
            wp = r.gdn_wy_prep
            out.append("        .gdn_wy_prep = .{")
            out.append(f'            .in_t = "{zig_escape(wp.in_t)}",')
            out.append(f'            .a_log_t = "{zig_escape(wp.a_log_t)}",')
            out.append(f"            .hk = {wp.hk},")
            out.append(f"            .hv = {wp.hv},")
            out.append(f"            .qkv_stride = {wp.qkv_stride},")
            out.append(f"            .qkv_off = {wp.qkv_off},")
            out.append(f"            .a_stride = {wp.a_stride},")
            out.append(f"            .a_off = {wp.a_off},")
            out.append(f"            .b_stride = {wp.b_stride},")
            out.append(f"            .b_off = {wp.b_off},")
            out.append(f"            .eps_bits = {wp.eps_bits},")
            out.append(f"            .qk_chunk = {wp.qk_chunk},")
            out.append(f"            .has_conv_init = {'true' if wp.has_conv_init else 'false'},")
            out.append(f"            .wy_step2_nax = {wp.wy_step2_nax},")
            out.append(f'            .v1_kernel_name = "{zig_escape(wp.v1_kernel_name)}",')
            out.append(f'            .v1_source = "{zig_escape(wp.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(wp.v1_defines)}",')
            out.append("        },")
        if r.gdn_wy_state_out is None:
            out.append("        .gdn_wy_state_out = null,")
        else:
            ws = r.gdn_wy_state_out
            out.append("        .gdn_wy_state_out = .{")
            out.append(f'            .st_t = "{zig_escape(ws.st_t)}",')
            out.append(f'            .out_t = "{zig_escape(ws.out_t)}",')
            out.append(f"            .hk = {ws.hk},")
            out.append(f"            .hv = {ws.hv},")
            out.append(f"            .dv_split = {ws.dv_split},")
            out.append(f"            .serial_nsg = {ws.serial_nsg},")
            out.append(f"            .seg_g = {ws.seg_g},")
            out.append(f"            .s_out_t = {'true' if ws.s_out_t else 'false'},")
            out.append(f"            .qk_chunk = {ws.qk_chunk},")
            out.append(f"            .has_ssm_init = {'true' if ws.has_ssm_init else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(ws.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(ws.v1_defines)}",')
            out.append("        },")
        if r.hc_l1_fast is None:
            out.append("        .hc_l1_fast = null,")
        else:
            h1 = r.hc_l1_fast
            out.append("        .hc_l1_fast = .{")
            out.append(f"            .hc = {h1.hc},")
            out.append(f"            .hidden = {h1.hidden},")
            out.append(f"            .n_down = {h1.n_down},")
            out.append(f"            .bm = {h1.bm},")
            out.append(f"            .nsg = {h1.nsg},")
            out.append(f"            .eps_bits = {h1.eps_bits},")
            out.append(f"            .with_write = {'true' if h1.with_write else 'false'},")
            out.append(f"            .with_inj = {'true' if h1.with_inj else 'false'},")
            out.append(f"            .fast3 = {h1.fast3},")
            out.append(f"            .row_par = {'true' if h1.row_par else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(h1.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(h1.v1_defines)}",')
            out.append("        },")
        if r.hc_l2_u2v is None:
            out.append("        .hc_l2_u2v = null,")
        else:
            h2 = r.hc_l2_u2v
            out.append("        .hc_l2_u2v = .{")
            out.append(f"            .hc = {h2.hc},")
            out.append(f"            .hidden = {h2.hidden},")
            out.append(f"            .bm = {h2.bm},")
            out.append(f"            .nsg = {h2.nsg},")
            out.append(f"            .up_jhs = {h2.up_jhs},")
            out.append(f"            .u2v_mode = {h2.u2v_mode},")
            out.append(f"            .with_inj = {'true' if h2.with_inj else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(h2.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(h2.v1_defines)}",')
            out.append("        },")
        if r.hc_prefill_down is None:
            out.append("        .hc_prefill_down = null,")
        else:
            hp = r.hc_prefill_down
            out.append("        .hc_prefill_down = .{")
            out.append(f"            .hc = {hp.hc},")
            out.append(f"            .hidden = {hp.hidden},")
            out.append(f"            .bm = {hp.bm},")
            out.append(f"            .nsg = {hp.nsg},")
            out.append(f"            .mt_down = {hp.mt_down},")
            out.append(f"            .eps_bits = {hp.eps_bits},")
            out.append(f"            .with_write = {'true' if hp.with_write else 'false'},")
            out.append(f"            .with_inj = {'true' if hp.with_inj else 'false'},")
            out.append(f"            .split_k = {hp.split_k},")
            out.append(f"            .mega_fast = {hp.mega_fast},")
            out.append(f"            .mega_1pass = {hp.mega_1pass},")
            out.append(f"            .mega_swz_sk = {hp.mega_swz_sk},")
            out.append(f"            .part_f16 = {'true' if hp.part_f16 else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(hp.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(hp.v1_defines)}",')
            out.append("        },")
        if r.hc_silu_quant_rf_part is None:
            out.append("        .hc_silu_quant_rf_part = null,")
        else:
            hs = r.hc_silu_quant_rf_part
            out.append("        .hc_silu_quant_rf_part = .{")
            out.append(f"            .with_inj = {'true' if hs.with_inj else 'false'},")
            out.append(f"            .part_f16 = {'true' if hs.part_f16 else 'false'},")
            out.append(f"            .hc5_fast = {'true' if hs.hc5_fast else 'false'},")
            out.append(f'            .v1_source = "{zig_escape(hs.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(hs.v1_defines)}",')
            out.append("        },")
        if r.hc_up_mix_prefill_from_h is None:
            out.append("        .hc_up_mix_prefill_from_h = null,")
        else:
            hu = r.hc_up_mix_prefill_from_h
            out.append("        .hc_up_mix_prefill_from_h = .{")
            out.append(f"            .hc = {hu.hc},")
            out.append(f"            .hidden = {hu.hidden},")
            out.append(f"            .bm = {hu.bm},")
            out.append(f"            .bn = {hu.bn},")
            out.append(f"            .nsg = {hu.nsg},")
            out.append(f"            .up_v2 = {hu.up_v2},")
            out.append(f"            .q_use_htile = {hu.q_use_htile},")
            out.append(f"            .q_ot_rows = {hu.q_ot_rows},")
            out.append(f"            .hc6_swz = {hu.hc6_swz},")
            out.append(f"            .hc6_swz_w_ovr = {hu.hc6_swz_w_ovr},")
            out.append(f"            .up_fast = {hu.up_fast},")
            out.append(f"            .mt_up = {hu.mt_up},")
            out.append(f"            .up_exp2 = {hu.up_exp2},")
            out.append(f"            .up_vec4 = {hu.up_vec4},")
            out.append(f'            .v1_source = "{zig_escape(hu.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(hu.v1_defines)}",')
            out.append("        },")
        if r.dense_i8_fold is not None:
            df = r.dense_i8_fold
            out.append("        .dense_i8_fold = .{")
            out.append(f"            .bm = {df.bm},")
            out.append(f"            .bn = {df.bn},")
            out.append(f"            .nsg = {df.nsg},")
            out.append(f"            .swz = {df.swz},")
            out.append(f"            .order2d = {'true' if df.order2d else 'false'},")
            out.append(f"            .split = {df.split},")
            out.append(f"            .fb = {df.fb},")
            out.append(f"            .n_dim = {df.n_dim},")
            out.append(f"            .k_dim = {df.k_dim},")
            out.append(f'            .out_t = "{zig_escape(df.out_t)}",')
            out.append(f'            .v1_source = "{zig_escape(df.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(df.v1_defines)}",')
            out.append("        },")
        if r.dense_i8_narrow is not None:
            dn = r.dense_i8_narrow
            out.append("        .dense_i8_narrow = .{")
            out.append(f"            .bm = {dn.bm},")
            out.append(f"            .bn = {dn.bn},")
            out.append(f"            .nsg = {dn.nsg},")
            out.append(f"            .xs_blk_major = {'true' if dn.xs_blk_major else 'false'},")
            out.append(f'            .out_t = "{zig_escape(dn.out_t)}",')
            out.append(f'            .v1_source = "{zig_escape(dn.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(dn.v1_defines)}",')
            out.append("        },")
        if r.quant_rot is None:
            out.append("        .quant_rot = null,")
        else:
            qr = r.quant_rot
            out.append("        .quant_rot = .{")
            out.append(f"            .kind = .{qr.kind},")
            out.append(f'            .out_dtype = "{zig_escape(qr.out_dtype)}",')
            out.append(f"            .k_tpl = {qr.k_tpl},")
            out.append(f'            .v1_source = "{zig_escape(qr.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(qr.v1_defines)}",')
            out.append(f"            .v1_needs_sign_lut = {'true' if qr.v1_needs_sign_lut else 'false'},")
            out.append("        },")
        if r.coop_b256 is None:
            out.append("        .coop_b256 = null,")
        else:
            cb = r.coop_b256
            out.append("        .coop_b256 = .{")
            out.append(f"            .kind = .{cb.kind},")
            out.append(f"            .bm_t = {cb.bm_t},")
            out.append(f"            .e_half = {cb.e_half},")
            out.append(f'            .v1_source = "{zig_escape(cb.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(cb.v1_defines)}",')
            out.append("        },")
        if r.hint4l_decode is not None:
            hd = r.hint4l_decode
            out.append("        .hint4l_decode = .{")
            out.append(f"            .kind = .{hd.kind},")
            out.append(f"            .m_tok = {hd.m_tok},")
            out.append(f"            .k_dim = {hd.k_dim},")
            out.append(f"            .n_dim = {hd.n_dim},")
            out.append(f"            .topk = {hd.topk},")
            out.append(f'            .v1_source = "{zig_escape(hd.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(hd.v1_defines)}",')
            out.append("        },")
        if r.qk_norm_rope_256 is not None:
            qk = r.qk_norm_rope_256
            out.append("        .qk_norm_rope_256 = .{")
            out.append(f"            .hq = {qk.hq},")
            out.append(f"            .hk = {qk.hk},")
            out.append(f"            .seq_len = {qk.seq_len},")
            out.append(f"            .rd = {qk.rd},")
            out.append(f'            .v1_source = "{zig_escape(qk.v1_source)}",')
            out.append("        },")
        if r.ple_layer2 is not None:
            pl = r.ple_layer2
            out.append("        .ple_layer2 = .{")
            out.append(f"            .kind = .{pl.kind},")
            out.append(f"            .hc = {pl.hc},")
            out.append(f"            .hidden = {pl.hidden},")
            out.append(f"            .eps_bits = {pl.eps_bits},")
            out.append(f"            .state_len = {pl.state_len},")
            out.append(f"            .k_size = {pl.k_size},")
            out.append(f"            .dilation = {pl.dilation},")
            out.append(f'            .v1_source = "{zig_escape(pl.v1_source)}",')
            out.append(f'            .v1_defines = "{zig_escape(pl.v1_defines)}",')
            out.append("        },")
        out.append("        .shapes = &.{")
        for s in r.shapes:
            m_part = f".m_dim = {s.m_dim}, " if s.m_dim != 0 else ""
            out.append(
                f"            .{{ .kind = .{s.kind}, .grid = .{{ {s.gx}, {s.gy}, {s.gz} }}, "
                f".tg = .{{ {s.tx}, {s.ty}, {s.tz} }}, .p01_cnt = {s.p01_cnt}, "
                f".short_cnt = {s.short_cnt}, .count = {s.count}, "
                f"{m_part}.n_dim = {s.n_dim}, .k_dim = {s.k_dim} }},"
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
    out.append("pub const MathModeLookupError = error{")
    out.append("    UnknownServedBaseName,")
    out.append("    UnknownServedPipeline,")
    out.append("    UnknownServedRecordLine,")
    out.append("    EmptyLookupKey,")
    out.append("    ConflictingServedMathMode,")
    out.append("};")
    out.append("")
    out.append("pub fn mathModeName(m: MathMode) []const u8 {")
    out.append("    return @tagName(m);")
    out.append("}")
    out.append("")
    out.append("/// Look up the TSV `MATH_MODE` for a v2 graph ID across all served rows mapped to it.")
    out.append("/// Returns `null` when no served TSV row is mapped to `v2_graph`; fails closed with")
    out.append("/// `error.ConflictingServedMathMode` if two mapped rows disagree.")
    out.append("pub fn mathModeForV2Graph(v2_graph: []const u8) MathModeLookupError!?MathMode {")
    out.append("    if (v2_graph.len == 0) return error.EmptyLookupKey;")
    out.append("    var found: ?MathMode = null;")
    out.append("    for (ROWS) |row| {")
    out.append("        const vg = row.v2_graph orelse continue;")
    out.append("        if (!std.mem.eql(u8, vg, v2_graph)) continue;")
    out.append("        if (found) |prev| {")
    out.append("            if (prev != row.math_mode) return error.ConflictingServedMathMode;")
    out.append("        } else {")
    out.append("            found = row.math_mode;")
    out.append("        }")
    out.append("    }")
    out.append("    return found;")
    out.append("}")
    out.append("")
    out.append("/// Look up the TSV `MATH_MODE` for a served `BASE_NAME` across all recorded rows.")
    out.append("/// Fails closed if the base name is absent or has conflicting modes (e.g. `<builtin>`).")
    out.append("pub fn mathModeForBaseName(base_name: []const u8) MathModeLookupError!MathMode {")
    out.append("    if (base_name.len == 0) return error.EmptyLookupKey;")
    out.append("    var found: ?MathMode = null;")
    out.append("    for (ROWS) |row| {")
    out.append("        if (!std.mem.eql(u8, row.base_name, base_name)) continue;")
    out.append("        if (found) |prev| {")
    out.append("            if (prev != row.math_mode) return error.ConflictingServedMathMode;")
    out.append("        } else {")
    out.append("            found = row.math_mode;")
    out.append("        }")
    out.append("    }")
    out.append("    return found orelse error.UnknownServedBaseName;")
    out.append("}")
    out.append("")
    out.append("/// Look up the TSV `MATH_MODE` by exact recorded `PIPELINE` name.")
    out.append("pub fn mathModeForPipeline(pipeline: []const u8) MathModeLookupError!MathMode {")
    out.append("    if (pipeline.len == 0) return error.EmptyLookupKey;")
    out.append("    var found: ?MathMode = null;")
    out.append("    for (ROWS) |row| {")
    out.append("        if (!std.mem.eql(u8, row.pipeline, pipeline)) continue;")
    out.append("        if (found) |prev| {")
    out.append("            if (prev != row.math_mode) return error.ConflictingServedMathMode;")
    out.append("        } else {")
    out.append("            found = row.math_mode;")
    out.append("        }")
    out.append("    }")
    out.append("    return found orelse error.UnknownServedPipeline;")
    out.append("}")
    out.append("")
    out.append("/// Look up the TSV `MATH_MODE` across all recorded rows whose `PIPELINE` begins with `prefix`.")
    out.append("/// Used for >255-char custom kernel pipelines whose `BASE_NAME` column is `<builtin>`.")
    out.append("pub fn mathModeForPipelinePrefix(prefix: []const u8) MathModeLookupError!MathMode {")
    out.append("    if (prefix.len == 0) return error.EmptyLookupKey;")
    out.append("    var found: ?MathMode = null;")
    out.append("    for (ROWS) |row| {")
    out.append("        if (!std.mem.startsWith(u8, row.pipeline, prefix)) continue;")
    out.append("        if (found) |prev| {")
    out.append("            if (prev != row.math_mode) return error.ConflictingServedMathMode;")
    out.append("        } else {")
    out.append("            found = row.math_mode;")
    out.append("        }")
    out.append("    }")
    out.append("    return found orelse error.UnknownServedPipeline;")
    out.append("}")
    out.append("")
    out.append("/// Look up the TSV `MATH_MODE` by 1-based TSV `record_line`.")
    out.append("pub fn mathModeForRecordLine(record_line: u32) MathModeLookupError!MathMode {")
    out.append("    for (ROWS) |row| {")
    out.append("        if (row.record_line == record_line) return row.math_mode;")
    out.append("    }")
    out.append("    return error.UnknownServedRecordLine;")
    out.append("}")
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
    v1_metal_path: pathlib.Path,
    v1_fused_zig_path: pathlib.Path,
    v1_qsa_zig_path: pathlib.Path,
    v1_hint4l_moe_zig_path: pathlib.Path,
    v1_epilogue_zig_path: pathlib.Path,
    v1_gdn_chunk_zig_path: pathlib.Path,
    v1_hc_zig_path: pathlib.Path,
    v1_ple_zig_path: pathlib.Path,
    v1_root_zig_path: pathlib.Path,
    sizes: V2SupportedSizes,
    rows: list[DispatchRow],
    rendered: str,
) -> None:
    zig_src = v1_zig_path.read_text(encoding="utf-8")
    metal_src = v1_metal_path.read_text(encoding="utf-8")
    fused_zig_src = v1_fused_zig_path.read_text(encoding="utf-8")
    hint4l_zig_src = v1_hint4l_moe_zig_path.read_text(encoding="utf-8")
    qsa_zig_src = v1_qsa_zig_path.read_text(encoding="utf-8")
    hint4l_moe_zig_src = v1_hint4l_moe_zig_path.read_text(encoding="utf-8")
    epilogue_zig_src = v1_epilogue_zig_path.read_text(encoding="utf-8")
    gdn_chunk_zig_src = v1_gdn_chunk_zig_path.read_text(encoding="utf-8")
    hc_zig_src = v1_hc_zig_path.read_text(encoding="utf-8")
    ple_zig_src = v1_ple_zig_path.read_text(encoding="utf-8")
    root_zig_src = v1_root_zig_path.read_text(encoding="utf-8")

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
                    swiglu_rot=r.swiglu_rot,
                    sum_topk=r.sum_topk,
                    group_small_m=r.group_small_m,
                    group_small_m_hybrid=r.group_small_m_hybrid,
                    rot_router_gate=r.rot_router_gate,
                    prefill_router_i8=r.prefill_router_i8,
                    route_b256=r.route_b256,
                    route_par=r.route_par,
                    det5_build_table=r.det5_build_table,
                    det5_fin=r.det5_fin,
                    qsa=r.qsa,
                    router_softmax=r.router_softmax,
                    gdn_decode_replay=r.gdn_decode_replay,
                    gdn_decode_1disp_strided=r.gdn_decode_1disp_strided,
                    gdn_rot_and_ab=r.gdn_rot_and_ab,
                    gdn_norm_gate_quant=r.gdn_norm_gate_quant,
                    gdn_wy_prep=r.gdn_wy_prep,
                    gdn_wy_state_out=r.gdn_wy_state_out,
                    hc_l1_fast=r.hc_l1_fast,
                    hc_l2_u2v=r.hc_l2_u2v,
                    hc_prefill_down=r.hc_prefill_down,
                    hc_silu_quant_rf_part=r.hc_silu_quant_rf_part,
                    hc_up_mix_prefill_from_h=r.hc_up_mix_prefill_from_h,
                    dense_i8_fold=r.dense_i8_fold,
                    dense_i8_narrow=r.dense_i8_narrow,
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
        verify_define_rules_against_v1_texts(zig_src, metal_src, mut_fast3)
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
                    swiglu_rot=r.swiglu_rot,
                    sum_topk=r.sum_topk,
                    group_small_m=r.group_small_m,
                    group_small_m_hybrid=r.group_small_m_hybrid,
                    rot_router_gate=r.rot_router_gate,
                    prefill_router_i8=r.prefill_router_i8,
                    route_b256=r.route_b256,
                    route_par=r.route_par,
                    det5_build_table=r.det5_build_table,
                    det5_fin=r.det5_fin,
                    qsa=r.qsa,
                    router_softmax=r.router_softmax,
                    gdn_decode_replay=r.gdn_decode_replay,
                    gdn_decode_1disp_strided=r.gdn_decode_1disp_strided,
                    gdn_rot_and_ab=r.gdn_rot_and_ab,
                    gdn_norm_gate_quant=r.gdn_norm_gate_quant,
                    gdn_wy_prep=r.gdn_wy_prep,
                    gdn_wy_state_out=r.gdn_wy_state_out,
                    hc_l1_fast=r.hc_l1_fast,
                    hc_l2_u2v=r.hc_l2_u2v,
                    hc_prefill_down=r.hc_prefill_down,
                    hc_silu_quant_rf_part=r.hc_silu_quant_rf_part,
                    hc_up_mix_prefill_from_h=r.hc_up_mix_prefill_from_h,
                    dense_i8_fold=r.dense_i8_fold,
                    dense_i8_narrow=r.dense_i8_narrow,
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
        verify_define_rules_against_v1_texts(zig_src, metal_src, mut_nsg4)
    except ValueError as exc:
        print(f"[self-test] PASS nsg4 SMEM_X=1 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: nsg4 SMEM_X=1 mutant was NOT caught!")

    # Negative test 1c (non-circular): swap format argument order in v1 hint8_gemv.zig source!
    mut_zig_swap = zig_src.replace("pair_v, smem_x_v", "smem_x_v, pair_v", 1)
    assert mut_zig_swap != zig_src
    try:
        verify_define_rules_against_v1_texts(mut_zig_swap, metal_src, rows, "<swapped-arg-order-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS swapped v1 zig fmt-arg-order mutant caught: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: swapped v1 zig fmt-arg-order mutant was NOT caught!")

    # Negative test 2a (pre-parse): drop one detail line BEFORE parsing!
    det_text = detail_path.read_text(encoding="utf-8")
    det_lines = det_text.splitlines()
    sum_text = summary_path.read_text(encoding="utf-8")
    drop_idx = next(i for i, ln in enumerate(det_lines) if i >= 2 and "hint8_gemv_blk_nsg4_4" in ln)
    dropped_det = "\n".join(det_lines[:drop_idx] + det_lines[drop_idx + 1 :]) + "\n"
    try:
        parse_recording_texts(dropped_det, sum_text, sizes, "<dropped-detail-mutant>")
    except ValueError as exc:
        print(f"[self-test] PASS pre-parse dropped-detail mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse dropped-detail mutant was NOT caught!")

    # Negative test 2b (pre-parse): drop one summary row BEFORE parsing!
    sum_lines = sum_text.splitlines()
    s_drop_idx = next(i for i, ln in enumerate(sum_lines) if i >= 3 and "tnx_hint8_gemv_blk_nsg4" in ln)
    dropped_sum = "\n".join(sum_lines[:s_drop_idx] + sum_lines[s_drop_idx + 1 :]) + "\n"
    try:
        parse_recording_texts(det_text, dropped_sum, sizes, "<dropped-summary-mutant>")
    except ValueError as exc:
        print(f"[self-test] PASS pre-parse dropped-summary mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse dropped-summary mutant was NOT caught!")

    # Negative test 2c (pre-parse K mutant): edit c2:8 K in the raw detail text BEFORE parsing
    # on BOTH an exact-b0 row (BM=4) and a bucket-padded row (BM=5)!
    for label, pipe_sub, old_c2, new_c2 in (
        ("BM=4 exact-b0", "hint8_gemv_blk_nsg4_4_256_", "c2:8=[2048,4096]", "c2:8=[2048,2048]"),
        ("BM=5 bucket-b0", "hint8_gemv_blk_nsg4_5_256_", "c2:8=[2048,4096]", "c2:8=[2048,2048]"),
    ):
        k_mut_lines = list(det_lines)
        k_idx = next(i for i, ln in enumerate(k_mut_lines) if i >= 2 and pipe_sub in ln and old_c2 in ln)
        k_mut_lines[k_idx] = k_mut_lines[k_idx].replace(old_c2, new_c2, 1)
        try:
            parse_recording_texts("\n".join(k_mut_lines) + "\n", sum_text, sizes, f"<pre-parse-K-mutant-{label}>")
        except ValueError as exc:
            if "recorded b0=" not in exc.args[0]:
                raise RuntimeError(f"FAIL: pre-parse c2:8 K mutant ({label}) failed for wrong reason: {exc.args[0]}")
            print(f"[self-test] PASS pre-parse c2:8 K mutant ({label}) caught by b0 check: {exc.args[0]}")
        else:
            raise RuntimeError(f"FAIL: pre-parse c2:8 K mutant ({label}) was NOT caught!")

    # Negative test 1d (non-circular): mutate FUSED_MOE_MODE 6 -> 7 in hint8_moe_fused.zig source!
    mut_fused_sw = fused_zig_src.replace('#define FUSED_MOE_MODE 6\\n" ++ SIGN_LUT_HEADER', '#define FUSED_MOE_MODE 7\\n" ++ SIGN_LUT_HEADER', 1)
    assert mut_fused_sw != fused_zig_src
    try:
        verify_swiglu_rot_rules_against_v1_text(mut_fused_sw, rows, "<mutated-fused-mode-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS swiglu_rot FUSED_MOE_MODE mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: swiglu_rot FUSED_MOE_MODE mutant was NOT caught!")

    # Negative test 1e (non-circular): mutate SUM_TOPK_VEC8 1 -> 0 in hint8_moe_fused.zig source!
    mut_fused_st = fused_zig_src.replace(
        "#define FUSED_MOE_MODE 43\\n#define SUM_TOPK_VEC8 1\\n",
        "#define FUSED_MOE_MODE 43\\n#define SUM_TOPK_VEC8 0\\n",
        1,
    )
    assert mut_fused_st != fused_zig_src
    try:
        verify_sum_topk_rules_against_v1_text(mut_fused_st, rows, "<mutated-sum-topk-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS sum_topk SUM_TOPK_VEC8 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: sum_topk SUM_TOPK_VEC8 mutant was NOT caught!")

    # Negative test 2c-swrot (pre-parse): edit gy on hint8_moe_swiglu_rot in raw detail TSV BEFORE parsing!
    sw_mut_lines = list(det_lines)
    sw_idx = next(i for i, ln in enumerate(sw_mut_lines) if i >= 2 and "qs_ck_hint8_moe_swiglu_rot_bfloat16_t_" in ln and "\t64\t32\t1\t" in ln)
    sw_mut_lines[sw_idx] = sw_mut_lines[sw_idx].replace("\t64\t32\t1\t", "\t64\t16\t1\t", 1)
    try:
        parse_recording_texts("\n".join(sw_mut_lines) + "\n", sum_text, sizes, "<pre-parse-swrot-gy-mutant>")
    except ValueError as exc:
        if "recorded b0=" not in exc.args[0]:
            raise RuntimeError(f"FAIL: swiglu_rot gy mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse swiglu_rot gy mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse swiglu_rot gy mutant was NOT caught!")

    # Negative test 2c-sumtopk (pre-parse): edit M (gy and c2:8) on hint8_moe_sum_topk_shared_v4 BEFORE parsing!
    st_mut_lines = list(det_lines)
    st_idx = next(i for i, ln in enumerate(st_mut_lines) if i >= 2 and "qs_ck_hint8_moe_sum_topk_shared_v4_" in ln and "\t256\t4\t1\t" in ln)
    st_mut_lines[st_idx] = st_mut_lines[st_idx].replace("\t256\t4\t1\t", "\t256\t8\t1\t", 1).replace("c2:8=[4,2048]", "c2:8=[8,2048]", 1)
    try:
        parse_recording_texts("\n".join(st_mut_lines) + "\n", sum_text, sizes, "<pre-parse-sumtopk-m-mutant>")
    except ValueError as exc:
        if "recorded b0=" not in exc.args[0]:
            raise RuntimeError(f"FAIL: sum_topk M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse sum_topk M mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse sum_topk M mutant was NOT caught!")

    # Negative test 1f (non-circular): mutate SORT_DESC 1 -> 0 in hint8_moe_fused.zig!
    mut_gsm_zig = fused_zig_src.replace(
        "#define FUSED_MOE_MODE 11\\n#define SORT_DESC 1\\n#include <metal_atomic>\\n",
        "#define FUSED_MOE_MODE 11\\n#define SORT_DESC 0\\n#include <metal_atomic>\\n",
        1,
    )
    assert mut_gsm_zig != fused_zig_src
    try:
        verify_moe_route_gate_rules_against_v1_text(mut_gsm_zig, rows, "<mutated-gsm-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS group_small_m SORT_DESC mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: group_small_m SORT_DESC mutant was NOT caught!")

    # Negative test 1g (non-circular): mutate MODE 17 -> MODE 40 in getRotRouterGateKernel!
    mut_rrg_zig = fused_zig_src.replace(
        '"#define FUSED_MOE_MODE 17\\n" ++ SIGN_LUT_HEADER',
        '"#define FUSED_MOE_MODE 40\\n" ++ SIGN_LUT_HEADER',
        1,
    )
    assert mut_rrg_zig != fused_zig_src
    try:
        verify_moe_route_gate_rules_against_v1_text(mut_rrg_zig, rows, "<mutated-rrg-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS rot_router_gate MODE 17 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: rot_router_gate MODE 17 mutant was NOT caught!")

    # Negative test 2c-rrg (pre-parse): edit M (gy) on hint8_moe_rot_router_gate BEFORE parsing!
    rrg_mut_lines = list(det_lines)
    rrg_idx = next(i for i, ln in enumerate(rrg_mut_lines) if i >= 2 and "qs_ck_hint8_moe_rot_router_gate_" in ln and "\t8448\t3\t1\t" in ln)
    rrg_mut_lines[rrg_idx] = rrg_mut_lines[rrg_idx].replace("\t8448\t3\t1\t", "\t8448\t4\t1\t", 1)
    try:
        parse_recording_texts("\n".join(rrg_mut_lines) + "\n", sum_text, sizes, "<pre-parse-rrg-m-mutant>")
    except ValueError as exc:
        print(f"[self-test] PASS pre-parse rot_router_gate M mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse rot_router_gate M mutant was NOT caught!")

    # Negative test 1h (non-circular): mutate QSA_SRC_SELECT_PACKED QSA_KERNEL 2 -> 3 in qsa.zig!
    mut_qsa_sel = qsa_zig_src.replace(
        'const QSA_SRC_SELECT_PACKED: [*:0]const u8 = "#define QSA_KERNEL 2\\n#define QSA_SELECT_PACKED 1\\n" ++ QSA_METAL_SRC;',
        'const QSA_SRC_SELECT_PACKED: [*:0]const u8 = "#define QSA_KERNEL 3\\n#define QSA_SELECT_PACKED 1\\n" ++ QSA_METAL_SRC;',
        1,
    )
    assert mut_qsa_sel != qsa_zig_src
    try:
        verify_qsa_rules_against_v1_text(mut_qsa_sel, rows, "<mutated-qsa-select-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS qsa select_packed kernel mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: qsa select_packed kernel mutant was NOT caught!")

    # Negative test 1i (non-circular): mutate QSA_HDR_NAX -> QSA_HDR_STD on prefill_nax_i8_paired in qsa.zig!
    mut_qsa_hdr = qsa_zig_src.replace(
        "QSA_SRC_PREFILL_NAX_I8_PAIRED,\n            QSA_HDR_NAX,",
        "QSA_SRC_PREFILL_NAX_I8_PAIRED,\n            QSA_HDR_STD,",
        1,
    )
    assert mut_qsa_hdr != qsa_zig_src
    try:
        verify_qsa_rules_against_v1_text(mut_qsa_hdr, rows, "<mutated-qsa-hdr-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS qsa prefill NAX header mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: qsa prefill NAX header mutant was NOT caught!")

    # Negative test 2c-qsa-sel (pre-parse): mutate nb=4431 -> nb=2048 on L274 select_packed BEFORE parsing!
    qs_mut_lines = list(det_lines)
    qs_idx = next(i for i, ln in enumerate(qs_mut_lines) if i >= 2 and "tnx_qsa_select_packed_half_512_512_8_1_16_" in ln and "c1:12=[1,17724,4431]" in ln)
    qs_mut_lines[qs_idx] = qs_mut_lines[qs_idx].replace("c1:12=[1,17724,4431]", "c1:12=[1,17724,2048]", 1)
    try:
        parse_recording_texts("\n".join(qs_mut_lines) + "\n", sum_text, sizes, "<pre-parse-qsa-sel-nb-mutant>")
    except ValueError as exc:
        if "expected select_packed" not in exc.args[0]:
            raise RuntimeError(f"FAIL: qsa select_packed nb mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse qsa select_packed nb mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse qsa select_packed nb mutant was NOT caught!")

    # Negative test 2c-qsa-dec (pre-parse): mutate gy=2 -> gy=4 on L262 decode_parts BEFORE parsing!
    qd_mut_lines = list(det_lines)
    qd_idx = next(i for i, ln in enumerate(qd_mut_lines) if i >= 2 and "tnx_qsa_decode_parts_bfloat16_t_8_32_1_" in ln and "\t16640\t2\t1\t" in ln)
    qd_mut_lines[qd_idx] = qd_mut_lines[qd_idx].replace("\t16640\t2\t1\t", "\t16640\t4\t1\t", 1)
    try:
        parse_recording_texts("\n".join(qd_mut_lines) + "\n", sum_text, sizes, "<pre-parse-qsa-dec-gy-mutant>")
    except ValueError as exc:
        if "decode_parts buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: qsa decode_parts gy mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse qsa decode_parts gy mutant caught by b0/b9/b10 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse qsa decode_parts gy mutant was NOT caught!")

    # Negative test 2c-qsa-kvstats-splits (pre-parse): mutate gx on L254 kvstats_part so n_splits != min(64, ceil(kv/256))!
    qks_mut_lines = list(det_lines)
    qks_idx = next(i for i, ln in enumerate(qks_mut_lines) if i >= 2 and "tnx_qsa_kvstats_part_" in ln and "\t2048\t32\t1\t" in ln)
    qks_mut_lines[qks_idx] = qks_mut_lines[qks_idx].replace("\t2048\t32\t1\t", "\t1024\t32\t1\t", 1)
    try:
        parse_recording_texts("\n".join(qks_mut_lines) + "\n", sum_text, sizes, "<pre-parse-qsa-kvstats-splits-mutant>")
    except ValueError as exc:
        if "kvstats_part shape/splits mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: qsa kvstats_part splits mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse qsa kvstats_part splits mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse qsa kvstats_part splits mutant was NOT caught!")

    # Negative test 2c-qsa-prefill-kvpair (pre-parse): mutate L257 kvprep_256 exact c1 kv_len 17724 -> 17720 (with matching gx)
    # so the prefill kv_len cross-check catches the mismatch!
    qpk_mut_lines = list(det_lines)
    qpk_idx = next(i for i, ln in enumerate(qpk_mut_lines) if i >= 2 and "tnx_qsa_kvprep_256_bfloat16_t_1_0_" in ln and "c1:16=[1,2,17724,256]" in ln)
    qpk_mut_lines[qpk_idx] = (
        qpk_mut_lines[qpk_idx]
        .replace("c1:16=[1,2,17724,256]", "c1:16=[1,2,17720,256]", 1)
        .replace("\t1134336\t1\t1\t", "\t1134080\t1\t1\t", 1)
    )
    try:
        parse_recording_texts("\n".join(qpk_mut_lines) + "\n", sum_text, sizes, "<pre-parse-qsa-prefill-kvpair-mutant>")
    except ValueError as exc:
        if "paired kvprep_256 exact c1 kv_len" not in exc.args[0]:
            raise RuntimeError(f"FAIL: qsa prefill kv_len pair mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse qsa prefill kv_len pair mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse qsa prefill kv_len pair mutant was NOT caught!")

    # Negative test 1j (non-circular): mutate GDN EPI_MODE 5/3 and WY_V6 / WY_DV8_SMEM in v1 zig sources!
    mut_epi = epilogue_zig_src.replace('SIGN_LUT_HEADER ++ "#define EPI_MODE 5\\n"', 'SIGN_LUT_HEADER ++ "#define EPI_MODE 6\\n"', 1)
    assert mut_epi != epilogue_zig_src
    try:
        verify_gdn_rules_against_v1_texts(mut_epi, gdn_chunk_zig_src, rows, "<mutated-epilogue-zig>", "<gdn-chunk>")
    except ValueError as exc:
        print(f"[self-test] PASS gdn_rot_and_ab EPI_MODE mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: gdn_rot_and_ab EPI_MODE mutant was NOT caught!")

    mut_epi3 = epilogue_zig_src.replace('SIGN_LUT_HEADER ++ "#define EPI_MODE 3\\n"', 'SIGN_LUT_HEADER ++ "#define EPI_MODE 4\\n"', 1)
    assert mut_epi3 != epilogue_zig_src
    try:
        verify_gdn_rules_against_v1_texts(mut_epi3, gdn_chunk_zig_src, rows, "<mutated-epilogue3-zig>", "<gdn-chunk>")
    except ValueError as exc:
        print(f"[self-test] PASS gdn_norm_gate_quant EPI_MODE 3 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: gdn_norm_gate_quant EPI_MODE 3 mutant was NOT caught!")

    mut_chunk = gdn_chunk_zig_src.replace(
        'else if (use_dv8_smem)\n            MPP_HEADER ++ "#define WY_KERNEL 2\\n#define WY_FAST 1\\n#define WY_V6 1\\n#define WY_DV8_SMEM 1\\n"',
        'else if (use_dv8_smem)\n            MPP_HEADER ++ "#define WY_KERNEL 2\\n#define WY_FAST 1\\n#define WY_V6 1\\n#define WY_DV8_SMEM 0\\n"',
        1,
    )
    assert mut_chunk != gdn_chunk_zig_src
    try:
        verify_gdn_rules_against_v1_texts(epilogue_zig_src, mut_chunk, rows, "<epilogue>", "<mutated-gdn-chunk-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS gdn_wy_state_out WY_DV8_SMEM mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: gdn_wy_state_out WY_DV8_SMEM mutant was NOT caught!")

    mut_prep_chunk = gdn_chunk_zig_src.replace(
        'else if (nax and v6)\n        MPP_HEADER ++ "#define WY_KERNEL 1\\n#define PREWORK 1\\n#define WY_PREP_NAX 1\\n#define WY_FAST 1\\n#define WY_V6 1\\n"',
        'else if (nax and v6)\n        MPP_HEADER ++ "#define WY_KERNEL 1\\n#define PREWORK 1\\n#define WY_PREP_NAX 1\\n#define WY_FAST 1\\n#define WY_V6 0\\n"',
        1,
    )
    assert mut_prep_chunk != gdn_chunk_zig_src
    try:
        verify_gdn_rules_against_v1_texts(epilogue_zig_src, mut_prep_chunk, rows, "<epilogue>", "<mutated-gdn-prep-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS gdn_wy_prep WY_V6 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: gdn_wy_prep WY_V6 mutant was NOT caught!")

    # Negative test 2c-gdn (pre-parse): edit M on tnx_gdn_norm_gate_quant_prefill and S on wy_prep_v6!
    ngq_mut_lines = list(det_lines)
    ngq_idx = next(i for i, ln in enumerate(ngq_mut_lines) if i >= 2 and "tnx_gdn_norm_gate_quant_prefill" in ln and "c1:16=[1,1279,32,128]" in ln)
    ngq_mut_lines[ngq_idx] = ngq_mut_lines[ngq_idx].replace("c1:16=[1,1279,32,128]", "c1:16=[1,64,32,128]", 1).replace("\t4096\t40\t1\t", "\t4096\t2\t1\t", 1)
    try:
        parse_recording_texts("\n".join(ngq_mut_lines) + "\n", sum_text, sizes, "<pre-parse-gdn-ngq-m-mutant>")
    except ValueError as exc:
        if "recorded b0=" not in exc.args[0]:
            raise RuntimeError(f"FAIL: gdn_ngq M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse gdn_ngq M mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse gdn_ngq M mutant was NOT caught!")

    wyp_mut_lines = list(det_lines)
    wyp_idx = next(i for i, ln in enumerate(wyp_mut_lines) if i >= 2 and "tnx_gdn_wy_prep_prework_fused_v6" in ln and "c1:12=[1,1279,12288]" in ln)
    wyp_mut_lines[wyp_idx] = wyp_mut_lines[wyp_idx].replace("c1:12=[1,1279,12288]", "c1:12=[1,64,12288]", 1).replace("\t4096\t20\t1\t", "\t4096\t1\t1\t", 1)
    try:
        parse_recording_texts("\n".join(wyp_mut_lines) + "\n", sum_text, sizes, "<pre-parse-gdn-wy-prep-s-mutant>")
    except ValueError as exc:
        if "recorded b0=" not in exc.args[0]:
            raise RuntimeError(f"FAIL: gdn_wy_prep S mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse gdn_wy_prep S mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse gdn_wy_prep S mutant was NOT caught!")

    # Negative test 2c-gdn-replay: assert T=5 (2070 calls) and T=9 (330 calls) are distinct from T=6/T=12,
    # and verify (b1, b6) bucket disagreement mutant fails closed.
    replay_row = next(r for r in rows if r.family == "gdn_decode_replay")
    replay_by_range = {(s.k_dim, s.n_dim): s.count for s in replay_row.shapes}
    assert replay_by_range.get((5, 5)) == 2070, f"expected exact T=5 (2070 calls), got {replay_by_range}"
    assert replay_by_range.get((6, 6)) == 1020, f"expected exact T=6 (1020 calls), got {replay_by_range}"
    assert replay_by_range.get((9, 9)) == 330, f"expected exact T=9 (330 calls), got {replay_by_range}"
    assert replay_by_range.get((10, 12)) == 2190, f"expected T in [10,12] (2190 calls), got {replay_by_range}"
    rep_mut_lines = list(det_lines)
    rep_idx = next(i for i, ln in enumerate(rep_mut_lines) if i >= 2 and "msv_gdn_decode_replay" in ln and "b1=49152" in ln and "b6=131072" in ln)
    rep_mut_lines[rep_idx] = rep_mut_lines[rep_idx].replace("b6=131072", "b6=65536", 1)
    try:
        parse_recording_texts("\n".join(rep_mut_lines) + "\n", sum_text, sizes, "<pre-parse-gdn-replay-b6-mutant>")
    except ValueError as exc:
        if "disagree on T" not in exc.args[0]:
            raise RuntimeError(f"FAIL: gdn_decode_replay b6 mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse gdn_decode_replay (b1,b6) mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse gdn_decode_replay (b1,b6) mutant was NOT caught!")

    rot_mut_lines = list(det_lines)
    rot_idx = next(i for i, ln in enumerate(rot_mut_lines) if i >= 2 and "tnx_gdn_rot_and_ab" in ln and "\t1280\t8\t1\t" in ln)
    rot_mut_lines[rot_idx] = rot_mut_lines[rot_idx].replace("\t1280\t8\t1\t", "\t1280\t4\t1\t", 1)
    try:
        parse_recording_texts("\n".join(rot_mut_lines) + "\n", sum_text, sizes, "<pre-parse-gdn-rot-m-mutant>")
    except ValueError as exc:
        if "recorded b0=" not in exc.args[0]:
            raise RuntimeError(f"FAIL: gdn_rot_and_ab M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse gdn_rot_and_ab M mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse gdn_rot_and_ab M mutant was NOT caught!")

    # Negative test 2c-router-sort: verify hint4l hybrid v1 define mutant + router_softmax_gate b1 mutant + hybrid pairs mutant!
    mut_hyb_zig = hint4l_moe_zig_src.replace("#define EMIT_HOT 1\\n", "#define EMIT_HOT 0\\n", 1)
    assert mut_hyb_zig != hint4l_moe_zig_src
    try:
        verify_group_small_m_hybrid_rules_against_v1_text(mut_hyb_zig, rows, "<mutated-hint4l-moe-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS group_small_m_hybrid EMIT_HOT mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: group_small_m_hybrid EMIT_HOT mutant was NOT caught!")

    rsg_mut_lines = list(det_lines)
    rsg_idx = next(i for i, ln in enumerate(rsg_mut_lines) if i >= 2 and "mlxserve_moe_router_softmax_gate" in ln and "\t256\t12\t1\t" in ln)
    rsg_mut_lines[rsg_idx] = rsg_mut_lines[rsg_idx].replace("\t256\t12\t1\t", "\t256\t4\t1\t", 1)
    try:
        parse_recording_texts("\n".join(rsg_mut_lines) + "\n", sum_text, sizes, "<pre-parse-router-gate-m-mutant>")
    except ValueError as exc:
        if "router_softmax" not in exc.args[0]:
            raise RuntimeError(f"FAIL: router_softmax_gate M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse router_softmax_gate M mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse router_softmax_gate M mutant was NOT caught!")

    hyb_mut_lines = list(det_lines)
    hyb_idx = next(i for i, ln in enumerate(hyb_mut_lines) if i >= 2 and "hint4l_moe_group_small_m_hybrid" in ln and "c1:4=[256]" in ln)
    hyb_mut_lines[hyb_idx] = hyb_mut_lines[hyb_idx].replace("c1:4=[256]", "c1:4=[2048]", 1)
    try:
        parse_recording_texts("\n".join(hyb_mut_lines) + "\n", sum_text, sizes, "<pre-parse-hybrid-pairs-mutant>")
    except ValueError as exc:
        if "group_small_m_hybrid buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: group_small_m_hybrid pairs mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse group_small_m_hybrid pairs mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse group_small_m_hybrid pairs mutant was NOT caught!")

    # Negative test 2c-map: verify map_v2_graph rejects unsupported router_softmax & hybrid specs.
    neg_rs_cases = [
        ("NORM=0", RouterSoftmaxSpec(gate_k=0, tout="bfloat16", ne=256, nk=8, tg=256, norm=False, has_gate=False)),
        ("TG=128", RouterSoftmaxSpec(gate_k=0, tout="bfloat16", ne=256, nk=8, tg=128, norm=True, has_gate=False)),
        ("NK=6", RouterSoftmaxSpec(gate_k=0, tout="bfloat16", ne=256, nk=6, tg=256, norm=True, has_gate=False)),
        ("GK=1024", RouterSoftmaxSpec(gate_k=1024, tout="bfloat16", ne=256, nk=8, tg=256, norm=True, has_gate=True)),
        ("TOUT=float16", RouterSoftmaxSpec(gate_k=0, tout="float16", ne=256, nk=8, tg=256, norm=True, has_gate=False)),
    ]
    for label, bad_rs in neg_rs_cases:
        base_nm = ROUTER_SOFTMAX_GATE_BASE if bad_rs.has_gate else ROUTER_SOFTMAX_BASE
        got = map_v2_graph(base_nm, None, router_softmax=bad_rs, sizes=sizes)
        if got is not None:
            raise RuntimeError(f"FAIL: map_v2_graph accepted unsupported router_softmax ({label}): {got}")
    bad_hyb = GroupSmallMHybridSpec(e_cnt=256, t_hot=8, v1_source="src/hint4l/moe.metal", v1_defines="")
    if map_v2_graph(GROUP_SMALL_M_HYBRID_BASE, None, group_small_m_hybrid=bad_hyb, sizes=sizes) is not None:
        raise RuntimeError("FAIL: map_v2_graph accepted unsupported hybrid T_HOT=8")
    print("[self-test] PASS map_v2_graph negative specs rejected (NORM=0, TG=128, NK=6, GK=1024, TOUT=float16, T_HOT=8)")

    # Negative test 1k (non-circular): mutate FUSED_MOE_MODE 35 -> 36, MODE 9 -> 10, and PAR_SINGLE_PASS 1 -> 0!
    mut_ri8 = fused_zig_src.replace('"#define FUSED_MOE_MODE 35\\n" ++ MPP_HEADER', '"#define FUSED_MOE_MODE 36\\n" ++ MPP_HEADER', 1)
    assert mut_ri8 != fused_zig_src
    try:
        verify_prefill_router_sort_rules_against_v1_texts(mut_ri8, hint4l_zig_src, rows, "<mutated-ri8-zig>", "<hint4l>")
    except ValueError as exc:
        print(f"[self-test] PASS prefill_router_i8 MODE 35 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: prefill_router_i8 MODE 35 mutant was NOT caught!")

    mut_b256 = fused_zig_src.replace('else\n        "#define FUSED_MOE_MODE 9\\n";', 'else\n        "#define FUSED_MOE_MODE 10\\n";', 1)
    assert mut_b256 != fused_zig_src
    try:
        verify_prefill_router_sort_rules_against_v1_texts(mut_b256, hint4l_zig_src, rows, "<mutated-b256-zig>", "<hint4l>")
    except ValueError as exc:
        print(f"[self-test] PASS route_b256 MODE 9 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: route_b256 MODE 9 mutant was NOT caught!")

    mut_par = hint4l_zig_src.replace("#define PAR_SINGLE_PASS 1\\n", "#define PAR_SINGLE_PASS 0\\n", 1)
    assert mut_par != hint4l_zig_src
    try:
        verify_prefill_router_sort_rules_against_v1_texts(fused_zig_src, mut_par, rows, "<fused>", "<mutated-par-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS route_par PAR_SINGLE_PASS mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: route_par PAR_SINGLE_PASS mutant was NOT caught!")

    # Negative test 1l (non-circular): mutate HC_MODE 18 -> 19 and FROM_H 1 -> 0 in src/qwen4/hc.zig!
    mut_hc_l1 = hc_zig_src.replace('"#define HC_MODE 18\\n#define HC_WITH_WRITE 1\\n"', '"#define HC_MODE 19\\n#define HC_WITH_WRITE 1\\n"', 1)
    assert mut_hc_l1 != hc_zig_src
    try:
        verify_hc_rules_against_v1_text(mut_hc_l1, rows, "<mutated-hc-l1-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS hc_l1_fast HC_MODE mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: hc_l1_fast HC_MODE mutant was NOT caught!")

    mut_hc_um = hc_zig_src.replace('MPP_HEADER ++ "\\n#define HC_MODE 6\\n#define FROM_H 1\\n"', 'MPP_HEADER ++ "\\n#define HC_MODE 6\\n#define FROM_H 0\\n"', 1)
    assert mut_hc_um != hc_zig_src
    try:
        verify_hc_rules_against_v1_text(mut_hc_um, rows, "<mutated-hc-upmix-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS hc_up_mix FROM_H mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: hc_up_mix FROM_H mutant was NOT caught!")

    # Negative test 1m (non-circular): mutate PLE_MODE 5 HAS_WRITE 1 -> 0 in src/qwen4/ple.zig!
    mut_ple = ple_zig_src.replace('"#define PLE_MODE 5\\n#define HAS_WRITE 1\\n#define HAS_PREV 0\\n"', '"#define PLE_MODE 5\\n#define HAS_WRITE 0\\n#define HAS_PREV 0\\n"', 1)
    assert mut_ple != ple_zig_src
    try:
        verify_ple_rules_against_v1_text(mut_ple, rows, "<mutated-ple-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS ple_layer2 HAS_WRITE mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: ple_layer2 HAS_WRITE mutant was NOT caught!")

    # Negative test 2c-prefill-router-sort (pre-parse): mutate M on L132, b1 on L160 scan, and P on L314!
    pr_mut_lines = list(det_lines)
    pr_idx = next(i for i, ln in enumerate(pr_mut_lines) if i >= 2 and "tnx_moe_router_topk_gate_prefill_i8" in ln and "c1:8=[1279,2048]" in ln)
    pr_mut_lines[pr_idx] = pr_mut_lines[pr_idx].replace("c1:8=[1279,2048]", "c1:8=[64,2048]", 1).replace("\t10240\t1\t1\t", "\t512\t1\t1\t", 1)
    try:
        parse_recording_texts("\n".join(pr_mut_lines) + "\n", sum_text, sizes, "<pre-parse-prefill-ri8-m-mutant>")
    except ValueError as exc:
        if "recorded b0=" not in exc.args[0]:
            raise RuntimeError(f"FAIL: prefill_router_i8 M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse prefill_router_i8 M mutant caught by b0 check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse prefill_router_i8 M mutant was NOT caught!")

    sc_mut_lines = list(det_lines)
    sc_idx = next(i for i, ln in enumerate(sc_mut_lines) if i >= 2 and "hint8_moe_route_scan_b256" in ln and "b1=8192" in ln)
    sc_mut_lines[sc_idx] = sc_mut_lines[sc_idx].replace("b1=8192", "b1=4096", 1)
    try:
        parse_recording_texts("\n".join(sc_mut_lines) + "\n", sum_text, sizes, "<pre-parse-route-scan-b1-mutant>")
    except ValueError as exc:
        if "paired hint8_moe_route_hist_b256" not in exc.args[0]:
            raise RuntimeError(f"FAIL: route_scan_b256 b1 mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse route_scan_b256 b1 mutant caught by hist pair check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse route_scan_b256 b1 mutant was NOT caught!")

    rp_mut_lines = list(det_lines)
    rp_idx = next(i for i, ln in enumerate(rp_mut_lines) if i >= 2 and "hint4l_moe_route_par_pass2_inv" in ln and "c1:4=[2048]" in ln)
    rp_mut_lines[rp_idx] = rp_mut_lines[rp_idx].replace("c1:4=[2048]", "c1:4=[4096]", 1).replace("\t2048\t1\t1\t", "\t4096\t1\t1\t", 1)
    try:
        parse_recording_texts("\n".join(rp_mut_lines) + "\n", sum_text, sizes, "<pre-parse-route-par-p-mutant>")
    except ValueError as exc:
        if "route_par_pass2_inv buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: route_par_pass2_inv P mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse route_par_pass2_inv P mutant caught by buffer check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse route_par_pass2_inv P mutant was NOT caught!")

    # Negative test 2c-hc (pre-parse): mutate M in raw detail TSV on hc_l1_fast and hc_prefill_down!
    hcl1_mut = list(det_lines)
    hcl1_idx = next(i for i, ln in enumerate(hcl1_mut) if i >= 2 and "tnx_hc_l1_fast_write" in ln and "c1:12=[1,4,8192]" in ln)
    hcl1_mut[hcl1_idx] = hcl1_mut[hcl1_idx].replace("c1:12=[1,4,8192]", "c1:12=[1,2,8192]", 1).replace("\t1024\t132\t1\t", "\t512\t132\t1\t", 1)
    try:
        parse_recording_texts("\n".join(hcl1_mut) + "\n", sum_text, sizes, "<pre-parse-hc-l1-m-mutant>")
    except ValueError as exc:
        if "hc_l1_fast buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: hc_l1_fast M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse hc_l1_fast M mutant caught by buffer check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse hc_l1_fast M mutant was NOT caught!")

    hcpd_mut = list(det_lines)
    hcpd_idx = next(i for i, ln in enumerate(hcpd_mut) if i >= 2 and "tnx_hc15_norm_write_down_silu_quant_rf_prefill_split_inj_f16" in ln and "c1:8=[1279,8192]" in ln)
    hcpd_mut[hcpd_idx] = hcpd_mut[hcpd_idx].replace("c1:8=[1279,8192]", "c1:8=[64,8192]", 1).replace("\t40960\t1\t1\t", "\t2048\t1\t1\t", 1)
    try:
        parse_recording_texts("\n".join(hcpd_mut) + "\n", sum_text, sizes, "<pre-parse-hc-pd-m-mutant>")
    except ValueError as exc:
        if "hc_prefill_down buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: hc_prefill_down M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse hc_prefill_down M mutant caught by buffer check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse hc_prefill_down M mutant was NOT caught!")

    # Negative test 1l (non-circular): mutate QUANT_FAST 1 -> 9 in src/root.zig and RQ_FAST 2 -> 9 in hint8_moe_fused.zig!
    mut_root_qf = root_zig_src.replace('1 => "#define QUANT_FAST 1\\n" ++ w8a8.HEADER,', '1 => "#define QUANT_FAST 9\\n" ++ w8a8.HEADER,', 1)
    assert mut_root_qf != root_zig_src
    try:
        verify_quant_rot_rules_against_v1_texts(zig_src, mut_root_qf, fused_zig_src, rows, "<gemv>", "<mut-root>", "<fused>")
    except ValueError as exc:
        print(f"[self-test] PASS quant_rot QUANT_FAST mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: quant_rot QUANT_FAST mutant was NOT caught!")

    mut_moe_rq = fused_zig_src.replace('SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\\n#define RQ_FAST 2\\n"', 'SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\\n#define RQ_FAST 9\\n"')
    assert mut_moe_rq != fused_zig_src
    try:
        verify_quant_rot_rules_against_v1_texts(zig_src, root_zig_src, mut_moe_rq, rows, "<gemv>", "<root>", "<mut-fused>")
    except ValueError as exc:
        print(f"[self-test] PASS quant_rot RQ_FAST mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: quant_rot RQ_FAST mutant was NOT caught!")

    # Negative test 2c-qr (pre-parse): mutate M in raw detail TSV on quant_b256_fast (L128) while keeping grid valid -> caught by output buffer bucket check!
    qr_mut = list(det_lines)
    qr_idx = next(i for i, ln in enumerate(qr_mut) if i >= 2 and "turbonax_quant_fast_bf16" in ln and "c1:8=[1279,2048]" in ln)
    qr_mut[qr_idx] = qr_mut[qr_idx].replace("c1:8=[1279,2048]", "c1:8=[64,2048]", 1).replace("\t40960\t1\t1\t", "\t2048\t1\t1\t", 1)
    try:
        parse_recording_texts("\n".join(qr_mut) + "\n", sum_text, sizes, "<pre-parse-quant-rot-m-mutant>")
    except ValueError as exc:
        if "quant_b256_fast buf mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: quant_b256_fast M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse quant_b256_fast M mutant caught by buf bucket check: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse quant_b256_fast M mutant was NOT caught!")

    # Negative test 1m (non-circular): mutate DET5 build_table MODE 46 and finalize DET_I32_MODE 5 in hint8_moe_fused.zig!
    mut_det5_bt = fused_zig_src.replace(
        '"#define FUSED_MOE_MODE 46\\n#include <metal_atomic>\\n"',
        '"#define FUSED_MOE_MODE 47\\n#include <metal_atomic>\\n"',
        1,
    )
    assert mut_det5_bt != fused_zig_src
    try:
        verify_moe_det5_rules_against_v1_text(mut_det5_bt, rows, "<mutated-det5-bt-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS det5_build_table MODE 46 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: det5_build_table MODE 46 mutant was NOT caught!")

    mut_det5_fin = fused_zig_src.replace(
        '"#define FUSED_MOE_MODE 45\\n#define DET_I32_MODE 5\\n#define WITH_SHARED 1\\n"',
        '"#define FUSED_MOE_MODE 45\\n#define DET_I32_MODE 4\\n#define WITH_SHARED 1\\n"',
        1,
    )
    assert mut_det5_fin != fused_zig_src
    try:
        verify_moe_det5_rules_against_v1_text(mut_det5_fin, rows, "<mutated-det5-fin-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS det5_fin DET_I32_MODE 5 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: det5_fin DET_I32_MODE 5 mutant was NOT caught!")

    # Negative test 1n (non-circular): mutate HINT4L decode S1 & S2 defines in src/hint4l/moe.zig and decode_1disp in epilogue.zig!
    mut_h4_s1 = hint4l_zig_src.replace(
        '"#define HINT4_MOE_MODE 15\\n#define HINT4_N_LUT 16\\n#define WITH_SHARED_S1 1\\n#define FAST_ROWS_SG 2\\n"',
        '"#define HINT4_MOE_MODE 16\\n#define HINT4_N_LUT 16\\n#define WITH_SHARED_S1 1\\n#define FAST_ROWS_SG 2\\n"',
        1,
    )
    assert mut_h4_s1 != hint4l_zig_src
    try:
        verify_hint4l_decode_rules_against_v1_text(mut_h4_s1, rows, "<mutated-h4-s1-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS hint4l_decode S1 MODE 15 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: hint4l_decode S1 MODE 15 mutant was NOT caught!")

    mut_h4_s2 = hint4l_zig_src.replace(
        '"#define HINT4_MOE_MODE 3\\n#define HINT4_N_LUT 16\\n#define WITH_SHARED 2\\n" ++ LUT_HEADER',
        '"#define HINT4_MOE_MODE 3\\n#define HINT4_N_LUT 16\\n#define WITH_SHARED 1\\n" ++ LUT_HEADER',
        1,
    )
    assert mut_h4_s2 != hint4l_zig_src
    try:
        verify_hint4l_decode_rules_against_v1_text(mut_h4_s2, rows, "<mutated-h4-s2-zig>")
    except ValueError as exc:
        print(f"[self-test] PASS hint4l_decode S2 WITH_SHARED 2 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: hint4l_decode S2 WITH_SHARED 2 mutant was NOT caught!")

    epi_src = v1_epilogue_zig_path.read_text(encoding="utf-8")
    gdn_chk_src = v1_gdn_chunk_zig_path.read_text(encoding="utf-8")
    mut_d1d = epi_src.replace(
        'SIGN_LUT_HEADER ++ "#define EPI_MODE 11\\n#define FUSE_AB 0\\n#define STATE_OUT 1\\n"',
        'SIGN_LUT_HEADER ++ "#define EPI_MODE 11\\n#define FUSE_AB 0\\n#define STATE_OUT 2\\n"',
        1,
    )
    assert mut_d1d != epi_src
    try:
        verify_gdn_rules_against_v1_texts(mut_d1d, gdn_chk_src, rows, "<mutated-epi-d1d>", "<gdn-chunk>")
    except ValueError as exc:
        print(f"[self-test] PASS gdn_decode_1disp STATE_OUT 1 mutant caught vs v1 zig: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: gdn_decode_1disp STATE_OUT 1 mutant was NOT caught!")

    # Negative test 2c-det5 (pre-parse): mutate b3 on L154 build_table and M on L158 fin_det5_shared!
    bt_mut = list(det_lines)
    bt_idx = next(i for i, ln in enumerate(bt_mut) if i >= 2 and "qs_ck_hint8_moe_det5_build_table_" in ln and "b3=2097152" in ln)
    bt_mut[bt_idx] = bt_mut[bt_idx].replace("b3=2097152", "b3=1048576", 1)
    try:
        parse_recording_texts("\n".join(bt_mut) + "\n", sum_text, sizes, "<pre-parse-det5-bt-b3-mutant>")
    except ValueError as exc:
        if "det5_build_table buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: det5_build_table b3 mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse det5_build_table b3 mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse det5_build_table b3 mutant was NOT caught!")

    df_mut = list(det_lines)
    df_idx = next(i for i, ln in enumerate(df_mut) if i >= 2 and "qs_ck_hint8_moe_det_i32_fin_det5_shared_" in ln and "c1:8=[1279,2048]" in ln)
    df_mut[df_idx] = df_mut[df_idx].replace("c1:8=[1279,2048]", "c1:8=[64,2048]", 1).replace("\t256\t1279\t1\t", "\t256\t64\t1\t", 1)
    try:
        parse_recording_texts("\n".join(df_mut) + "\n", sum_text, sizes, "<pre-parse-det5-fin-m-mutant>")
    except ValueError as exc:
        if "det5_fin buffer mismatch" not in exc.args[0]:
            raise RuntimeError(f"FAIL: det5_fin M mutant failed for wrong reason: {exc.args[0]}")
        print(f"[self-test] PASS pre-parse det5_fin M mutant caught: {exc.args[0]}")
    else:
        raise RuntimeError("FAIL: pre-parse det5_fin M mutant was NOT caught!")

    bad_det5_bt = Det5BuildTableSpec(ht_size=262144, max_ovf=262144, bloom_words=4096, v1_source="src/w8a8/hint8_moe_fused.metal", v1_defines="")
    bad_det5_fin_f16 = Det5FinSpec(k_out=2048, vec_w=8, out_t="float16", sh_t="none", with_shared=False, v1_source="src/w8a8/hint8_moe_fused.metal", v1_defines="")
    bad_det5_fin_v4 = Det5FinSpec(k_out=2048, vec_w=4, out_t="float32", sh_t="none", with_shared=False, v1_source="src/w8a8/hint8_moe_fused.metal", v1_defines="")
    if map_v2_graph(DET5_BUILD_TABLE_BASE, None, det5_build_table=bad_det5_bt, sizes=sizes) is not None:
        raise RuntimeError("FAIL: map_v2_graph accepted unsupported det5_build_table HT_SIZE=262144")
    if map_v2_graph("hint8_moe_det_i32_fin_det5", None, det5_fin=bad_det5_fin_f16, sizes=sizes) is not None:
        raise RuntimeError("FAIL: map_v2_graph accepted unsupported det5_fin OUT_T=float16")
    if map_v2_graph("hint8_moe_det_i32_fin_det5", None, det5_fin=bad_det5_fin_v4, sizes=sizes) is not None:
        raise RuntimeError("FAIL: map_v2_graph accepted unsupported det5_fin VEC_W=4")
    print("[self-test] PASS map_v2_graph negative det5 specs rejected (HT_SIZE=262144, OUT_T=float16, VEC_W=4)")

    # Negative test 2d: verify rendered table diff catches drift.
    mut_rendered = rendered.replace(".k_dim = 4096", ".k_dim = 2048", 1)
    assert mut_rendered != rendered
    try:
        check_generated_text(rendered, mut_rendered)
    except ValueError as exc:
        print(f"[self-test] PASS rendered table drift check caught: {exc.args[0].splitlines()[0]}")
    else:
        raise RuntimeError("FAIL: rendered table drift check was NOT caught!")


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
        default=pathlib.Path("tests/ref/v1/w8a8/hint8_gemv.zig"),
        help="Verbatim v1 host dispatch source for define rule cross-check",
    )
    ap.add_argument(
        "--v1-metal",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/w8a8/hint8_gemv.metal"),
        help="Verbatim v1 Metal shader source for #ifndef default cross-check",
    )
    ap.add_argument(
        "--v1-fused-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/w8a8/hint8_moe_fused.zig"),
        help="Verbatim v1 MoE fused host dispatch source for swiglu_rot and sum_topk define cross-check",
    )
    ap.add_argument(
        "--v1-qsa-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/attention/qsa.zig"),
        help="Verbatim v1 QSA host dispatch source for QSA_KERNEL and QSA_HEADER_* cross-check",
    )
    ap.add_argument(
        "--v1-hint4l-moe-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/hint4l/moe.zig"),
        help="Verbatim v1 HINT4L MoE host dispatch source for hybrid and route_par define cross-check",
    )
    ap.add_argument(
        "--v1-epilogue-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/qwen4/epilogue.zig"),
        help="Verbatim v1 GDN epilogue host dispatch source for rot_and_ab and ngq define cross-check",
    )
    ap.add_argument(
        "--v1-gdn-chunk-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/qwen4/gdn_chunk.zig"),
        help="Verbatim v1 GDN chunk host dispatch source for wy_prep and wy_state_out define cross-check",
    )
    ap.add_argument(
        "--v1-hc-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/qwen4/hc.zig"),
        help="Verbatim v1 HC host dispatch source for HC_MODE 5/6/15/17/18 define cross-check",
    )
    ap.add_argument(
        "--v1-ple-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/qwen4/ple.zig"),
        help="Verbatim v1 PLE host dispatch source for PLE_MODE 1/2/5 define cross-check",
    )
    ap.add_argument(
        "--v1-root-zig",
        type=pathlib.Path,
        default=pathlib.Path("tests/ref/v1/root.zig"),
        help="Verbatim v1 root host dispatch source for turbonax_quant_* define cross-check",
    )
    ap.add_argument(
        "--graphs-zig",
        type=pathlib.Path,
        default=pathlib.Path("groups/nax_int8/src/graphs.zig"),
        help="Single-owner v2 graphs.zig defining MAX_COMPILED_BM, SUPPORTED_INTER, and SUPPORTED_K_OUT",
    )
    ap.add_argument(
        "--qsa-graphs-zig",
        type=pathlib.Path,
        default=pathlib.Path("groups/qsa/src/graphs.zig"),
        help="Single-owner v2 QSA graphs.zig defining QSA_IDX_HEADS..QSA_PREFILL_CAP_R",
    )
    ap.add_argument(
        "--gdn-graphs-zig",
        type=pathlib.Path,
        default=pathlib.Path("groups/gdn/src/graphs.zig"),
        help="Single-owner v2 GDN graphs.zig defining SUPPORTED_* constants",
    )
    ap.add_argument(
        "--hc-graphs-zig",
        type=pathlib.Path,
        default=pathlib.Path("groups/hc/src/graphs.zig"),
        help="Single-owner v2 HC graphs.zig defining SUPPORTED_* constants",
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

    sizes = read_v2_supported_sizes(args.graphs_zig, args.qsa_graphs_zig, args.gdn_graphs_zig, args.hc_graphs_zig)
    runs_hdr, expected_unique, rows = parse_recording(args.detail, args.tsv, sizes)
    verify_define_rules_against_v1_zig(
        args.v1_zig,
        args.v1_metal,
        args.v1_fused_zig,
        args.v1_qsa_zig,
        args.v1_hint4l_moe_zig,
        args.v1_epilogue_zig,
        args.v1_gdn_chunk_zig,
        args.v1_hc_zig,
        args.v1_ple_zig,
        args.v1_root_zig,
        rows,
    )
    rendered = render_zig(runs_hdr, expected_unique, sizes, rows)

    if args.self_test:
        run_negative_self_tests(
            args.detail,
            args.tsv,
            args.v1_zig,
            args.v1_metal,
            args.v1_fused_zig,
            args.v1_qsa_zig,
            args.v1_hint4l_moe_zig,
            args.v1_epilogue_zig,
            args.v1_gdn_chunk_zig,
            args.v1_hc_zig,
            args.v1_ple_zig,
            args.v1_root_zig,
            sizes,
            rows,
            rendered,
        )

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
