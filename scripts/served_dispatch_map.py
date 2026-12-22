#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the authoritative served-status and total-time ranking table for TurboNAX v2 graphs
from a recorded served Qwen4 dispatch log (`PIPELINE\tP01_CNT\tSHORT_CNT\tBASE_NAME\tTEMPLATES\tTOP_SHAPES`).

Zero hand-written hot/cold labels: every v2 graph in the catalog is classified purely by whether
its exact v1 pipeline counterpart appeared in the recorded served run.
"""
import argparse
import collections
import glob
import os
import re
import sys

# Exact declarative mapping: v2_graph_id -> list of (v1_base_name, required_template_substrings)
# Builtin Quicksilver kernels (`qs_*`) are NOT TurboNAX v1 kernels and are excluded here.
V2_TO_V1_SERVED = {
    # nax_int8
    "nax_int8_gemv_i8_b256f_m1_bf16": [
        ("tnx_hint8_gemv_blk_fast3", ()),
        ("tnx_hint8_gemv_blk_fast1", ()),
        ("tnx_hint8_gemv_blk_nsg4", ("BM=1,",)),
    ],
    "nax_int8_gemv_i8_b256f_m4_bf16": [
        ("tnx_hint8_gemv_blk_nsg4", ("BM=4,",)),
    ],
    "nax_int8_gemm_i8_b256f_bf16": [
        ("turbonax_gemm_fold_m2_128x64_sg8_s3_k1_b256", ()),
        ("turbonax_gemm_fold_m2_64x128_sg8_s3_2d_k1_b256", ()),
        ("turbonax_gemm_fold_m2_64x128_sg8_s4_2d_k1_b256", ()),
        ("turbonax_gemm_fold_m2_64x128_sg8_s0_k1_b256", ()),
    ],
    "nax_int8_narrow_m16_bn64_bf16": [
        ("tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4", ()),
    ],
    "nax_int8_moe_router_decode_bf16": [
        ("mlxserve_moe_router_softmax_gate", ("TOUT=bfloat16",)),
    ],
    "nax_int8_moe_router_prefill_i8_bf16": [
        ("tnx_moe_router_topk_gate_prefill_i8", ("TOUT=bfloat16",)),
    ],
    "nax_int8_hint4l_g16_m8_unpack_i8": [
        ("hint4l_moe_unpack_i8_v4_3", ()),
    ],
    "nax_int8_moe_i8_b256f_bf16": [
        ("hint8_moe_coop_stage1_split_sw_direct_b256", ()),
        ("hint8_moe_coop_stage1_split_sw_direct_b256_splitw", ()),
        ("hint8_moe_coop_stage1_pre_b256", ()),
    ],
    "nax_int8_moe_i8_b256f_scatter_det5": [
        ("hint8_moe_coop_stage2_det_i32_det5_rc_b256", ()),
    ],
    "nax_int8_moe_det5_hash_build": [
        ("hint8_moe_det5_build_table", ()),
    ],
    "nax_int8_moe_det5_finalize_shared_bf16": [
        ("hint8_moe_det_i32_fin_det5_shared", ()),
    ],
    "nax_int8_moe_det5_finalize_bf16": [
        ("hint8_moe_det_i32_fin_det5", ()),
    ],
    # qwen4
    "qwen4_int8_h256_rot_bf16": [
        ("tnx_hint8_rot_bf16", ("OT=bfloat16",)),
    ],
    "qwen4_int8_h256_rot_f16": [
        ("tnx_hint8_rot_bf16", ("OT=float16",)),
    ],
    "qwen4_int8_attn_gate_mul_rot_bf16": [
        ("tnx_attn_gate_mul_rot", ("ROT_T=bfloat16",)),
    ],
    "qwen4_int8_strided_attn_gate_quant": [
        ("tnx_attn_gate_mul_quant_prefill", ()),
    ],
    "qwen4_int8_gdn_norm_gate_quant": [
        ("tnx_gdn_norm_gate_quant_prefill", ()),
    ],
    "qwen4_int8_h256_rot_quant": [
        ("turbonax_quant_fast_bf16", ()),
        ("turbonax_quant_bf16", ()),
        ("hint8_moe_rot_quant256_fast2", ()),
        ("tnx_quant_smallm_b256f_bf16", ()),
    ],
    "qwen4_hc_mix": [
        ("tnx_hc_up_mix_prefill_from_h", ()),
        ("tnx_hc_up_mix_prefill_from_h_db", ()),
    ],
    "qwen4_ple_conv": [
        ("tnx_ple_dilated_conv_add", ()),
        ("tnx_ple_dilated_conv_add_noprev", ()),
    ],
    "qwen4_gdn_chunk_inplace": [
        ("gated_delta_step", ()),
    ],
    # attn (QSA + int8 row quant)
    "int8_row_quant": [
        ("msv_int8_quant_rows_contig", ()),
    ],
    "qsa_score_int8": [
        ("tnx_qsa_score_i8", ()),
    ],
    "qsa_select_topk": [
        ("tnx_qsa_select_packed", ()),
    ],
    "qsa_score_decode_pooled_bf16": [
        ("tnx_qsa_score_decode_extra", ()),
        ("tnx_qsa_score_decode", ()),
    ],
    "qsa_tree_decode_batch_bf16": [
        ("tnx_qsa_tree_dec_solo_multiq", ()),
        ("tnx_qsa_tree_decode_parts", ()),
    ],
    "qsa_gather_decode_partial_bf16": [
        ("tnx_qsa_decode_parts", ()),
    ],
    "qsa_gather_decode_merge_bf16": [
        ("tnx_qsa_decode_merge", ()),
    ],
}

# Measured Apple10 per-call v1 times (us) from prior paired microbench logs, plus explicit
# scale factor notes for prefill-length shapes (17.7K vs M=512 benchmark shape).
# Tuple: (per_call_us_at_served_est, measured_note)
EST_CALL_US = {
    "nax_int8_moe_router_decode_bf16": (129.8, "measured M=4 E=256"),
    "nax_int8_gemv_i8_b256f_m4_bf16": (44.9, "measured M=4 4096x4096 (BM=4 only; all BMs=66049 calls)"),
    "nax_int8_gemm_i8_b256f_bf16": (1500.0, "123.7us @ M=512; ~17.7K prefill calls in p01"),
    "qwen4_int8_h256_rot_bf16": (11.4, "measured M=16 K=2048"),
    "qsa_select_topk": (64.0, "measured L=128 B=256 (needs packed K2_FAST=1 pair)"),
    "qsa_tree_decode_batch_bf16": (70.0, "est. solo multi-Q NS=40 W=3..8 (needs direct pair)"),
    "nax_int8_moe_i8_b256f_bf16": (2500.0, "~120us @ M=512; 40 prefill calls at M=17.7K"),
    "nax_int8_moe_i8_b256f_scatter_det5": (2500.0, "~130us @ M=512; 40 prefill calls at M=17.7K"),
    "qsa_score_decode_pooled_bf16": (21.7, "measured B=8 W=4 NB=512"),
    "qwen4_int8_attn_gate_mul_rot_bf16": (13.6, "measured M=16 H=16"),
    "nax_int8_gemv_i8_b256f_m1_bf16": (25.0, "measured 15.7-32.2us (p01==short warmup)"),
    "qwen4_hc_mix": (200.0, "21.5us @ S=128; prefill calls at S=17.7K"),
    "nax_int8_moe_det5_finalize_shared_bf16": (300.0, "21.8us @ M=512; 40 calls at M=17.7K"),
    "qsa_score_int8": (1500.0, "est. NAX 16x32x128 @ 17.7K (10 layers, needs pair)"),
    "nax_int8_hint4l_g16_m8_unpack_i8": (200.0, "19.3us @ 256x2048; 262K/524K rows on load"),
    "nax_int8_moe_router_prefill_i8_bf16": (126.8, "measured M=512 E=256"),
    "qwen4_int8_h256_rot_quant": (40.0, "est. M=512..17.7K quant calls"),
    "qwen4_int8_h256_rot_f16": (11.4, "measured M=16 K=2048"),
    "int8_row_quant": (300.0, "15.6us @ 4x512x128; 20 calls @ 17.7K"),
    "qwen4_int8_gdn_norm_gate_quant": (60.0, "28.5us @ M=512"),
    "qwen4_ple_conv": (8.7, "measured S=128 C=2048"),
    "qwen4_int8_strided_attn_gate_quant": (60.0, "27.5us @ M=512"),
    "qwen4_gdn_chunk_inplace": (50.0, "est. short-prefill serial step"),
    "nax_int8_narrow_m16_bn64_bf16": (30.0, "est. narrow M<=16"),
    "nax_int8_moe_det5_hash_build": (9.3, "measured cnt=4096"),
    "qsa_gather_decode_partial_bf16": (60.0, "est. S=1 split-KV decode (needs pair)"),
    "qsa_gather_decode_merge_bf16": (15.0, "est. NS=65 merge (needs pair)"),
    "nax_int8_moe_det5_finalize_bf16": (19.5, "measured M=512 (p01==short warmup)"),
}


def discover_v2_graphs(repo_root):
    """Read exact graph IDs directly from `groups/*/src/graphs.zig` (zero cache dependency)."""
    ids = set()
    for p in sorted(glob.glob(os.path.join(repo_root, "groups", "*", "src", "graphs.zig"))):
        txt = open(p, encoding="utf-8").read()
        for m in re.finditer(r'\.\{\s*\.graph\s*=\s*graph_([A-Za-z0-9_]+)', txt):
            ids.add(m.group(1))
    return sorted(ids)


def parse_dispatches(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(("SERVED_RUNS:", "UNIQUE_PIPELINES=", "PIPELINE\t")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            rows.append({
                "pipeline": parts[0],
                "p01": int(parts[1]),
                "short": int(parts[2]),
                "base": parts[3],
                "templates": parts[4],
                "shapes": parts[5],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dispatches", required=True, help="Path to recorded dispatch summary TSV")
    ap.add_argument("--repo", default=".", help="Path to turbonax repo root")
    ap.add_argument("--markdown", action="store_true", help="Emit Markdown tables")
    args = ap.parse_args()

    graphs = discover_v2_graphs(args.repo)
    drows = parse_dispatches(args.dispatches)

    served_rows = []
    unserved_graphs = []

    for gid in graphs:
        specs = V2_TO_V1_SERVED.get(gid)
        matched = []
        if specs:
            for base, subs in specs:
                for r in drows:
                    if r["base"] == base and all(s in r["templates"] for s in subs):
                        matched.append(r)
        if matched:
            p01_sum = sum(r["p01"] for r in matched)
            sh_sum = sum(r["short"] for r in matched)
            top = max(matched, key=lambda r: r["p01"] + r["short"])
            us, note = EST_CALL_US.get(gid, (0.0, "unestimated"))
            est_ms = (p01_sum * us) / 1000.0
            served_rows.append({
                "gid": gid,
                "v1_base": top["base"],
                "v1_templates": top["templates"],
                "v1_shape": top["shapes"].split(", ")[0],
                "variants": len(matched),
                "p01": p01_sum,
                "short": sh_sum,
                "delta": p01_sum - sh_sum,
                "est_us": us,
                "est_ms": est_ms,
                "note": note,
            })
        else:
            unserved_graphs.append(gid)

    served_rows.sort(key=lambda r: (-r["est_ms"], -r["p01"], r["gid"]))

    print(f"CATALOG_GRAPHS={len(graphs)} SERVED_MATCHED={len(served_rows)} NOT_DISPATCHED={len(unserved_graphs)}")
    print("\n=== TOP SERVED V2 GRAPHS RANKED BY ESTIMATED P01 TOTAL GPU TIME ===")
    print(f"{'Rank':>4} | {'v2_graph':<40} | {'v1_base':<44} | {'p01':>6} | {'short':>6} | {'delta':>7} | {'est_ms':>8} | {'top_templates'}")
    print("-" * 165)
    for i, r in enumerate(served_rows, 1):
        print(f"{i:4d} | {r['gid']:<40} | {r['v1_base']:<44} | {r['p01']:6d} | {r['short']:6d} | {r['delta']:+7d} | {r['est_ms']:8.1f} | {r['v1_templates'][:55]}")

    print(f"\n=== NOT DISPATCHED IN RECORDED RUN ({len(unserved_graphs)} of {len(graphs)}) ===")
    by_prefix = collections.defaultdict(list)
    for g in unserved_graphs:
        pref = g.split("_")[0]
        if g.startswith("nax_bf16"): pref = "nax_bf16"
        elif g.startswith("nax_int8"): pref = "nax_int8"
        elif g.startswith("nax_prefill") or g.startswith("nax_attn") or g.startswith("lane_attn") or g.startswith("qsa_"): pref = "attn"
        by_prefix[pref].append(g)
    for pref in sorted(by_prefix):
        print(f"  [{pref}] ({len(by_prefix[pref])}): " + ", ".join(by_prefix[pref]))


if __name__ == "__main__":
    main()
