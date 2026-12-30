// SPDX-License-Identifier: Apache-2.0
//! Served Full-Model (`40`-layer, `30` GDN + `10` Full-Attn/16K QSA) `M = 1` Judge for `layer_judge`:
//!   - Reads the served layer mix (`num_hidden_layers`, `full_attention_interval` / `layer_types`)
//!     from `ServedLayerPlan` (default: Qwen3.5-35B `40` layers, `GGGA x 10`; or `JUDGE_CONFIG_JSON`).
//!   - Allocates ONE dedicated `qs.Arena` and ONE dedicated 256-expert `MoeBank` per layer
//!     (`40` banks, `~20 GiB` on `HINT8-E4`, zero bank sharing across layers) plus ONE dedicated
//!     16K KV cache bank per Full-Attn layer (`10` banks).
//!   - Rotates across `32` distinct input states (`h_inits[slot]`, `br_inits[slot]`, `inj_inits[slot]`)
//!     and `32 x n_layers` distinct router-logit/expert sets (`alone_r_logits[slot][li]`) so EVERY
//!     timed command buffer hits different experts across all `40` banks — both in the full 40-layer
//!     chain and in the `alone` part.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const pc = @import("pack_config.zig");
const cs = @import("codesize.zig");

const base_hc = @import("base_hc");
const base_gdn = @import("base_gdn");
const base_qsa = @import("base_qsa");
const base_quant = @import("base_quant");
const base_nax = @import("base_nax_int8");

const cand_hc = @import("cand_hc");
const cand_gdn = @import("cand_gdn");
const cand_qsa = @import("cand_qsa");
const cand_quant = @import("cand_quant");
const cand_nax = @import("cand_nax_int8");

const PackId = pc.PackId;
const Role = pc.Role;
const RoleSet = pc.RoleSet;
const JudgeConfig = pc.JudgeConfig;
const ServedLayerPlan = pc.ServedLayerPlan;

const ArmKind = enum { base, copy, cand };

const HcSlot = struct {
    norm_w: qs.Tensor,
    down_w: qs.Tensor,
    down_ms: ?qs.Tensor,
    down_s: qs.Tensor,
    inj_w: qs.Tensor,
    up_w: qs.Tensor,
    up_ms: ?qs.Tensor,
    up_s: qs.Tensor,
};

const MoeBank = struct {
    s1_wq: qs.Tensor,
    s1_wms: qs.Tensor,
    s1_ws: qs.Tensor,
    s2_wq: qs.Tensor,
    s2_wms: qs.Tensor,
    s2_ws: qs.Tensor,
};

const GdnWeights = struct {
    w_ab: qs.Tensor,
    qkvz_w: qs.Tensor,
    qkvz_ms: ?qs.Tensor,
    qkvz_s: qs.Tensor,
    out_w: qs.Tensor,
    out_ms: ?qs.Tensor,
    out_s: qs.Tensor,
    conv_in: qs.Tensor,
    conv_out: qs.Tensor,
    state_in: qs.Tensor,
    state_out: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    norm_w: qs.Tensor,
};

const AttnWeights = struct {
    qkvi_w: qs.Tensor,
    qkvi_ms: ?qs.Tensor,
    qkvi_s: qs.Tensor,
    o_w: qs.Tensor,
    o_ms: ?qs.Tensor,
    o_s: qs.Tensor,
    q_norm: qs.Tensor,
    k_norm: qs.Tensor,
    idx_q_norm: qs.Tensor,
    k_pool: qs.Tensor,
    kv_k: qs.Tensor,
    kv_v: qs.Tensor,
};

const LayerBody = union(enum) {
    gdn: GdnWeights,
    attn: AttnWeights,
};

const FullLayerWeights = struct {
    hc: [2]HcSlot,
    body: LayerBody,
    router_ek: qs.Tensor,
    sg_w: qs.Tensor,
    sgu_w: qs.Tensor,
    sgu_ms: ?qs.Tensor,
    sgu_s: qs.Tensor,
    sdn_w: qs.Tensor,
    sdn_ms: ?qs.Tensor,
    sdn_s: qs.Tensor,
    moe: MoeBank,
};

const ArmPsos = struct {
    hc_l1: qs.Pipeline = undefined,
    hc_l2: qs.Pipeline = undefined,
    gdn_ab: qs.Pipeline = undefined,
    gdn_ab_only: qs.Pipeline = undefined,
    gdn_in: qs.Pipeline = undefined,
    gdn_step_a: qs.Pipeline = undefined,
    gdn_step_b: qs.Pipeline = undefined,
    gdn_out: qs.Pipeline = undefined,
    attn_rot: qs.Pipeline = undefined,
    qkvi: qs.Pipeline = undefined,
    qsa_prep: qs.Pipeline = undefined,
    qsa_score: qs.Pipeline = undefined,
    qsa_select: qs.Pipeline = undefined,
    qsa_parts: qs.Pipeline = undefined,
    qsa_merge: qs.Pipeline = undefined,
    o_proj: qs.Pipeline = undefined,
    router: qs.Pipeline = undefined,
    moe_s1: qs.Pipeline = undefined,
    moe_mid: qs.Pipeline = undefined,
    moe_s2: qs.Pipeline = undefined,
};

const GeomOverride = struct { grid: [3]u32, tg: [3]u32 };

fn TreeApi(comptime hc: type, comptime gdn: type, comptime qsa: type, comptime quant: type, comptime nax: type) type {
    return struct {
        fn hcQuant(pack: PackId) hc.HcQuant {
            return switch (pack) {
                .hint8, .hint8e5, .hint8e6 => .hint8,
                .hint6 => .hint6v2,
                .hint5 => .hint5v2,
                .hint4 => .hint4v2,
            };
        }

        fn trunkHintFmt(pack: PackId) ?nax.HintPromptFormat {
            return switch (pack) {
                .hint8, .hint8e5, .hint8e6 => null,
                .hint6 => .hint6v2_s16d16,
                .hint5 => .hint5v2_s16d16,
                .hint4 => .hint4v2_s16d16,
            };
        }

        fn moePack(pack: PackId) nax.MoeUnifiedPack {
            return switch (pack) {
                .hint8, .hint6 => .hint4v2_s16d16,
                .hint8e5 => .hint5v2_s16d16,
                .hint8e6 => .hint6v2_s16d16,
                .hint5 => .hint3v2_s16d16,
                .hint4 => .hint2v2_g8m5,
            };
        }

        fn hcL1Bundle(pack: PackId) qs.KernelBundle {
            const idx: usize = switch (pack) {
                .hint8, .hint8e5, .hint8e6 => 3,
                .hint4 => 11,
                .hint5 => 15,
                .hint6 => 19,
            };
            return hc.hc_unified.L1_TABLE[idx].bundle;
        }

        fn hcL2Bundle(pack: PackId) qs.KernelBundle {
            const idx = hc.hc_unified.findL2Row(hcQuant(pack), true, 1) orelse @panic("missing L2_TABLE row");
            return hc.hc_unified.L2_TABLE[idx].bundle;
        }

        fn gdnAbBundle(pack: PackId) qs.KernelBundle {
            return if (pack.isHint8Trunk()) gdn.AB_ONLY_PARITY_BUNDLE else gdn.ROT_AND_AB_PARITY_BUNDLE;
        }

        fn supportsRotFirstM1(pack: PackId) bool {
            if (pack.isHint8Trunk()) return false;
            return comptime @hasDecl(gdn, "encodeGdnInRotFirstM1Fc");
        }

        fn gdnAbOnlyTgX() u32 {
            const r = gdn.rot_and_ab;
            return if (comptime @hasDecl(r, "AB_ONLY_TG_THREADS")) r.AB_ONLY_TG_THREADS else r.TG_THREADS;
        }

        fn gdnInBundle(pack: PackId) qs.KernelBundle {
            return switch (pack) {
                .hint8, .hint8e5, .hint8e6 => pc.findBundleByFn(nax.dispatch.allServedBundles(), "qs_fus__nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16"),
                .hint6 => pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), "qs_fus__nax_int8_gemv_hint6v2_b256f_m1_bf16"),
                .hint5 => pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), "qs_fus__nax_int8_gemv_hint5v2_b256f_m1_bf16"),
                .hint4 => pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), "qs_fus__nax_int8_gemv_hint4v2_b256f_m1_bf16"),
            };
        }

        fn gemvBundle(pack: PackId) qs.KernelBundle {
            return switch (pack) {
                .hint8, .hint8e5, .hint8e6 => pc.findBundleByFn(nax.dispatch.allServedBundles(), "qs_fus__nax_int8_gemv_i8_b256f_m1_bf16"),
                .hint6 => pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), "qs_fus__nax_int8_gemv_hint6v2_b256f_m1_bf16"),
                .hint5 => pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), "qs_fus__nax_int8_gemv_hint5v2_b256f_m1_bf16"),
                .hint4 => pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), "qs_fus__nax_int8_gemv_hint4v2_b256f_m1_bf16"),
            };
        }

        fn gdnStepBundleA(cfg: JudgeConfig) qs.KernelBundle {
            if (cfg.use_gdn_1disp) return gdn.decode1DispTl1Bundle();
            return pc.findBundleByFn(gdn.gdnUnifiedAllServedBundles(), "qs_fus__gdn_step_split4_dec_bf16_tl1");
        }

        fn gdnStepBundleB() qs.KernelBundle {
            return pc.findBundleByFn(gdn.gdnUnifiedAllServedBundles(), "qs_fus__gdn_norm_gate_unified_fwht256_rot_bf16");
        }

        fn qsaPrepBundle() qs.KernelBundle {
            return qsa.qsa_unified.PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE;
        }

        fn qsaScoreBundle() qs.KernelBundle {
            return qsa.verify_score_decode.SCORE_DECODE_BUNDLE;
        }

        fn qsaSelectBundle() qs.KernelBundle {
            return qsa.SelectPackedPolicy.f32_t512_k512_d11.bundle();
        }

        fn qsaPartsBundle() qs.KernelBundle {
            return qsa.decode.DECODE_PARTS_BUNDLE;
        }

        fn qsaMergeBundle() qs.KernelBundle {
            return qsa.qsa_unified.MERGE_GATE_BUNDLES[@backingInt(qsa.OutEpilogueKind.fwht256_rot)];
        }

        fn routerBundle() qs.KernelBundle {
            return nax.moe_route_gate.ROT_ROUTER_GATE_EK_BUNDLE;
        }

        fn moeS1Bundle(pack: PackId) qs.KernelBundle {
            const name: []const u8 = switch (pack) {
                .hint8 => "qs_fus__nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
                .hint8e5 => "qs_fus__nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16",
                .hint8e6 => "qs_fus__nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16",
                .hint6 => "qs_fus__nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_sh_hint6v2_bf16",
                .hint5 => "qs_fus__nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_sh_hint5v2_bf16",
                .hint4 => "qs_fus__nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_sh_hint4v2_bf16",
            };
            return pc.findBundleByFn(nax.moeUnifiedAllServedBundles(), name);
        }

        fn moeMidBundle() qs.KernelBundle {
            return pc.findBundleByFn(nax.moeUnifiedAllServedBundles(), "qs_fus__nax_int8_moe_unified_mid_fwht256_bf16");
        }

        fn packedS2MidName(pack: PackId) ?[]const u8 {
            return switch (pack) {
                .hint8 => "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
                .hint8e5, .hint8e6 => null,
                .hint6 => "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_sh_hint6v2_bf16",
                .hint5 => "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint3v2_s16d16_sh_hint5v2_bf16",
                .hint4 => "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint2v2_g8m5_sh_hint4v2_bf16",
            };
        }

        fn supportsMidInS2(pack: PackId) bool {
            if (pack == .hint8) return true;
            const nm = packedS2MidName(pack) orelse return false;
            return pc.findBundleByFnOpt(nax.moeUnifiedAllServedBundles(), nm) != null;
        }

        fn moeS2BundleFor(pack: PackId, use_mid_in_s2: bool) qs.KernelBundle {
            if (use_mid_in_s2) {
                if (packedS2MidName(pack)) |nm| {
                    if (pc.findBundleByFnOpt(nax.moeUnifiedAllServedBundles(), nm)) |b| return b;
                }
            }
            const name: []const u8 = switch (pack) {
                .hint8 => "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
                .hint8e5 => "qs_fus__nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16",
                .hint8e6 => "qs_fus__nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16",
                .hint6 => "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16",
                .hint5 => "qs_fus__nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16",
                .hint4 => "qs_fus__nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16",
            };
            return pc.findBundleByFn(nax.moeUnifiedAllServedBundles(), name);
        }

        fn fcHcL1(pack: PackId) !qs.FnConstants {
            return hc.hc_unified.buildL1FnConstants(hcQuant(pack), 1);
        }

        fn fcHcL2(pack: PackId) !qs.FnConstants {
            return hc.hc_unified.buildL2FnConstants(hcQuant(pack), 1);
        }

        fn fcGdnIn(pack: PackId) !qs.FnConstants {
            return if (pack.isHint8Trunk())
                nax.buildGemvInlineRotM1FnConstants(pc.HINT_GDN_N, pc.HIDDEN)
            else
                nax.buildHintGemvFnConstants(pc.HINT_GDN_N, pc.HIDDEN);
        }

        fn fcGemv(pack: PackId, n_dim: u32, k_dim: u32) !qs.FnConstants {
            return if (pack.isHint8Trunk())
                nax.buildGemvFnConstants(n_dim, k_dim)
            else
                nax.buildHintGemvFnConstants(n_dim, k_dim);
        }

        fn fcGdnStepA(cfg: JudgeConfig) !qs.FnConstants {
            if (cfg.use_gdn_1disp) {
                return gdn.buildDecode1DispTl1FnConstants(.{
                    .qs_stride = pc.HINT_GDN_N,
                    .ab_stride = pc.GDN_HV,
                    .a_off = 0,
                    .b_off = 0,
                    .z_off = pc.GDN_QKV,
                    .z_stride = pc.HINT_GDN_N,
                    .eps_bits = @bitCast(@as(f32, 1e-6)),
                });
            }
            return gdn.gdn_unified.buildStepSplit4DecFnConstants(.{
                .state_dtype = .bfloat16,
                .tl = 1,
                .qs_stride = pc.HINT_GDN_N,
                .ab_stride = pc.GDN_HV,
                .a_off = 0,
                .b_off = 0,
            });
        }

        fn fcGdnStepB() !qs.FnConstants {
            return gdn.buildNormGateUnifiedRotFnConstants(.{
                .hv = pc.GDN_HV,
                .z_off = pc.GDN_QKV,
                .z_stride = pc.HINT_GDN_N,
                .eps_bits = @bitCast(@as(f32, 1e-6)),
            });
        }

        fn fcQsaSelect() !qs.FnConstants {
            return qsa.buildSelectPackedFnConstants(pc.QSA_RATIO);
        }

        fn fcQsaParts(plan: qsa.QsaDecodeSplitPlan) !qs.FnConstants {
            return qsa.buildDecodePartsFnConstants(.{
                .ratio = plan.ratio,
                .kb = plan.kb,
                .bl_s2 = 1,
                .q_s1 = pc.ATTN_HD,
                .q_s3 = 1,
                .k_s2 = pc.ATTN_HD,
                .k_s3 = 1,
                .v_s2 = pc.ATTN_HD,
                .v_s3 = 1,
            });
        }

        fn fcQsaMerge(plan: qsa.QsaDecodeSplitPlan) !qs.FnConstants {
            return qsa.qsa_unified.makeDecodeMergeGateFnConstants(pc.ATTN_N, .raw_exact_exp, plan.n_splits);
        }

        fn fcMoeS1() !qs.FnConstants {
            const g = nax.moe_unified_graphs;
            var fc: qs.FnConstants = .none;
            try fc.putUint32(g.FC_S1_K, pc.HIDDEN);
            try fc.putUint32(g.FC_S1_INTER, pc.INTER);
            try fc.putUint32(g.FC_S1_NS, pc.NS);
            try fc.putUint32(g.FC_S1_E, pc.E_DIM);
            try fc.putUint32(g.FC_S1_M, 1);
            try fc.putUint32(g.FC_S1_H4_COLS, g.S1_HINT4L_N_TILE);
            return fc;
        }

        fn fcMoeMid() !qs.FnConstants {
            const g = nax.moe_unified_graphs;
            var fc: qs.FnConstants = .none;
            try fc.putUint32(g.FC_MID_INTER, pc.INTER);
            try fc.putUint32(g.FC_MID_NS, pc.NS);
            return fc;
        }

        fn fcMoeS2() !qs.FnConstants {
            const g = nax.moe_unified_graphs;
            var fc: qs.FnConstants = .none;
            try fc.putUint32(g.FC_S2_H, pc.HIDDEN);
            try fc.putUint32(g.FC_S2_INTER, pc.INTER);
            try fc.putUint32(g.FC_S2_NS, pc.NS);
            try fc.putUint32(g.FC_S2_E, pc.E_DIM);
            try fc.putUint32(g.FC_S2_M, 1);
            return fc;
        }

        fn captureHint8RotBundle(allocator: std.mem.Allocator, x: qs.Tensor, x_rot: qs.Tensor) !qs.KernelBundle {
            const Ctx = struct { x: qs.Tensor, x_rot: qs.Tensor };
            const cap = try pc.StubCapture.run(allocator, Ctx{ .x = x, .x_rot = x_rot }, struct {
                fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                    _ = try quant.encodeHint8Rot(dev, cache, enc, .{ .x = c.x, .x_rot = c.x_rot });
                }
            }.f);
            return cap.bundle;
        }

        fn detectGdnAbFirst(allocator: std.mem.Allocator, x: qs.Tensor, w_q: qs.Tensor, w_s: qs.Tensor, w_ab: qs.Tensor, qkvz_out: qs.Tensor, a_out: qs.Tensor, b_out: qs.Tensor) !bool {
            const Ctx = struct {
                x: qs.Tensor,
                w_q: qs.Tensor,
                w_s: qs.Tensor,
                w_ab: qs.Tensor,
                qkvz_out: qs.Tensor,
                a_out: qs.Tensor,
                b_out: qs.Tensor,
            };
            const first_id = try pc.StubCapture.runFirstKernelId(allocator, Ctx{
                .x = x,
                .w_q = w_q,
                .w_s = w_s,
                .w_ab = w_ab,
                .qkvz_out = qkvz_out,
                .a_out = a_out,
                .b_out = b_out,
            }, struct {
                fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                    try gdn.rot_and_ab.prewarmGdnInInlineRotM1Fc(dev, cache, pc.HINT_GDN_N, pc.HIDDEN);
                    _ = try gdn.rot_and_ab.encodeGdnInInlineRotM1Fc(dev, cache, enc, .{
                        .x = c.x,
                        .w_q = c.w_q,
                        .w_s = c.w_s,
                        .w_ab = c.w_ab,
                        .qkvz_out = c.qkvz_out,
                        .a_out = c.a_out,
                        .b_out = c.b_out,
                    });
                }
            }.f);
            return first_id == qs.op_contract.kernelId(gdnAbBundle(.hint8).fn_name_z);
        }

        fn encodeHcL1(enc: *qs.Encoder, pso: qs.Pipeline, pack: PackId, slot: HcSlot, h_in: qs.Tensor, prev_out: qs.Tensor, prev_inj: qs.Tensor, h_next: qs.Tensor, n4_out: qs.Tensor, down_part: qs.Tensor, inj_part: qs.Tensor) !void {
            _ = try hc.encodeHcL1UnifiedWithPso(enc, pso, .{
                .quant = hcQuant(pack),
                .h_in = h_in,
                .norm_w = slot.norm_w,
                .down_w = slot.down_w,
                .down_ms = slot.down_ms,
                .down_s = slot.down_s,
                .inj_w = slot.inj_w,
                .prev_out = prev_out,
                .prev_inj = prev_inj,
                .h_next = h_next,
                .n4_out = n4_out,
                .down_part = down_part,
                .inj_part = inj_part,
            });
        }

        fn encodeHcL2(enc: *qs.Encoder, pso: qs.Pipeline, pack: PackId, slot: HcSlot, down_part: qs.Tensor, inj_part: qs.Tensor, n4: qs.Tensor, mixed: qs.Tensor, inj: qs.Tensor) !void {
            _ = try hc.encodeHcL2UnifiedWithPso(enc, pso, .{
                .quant = hcQuant(pack),
                .down_part = down_part,
                .up_w = slot.up_w,
                .up_ms = slot.up_ms,
                .up_s = slot.up_s,
                .n4 = n4,
                .inj_part = inj_part,
                .mixed = mixed,
                .inj = inj,
            });
        }

        fn encodeGdnAbWithPsoGeom(enc: *qs.Encoder, pso: qs.Pipeline, pack: PackId, x: qs.Tensor, w_ab: qs.Tensor, x_rot: qs.Tensor, a_out: qs.Tensor, b_out: qs.Tensor, geom_override: ?GeomOverride) !void {
            const r = gdn.rot_and_ab;
            const p: gdn.graphs.RotAndAbParams = .{ .m_rows = 1 };
            const grid: [3]u32 = if (geom_override) |ov| ov.grid else if (pack.isHint8Trunk())
                .{ (2 * r.SUPPORTED_HV) / 16, 1, 1 }
            else
                .{ 1 + (2 * r.SUPPORTED_HV) / 16, 1, 1 };
            const default_tg_x: u32 = if (pack.isHint8Trunk()) gdnAbOnlyTgX() else r.TG_THREADS;
            const tg: [3]u32 = if (geom_override) |ov| ov.tg else .{ default_tg_x, 1, 1 };
            if (pack.isHint8Trunk()) {
                const facts: qs.op_contract.Facts(r.AbOnlyArg) = .init(.{
                    .x = x.facts(),
                    .w_ab = w_ab.facts(),
                    .a_out = a_out.facts(),
                    .b_out = b_out.facts(),
                });
                const v = try qs.op_contract.validate(&r.AB_ONLY_CONTRACT, .metal, &facts, {});
                const root = gdn.graphs.graph_gdn_ab_only_parity_2048_32_bf16.single;
                try enc.bindPipeline(v.ticket(), pso);
                try enc.setTensorReadOnly(x, comptime gdn.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(w_ab, comptime gdn.common.bufSlot(root, "w_ab"));
                try enc.setTensor(a_out, comptime gdn.common.bufSlot(root, "a_out"));
                try enc.setTensor(b_out, comptime gdn.common.bufSlot(root, "b_out"));
                try enc.setValue(gdn.graphs.RotAndAbParams, &p, comptime gdn.common.paramsSlot(root));
                try enc.launchThreadgroups(v.ticket(), grid, tg);
            } else {
                const facts: qs.op_contract.Facts(r.RotAndAbArg) = .init(.{
                    .x = x.facts(),
                    .w_ab = w_ab.facts(),
                    .x_rot = x_rot.facts(),
                    .a_out = a_out.facts(),
                    .b_out = b_out.facts(),
                });
                const v = try qs.op_contract.validate(&r.ROT_AND_AB_CONTRACT, .metal, &facts, {});
                const root = gdn.graphs.graph_gdn_rot_and_ab_parity_2048_32_bf16.single;
                try enc.bindPipeline(v.ticket(), pso);
                try enc.setTensorReadOnly(x, comptime gdn.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(w_ab, comptime gdn.common.bufSlot(root, "w_ab"));
                try enc.setTensor(x_rot, comptime gdn.common.bufSlot(root, "x_rot"));
                try enc.setTensor(a_out, comptime gdn.common.bufSlot(root, "a_out"));
                try enc.setTensor(b_out, comptime gdn.common.bufSlot(root, "b_out"));
                try enc.setValue(gdn.graphs.RotAndAbParams, &p, comptime gdn.common.paramsSlot(root));
                try enc.launchThreadgroups(v.ticket(), grid, tg);
            }
        }

        fn encodeGdnInWithPsoGeom(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor, geom_override: ?GeomOverride) !void {
            const d = nax.dispatch;
            if (pack.isHint8Trunk()) {
                const facts: qs.op_contract.Facts(d.GemvArg) = .init(.{
                    .x_in = x.facts(),
                    .w_q = w_q.facts(),
                    .w_s = w_s.facts(),
                    .y_out = y_out.facts(),
                });
                const v = try qs.op_contract.validate(&d.GEMV_INLROT_M1_CONTRACT, .metal, &facts, {});
                const root = nax.graphs.graph_nax_int8_gemv_inlrot_i8_b256f_fast1_m1_bf16.single;
                const p: nax.graphs.GemvParams = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
                const bn: u32 = if (comptime @hasDecl(nax.graphs, "GEMV_INLROT_BN")) nax.graphs.GEMV_INLROT_BN else d.GEMV_FAST1_BN;
                const grid: [3]u32 = if (geom_override) |ov| ov.grid else .{ (v.dims.n + bn - 1) / bn, 1, 1 };
                const tg: [3]u32 = if (geom_override) |ov| ov.tg else .{ d.SIMD_WIDTH, d.GEMV_NSG, 1 };
                try enc.bindSpecializedPipeline(v.ticket(), pso, fc);
                try enc.setValue(nax.graphs.GemvParams, &p, comptime d.paramsSlot(root));
                try enc.setTensorReadOnly(x, comptime d.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(w_q, comptime d.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(w_s, comptime d.bufSlot(root, "w_s"));
                try enc.setTensor(y_out, comptime d.bufSlot(root, "y_out"));
                try enc.launchThreadgroups(v.ticket(), grid, tg);
            } else {
                try encodeGemvWithPsoGeom(enc, pso, fc, pack, x, w_q, w_ms, w_s, y_out, geom_override);
            }
        }

        fn encodeGemvWithPsoGeom(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor, geom_override: ?GeomOverride) !void {
            const d = nax.dispatch;
            if (pack.isHint8Trunk()) {
                const facts: qs.op_contract.Facts(d.GemvArg) = .init(.{
                    .x_in = x.facts(),
                    .w_q = w_q.facts(),
                    .w_s = w_s.facts(),
                    .y_out = y_out.facts(),
                });
                const v = try qs.op_contract.validate(&d.GEMV_CONTRACT, .metal, &facts, {});
                const root = nax.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
                const p: nax.graphs.GemvParams = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
                const grid: [3]u32 = if (geom_override) |ov| ov.grid else .{ (v.dims.n + d.GEMV_BN - 1) / d.GEMV_BN, 1, 1 };
                const tg: [3]u32 = if (geom_override) |ov| ov.tg else .{ d.SIMD_WIDTH, d.GEMV_NSG, 1 };
                try enc.bindSpecializedPipeline(v.ticket(), pso, fc);
                try enc.setValue(nax.graphs.GemvParams, &p, comptime d.paramsSlot(root));
                try enc.setTensorReadOnly(x, comptime d.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(w_q, comptime d.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(w_s, comptime d.bufSlot(root, "w_s"));
                try enc.setTensor(y_out, comptime d.bufSlot(root, "y_out"));
                try enc.launchThreadgroups(v.ticket(), grid, tg);
            } else {
                const fmt = trunkHintFmt(pack).?;
                const facts: qs.op_contract.Facts(d.HintGemvArg) = .init(.{
                    .x_in = x.facts(),
                    .w_q = w_q.facts(),
                    .w_ms = w_ms.?.facts(),
                    .w_s = w_s.facts(),
                    .y_out = y_out.facts(),
                });
                const v = try qs.op_contract.validate(&d.HINT_GEMV_CONTRACT, .metal, &facts, fmt);
                const root = nax.graphs.graph_nax_int8_gemv_hint4v2_b256f_m1_bf16.single;
                const p: nax.graphs.GemvParams = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
                const grid: [3]u32 = if (geom_override) |ov| ov.grid else .{ (v.dims.n + d.GEMV_BN - 1) / d.GEMV_BN, 1, 1 };
                const tg: [3]u32 = if (geom_override) |ov| ov.tg else .{ d.SIMD_WIDTH, d.GEMV_NSG, 1 };
                try enc.bindSpecializedPipeline(v.ticket(), pso, fc);
                try enc.setValue(nax.graphs.GemvParams, &p, comptime d.paramsSlot(root));
                try enc.setTensorReadOnly(x, comptime d.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(w_q, comptime d.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(w_ms.?, comptime d.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(w_s, comptime d.bufSlot(root, "w_s"));
                try enc.setTensor(y_out, comptime d.bufSlot(root, "y_out"));
                try enc.launchThreadgroups(v.ticket(), grid, tg);
            }
        }

        fn encodeGdnStep2DispWithPso(
            enc: *qs.Encoder,
            pso_step: qs.Pipeline,
            fc_step: *const qs.FnConstants,
            pso_ng: qs.Pipeline,
            gw: *const GdnWeights,
            qkvz: qs.Tensor,
            a_out: qs.Tensor,
            b_out: qs.Tensor,
            q_scale: qs.Tensor,
            k_scale: qs.Tensor,
            gdn_y: qs.Tensor,
            y_rot: qs.Tensor,
        ) !void {
            const gu = gdn.gdn_unified;
            const u = gdn.unified_graphs;
            const facts: qs.op_contract.Facts(gu.StepSplit4DecArg) = .init(.{
                .qkv = qkvz.facts(),
                .a_in = a_out.facts(),
                .b_in = b_out.facts(),
                .conv_state = gw.conv_in.facts(),
                .state_in = gw.state_in.facts(),
                .conv_w = gw.conv_w.facts(),
                .a_log = gw.a_log.facts(),
                .dt_bias = gw.dt_bias.facts(),
                .q_scale = q_scale.facts(),
                .k_scale = k_scale.facts(),
                .y_out = gdn_y.facts(),
                .conv_out = gw.conv_out.facts(),
                .state_out = gw.state_out.facts(),
            });
            const v = try qs.op_contract.validate(&gu.STEP_SPLIT4_DEC_CONTRACT, .metal, &facts, .{});
            const root = u.graph_gdn_step_split4_dec_bf16_tl1.single;
            const p: u.StepSplit4DecParams = .{
                .qs_stride = v.dims.qs_stride,
                .ab_stride = v.dims.ab_stride,
                .a_off = v.dims.a_off,
                .b_off = v.dims.b_off,
            };
            try enc.bindSpecializedPipeline(v.ticket(), pso_step, fc_step);
            try enc.setTensorReadOnly(qkvz, comptime gdn.common.bufSlot(root, "qkv"));
            try enc.setTensorReadOnly(a_out, comptime gdn.common.bufSlot(root, "a_in"));
            try enc.setTensorReadOnly(b_out, comptime gdn.common.bufSlot(root, "b_in"));
            try enc.setTensorReadOnly(gw.conv_in, comptime gdn.common.bufSlot(root, "conv_state"));
            try enc.setTensorReadOnly(gw.state_in, comptime gdn.common.bufSlot(root, "state_in"));
            try enc.setTensorReadOnly(gw.conv_w, comptime gdn.common.bufSlot(root, "conv_w"));
            try enc.setTensorReadOnly(gw.a_log, comptime gdn.common.bufSlot(root, "a_log"));
            try enc.setTensorReadOnly(gw.dt_bias, comptime gdn.common.bufSlot(root, "dt_bias"));
            try enc.setTensorReadOnly(q_scale, comptime gdn.common.bufSlot(root, "q_scale"));
            try enc.setTensorReadOnly(k_scale, comptime gdn.common.bufSlot(root, "k_scale"));
            try enc.setTensor(gdn_y, comptime gdn.common.bufSlot(root, "y_out"));
            try enc.setTensor(gw.conv_out, comptime gdn.common.bufSlot(root, "conv_out"));
            try enc.setTensor(gw.state_out, comptime gdn.common.bufSlot(root, "state_out"));
            try enc.setValue(u.StepSplit4DecParams, &p, comptime gdn.common.paramsSlot(root));
            try enc.launchThreadgroups(v.ticket(), .{ gu.STEP_SPLIT4_DV_SPLIT, gu.SUPPORTED_HV, v.dims.batch }, .{ gu.SIMD_WIDTH, 8, 1 });

            enc.memoryBarrierBuffers();
            _ = try gdn.encodeNormGateUnifiedRotWithPso(enc, pso_ng, true, .{
                .y_in = gdn_y,
                .z_buf = qkvz,
                .norm_w = gw.norm_w,
                .x_rot_out = y_rot,
                .z_off = pc.GDN_QKV,
                .eps = 1e-6,
            });
        }

        fn encodeHint8RotWithPso(enc: *qs.Encoder, pso: qs.Pipeline, x: qs.Tensor, x_rot: qs.Tensor) !void {
            const hr = quant.hint8_rot;
            const facts: qs.op_contract.Facts(hr.Hint8RotArg) = .init(.{
                .x = x.facts(),
                .x_rot = x_rot.facts(),
            });
            const v = try qs.op_contract.validate(&hr.HINT8_ROT_CONTRACT, .metal, &facts, {});
            const root = quant.graphs.graph_quant_hint8_rot_bf16.single;
            const p: quant.graphs.QuantParams = .{ .m_rows = v.dims.m_rows };
            const nb = v.dims.k_dim / hr.FWHT_BLOCK;
            const grid: [3]u32 = .{ quant.common.ceilDiv(nb, quant.graphs.ROT_NSG), v.dims.m_rows, 1 };
            const tg: [3]u32 = .{ hr.TG_THREADS, 1, 1 };
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setValue(quant.graphs.QuantParams, &p, comptime quant.common.paramsSlot(root));
            try enc.setTensorReadOnly(x, comptime quant.common.bufSlot(root, "x"));
            try enc.setTensor(x_rot, comptime quant.common.bufSlot(root, "x_rot"));
            try enc.launchThreadgroups(v.ticket(), grid, tg);
        }

        fn encodeQsaPrepWithPso(enc: *qs.Encoder, pso: qs.Pipeline, j_all: qs.Tensor, aw: *const AttnWeights, angles: qs.Tensor, oq: qs.Tensor, ok_raw: qs.Tensor, oq_idx: qs.Tensor) !void {
            const qu = qsa.qsa_unified;
            const ug = qsa.unified_graphs;
            const facts: qs.op_contract.Facts(qu.AttnPrepDirectKvArg) = .init(.{
                .j_all = j_all.facts(),
                .qw = aw.q_norm.facts(),
                .kw = aw.k_norm.facts(),
                .iqw = aw.idx_q_norm.facts(),
                .angles = angles.facts(),
                .oq = oq.facts(),
                .kv_k_cache = aw.kv_k.facts(),
                .kv_v_cache = aw.kv_v.facts(),
                .ok_raw = ok_raw.facts(),
                .oq_idx = oq_idx.facts(),
            });
            const v = try qs.op_contract.validate(&qu.ATTN_PREP_DIRECT_KV_CONTRACT, .metal, &facts, .{
                .kv_write_off = pc.KV_POS,
                .eps = 1e-6,
            });
            const p: ug.AttnPrepJoinedDirectKvParams = .{
                .seq_len = v.dims.seq_len,
                .kv_write_off = v.dims.kv_write_off,
                .kv_max_seq = v.dims.kv_max_seq,
                .eps_bits = v.dims.eps_bits,
            };
            const r = ug.graph_qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16.single;
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(j_all, comptime qsa.prep.bufSlot(r, "j_all"));
            try enc.setTensorReadOnly(aw.q_norm, comptime qsa.prep.bufSlot(r, "qw"));
            try enc.setTensorReadOnly(aw.k_norm, comptime qsa.prep.bufSlot(r, "kw"));
            try enc.setTensorReadOnly(aw.idx_q_norm, comptime qsa.prep.bufSlot(r, "iqw"));
            try enc.setTensorReadOnly(angles, comptime qsa.prep.bufSlot(r, "angles"));
            try enc.setTensor(oq, comptime qsa.prep.bufSlot(r, "oq"));
            try enc.setTensor(aw.kv_k, comptime qsa.prep.bufSlot(r, "kv_k_cache"));
            try enc.setTensor(aw.kv_v, comptime qsa.prep.bufSlot(r, "kv_v_cache"));
            try enc.setTensor(ok_raw, comptime qsa.prep.bufSlot(r, "ok_raw"));
            try enc.setTensor(oq_idx, comptime qsa.prep.bufSlot(r, "oq_idx"));
            try enc.setValue(ug.AttnPrepJoinedDirectKvParams, &p, comptime qsa.prep.paramsSlot(r));
            try enc.launchThreadgroups(v.ticket(), .{ 25, v.dims.seq_len, 1 }, .{ qu.PREP_DIRECT_KV_TG_THREADS, 1, 1 });
        }

        fn encodeQsaScoreWithPso(enc: *qs.Encoder, pso: qs.Pipeline, oq_idx: qs.Tensor, k_pool: qs.Tensor, scores: qs.Tensor) !void {
            _ = try qsa.encodeScoreDecodeWithPso(enc, pso, .{
                .q = oq_idx,
                .pool = k_pool,
                .out = scores,
            });
        }

        fn encodeQsaSelectWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, scores: qs.Tensor, sel_ids: qs.Tensor) !void {
            const ss = qsa.score_select;
            const policy = qsa.SelectPackedPolicy.f32_t512_k512_d11;
            const facts: qs.op_contract.Facts(ss.SelectPackedArg) = .init(.{
                .scores = scores.facts(),
                .ids = sel_ids.facts(),
            });
            const v = try qs.op_contract.validate(&ss.SELECT_PACKED_CONTRACT, .metal, &facts, .{
                .policy = policy,
                .q_offset = @intCast(pc.KV_POS),
                .ratio = pc.QSA_RATIO,
            });
            const root = qsa.graphs.graph_qsa_select_packed_f32_t512_k512_d11.single;
            const p: qsa.graphs.SelectPackedParams = .{
                .seq_len = v.dims.seq_len,
                .nb = v.dims.nb,
                .q_offset = @intCast(pc.KV_POS),
                .ratio = pc.QSA_RATIO,
            };
            try enc.bindSpecializedPipeline(v.ticket(), pso, fc);
            try enc.setValue(qsa.graphs.SelectPackedParams, &p, comptime qsa.prep.paramsSlot(root));
            try enc.setTensorReadOnly(scores, comptime qsa.prep.bufSlot(root, "scores"));
            try enc.setTensor(sel_ids, comptime qsa.prep.bufSlot(root, "ids"));
            try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.seq_len, 1 }, .{ policy.tgs(), 1, 1 });
        }

        fn encodeQsaPartsWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, plan: qsa.QsaDecodeSplitPlan, oq: qs.Tensor, aw: *const AttnWeights, sel_ids: qs.Tensor, pacc: qs.Tensor, pml: qs.Tensor) !void {
            const dq = qsa.decode;
            const facts: qs.op_contract.Facts(dq.DecodePartsArg) = .init(.{
                .q = oq.facts(),
                .k = aw.kv_k.facts(),
                .v = aw.kv_v.facts(),
                .blocks = sel_ids.facts(),
                .pacc = pacc.facts(),
                .pml = pml.facts(),
            });
            const v = try qs.op_contract.validate(&dq.DECODE_PARTS_CONTRACT, .metal, &facts, plan);
            const root = qsa.graphs.graph_qsa_decode_parts_gqa8_ch32_bf16.single;
            const p: qsa.graphs.DecodePartsParams = .{
                .ratio = plan.ratio,
                .k_len = plan.kv_len,
                .kb = plan.kb,
                .scale = pc.SDPA_SCALE,
                .ns = plan.n_splits,
                .bl_s2 = v.dims.bl_s2,
                .q_s1 = v.dims.q_s1,
                .q_s3 = v.dims.q_s3,
                .k_s1 = v.dims.k_s1,
                .k_s2 = v.dims.k_s2,
                .k_s3 = v.dims.k_s3,
                .v_s1 = v.dims.v_s1,
                .v_s2 = v.dims.v_s2,
                .v_s3 = v.dims.v_s3,
            };
            try enc.bindSpecializedPipeline(v.ticket(), pso, fc);
            try enc.setValue(qsa.graphs.DecodePartsParams, &p, comptime qsa.prep.paramsSlot(root));
            try enc.setTensorReadOnly(oq, comptime qsa.prep.bufSlot(root, "q"));
            try enc.setTensorReadOnly(aw.kv_k, comptime qsa.prep.bufSlot(root, "k"));
            try enc.setTensorReadOnly(aw.kv_v, comptime qsa.prep.bufSlot(root, "v"));
            try enc.setTensorReadOnly(sel_ids, comptime qsa.prep.bufSlot(root, "blocks"));
            try enc.setTensor(pacc, comptime qsa.prep.bufSlot(root, "pacc"));
            try enc.setTensor(pml, comptime qsa.prep.bufSlot(root, "pml"));
            try enc.launchThreadgroups(v.ticket(), .{ plan.n_splits, v.dims.hkv, 1 }, .{ qsa.graphs.GQA_SERVED * qsa.prep.SIMD_WIDTH, 1, 1 });
        }

        fn encodeQsaMergeWithPso(enc: *qs.Encoder, pso: qs.Pipeline, pacc: qs.Tensor, pml: qs.Tensor, qkvi: qs.Tensor, x_rot_o: qs.Tensor) !void {
            _ = try qsa.encodeDecodeMergeGateWithPso(enc, pso, .{
                .pacc = pacc,
                .pml = pml,
                .gate_in = qkvi,
                .x_rot = x_rot_o,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
            });
        }

        fn encodeRouterEkWithPso(enc: *qs.Encoder, pso: qs.Pipeline, x_in: qs.Tensor, w_r: qs.Tensor, w_sg: qs.Tensor, x_rot: qs.Tensor, r_logits: qs.Tensor, sg_logit: qs.Tensor) !void {
            const mr = nax.moe_route_gate;
            const facts: qs.op_contract.Facts(mr.RotRouterGateArg) = .init(.{
                .x_in = x_in.facts(),
                .w_r = w_r.facts(),
                .w_sg = w_sg.facts(),
                .x_rot = x_rot.facts(),
                .r_logits = r_logits.facts(),
                .sg_logit = sg_logit.facts(),
            });
            const v = try qs.op_contract.validate(&mr.ROT_ROUTER_GATE_EK_CONTRACT, .metal, &facts, {});
            const root = nax.graphs.graph_nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16.single;
            const grid = [3]u32{ mr.ROUTER_K_DIM / 256 + 1 + mr.ROUTER_E_DIM, v.dims.m_rows, 1 };
            const tg = [3]u32{ mr.SIMD_WIDTH, 1, 1 };
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(x_in, comptime nax.dispatch.bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(w_r, comptime nax.dispatch.bufSlot(root, "w_r"));
            try enc.setTensorReadOnly(w_sg, comptime nax.dispatch.bufSlot(root, "w_sg"));
            try enc.setTensor(x_rot, comptime nax.dispatch.bufSlot(root, "x_rot"));
            try enc.setTensor(r_logits, comptime nax.dispatch.bufSlot(root, "r_logits"));
            try enc.setTensor(sg_logit, comptime nax.dispatch.bufSlot(root, "sg_logit"));
            try enc.launchThreadgroups(v.ticket(), grid, tg);
        }

        const MoeTicketArg = enum(u8) { out };
        const MoeTicketRoute = enum { metal };
        const MOE_TICKET_KERNELS = [_][:0]const u8{
            "qs_fus__nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_sh_hint6v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_sh_hint5v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_sh_hint4v2_bf16",
            "qs_fus__nax_int8_moe_unified_mid_fwht256_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_sh_hint6v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint3v2_s16d16_sh_hint5v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_mid_hint2v2_g8m5_sh_hint4v2_bf16",
        };
        fn validateMoeTicket(facts: *const qs.op_contract.Facts(MoeTicketArg), _: void) qs.op_contract.Error!qs.op_contract.Need(MoeTicketArg, void) {
            const f = facts.get(.out) orelse return error.InvalidShape;
            var n: u64 = 1;
            for (0..f.ndim) |i| n = try qs.op_contract.checkedMulU64(n, try qs.op_contract.checkedPosDimU32(f.shape[i]));
            return .{ .dims = {}, .elems = .init(.{ .out = n }) };
        }
        const MOE_TICKET_CONTRACT: qs.op_contract.OpContract(MoeTicketArg, MoeTicketRoute, void, void) = .{
            .args = .init(.{
                .out = .{
                    .role = .buffer_wo,
                    .required = true,
                    .rank = qs.op_contract.Rank.range(1, 2),
                    .dtypes = qs.op_contract.DTypeSet.only(.bfloat16).unionWith(qs.op_contract.DTypeSet.only(.float32)),
                    .dtype_as = null,
                    .layout = .init(.{ .metal = .row_contiguous }),
                    .extent = .exact,
                    .in_place_with = null,
                },
            }),
            .kernels = .init(.{ .metal = &MOE_TICKET_KERNELS }),
            .dims = validateMoeTicket,
        };

        fn moeTicket(out_t: qs.Tensor) !qs.op_contract.DispatchTicket {
            const facts: qs.op_contract.Facts(MoeTicketArg) = .init(.{ .out = out_t.facts() });
            const v = try qs.op_contract.validate(&MOE_TICKET_CONTRACT, .metal, &facts, {});
            return v.ticket();
        }

        fn encodeGdnAbPublic(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, x: qs.Tensor, w_ab: qs.Tensor, x_rot: qs.Tensor, a_out: qs.Tensor, b_out: qs.Tensor) !void {
            if (pack.isHint8Trunk()) {
                _ = try gdn.encodeAbOnlyParity(dev, cache, enc, .{ .x = x, .w_ab = w_ab, .a_out = a_out, .b_out = b_out });
            } else {
                _ = try gdn.encodeRotAndAbParity(dev, cache, enc, .{ .x = x, .w_ab = w_ab, .x_rot = x_rot, .a_out = a_out, .b_out = b_out });
            }
        }

        fn encodeGdnInPublic(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, prewarm: bool, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
            if (pack.isHint8Trunk()) {
                if (prewarm) _ = try nax.dispatch.prewarmGemvInlineRotM1Fc(dev, cache, pc.HINT_GDN_N, pc.HIDDEN);
                _ = try nax.dispatch.encodeGemvInlineRotM1Fc(dev, cache, enc, .{ .x_in = x, .w_q = w_q, .w_s = w_s, .y_out = y_out });
            } else {
                const fmt = trunkHintFmt(pack).?;
                if (prewarm) _ = try nax.dispatch.prewarmHintGemvFc(dev, cache, fmt, 1, pc.HINT_GDN_N, pc.HIDDEN, .bfloat16);
                _ = try nax.dispatch.encodeHintGemvFc(dev, cache, enc, .{ .format = fmt, .x_in = x, .w_q = w_q, .w_ms = w_ms.?, .w_s = w_s, .y_out = y_out });
            }
        }

        fn encodeGemvPublic(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, prewarm: bool, n_dim: u32, k_dim: u32, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
            if (pack.isHint8Trunk()) {
                if (prewarm) _ = try nax.dispatch.prewarmGemvFc(dev, cache, 1, n_dim, k_dim, .bfloat16);
                _ = try nax.dispatch.encodeGemvFc(dev, cache, enc, .{ .x_in = x, .w_q = w_q, .w_s = w_s, .y_out = y_out });
            } else {
                const fmt = trunkHintFmt(pack).?;
                if (prewarm) _ = try nax.dispatch.prewarmHintGemvFc(dev, cache, fmt, 1, n_dim, k_dim, .bfloat16);
                _ = try nax.dispatch.encodeHintGemvFc(dev, cache, enc, .{ .format = fmt, .x_in = x, .w_q = w_q, .w_ms = w_ms.?, .w_s = w_s, .y_out = y_out });
            }
        }

        fn encodeMoeS1PublicCapture(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, lw: *const FullLayerWeights, x_rot: qs.Tensor, r_logits: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sw_f32: qs.Tensor, act_out: qs.Tensor) !void {
            _ = try nax.moe_unified.prewarmMoeUnifiedPack(dev, cache, moePack(pack), .{
                .shared_format = trunkHintFmt(pack),
                .k_dim = pc.HIDDEN,
                .h_dim = pc.HIDDEN,
                .inter = pc.INTER,
                .ns = pc.NS,
                .e_dim = pc.E_DIM,
                .max_m = 1,
            });
            if (pack == .hint8) {
                _ = try nax.moe_unified.encodeMoeUnifiedDecodeS1FusedRouterNoMid(dev, cache, enc, .{
                    .pack = moePack(pack),
                    .shared_format = null,
                    .k_dim = pc.HIDDEN,
                    .inter = pc.INTER,
                    .ns = pc.NS,
                    .e_dim = pc.E_DIM,
                    .x_in = x_rot,
                    .r_logits = r_logits,
                    .inds = inds,
                    .scores = scores,
                    .w_q = lw.moe.s1_wq,
                    .w_ms = lw.moe.s1_wms,
                    .w_s = lw.moe.s1_ws,
                    .w_sgu = lw.sgu_w,
                    .ws_sgu = lw.sgu_s,
                    .sw_scratch_f32 = sw_f32,
                    .act_out = act_out,
                });
            } else {
                _ = try nax.moe_unified.encodeMoeUnifiedDecodeS1FusedRouter(dev, cache, enc, .{
                    .pack = moePack(pack),
                    .shared_format = trunkHintFmt(pack),
                    .k_dim = pc.HIDDEN,
                    .inter = pc.INTER,
                    .ns = pc.NS,
                    .e_dim = pc.E_DIM,
                    .x_in = x_rot,
                    .r_logits = r_logits,
                    .inds = inds,
                    .scores = scores,
                    .w_q = lw.moe.s1_wq,
                    .w_ms = lw.moe.s1_wms,
                    .w_s = lw.moe.s1_ws,
                    .w_sgu = lw.sgu_w,
                    .ms_sgu = lw.sgu_ms,
                    .ws_sgu = lw.sgu_s,
                    .sw_scratch_f32 = sw_f32,
                    .act_out = act_out,
                });
            }
        }

        fn encodeMoeS2Public(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, use_mid_in_s2: bool, prewarm: bool, lw: *const FullLayerWeights, sw_f32: qs.Tensor, act_out: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sg_logit: qs.Tensor, br_out: qs.Tensor) !void {
            if (prewarm) {
                _ = try nax.moe_unified.prewarmMoeUnifiedPack(dev, cache, moePack(pack), .{
                    .shared_format = trunkHintFmt(pack),
                    .k_dim = pc.HIDDEN,
                    .h_dim = pc.HIDDEN,
                    .inter = pc.INTER,
                    .ns = pc.NS,
                    .e_dim = pc.E_DIM,
                    .max_m = 1,
                });
            }
            if (use_mid_in_s2) {
                if (comptime @hasField(nax.moe_unified.MoeUnifiedS2MidFusedSpec, "ms_sdn")) {
                    _ = try nax.moe_unified.encodeMoeUnifiedDecodeS2MidFused(dev, cache, enc, .{
                        .pack = moePack(pack),
                        .shared_format = trunkHintFmt(pack),
                        .h_dim = pc.HIDDEN,
                        .inter = pc.INTER,
                        .ns = pc.NS,
                        .e_dim = pc.E_DIM,
                        .sw_in = sw_f32,
                        .inds = inds,
                        .scores = scores,
                        .gate = sg_logit,
                        .w_q = lw.moe.s2_wq,
                        .w_ms = lw.moe.s2_wms,
                        .w_s = lw.moe.s2_ws,
                        .w_sdn = lw.sdn_w,
                        .ms_sdn = lw.sdn_ms,
                        .ws_sdn = lw.sdn_s,
                        .out = br_out,
                    });
                } else {
                    if (pack != .hint8) return error.UnsupportedOperation;
                    _ = try nax.moe_unified.encodeMoeUnifiedDecodeS2MidFused(dev, cache, enc, .{
                        .pack = moePack(pack),
                        .shared_format = null,
                        .h_dim = pc.HIDDEN,
                        .inter = pc.INTER,
                        .ns = pc.NS,
                        .e_dim = pc.E_DIM,
                        .sw_in = sw_f32,
                        .inds = inds,
                        .scores = scores,
                        .gate = sg_logit,
                        .w_q = lw.moe.s2_wq,
                        .w_ms = lw.moe.s2_wms,
                        .w_s = lw.moe.s2_ws,
                        .w_sdn = lw.sdn_w,
                        .ws_sdn = lw.sdn_s,
                        .out = br_out,
                    });
                }
            } else {
                _ = try nax.moe_unified.encodeMoeUnifiedDecodeS2(dev, cache, enc, .{
                    .pack = moePack(pack),
                    .shared_format = trunkHintFmt(pack),
                    .h_dim = pc.HIDDEN,
                    .inter = pc.INTER,
                    .ns = pc.NS,
                    .e_dim = pc.E_DIM,
                    .act_in = act_out,
                    .inds = inds,
                    .scores = scores,
                    .gate = sg_logit,
                    .w_q = lw.moe.s2_wq,
                    .w_ms = lw.moe.s2_wms,
                    .w_s = lw.moe.s2_ws,
                    .w_sdn = lw.sdn_w,
                    .ms_sdn = lw.sdn_ms,
                    .ws_sdn = lw.sdn_s,
                    .out = br_out,
                });
            }
        }

        fn encodeMoeS1WithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, lw: *const FullLayerWeights, x_rot: qs.Tensor, r_logits: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sw_f32: qs.Tensor, geom_override: ?GeomOverride) !void {
            const g = nax.moe_unified_graphs;
            const ticket = try moeTicket(sw_f32);
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            if (pack.isHint8Trunk()) {
                const root = g.graph_decode_s1_router_hint4l.single;
                try enc.setTensorReadOnly(x_rot, comptime nax.dispatch.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(r_logits, comptime nax.dispatch.bufSlot(root, "r_logits"));
                try enc.setTensor(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensor(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(lw.moe.s1_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(lw.moe.s1_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(lw.moe.s1_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sgu_w, comptime nax.dispatch.bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(lw.sgu_s, comptime nax.dispatch.bufSlot(root, "ws_sgu"));
                try enc.setTensor(sw_f32, comptime nax.dispatch.bufSlot(root, "sw_out"));
            } else {
                const root = g.graph_decode_s1_router_h4_sh6.single;
                try enc.setTensorReadOnly(x_rot, comptime nax.dispatch.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(r_logits, comptime nax.dispatch.bufSlot(root, "r_logits"));
                try enc.setTensor(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensor(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(lw.moe.s1_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(lw.moe.s1_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(lw.moe.s1_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sgu_w, comptime nax.dispatch.bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(lw.sgu_ms.?, comptime nax.dispatch.bufSlot(root, "ms_sgu"));
                try enc.setTensorReadOnly(lw.sgu_s, comptime nax.dispatch.bufSlot(root, "ws_sgu"));
                try enc.setTensor(sw_f32, comptime nax.dispatch.bufSlot(root, "sw_out"));
            }
            const n_tile = g.S1_HINT4L_N_TILE;
            const max_n = @max(pc.INTER, pc.NS);
            const grid: [3]u32 = if (geom_override) |ov| ov.grid else .{ 1, (max_n + n_tile - 1) / n_tile, pc.TOPK + 1 };
            const tg: [3]u32 = if (geom_override) |ov| ov.tg else .{ 32, n_tile, 1 };
            try enc.launchThreadgroups(ticket, grid, tg);
        }

        fn encodeMoeMidWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, sw_f32: qs.Tensor, act_out: qs.Tensor) !void {
            const g = nax.moe_unified_graphs;
            const root = g.graph_mid_fwht256.single;
            const ticket = try moeTicket(act_out);
            const vp: g.MoeUnifiedMidFwhtParams = .{ .m_rows = 1 };
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            try enc.setTensorReadOnly(sw_f32, comptime nax.dispatch.bufSlot(root, "sw_in"));
            try enc.setTensor(act_out, comptime nax.dispatch.bufSlot(root, "act_out"));
            try enc.setValue(g.MoeUnifiedMidFwhtParams, &vp, comptime nax.dispatch.paramsSlot(root));
            const max_n = @max(pc.INTER, pc.NS);
            const grid: [3]u32 = .{ (max_n + g.MID_FWHT_N_TILE - 1) / g.MID_FWHT_N_TILE, pc.TOPK + 1, 1 };
            const tg: [3]u32 = .{ g.MID_FWHT_TG, 1, 1 };
            try enc.launchThreadgroups(ticket, grid, tg);
        }

        fn encodeMoeS2WithPsoGeom(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, use_mid_in_s2: bool, lw: *const FullLayerWeights, sw_f32: qs.Tensor, act_out: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sg_logit: qs.Tensor, br_out: qs.Tensor, geom_override: ?GeomOverride) !void {
            const g = nax.moe_unified_graphs;
            const ticket = try moeTicket(br_out);
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            if (pack == .hint8 and use_mid_in_s2) {
                const root = g.graph_decode_s2_mid_hint4v2_s16d16.single;
                try enc.setTensorReadOnly(sw_f32, comptime nax.dispatch.bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensorReadOnly(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(sg_logit, comptime nax.dispatch.bufSlot(root, "gate"));
                try enc.setTensorReadOnly(lw.moe.s2_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(lw.moe.s2_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(lw.moe.s2_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sdn_w, comptime nax.dispatch.bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(lw.sdn_s, comptime nax.dispatch.bufSlot(root, "ws_sdn"));
                try enc.setTensor(br_out, comptime nax.dispatch.bufSlot(root, "out"));
            } else if (pack.isHint8Trunk()) {
                const root = g.graph_decode_s2_hint4l.single;
                try enc.setTensorReadOnly(act_out, comptime nax.dispatch.bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensorReadOnly(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(sg_logit, comptime nax.dispatch.bufSlot(root, "gate"));
                try enc.setTensorReadOnly(lw.moe.s2_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(lw.moe.s2_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(lw.moe.s2_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sdn_w, comptime nax.dispatch.bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(lw.sdn_s, comptime nax.dispatch.bufSlot(root, "ws_sdn"));
                try enc.setTensor(br_out, comptime nax.dispatch.bufSlot(root, "out"));
            } else {
                const root = g.graph_decode_s2_h4_sh6.single;
                try enc.setTensorReadOnly(if (use_mid_in_s2) sw_f32 else act_out, comptime nax.dispatch.bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensorReadOnly(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(sg_logit, comptime nax.dispatch.bufSlot(root, "gate"));
                try enc.setTensorReadOnly(lw.moe.s2_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(lw.moe.s2_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(lw.moe.s2_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sdn_w, comptime nax.dispatch.bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(lw.sdn_ms.?, comptime nax.dispatch.bufSlot(root, "ms_sdn"));
                try enc.setTensorReadOnly(lw.sdn_s, comptime nax.dispatch.bufSlot(root, "ws_sdn"));
                try enc.setTensor(br_out, comptime nax.dispatch.bufSlot(root, "out"));
            }
            const grid: [3]u32 = if (geom_override) |ov| ov.grid else .{ 1, (pc.HIDDEN + g.S2_HINT4L_DECODE_COLS_PER_TG - 1) / g.S2_HINT4L_DECODE_COLS_PER_TG, 1 };
            const tg: [3]u32 = if (geom_override) |ov| ov.tg else .{ 32, g.S2_HINT4L_DECODE_TG / 32, 1 };
            try enc.launchThreadgroups(ticket, grid, tg);
        }
    };
}

const BaseApi = TreeApi(base_hc, base_gdn, base_qsa, base_quant, base_nax);
const CandApi = TreeApi(cand_hc, cand_gdn, cand_qsa, cand_quant, cand_nax);

fn tagCopyMsl(allocator: std.mem.Allocator, src: []const u8, tag: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}\nstruct _judge_full_copy_{s} {{}};\n", .{ src, tag });
}

fn copyBundleAlloc(allocator: std.mem.Allocator, base: qs.KernelBundle, tag: []const u8) !qs.KernelBundle {
    const src = base.msl_source orelse return error.UnsupportedOperation;
    return .{
        .fn_name_z = base.fn_name_z,
        .msl_source = try tagCopyMsl(allocator, src, tag),
        .math_mode = base.math_mode,
    };
}

const TreeCaps = struct {
    hc_l1: pc.CapturedDispatch = undefined,
    hc_l2: pc.CapturedDispatch = undefined,
    gdn_ab: pc.CapturedDispatch = undefined,
    gdn_in: pc.CapturedDispatch = undefined,
    gdn_out: pc.CapturedDispatch = undefined,
    qkvi: pc.CapturedDispatch = undefined,
    o_proj: pc.CapturedDispatch = undefined,
    moe_s1: pc.CapturedDispatch = undefined,
    moe_s2: pc.CapturedDispatch = undefined,
};

const Bench = struct {
    allocator: std.mem.Allocator,
    cfg: JudgeConfig,
    plan: ServedLayerPlan,
    replaced: RoleSet,
    identical_fallback: bool,

    ctx: *qs.Context,
    scratch_arena: *qs.Arena,
    layer_arenas: [pc.MAX_FULL_LAYERS]qs.Arena = undefined,
    n_layer_arenas: usize = 0,
    pc_shared: *qs.PipelineCache,
    pc_base: *qs.PipelineCache,
    pc_copy: *qs.PipelineCache,
    pc_cand: *qs.PipelineCache,
    owned_msls: std.ArrayList([]u8) = .empty,

    layers: [pc.MAX_FULL_LAYERS]FullLayerWeights = undefined,
    first_gdn_idx: usize = 0,
    first_attn_idx: usize = 0,
    last_gdn_idx: usize = 0,
    last_attn_idx: usize = 0,

    h_inits: [pc.N_CB_SLOTS]qs.Tensor = undefined,
    br_inits: [pc.N_CB_SLOTS]qs.Tensor = undefined,
    inj_inits: [pc.N_CB_SLOTS]qs.Tensor = undefined,
    alone_r_logits: [pc.N_CB_SLOTS][pc.MAX_FULL_LAYERS]qs.Tensor = undefined,
    alone_inds: [pc.N_CB_SLOTS][pc.MAX_FULL_LAYERS]qs.Tensor = undefined,
    alone_scores: [pc.N_CB_SLOTS][pc.MAX_FULL_LAYERS]qs.Tensor = undefined,

    gdn_q_scale: qs.Tensor = undefined,
    gdn_k_scale: qs.Tensor = undefined,
    rope_angles: qs.Tensor = undefined,

    h_a: qs.Tensor = undefined,
    h_b: qs.Tensor = undefined,
    br_out: qs.Tensor = undefined,
    inj_a: qs.Tensor = undefined,
    inj_b: qs.Tensor = undefined,
    n4: qs.Tensor = undefined,
    down_part: qs.Tensor = undefined,
    inj_part: qs.Tensor = undefined,
    mixed: qs.Tensor = undefined,
    x_rot: qs.Tensor = undefined,
    a_out: qs.Tensor = undefined,
    b_out: qs.Tensor = undefined,
    qkvz: qs.Tensor = undefined,
    gdn_y: qs.Tensor = undefined,
    y_rot: qs.Tensor = undefined,
    qkvi: qs.Tensor = undefined,
    oq: qs.Tensor = undefined,
    oq_idx: qs.Tensor = undefined,
    ok_raw: qs.Tensor = undefined,
    qsa_scores: qs.Tensor = undefined,
    sel_ids: qs.Tensor = undefined,
    pacc: qs.Tensor = undefined,
    pml: qs.Tensor = undefined,
    x_rot_o: qs.Tensor = undefined,
    r_logits: qs.Tensor = undefined,
    sg_logit: qs.Tensor = undefined,
    inds: qs.Tensor = undefined,
    scores: qs.Tensor = undefined,
    sw_f32: qs.Tensor = undefined,
    act_out: qs.Tensor = undefined,

    dec_plan: base_qsa.QsaDecodeSplitPlan = undefined,
    cand_dec_plan: cand_qsa.QsaDecodeSplitPlan = undefined,
    base_rot_bundle: qs.KernelBundle = undefined,
    cand_rot_bundle: qs.KernelBundle = undefined,

    fc_gdn_in: qs.FnConstants = undefined,
    fc_gdn_out: qs.FnConstants = undefined,
    fc_gdn_step_a: qs.FnConstants = undefined,
    fc_gdn_step_b: qs.FnConstants = undefined,
    fc_qkvi: qs.FnConstants = undefined,
    fc_qsa_select: qs.FnConstants = undefined,
    fc_qsa_parts: qs.FnConstants = undefined,
    fc_qsa_merge: qs.FnConstants = undefined,
    fc_o_proj: qs.FnConstants = undefined,
    fc_moe_s1: qs.FnConstants = undefined,
    fc_moe_mid: qs.FnConstants = undefined,
    fc_moe_s2: qs.FnConstants = undefined,

    base_use_mid_in_s2: bool = false,
    cand_use_mid_in_s2: bool = false,
    base_ab_first: bool = false,
    cand_ab_first: bool = false,
    base_rot_first: bool = false,
    cand_rot_first: bool = false,
    base_caps: TreeCaps = .{},
    cand_caps: TreeCaps = .{},

    shared_psos: ArmPsos = .{},
    base_psos: ArmPsos = .{},
    copy_psos: ArmPsos = .{},
    cand_psos: ArmPsos = .{},

    /// Per-arm command-buffer counters so every timed CB rotates to a fresh `cb_slot`
    /// (`N_CB_SLOTS = 48 = 4 * mb.reps`) distinct from its preceding discard CB, while matched
    /// A/B arms execute the exact same `cb_slot` within each timed pair (`n == 1` pins `slot = 0`).
    layer_cb_idx: [3]usize = .{ 0, 0, 0 },
    alone_cb_idx: [3]usize = .{ 0, 0, 0 },

    fn allocHcSlot(arena: *qs.Arena, pack: PackId, sl: u64) !HcSlot {
        const norm_w = try arena.allocTensor(&.{ pc.HC, pc.HIDDEN }, .bfloat16);
        const inj_w = try arena.allocTensor(&.{ pc.KH, pc.HC }, .bfloat16);
        pc.fillBf16Pos(norm_w.hostSlice(u16).?, sl + 1, 0.85, 1.15);
        pc.fillBf16Range(inj_w.hostSlice(u16).?, sl + 4, 0.01);

        if (BaseApi.trunkHintFmt(pack)) |fmt| {
            const down_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.KH));
            const down_ms_cols: i32 = @intCast(fmt.msLastDim(pc.KH));
            const up_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.N_DOWN));
            const up_ms_cols: i32 = @intCast(fmt.msLastDim(pc.N_DOWN));
            const down_w = try arena.allocTensor(&.{ pc.N_DOWN, down_wb }, .uint8);
            const down_ms = try arena.allocTensor(&.{ pc.N_DOWN, down_ms_cols }, .uint8);
            const down_s = try arena.allocTensor(&.{ pc.KH / 256, pc.N_DOWN }, .float32);
            const up_w = try arena.allocTensor(&.{ pc.KH, up_wb }, .uint8);
            const up_ms = try arena.allocTensor(&.{ pc.KH, up_ms_cols }, .uint8);
            const up_s = try arena.allocTensor(&.{ pc.HC, pc.HIDDEN }, .float32);
            pc.fillU8Fast(down_w.hostSlice(u8).?, sl + 2);
            pc.fillU8Fast(down_ms.hostSlice(u8).?, sl + 20);
            pc.fillF32Range(down_s.hostSlice(f32).?, sl + 3, 0.0005, 0.002);
            pc.fillU8Fast(up_w.hostSlice(u8).?, sl + 5);
            pc.fillU8Fast(up_ms.hostSlice(u8).?, sl + 21);
            pc.fillF32Range(up_s.hostSlice(f32).?, sl + 6, 0.0005, 0.002);
            return .{ .norm_w = norm_w, .down_w = down_w, .down_ms = down_ms, .down_s = down_s, .inj_w = inj_w, .up_w = up_w, .up_ms = up_ms, .up_s = up_s };
        }
        const down_w = try arena.allocTensor(&.{ pc.N_DOWN, pc.KH }, .int8);
        const down_s = try arena.allocTensor(&.{ pc.KH / 256, pc.N_DOWN }, .float32);
        const up_w = try arena.allocTensor(&.{ pc.HIDDEN, pc.HC, pc.N_DOWN }, .int8);
        const up_s = try arena.allocTensor(&.{ pc.HIDDEN, pc.HC }, .float32);
        pc.fillI8Fast(down_w.hostSlice(i8).?, sl + 2);
        pc.fillF32Range(down_s.hostSlice(f32).?, sl + 3, 0.0005, 0.002);
        pc.fillI8Fast(up_w.hostSlice(i8).?, sl + 5);
        pc.fillF32Range(up_s.hostSlice(f32).?, sl + 6, 0.0005, 0.002);
        return .{ .norm_w = norm_w, .down_w = down_w, .down_ms = null, .down_s = down_s, .inj_w = inj_w, .up_w = up_w, .up_ms = null, .up_s = up_s };
    }

    fn allocMoeBank(arena: *qs.Arena, pack: PackId, sb: u64) !MoeBank {
        const fmt = base_nax.moe_unified.packHintFormat(BaseApi.moePack(pack)).?;
        const s1_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
        const s1_ms: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
        const s2_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.INTER));
        const s2_ms: i32 = @intCast(fmt.msLastDim(pc.INTER));
        const bank: MoeBank = .{
            .s1_wq = try arena.allocTensor(&.{ pc.E_DIM, 2 * pc.INTER, s1_wb }, .uint8),
            .s1_wms = try arena.allocTensor(&.{ pc.E_DIM, 2 * pc.INTER, s1_ms }, .uint8),
            .s1_ws = try arena.allocTensor(&.{ pc.E_DIM, 2 * pc.INTER, pc.NB_2048 }, .float32),
            .s2_wq = try arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN, s2_wb }, .uint8),
            .s2_wms = try arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN, s2_ms }, .uint8),
            .s2_ws = try arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN, pc.INTER / 256 }, .float32),
        };
        pc.fillU8Fast(bank.s1_wq.hostSlice(u8).?, sb + 1);
        pc.fillU8Fast(bank.s1_wms.hostSlice(u8).?, sb + 2);
        pc.fillF32Range(bank.s1_ws.hostSlice(f32).?, sb + 3, 0.0004, 0.002);
        pc.fillU8Fast(bank.s2_wq.hostSlice(u8).?, sb + 4);
        pc.fillU8Fast(bank.s2_wms.hostSlice(u8).?, sb + 5);
        pc.fillF32Range(bank.s2_ws.hostSlice(f32).?, sb + 6, 0.0004, 0.002);
        return bank;
    }

    fn initWeightsAndScratch(p: *Bench) !void {
        p.dec_plan = try base_qsa.QsaDecodeSplitPlan.init(pc.KV_LEN, pc.QSA_TOPK, pc.QSA_RATIO);
        p.cand_dec_plan = try cand_qsa.QsaDecodeSplitPlan.init(pc.KV_LEN, pc.QSA_TOPK, pc.QSA_RATIO);

        p.fc_gdn_in = try BaseApi.fcGdnIn(p.cfg.pack);
        p.fc_gdn_out = try BaseApi.fcGemv(p.cfg.pack, pc.HIDDEN, pc.GDN_Z);
        p.fc_gdn_step_a = try BaseApi.fcGdnStepA(p.cfg);
        p.fc_gdn_step_b = try BaseApi.fcGdnStepB();
        p.fc_qkvi = try BaseApi.fcGemv(p.cfg.pack, pc.ATTN_N, pc.HIDDEN);
        p.fc_qsa_select = try BaseApi.fcQsaSelect();
        p.fc_qsa_parts = try BaseApi.fcQsaParts(p.dec_plan);
        p.fc_qsa_merge = try BaseApi.fcQsaMerge(p.dec_plan);
        p.fc_o_proj = try BaseApi.fcGemv(p.cfg.pack, pc.HIDDEN, pc.O_PROJ_K);
        p.fc_moe_s1 = try BaseApi.fcMoeS1();
        p.fc_moe_mid = try BaseApi.fcMoeMid();
        p.fc_moe_s2 = try BaseApi.fcMoeS2();

        const sa = p.scratch_arena;
        p.gdn_q_scale = try sa.allocTensor(&.{1}, .bfloat16);
        p.gdn_k_scale = try sa.allocTensor(&.{1}, .bfloat16);
        p.gdn_q_scale.hostSlice(u16).?[0] = pc.f32ToBf16(0.08838835);
        p.gdn_k_scale.hostSlice(u16).?[0] = pc.f32ToBf16(0.08838835);

        p.rope_angles = try sa.allocTensor(&.{ 1, pc.ROPE_DIM }, .float32);
        {
            const ang = p.rope_angles.hostSlice(f32).?;
            for (0..pc.ROPE_DIM / 2) |i| {
                const exp_v = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(pc.ROPE_DIM));
                const inv_f: f32 = @floatCast(std.math.pow(f64, @as(f64, pc.ROPE_THETA), exp_v));
                const th = @as(f32, @floatFromInt(pc.KV_POS)) * inv_f;
                ang[2 * i] = @cos(th);
                ang[2 * i + 1] = @sin(th);
            }
        }

        // 32 distinct initial states so every command buffer propagates different activations and experts.
        for (0..pc.N_CB_SLOTS) |slot| {
            const ss: u64 = 0xA100_0000 +% @as(u64, slot) * 0x10_0000;
            p.h_inits[slot] = try sa.allocTensor(&.{ 1, pc.HC, pc.HIDDEN }, .bfloat16);
            p.br_inits[slot] = try sa.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
            p.inj_inits[slot] = try sa.allocTensor(&.{ 1, pc.HC }, .bfloat16);
            pc.fillBf16Range(p.h_inits[slot].hostSlice(u16).?, ss + 1, 0.35);
            pc.fillBf16Range(p.br_inits[slot].hostSlice(u16).?, ss + 2, 0.20);
            pc.fillBf16Pos(p.inj_inits[slot].hostSlice(u16).?, ss + 3, 0.05, 0.35);
        }

        // 32 x n_layers distinct router logits / expert picks for the `alone` part.
        for (0..pc.N_CB_SLOTS) |slot| {
            for (0..p.plan.n_layers) |li| {
                const rs: u64 = 0xE200_0000 +% (@as(u64, slot) * 1024 +% @as(u64, li)) * 0x9E37;
                p.alone_r_logits[slot][li] = try sa.allocTensor(&.{ 1, pc.E_DIM }, .bfloat16);
                p.alone_inds[slot][li] = try sa.allocTensor(&.{pc.TOPK}, .uint32);
                p.alone_scores[slot][li] = try sa.allocTensor(&.{pc.TOPK}, .bfloat16);
                pc.fillDistinctTop8Logits(
                    p.alone_r_logits[slot][li].hostSlice(u16).?,
                    p.alone_inds[slot][li].hostSlice(u32).?,
                    p.alone_scores[slot][li].hostSlice(u16).?,
                    rs,
                );
            }
        }

        const n_splits: i32 = @intCast(p.dec_plan.n_splits);
        p.h_a = try sa.allocTensor(&.{ 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.h_b = try sa.allocTensor(&.{ 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.br_out = try sa.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.inj_a = try sa.allocTensor(&.{ 1, pc.HC }, .bfloat16);
        p.inj_b = try sa.allocTensor(&.{ 1, pc.HC }, .bfloat16);
        p.n4 = try sa.allocTensor(&.{ 1, 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.down_part = try sa.allocTensor(&.{ 1, pc.HC, pc.N_DOWN }, .float32);
        p.inj_part = try sa.allocTensor(&.{ 1, pc.HC, pc.HC }, .float32);
        p.mixed = try sa.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.x_rot = try sa.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.a_out = try sa.allocTensor(&.{ 1, 1, pc.GDN_HV }, .bfloat16);
        p.b_out = try sa.allocTensor(&.{ 1, 1, pc.GDN_HV }, .bfloat16);
        p.qkvz = try sa.allocTensor(&.{ 1, pc.HINT_GDN_N }, .bfloat16);
        p.gdn_y = try sa.allocTensor(&.{ 1, pc.GDN_HV, pc.GDN_KD }, .bfloat16);
        p.y_rot = try sa.allocTensor(&.{ 1, pc.GDN_Z }, .bfloat16);
        p.qkvi = try sa.allocTensor(&.{ 1, pc.ATTN_N }, .bfloat16);
        p.oq = try sa.allocTensor(&.{ 1, pc.ATTN_HQ, 1, pc.ATTN_HD }, .bfloat16);
        p.oq_idx = try sa.allocTensor(&.{ 1, pc.QSA_NH, 1, pc.QSA_HD }, .bfloat16);
        p.ok_raw = try sa.allocTensor(&.{ 1, pc.QSA_HD }, .bfloat16);
        p.qsa_scores = try sa.allocTensor(&.{ 1, 1, pc.NB_HIST }, .float32);
        p.sel_ids = try sa.allocTensor(&.{ 1, 1, pc.QSA_TOPK }, .int32);
        p.pacc = try sa.allocTensor(&.{ pc.ATTN_HQ, n_splits, pc.ATTN_HD }, .float32);
        p.pml = try sa.allocTensor(&.{ pc.ATTN_HQ, n_splits, 2 }, .float32);
        p.x_rot_o = try sa.allocTensor(&.{ 1, pc.O_PROJ_K }, .bfloat16);
        p.r_logits = try sa.allocTensor(&.{ 1, pc.E_DIM }, .bfloat16);
        p.sg_logit = try sa.allocTensor(&.{1}, .bfloat16);
        p.inds = try sa.allocTensor(&.{pc.TOPK}, .uint32);
        p.scores = try sa.allocTensor(&.{pc.TOPK}, .bfloat16);
        p.sw_f32 = try sa.allocTensor(&.{pc.ACT_ELEMS}, .float32);
        p.act_out = try sa.allocTensor(&.{pc.ACT_ELEMS}, .bfloat16);

        var seen_gdn = false;
        var seen_attn = false;
        const trunk_fmt = BaseApi.trunkHintFmt(p.cfg.pack);
        for (0..p.plan.n_layers) |li| {
            const is_attn = p.plan.is_full_attn[li];
            if (is_attn) {
                if (!seen_attn) {
                    p.first_attn_idx = li;
                    seen_attn = true;
                }
                p.last_attn_idx = li;
            } else {
                if (!seen_gdn) {
                    p.first_gdn_idx = li;
                    seen_gdn = true;
                }
                p.last_gdn_idx = li;
            }

            const cap = if (is_attn) p.plan.attn_arena_bytes else p.plan.gdn_arena_bytes;
            p.layer_arenas[li] = try p.ctx.createArena(cap);
            p.n_layer_arenas = li + 1;
            const la = &p.layer_arenas[li];

            const sl: u64 = 0x10_0000 +% @as(u64, li) * 0x1_0000;
            var lw: FullLayerWeights = undefined;
            lw.hc[0] = try allocHcSlot(la, p.cfg.pack, sl + 0x10);
            lw.hc[1] = try allocHcSlot(la, p.cfg.pack, sl + 0x40);
            lw.moe = try allocMoeBank(la, p.cfg.pack, 0xB200_0000 +% @as(u64, li) * 0x10_0000);

            if (trunk_fmt) |fmt| {
                const k_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
                const k_ms: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
                const sdn_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.NS));
                const sdn_ms: i32 = @intCast(fmt.msLastDim(pc.NS));
                lw.sgu_w = try la.allocTensor(&.{ 2 * pc.NS, k_wb }, .uint8);
                lw.sgu_ms = try la.allocTensor(&.{ 2 * pc.NS, k_ms }, .uint8);
                lw.sgu_s = try la.allocTensor(&.{ pc.NB_2048, 2 * pc.NS }, .float32);
                lw.sdn_w = try la.allocTensor(&.{ pc.HIDDEN, sdn_wb }, .uint8);
                lw.sdn_ms = try la.allocTensor(&.{ pc.HIDDEN, sdn_ms }, .uint8);
                lw.sdn_s = try la.allocTensor(&.{ pc.NS / 256, pc.HIDDEN }, .float32);
                pc.fillU8Fast(lw.sgu_w.hostSlice(u8).?, sl + 0x144);
                pc.fillU8Fast(lw.sgu_ms.?.hostSlice(u8).?, sl + 0x164);
                pc.fillU8Fast(lw.sdn_w.hostSlice(u8).?, sl + 0x146);
                pc.fillU8Fast(lw.sdn_ms.?.hostSlice(u8).?, sl + 0x166);
            } else {
                lw.sgu_w = try la.allocTensor(&.{ 2 * pc.NS, pc.HIDDEN }, .int8);
                lw.sgu_ms = null;
                lw.sgu_s = try la.allocTensor(&.{ pc.NB_2048, 2 * pc.NS }, .float32);
                lw.sdn_w = try la.allocTensor(&.{ pc.HIDDEN, pc.NS }, .int8);
                lw.sdn_ms = null;
                lw.sdn_s = try la.allocTensor(&.{ pc.NS / 256, pc.HIDDEN }, .float32);
                pc.fillI8Fast(lw.sgu_w.hostSlice(i8).?, sl + 0x144);
                pc.fillI8Fast(lw.sdn_w.hostSlice(i8).?, sl + 0x146);
            }
            pc.fillF32Range(lw.sgu_s.hostSlice(f32).?, sl + 0x145, 0.0003, 0.0015);
            pc.fillF32Range(lw.sdn_s.hostSlice(f32).?, sl + 0x147, 0.0003, 0.0015);

            lw.router_ek = try la.allocTensor(&.{ pc.E_DIM, pc.HIDDEN }, .bfloat16);
            lw.sg_w = try la.allocTensor(&.{pc.HIDDEN}, .bfloat16);
            pc.fillBf16Range(lw.router_ek.hostSlice(u16).?, sl + 0x141, 0.05);
            pc.fillBf16Range(lw.sg_w.hostSlice(u16).?, sl + 0x142, 0.05);

            if (!is_attn) {
                var gw: GdnWeights = undefined;
                gw.w_ab = try la.allocTensor(&.{ pc.HIDDEN, 2 * pc.GDN_HV }, .bfloat16);
                pc.fillBf16Range(gw.w_ab.hostSlice(u16).?, sl + 0x101, 0.02);
                if (trunk_fmt) |fmt| {
                    const qkvz_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
                    const qkvz_ms: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
                    const out_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.GDN_Z));
                    const out_ms: i32 = @intCast(fmt.msLastDim(pc.GDN_Z));
                    gw.qkvz_w = try la.allocTensor(&.{ pc.HINT_GDN_N, qkvz_wb }, .uint8);
                    gw.qkvz_ms = try la.allocTensor(&.{ pc.HINT_GDN_N, qkvz_ms }, .uint8);
                    gw.qkvz_s = try la.allocTensor(&.{ pc.NB_2048, pc.HINT_GDN_N }, .float32);
                    gw.out_w = try la.allocTensor(&.{ pc.HIDDEN, out_wb }, .uint8);
                    gw.out_ms = try la.allocTensor(&.{ pc.HIDDEN, out_ms }, .uint8);
                    gw.out_s = try la.allocTensor(&.{ pc.NB_4096, pc.HIDDEN }, .float32);
                    pc.fillU8Fast(gw.qkvz_w.hostSlice(u8).?, sl + 0x102);
                    pc.fillU8Fast(gw.qkvz_ms.?.hostSlice(u8).?, sl + 0x122);
                    pc.fillU8Fast(gw.out_w.hostSlice(u8).?, sl + 0x104);
                    pc.fillU8Fast(gw.out_ms.?.hostSlice(u8).?, sl + 0x124);
                } else {
                    gw.qkvz_w = try la.allocTensor(&.{ pc.HINT_GDN_N, pc.HIDDEN }, .int8);
                    gw.qkvz_ms = null;
                    gw.qkvz_s = try la.allocTensor(&.{ pc.NB_2048, pc.HINT_GDN_N }, .float32);
                    gw.out_w = try la.allocTensor(&.{ pc.HIDDEN, pc.GDN_Z }, .int8);
                    gw.out_ms = null;
                    gw.out_s = try la.allocTensor(&.{ pc.NB_4096, pc.HIDDEN }, .float32);
                    pc.fillI8Fast(gw.qkvz_w.hostSlice(i8).?, sl + 0x102);
                    pc.fillI8Fast(gw.out_w.hostSlice(i8).?, sl + 0x104);
                }
                pc.fillF32Range(gw.qkvz_s.hostSlice(f32).?, sl + 0x103, 0.0003, 0.0012);
                pc.fillF32Range(gw.out_s.hostSlice(f32).?, sl + 0x105, 0.0003, 0.0012);

                gw.conv_in = try la.allocTensor(&.{ 1, 3, pc.GDN_QKV }, .bfloat16);
                gw.conv_out = try la.allocTensor(&.{ 1, 3, pc.GDN_QKV }, .bfloat16);
                gw.state_in = try la.allocTensor(&.{ 1, pc.GDN_HV, pc.GDN_KD, pc.GDN_KD }, .bfloat16);
                gw.state_out = try la.allocTensor(&.{ 1, pc.GDN_HV, pc.GDN_KD, pc.GDN_KD }, .bfloat16);
                gw.conv_w = try la.allocTensor(&.{ pc.GDN_QKV, 4 }, .bfloat16);
                gw.a_log = try la.allocTensor(&.{pc.GDN_HV}, .bfloat16);
                gw.dt_bias = try la.allocTensor(&.{pc.GDN_HV}, .bfloat16);
                gw.norm_w = try la.allocTensor(&.{pc.GDN_KD}, .bfloat16);
                pc.fillBf16Range(gw.conv_in.hostSlice(u16).?, sl + 0x106, 0.10);
                pc.fillBf16Range(gw.state_in.hostSlice(u16).?, sl + 0x107, 0.05);
                pc.fillBf16Range(gw.conv_w.hostSlice(u16).?, sl + 0x111, 0.25);
                pc.fillBf16Range(gw.a_log.hostSlice(u16).?, sl + 0x112, 0.5);
                pc.fillBf16Range(gw.dt_bias.hostSlice(u16).?, sl + 0x113, 0.5);
                pc.fillBf16Pos(gw.norm_w.hostSlice(u16).?, sl + 0x114, 0.8, 1.2);
                lw.body = .{ .gdn = gw };
            } else {
                var aw: AttnWeights = undefined;
                if (trunk_fmt) |fmt| {
                    const qkvi_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
                    const qkvi_ms: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
                    const o_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.O_PROJ_K));
                    const o_ms: i32 = @intCast(fmt.msLastDim(pc.O_PROJ_K));
                    aw.qkvi_w = try la.allocTensor(&.{ pc.ATTN_N, qkvi_wb }, .uint8);
                    aw.qkvi_ms = try la.allocTensor(&.{ pc.ATTN_N, qkvi_ms }, .uint8);
                    aw.qkvi_s = try la.allocTensor(&.{ pc.NB_2048, pc.ATTN_N }, .float32);
                    aw.o_w = try la.allocTensor(&.{ pc.HIDDEN, o_wb }, .uint8);
                    aw.o_ms = try la.allocTensor(&.{ pc.HIDDEN, o_ms }, .uint8);
                    aw.o_s = try la.allocTensor(&.{ pc.NB_4096, pc.HIDDEN }, .float32);
                    pc.fillU8Fast(aw.qkvi_w.hostSlice(u8).?, sl + 0x202);
                    pc.fillU8Fast(aw.qkvi_ms.?.hostSlice(u8).?, sl + 0x222);
                    pc.fillU8Fast(aw.o_w.hostSlice(u8).?, sl + 0x204);
                    pc.fillU8Fast(aw.o_ms.?.hostSlice(u8).?, sl + 0x224);
                } else {
                    aw.qkvi_w = try la.allocTensor(&.{ pc.ATTN_N, pc.HIDDEN }, .int8);
                    aw.qkvi_ms = null;
                    aw.qkvi_s = try la.allocTensor(&.{ pc.NB_2048, pc.ATTN_N }, .float32);
                    aw.o_w = try la.allocTensor(&.{ pc.HIDDEN, pc.O_PROJ_K }, .int8);
                    aw.o_ms = null;
                    aw.o_s = try la.allocTensor(&.{ pc.NB_4096, pc.HIDDEN }, .float32);
                    pc.fillI8Fast(aw.qkvi_w.hostSlice(i8).?, sl + 0x202);
                    pc.fillI8Fast(aw.o_w.hostSlice(i8).?, sl + 0x204);
                }
                pc.fillF32Range(aw.qkvi_s.hostSlice(f32).?, sl + 0x203, 0.0003, 0.0012);
                pc.fillF32Range(aw.o_s.hostSlice(f32).?, sl + 0x205, 0.0003, 0.0012);

                aw.q_norm = try la.allocTensor(&.{pc.ATTN_HD}, .bfloat16);
                aw.k_norm = try la.allocTensor(&.{pc.ATTN_HD}, .bfloat16);
                aw.idx_q_norm = try la.allocTensor(&.{pc.QSA_HD}, .bfloat16);
                aw.k_pool = try la.allocTensor(&.{ 1, pc.NB_HIST, pc.QSA_HD }, .bfloat16);
                aw.kv_k = try la.allocTensor(&.{ 1, pc.ATTN_HKV, pc.KV_MAX_SEQ, pc.ATTN_HD }, .bfloat16);
                aw.kv_v = try la.allocTensor(&.{ 1, pc.ATTN_HKV, pc.KV_MAX_SEQ, pc.ATTN_HD }, .bfloat16);
                pc.fillBf16Pos(aw.q_norm.hostSlice(u16).?, sl + 0x211, 0.85, 1.15);
                pc.fillBf16Pos(aw.k_norm.hostSlice(u16).?, sl + 0x212, 0.85, 1.15);
                pc.fillBf16Pos(aw.idx_q_norm.hostSlice(u16).?, sl + 0x213, 0.85, 1.15);
                pc.fillBf16Range(aw.k_pool.hostSlice(u16).?, sl + 0x214, 0.15);
                pc.fillBf16Range(aw.kv_k.hostSlice(u16).?, sl + 0x215, 0.12);
                pc.fillBf16Range(aw.kv_v.hostSlice(u16).?, sl + 0x216, 0.12);
                lw.body = .{ .attn = aw };
            }
            p.layers[li] = lw;
        }
    }

    fn captureTreeCaps(p: *Bench, comptime Api: type, use_mid_in_s2: bool) !TreeCaps {
        const Ctx = struct { p: *Bench, use_mid_in_s2: bool };
        const ctx: Ctx = .{ .p = p, .use_mid_in_s2 = use_mid_in_s2 };
        var caps: TreeCaps = .{};

        caps.hc_l1 = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const fc = try Api.fcHcL1(c.p.cfg.pack);
                const pso = try pc.compileBundleStaticFc(dev, cache, Api.hcL1Bundle(c.p.cfg.pack), &fc);
                try Api.encodeHcL1(enc, pso, c.p.cfg.pack, c.p.layers[0].hc[0], c.p.h_inits[0], c.p.br_inits[0], c.p.inj_inits[0], c.p.h_b, c.p.n4, c.p.down_part, c.p.inj_part);
            }
        }.f);

        caps.hc_l2 = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const fc = try Api.fcHcL2(c.p.cfg.pack);
                const pso = try pc.compileBundleStaticFc(dev, cache, Api.hcL2Bundle(c.p.cfg.pack), &fc);
                try Api.encodeHcL2(enc, pso, c.p.cfg.pack, c.p.layers[0].hc[0], c.p.down_part, c.p.inj_part, c.p.n4, c.p.mixed, c.p.inj_b);
            }
        }.f);

        caps.gdn_ab = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const gw = &c.p.layers[c.p.first_gdn_idx].body.gdn;
                try Api.encodeGdnAbPublic(dev, cache, enc, c.p.cfg.pack, c.p.mixed, gw.w_ab, c.p.x_rot, c.p.a_out, c.p.b_out);
            }
        }.f);

        caps.gdn_in = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const gw = &c.p.layers[c.p.first_gdn_idx].body.gdn;
                const x_src = if (c.p.cfg.pack.isHint8Trunk()) c.p.mixed else c.p.x_rot;
                try Api.encodeGdnInPublic(dev, cache, enc, c.p.cfg.pack, true, x_src, gw.qkvz_w, gw.qkvz_ms, gw.qkvz_s, c.p.qkvz);
            }
        }.f);

        caps.gdn_out = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const gw = &c.p.layers[c.p.first_gdn_idx].body.gdn;
                try Api.encodeGemvPublic(dev, cache, enc, c.p.cfg.pack, true, pc.HIDDEN, pc.GDN_Z, c.p.y_rot, gw.out_w, gw.out_ms, gw.out_s, c.p.br_out);
            }
        }.f);

        caps.qkvi = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const aw = &c.p.layers[c.p.first_attn_idx].body.attn;
                try Api.encodeGemvPublic(dev, cache, enc, c.p.cfg.pack, true, pc.ATTN_N, pc.HIDDEN, c.p.x_rot, aw.qkvi_w, aw.qkvi_ms, aw.qkvi_s, c.p.qkvi);
            }
        }.f);

        caps.o_proj = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const aw = &c.p.layers[c.p.first_attn_idx].body.attn;
                try Api.encodeGemvPublic(dev, cache, enc, c.p.cfg.pack, true, pc.HIDDEN, pc.O_PROJ_K, c.p.x_rot_o, aw.o_w, aw.o_ms, aw.o_s, c.p.br_out);
            }
        }.f);

        caps.moe_s1 = try pc.StubCapture.runFirst(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                try Api.encodeMoeS1PublicCapture(dev, cache, enc, c.p.cfg.pack, &c.p.layers[0], c.p.x_rot, c.p.r_logits, c.p.inds, c.p.scores, c.p.sw_f32, c.p.act_out);
            }
        }.f);

        caps.moe_s2 = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                try Api.encodeMoeS2Public(dev, cache, enc, c.p.cfg.pack, c.use_mid_in_s2, true, &c.p.layers[0], c.p.sw_f32, c.p.act_out, c.p.inds, c.p.scores, c.p.sg_logit, c.p.br_out);
            }
        }.f);

        return caps;
    }

    fn detectReplacedRoles(p: *Bench) !struct { set: RoleSet, identical_fallback: bool } {
        const cfg = p.cfg;
        var set: RoleSet = .{};
        if (cfg.roles_override) |ov| {
            set = ov;
        } else {
            if (!pc.CapturedDispatch.equal(p.base_caps.hc_l1, p.cand_caps.hc_l1)) set.add(.hc_l1);
            if (!pc.CapturedDispatch.equal(p.base_caps.hc_l2, p.cand_caps.hc_l2)) set.add(.hc_l2);
            if (!pc.CapturedDispatch.equal(p.base_caps.gdn_ab, p.cand_caps.gdn_ab)) set.add(.gdn_ab);
            if (!pc.CapturedDispatch.equal(p.base_caps.gdn_in, p.cand_caps.gdn_in)) set.add(.gdn_in);
            if (p.base_ab_first != p.cand_ab_first or p.base_rot_first != p.cand_rot_first) {
                set.add(.gdn_ab);
                set.add(.gdn_in);
            }
            const step_diff = !pc.bundlesEqual(BaseApi.gdnStepBundleA(cfg), CandApi.gdnStepBundleA(cfg)) or
                (!cfg.use_gdn_1disp and !pc.bundlesEqual(BaseApi.gdnStepBundleB(), CandApi.gdnStepBundleB()));
            if (step_diff) set.add(.gdn_step);
            if (!pc.CapturedDispatch.equal(p.base_caps.gdn_out, p.cand_caps.gdn_out)) set.add(.gdn_out);
            if (!pc.bundlesEqual(p.base_rot_bundle, p.cand_rot_bundle)) set.add(.attn_rot);
            if (!pc.CapturedDispatch.equal(p.base_caps.qkvi, p.cand_caps.qkvi)) set.add(.qkvi);
            if (!pc.bundlesEqual(BaseApi.qsaPrepBundle(), CandApi.qsaPrepBundle())) set.add(.qsa_prep);
            if (!pc.bundlesEqual(BaseApi.qsaScoreBundle(), CandApi.qsaScoreBundle())) set.add(.qsa_score);
            if (!pc.bundlesEqual(BaseApi.qsaSelectBundle(), CandApi.qsaSelectBundle())) set.add(.qsa_select);
            if (!pc.bundlesEqual(BaseApi.qsaPartsBundle(), CandApi.qsaPartsBundle())) set.add(.qsa_parts);
            if (!pc.bundlesEqual(BaseApi.qsaMergeBundle(), CandApi.qsaMergeBundle())) set.add(.qsa_merge);
            if (!pc.CapturedDispatch.equal(p.base_caps.o_proj, p.cand_caps.o_proj)) set.add(.o_proj);
            if (!pc.bundlesEqual(BaseApi.routerBundle(), CandApi.routerBundle())) set.add(.router);
            if (!pc.CapturedDispatch.equal(p.base_caps.moe_s1, p.cand_caps.moe_s1)) set.add(.moe_s1);
            if (!p.base_use_mid_in_s2) {
                if (p.cand_use_mid_in_s2 or !pc.bundlesEqual(BaseApi.moeMidBundle(), CandApi.moeMidBundle())) {
                    set.add(.moe_mid);
                }
            }
            if (p.base_use_mid_in_s2 != p.cand_use_mid_in_s2 or !pc.CapturedDispatch.equal(p.base_caps.moe_s2, p.cand_caps.moe_s2)) {
                set.add(.moe_s2);
            }
        }

        // Keep any GEMV roles sharing one MSL text paired so one MSL is never split between prewarmShared and make*.
        const shared_gemv_changed = set.has(.gdn_out) or set.has(.qkvi) or set.has(.o_proj) or
            (cfg.pack.isPackedTrunk() and set.has(.gdn_in));
        if (shared_gemv_changed) {
            set.add(.gdn_out);
            set.add(.qkvi);
            set.add(.o_proj);
            if (cfg.pack.isPackedTrunk()) set.add(.gdn_in);
        }

        if (set.count() == 0) {
            if (!cfg.allow_identical) {
                std.debug.print(
                    "[LAYER-JUDGE] ERROR: 0 roles differ between base and cand for mode=full pack={s}.\n",
                    .{cfg.pack.name()},
                );
                return error.NoChangedRolesInPack;
            }
            set.add(.hc_l1);
            return .{ .set = set, .identical_fallback = true };
        }
        return .{ .set = set, .identical_fallback = false };
    }

    fn makeTaggedBundle(p: *Bench, base: qs.KernelBundle, tag: []const u8) !qs.KernelBundle {
        const b = try copyBundleAlloc(p.allocator, base, tag);
        try p.owned_msls.append(p.allocator, @constCast(b.msl_source.?));
        return b;
    }

    fn compileRole(p: *Bench, cache: *qs.PipelineCache, arm: ArmKind, r: Role, out: *ArmPsos) !void {
        const is_copy = (arm == .copy);
        const is_cand = (arm == .cand);
        const pack = p.cfg.pack;

        switch (r) {
            .hc_l1 => {
                const fc = if (is_cand) try CandApi.fcHcL1(pack) else try BaseApi.fcHcL1(pack);
                const base_b = BaseApi.hcL1Bundle(pack);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_hc_l1") else if (is_cand) blk: {
                    const cb = CandApi.hcL1Bundle(pack);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_hc_l1") else cb;
                } else base_b;
                out.hc_l1 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .hc_l2 => {
                const fc = if (is_cand) try CandApi.fcHcL2(pack) else try BaseApi.fcHcL2(pack);
                const base_b = BaseApi.hcL2Bundle(pack);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_hc_l2") else if (is_cand) blk: {
                    const cb = CandApi.hcL2Bundle(pack);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_hc_l2") else cb;
                } else base_b;
                out.hc_l2 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .gdn_ab => {
                if (is_cand) {
                    const base_b = BaseApi.gdnAbBundle(pack);
                    const cb = p.cand_caps.gdn_ab.bundle;
                    const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_ab") else cb;
                    const fc_ptr: ?*const qs.FnConstants = if (p.cand_caps.gdn_ab.fc.len > 0) &p.cand_caps.gdn_ab.fc else null;
                    out.gdn_ab = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_ptr);
                    if (p.cand_rot_first) {
                        const ab_b = CandApi.gdnAbBundle(.hint8);
                        const tb = if (p.base_rot_first and pc.bundlesEqual(BaseApi.gdnAbBundle(.hint8), ab_b))
                            try p.makeTaggedBundle(ab_b, "cand_gdn_ab_only")
                        else
                            ab_b;
                        out.gdn_ab_only = try pc.compileBundleStaticFc(p.ctx.dev, cache, tb, null);
                    }
                } else {
                    const base_b = BaseApi.gdnAbBundle(pack);
                    const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_ab") else base_b;
                    out.gdn_ab = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
                    if (p.base_rot_first) {
                        const ab_b = BaseApi.gdnAbBundle(.hint8);
                        const tb = if (is_copy) try p.makeTaggedBundle(ab_b, "copy_gdn_ab_only") else ab_b;
                        out.gdn_ab_only = try pc.compileBundleStaticFc(p.ctx.dev, cache, tb, null);
                    }
                }
            },
            .gdn_in => {
                if (pack.isPackedTrunk()) return; // compiled together with shared packed GEMV below in `.gdn_out`
                if (is_cand) {
                    const base_b = BaseApi.gdnInBundle(pack);
                    const cb = p.cand_caps.gdn_in.bundle;
                    const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_in") else cb;
                    const fc_ptr: ?*const qs.FnConstants = if (p.cand_caps.gdn_in.fc.len > 0) &p.cand_caps.gdn_in.fc else null;
                    out.gdn_in = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_ptr);
                } else {
                    const base_b = BaseApi.gdnInBundle(pack);
                    const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_in") else base_b;
                    out.gdn_in = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &p.fc_gdn_in);
                }
            },
            .gdn_out => {
                // Compile the single shared M=1 GEMV MSL once per arm across all its active FCs
                // (`gdn_out`, `qkvi`, `o_proj`, and on packed trunks `gdn_in`).
                const base_b = BaseApi.gemvBundle(pack);
                const b = if (is_copy)
                    try p.makeTaggedBundle(base_b, "copy_gemv")
                else if (is_cand) blk: {
                    const cb = p.cand_caps.gdn_out.bundle;
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gemv") else cb;
                } else base_b;
                const fc_out = if (is_cand) &p.cand_caps.gdn_out.fc else &p.fc_gdn_out;
                const fc_qk = if (is_cand) &p.cand_caps.qkvi.fc else &p.fc_qkvi;
                const fc_op = if (is_cand) &p.cand_caps.o_proj.fc else &p.fc_o_proj;
                out.gdn_out = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_out);
                out.qkvi = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_qk);
                out.o_proj = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_op);
                if (pack.isPackedTrunk()) {
                    const fc_in = if (is_cand) &p.cand_caps.gdn_in.fc else &p.fc_gdn_in;
                    out.gdn_in = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_in);
                }
            },
            .qkvi, .o_proj => {}, // compiled once in `.gdn_out` above
            .gdn_step => {
                const fc_a = if (is_cand) try CandApi.fcGdnStepA(p.cfg) else p.fc_gdn_step_a;
                const base_a = BaseApi.gdnStepBundleA(p.cfg);
                const ba = if (is_copy) try p.makeTaggedBundle(base_a, "copy_gdn_step_a") else if (is_cand) blk: {
                    const cb = CandApi.gdnStepBundleA(p.cfg);
                    break :blk if (pc.bundlesEqual(base_a, cb)) try p.makeTaggedBundle(cb, "cand_gdn_step_a") else cb;
                } else base_a;
                out.gdn_step_a = try pc.compileBundleStaticFc(p.ctx.dev, cache, ba, &fc_a);
                if (!p.cfg.use_gdn_1disp) {
                    const fc_b = if (is_cand) try CandApi.fcGdnStepB() else p.fc_gdn_step_b;
                    const base_b = BaseApi.gdnStepBundleB();
                    const bb = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_step_b") else if (is_cand) blk: {
                        const cb = CandApi.gdnStepBundleB();
                        break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_step_b") else cb;
                    } else base_b;
                    out.gdn_step_b = try pc.compileBundleStaticFc(p.ctx.dev, cache, bb, &fc_b);
                }
            },
            .attn_rot => {
                const base_b = p.base_rot_bundle;
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_attn_rot") else if (is_cand) blk: {
                    const cb = p.cand_rot_bundle;
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_attn_rot") else cb;
                } else base_b;
                out.attn_rot = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
            },
            .qsa_prep => {
                const base_b = BaseApi.qsaPrepBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_qsa_prep") else if (is_cand) blk: {
                    const cb = CandApi.qsaPrepBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_qsa_prep") else cb;
                } else base_b;
                out.qsa_prep = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
            },
            .qsa_score => {
                const base_b = BaseApi.qsaScoreBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_qsa_score") else if (is_cand) blk: {
                    const cb = CandApi.qsaScoreBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_qsa_score") else cb;
                } else base_b;
                out.qsa_score = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
            },
            .qsa_select => {
                const fc = if (is_cand) try CandApi.fcQsaSelect() else p.fc_qsa_select;
                const base_b = BaseApi.qsaSelectBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_qsa_select") else if (is_cand) blk: {
                    const cb = CandApi.qsaSelectBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_qsa_select") else cb;
                } else base_b;
                out.qsa_select = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .qsa_parts => {
                const fc = if (is_cand) try CandApi.fcQsaParts(p.cand_dec_plan) else p.fc_qsa_parts;
                const base_b = BaseApi.qsaPartsBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_qsa_parts") else if (is_cand) blk: {
                    const cb = CandApi.qsaPartsBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_qsa_parts") else cb;
                } else base_b;
                out.qsa_parts = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .qsa_merge => {
                const fc = if (is_cand) try CandApi.fcQsaMerge(p.cand_dec_plan) else p.fc_qsa_merge;
                const base_b = BaseApi.qsaMergeBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_qsa_merge") else if (is_cand) blk: {
                    const cb = CandApi.qsaMergeBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_qsa_merge") else cb;
                } else base_b;
                out.qsa_merge = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .router => {
                const base_b = BaseApi.routerBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_router") else if (is_cand) blk: {
                    const cb = CandApi.routerBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_router") else cb;
                } else base_b;
                out.router = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
            },
            .moe_s1 => {
                if (is_cand) {
                    const base_b = BaseApi.moeS1Bundle(pack);
                    const cb = p.cand_caps.moe_s1.bundle;
                    const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_moe_s1") else cb;
                    const fc_ptr: ?*const qs.FnConstants = if (p.cand_caps.moe_s1.fc.len > 0) &p.cand_caps.moe_s1.fc else null;
                    out.moe_s1 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_ptr);
                } else {
                    const base_b = BaseApi.moeS1Bundle(pack);
                    const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_moe_s1") else base_b;
                    out.moe_s1 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &p.fc_moe_s1);
                }
            },
            .moe_mid => {
                if (is_cand and p.cand_use_mid_in_s2) return;
                if (!is_cand and p.base_use_mid_in_s2) return;
                const fc = if (is_cand) try CandApi.fcMoeMid() else p.fc_moe_mid;
                const base_b = BaseApi.moeMidBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_moe_mid") else if (is_cand) blk: {
                    const cb = CandApi.moeMidBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_moe_mid") else cb;
                } else base_b;
                out.moe_mid = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .moe_s2 => {
                if (is_cand) {
                    const base_b = BaseApi.moeS2BundleFor(pack, p.base_use_mid_in_s2);
                    const cb = p.cand_caps.moe_s2.bundle;
                    const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_moe_s2") else cb;
                    const fc_ptr: ?*const qs.FnConstants = if (p.cand_caps.moe_s2.fc.len > 0) &p.cand_caps.moe_s2.fc else null;
                    out.moe_s2 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_ptr);
                } else {
                    const base_b = BaseApi.moeS2BundleFor(pack, p.base_use_mid_in_s2);
                    const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_moe_s2") else base_b;
                    out.moe_s2 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &p.fc_moe_s2);
                }
            },
            else => unreachable,
        }
    }

    fn prewarmShared(p: *Bench) !void {
        for (Role.FULL_ALL) |r| {
            if (p.cfg.roleActive(r) and !p.replaced.has(r)) {
                try p.compileRole(p.pc_shared, .base, r, &p.shared_psos);
            }
        }
        p.base_psos = p.shared_psos;
        p.copy_psos = p.shared_psos;
        p.cand_psos = p.shared_psos;
    }

    fn makeBase(p: *Bench) !void {
        for (Role.FULL_ALL) |r| {
            if (p.cfg.roleActive(r) and p.replaced.has(r)) {
                try p.compileRole(p.pc_base, .base, r, &p.base_psos);
            }
        }
    }

    fn makeCopy(p: *Bench) !void {
        for (Role.FULL_ALL) |r| {
            if (p.cfg.roleActive(r) and p.replaced.has(r)) {
                try p.compileRole(p.pc_copy, .copy, r, &p.copy_psos);
            }
        }
    }

    fn makeCand(p: *Bench) !void {
        for (Role.FULL_ALL) |r| {
            if (p.cfg.roleActive(r) and p.replaced.has(r)) {
                try p.compileRole(p.pc_cand, .cand, r, &p.cand_psos);
            }
        }
    }

    fn encodeOneRole(
        p: *Bench,
        enc: *qs.Encoder,
        arm: ArmKind,
        r: Role,
        lw: *const FullLayerWeights,
        h_in: qs.Tensor,
        h_next: qs.Tensor,
        prev_br: qs.Tensor,
        inj_in: qs.Tensor,
        inj_out: qs.Tensor,
        hc_idx: usize,
        r_logits_in: qs.Tensor,
        inds_in: qs.Tensor,
        scores_in: qs.Tensor,
    ) !void {
        const use_cand = (arm == .cand and p.replaced.has(r));
        const psos = if (use_cand) &p.cand_psos else if (arm == .copy) &p.copy_psos else &p.base_psos;
        switch (r) {
            .hc_l1 => {
                if (use_cand) {
                    try CandApi.encodeHcL1(enc, psos.hc_l1, p.cfg.pack, lw.hc[hc_idx], h_in, prev_br, inj_in, h_next, p.n4, p.down_part, p.inj_part);
                } else {
                    try BaseApi.encodeHcL1(enc, psos.hc_l1, p.cfg.pack, lw.hc[hc_idx], h_in, prev_br, inj_in, h_next, p.n4, p.down_part, p.inj_part);
                }
            },
            .hc_l2 => {
                if (use_cand) {
                    try CandApi.encodeHcL2(enc, psos.hc_l2, p.cfg.pack, lw.hc[hc_idx], p.down_part, p.inj_part, p.n4, p.mixed, inj_out);
                } else {
                    try BaseApi.encodeHcL2(enc, psos.hc_l2, p.cfg.pack, lw.hc[hc_idx], p.down_part, p.inj_part, p.n4, p.mixed, inj_out);
                }
            },
            .gdn_ab => {
                const gw = &lw.body.gdn;
                if (use_cand) {
                    try CandApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, p.mixed, gw.w_ab, p.x_rot, p.a_out, p.b_out, .{ .grid = p.cand_caps.gdn_ab.grid, .tg = p.cand_caps.gdn_ab.tg });
                } else {
                    try BaseApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, p.mixed, gw.w_ab, p.x_rot, p.a_out, p.b_out, null);
                }
            },
            .gdn_in => {
                const gw = &lw.body.gdn;
                const x_src = if (p.cfg.pack.isHint8Trunk()) p.mixed else p.x_rot;
                if (use_cand) {
                    try CandApi.encodeGdnInWithPsoGeom(enc, psos.gdn_in, &p.cand_caps.gdn_in.fc, p.cfg.pack, x_src, gw.qkvz_w, gw.qkvz_ms, gw.qkvz_s, p.qkvz, .{ .grid = p.cand_caps.gdn_in.grid, .tg = p.cand_caps.gdn_in.tg });
                } else {
                    try BaseApi.encodeGdnInWithPsoGeom(enc, psos.gdn_in, &p.fc_gdn_in, p.cfg.pack, x_src, gw.qkvz_w, gw.qkvz_ms, gw.qkvz_s, p.qkvz, null);
                }
            },
            .gdn_step => {
                const gw = &lw.body.gdn;
                if (p.cfg.use_gdn_1disp) {
                    if (use_cand) {
                        _ = try cand_gdn.encodeDecode1DispTl1WithPso(enc, psos.gdn_step_a, true, .{
                            .qkv = p.qkvz,
                            .a_in = p.a_out,
                            .b_in = p.b_out,
                            .conv_state = gw.conv_in,
                            .state_in = gw.state_in,
                            .conv_w = gw.conv_w,
                            .a_log = gw.a_log,
                            .dt_bias = gw.dt_bias,
                            .q_scale = p.gdn_q_scale,
                            .k_scale = p.gdn_k_scale,
                            .z_buf = p.qkvz,
                            .norm_w = gw.norm_w,
                            .x_rot = p.y_rot,
                            .conv_out = gw.conv_out,
                            .state_out = gw.state_out,
                            .z_off = pc.GDN_QKV,
                            .eps = 1e-6,
                        });
                    } else {
                        _ = try base_gdn.encodeDecode1DispTl1WithPso(enc, psos.gdn_step_a, true, .{
                            .qkv = p.qkvz,
                            .a_in = p.a_out,
                            .b_in = p.b_out,
                            .conv_state = gw.conv_in,
                            .state_in = gw.state_in,
                            .conv_w = gw.conv_w,
                            .a_log = gw.a_log,
                            .dt_bias = gw.dt_bias,
                            .q_scale = p.gdn_q_scale,
                            .k_scale = p.gdn_k_scale,
                            .z_buf = p.qkvz,
                            .norm_w = gw.norm_w,
                            .x_rot = p.y_rot,
                            .conv_out = gw.conv_out,
                            .state_out = gw.state_out,
                            .z_off = pc.GDN_QKV,
                            .eps = 1e-6,
                        });
                    }
                } else {
                    if (use_cand) {
                        try CandApi.encodeGdnStep2DispWithPso(enc, psos.gdn_step_a, &p.fc_gdn_step_a, psos.gdn_step_b, gw, p.qkvz, p.a_out, p.b_out, p.gdn_q_scale, p.gdn_k_scale, p.gdn_y, p.y_rot);
                    } else {
                        try BaseApi.encodeGdnStep2DispWithPso(enc, psos.gdn_step_a, &p.fc_gdn_step_a, psos.gdn_step_b, gw, p.qkvz, p.a_out, p.b_out, p.gdn_q_scale, p.gdn_k_scale, p.gdn_y, p.y_rot);
                    }
                }
            },
            .gdn_out => {
                const gw = &lw.body.gdn;
                if (use_cand) {
                    try CandApi.encodeGemvWithPsoGeom(enc, psos.gdn_out, &p.cand_caps.gdn_out.fc, p.cfg.pack, p.y_rot, gw.out_w, gw.out_ms, gw.out_s, p.br_out, .{ .grid = p.cand_caps.gdn_out.grid, .tg = p.cand_caps.gdn_out.tg });
                } else {
                    try BaseApi.encodeGemvWithPsoGeom(enc, psos.gdn_out, &p.fc_gdn_out, p.cfg.pack, p.y_rot, gw.out_w, gw.out_ms, gw.out_s, p.br_out, null);
                }
            },
            .attn_rot => {
                if (use_cand) {
                    try CandApi.encodeHint8RotWithPso(enc, psos.attn_rot, p.mixed, p.x_rot);
                } else {
                    try BaseApi.encodeHint8RotWithPso(enc, psos.attn_rot, p.mixed, p.x_rot);
                }
            },
            .qkvi => {
                const aw = &lw.body.attn;
                if (use_cand) {
                    try CandApi.encodeGemvWithPsoGeom(enc, psos.qkvi, &p.cand_caps.qkvi.fc, p.cfg.pack, p.x_rot, aw.qkvi_w, aw.qkvi_ms, aw.qkvi_s, p.qkvi, .{ .grid = p.cand_caps.qkvi.grid, .tg = p.cand_caps.qkvi.tg });
                } else {
                    try BaseApi.encodeGemvWithPsoGeom(enc, psos.qkvi, &p.fc_qkvi, p.cfg.pack, p.x_rot, aw.qkvi_w, aw.qkvi_ms, aw.qkvi_s, p.qkvi, null);
                }
            },
            .qsa_prep => {
                const aw = &lw.body.attn;
                if (use_cand) {
                    try CandApi.encodeQsaPrepWithPso(enc, psos.qsa_prep, p.qkvi, aw, p.rope_angles, p.oq, p.ok_raw, p.oq_idx);
                } else {
                    try BaseApi.encodeQsaPrepWithPso(enc, psos.qsa_prep, p.qkvi, aw, p.rope_angles, p.oq, p.ok_raw, p.oq_idx);
                }
            },
            .qsa_score => {
                const aw = &lw.body.attn;
                if (use_cand) {
                    try CandApi.encodeQsaScoreWithPso(enc, psos.qsa_score, p.oq_idx, aw.k_pool, p.qsa_scores);
                } else {
                    try BaseApi.encodeQsaScoreWithPso(enc, psos.qsa_score, p.oq_idx, aw.k_pool, p.qsa_scores);
                }
            },
            .qsa_select => {
                if (use_cand) {
                    try CandApi.encodeQsaSelectWithPso(enc, psos.qsa_select, &p.fc_qsa_select, p.qsa_scores, p.sel_ids);
                } else {
                    try BaseApi.encodeQsaSelectWithPso(enc, psos.qsa_select, &p.fc_qsa_select, p.qsa_scores, p.sel_ids);
                }
            },
            .qsa_parts => {
                const aw = &lw.body.attn;
                if (use_cand) {
                    try CandApi.encodeQsaPartsWithPso(enc, psos.qsa_parts, &p.fc_qsa_parts, p.cand_dec_plan, p.oq, aw, p.sel_ids, p.pacc, p.pml);
                } else {
                    try BaseApi.encodeQsaPartsWithPso(enc, psos.qsa_parts, &p.fc_qsa_parts, p.dec_plan, p.oq, aw, p.sel_ids, p.pacc, p.pml);
                }
            },
            .qsa_merge => {
                if (use_cand) {
                    try CandApi.encodeQsaMergeWithPso(enc, psos.qsa_merge, p.pacc, p.pml, p.qkvi, p.x_rot_o);
                } else {
                    try BaseApi.encodeQsaMergeWithPso(enc, psos.qsa_merge, p.pacc, p.pml, p.qkvi, p.x_rot_o);
                }
            },
            .o_proj => {
                const aw = &lw.body.attn;
                if (use_cand) {
                    try CandApi.encodeGemvWithPsoGeom(enc, psos.o_proj, &p.cand_caps.o_proj.fc, p.cfg.pack, p.x_rot_o, aw.o_w, aw.o_ms, aw.o_s, p.br_out, .{ .grid = p.cand_caps.o_proj.grid, .tg = p.cand_caps.o_proj.tg });
                } else {
                    try BaseApi.encodeGemvWithPsoGeom(enc, psos.o_proj, &p.fc_o_proj, p.cfg.pack, p.x_rot_o, aw.o_w, aw.o_ms, aw.o_s, p.br_out, null);
                }
            },
            .router => {
                if (use_cand) {
                    try CandApi.encodeRouterEkWithPso(enc, psos.router, p.mixed, lw.router_ek, lw.sg_w, p.x_rot, p.r_logits, p.sg_logit);
                } else {
                    try BaseApi.encodeRouterEkWithPso(enc, psos.router, p.mixed, lw.router_ek, lw.sg_w, p.x_rot, p.r_logits, p.sg_logit);
                }
            },
            .moe_s1 => {
                if (use_cand) {
                    try CandApi.encodeMoeS1WithPso(enc, psos.moe_s1, &p.cand_caps.moe_s1.fc, p.cfg.pack, lw, p.x_rot, r_logits_in, p.inds, p.scores, p.sw_f32, .{ .grid = p.cand_caps.moe_s1.grid, .tg = p.cand_caps.moe_s1.tg });
                } else {
                    try BaseApi.encodeMoeS1WithPso(enc, psos.moe_s1, &p.fc_moe_s1, p.cfg.pack, lw, p.x_rot, r_logits_in, p.inds, p.scores, p.sw_f32, null);
                }
            },
            .moe_mid => {
                if (use_cand) {
                    try CandApi.encodeMoeMidWithPso(enc, psos.moe_mid, &p.fc_moe_mid, p.sw_f32, p.act_out);
                } else {
                    try BaseApi.encodeMoeMidWithPso(enc, psos.moe_mid, &p.fc_moe_mid, p.sw_f32, p.act_out);
                }
            },
            .moe_s2 => {
                if (use_cand) {
                    try CandApi.encodeMoeS2WithPsoGeom(enc, psos.moe_s2, &p.cand_caps.moe_s2.fc, p.cfg.pack, p.cand_use_mid_in_s2, lw, p.sw_f32, p.act_out, inds_in, scores_in, p.sg_logit, p.br_out, .{ .grid = p.cand_caps.moe_s2.grid, .tg = p.cand_caps.moe_s2.tg });
                } else {
                    try BaseApi.encodeMoeS2WithPsoGeom(enc, psos.moe_s2, &p.fc_moe_s2, p.cfg.pack, p.base_use_mid_in_s2, lw, p.sw_f32, p.act_out, inds_in, scores_in, p.sg_logit, p.br_out, null);
                }
            },
            else => unreachable,
        }
    }

    fn encodeLayerSteps(p: *Bench, enc: *qs.Encoder, arm: ArmKind, n_layers: usize, cb_slot: usize) !void {
        const arm_mid_fused = if (arm == .cand) p.cand_use_mid_in_s2 else p.base_use_mid_in_s2;
        for (0..n_layers) |step| {
            const li = step % p.plan.n_layers;
            const lw = &p.layers[li];
            const h_in = if (step == 0) p.h_inits[cb_slot] else p.h_a;
            const prev_br = if (step == 0) p.br_inits[cb_slot] else p.br_out;
            const prev_inj = if (step == 0) p.inj_inits[cb_slot] else p.inj_a;

            // 1. HC1 L1 -> bar -> HC1 L2 -> bar
            try p.encodeOneRole(enc, arm, .hc_l1, lw, h_in, p.h_b, prev_br, prev_inj, p.inj_b, 0, p.r_logits, p.inds, p.scores);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .hc_l2, lw, p.h_b, p.h_a, prev_br, prev_inj, p.inj_b, 0, p.r_logits, p.inds, p.scores);
            enc.memoryBarrierBuffers();

            // 2. GDN or Full-Attn/QSA trunk block
            switch (lw.body) {
                .gdn => |*gw| {
                    if (p.cfg.pack.isHint8Trunk()) {
                        const use_ab_first = if (arm == .cand) p.cand_ab_first else p.base_ab_first;
                        if (use_ab_first) {
                            try p.encodeOneRole(enc, arm, .gdn_ab, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                            try p.encodeOneRole(enc, arm, .gdn_in, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                        } else {
                            try p.encodeOneRole(enc, arm, .gdn_in, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                            try p.encodeOneRole(enc, arm, .gdn_ab, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                        }
                    } else {
                        const use_cand_ab = (arm == .cand and p.replaced.has(.gdn_ab));
                        const use_rot_first = if (use_cand_ab) p.cand_rot_first else p.base_rot_first;
                        if (use_rot_first) {
                            const psos = if (use_cand_ab) &p.cand_psos else if (arm == .copy) &p.copy_psos else &p.base_psos;
                            if (use_cand_ab) {
                                try CandApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, p.mixed, gw.w_ab, p.x_rot, p.a_out, p.b_out, .{ .grid = .{ 1, 1, 1 }, .tg = .{ cand_gdn.rot_and_ab.TG_THREADS, 1, 1 } });
                                enc.memoryBarrierBuffers();
                                try CandApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab_only, .hint8, p.mixed, gw.w_ab, p.x_rot, p.a_out, p.b_out, null);
                            } else {
                                try BaseApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, p.mixed, gw.w_ab, p.x_rot, p.a_out, p.b_out, .{ .grid = .{ 1, 1, 1 }, .tg = .{ base_gdn.rot_and_ab.TG_THREADS, 1, 1 } });
                                enc.memoryBarrierBuffers();
                                try BaseApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab_only, .hint8, p.mixed, gw.w_ab, p.x_rot, p.a_out, p.b_out, null);
                            }
                            try p.encodeOneRole(enc, arm, .gdn_in, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                        } else {
                            try p.encodeOneRole(enc, arm, .gdn_ab, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                            enc.memoryBarrierBuffers();
                            try p.encodeOneRole(enc, arm, .gdn_in, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                        }
                    }
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .gdn_step, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .gdn_out, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                },
                .attn => {
                    try p.encodeOneRole(enc, arm, .attn_rot, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .qkvi, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .qsa_prep, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .qsa_score, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .qsa_select, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .qsa_parts, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .qsa_merge, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, .o_proj, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0, p.r_logits, p.inds, p.scores);
                    enc.memoryBarrierBuffers();
                },
            }

            // 3. HC2 L1 -> bar -> HC2 L2 -> bar
            try p.encodeOneRole(enc, arm, .hc_l1, lw, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 1, p.r_logits, p.inds, p.scores);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .hc_l2, lw, p.h_a, p.h_b, p.br_out, p.inj_b, p.inj_a, 1, p.r_logits, p.inds, p.scores);
            enc.memoryBarrierBuffers();

            // 4. Router -> bar -> MoE S1 (-> bar -> Mid) -> bar -> MoE S2 -> bar
            try p.encodeOneRole(enc, arm, .router, lw, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1, p.r_logits, p.inds, p.scores);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .moe_s1, lw, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1, p.r_logits, p.inds, p.scores);
            enc.memoryBarrierBuffers();
            if (!arm_mid_fused) {
                try p.encodeOneRole(enc, arm, .moe_mid, lw, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1, p.r_logits, p.inds, p.scores);
                enc.memoryBarrierBuffers();
            }
            try p.encodeOneRole(enc, arm, .moe_s2, lw, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1, p.r_logits, p.inds, p.scores);
            if (step + 1 < n_layers) enc.memoryBarrierBuffers();
        }
    }

    fn runLayerSlot(p: *Bench, arm: ArmKind, n_layers: usize, cb_slot: usize) !void {
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try p.encodeLayerSteps(&enc, arm, n_layers, cb_slot);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runLayerBatch(p: *Bench, arm: ArmKind, n_layers: usize) !void {
        const ai = @backingInt(arm);
        const cb_slot: usize = if (n_layers <= 1) 0 else blk: {
            const s = p.layer_cb_idx[ai] % pc.N_CB_SLOTS;
            p.layer_cb_idx[ai] +%= 1;
            break :blk s;
        };
        try p.runLayerSlot(arm, n_layers, cb_slot);
    }

    /// Runs ONLY the replaced role(s) across ALL dedicated per-layer expert banks (`n_layers = 40`),
    /// rotating `alone_r_logits[slot][li]` / `alone_inds[slot][li]` so every layer AND every command
    /// buffer reads different experts (cold DRAM + TLB, never SLC-hot).
    fn runAloneBatch(p: *Bench, arm: ArmKind, n_slots: usize) !void {
        const arm_mid_fused = if (arm == .cand) p.cand_use_mid_in_s2 else p.base_use_mid_in_s2;
        const ai = @backingInt(arm);
        const base_slot: usize = if (n_slots <= 1) 0 else blk: {
            const s = p.alone_cb_idx[ai] % pc.N_CB_SLOTS;
            const sweeps = (n_slots + p.plan.n_layers - 1) / p.plan.n_layers;
            p.alone_cb_idx[ai] +%= sweeps;
            break :blk s;
        };
        const s1_runs = p.replaced.has(.moe_s1);
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        for (0..n_slots) |step| {
            const li = step % p.plan.n_layers;
            const slot = (base_slot + step / p.plan.n_layers) % pc.N_CB_SLOTS;
            const lw = &p.layers[li];
            const is_attn = p.plan.is_full_attn[li];
            const rl = p.alone_r_logits[slot][li];
            const inds_t = if (s1_runs) p.inds else p.alone_inds[slot][li];
            const scores_t = if (s1_runs) p.scores else p.alone_scores[slot][li];

            for (Role.FULL_ALL) |r| {
                if (!p.replaced.has(r)) continue;
                if (r == .moe_mid and arm_mid_fused) continue;
                const is_gdn_only = (r == .gdn_ab or r == .gdn_in or r == .gdn_step or r == .gdn_out);
                const is_attn_only = (r == .attn_rot or r == .qkvi or r == .qsa_prep or r == .qsa_score or r == .qsa_select or r == .qsa_parts or r == .qsa_merge or r == .o_proj);
                if (is_gdn_only and is_attn) continue;
                if (is_attn_only and !is_attn) continue;
                try p.encodeOneRole(&enc, arm, r, lw, p.h_inits[slot], p.h_b, p.br_inits[slot], p.inj_inits[slot], p.inj_b, 0, rl, inds_t, scores_t);
                enc.memoryBarrierBuffers();
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ExpectedLaunch = struct {
        fn_name: []const u8,
        grid: [3]u32,
        tg: [3]u32,
        barrier_before: bool,
    };

    /// Records the first 4-layer served cycle (`3` GDN + `1` Full-Attn) onto `qs.ReplayGraph` and
    /// verifies every launch's kernel ID, grid, TG, and barrier against the served plan.
    fn verifyServedLaunchList(p: *Bench, arm: ArmKind) !usize {
        const n_check = @min(p.plan.n_layers, pc.SERVED_FULL_ATTN_INTERVAL);
        var rg = qs.ReplayGraph.init(p.allocator);
        defer rg.deinit();
        var enc: qs.Encoder = .{ .vt = p.ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&rg);
        try p.encodeLayerSteps(&enc, arm, n_check, 0);
        try enc.attachRecorder(null);

        const pack = p.cfg.pack;
        const is_cand = (arm == .cand);
        const arm_mid_fused = if (is_cand) p.cand_use_mid_in_s2 else p.base_use_mid_in_s2;

        const pickFn = struct {
            fn f(use_c: bool, cap: pc.CapturedDispatch, base_fn: []const u8) []const u8 {
                return if (use_c) cap.bundle.fn_name_z else base_fn;
            }
        }.f;
        const pickGrid = struct {
            fn f(use_c: bool, cap: pc.CapturedDispatch, base_g: [3]u32) [3]u32 {
                return if (use_c) cap.grid else base_g;
            }
        }.f;
        const pickTg = struct {
            fn f(use_c: bool, cap: pc.CapturedDispatch, base_t: [3]u32) [3]u32 {
                return if (use_c) cap.tg else base_t;
            }
        }.f;

        const uc_l1 = is_cand and p.replaced.has(.hc_l1);
        const uc_l2 = is_cand and p.replaced.has(.hc_l2);
        const uc_ab = is_cand and p.replaced.has(.gdn_ab);
        const uc_in = is_cand and p.replaced.has(.gdn_in);
        const uc_out = is_cand and p.replaced.has(.gdn_out);
        const uc_qk = is_cand and p.replaced.has(.qkvi);
        const uc_op = is_cand and p.replaced.has(.o_proj);
        const uc_s1 = is_cand and p.replaced.has(.moe_s1);
        const uc_s2 = is_cand and p.replaced.has(.moe_s2);

        const l1_fn = pickFn(uc_l1, p.cand_caps.hc_l1, BaseApi.hcL1Bundle(pack).fn_name_z);
        const l2_fn = pickFn(uc_l2, p.cand_caps.hc_l2, BaseApi.hcL2Bundle(pack).fn_name_z);
        const ab_fn = pickFn(uc_ab, p.cand_caps.gdn_ab, BaseApi.gdnAbBundle(pack).fn_name_z);
        const in_fn = pickFn(uc_in, p.cand_caps.gdn_in, BaseApi.gdnInBundle(pack).fn_name_z);
        const out_fn = pickFn(uc_out, p.cand_caps.gdn_out, BaseApi.gemvBundle(pack).fn_name_z);
        const qk_fn = pickFn(uc_qk, p.cand_caps.qkvi, BaseApi.gemvBundle(pack).fn_name_z);
        const op_fn = pickFn(uc_op, p.cand_caps.o_proj, BaseApi.gemvBundle(pack).fn_name_z);
        const s1_fn = pickFn(uc_s1, p.cand_caps.moe_s1, BaseApi.moeS1Bundle(pack).fn_name_z);
        const s2_fn = pickFn(uc_s2, p.cand_caps.moe_s2, BaseApi.moeS2BundleFor(pack, p.base_use_mid_in_s2).fn_name_z);

        const l1_g = pickGrid(uc_l1, p.cand_caps.hc_l1, .{ 132, 1, 1 });
        const l1_t = pickTg(uc_l1, p.cand_caps.hc_l1, .{ 256, 1, 1 });
        const l2_g = pickGrid(uc_l2, p.cand_caps.hc_l2, .{ 128, 1, 1 });
        const l2_t = pickTg(uc_l2, p.cand_caps.hc_l2, .{ 256, 1, 1 });
        const ab_g = pickGrid(uc_ab, p.cand_caps.gdn_ab, if (pack.isHint8Trunk()) .{ 4, 1, 1 } else .{ 5, 1, 1 });
        const ab_t = pickTg(uc_ab, p.cand_caps.gdn_ab, .{ 256, 1, 1 });
        const in_g = pickGrid(uc_in, p.cand_caps.gdn_in, if (pack.isHint8Trunk()) .{ 768, 1, 1 } else .{ 1536, 1, 1 });
        const in_t = pickTg(uc_in, p.cand_caps.gdn_in, .{ 32, 4, 1 });
        const out_g = pickGrid(uc_out, p.cand_caps.gdn_out, .{ 256, 1, 1 });
        const out_t = pickTg(uc_out, p.cand_caps.gdn_out, .{ 32, 4, 1 });
        const qk_g = pickGrid(uc_qk, p.cand_caps.qkvi, .{ 1232, 1, 1 });
        const qk_t = pickTg(uc_qk, p.cand_caps.qkvi, .{ 32, 4, 1 });
        const op_g = pickGrid(uc_op, p.cand_caps.o_proj, .{ 256, 1, 1 });
        const op_t = pickTg(uc_op, p.cand_caps.o_proj, .{ 32, 4, 1 });
        const s1_g = pickGrid(uc_s1, p.cand_caps.moe_s1, .{ 1, 256, 9 });
        const s1_t = pickTg(uc_s1, p.cand_caps.moe_s1, .{ 32, 2, 1 });
        const s2_g = pickGrid(uc_s2, p.cand_caps.moe_s2, .{ 1, 256, 1 });
        const s2_t = pickTg(uc_s2, p.cand_caps.moe_s2, .{ 32, 8, 1 });

        var exp_buf: [80]ExpectedLaunch = undefined;
        var n_exp: usize = 0;
        const push = struct {
            fn add(buf: *[80]ExpectedLaunch, n: *usize, name: []const u8, grid: [3]u32, tg: [3]u32, bar: bool) void {
                buf[n.*] = .{ .fn_name = name, .grid = grid, .tg = tg, .barrier_before = bar };
                n.* += 1;
            }
        }.add;

        const n_splits: u32 = if (is_cand) p.cand_dec_plan.n_splits else p.dec_plan.n_splits;
        for (0..n_check) |li| {
            push(&exp_buf, &n_exp, l1_fn, l1_g, l1_t, true);
            push(&exp_buf, &n_exp, l2_fn, l2_g, l2_t, true);
            if (!p.plan.is_full_attn[li]) {
                if (pack.isHint8Trunk()) {
                    const use_ab_first = if (is_cand) p.cand_ab_first else p.base_ab_first;
                    if (use_ab_first) {
                        push(&exp_buf, &n_exp, ab_fn, ab_g, ab_t, true);
                        push(&exp_buf, &n_exp, in_fn, in_g, in_t, false);
                    } else {
                        push(&exp_buf, &n_exp, in_fn, in_g, in_t, true);
                        push(&exp_buf, &n_exp, ab_fn, ab_g, ab_t, false);
                    }
                } else {
                    const use_rot_first = if (is_cand) p.cand_rot_first else p.base_rot_first;
                    if (use_rot_first) {
                        const ab_only_fn = if (is_cand) CandApi.gdnAbBundle(.hint8).fn_name_z else BaseApi.gdnAbBundle(.hint8).fn_name_z;
                        const ab_only_tg: [3]u32 = .{ if (is_cand) CandApi.gdnAbOnlyTgX() else BaseApi.gdnAbOnlyTgX(), 1, 1 };
                        push(&exp_buf, &n_exp, ab_fn, .{ 1, 1, 1 }, ab_t, true);
                        push(&exp_buf, &n_exp, ab_only_fn, .{ 4, 1, 1 }, ab_only_tg, true);
                        push(&exp_buf, &n_exp, in_fn, in_g, in_t, false);
                    } else {
                        push(&exp_buf, &n_exp, ab_fn, ab_g, ab_t, true);
                        push(&exp_buf, &n_exp, in_fn, in_g, in_t, true);
                    }
                }
                if (p.cfg.use_gdn_1disp) {
                    push(&exp_buf, &n_exp, BaseApi.gdnStepBundleA(p.cfg).fn_name_z, .{ 1, 16, 1 }, .{ 32, 32, 1 }, true);
                } else {
                    push(&exp_buf, &n_exp, BaseApi.gdnStepBundleA(p.cfg).fn_name_z, .{ 4, 32, 1 }, .{ 32, 8, 1 }, true);
                    push(&exp_buf, &n_exp, BaseApi.gdnStepBundleB().fn_name_z, .{ 16, 1, 1 }, .{ 32, 1, 1 }, true);
                }
                push(&exp_buf, &n_exp, out_fn, out_g, out_t, true);
            } else {
                push(&exp_buf, &n_exp, p.base_rot_bundle.fn_name_z, .{ 2, 1, 1 }, .{ 128, 1, 1 }, true);
                push(&exp_buf, &n_exp, qk_fn, qk_g, qk_t, true);
                push(&exp_buf, &n_exp, BaseApi.qsaPrepBundle().fn_name_z, .{ 25, 1, 1 }, .{ 64, 1, 1 }, true);
                push(&exp_buf, &n_exp, BaseApi.qsaScoreBundle().fn_name_z, .{ (pc.NB_HIST + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, true);
                push(&exp_buf, &n_exp, BaseApi.qsaSelectBundle().fn_name_z, .{ 1, 1, 1 }, .{ 512, 1, 1 }, true);
                push(&exp_buf, &n_exp, BaseApi.qsaPartsBundle().fn_name_z, .{ n_splits, pc.ATTN_HKV, 1 }, .{ 256, 1, 1 }, true);
                push(&exp_buf, &n_exp, BaseApi.qsaMergeBundle().fn_name_z, .{ pc.ATTN_HQ, 1, 1 }, .{ 256, 1, 1 }, true);
                push(&exp_buf, &n_exp, op_fn, op_g, op_t, true);
            }
            push(&exp_buf, &n_exp, l1_fn, l1_g, l1_t, true);
            push(&exp_buf, &n_exp, l2_fn, l2_g, l2_t, true);
            push(&exp_buf, &n_exp, BaseApi.routerBundle().fn_name_z, .{ 265, 1, 1 }, .{ 32, 1, 1 }, true);
            push(&exp_buf, &n_exp, s1_fn, s1_g, s1_t, true);
            if (!arm_mid_fused) {
                push(&exp_buf, &n_exp, BaseApi.moeMidBundle().fn_name_z, .{ 2, 9, 1 }, .{ 32, 1, 1 }, true);
            }
            push(&exp_buf, &n_exp, s2_fn, s2_g, s2_t, true);
        }

        const exp = exp_buf[0..n_exp];
        if (rg.cmdCount() != exp.len) {
            std.debug.print("[LAYER-JUDGE-LAUNCHES] MISMATCH count: got {d}, expected {d}\n", .{ rg.cmdCount(), exp.len });
            return error.LaunchCountMismatch;
        }
        for (exp, 0..) |want, i| {
            const cmd = rg.cmdSummary(i).?;
            const want_bar = if (i == 0) false else want.barrier_before;
            const want_id = qs.op_contract.kernelId(want.fn_name);
            if (cmd.kernel_id != want_id or
                !std.mem.eql(u32, &cmd.grid, &want.grid) or
                !std.mem.eql(u32, &cmd.tg, &want.tg) or
                cmd.barrier_before != want_bar)
            {
                std.debug.print(
                    "[LAYER-JUDGE-LAUNCHES] MISMATCH step={d} want={s} grid={any} tg={any} bar={} | got kid={x} grid={any} tg={any} bar={}\n",
                    .{ i, want.fn_name, want.grid, want.tg, want_bar, cmd.kernel_id, cmd.grid, cmd.tg, cmd.barrier_before },
                );
                return error.LaunchSpecMismatch;
            }
        }
        return exp.len;
    }

    fn countDifferentExperts(a: []const u32, b: []const u32) usize {
        var diff: usize = 0;
        for (a) |ex| {
            var found = false;
            for (b) |ey| if (ex == ey) {
                found = true;
                break;
            };
            if (!found) diff += 1;
        }
        return diff;
    }

    /// Proves that consecutive command buffers genuinely route to different experts in BOTH the
    /// full 40-layer chain (via rotating `h_inits[slot]`) and `alone` (via `alone_r_logits[slot][li]`).
    fn verifyExpertDiversity(p: *Bench) !void {
        var full_picks: [4][pc.TOPK]u32 = undefined;
        for (0..4) |slot| {
            try p.runLayerSlot(.base, 1, slot);
            const inds = p.inds.hostSlice(u32).?;
            for (0..pc.TOPK) |k| {
                const ex = inds[k];
                if (ex >= pc.E_DIM) return error.InvalidRoutedExpertId;
                for (0..k) |j| if (full_picks[slot][j] == ex) return error.DuplicateRoutedExpertId;
                full_picks[slot][k] = ex;
            }
        }
        var min_full_diff: usize = pc.TOPK;
        for (0..3) |s| {
            const d = countDifferentExperts(&full_picks[s], &full_picks[s + 1]);
            if (d < min_full_diff) min_full_diff = d;
        }
        if (min_full_diff < 4) return error.InsufficientFullCbExpertDiversity;

        var min_alone_cb_diff: usize = pc.TOPK;
        var alone_gpu_picks: [4][pc.TOPK]u32 = undefined;
        for (0..4) |slot| {
            var cb = try p.ctx.beginCommandBuffer(true);
            var enc = try cb.beginComputeConcurrent();
            try p.encodeOneRole(&enc, .base, .moe_s1, &p.layers[0], p.h_inits[slot], p.h_b, p.br_inits[slot], p.inj_inits[slot], p.inj_b, 0, p.alone_r_logits[slot][0], p.inds, p.scores);
            enc.end();
            _ = try cb.commitAndWait();
            const inds = p.inds.hostSlice(u32).?;
            for (0..pc.TOPK) |k| {
                const ex = inds[k];
                if (ex >= pc.E_DIM) return error.InvalidRoutedExpertId;
                alone_gpu_picks[slot][k] = ex;
            }
            if (countDifferentExperts(&alone_gpu_picks[slot], p.alone_inds[slot][0].hostSlice(u32).?) != 0) {
                return error.AloneRouterMismatch;
            }
        }
        for (0..3) |s| {
            const d = countDifferentExperts(&alone_gpu_picks[s], &alone_gpu_picks[s + 1]);
            if (d < min_alone_cb_diff) min_alone_cb_diff = d;
        }
        var min_alone_layer_diff: usize = pc.TOPK;
        for (0..@min(p.plan.n_layers - 1, 7)) |li| {
            const d = countDifferentExperts(p.alone_inds[0][li].hostSlice(u32).?, p.alone_inds[0][li + 1].hostSlice(u32).?);
            if (d < min_alone_layer_diff) min_alone_layer_diff = d;
        }
        if (min_alone_cb_diff < 4 or min_alone_layer_diff < 4) return error.InsufficientAloneExpertDiversity;

        std.debug.print(
            "[LAYER-JUDGE-DIVERSITY] mode=full pack={s} src={s} layers={d} (gdn={d} attn={d}) moe_banks={d} cb_slots={d} min_full_cb_diff={d}/8 min_alone_cb_diff={d}/8 min_alone_layer_diff={d}/8 PASS\n",
            .{ p.cfg.pack.name(), @tagName(p.plan.source), p.plan.n_layers, p.plan.n_gdn, p.plan.n_attn, p.plan.n_layers, pc.N_CB_SLOTS, min_full_diff, min_alone_cb_diff, min_alone_layer_diff },
        );
    }

    fn subLayerBase(p: *Bench, n: usize) !void {
        try p.runLayerBatch(.base, n);
    }
    fn subLayerCopy(p: *Bench, n: usize) !void {
        try p.runLayerBatch(.copy, n);
    }
    fn subLayerCand(p: *Bench, n: usize) !void {
        try p.runLayerBatch(.cand, n);
    }
    fn subAloneBase(p: *Bench, n: usize) !void {
        try p.runAloneBatch(.base, n);
    }
    fn subAloneCopy(p: *Bench, n: usize) !void {
        try p.runAloneBatch(.copy, n);
    }
    fn subAloneCand(p: *Bench, n: usize) !void {
        try p.runAloneBatch(.cand, n);
    }

    fn setup(allocator: std.mem.Allocator, io: std.Io, cfg: JudgeConfig) !Bench {
        const plan = try ServedLayerPlan.load(allocator, io, cfg.pack);
        std.debug.print(
            "[LAYER-JUDGE-PLAN] mode=full pack={s} judge_rev={s} src={s} layers={d} (gdn={d} attn={d}) moe_banks={d} cb_slots={d} total_MiB={d} host_ram_GiB={d:.1}\n",
            .{
                cfg.pack.name(),
                pc.JUDGE_SRC_REV,
                @tagName(plan.source),
                plan.n_layers,
                plan.n_gdn,
                plan.n_attn,
                plan.n_layers,
                pc.N_CB_SLOTS,
                plan.totalArenaBytes() / (1024 * 1024),
                @as(f64, @floatFromInt(plan.host_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );

        const ctx = try allocator.create(qs.Context);
        errdefer allocator.destroy(ctx);
        ctx.* = try qs.Context.init(allocator);
        errdefer ctx.deinit();

        const scratch_arena = try allocator.create(qs.Arena);
        errdefer allocator.destroy(scratch_arena);
        scratch_arena.* = try ctx.createArena(64 * 1024 * 1024);
        errdefer scratch_arena.deinit();

        const pc_shared = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_shared);
        pc_shared.* = qs.PipelineCache.init(allocator);
        const pc_base = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_base);
        pc_base.* = qs.PipelineCache.init(allocator);
        const pc_copy = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_copy);
        pc_copy.* = qs.PipelineCache.init(allocator);
        const pc_cand = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_cand);
        pc_cand.* = qs.PipelineCache.init(allocator);

        const mid_unfused = pc.envFlag("JUDGE_MID_UNFUSED");
        const base_mid = !mid_unfused and BaseApi.supportsMidInS2(cfg.pack);
        const cand_mid = !mid_unfused and CandApi.supportsMidInS2(cfg.pack);
        const base_rf = BaseApi.supportsRotFirstM1(cfg.pack);
        const cand_rf = CandApi.supportsRotFirstM1(cfg.pack);

        var b: Bench = .{
            .allocator = allocator,
            .cfg = cfg,
            .plan = plan,
            .replaced = .{},
            .identical_fallback = false,
            .base_use_mid_in_s2 = base_mid,
            .cand_use_mid_in_s2 = cand_mid,
            .base_rot_first = base_rf,
            .cand_rot_first = cand_rf,
            .ctx = ctx,
            .scratch_arena = scratch_arena,
            .pc_shared = pc_shared,
            .pc_base = pc_base,
            .pc_copy = pc_copy,
            .pc_cand = pc_cand,
        };
        errdefer b.deinitLayerArenas();
        try b.initWeightsAndScratch();
        b.base_rot_bundle = try BaseApi.captureHint8RotBundle(allocator, b.mixed, b.x_rot);
        b.cand_rot_bundle = try CandApi.captureHint8RotBundle(allocator, b.mixed, b.x_rot);
        if (cfg.pack.isHint8Trunk()) {
            const gw = &b.layers[b.first_gdn_idx].body.gdn;
            b.base_ab_first = try BaseApi.detectGdnAbFirst(allocator, b.mixed, gw.qkvz_w, gw.qkvz_s, gw.w_ab, b.qkvz, b.a_out, b.b_out);
            b.cand_ab_first = try CandApi.detectGdnAbFirst(allocator, b.mixed, gw.qkvz_w, gw.qkvz_s, gw.w_ab, b.qkvz, b.a_out, b.b_out);
        }
        b.base_caps = try b.captureTreeCaps(BaseApi, base_mid);
        b.cand_caps = try b.captureTreeCaps(CandApi, cand_mid);
        const det = try b.detectReplacedRoles();
        b.replaced = det.set;
        b.identical_fallback = det.identical_fallback;
        return b;
    }

    fn deinitLayerArenas(p: *Bench) void {
        var i = p.n_layer_arenas;
        while (i > 0) {
            i -= 1;
            p.layer_arenas[i].deinit();
        }
        p.n_layer_arenas = 0;
    }

    fn deinit(p: *Bench) void {
        for (p.owned_msls.items) |s| p.allocator.free(s);
        p.owned_msls.deinit(p.allocator);
        p.pc_cand.deinit();
        p.pc_copy.deinit();
        p.pc_base.deinit();
        p.pc_shared.deinit();
        p.allocator.destroy(p.pc_cand);
        p.allocator.destroy(p.pc_copy);
        p.allocator.destroy(p.pc_base);
        p.allocator.destroy(p.pc_shared);
        p.deinitLayerArenas();
        p.scratch_arena.deinit();
        p.allocator.destroy(p.scratch_arena);
        p.ctx.deinit();
        p.allocator.destroy(p.ctx);
    }

    fn fullOutputs(p: *const Bench) [7]mb.ParityBuffer {
        const lg = &p.layers[p.last_gdn_idx].body.gdn;
        return .{
            .{ .name = "h_a", .bytes = pc.bytes(p.h_a) },
            .{ .name = "br_out", .bytes = pc.bytes(p.br_out) },
            .{ .name = "inj_a", .bytes = pc.bytes(p.inj_a) },
            .{ .name = "last_gdn_conv_out", .bytes = pc.bytes(lg.conv_out) },
            .{ .name = "last_gdn_state_out", .bytes = pc.bytes(lg.state_out) },
            .{ .name = "last_attn_ok_raw", .bytes = pc.bytes(p.ok_raw) },
            .{ .name = "last_attn_oq_idx", .bytes = pc.bytes(p.oq_idx) },
        };
    }

    fn singleLayerOutputs(p: *const Bench) [5]mb.ParityBuffer {
        const fg = &p.layers[p.first_gdn_idx].body.gdn;
        return .{
            .{ .name = "h_a", .bytes = pc.bytes(p.h_a) },
            .{ .name = "br_out", .bytes = pc.bytes(p.br_out) },
            .{ .name = "inj_a", .bytes = pc.bytes(p.inj_a) },
            .{ .name = "gdn0_conv_out", .bytes = pc.bytes(fg.conv_out) },
            .{ .name = "gdn0_state_out", .bytes = pc.bytes(fg.state_out) },
        };
    }
};

pub fn runCodeSize() !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, io, cfg);
    defer b.deinit();

    var dev_buf: [128]u8 = undefined;
    const dev_name = cs.deviceName(&dev_buf);
    std.debug.print(
        "\n[LAYER-JUDGE-CODESIZE] mode=full pack={s} layers={d} (gdn={d} attn={d}) gdn_1disp={d} mid_in_s2={d}->{d} device=\"{s}\"\n",
        .{ cfg.pack.name(), b.plan.n_layers, b.plan.n_gdn, b.plan.n_attn, @intFromBool(cfg.use_gdn_1disp), @intFromBool(b.base_use_mid_in_s2), @intFromBool(b.cand_use_mid_in_s2), dev_name },
    );
    std.debug.print("  {s:<12} {s:<58} {s:>8} {s:>8} {s:>8} {s:>6} {s}\n", .{
        "role", "kernel", "base_B", "cand_B", "delta_B", "maxTG", "status",
    });

    const Entry = struct {
        label: []const u8,
        base_b: ?qs.KernelBundle,
        cand_b: ?qs.KernelBundle,
        base_fc: ?qs.FnConstants,
        cand_fc: ?qs.FnConstants,
        base_grid: ?[3]u32 = null,
        cand_grid: ?[3]u32 = null,
        base_tg: ?[3]u32 = null,
        cand_tg: ?[3]u32 = null,
    };
    const optFc = struct {
        fn f(fc: qs.FnConstants) ?qs.FnConstants {
            return if (fc.len > 0) fc else null;
        }
    }.f;

    var entries: [22]Entry = undefined;
    var n_entries: usize = 0;
    entries[n_entries] = .{ .label = "hc_l1", .base_b = b.base_caps.hc_l1.bundle, .cand_b = b.cand_caps.hc_l1.bundle, .base_fc = optFc(b.base_caps.hc_l1.fc), .cand_fc = optFc(b.cand_caps.hc_l1.fc), .base_grid = b.base_caps.hc_l1.grid, .cand_grid = b.cand_caps.hc_l1.grid, .base_tg = b.base_caps.hc_l1.tg, .cand_tg = b.cand_caps.hc_l1.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "hc_l2", .base_b = b.base_caps.hc_l2.bundle, .cand_b = b.cand_caps.hc_l2.bundle, .base_fc = optFc(b.base_caps.hc_l2.fc), .cand_fc = optFc(b.cand_caps.hc_l2.fc), .base_grid = b.base_caps.hc_l2.grid, .cand_grid = b.cand_caps.hc_l2.grid, .base_tg = b.base_caps.hc_l2.tg, .cand_tg = b.cand_caps.hc_l2.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "gdn_ab", .base_b = b.base_caps.gdn_ab.bundle, .cand_b = b.cand_caps.gdn_ab.bundle, .base_fc = optFc(b.base_caps.gdn_ab.fc), .cand_fc = optFc(b.cand_caps.gdn_ab.fc), .base_grid = if (b.base_rot_first) .{ 1, 1, 1 } else b.base_caps.gdn_ab.grid, .cand_grid = if (b.cand_rot_first) .{ 1, 1, 1 } else b.cand_caps.gdn_ab.grid, .base_tg = b.base_caps.gdn_ab.tg, .cand_tg = b.cand_caps.gdn_ab.tg };
    n_entries += 1;
    if (b.base_rot_first or b.cand_rot_first) {
        entries[n_entries] = .{ .label = "gdn_ab_only", .base_b = if (b.base_rot_first) BaseApi.gdnAbBundle(.hint8) else null, .cand_b = if (b.cand_rot_first) CandApi.gdnAbBundle(.hint8) else null, .base_fc = null, .cand_fc = null };
        n_entries += 1;
    }
    entries[n_entries] = .{ .label = "gdn_in", .base_b = b.base_caps.gdn_in.bundle, .cand_b = b.cand_caps.gdn_in.bundle, .base_fc = optFc(b.base_caps.gdn_in.fc), .cand_fc = optFc(b.cand_caps.gdn_in.fc), .base_grid = b.base_caps.gdn_in.grid, .cand_grid = b.cand_caps.gdn_in.grid, .base_tg = b.base_caps.gdn_in.tg, .cand_tg = b.cand_caps.gdn_in.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "gdn_step", .base_b = BaseApi.gdnStepBundleA(cfg), .cand_b = CandApi.gdnStepBundleA(cfg), .base_fc = try BaseApi.fcGdnStepA(cfg), .cand_fc = try CandApi.fcGdnStepA(cfg) };
    n_entries += 1;
    if (!cfg.use_gdn_1disp) {
        entries[n_entries] = .{ .label = "gdn_ng", .base_b = BaseApi.gdnStepBundleB(), .cand_b = CandApi.gdnStepBundleB(), .base_fc = try BaseApi.fcGdnStepB(), .cand_fc = try CandApi.fcGdnStepB() };
        n_entries += 1;
    }
    entries[n_entries] = .{ .label = "gdn_out", .base_b = b.base_caps.gdn_out.bundle, .cand_b = b.cand_caps.gdn_out.bundle, .base_fc = optFc(b.base_caps.gdn_out.fc), .cand_fc = optFc(b.cand_caps.gdn_out.fc), .base_grid = b.base_caps.gdn_out.grid, .cand_grid = b.cand_caps.gdn_out.grid, .base_tg = b.base_caps.gdn_out.tg, .cand_tg = b.cand_caps.gdn_out.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "attn_rot", .base_b = b.base_rot_bundle, .cand_b = b.cand_rot_bundle, .base_fc = null, .cand_fc = null };
    n_entries += 1;
    entries[n_entries] = .{ .label = "qkvi", .base_b = b.base_caps.qkvi.bundle, .cand_b = b.cand_caps.qkvi.bundle, .base_fc = optFc(b.base_caps.qkvi.fc), .cand_fc = optFc(b.cand_caps.qkvi.fc), .base_grid = b.base_caps.qkvi.grid, .cand_grid = b.cand_caps.qkvi.grid, .base_tg = b.base_caps.qkvi.tg, .cand_tg = b.cand_caps.qkvi.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "qsa_prep", .base_b = BaseApi.qsaPrepBundle(), .cand_b = CandApi.qsaPrepBundle(), .base_fc = null, .cand_fc = null };
    n_entries += 1;
    entries[n_entries] = .{ .label = "qsa_score", .base_b = BaseApi.qsaScoreBundle(), .cand_b = CandApi.qsaScoreBundle(), .base_fc = null, .cand_fc = null };
    n_entries += 1;
    entries[n_entries] = .{ .label = "qsa_select", .base_b = BaseApi.qsaSelectBundle(), .cand_b = CandApi.qsaSelectBundle(), .base_fc = try BaseApi.fcQsaSelect(), .cand_fc = try CandApi.fcQsaSelect() };
    n_entries += 1;
    entries[n_entries] = .{ .label = "qsa_parts", .base_b = BaseApi.qsaPartsBundle(), .cand_b = CandApi.qsaPartsBundle(), .base_fc = try BaseApi.fcQsaParts(b.dec_plan), .cand_fc = try CandApi.fcQsaParts(b.cand_dec_plan) };
    n_entries += 1;
    entries[n_entries] = .{ .label = "qsa_merge", .base_b = BaseApi.qsaMergeBundle(), .cand_b = CandApi.qsaMergeBundle(), .base_fc = try BaseApi.fcQsaMerge(b.dec_plan), .cand_fc = try CandApi.fcQsaMerge(b.cand_dec_plan) };
    n_entries += 1;
    entries[n_entries] = .{ .label = "o_proj", .base_b = b.base_caps.o_proj.bundle, .cand_b = b.cand_caps.o_proj.bundle, .base_fc = optFc(b.base_caps.o_proj.fc), .cand_fc = optFc(b.cand_caps.o_proj.fc), .base_grid = b.base_caps.o_proj.grid, .cand_grid = b.cand_caps.o_proj.grid, .base_tg = b.base_caps.o_proj.tg, .cand_tg = b.cand_caps.o_proj.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "router", .base_b = BaseApi.routerBundle(), .cand_b = CandApi.routerBundle(), .base_fc = null, .cand_fc = null };
    n_entries += 1;
    entries[n_entries] = .{ .label = "moe_s1", .base_b = b.base_caps.moe_s1.bundle, .cand_b = b.cand_caps.moe_s1.bundle, .base_fc = optFc(b.base_caps.moe_s1.fc), .cand_fc = optFc(b.cand_caps.moe_s1.fc), .base_grid = b.base_caps.moe_s1.grid, .cand_grid = b.cand_caps.moe_s1.grid, .base_tg = b.base_caps.moe_s1.tg, .cand_tg = b.cand_caps.moe_s1.tg };
    n_entries += 1;
    if (!b.base_use_mid_in_s2) {
        entries[n_entries] = .{ .label = "moe_mid", .base_b = BaseApi.moeMidBundle(), .cand_b = if (b.cand_use_mid_in_s2) null else CandApi.moeMidBundle(), .base_fc = try BaseApi.fcMoeMid(), .cand_fc = if (b.cand_use_mid_in_s2) null else try CandApi.fcMoeMid() };
        n_entries += 1;
    }
    entries[n_entries] = .{ .label = "moe_s2", .base_b = b.base_caps.moe_s2.bundle, .cand_b = b.cand_caps.moe_s2.bundle, .base_fc = optFc(b.base_caps.moe_s2.fc), .cand_fc = optFc(b.cand_caps.moe_s2.fc), .base_grid = b.base_caps.moe_s2.grid, .cand_grid = b.cand_caps.moe_s2.grid, .base_tg = b.base_caps.moe_s2.tg, .cand_tg = b.cand_caps.moe_s2.tg };
    n_entries += 1;

    var total_base: u64 = 0;
    var total_cand: u64 = 0;
    var changed_count: usize = 0;
    for (entries[0..n_entries]) |e| {
        if (e.base_b == null) {
            const cb = e.cand_b.?;
            const sc = try cs.measureBundle(allocator, io, cb, if (e.cand_fc) |*f| f else null);
            total_cand += sc.text_bytes;
            changed_count += 1;
            var dbuf: [24]u8 = undefined;
            const dstr = try std.fmt.bufPrint(&dbuf, "+{d}", .{sc.text_bytes});
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} ADDED\n", .{ e.label, cb.fn_name_z, @as(u64, 0), sc.text_bytes, dstr, sc.max_tg_threads });
            continue;
        }
        const bb = e.base_b.?;
        const sb = try cs.measureBundle(allocator, io, bb, if (e.base_fc) |*f| f else null);
        if (e.cand_b == null) {
            total_base += sb.text_bytes;
            changed_count += 1;
            const delta: i64 = -@as(i64, @intCast(sb.text_bytes));
            var dbuf: [24]u8 = undefined;
            const dstr = try std.fmt.bufPrint(&dbuf, "{d}", .{delta});
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} REMOVED\n", .{ e.label, bb.fn_name_z, sb.text_bytes, @as(u64, 0), dstr, @as(u32, 0) });
            continue;
        }
        const cb = e.cand_b.?;
        const same_src = pc.bundlesEqual(bb, cb) and
            ((e.base_fc == null and e.cand_fc == null) or
                (e.base_fc != null and e.cand_fc != null and pc.fcEqual(e.base_fc.?, e.cand_fc.?)));
        const geom_changed = (e.base_grid != null and e.cand_grid != null and
            (!std.mem.eql(u32, &e.base_grid.?, &e.cand_grid.?) or !std.mem.eql(u32, &e.base_tg.?, &e.cand_tg.?)));
        const sc = if (same_src) sb else try cs.measureBundle(allocator, io, cb, if (e.cand_fc) |*f| f else null);
        total_base += sb.text_bytes;
        total_cand += sc.text_bytes;
        const delta: i64 = @as(i64, @intCast(sc.text_bytes)) - @as(i64, @intCast(sb.text_bytes));
        const status: []const u8 = if (same_src and !geom_changed) "same" else blk: {
            changed_count += 1;
            break :blk if (delta < 0) "SMALLER" else if (delta > 0) "LARGER" else "CHANGED_EQ";
        };
        var dbuf: [24]u8 = undefined;
        const dstr = if (delta >= 0) try std.fmt.bufPrint(&dbuf, "+{d}", .{delta}) else try std.fmt.bufPrint(&dbuf, "{d}", .{delta});
        if (geom_changed) {
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} {s} grid=({d},{d},{d})->({d},{d},{d}) tg=({d},{d},{d})->({d},{d},{d})\n", .{
                e.label,          cb.fn_name_z,     sb.text_bytes,    sc.text_bytes,    dstr,             sc.max_tg_threads, status,
                e.base_grid.?[0], e.base_grid.?[1], e.base_grid.?[2], e.cand_grid.?[0], e.cand_grid.?[1], e.cand_grid.?[2],  e.base_tg.?[0],
                e.base_tg.?[1],   e.base_tg.?[2],   e.cand_tg.?[0],   e.cand_tg.?[1],   e.cand_tg.?[2],
            });
        } else {
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} {s}\n", .{ e.label, cb.fn_name_z, sb.text_bytes, sc.text_bytes, dstr, sc.max_tg_threads, status });
        }
    }

    const total_delta: i64 = @as(i64, @intCast(total_cand)) - @as(i64, @intCast(total_base));
    const pct: f64 = if (total_base > 0) (@as(f64, @floatFromInt(total_delta)) * 100.0) / @as(f64, @floatFromInt(total_base)) else 0.0;
    const d_sgn: []const u8 = if (total_delta >= 0) "+" else "";
    const p_sgn: []const u8 = if (pct >= 0.0) "+" else "";
    std.debug.print(
        "[LAYER-JUDGE-CODESIZE-TOTAL] mode=full pack={s} pipelines={d} changed={d} base_B={d} cand_B={d} delta_B={s}{d} delta_pct={s}{d:.2}%\n",
        .{ cfg.pack.name(), n_entries, changed_count, total_base, total_cand, d_sgn, total_delta, p_sgn, pct },
    );
}

pub fn runBits() !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, io, cfg);
    defer b.deinit();

    try b.prewarmShared();
    try b.makeBase();
    try b.makeCopy();
    try b.makeCand();

    const outs = b.fullOutputs();
    for (outs) |o| @memset(o.bytes, 0xAA);
    try b.runLayerSlot(.base, b.plan.n_layers, 0);
    for (outs[0..3]) |o| try pc.expectFiniteNonZeroBf16(o.bytes);

    var refs: [outs.len][]u8 = undefined;
    var alloc_cnt: usize = 0;
    defer {
        for (refs[0..alloc_cnt]) |r| allocator.free(r);
    }
    var total_bytes: usize = 0;
    for (outs, 0..) |o, i| {
        refs[i] = try allocator.dupe(u8, o.bytes);
        alloc_cnt = i + 1;
        total_bytes += o.bytes.len;
    }

    inline for ([_]struct { arm: ArmKind, sentinel: u8 }{
        .{ .arm = .copy, .sentinel = 0x55 },
        .{ .arm = .cand, .sentinel = 0x3C },
    }) |entry| {
        for (outs) |o| @memset(o.bytes, entry.sentinel);
        try b.runLayerSlot(entry.arm, b.plan.n_layers, 0);
        for (outs, 0..) |o, i| {
            try std.testing.expectEqualSlices(u8, refs[i], o.bytes);
        }
    }

    var rbuf: [192]u8 = undefined;
    std.debug.print(
        "[LAYER-JUDGE-BITS] mode=full pack={s} roles={s} 3 arms (base, copy, cand; {d} chained layers, {d} gdn + {d} attn, {d} moe_banks), {d} bytes checked, 0 differ\n",
        .{ cfg.pack.name(), b.replaced.formatList(&rbuf), b.plan.n_layers, b.plan.n_gdn, b.plan.n_attn, b.plan.n_layers, total_bytes },
    );
}

pub fn runControl() !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, io, cfg);
    defer b.deinit();

    try b.prewarmShared();
    const c0 = b.ctx.dev.runtimeCompileCount();

    try b.makeBase();
    const c1 = b.ctx.dev.runtimeCompileCount();
    try b.makeCopy();
    const c2 = b.ctx.dev.runtimeCompileCount();
    try b.makeCand();
    const c3 = b.ctx.dev.runtimeCompileCount();
    try std.testing.expect(c1 > c0 and c2 > c1 and c3 > c2);
    try std.testing.expectEqual(c1 - c0, c2 - c1);

    const n_launches_base = try b.verifyServedLaunchList(.base);
    const n_launches_cand = try b.verifyServedLaunchList(.cand);
    const n_check = @min(b.plan.n_layers, pc.SERVED_FULL_ATTN_INTERVAL);
    var n_check_gdn: usize = 0;
    for (0..n_check) |li| if (!b.plan.is_full_attn[li]) {
        n_check_gdn += 1;
    };
    const want_cand = n_launches_base +
        n_check_gdn * @as(usize, @intFromBool(!b.base_rot_first and b.cand_rot_first)) -
        n_check * @as(usize, @intFromBool(!b.base_use_mid_in_s2 and b.cand_use_mid_in_s2));
    try std.testing.expectEqual(want_cand, n_launches_cand);

    try b.verifyExpertDiversity();

    try b.runLayerSlot(.base, b.plan.n_layers, 0);
    try b.runLayerSlot(.copy, b.plan.n_layers, 1);
    try b.runLayerSlot(.cand, b.plan.n_layers, 2);
    if (cfg.run_solo) {
        try b.runAloneBatch(.base, b.plan.n_layers);
        try b.runAloneBatch(.cand, b.plan.n_layers);
    }

    const rt_jit = b.ctx.dev.runtimeCompileCount() - c3;
    try std.testing.expectEqual(@as(u64, 0), rt_jit);

    var rbuf: [192]u8 = undefined;
    std.debug.print(
        "[LAYER-JUDGE-LAUNCHES] mode=full pack={s} matched {d} base / {d} cand internal-table launches+grids+tgs+waits across 4-layer cycle\n",
        .{ cfg.pack.name(), n_launches_base, n_launches_cand },
    );
    std.debug.print(
        "[LAYER-JUDGE-CONTROL] mode=full pack={s} judge_rev={s} roles={s} disjoint MSL+PSOs (shared={d} base={d} copy={d} cand={d}), rt_jit=0\n",
        .{ cfg.pack.name(), pc.JUDGE_SRC_REV, b.replaced.formatList(&rbuf), c0, c1 - c0, c2 - c1, c3 - c2 },
    );
}

pub fn runPaired() !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try JudgeConfig.fromEnv();
    if (!mb.init()) return error.NoMetalGpuTimestamps;

    var b = try Bench.setup(allocator, io, cfg);
    defer b.deinit();

    try b.prewarmShared();

    var gate: mb.PairedGate = .{};
    try gate.build(&b, &.{
        .{ .name = "base", .make = Bench.makeBase },
        .{ .name = "copy", .make = Bench.makeCopy },
        .{ .name = "cand", .make = Bench.makeCand },
    });

    var p_outs = b.singleLayerOutputs();
    if (pc.envFlag("JUDGE_BUILD_ONLY")) {
        const jit0 = b.ctx.dev.runtimeCompileCount();
        const Sub = struct {
            fn oneBase(c: *Bench) anyerror!void {
                try c.subLayerBase(1);
            }
            fn oneCopy(c: *Bench) anyerror!void {
                try c.subLayerCopy(1);
            }
            fn oneCand(c: *Bench) anyerror!void {
                try c.subLayerCand(1);
            }
        };
        try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Sub.oneCopy, &p_outs, "build_only_full_ctrl", .{});
        try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Sub.oneCand, &p_outs, "build_only_full_cand", .{});
        if (cfg.run_solo) {
            try b.runAloneBatch(.base, b.plan.n_layers);
            try b.runAloneBatch(.cand, b.plan.n_layers);
        }
        try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
        mb.count(.candidate);
        try mb.done();
        var rbuf: [192]u8 = undefined;
        std.debug.print(
            "[LAYER-JUDGE-BUILD-ONLY] mode=full pack={s} layers={d} roles={s} PairedGate.build + untimed parity OK (no timing, rt_jit=0)\n",
            .{ cfg.pack.name(), b.plan.n_layers, b.replaced.formatList(&rbuf) },
        );
        return;
    }

    // Populate realistic scratch buffers before solo timing.
    try b.runLayerSlot(.base, b.plan.n_layers, 0);

    var ctrl_buf: [64]u8 = undefined;
    var alone_ctrl_buf: [64]u8 = undefined;
    var layer_buf: [64]u8 = undefined;
    var alone_buf: [64]u8 = undefined;
    const ctrl_label = try std.fmt.bufPrint(&ctrl_buf, "base vs copy (full_{s})", .{cfg.pack.name()});
    const alone_ctrl_label = try std.fmt.bufPrint(&alone_ctrl_buf, "base vs copy (alone_full_{s})", .{cfg.pack.name()});
    const layer_label = try std.fmt.bufPrint(&layer_buf, "full_{s}_cand_vs_base", .{cfg.pack.name()});
    const alone_label = try std.fmt.bufPrint(&alone_buf, "alone_full_{s}_cand_vs_base", .{cfg.pack.name()});

    comptime std.debug.assert(pc.N_CB_SLOTS == 4 * mb.reps);

    const layer_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_500_000.0,
        .initial_batch = b.plan.n_layers,
        .max_batch = b.plan.n_layers,
        .max_noise_retries = 0,
    };
    // Fixed `initial_batch == max_batch == 2 * n_layers` avoids asymmetric `calibrateBatch` probes
    // so both arms remain in exact `cb_slot` lockstep for every timed pair while sweeping 2x all banks.
    const alone_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_500_000.0,
        .initial_batch = 2 * b.plan.n_layers,
        .max_batch = 2 * b.plan.n_layers,
        .max_noise_retries = 0,
    };

    const jit0 = b.ctx.dev.runtimeCompileCount();
    b.layer_cb_idx = .{ 0, 0, 0 };
    _ = try gate.time(allocator, .control, ctrl_label, &b, Bench.subLayerBase, Bench.subLayerCopy, &p_outs, layer_cfg);
    try std.testing.expectEqual(b.layer_cb_idx[@backingInt(ArmKind.base)] % pc.N_CB_SLOTS, b.layer_cb_idx[@backingInt(ArmKind.copy)] % pc.N_CB_SLOTS);
    b.layer_cb_idx = .{ 0, 0, 0 };
    _ = try gate.time(allocator, .pair, layer_label, &b, Bench.subLayerBase, Bench.subLayerCand, &p_outs, layer_cfg);
    try std.testing.expectEqual(b.layer_cb_idx[@backingInt(ArmKind.base)] % pc.N_CB_SLOTS, b.layer_cb_idx[@backingInt(ArmKind.cand)] % pc.N_CB_SLOTS);
    if (cfg.run_solo) {
        b.alone_cb_idx = .{ 0, 0, 0 };
        _ = try gate.time(allocator, .control, alone_ctrl_label, &b, Bench.subAloneBase, Bench.subAloneCopy, &.{}, alone_cfg);
        try std.testing.expectEqual(b.alone_cb_idx[@backingInt(ArmKind.base)] % pc.N_CB_SLOTS, b.alone_cb_idx[@backingInt(ArmKind.copy)] % pc.N_CB_SLOTS);
        b.alone_cb_idx = .{ 0, 0, 0 };
        _ = try gate.time(allocator, .pair, alone_label, &b, Bench.subAloneBase, Bench.subAloneCand, &.{}, alone_cfg);
        try std.testing.expectEqual(b.alone_cb_idx[@backingInt(ArmKind.base)] % pc.N_CB_SLOTS, b.alone_cb_idx[@backingInt(ArmKind.cand)] % pc.N_CB_SLOTS);
    }

    const expected_pairs: usize = 1 + @as(usize, @intFromBool(cfg.run_solo));
    try gate.finish(expected_pairs, "layer_judge_full");
    try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
    try mb.done();
}
