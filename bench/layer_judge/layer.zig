// SPDX-License-Identifier: Apache-2.0
//! Whole served M=1 HINT GDN+MoE layer judge (`base` vs `copy` vs `cand`) supporting all 4 served
//! HINT packs (`hint8`, `hint6`, `hint5`, `hint4`) and arbitrary replaced kernel role(s).

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const base_hc = @import("base_hc");
const base_gdn = @import("base_gdn");
const base_nax = @import("base_nax_int8");
const cand_hc = @import("cand_hc");
const cand_gdn = @import("cand_gdn");
const cand_nax = @import("cand_nax_int8");
const pc = @import("pack_config.zig");
const cs = @import("codesize.zig");

const PackId = pc.PackId;
const Role = pc.Role;
const RoleSet = pc.RoleSet;
const JudgeConfig = pc.JudgeConfig;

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

const LayerWeights = struct {
    hc: [2]HcSlot,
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
    router_ek: qs.Tensor,
    sg_w: qs.Tensor,
    sgu_w: qs.Tensor,
    sgu_ms: ?qs.Tensor,
    sgu_s: qs.Tensor,
    sdn_w: qs.Tensor,
    sdn_ms: ?qs.Tensor,
    sdn_s: qs.Tensor,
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
    router: qs.Pipeline = undefined,
    moe_s1: qs.Pipeline = undefined,
    moe_mid: qs.Pipeline = undefined,
    moe_s2: qs.Pipeline = undefined,
};

fn TreeApi(comptime hc: type, comptime gdn: type, comptime nax: type) type {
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

        fn gdnOutBundle(pack: PackId) qs.KernelBundle {
            return switch (pack) {
                .hint8, .hint8e5, .hint8e6 => pc.findBundleByFn(nax.dispatch.allServedBundles(), "qs_fus__nax_int8_gemv_i8_b256f_m1_bf16"),
                .hint6, .hint5, .hint4 => gdnInBundle(pack),
            };
        }

        fn gdnStepBundleA(cfg: JudgeConfig) qs.KernelBundle {
            if (cfg.use_gdn_1disp) return gdn.decode1DispTl1Bundle();
            return pc.findBundleByFn(gdn.gdnUnifiedAllServedBundles(), "qs_fus__gdn_step_split4_dec_bf16_tl1");
        }

        fn gdnStepBundleB() qs.KernelBundle {
            return pc.findBundleByFn(gdn.gdnUnifiedAllServedBundles(), "qs_fus__gdn_norm_gate_unified_fwht256_rot_bf16");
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

        fn fcGdnOut(pack: PackId) !qs.FnConstants {
            return if (pack.isHint8Trunk())
                nax.buildGemvFnConstants(pc.HIDDEN, pc.GDN_Z)
            else
                nax.buildHintGemvFnConstants(pc.HIDDEN, pc.GDN_Z);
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

        const GeomOverride = struct { grid: [3]u32, tg: [3]u32 };

        fn encodeGdnAbWithPso(enc: *qs.Encoder, pso: qs.Pipeline, pack: PackId, m_rows: u32, x: qs.Tensor, w_ab: qs.Tensor, x_rot: qs.Tensor, a_out: qs.Tensor, b_out: qs.Tensor) !void {
            try encodeGdnAbWithPsoGeom(enc, pso, pack, m_rows, x, w_ab, x_rot, a_out, b_out, null);
        }

        fn encodeGdnAbWithPsoGeom(enc: *qs.Encoder, pso: qs.Pipeline, pack: PackId, m_rows: u32, x: qs.Tensor, w_ab: qs.Tensor, x_rot: qs.Tensor, a_out: qs.Tensor, b_out: qs.Tensor, geom_override: ?GeomOverride) !void {
            const r = gdn.rot_and_ab;
            const p: gdn.graphs.RotAndAbParams = .{ .m_rows = m_rows };
            const grid: [3]u32 = if (geom_override) |ov| ov.grid else if (pack.isHint8Trunk())
                .{ (2 * r.SUPPORTED_HV) / 16, m_rows, 1 }
            else
                .{ 1 + (2 * r.SUPPORTED_HV) / 16, m_rows, 1 };
            const default_tg_x: u32 = if (pack.isHint8Trunk() and comptime @hasDecl(r, "AB_ONLY_TG_THREADS"))
                r.AB_ONLY_TG_THREADS
            else
                r.TG_THREADS;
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

        fn encodeGdnInWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
            try encodeGdnInWithPsoGeom(enc, pso, fc, pack, x, w_q, w_ms, w_s, y_out, null);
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
                const inlrot_bn: u32 = if (comptime @hasDecl(d, "GEMV_FAST1_BN"))
                    d.GEMV_FAST1_BN
                else if (comptime @hasDecl(nax.graphs, "GEMV_INLROT_BN"))
                    nax.graphs.GEMV_INLROT_BN
                else
                    16;
                const grid: [3]u32 = if (geom_override) |ov| ov.grid else .{ (v.dims.n + inlrot_bn - 1) / inlrot_bn, 1, 1 };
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

        fn encodeGdnOutWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
            try encodeGdnOutWithPsoGeom(enc, pso, fc, pack, x, w_q, w_ms, w_s, y_out, null);
        }

        fn encodeGdnOutWithPsoGeom(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor, geom_override: ?GeomOverride) !void {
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
                try encodeGdnInWithPsoGeom(enc, pso, fc, pack, x, w_q, w_ms, w_s, y_out, geom_override);
            }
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
            const ab_id = qs.op_contract.kernelId(gdnAbBundle(.hint8).fn_name_z);
            return first_id == ab_id;
        }

        fn verifyRotFirstM1Api(
            allocator: std.mem.Allocator,
            pack: PackId,
            x: qs.Tensor,
            w_q: qs.Tensor,
            w_ms: qs.Tensor,
            w_s: qs.Tensor,
            w_ab: qs.Tensor,
            x_rot: qs.Tensor,
            qkvz_out: qs.Tensor,
            a_out: qs.Tensor,
            b_out: qs.Tensor,
        ) !void {
            if (comptime !@hasDecl(gdn, "encodeGdnInRotFirstM1Fc")) return error.UnsupportedOperation;
            const fmt = trunkHintFmt(pack) orelse return error.UnsupportedOperation;
            const Stub = struct {
                fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
                    return .{ .raw = @ptrFromInt(0x100000), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = 0, .written_slots = null };
                }
                fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
                    return .{ .raw = @ptrFromInt(0x100000), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = 0, .written_slots = null };
                }
                fn setKernel(_: *anyopaque, _: *anyopaque) void {}
                fn barrier(_: *anyopaque) void {}
                fn launch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
            };
            var vt = qs.backend.stubVTable(.metal);
            vt.kernelCompile = Stub.compile;
            vt.kernelCompileFc = Stub.compileFc;
            qs.backend.setTestEncoderHooksForTest(&vt, .{
                .encSetKernel = Stub.setKernel,
                .encBarrier = Stub.barrier,
                .encLaunchBlocks = Stub.launch,
            });
            const dev: qs.Device = .{
                .vt = &vt,
                .raw = @ptrFromInt(0x200000),
                .info = .{},
                .env = try qs.config.snapshot(),
                .facts = null,
            };
            var cache = qs.PipelineCache.init(allocator);
            defer cache.deinit();
            var rg = qs.ReplayGraph.init(allocator);
            defer rg.deinit();
            var enc: qs.Encoder = .{ .vt = &vt, .raw = null };
            try gdn.prewarmGdnInRotFirstM1Fc(dev, &cache, fmt, pc.HINT_GDN_N, pc.HIDDEN);
            try enc.attachRecorder(&rg);
            _ = try gdn.encodeGdnInRotFirstM1Fc(dev, &cache, &enc, .{
                .format = fmt,
                .x = x,
                .w_q = w_q,
                .w_ms = w_ms,
                .w_s = w_s,
                .w_ab = w_ab,
                .x_rot = x_rot,
                .qkvz_out = qkvz_out,
                .a_out = a_out,
                .b_out = b_out,
            });
            try enc.attachRecorder(null);
            if (rg.cmdCount() != 3) return error.LaunchCountMismatch;
            const c0 = rg.cmdSummary(0).?;
            const c1 = rg.cmdSummary(1).?;
            const c2 = rg.cmdSummary(2).?;
            if (c0.kernel_id != qs.op_contract.kernelId(gdn.ROT_AND_AB_PARITY_BUNDLE.fn_name_z) or !std.mem.eql(u32, &c0.grid, &.{ 1, 1, 1 })) return error.LaunchSpecMismatch;
            if (c1.kernel_id != qs.op_contract.kernelId(gdn.AB_ONLY_PARITY_BUNDLE.fn_name_z) or !c1.barrier_before or !std.mem.eql(u32, &c1.grid, &.{ 4, 1, 1 })) return error.LaunchSpecMismatch;
            if (c2.kernel_id != qs.op_contract.kernelId(gdnInBundle(pack).fn_name_z) or c2.barrier_before) return error.LaunchSpecMismatch;
        }

        fn encodeGdnStep2DispWithPso(
            enc: *qs.Encoder,
            pso_step: qs.Pipeline,
            fc_step: *const qs.FnConstants,
            pso_ng: qs.Pipeline,
            lw: *const LayerWeights,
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
                .conv_state = lw.conv_in.facts(),
                .state_in = lw.state_in.facts(),
                .conv_w = lw.conv_w.facts(),
                .a_log = lw.a_log.facts(),
                .dt_bias = lw.dt_bias.facts(),
                .q_scale = q_scale.facts(),
                .k_scale = k_scale.facts(),
                .y_out = gdn_y.facts(),
                .conv_out = lw.conv_out.facts(),
                .state_out = lw.state_out.facts(),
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
            try enc.setTensorReadOnly(lw.conv_in, comptime gdn.common.bufSlot(root, "conv_state"));
            try enc.setTensorReadOnly(lw.state_in, comptime gdn.common.bufSlot(root, "state_in"));
            try enc.setTensorReadOnly(lw.conv_w, comptime gdn.common.bufSlot(root, "conv_w"));
            try enc.setTensorReadOnly(lw.a_log, comptime gdn.common.bufSlot(root, "a_log"));
            try enc.setTensorReadOnly(lw.dt_bias, comptime gdn.common.bufSlot(root, "dt_bias"));
            try enc.setTensorReadOnly(q_scale, comptime gdn.common.bufSlot(root, "q_scale"));
            try enc.setTensorReadOnly(k_scale, comptime gdn.common.bufSlot(root, "k_scale"));
            try enc.setTensor(gdn_y, comptime gdn.common.bufSlot(root, "y_out"));
            try enc.setTensor(lw.conv_out, comptime gdn.common.bufSlot(root, "conv_out"));
            try enc.setTensor(lw.state_out, comptime gdn.common.bufSlot(root, "state_out"));
            try enc.setValue(u.StepSplit4DecParams, &p, comptime gdn.common.paramsSlot(root));
            try enc.launchThreadgroups(v.ticket(), .{ gu.STEP_SPLIT4_DV_SPLIT, gu.SUPPORTED_HV, v.dims.batch }, .{ gu.SIMD_WIDTH, 8, 1 });

            enc.memoryBarrierBuffers();
            _ = try gdn.encodeNormGateUnifiedRotWithPso(enc, pso_ng, true, .{
                .y_in = gdn_y,
                .z_buf = qkvz,
                .norm_w = lw.norm_w,
                .x_rot_out = y_rot,
                .z_off = pc.GDN_QKV,
                .eps = 1e-6,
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
        };
        fn validateMoeTicket(
            facts: *const qs.op_contract.Facts(MoeTicketArg),
            _: void,
        ) qs.op_contract.Error!qs.op_contract.Need(MoeTicketArg, void) {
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
                _ = try gdn.encodeAbOnlyParity(dev, cache, enc, .{
                    .x = x,
                    .w_ab = w_ab,
                    .a_out = a_out,
                    .b_out = b_out,
                });
            } else {
                _ = try gdn.encodeRotAndAbParity(dev, cache, enc, .{
                    .x = x,
                    .w_ab = w_ab,
                    .x_rot = x_rot,
                    .a_out = a_out,
                    .b_out = b_out,
                });
            }
        }

        fn encodeGdnInPublic(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, prewarm: bool, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
            if (pack.isHint8Trunk()) {
                if (prewarm) _ = try nax.dispatch.prewarmGemvInlineRotM1Fc(dev, cache, pc.HINT_GDN_N, pc.HIDDEN);
                _ = try nax.dispatch.encodeGemvInlineRotM1Fc(dev, cache, enc, .{
                    .x_in = x,
                    .w_q = w_q,
                    .w_s = w_s,
                    .y_out = y_out,
                });
            } else {
                const fmt = trunkHintFmt(pack).?;
                if (prewarm) _ = try nax.dispatch.prewarmHintGemvFc(dev, cache, fmt, 1, pc.HINT_GDN_N, pc.HIDDEN, .bfloat16);
                _ = try nax.dispatch.encodeHintGemvFc(dev, cache, enc, .{
                    .format = fmt,
                    .x_in = x,
                    .w_q = w_q,
                    .w_ms = w_ms.?,
                    .w_s = w_s,
                    .y_out = y_out,
                });
            }
        }

        fn encodeGdnOutPublic(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, prewarm: bool, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
            if (pack.isHint8Trunk()) {
                if (prewarm) _ = try nax.dispatch.prewarmGemvFc(dev, cache, 1, pc.HIDDEN, pc.GDN_Z, .bfloat16);
                _ = try nax.dispatch.encodeGemvFc(dev, cache, enc, .{
                    .x_in = x,
                    .w_q = w_q,
                    .w_s = w_s,
                    .y_out = y_out,
                });
            } else {
                const fmt = trunkHintFmt(pack).?;
                if (prewarm) _ = try nax.dispatch.prewarmHintGemvFc(dev, cache, fmt, 1, pc.HIDDEN, pc.GDN_Z, .bfloat16);
                _ = try nax.dispatch.encodeHintGemvFc(dev, cache, enc, .{
                    .format = fmt,
                    .x_in = x,
                    .w_q = w_q,
                    .w_ms = w_ms.?,
                    .w_s = w_s,
                    .y_out = y_out,
                });
            }
        }

        fn encodeMoeS1PublicCapture(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, pack: PackId, lw: *const LayerWeights, bank: *const MoeBank, x_rot: qs.Tensor, r_logits: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sw_f32: qs.Tensor, act_out: qs.Tensor) !void {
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
                    .w_q = bank.s1_wq,
                    .w_ms = bank.s1_wms,
                    .w_s = bank.s1_ws,
                    .w_sgu = lw.sgu_w,
                    .ws_sgu = lw.sgu_s,
                    .sw_scratch_f32 = sw_f32,
                    .act_out = act_out,
                });
            } else {
                // `encodeMoeUnifiedDecodeS1FusedRouter` emits S1 as command 0 (with exact tree-local `s1Geometry` grid/TG/FC), then Mid as command 1.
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
                    .w_q = bank.s1_wq,
                    .w_ms = bank.s1_wms,
                    .w_s = bank.s1_ws,
                    .w_sgu = lw.sgu_w,
                    .ms_sgu = lw.sgu_ms,
                    .ws_sgu = lw.sgu_s,
                    .sw_scratch_f32 = sw_f32,
                    .act_out = act_out,
                });
            }
        }

        fn encodeMoeS2Public(
            dev: qs.Device,
            cache: *qs.PipelineCache,
            enc: *qs.Encoder,
            pack: PackId,
            use_mid_in_s2: bool,
            prewarm: bool,
            lw: *const LayerWeights,
            bank: *const MoeBank,
            sw_f32: qs.Tensor,
            act_out: qs.Tensor,
            inds: qs.Tensor,
            scores: qs.Tensor,
            sg_logit: qs.Tensor,
            br_out: qs.Tensor,
        ) !void {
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
                        .w_q = bank.s2_wq,
                        .w_ms = bank.s2_wms,
                        .w_s = bank.s2_ws,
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
                        .w_q = bank.s2_wq,
                        .w_ms = bank.s2_wms,
                        .w_s = bank.s2_ws,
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
                    .w_q = bank.s2_wq,
                    .w_ms = bank.s2_wms,
                    .w_s = bank.s2_ws,
                    .w_sdn = lw.sdn_w,
                    .ms_sdn = lw.sdn_ms,
                    .ws_sdn = lw.sdn_s,
                    .out = br_out,
                });
            }
        }

        fn encodeMoeS1WithPso(
            enc: *qs.Encoder,
            pso: qs.Pipeline,
            fc: *const qs.FnConstants,
            pack: PackId,
            lw: *const LayerWeights,
            bank: *const MoeBank,
            x_rot: qs.Tensor,
            r_logits: qs.Tensor,
            inds: qs.Tensor,
            scores: qs.Tensor,
            sw_f32: qs.Tensor,
            geom_override: ?GeomOverride,
        ) !void {
            const g = nax.moe_unified_graphs;
            const ticket = try moeTicket(sw_f32);
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            if (pack.isHint8Trunk()) {
                const root = g.graph_decode_s1_router_hint4l.single;
                try enc.setTensorReadOnly(x_rot, comptime nax.dispatch.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(r_logits, comptime nax.dispatch.bufSlot(root, "r_logits"));
                try enc.setTensor(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensor(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(bank.s1_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(bank.s1_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(bank.s1_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sgu_w, comptime nax.dispatch.bufSlot(root, "w_sgu"));
                try enc.setTensorReadOnly(lw.sgu_s, comptime nax.dispatch.bufSlot(root, "ws_sgu"));
                try enc.setTensor(sw_f32, comptime nax.dispatch.bufSlot(root, "sw_out"));
            } else {
                const root = g.graph_decode_s1_router_h4_sh6.single;
                try enc.setTensorReadOnly(x_rot, comptime nax.dispatch.bufSlot(root, "x_in"));
                try enc.setTensorReadOnly(r_logits, comptime nax.dispatch.bufSlot(root, "r_logits"));
                try enc.setTensor(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensor(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(bank.s1_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(bank.s1_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(bank.s1_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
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

        fn encodeMoeS2WithPso(
            enc: *qs.Encoder,
            pso: qs.Pipeline,
            fc: *const qs.FnConstants,
            pack: PackId,
            use_mid_in_s2: bool,
            lw: *const LayerWeights,
            bank: *const MoeBank,
            sw_f32: qs.Tensor,
            act_out: qs.Tensor,
            inds: qs.Tensor,
            scores: qs.Tensor,
            sg_logit: qs.Tensor,
            br_out: qs.Tensor,
        ) !void {
            try encodeMoeS2WithPsoGeom(enc, pso, fc, pack, use_mid_in_s2, lw, bank, sw_f32, act_out, inds, scores, sg_logit, br_out, null);
        }

        fn encodeMoeS2WithPsoGeom(
            enc: *qs.Encoder,
            pso: qs.Pipeline,
            fc: *const qs.FnConstants,
            pack: PackId,
            use_mid_in_s2: bool,
            lw: *const LayerWeights,
            bank: *const MoeBank,
            sw_f32: qs.Tensor,
            act_out: qs.Tensor,
            inds: qs.Tensor,
            scores: qs.Tensor,
            sg_logit: qs.Tensor,
            br_out: qs.Tensor,
            geom_override: ?GeomOverride,
        ) !void {
            const g = nax.moe_unified_graphs;
            const ticket = try moeTicket(br_out);
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            if (pack == .hint8 and use_mid_in_s2) {
                const root = g.graph_decode_s2_mid_hint4v2_s16d16.single;
                try enc.setTensorReadOnly(sw_f32, comptime nax.dispatch.bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensorReadOnly(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(sg_logit, comptime nax.dispatch.bufSlot(root, "gate"));
                try enc.setTensorReadOnly(bank.s2_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(bank.s2_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(bank.s2_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sdn_w, comptime nax.dispatch.bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(lw.sdn_s, comptime nax.dispatch.bufSlot(root, "ws_sdn"));
                try enc.setTensor(br_out, comptime nax.dispatch.bufSlot(root, "out"));
            } else if (pack.isHint8Trunk()) {
                const root = g.graph_decode_s2_hint4l.single;
                try enc.setTensorReadOnly(act_out, comptime nax.dispatch.bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensorReadOnly(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(sg_logit, comptime nax.dispatch.bufSlot(root, "gate"));
                try enc.setTensorReadOnly(bank.s2_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(bank.s2_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(bank.s2_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
                try enc.setTensorReadOnly(lw.sdn_w, comptime nax.dispatch.bufSlot(root, "w_sdn"));
                try enc.setTensorReadOnly(lw.sdn_s, comptime nax.dispatch.bufSlot(root, "ws_sdn"));
                try enc.setTensor(br_out, comptime nax.dispatch.bufSlot(root, "out"));
            } else {
                const root = g.graph_decode_s2_h4_sh6.single;
                try enc.setTensorReadOnly(if (use_mid_in_s2) sw_f32 else act_out, comptime nax.dispatch.bufSlot(root, "act_in"));
                try enc.setTensorReadOnly(inds, comptime nax.dispatch.bufSlot(root, "inds"));
                try enc.setTensorReadOnly(scores, comptime nax.dispatch.bufSlot(root, "scores"));
                try enc.setTensorReadOnly(sg_logit, comptime nax.dispatch.bufSlot(root, "gate"));
                try enc.setTensorReadOnly(bank.s2_wq, comptime nax.dispatch.bufSlot(root, "w_q"));
                try enc.setTensorReadOnly(bank.s2_wms, comptime nax.dispatch.bufSlot(root, "w_ms"));
                try enc.setTensorReadOnly(bank.s2_ws, comptime nax.dispatch.bufSlot(root, "w_s"));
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

const BaseApi = TreeApi(base_hc, base_gdn, base_nax);
const CandApi = TreeApi(cand_hc, cand_gdn, cand_nax);

fn tagCopyMsl(allocator: std.mem.Allocator, src: []const u8, tag: []const u8) ![]u8 {
    // Same semantics as `microbench_core.copyMsl`: append an unused empty struct with unique tag
    // so Metal compiles an identical binary with a distinct library text SHA-256.
    return std.fmt.allocPrint(allocator, "{s}\nstruct _judge_copy_{s} {{}};\n", .{ src, tag });
}

fn copyBundleAlloc(allocator: std.mem.Allocator, base: qs.KernelBundle, tag: []const u8) !qs.KernelBundle {
    const src = base.msl_source orelse return error.UnsupportedOperation;
    return .{
        .fn_name_z = base.fn_name_z,
        .msl_source = try tagCopyMsl(allocator, src, tag),
        .math_mode = base.math_mode,
    };
}

const ExtraRowScratch = struct {
    x: qs.Tensor = undefined,
    x_rot: qs.Tensor = undefined,
    a_out: qs.Tensor = undefined,
    b_out: qs.Tensor = undefined,
    r_logits: qs.Tensor = undefined,
    sg_logit: qs.Tensor = undefined,
};

const TreeCaps = struct {
    hc_l1: pc.CapturedDispatch = undefined,
    hc_l2: pc.CapturedDispatch = undefined,
    gdn_ab: pc.CapturedDispatch = undefined,
    gdn_in: pc.CapturedDispatch = undefined,
    gdn_out: pc.CapturedDispatch = undefined,
    moe_s1: pc.CapturedDispatch = undefined,
    moe_s2: pc.CapturedDispatch = undefined,
};

const Bench = struct {
    allocator: std.mem.Allocator,
    cfg: JudgeConfig,
    replaced: RoleSet,
    identical_fallback: bool,

    ctx: *qs.Context,
    arena: *qs.Arena,
    pc_shared: *qs.PipelineCache,
    pc_base: *qs.PipelineCache,
    pc_copy: *qs.PipelineCache,
    pc_cand: *qs.PipelineCache,
    owned_msls: std.ArrayList([]u8) = .empty,

    layers: [pc.N_LAYERS]LayerWeights = undefined,
    moe_banks: [pc.N_MOE_BANKS]MoeBank = undefined,
    extra_scratches: [pc.SUPPORTED_EXTRA_ROWS.len]ExtraRowScratch = undefined,
    extra_w_ab: ?[pc.EXTRA_COLD_SLOTS]qs.Tensor = null,
    extra_router_ek: ?[pc.EXTRA_COLD_SLOTS]qs.Tensor = null,
    extra_sg_w: ?[pc.EXTRA_COLD_SLOTS]qs.Tensor = null,
    gdn_q_scale: qs.Tensor = undefined,
    gdn_k_scale: qs.Tensor = undefined,

    h_init: qs.Tensor = undefined,
    br_init: qs.Tensor = undefined,
    inj_init: qs.Tensor = undefined,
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
    r_logits: qs.Tensor = undefined,
    sg_logit: qs.Tensor = undefined,
    inds: qs.Tensor = undefined,
    scores: qs.Tensor = undefined,
    sw_f32: qs.Tensor = undefined,
    act_out: qs.Tensor = undefined,

    fc_gdn_in: qs.FnConstants = undefined,
    fc_gdn_out: qs.FnConstants = undefined,
    fc_gdn_step_a: qs.FnConstants = undefined,
    fc_gdn_step_b: qs.FnConstants = undefined,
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

    fn captureTreeCaps(p: *Bench, comptime Api: type, use_mid_in_s2: bool) !TreeCaps {
        const Ctx = struct { p: *Bench, use_mid_in_s2: bool };
        const ctx: Ctx = .{ .p = p, .use_mid_in_s2 = use_mid_in_s2 };
        var caps: TreeCaps = .{};

        caps.hc_l1 = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const fc = try Api.fcHcL1(c.p.cfg.pack);
                const pso = try pc.compileBundleStaticFc(dev, cache, Api.hcL1Bundle(c.p.cfg.pack), &fc);
                try Api.encodeHcL1(enc, pso, c.p.cfg.pack, c.p.layers[0].hc[0], c.p.h_init, c.p.br_init, c.p.inj_init, c.p.h_b, c.p.n4, c.p.down_part, c.p.inj_part);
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
                try Api.encodeGdnAbPublic(dev, cache, enc, c.p.cfg.pack, c.p.mixed, c.p.layers[0].w_ab, c.p.x_rot, c.p.a_out, c.p.b_out);
            }
        }.f);

        caps.gdn_in = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                const x_src = if (c.p.cfg.pack.isHint8Trunk()) c.p.mixed else c.p.x_rot;
                try Api.encodeGdnInPublic(dev, cache, enc, c.p.cfg.pack, true, x_src, c.p.layers[0].qkvz_w, c.p.layers[0].qkvz_ms, c.p.layers[0].qkvz_s, c.p.qkvz);
            }
        }.f);

        caps.gdn_out = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                try Api.encodeGdnOutPublic(dev, cache, enc, c.p.cfg.pack, true, c.p.y_rot, c.p.layers[0].out_w, c.p.layers[0].out_ms, c.p.layers[0].out_s, c.p.br_out);
            }
        }.f);

        caps.moe_s1 = try pc.StubCapture.runFirst(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                try Api.encodeMoeS1PublicCapture(dev, cache, enc, c.p.cfg.pack, &c.p.layers[0], &c.p.moe_banks[0], c.p.x_rot, c.p.r_logits, c.p.inds, c.p.scores, c.p.sw_f32, c.p.act_out);
            }
        }.f);

        caps.moe_s2 = try pc.StubCapture.run(p.allocator, ctx, struct {
            fn f(c: Ctx, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder) !void {
                try Api.encodeMoeS2Public(dev, cache, enc, c.p.cfg.pack, c.use_mid_in_s2, true, &c.p.layers[0], &c.p.moe_banks[0], c.p.sw_f32, c.p.act_out, c.p.inds, c.p.scores, c.p.sg_logit, c.p.br_out);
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

        // On packed trunks, `gdn_in` and `gdn_out` may share one MSL text specialized with two FCs.
        // Keep them paired whenever their MSL texts match so one MSL is never split between `prewarmShared` and `make*`.
        if ((pc.bundlesEqual(p.base_caps.gdn_in.bundle, p.base_caps.gdn_out.bundle) or
            pc.bundlesEqual(p.cand_caps.gdn_in.bundle, p.cand_caps.gdn_out.bundle)) and
            (set.has(.gdn_in) or set.has(.gdn_out)))
        {
            set.add(.gdn_in);
            set.add(.gdn_out);
        }

        if (set.count() == 0) {
            if (!cfg.allow_identical) {
                std.debug.print(
                    "[LAYER-JUDGE] ERROR: 0 roles differ between base and cand for pack={s}. Pass JUDGE_ROLES=<roles> for dispatch-only changes or JUDGE_ALLOW_IDENTICAL=1 for self-test.\n",
                    .{cfg.pack.name()},
                );
                return error.NoChangedRolesInPack;
            }
            set.add(.hc_l1);
            return .{ .set = set, .identical_fallback = true };
        }
        return .{ .set = set, .identical_fallback = false };
    }

    fn allocHcSlot(p: *Bench, sl: u64) !HcSlot {
        const norm_w = try p.arena.allocTensor(&.{ pc.HC, pc.HIDDEN }, .bfloat16);
        const inj_w = try p.arena.allocTensor(&.{ pc.KH, pc.HC }, .bfloat16);
        pc.fillBf16Pos(norm_w.hostSlice(u16).?, sl + 1, 0.85, 1.15);
        pc.fillBf16Range(inj_w.hostSlice(u16).?, sl + 4, 0.01);

        if (BaseApi.trunkHintFmt(p.cfg.pack)) |fmt| {
            const down_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.KH));
            const down_ms_cols: i32 = @intCast(fmt.msLastDim(pc.KH));
            const up_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.N_DOWN));
            const up_ms_cols: i32 = @intCast(fmt.msLastDim(pc.N_DOWN));
            const down_w = try p.arena.allocTensor(&.{ pc.N_DOWN, down_wb }, .uint8);
            const down_ms = try p.arena.allocTensor(&.{ pc.N_DOWN, down_ms_cols }, .uint8);
            const down_s = try p.arena.allocTensor(&.{ pc.KH / 256, pc.N_DOWN }, .float32);
            const up_w = try p.arena.allocTensor(&.{ pc.KH, up_wb }, .uint8);
            const up_ms = try p.arena.allocTensor(&.{ pc.KH, up_ms_cols }, .uint8);
            const up_s = try p.arena.allocTensor(&.{ pc.HC, pc.HIDDEN }, .float32);
            pc.fillU8Fast(down_w.hostSlice(u8).?, sl + 2);
            pc.fillU8Fast(down_ms.hostSlice(u8).?, sl + 20);
            pc.fillF32Range(down_s.hostSlice(f32).?, sl + 3, 0.0005, 0.002);
            pc.fillU8Fast(up_w.hostSlice(u8).?, sl + 5);
            pc.fillU8Fast(up_ms.hostSlice(u8).?, sl + 21);
            pc.fillF32Range(up_s.hostSlice(f32).?, sl + 6, 0.0005, 0.002);
            return .{
                .norm_w = norm_w,
                .down_w = down_w,
                .down_ms = down_ms,
                .down_s = down_s,
                .inj_w = inj_w,
                .up_w = up_w,
                .up_ms = up_ms,
                .up_s = up_s,
            };
        }
        const down_w = try p.arena.allocTensor(&.{ pc.N_DOWN, pc.KH }, .int8);
        const down_s = try p.arena.allocTensor(&.{ pc.KH / 256, pc.N_DOWN }, .float32);
        const up_w = try p.arena.allocTensor(&.{ pc.HIDDEN, pc.HC, pc.N_DOWN }, .int8);
        const up_s = try p.arena.allocTensor(&.{ pc.HIDDEN, pc.HC }, .float32);
        pc.fillI8Fast(down_w.hostSlice(i8).?, sl + 2);
        pc.fillF32Range(down_s.hostSlice(f32).?, sl + 3, 0.0005, 0.002);
        pc.fillI8Fast(up_w.hostSlice(i8).?, sl + 5);
        pc.fillF32Range(up_s.hostSlice(f32).?, sl + 6, 0.0005, 0.002);
        return .{
            .norm_w = norm_w,
            .down_w = down_w,
            .down_ms = null,
            .down_s = down_s,
            .inj_w = inj_w,
            .up_w = up_w,
            .up_ms = null,
            .up_s = up_s,
        };
    }

    fn allocMoeBank(p: *Bench, sb: u64) !MoeBank {
        const fmt = base_nax.moe_unified.packHintFormat(BaseApi.moePack(p.cfg.pack)).?;
        const s1_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
        const s1_ms: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
        const s2_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.INTER));
        const s2_ms: i32 = @intCast(fmt.msLastDim(pc.INTER));
        const bank: MoeBank = .{
            .s1_wq = try p.arena.allocTensor(&.{ pc.E_DIM, 2 * pc.INTER, s1_wb }, .uint8),
            .s1_wms = try p.arena.allocTensor(&.{ pc.E_DIM, 2 * pc.INTER, s1_ms }, .uint8),
            .s1_ws = try p.arena.allocTensor(&.{ pc.E_DIM, 2 * pc.INTER, pc.NB_2048 }, .float32),
            .s2_wq = try p.arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN, s2_wb }, .uint8),
            .s2_wms = try p.arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN, s2_ms }, .uint8),
            .s2_ws = try p.arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN, pc.INTER / 256 }, .float32),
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
        p.fc_gdn_in = try BaseApi.fcGdnIn(p.cfg.pack);
        p.fc_gdn_out = try BaseApi.fcGdnOut(p.cfg.pack);
        p.fc_gdn_step_a = try BaseApi.fcGdnStepA(p.cfg);
        p.fc_gdn_step_b = try BaseApi.fcGdnStepB();
        p.fc_moe_s1 = try BaseApi.fcMoeS1();
        p.fc_moe_mid = try BaseApi.fcMoeMid();
        p.fc_moe_s2 = try BaseApi.fcMoeS2();

        p.gdn_q_scale = try p.arena.allocTensor(&.{1}, .bfloat16);
        p.gdn_k_scale = try p.arena.allocTensor(&.{1}, .bfloat16);
        p.gdn_q_scale.hostSlice(u16).?[0] = pc.f32ToBf16(0.08838835);
        p.gdn_k_scale.hostSlice(u16).?[0] = pc.f32ToBf16(0.08838835);

        p.h_init = try p.arena.allocTensor(&.{ 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.br_init = try p.arena.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.inj_init = try p.arena.allocTensor(&.{ 1, pc.HC }, .bfloat16);
        pc.fillBf16Range(p.h_init.hostSlice(u16).?, 0xA100_0001, 0.35);
        pc.fillBf16Range(p.br_init.hostSlice(u16).?, 0xA100_0002, 0.20);
        pc.fillBf16Pos(p.inj_init.hostSlice(u16).?, 0xA100_0003, 0.05, 0.35);

        for (0..pc.N_MOE_BANKS) |bi| {
            p.moe_banks[bi] = try p.allocMoeBank(0xB200_0000 +% @as(u64, bi) * 0x10_0000);
        }

        const trunk_fmt = BaseApi.trunkHintFmt(p.cfg.pack);
        for (0..pc.N_LAYERS) |li| {
            const sl: u64 = 0x100000 +% @as(u64, li) * 0x1000;
            var lw: LayerWeights = undefined;
            lw.hc[0] = try p.allocHcSlot(sl + 0x10);
            lw.hc[1] = try p.allocHcSlot(sl + 0x40);
            lw.w_ab = try p.arena.allocTensor(&.{ pc.HIDDEN, 2 * pc.GDN_HV }, .bfloat16);
            pc.fillBf16Range(lw.w_ab.hostSlice(u16).?, sl + 0x101, 0.02);

            if (trunk_fmt) |fmt| {
                const qkvz_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
                const qkvz_ms_c: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
                const out_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.GDN_Z));
                const out_ms_c: i32 = @intCast(fmt.msLastDim(pc.GDN_Z));
                const sdn_wb: i32 = @intCast(fmt.weightBytesPerRow(pc.NS));
                const sdn_ms_c: i32 = @intCast(fmt.msLastDim(pc.NS));
                lw.qkvz_w = try p.arena.allocTensor(&.{ pc.HINT_GDN_N, qkvz_wb }, .uint8);
                lw.qkvz_ms = try p.arena.allocTensor(&.{ pc.HINT_GDN_N, qkvz_ms_c }, .uint8);
                lw.qkvz_s = try p.arena.allocTensor(&.{ pc.NB_2048, pc.HINT_GDN_N }, .float32);
                lw.out_w = try p.arena.allocTensor(&.{ pc.HIDDEN, out_wb }, .uint8);
                lw.out_ms = try p.arena.allocTensor(&.{ pc.HIDDEN, out_ms_c }, .uint8);
                lw.out_s = try p.arena.allocTensor(&.{ pc.NB_4096, pc.HIDDEN }, .float32);
                lw.sgu_w = try p.arena.allocTensor(&.{ 2 * pc.NS, qkvz_wb }, .uint8);
                lw.sgu_ms = try p.arena.allocTensor(&.{ 2 * pc.NS, qkvz_ms_c }, .uint8);
                lw.sgu_s = try p.arena.allocTensor(&.{ pc.NB_2048, 2 * pc.NS }, .float32);
                lw.sdn_w = try p.arena.allocTensor(&.{ pc.HIDDEN, sdn_wb }, .uint8);
                lw.sdn_ms = try p.arena.allocTensor(&.{ pc.HIDDEN, sdn_ms_c }, .uint8);
                lw.sdn_s = try p.arena.allocTensor(&.{ pc.NS / 256, pc.HIDDEN }, .float32);
                pc.fillU8Fast(lw.qkvz_w.hostSlice(u8).?, sl + 0x102);
                pc.fillU8Fast(lw.qkvz_ms.?.hostSlice(u8).?, sl + 0x122);
                pc.fillU8Fast(lw.out_w.hostSlice(u8).?, sl + 0x104);
                pc.fillU8Fast(lw.out_ms.?.hostSlice(u8).?, sl + 0x124);
                pc.fillU8Fast(lw.sgu_w.hostSlice(u8).?, sl + 0x144);
                pc.fillU8Fast(lw.sgu_ms.?.hostSlice(u8).?, sl + 0x164);
                pc.fillU8Fast(lw.sdn_w.hostSlice(u8).?, sl + 0x146);
                pc.fillU8Fast(lw.sdn_ms.?.hostSlice(u8).?, sl + 0x166);
            } else {
                lw.qkvz_w = try p.arena.allocTensor(&.{ pc.HINT_GDN_N, pc.HIDDEN }, .int8);
                lw.qkvz_ms = null;
                lw.qkvz_s = try p.arena.allocTensor(&.{ pc.NB_2048, pc.HINT_GDN_N }, .float32);
                lw.out_w = try p.arena.allocTensor(&.{ pc.HIDDEN, pc.GDN_Z }, .int8);
                lw.out_ms = null;
                lw.out_s = try p.arena.allocTensor(&.{ pc.NB_4096, pc.HIDDEN }, .float32);
                lw.sgu_w = try p.arena.allocTensor(&.{ 2 * pc.NS, pc.HIDDEN }, .int8);
                lw.sgu_ms = null;
                lw.sgu_s = try p.arena.allocTensor(&.{ pc.NB_2048, 2 * pc.NS }, .float32);
                lw.sdn_w = try p.arena.allocTensor(&.{ pc.HIDDEN, pc.NS }, .int8);
                lw.sdn_ms = null;
                lw.sdn_s = try p.arena.allocTensor(&.{ pc.NS / 256, pc.HIDDEN }, .float32);
                pc.fillI8Fast(lw.qkvz_w.hostSlice(i8).?, sl + 0x102);
                pc.fillI8Fast(lw.out_w.hostSlice(i8).?, sl + 0x104);
                pc.fillI8Fast(lw.sgu_w.hostSlice(i8).?, sl + 0x144);
                pc.fillI8Fast(lw.sdn_w.hostSlice(i8).?, sl + 0x146);
            }
            pc.fillF32Range(lw.qkvz_s.hostSlice(f32).?, sl + 0x103, 0.0003, 0.0012);
            pc.fillF32Range(lw.out_s.hostSlice(f32).?, sl + 0x105, 0.0003, 0.0012);
            pc.fillF32Range(lw.sgu_s.hostSlice(f32).?, sl + 0x145, 0.0003, 0.0015);
            pc.fillF32Range(lw.sdn_s.hostSlice(f32).?, sl + 0x147, 0.0003, 0.0015);

            lw.conv_in = try p.arena.allocTensor(&.{ 1, 3, pc.GDN_QKV }, .bfloat16);
            lw.conv_out = try p.arena.allocTensor(&.{ 1, 3, pc.GDN_QKV }, .bfloat16);
            lw.state_in = try p.arena.allocTensor(&.{ 1, pc.GDN_HV, pc.GDN_KD, pc.GDN_KD }, .bfloat16);
            lw.state_out = try p.arena.allocTensor(&.{ 1, pc.GDN_HV, pc.GDN_KD, pc.GDN_KD }, .bfloat16);
            lw.conv_w = try p.arena.allocTensor(&.{ pc.GDN_QKV, 4 }, .bfloat16);
            lw.a_log = try p.arena.allocTensor(&.{pc.GDN_HV}, .bfloat16);
            lw.dt_bias = try p.arena.allocTensor(&.{pc.GDN_HV}, .bfloat16);
            lw.norm_w = try p.arena.allocTensor(&.{pc.GDN_KD}, .bfloat16);
            lw.router_ek = try p.arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN }, .bfloat16);
            lw.sg_w = try p.arena.allocTensor(&.{pc.HIDDEN}, .bfloat16);

            pc.fillBf16Range(lw.conv_in.hostSlice(u16).?, sl + 0x106, 0.10);
            pc.fillBf16Range(lw.state_in.hostSlice(u16).?, sl + 0x107, 0.05);
            pc.fillBf16Range(lw.conv_w.hostSlice(u16).?, sl + 0x111, 0.25);
            pc.fillBf16Range(lw.a_log.hostSlice(u16).?, sl + 0x112, 0.5);
            pc.fillBf16Range(lw.dt_bias.hostSlice(u16).?, sl + 0x113, 0.5);
            pc.fillBf16Pos(lw.norm_w.hostSlice(u16).?, sl + 0x114, 0.8, 1.2);
            pc.fillBf16Range(lw.router_ek.hostSlice(u16).?, sl + 0x141, 0.05);
            pc.fillBf16Range(lw.sg_w.hostSlice(u16).?, sl + 0x142, 0.05);
            p.layers[li] = lw;
        }

        p.h_a = try p.arena.allocTensor(&.{ 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.h_b = try p.arena.allocTensor(&.{ 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.br_out = try p.arena.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.inj_a = try p.arena.allocTensor(&.{ 1, pc.HC }, .bfloat16);
        p.inj_b = try p.arena.allocTensor(&.{ 1, pc.HC }, .bfloat16);
        p.n4 = try p.arena.allocTensor(&.{ 1, 1, pc.HC, pc.HIDDEN }, .bfloat16);
        p.down_part = try p.arena.allocTensor(&.{ 1, pc.HC, pc.N_DOWN }, .float32);
        p.inj_part = try p.arena.allocTensor(&.{ 1, pc.HC, pc.HC }, .float32);
        p.mixed = try p.arena.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.x_rot = try p.arena.allocTensor(&.{ 1, pc.HIDDEN }, .bfloat16);
        p.a_out = try p.arena.allocTensor(&.{ 1, 1, pc.GDN_HV }, .bfloat16);
        p.b_out = try p.arena.allocTensor(&.{ 1, 1, pc.GDN_HV }, .bfloat16);
        p.qkvz = try p.arena.allocTensor(&.{ 1, pc.HINT_GDN_N }, .bfloat16);
        p.gdn_y = try p.arena.allocTensor(&.{ 1, pc.GDN_HV, pc.GDN_KD }, .bfloat16);
        p.y_rot = try p.arena.allocTensor(&.{ 1, pc.GDN_Z }, .bfloat16);
        p.r_logits = try p.arena.allocTensor(&.{ 1, pc.E_DIM }, .bfloat16);
        p.sg_logit = try p.arena.allocTensor(&.{1}, .bfloat16);
        p.inds = try p.arena.allocTensor(&.{pc.TOPK}, .uint32);
        p.scores = try p.arena.allocTensor(&.{pc.TOPK}, .bfloat16);
        p.sw_f32 = try p.arena.allocTensor(&.{pc.ACT_ELEMS}, .float32);
        p.act_out = try p.arena.allocTensor(&.{pc.ACT_ELEMS}, .bfloat16);
    }

    fn initExtraRows(p: *Bench) !void {
        if (p.cfg.extra_rows.count() > 0) {
            if (!p.replaced.has(.gdn_ab) and !p.replaced.has(.router)) return error.ExtraRowsUnsupportedForRoles;
            inline for (pc.SUPPORTED_EXTRA_ROWS, 0..) |m_u32, idx| {
                const m_i: i32 = @intCast(m_u32);
                var s: ExtraRowScratch = .{};
                s.x = try p.arena.allocTensor(&.{ m_i, pc.HIDDEN }, .bfloat16);
                s.x_rot = try p.arena.allocTensor(&.{ m_i, pc.HIDDEN }, .bfloat16);
                s.a_out = try p.arena.allocTensor(&.{ 1, m_i, pc.GDN_HV }, .bfloat16);
                s.b_out = try p.arena.allocTensor(&.{ 1, m_i, pc.GDN_HV }, .bfloat16);
                s.r_logits = try p.arena.allocTensor(&.{ m_i, pc.E_DIM }, .bfloat16);
                s.sg_logit = try p.arena.allocTensor(&.{m_i}, .bfloat16);
                pc.fillBf16Range(s.x.hostSlice(u16).?, 0xD100_0000 +% @as(u64, m_u32) * 0x100, 0.35);
                p.extra_scratches[idx] = s;
            }
            if (p.replaced.has(.gdn_ab)) {
                var arr: [pc.EXTRA_COLD_SLOTS]qs.Tensor = undefined;
                for (0..pc.EXTRA_COLD_SLOTS) |si| {
                    arr[si] = try p.arena.allocTensor(&.{ pc.HIDDEN, 2 * pc.GDN_HV }, .bfloat16);
                    pc.fillBf16Range(arr[si].hostSlice(u16).?, 0xE100_0000 +% @as(u64, si) * 0x100, 0.02);
                }
                p.extra_w_ab = arr;
            }
            if (p.replaced.has(.router)) {
                var rek: [pc.EXTRA_COLD_SLOTS]qs.Tensor = undefined;
                var sgw: [pc.EXTRA_COLD_SLOTS]qs.Tensor = undefined;
                for (0..pc.EXTRA_COLD_SLOTS) |si| {
                    rek[si] = try p.arena.allocTensor(&.{ pc.E_DIM, pc.HIDDEN }, .bfloat16);
                    sgw[si] = try p.arena.allocTensor(&.{pc.HIDDEN}, .bfloat16);
                    pc.fillBf16Range(rek[si].hostSlice(u16).?, 0xE200_0000 +% @as(u64, si) * 0x100, 0.05);
                    pc.fillBf16Range(sgw[si].hostSlice(u16).?, 0xE300_0000 +% @as(u64, si) * 0x100, 0.05);
                }
                p.extra_router_ek = rek;
                p.extra_sg_w = sgw;
            }
        }
    }

    fn deinitOwnedMsls(p: *Bench) void {
        for (p.owned_msls.items) |s| p.allocator.free(s);
        p.owned_msls.deinit(p.allocator);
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
                const b = if (is_copy)
                    try p.makeTaggedBundle(base_b, "copy_hc_l1")
                else if (is_cand) blk: {
                    const cb = CandApi.hcL1Bundle(pack);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_hc_l1") else cb;
                } else base_b;
                out.hc_l1 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .hc_l2 => {
                const fc = if (is_cand) try CandApi.fcHcL2(pack) else try BaseApi.fcHcL2(pack);
                const base_b = BaseApi.hcL2Bundle(pack);
                const b = if (is_copy)
                    try p.makeTaggedBundle(base_b, "copy_hc_l2")
                else if (is_cand) blk: {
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
                if (is_cand) {
                    const base_b = BaseApi.gdnInBundle(pack);
                    const cb = p.cand_caps.gdn_in.bundle;
                    const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_in") else cb;
                    const fc_ptr: ?*const qs.FnConstants = if (p.cand_caps.gdn_in.fc.len > 0) &p.cand_caps.gdn_in.fc else null;
                    out.gdn_in = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_ptr);
                    if (pack.isPackedTrunk() and pc.bundlesEqual(cb, p.cand_caps.gdn_out.bundle)) {
                        const out_fc: ?*const qs.FnConstants = if (p.cand_caps.gdn_out.fc.len > 0) &p.cand_caps.gdn_out.fc else null;
                        out.gdn_out = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, out_fc);
                    }
                } else {
                    const base_b = BaseApi.gdnInBundle(pack);
                    const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_in") else base_b;
                    out.gdn_in = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &p.fc_gdn_in);
                    if (pack.isPackedTrunk()) {
                        out.gdn_out = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &p.fc_gdn_out);
                    }
                }
            },
            .gdn_out => {
                if (is_cand) {
                    if (pack.isPackedTrunk() and pc.bundlesEqual(p.cand_caps.gdn_in.bundle, p.cand_caps.gdn_out.bundle)) return;
                    const base_b = BaseApi.gdnOutBundle(pack);
                    const cb = p.cand_caps.gdn_out.bundle;
                    const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_out") else cb;
                    const fc_ptr: ?*const qs.FnConstants = if (p.cand_caps.gdn_out.fc.len > 0) &p.cand_caps.gdn_out.fc else null;
                    out.gdn_out = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, fc_ptr);
                } else {
                    if (pack.isPackedTrunk()) return; // compiled alongside `gdn_in` from shared packed GEMV MSL
                    const base_b = BaseApi.gdnOutBundle(pack);
                    const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_out") else base_b;
                    out.gdn_out = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &p.fc_gdn_out);
                }
            },
            .gdn_step => {
                const fc_a = if (is_cand) try CandApi.fcGdnStepA(p.cfg) else p.fc_gdn_step_a;
                const base_a = BaseApi.gdnStepBundleA(p.cfg);
                const ba = if (is_copy)
                    try p.makeTaggedBundle(base_a, "copy_gdn_step_a")
                else if (is_cand) blk: {
                    const cb = CandApi.gdnStepBundleA(p.cfg);
                    break :blk if (pc.bundlesEqual(base_a, cb)) try p.makeTaggedBundle(cb, "cand_gdn_step_a") else cb;
                } else base_a;
                out.gdn_step_a = try pc.compileBundleStaticFc(p.ctx.dev, cache, ba, &fc_a);
                if (!p.cfg.use_gdn_1disp) {
                    const fc_b = if (is_cand) try CandApi.fcGdnStepB() else p.fc_gdn_step_b;
                    const base_b = BaseApi.gdnStepBundleB();
                    const bb = if (is_copy)
                        try p.makeTaggedBundle(base_b, "copy_gdn_step_b")
                    else if (is_cand) blk: {
                        const cb = CandApi.gdnStepBundleB();
                        break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_step_b") else cb;
                    } else base_b;
                    out.gdn_step_b = try pc.compileBundleStaticFc(p.ctx.dev, cache, bb, &fc_b);
                }
            },
            .router => {
                const base_b = BaseApi.routerBundle();
                const b = if (is_copy)
                    try p.makeTaggedBundle(base_b, "copy_router")
                else if (is_cand) blk: {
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
                const b = if (is_copy)
                    try p.makeTaggedBundle(base_b, "copy_moe_mid")
                else if (is_cand) blk: {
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

    /// Pre-compiles every UNTOUCHED role ONCE before `PairedGate.build()` into `pc_shared`.
    fn prewarmShared(p: *Bench) !void {
        for (Role.ALL) |r| {
            if (p.cfg.roleActive(r) and !p.replaced.has(r)) {
                try p.compileRole(p.pc_shared, .base, r, &p.shared_psos);
            }
        }
        p.base_psos = p.shared_psos;
        p.copy_psos = p.shared_psos;
        p.cand_psos = p.shared_psos;
    }

    fn makeBase(p: *Bench) !void {
        for (Role.ALL) |r| {
            if (p.cfg.roleActive(r) and p.replaced.has(r)) {
                try p.compileRole(p.pc_base, .base, r, &p.base_psos);
            }
        }
    }

    fn makeCopy(p: *Bench) !void {
        for (Role.ALL) |r| {
            if (p.cfg.roleActive(r) and p.replaced.has(r)) {
                try p.compileRole(p.pc_copy, .copy, r, &p.copy_psos);
            }
        }
    }

    fn makeCand(p: *Bench) !void {
        for (Role.ALL) |r| {
            if (p.cfg.roleActive(r) and p.replaced.has(r)) {
                try p.compileRole(p.pc_cand, .cand, r, &p.cand_psos);
            }
        }
    }

    fn armPsos(p: *const Bench, arm: ArmKind) *const ArmPsos {
        return switch (arm) {
            .base => &p.base_psos,
            .copy => &p.copy_psos,
            .cand => &p.cand_psos,
        };
    }

    const SwapMask = union(enum) {
        all,
        role: Role,
        ab_order_only,
        ab_order_plus_ab,
        ab_order_plus_in,

        fn usesCandRole(self: SwapMask, r: Role) bool {
            return switch (self) {
                .all => true,
                .role => |tr| tr == r,
                .ab_order_only => false,
                .ab_order_plus_ab => r == .gdn_ab,
                .ab_order_plus_in => r == .gdn_in,
            };
        }

        fn usesCandAbOrder(self: SwapMask) bool {
            return switch (self) {
                .all, .ab_order_only, .ab_order_plus_ab, .ab_order_plus_in => true,
                .role => false,
            };
        }
    };

    fn encodeOneRole(
        p: *Bench,
        enc: *qs.Encoder,
        arm: ArmKind,
        swap: SwapMask,
        r: Role,
        lw: *const LayerWeights,
        bank: *const MoeBank,
        h_in: qs.Tensor,
        h_next: qs.Tensor,
        inj_in: qs.Tensor,
        inj_out: qs.Tensor,
        hc_idx: usize,
    ) !void {
        const use_cand = (arm == .cand and p.replaced.has(r) and swap.usesCandRole(r));
        const psos = if (use_cand) &p.cand_psos else if (arm == .copy) &p.copy_psos else &p.base_psos;
        switch (r) {
            .hc_l1 => {
                if (use_cand) {
                    try CandApi.encodeHcL1(enc, psos.hc_l1, p.cfg.pack, lw.hc[hc_idx], h_in, p.br_out, inj_in, h_next, p.n4, p.down_part, p.inj_part);
                } else {
                    try BaseApi.encodeHcL1(enc, psos.hc_l1, p.cfg.pack, lw.hc[hc_idx], h_in, p.br_out, inj_in, h_next, p.n4, p.down_part, p.inj_part);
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
                if (use_cand) {
                    if (pc.bundlesEqual(BaseApi.gdnAbBundle(p.cfg.pack), p.cand_caps.gdn_ab.bundle)) {
                        try CandApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, 1, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out, .{ .grid = p.cand_caps.gdn_ab.grid, .tg = p.cand_caps.gdn_ab.tg });
                    } else {
                        try CandApi.encodeGdnAbPublic(p.ctx.dev, p.pc_cand, enc, p.cfg.pack, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out);
                    }
                } else {
                    try BaseApi.encodeGdnAbWithPso(enc, psos.gdn_ab, p.cfg.pack, 1, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out);
                }
            },
            .gdn_in => {
                const x_src = if (p.cfg.pack.isHint8Trunk()) p.mixed else p.x_rot;
                if (use_cand) {
                    if (pc.bundlesEqual(BaseApi.gdnInBundle(p.cfg.pack), p.cand_caps.gdn_in.bundle)) {
                        try CandApi.encodeGdnInWithPsoGeom(enc, psos.gdn_in, &p.cand_caps.gdn_in.fc, p.cfg.pack, x_src, lw.qkvz_w, lw.qkvz_ms, lw.qkvz_s, p.qkvz, .{ .grid = p.cand_caps.gdn_in.grid, .tg = p.cand_caps.gdn_in.tg });
                    } else {
                        try CandApi.encodeGdnInPublic(p.ctx.dev, p.pc_cand, enc, p.cfg.pack, false, x_src, lw.qkvz_w, lw.qkvz_ms, lw.qkvz_s, p.qkvz);
                    }
                } else {
                    try BaseApi.encodeGdnInWithPso(enc, psos.gdn_in, &p.fc_gdn_in, p.cfg.pack, x_src, lw.qkvz_w, lw.qkvz_ms, lw.qkvz_s, p.qkvz);
                }
            },
            .gdn_step => {
                if (p.cfg.use_gdn_1disp) {
                    if (use_cand) {
                        _ = try cand_gdn.encodeDecode1DispTl1WithPso(enc, psos.gdn_step_a, true, .{
                            .qkv = p.qkvz,
                            .a_in = p.a_out,
                            .b_in = p.b_out,
                            .conv_state = lw.conv_in,
                            .state_in = lw.state_in,
                            .conv_w = lw.conv_w,
                            .a_log = lw.a_log,
                            .dt_bias = lw.dt_bias,
                            .q_scale = p.gdn_q_scale,
                            .k_scale = p.gdn_k_scale,
                            .z_buf = p.qkvz,
                            .norm_w = lw.norm_w,
                            .x_rot = p.y_rot,
                            .conv_out = lw.conv_out,
                            .state_out = lw.state_out,
                            .z_off = pc.GDN_QKV,
                            .eps = 1e-6,
                        });
                    } else {
                        _ = try base_gdn.encodeDecode1DispTl1WithPso(enc, psos.gdn_step_a, true, .{
                            .qkv = p.qkvz,
                            .a_in = p.a_out,
                            .b_in = p.b_out,
                            .conv_state = lw.conv_in,
                            .state_in = lw.state_in,
                            .conv_w = lw.conv_w,
                            .a_log = lw.a_log,
                            .dt_bias = lw.dt_bias,
                            .q_scale = p.gdn_q_scale,
                            .k_scale = p.gdn_k_scale,
                            .z_buf = p.qkvz,
                            .norm_w = lw.norm_w,
                            .x_rot = p.y_rot,
                            .conv_out = lw.conv_out,
                            .state_out = lw.state_out,
                            .z_off = pc.GDN_QKV,
                            .eps = 1e-6,
                        });
                    }
                } else {
                    if (use_cand) {
                        try CandApi.encodeGdnStep2DispWithPso(enc, psos.gdn_step_a, &p.fc_gdn_step_a, psos.gdn_step_b, lw, p.qkvz, p.a_out, p.b_out, p.gdn_q_scale, p.gdn_k_scale, p.gdn_y, p.y_rot);
                    } else {
                        try BaseApi.encodeGdnStep2DispWithPso(enc, psos.gdn_step_a, &p.fc_gdn_step_a, psos.gdn_step_b, lw, p.qkvz, p.a_out, p.b_out, p.gdn_q_scale, p.gdn_k_scale, p.gdn_y, p.y_rot);
                    }
                }
            },
            .gdn_out => {
                if (use_cand) {
                    if (pc.bundlesEqual(BaseApi.gdnOutBundle(p.cfg.pack), p.cand_caps.gdn_out.bundle)) {
                        try CandApi.encodeGdnOutWithPsoGeom(enc, psos.gdn_out, &p.cand_caps.gdn_out.fc, p.cfg.pack, p.y_rot, lw.out_w, lw.out_ms, lw.out_s, p.br_out, .{ .grid = p.cand_caps.gdn_out.grid, .tg = p.cand_caps.gdn_out.tg });
                    } else {
                        try CandApi.encodeGdnOutPublic(p.ctx.dev, p.pc_cand, enc, p.cfg.pack, false, p.y_rot, lw.out_w, lw.out_ms, lw.out_s, p.br_out);
                    }
                } else {
                    try BaseApi.encodeGdnOutWithPso(enc, psos.gdn_out, &p.fc_gdn_out, p.cfg.pack, p.y_rot, lw.out_w, lw.out_ms, lw.out_s, p.br_out);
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
                    try CandApi.encodeMoeS1WithPso(enc, psos.moe_s1, &p.cand_caps.moe_s1.fc, p.cfg.pack, lw, bank, p.x_rot, p.r_logits, p.inds, p.scores, p.sw_f32, .{ .grid = p.cand_caps.moe_s1.grid, .tg = p.cand_caps.moe_s1.tg });
                } else {
                    try BaseApi.encodeMoeS1WithPso(enc, psos.moe_s1, &p.fc_moe_s1, p.cfg.pack, lw, bank, p.x_rot, p.r_logits, p.inds, p.scores, p.sw_f32, null);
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
                    if (pc.bundlesEqual(BaseApi.moeS2BundleFor(p.cfg.pack, p.base_use_mid_in_s2), p.cand_caps.moe_s2.bundle) and p.base_use_mid_in_s2 == p.cand_use_mid_in_s2) {
                        try CandApi.encodeMoeS2WithPsoGeom(enc, psos.moe_s2, &p.cand_caps.moe_s2.fc, p.cfg.pack, p.cand_use_mid_in_s2, lw, bank, p.sw_f32, p.act_out, p.inds, p.scores, p.sg_logit, p.br_out, .{ .grid = p.cand_caps.moe_s2.grid, .tg = p.cand_caps.moe_s2.tg });
                    } else {
                        try CandApi.encodeMoeS2Public(p.ctx.dev, p.pc_cand, enc, p.cfg.pack, p.cand_use_mid_in_s2, false, lw, bank, p.sw_f32, p.act_out, p.inds, p.scores, p.sg_logit, p.br_out);
                    }
                } else {
                    try BaseApi.encodeMoeS2WithPso(enc, psos.moe_s2, &p.fc_moe_s2, p.cfg.pack, p.base_use_mid_in_s2, lw, bank, p.sw_f32, p.act_out, p.inds, p.scores, p.sg_logit, p.br_out);
                }
            },
            else => unreachable,
        }
    }

    fn encodeLayerSteps(p: *Bench, enc: *qs.Encoder, arm: ArmKind, swap: SwapMask, n_layers: usize) !void {
        for (0..n_layers) |step| {
            const li = step % pc.N_LAYERS;
            const lw = &p.layers[li];
            const bank = &p.moe_banks[li % pc.N_MOE_BANKS];
            const h_in = if (step == 0) p.h_init else p.h_a;
            const prev_br = if (step == 0) p.br_init else p.br_out;
            const prev_inj = if (step == 0) p.inj_init else p.inj_a;

            // 1. HC1 L1 -> bar -> HC1 L2 -> bar
            if (step == 0) {
                const use_cand = (arm == .cand and p.replaced.has(.hc_l1) and swap.usesCandRole(.hc_l1));
                const pso = (if (use_cand) &p.cand_psos else if (arm == .copy) &p.copy_psos else &p.base_psos).hc_l1;
                if (use_cand) {
                    try CandApi.encodeHcL1(enc, pso, p.cfg.pack, lw.hc[0], h_in, prev_br, prev_inj, p.h_b, p.n4, p.down_part, p.inj_part);
                } else {
                    try BaseApi.encodeHcL1(enc, pso, p.cfg.pack, lw.hc[0], h_in, prev_br, prev_inj, p.h_b, p.n4, p.down_part, p.inj_part);
                }
            } else {
                try p.encodeOneRole(enc, arm, swap, .hc_l1, lw, bank, h_in, p.h_b, prev_inj, p.inj_b, 0);
            }
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, swap, .hc_l2, lw, bank, p.h_b, p.h_a, prev_inj, p.inj_b, 0);
            enc.memoryBarrierBuffers();

            // 2. GDN input: HINT8 runs gemv_inlrot || ab_only concurrently (0 bar between, order captured from encodeGdnInInlineRotM1Fc); packed runs rot_ab -> bar -> gemv
            if (p.cfg.pack.isHint8Trunk()) {
                const use_ab_first = if (arm == .cand and swap.usesCandAbOrder()) p.cand_ab_first else p.base_ab_first;
                if (use_ab_first) {
                    try p.encodeOneRole(enc, arm, swap, .gdn_ab, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                    try p.encodeOneRole(enc, arm, swap, .gdn_in, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                } else {
                    try p.encodeOneRole(enc, arm, swap, .gdn_in, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                    try p.encodeOneRole(enc, arm, swap, .gdn_ab, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                }
            } else {
                const use_cand_ab = (arm == .cand and p.replaced.has(.gdn_ab) and swap.usesCandRole(.gdn_ab));
                const use_rot_first = if (use_cand_ab) p.cand_rot_first else p.base_rot_first;
                if (use_rot_first) {
                    const psos = if (use_cand_ab) &p.cand_psos else if (arm == .copy) &p.copy_psos else &p.base_psos;
                    if (use_cand_ab) {
                        try CandApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, 1, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out, .{ .grid = .{ 1, 1, 1 }, .tg = .{ cand_gdn.rot_and_ab.TG_THREADS, 1, 1 } });
                        enc.memoryBarrierBuffers();
                        try CandApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab_only, .hint8, 1, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out, null);
                    } else {
                        try BaseApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab, p.cfg.pack, 1, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out, .{ .grid = .{ 1, 1, 1 }, .tg = .{ base_gdn.rot_and_ab.TG_THREADS, 1, 1 } });
                        enc.memoryBarrierBuffers();
                        try BaseApi.encodeGdnAbWithPsoGeom(enc, psos.gdn_ab_only, .hint8, 1, p.mixed, lw.w_ab, p.x_rot, p.a_out, p.b_out, null);
                    }
                    try p.encodeOneRole(enc, arm, swap, .gdn_in, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                } else {
                    try p.encodeOneRole(enc, arm, swap, .gdn_ab, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                    enc.memoryBarrierBuffers();
                    try p.encodeOneRole(enc, arm, swap, .gdn_in, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
                }
            }
            enc.memoryBarrierBuffers();

            // 3. GDN step (1-disp or 2-disp) -> bar -> GDN out -> bar
            try p.encodeOneRole(enc, arm, swap, .gdn_step, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, swap, .gdn_out, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();

            // 4. HC2 L1 -> bar -> HC2 L2 -> bar
            try p.encodeOneRole(enc, arm, swap, .hc_l1, lw, bank, p.h_b, p.h_a, p.inj_b, p.inj_a, 1);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, swap, .hc_l2, lw, bank, p.h_a, p.h_b, p.inj_b, p.inj_a, 1);
            enc.memoryBarrierBuffers();

            // 5. Router -> bar -> MoE S1 (-> bar -> Mid) -> bar -> MoE S2 -> bar
            try p.encodeOneRole(enc, arm, swap, .router, lw, bank, p.h_a, p.h_b, p.inj_a, p.inj_b, 1);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, swap, .moe_s1, lw, bank, p.h_a, p.h_b, p.inj_a, p.inj_b, 1);
            const arm_mid_fused = if (arm == .cand and swap.usesCandRole(.moe_s2)) p.cand_use_mid_in_s2 else p.base_use_mid_in_s2;
            if (!arm_mid_fused) {
                enc.memoryBarrierBuffers();
                try p.encodeOneRole(enc, arm, swap, .moe_mid, lw, bank, p.h_a, p.h_b, p.inj_a, p.inj_b, 1);
            }
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, swap, .moe_s2, lw, bank, p.h_a, p.h_b, p.inj_a, p.inj_b, 1);
            enc.memoryBarrierBuffers();
        }
    }

    fn runLayerBatchSwap(p: *Bench, arm: ArmKind, swap: SwapMask, n_layers: usize) !void {
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try p.encodeLayerSteps(&enc, arm, swap, n_layers);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runLayerBatch(p: *Bench, arm: ArmKind, n_layers: usize) !void {
        try p.runLayerBatchSwap(arm, .all, n_layers);
    }

    fn perRoleEligible(p: *const Bench, r: Role) bool {
        if (!p.replaced.has(r)) return false;
        if (r == .moe_mid and !p.base_use_mid_in_s2 and p.cand_use_mid_in_s2) return false;
        // If a role was only marked replaced due to ab_first/rot_first order swap or shared-MSL pairing, skip it as a kernel-only swap.
        if (r == .gdn_ab and pc.CapturedDispatch.equal(p.base_caps.gdn_ab, p.cand_caps.gdn_ab)) return false;
        if (r == .gdn_in and pc.CapturedDispatch.equal(p.base_caps.gdn_in, p.cand_caps.gdn_in)) return false;
        if (r == .gdn_out and pc.CapturedDispatch.equal(p.base_caps.gdn_out, p.cand_caps.gdn_out)) return false;
        return true;
    }

    fn perRoleTotalParts(p: *const Bench) usize {
        var n: usize = 0;
        for (Role.ALL) |r| {
            if (p.perRoleEligible(r)) n += 1;
        }
        if (p.base_ab_first != p.cand_ab_first) n += 1;
        return n;
    }

    fn makeSubLayerRole(comptime r: Role) fn (*Bench, usize) anyerror!void {
        return struct {
            fn call(p: *Bench, n: usize) anyerror!void {
                try p.runLayerBatchSwap(.cand, .{ .role = r }, n);
            }
        }.call;
    }

    fn makeOneLayerRole(comptime r: Role) fn (*Bench) anyerror!void {
        return struct {
            fn call(p: *Bench) anyerror!void {
                try p.runLayerBatchSwap(.cand, .{ .role = r }, 1);
            }
        }.call;
    }

    fn subLayerAbOrderOnly(p: *Bench, n: usize) anyerror!void {
        try p.runLayerBatchSwap(.cand, .ab_order_only, n);
    }

    fn oneLayerAbOrderOnly(p: *Bench) anyerror!void {
        try p.runLayerBatchSwap(.cand, .ab_order_only, 1);
    }

    fn subLayerAbOrderPlusAb(p: *Bench, n: usize) anyerror!void {
        try p.runLayerBatchSwap(.cand, .ab_order_plus_ab, n);
    }

    fn oneLayerAbOrderPlusAb(p: *Bench) anyerror!void {
        try p.runLayerBatchSwap(.cand, .ab_order_plus_ab, 1);
    }

    fn subLayerAbOrderPlusIn(p: *Bench, n: usize) anyerror!void {
        try p.runLayerBatchSwap(.cand, .ab_order_plus_in, n);
    }

    fn oneLayerAbOrderPlusIn(p: *Bench) anyerror!void {
        try p.runLayerBatchSwap(.cand, .ab_order_plus_in, 1);
    }

    const ExpectedLaunch = struct {
        fn_name: []const u8,
        grid: [3]u32,
        tg: [3]u32,
        barrier_before: bool,
    };

    /// Automatically records 2 chained layers onto `qs.ReplayGraph` via the EXACT `encodeLayerSteps`
    /// path and verifies every launch's kernel ID, grid, threadgroup size, and barrier placement.
    /// On `base`, pins 1-for-1 against `qwen4#371` (`c84441eb` `served_capture.zig`).
    /// On `cand`, pins unchanged roles against `base` and replaced roles against `cand_caps`.
    fn verifyServedLaunchList(p: *Bench, arm: ArmKind) !usize {
        var rg = qs.ReplayGraph.init(p.allocator);
        defer rg.deinit();
        var enc: qs.Encoder = .{ .vt = p.ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&rg);
        try p.encodeLayerSteps(&enc, arm, .all, 2);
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
        const uc_s1 = is_cand and p.replaced.has(.moe_s1);
        const uc_s2 = is_cand and p.replaced.has(.moe_s2);

        const l1_fn = pickFn(uc_l1, p.cand_caps.hc_l1, BaseApi.hcL1Bundle(pack).fn_name_z);
        const l2_fn = pickFn(uc_l2, p.cand_caps.hc_l2, BaseApi.hcL2Bundle(pack).fn_name_z);
        const ab_fn = pickFn(uc_ab, p.cand_caps.gdn_ab, BaseApi.gdnAbBundle(pack).fn_name_z);
        const in_fn = pickFn(uc_in, p.cand_caps.gdn_in, BaseApi.gdnInBundle(pack).fn_name_z);
        const out_fn = pickFn(uc_out, p.cand_caps.gdn_out, BaseApi.gdnOutBundle(pack).fn_name_z);
        const st_a_fn = BaseApi.gdnStepBundleA(p.cfg).fn_name_z;
        const st_b_fn = BaseApi.gdnStepBundleB().fn_name_z;
        const rtr_fn = BaseApi.routerBundle().fn_name_z;
        const s1_fn = pickFn(uc_s1, p.cand_caps.moe_s1, BaseApi.moeS1Bundle(pack).fn_name_z);
        const mid_fn = BaseApi.moeMidBundle().fn_name_z;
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
        const s1_g = pickGrid(uc_s1, p.cand_caps.moe_s1, .{ 1, 256, 9 });
        const s1_t = pickTg(uc_s1, p.cand_caps.moe_s1, .{ 32, 2, 1 });
        const s2_g = pickGrid(uc_s2, p.cand_caps.moe_s2, .{ 1, 256, 1 });
        const s2_t = pickTg(uc_s2, p.cand_caps.moe_s2, .{ 32, 8, 1 });

        var exp_buf: [14]ExpectedLaunch = undefined;
        var n_exp: usize = 0;
        const push = struct {
            fn add(buf: *[14]ExpectedLaunch, n: *usize, name: []const u8, grid: [3]u32, tg: [3]u32, bar: bool) void {
                buf[n.*] = .{ .fn_name = name, .grid = grid, .tg = tg, .barrier_before = bar };
                n.* += 1;
            }
        }.add;

        // Exact served M=1 GDN+MoE layer sequence (pinned against `qwen4` `c84441eb` `served_capture.zig` on `base`).
        push(&exp_buf, &n_exp, l1_fn, l1_g, l1_t, true);
        push(&exp_buf, &n_exp, l2_fn, l2_g, l2_t, true);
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
            push(&exp_buf, &n_exp, st_a_fn, .{ 1, 16, 1 }, .{ 32, 32, 1 }, true);
        } else {
            push(&exp_buf, &n_exp, st_a_fn, .{ 4, 32, 1 }, .{ 32, 8, 1 }, true);
            push(&exp_buf, &n_exp, st_b_fn, .{ 16, 1, 1 }, .{ 32, 1, 1 }, true);
        }
        push(&exp_buf, &n_exp, out_fn, out_g, out_t, true);
        push(&exp_buf, &n_exp, l1_fn, l1_g, l1_t, true);
        push(&exp_buf, &n_exp, l2_fn, l2_g, l2_t, true);
        push(&exp_buf, &n_exp, rtr_fn, .{ 265, 1, 1 }, .{ 32, 1, 1 }, true);
        push(&exp_buf, &n_exp, s1_fn, s1_g, s1_t, true);
        if (!arm_mid_fused) {
            push(&exp_buf, &n_exp, mid_fn, .{ 2, 9, 1 }, .{ 32, 1, 1 }, true);
        }
        push(&exp_buf, &n_exp, s2_fn, s2_g, s2_t, true);

        const exp = exp_buf[0..n_exp];
        if (rg.cmdCount() != 2 * exp.len) {
            std.debug.print("[LAYER-JUDGE-LAUNCHES] MISMATCH count: got {d}, expected {d}\n", .{ rg.cmdCount(), 2 * exp.len });
            return error.LaunchCountMismatch;
        }
        for (0..2) |layer_idx| {
            for (exp, 0..) |want, i| {
                const cmd = rg.cmdSummary(layer_idx * exp.len + i).?;
                const want_bar = if (layer_idx == 0 and i == 0) false else want.barrier_before;
                const want_id = qs.op_contract.kernelId(want.fn_name);
                if (cmd.kernel_id != want_id or
                    !std.mem.eql(u32, &cmd.grid, &want.grid) or
                    !std.mem.eql(u32, &cmd.tg, &want.tg) or
                    cmd.barrier_before != want_bar)
                {
                    std.debug.print(
                        "[LAYER-JUDGE-LAUNCHES] MISMATCH layer={d} step={d} want={s} grid={any} tg={any} bar={} | got kid={x} grid={any} tg={any} bar={}\n",
                        .{ layer_idx, i, want.fn_name, want.grid, want.tg, want_bar, cmd.kernel_id, cmd.grid, cmd.tg, cmd.barrier_before },
                    );
                    return error.LaunchSpecMismatch;
                }
            }
        }
        return exp.len;
    }

    fn runLayer(p: *Bench, arm: ArmKind) !void {
        try p.runLayerBatch(arm, pc.N_LAYERS);
    }

    /// Runs ONLY the replaced role(s) across `n_slots` cold layer weight slots
    /// to verify the <= +1.0% solo regression guard.
    fn runAloneBatch(p: *Bench, arm: ArmKind, n_slots: usize) !void {
        const arm_mid_fused = if (arm == .cand) p.cand_use_mid_in_s2 else p.base_use_mid_in_s2;
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        for (0..n_slots) |step| {
            const li = step % pc.N_LAYERS;
            const lw = &p.layers[li];
            const bank = &p.moe_banks[li % pc.N_MOE_BANKS];
            for (Role.ALL) |r| {
                if (r == .moe_mid and arm_mid_fused) continue;
                if (p.replaced.has(r)) {
                    try p.encodeOneRole(&enc, arm, .all, r, lw, bank, p.h_init, p.h_b, p.inj_init, p.inj_b, 0);
                    enc.memoryBarrierBuffers();
                }
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn extraRowIdx(comptime m: u32) usize {
        inline for (pc.SUPPORTED_EXTRA_ROWS, 0..) |v, i| {
            if (v == m) return i;
        }
        @compileError("unsupported extra row count");
    }

    fn runExtraRowBatch(p: *Bench, arm: ArmKind, comptime m: u32, n_slots: usize) !void {
        const s = &p.extra_scratches[extraRowIdx(m)];
        const psos = p.armPsos(arm);
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        for (0..n_slots) |step| {
            const si = step % pc.EXTRA_COLD_SLOTS;
            if (p.replaced.has(.gdn_ab)) {
                const w_ab = p.extra_w_ab.?[si];
                if (arm == .cand) {
                    try CandApi.encodeGdnAbWithPso(&enc, psos.gdn_ab, p.cfg.pack, m, s.x, w_ab, s.x_rot, s.a_out, s.b_out);
                } else {
                    try BaseApi.encodeGdnAbWithPso(&enc, psos.gdn_ab, p.cfg.pack, m, s.x, w_ab, s.x_rot, s.a_out, s.b_out);
                }
                enc.memoryBarrierBuffers();
            }
            if (p.replaced.has(.router)) {
                const w_r = p.extra_router_ek.?[si];
                const w_sg = p.extra_sg_w.?[si];
                if (arm == .cand) {
                    try CandApi.encodeRouterEkWithPso(&enc, psos.router, s.x, w_r, w_sg, s.x_rot, s.r_logits, s.sg_logit);
                } else {
                    try BaseApi.encodeRouterEkWithPso(&enc, psos.router, s.x, w_r, w_sg, s.x_rot, s.r_logits, s.sg_logit);
                }
                enc.memoryBarrierBuffers();
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn makeSubExtra(comptime arm: ArmKind, comptime m: u32) fn (*Bench, usize) anyerror!void {
        return struct {
            fn call(p: *Bench, n: usize) anyerror!void {
                try p.runExtraRowBatch(arm, m, n);
            }
        }.call;
    }

    fn runLayerBase(p: *Bench) !void {
        try p.runLayer(.base);
    }
    fn runLayerCopy(p: *Bench) !void {
        try p.runLayer(.copy);
    }
    fn runLayerCand(p: *Bench) !void {
        try p.runLayer(.cand);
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

    fn setup(allocator: std.mem.Allocator, cfg: JudgeConfig) !Bench {
        const ctx = try allocator.create(qs.Context);
        errdefer allocator.destroy(ctx);
        ctx.* = try qs.Context.init(allocator);
        errdefer ctx.deinit();
        const arena = try allocator.create(qs.Arena);
        errdefer allocator.destroy(arena);
        arena.* = try ctx.createArena(2560 * 1024 * 1024);
        errdefer arena.deinit();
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
            .replaced = .{},
            .identical_fallback = false,
            .base_use_mid_in_s2 = base_mid,
            .cand_use_mid_in_s2 = cand_mid,
            .base_rot_first = base_rf,
            .cand_rot_first = cand_rf,
            .ctx = ctx,
            .arena = arena,
            .pc_shared = pc_shared,
            .pc_base = pc_base,
            .pc_copy = pc_copy,
            .pc_cand = pc_cand,
        };
        try b.initWeightsAndScratch();
        if (cfg.pack.isHint8Trunk()) {
            b.base_ab_first = try BaseApi.detectGdnAbFirst(allocator, b.mixed, b.layers[0].qkvz_w, b.layers[0].qkvz_s, b.layers[0].w_ab, b.qkvz, b.a_out, b.b_out);
            b.cand_ab_first = try CandApi.detectGdnAbFirst(allocator, b.mixed, b.layers[0].qkvz_w, b.layers[0].qkvz_s, b.layers[0].w_ab, b.qkvz, b.a_out, b.b_out);
        } else if (cand_rf) {
            try CandApi.verifyRotFirstM1Api(allocator, cfg.pack, b.mixed, b.layers[0].qkvz_w, b.layers[0].qkvz_ms.?, b.layers[0].qkvz_s, b.layers[0].w_ab, b.x_rot, b.qkvz, b.a_out, b.b_out);
        }
        b.base_caps = try b.captureTreeCaps(BaseApi, base_mid);
        b.cand_caps = try b.captureTreeCaps(CandApi, cand_mid);
        const det = try b.detectReplacedRoles();
        b.replaced = det.set;
        b.identical_fallback = det.identical_fallback;
        try b.initExtraRows();
        return b;
    }

    fn deinit(p: *Bench) void {
        p.deinitOwnedMsls();
        p.pc_cand.deinit();
        p.pc_copy.deinit();
        p.pc_base.deinit();
        p.pc_shared.deinit();
        p.allocator.destroy(p.pc_cand);
        p.allocator.destroy(p.pc_copy);
        p.allocator.destroy(p.pc_base);
        p.allocator.destroy(p.pc_shared);
        p.arena.deinit();
        p.allocator.destroy(p.arena);
        p.ctx.deinit();
        p.allocator.destroy(p.ctx);
    }

    fn outputs(p: *const Bench) [3 + 2 * pc.N_LAYERS]mb.ParityBuffer {
        var out: [3 + 2 * pc.N_LAYERS]mb.ParityBuffer = undefined;
        out[0] = .{ .name = "h_a", .bytes = pc.bytes(p.h_a) };
        out[1] = .{ .name = "br_out", .bytes = pc.bytes(p.br_out) };
        out[2] = .{ .name = "inj_a", .bytes = pc.bytes(p.inj_a) };
        for (0..pc.N_LAYERS) |li| {
            out[3 + 2 * li] = .{ .name = "conv_out", .bytes = pc.bytes(p.layers[li].conv_out) };
            out[3 + 2 * li + 1] = .{ .name = "state_out", .bytes = pc.bytes(p.layers[li].state_out) };
        }
        return out;
    }

    /// Exact buffers written by a `batch = 1` (`step = 0`) call (`PairedGate.time` invokes
    /// `verifySameBufferParitySubmit` with `Sub.oneA`/`Sub.oneB`, i.e., `n = 1` layer).
    fn pairedOutputs(p: *const Bench) [5]mb.ParityBuffer {
        return .{
            .{ .name = "h_a", .bytes = pc.bytes(p.h_a) },
            .{ .name = "br_out", .bytes = pc.bytes(p.br_out) },
            .{ .name = "inj_a", .bytes = pc.bytes(p.inj_a) },
            .{ .name = "conv_out_0", .bytes = pc.bytes(p.layers[0].conv_out) },
            .{ .name = "state_out_0", .bytes = pc.bytes(p.layers[0].state_out) },
        };
    }
};

pub fn runCodeSize() !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    var dev_buf: [128]u8 = undefined;
    const dev_name = cs.deviceName(&dev_buf);

    std.debug.print(
        "\n[LAYER-JUDGE-CODESIZE] pack={s} gdn_1disp={d} mid_in_s2={d}->{d} device=\"{s}\"\n",
        .{ cfg.pack.name(), @intFromBool(cfg.use_gdn_1disp), @intFromBool(b.base_use_mid_in_s2), @intFromBool(b.cand_use_mid_in_s2), dev_name },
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

    var entries: [13]Entry = undefined;
    var n_entries: usize = 0;

    entries[n_entries] = .{ .label = "hc_l1", .base_b = b.base_caps.hc_l1.bundle, .cand_b = b.cand_caps.hc_l1.bundle, .base_fc = optFc(b.base_caps.hc_l1.fc), .cand_fc = optFc(b.cand_caps.hc_l1.fc), .base_grid = b.base_caps.hc_l1.grid, .cand_grid = b.cand_caps.hc_l1.grid, .base_tg = b.base_caps.hc_l1.tg, .cand_tg = b.cand_caps.hc_l1.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "hc_l2", .base_b = b.base_caps.hc_l2.bundle, .cand_b = b.cand_caps.hc_l2.bundle, .base_fc = optFc(b.base_caps.hc_l2.fc), .cand_fc = optFc(b.cand_caps.hc_l2.fc), .base_grid = b.base_caps.hc_l2.grid, .cand_grid = b.cand_caps.hc_l2.grid, .base_tg = b.base_caps.hc_l2.tg, .cand_tg = b.cand_caps.hc_l2.tg };
    n_entries += 1;
    entries[n_entries] = .{
        .label = "gdn_ab",
        .base_b = b.base_caps.gdn_ab.bundle,
        .cand_b = b.cand_caps.gdn_ab.bundle,
        .base_fc = optFc(b.base_caps.gdn_ab.fc),
        .cand_fc = optFc(b.cand_caps.gdn_ab.fc),
        .base_grid = if (b.base_rot_first) .{ 1, 1, 1 } else b.base_caps.gdn_ab.grid,
        .cand_grid = if (b.cand_rot_first) .{ 1, 1, 1 } else b.cand_caps.gdn_ab.grid,
        .base_tg = b.base_caps.gdn_ab.tg,
        .cand_tg = b.cand_caps.gdn_ab.tg,
    };
    n_entries += 1;
    if (b.base_rot_first or b.cand_rot_first) {
        entries[n_entries] = .{
            .label = "gdn_ab_only",
            .base_b = if (b.base_rot_first) BaseApi.gdnAbBundle(.hint8) else null,
            .cand_b = if (b.cand_rot_first) CandApi.gdnAbBundle(.hint8) else null,
            .base_fc = null,
            .cand_fc = null,
        };
        n_entries += 1;
    }
    entries[n_entries] = .{ .label = "gdn_in", .base_b = b.base_caps.gdn_in.bundle, .cand_b = b.cand_caps.gdn_in.bundle, .base_fc = optFc(b.base_caps.gdn_in.fc), .cand_fc = optFc(b.cand_caps.gdn_in.fc), .base_grid = b.base_caps.gdn_in.grid, .cand_grid = b.cand_caps.gdn_in.grid, .base_tg = b.base_caps.gdn_in.tg, .cand_tg = b.cand_caps.gdn_in.tg };
    n_entries += 1;
    if (cfg.use_gdn_1disp) {
        entries[n_entries] = .{ .label = "gdn_step", .base_b = BaseApi.gdnStepBundleA(cfg), .cand_b = CandApi.gdnStepBundleA(cfg), .base_fc = try BaseApi.fcGdnStepA(cfg), .cand_fc = try CandApi.fcGdnStepA(cfg) };
        n_entries += 1;
    } else {
        entries[n_entries] = .{ .label = "gdn_step", .base_b = BaseApi.gdnStepBundleA(cfg), .cand_b = CandApi.gdnStepBundleA(cfg), .base_fc = try BaseApi.fcGdnStepA(cfg), .cand_fc = try CandApi.fcGdnStepA(cfg) };
        n_entries += 1;
        entries[n_entries] = .{ .label = "gdn_ng", .base_b = BaseApi.gdnStepBundleB(), .cand_b = CandApi.gdnStepBundleB(), .base_fc = try BaseApi.fcGdnStepB(), .cand_fc = try CandApi.fcGdnStepB() };
        n_entries += 1;
    }
    entries[n_entries] = .{ .label = "gdn_out", .base_b = b.base_caps.gdn_out.bundle, .cand_b = b.cand_caps.gdn_out.bundle, .base_fc = optFc(b.base_caps.gdn_out.fc), .cand_fc = optFc(b.cand_caps.gdn_out.fc), .base_grid = b.base_caps.gdn_out.grid, .cand_grid = b.cand_caps.gdn_out.grid, .base_tg = b.base_caps.gdn_out.tg, .cand_tg = b.cand_caps.gdn_out.tg };
    n_entries += 1;
    entries[n_entries] = .{ .label = "router", .base_b = BaseApi.routerBundle(), .cand_b = CandApi.routerBundle(), .base_fc = null, .cand_fc = null };
    n_entries += 1;
    entries[n_entries] = .{ .label = "moe_s1", .base_b = b.base_caps.moe_s1.bundle, .cand_b = b.cand_caps.moe_s1.bundle, .base_fc = optFc(b.base_caps.moe_s1.fc), .cand_fc = optFc(b.cand_caps.moe_s1.fc), .base_grid = b.base_caps.moe_s1.grid, .cand_grid = b.cand_caps.moe_s1.grid, .base_tg = b.base_caps.moe_s1.tg, .cand_tg = b.cand_caps.moe_s1.tg };
    n_entries += 1;
    if (!b.base_use_mid_in_s2) {
        entries[n_entries] = .{
            .label = "moe_mid",
            .base_b = BaseApi.moeMidBundle(),
            .cand_b = if (b.cand_use_mid_in_s2) null else CandApi.moeMidBundle(),
            .base_fc = try BaseApi.fcMoeMid(),
            .cand_fc = if (b.cand_use_mid_in_s2) null else try CandApi.fcMoeMid(),
        };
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
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} ADDED\n", .{
                e.label, cb.fn_name_z, @as(u64, 0), sc.text_bytes, dstr, sc.max_tg_threads,
            });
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
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} REMOVED\n", .{
                e.label, bb.fn_name_z, sb.text_bytes, @as(u64, 0), dstr, @as(u32, 0),
            });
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
        const dstr = if (delta >= 0)
            try std.fmt.bufPrint(&dbuf, "+{d}", .{delta})
        else
            try std.fmt.bufPrint(&dbuf, "{d}", .{delta});
        if (geom_changed) {
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} {s} grid=({d},{d},{d})->({d},{d},{d}) tg=({d},{d},{d})->({d},{d},{d})\n", .{
                e.label,          cb.fn_name_z,     sb.text_bytes,    sc.text_bytes,    dstr,             sc.max_tg_threads, status,
                e.base_grid.?[0], e.base_grid.?[1], e.base_grid.?[2], e.cand_grid.?[0], e.cand_grid.?[1], e.cand_grid.?[2],  e.base_tg.?[0],
                e.base_tg.?[1],   e.base_tg.?[2],   e.cand_tg.?[0],   e.cand_tg.?[1],   e.cand_tg.?[2],
            });
        } else {
            std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} {s}\n", .{
                e.label, cb.fn_name_z, sb.text_bytes, sc.text_bytes, dstr, sc.max_tg_threads, status,
            });
        }
    }

    const total_delta: i64 = @as(i64, @intCast(total_cand)) - @as(i64, @intCast(total_base));
    const pct: f64 = if (total_base > 0) (@as(f64, @floatFromInt(total_delta)) * 100.0) / @as(f64, @floatFromInt(total_base)) else 0.0;
    const d_sgn: []const u8 = if (total_delta >= 0) "+" else "";
    const p_sgn: []const u8 = if (pct >= 0.0) "+" else "";
    std.debug.print(
        "[LAYER-JUDGE-CODESIZE-TOTAL] pack={s} pipelines={d} changed={d} base_B={d} cand_B={d} delta_B={s}{d} delta_pct={s}{d:.2}%\n",
        .{ cfg.pack.name(), n_entries, changed_count, total_base, total_cand, d_sgn, total_delta, p_sgn, pct },
    );
}

pub fn runBits() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    try b.prewarmShared();
    try b.makeBase();
    try b.makeCopy();
    try b.makeCand();

    const outs = b.outputs();
    for (outs) |o| @memset(o.bytes, 0xAA);
    try b.runLayerBase();
    try pc.expectFiniteNonZeroBf16(outs[0].bytes);
    try pc.expectFiniteNonZeroBf16(outs[1].bytes);
    try pc.expectFiniteNonZeroBf16(outs[2].bytes);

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
        try b.runLayer(entry.arm);
        for (outs, 0..) |o, i| {
            try std.testing.expectEqualSlices(u8, refs[i], o.bytes);
        }
    }

    var extra_bytes: usize = 0;
    inline for (pc.SUPPORTED_EXTRA_ROWS) |m_u32| {
        if (cfg.extra_rows.has(m_u32)) {
            const s = &b.extra_scratches[Bench.extraRowIdx(m_u32)];
            var eouts_buf: [5]mb.ParityBuffer = undefined;
            var n_eouts: usize = 0;
            if ((b.replaced.has(.gdn_ab) and !cfg.pack.isHint8Trunk()) or b.replaced.has(.router)) {
                eouts_buf[n_eouts] = .{ .name = "x_rot_m", .bytes = pc.bytes(s.x_rot) };
                n_eouts += 1;
            }
            if (b.replaced.has(.gdn_ab)) {
                eouts_buf[n_eouts] = .{ .name = "a_out_m", .bytes = pc.bytes(s.a_out) };
                n_eouts += 1;
                eouts_buf[n_eouts] = .{ .name = "b_out_m", .bytes = pc.bytes(s.b_out) };
                n_eouts += 1;
            }
            if (b.replaced.has(.router)) {
                eouts_buf[n_eouts] = .{ .name = "r_logits_m", .bytes = pc.bytes(s.r_logits) };
                n_eouts += 1;
                eouts_buf[n_eouts] = .{ .name = "sg_logit_m", .bytes = pc.bytes(s.sg_logit) };
                n_eouts += 1;
            }
            const eouts = eouts_buf[0..n_eouts];
            for (eouts) |o| @memset(o.bytes, 0xAA);
            try b.runExtraRowBatch(.base, m_u32, 4);
            for (eouts) |o| try pc.expectFiniteNonZeroBf16(o.bytes);
            var erefs: [5][]u8 = undefined;
            var ealloc: usize = 0;
            defer {
                for (erefs[0..ealloc]) |r| allocator.free(r);
            }
            for (eouts, 0..) |o, i| {
                erefs[i] = try allocator.dupe(u8, o.bytes);
                ealloc = i + 1;
                extra_bytes += o.bytes.len;
            }
            inline for ([_]struct { arm: ArmKind, sentinel: u8 }{
                .{ .arm = .copy, .sentinel = 0x55 },
                .{ .arm = .cand, .sentinel = 0x3C },
            }) |entry| {
                for (eouts) |o| @memset(o.bytes, entry.sentinel);
                try b.runExtraRowBatch(entry.arm, m_u32, 4);
                for (eouts, 0..) |o, i| {
                    try std.testing.expectEqualSlices(u8, erefs[i], o.bytes);
                }
            }
        }
    }

    var rbuf: [128]u8 = undefined;
    std.debug.print(
        "[LAYER-JUDGE-BITS] pack={s} roles={s} 3 arms (base, copy, cand; {d} chained layers), {d} bytes checked, 0 differ\n",
        .{ cfg.pack.name(), b.replaced.formatList(&rbuf), pc.N_LAYERS, total_bytes + extra_bytes },
    );
}

pub fn runControl() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, cfg);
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
    const want_cand = n_launches_base +
        @as(usize, @intFromBool(!b.base_rot_first and b.cand_rot_first)) -
        @as(usize, @intFromBool(!b.base_use_mid_in_s2 and b.cand_use_mid_in_s2));
    try std.testing.expectEqual(want_cand, n_launches_cand);

    try b.runLayerBase();
    try b.runLayerCopy();
    try b.runLayerCand();
    if (cfg.run_solo) {
        try b.runAloneBatch(.base, pc.N_LAYERS);
        try b.runAloneBatch(.cand, pc.N_LAYERS);
    }
    inline for (pc.SUPPORTED_EXTRA_ROWS) |m_u32| {
        if (cfg.extra_rows.has(m_u32)) {
            try b.runExtraRowBatch(.base, m_u32, 4);
            try b.runExtraRowBatch(.copy, m_u32, 4);
            try b.runExtraRowBatch(.cand, m_u32, 4);
        }
    }

    const rt_jit = b.ctx.dev.runtimeCompileCount() - c3;
    try std.testing.expectEqual(@as(u64, 0), rt_jit);

    var rbuf: [128]u8 = undefined;
    std.debug.print(
        "[LAYER-JUDGE-LAUNCHES] pack={s} matched {d} base / {d} cand served launches+grids+tgs+waits vs qwen4#371 (c84441eb)\n",
        .{ cfg.pack.name(), n_launches_base, n_launches_cand },
    );
    std.debug.print(
        "[LAYER-JUDGE-CONTROL] pack={s} roles={s} disjoint MSL+PSOs (shared={d} base={d} copy={d} cand={d}), rt_jit=0\n",
        .{ cfg.pack.name(), b.replaced.formatList(&rbuf), c0, c1 - c0, c2 - c1, c3 - c2 },
    );
}

pub fn runPaired() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    if (!mb.init()) return error.NoMetalGpuTimestamps;

    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    try b.prewarmShared();

    var gate: mb.PairedGate = .{};
    try gate.build(&b, &.{
        .{ .name = "base", .make = Bench.makeBase },
        .{ .name = "copy", .make = Bench.makeCopy },
        .{ .name = "cand", .make = Bench.makeCand },
    });

    var p_outs = b.pairedOutputs();
    if (pc.envFlag("JUDGE_BUILD_ONLY")) {
        // Zero-timing laptop check: verify build order, disjoint libraries, exact PairedGate.time
        // untimed `n=1` same-buffer parity (base vs copy AND base vs cand), and 0 late compiles.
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
        try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Sub.oneCopy, &p_outs, "build_only_ctrl", .{});
        try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Sub.oneCand, &p_outs, "build_only_cand", .{});
        if (cfg.per_role and b.perRoleTotalParts() > 1) {
            inline for (Role.ALL) |r| {
                if (b.perRoleEligible(r)) {
                    try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Bench.makeOneLayerRole(r), &p_outs, "build_only_role_" ++ @tagName(r), .{});
                }
            }
            if (b.base_ab_first != b.cand_ab_first) {
                try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Bench.oneLayerAbOrderOnly, &p_outs, "build_only_role_ab_order", .{});
                if (b.perRoleEligible(.gdn_ab)) {
                    try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Bench.oneLayerAbOrderPlusAb, &p_outs, "build_only_role_ab_order_plus_ab", .{});
                }
                if (b.perRoleEligible(.gdn_in)) {
                    try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Bench.oneLayerAbOrderPlusIn, &p_outs, "build_only_role_ab_order_plus_in", .{});
                }
            }
        }
        if (cfg.run_solo) {
            try b.runAloneBatch(.base, pc.N_LAYERS);
            try b.runAloneBatch(.cand, pc.N_LAYERS);
        }
        inline for (pc.SUPPORTED_EXTRA_ROWS) |m_u32| {
            if (cfg.extra_rows.has(m_u32)) {
                try b.runExtraRowBatch(.base, m_u32, 4);
                try b.runExtraRowBatch(.copy, m_u32, 4);
                try b.runExtraRowBatch(.cand, m_u32, 4);
            }
        }
        try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
        mb.count(.candidate);
        try mb.done();
        var rbuf: [128]u8 = undefined;
        std.debug.print(
            "[LAYER-JUDGE-BUILD-ONLY] pack={s} roles={s} PairedGate.build + untimed parity OK (no timing, rt_jit=0)\n",
            .{ cfg.pack.name(), b.replaced.formatList(&rbuf) },
        );
        return;
    }

    // Populate all realistic intermediate scratch buffers (inds, scores, r_logits, sw_f32, etc.) before solo timing.
    try b.runLayerBase();

    var ctrl_buf: [64]u8 = undefined;
    var alone_ctrl_buf: [64]u8 = undefined;
    var layer_buf: [64]u8 = undefined;
    var alone_buf: [64]u8 = undefined;
    const ctrl_label = try std.fmt.bufPrint(&ctrl_buf, "base vs copy (judge_{s})", .{cfg.pack.name()});
    const alone_ctrl_label = try std.fmt.bufPrint(&alone_ctrl_buf, "base vs copy (alone_{s})", .{cfg.pack.name()});
    const layer_label = try std.fmt.bufPrint(&layer_buf, "layer_{s}_cand_vs_base", .{cfg.pack.name()});
    const alone_label = try std.fmt.bufPrint(&alone_buf, "alone_{s}_cand_vs_base", .{cfg.pack.name()});

    const layer_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_500_000.0,
        .initial_batch = pc.N_LAYERS,
        .max_batch = 2 * pc.N_LAYERS,
        .max_noise_retries = 0,
    };
    const alone_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_000_000.0,
        .initial_batch = pc.N_LAYERS * pc.ALONE_REPS,
        .max_batch = pc.N_LAYERS * 32,
        .max_noise_retries = 0,
    };

    const jit0 = b.ctx.dev.runtimeCompileCount();
    _ = try gate.time(allocator, .control, ctrl_label, &b, Bench.subLayerBase, Bench.subLayerCopy, &p_outs, layer_cfg);
    _ = try gate.time(allocator, .pair, layer_label, &b, Bench.subLayerBase, Bench.subLayerCand, &p_outs, layer_cfg);
    var per_role_pairs: usize = 0;
    if (cfg.per_role and b.perRoleTotalParts() > 1) {
        inline for (Role.ALL) |r| {
            if (b.perRoleEligible(r)) {
                var rl_buf: [64]u8 = undefined;
                const rl_label = try std.fmt.bufPrint(&rl_buf, "role_{s}_{s}_cand_vs_base", .{ r.name(), cfg.pack.name() });
                _ = try gate.time(allocator, .pair, rl_label, &b, Bench.subLayerBase, Bench.makeSubLayerRole(r), &p_outs, layer_cfg);
                per_role_pairs += 1;
            }
        }
        if (b.base_ab_first != b.cand_ab_first) {
            var rl_buf: [64]u8 = undefined;
            const rl_label = try std.fmt.bufPrint(&rl_buf, "role_ab_order_{s}_cand_vs_base", .{cfg.pack.name()});
            _ = try gate.time(allocator, .pair, rl_label, &b, Bench.subLayerBase, Bench.subLayerAbOrderOnly, &p_outs, layer_cfg);
            per_role_pairs += 1;
            if (b.perRoleEligible(.gdn_ab)) {
                var rl2_buf: [64]u8 = undefined;
                const rl2_label = try std.fmt.bufPrint(&rl2_buf, "role_ab_order_plus_ab_{s}_cand_vs_base", .{cfg.pack.name()});
                _ = try gate.time(allocator, .pair, rl2_label, &b, Bench.subLayerBase, Bench.subLayerAbOrderPlusAb, &p_outs, layer_cfg);
                per_role_pairs += 1;
            }
            if (b.perRoleEligible(.gdn_in)) {
                var rl3_buf: [64]u8 = undefined;
                const rl3_label = try std.fmt.bufPrint(&rl3_buf, "role_ab_order_plus_in_{s}_cand_vs_base", .{cfg.pack.name()});
                _ = try gate.time(allocator, .pair, rl3_label, &b, Bench.subLayerBase, Bench.subLayerAbOrderPlusIn, &p_outs, layer_cfg);
                per_role_pairs += 1;
            }
        }
    }
    if (cfg.run_solo) {
        _ = try gate.time(allocator, .control, alone_ctrl_label, &b, Bench.subAloneBase, Bench.subAloneCopy, &.{}, alone_cfg);
        _ = try gate.time(allocator, .pair, alone_label, &b, Bench.subAloneBase, Bench.subAloneCand, &.{}, alone_cfg);
    }

    const extra_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_000_000.0,
        .initial_batch = 32,
        .max_batch = 256,
        .max_noise_retries = 0,
    };
    inline for (pc.SUPPORTED_EXTRA_ROWS) |m_u32| {
        if (cfg.extra_rows.has(m_u32)) {
            var ec_buf: [64]u8 = undefined;
            var ep_buf: [64]u8 = undefined;
            const ec_label = try std.fmt.bufPrint(&ec_buf, "base vs copy (m{d}_{s})", .{ m_u32, cfg.pack.name() });
            const ep_label = try std.fmt.bufPrint(&ep_buf, "m{d}_{s}_cand_vs_base", .{ m_u32, cfg.pack.name() });
            _ = try gate.time(allocator, .control, ec_label, &b, Bench.makeSubExtra(.base, m_u32), Bench.makeSubExtra(.copy, m_u32), &.{}, extra_cfg);
            _ = try gate.time(allocator, .pair, ep_label, &b, Bench.makeSubExtra(.base, m_u32), Bench.makeSubExtra(.cand, m_u32), &.{}, extra_cfg);
        }
    }

    const expected_pairs: usize = 1 + per_role_pairs + @as(usize, @intFromBool(cfg.run_solo)) + cfg.extra_rows.count();
    try gate.finish(expected_pairs, "layer_judge");
    try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
    try mb.done();
}
